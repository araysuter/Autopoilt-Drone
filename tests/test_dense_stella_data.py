from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from drone_nav import dense_stella_data as dense


def _source(directory, count):
    directory.mkdir(parents=True)
    offsets = [0]
    chunks = []
    for i in range(count):
        with BytesIO() as buf:
            Image.fromarray(np.full((4, 4, 3), i * 64, dtype=np.uint8)).save(buf, format='JPEG')
            chunks.append(buf.getvalue())
            offsets.append(offsets[-1] + len(chunks[-1]))
    p = directory / 'data.npz'
    np.savez_compressed(p, slam_frame_jpeg_bytes=np.frombuffer(b''.join(chunks), np.uint8),
                        slam_frame_jpeg_offsets=offsets, timestamps=np.arange(count) / 20)
    np.savez(directory / 'qa.npz')
    return p


def test_paced_packing_resume_and_causal_inputs(tmp_path, monkeypatch):
    from drone_nav import dense_stella

    archive = _source(tmp_path / 'train' / 'route', 3)
    output = tmp_path / 'bank'
    source = dict(route_id='route', n=3, sha256=dense.digest(archive),
                  qa_sha256=dense.digest(archive.with_name('qa.npz')))
    manifest = dict(camera=dict(fps=20, width=4, height=4))
    cfg = dict(sources=dict(train='manifest'), contract='test', profile={}, stella={},
               catalog_sha256='catalog', original_code_sha256={})
    times, means = [], []

    def update(img, stamp):
        times.append(stamp)
        means.append(img.mean())
        raster = np.zeros((3, 224, 224), np.uint8)
        raster[len(times)-1, -1, 0] = 1
        return SimpleNamespace(raster=raster, status='tracked', map_lineage=1, processing_ms=2)

    monkeypatch.setattr(dense_stella, 'make_profile_slam',
                        lambda *a, **kw: nullcontext(SimpleNamespace(update=update)))
    args = (dict(data=tmp_path, bridge='b', vocabulary='v'), 'train', manifest, source, {}, cfg, output)
    result = dense._episode(*args)
    assert times == [0, .05, .1] and means == [0, 64, 128]
    assert result['tracked'] == 3
    stored = output/'train'/'route.npz'
    maps = dense.load_dense_maps(stored, 1, 2)
    assert maps.shape == (1, 3, 96, 96) and maps.sum() == 1 and maps[0, 1, -1, 0] == 1
    assert dense._episode(*args) == result and len(times) == 3
    with pytest.raises(ValueError, match='differs'):
        dense._episode(*args[:4], {'changed': True}, *args[5:])
    stored.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='differs'):
        dense._episode(*args)


def test_strict_cadence_and_frame_counts():
    with pytest.raises(ValueError, match='cadence'):
        dense._replay([], np.array([0., .07]), None, 20)
    with pytest.raises(ValueError, match='shorter|longer'):
        dense._replay([], np.array([0.]), None, 20)


def test_pool_matches_historical_encoder():
    from drone_nav.real_slam_model import policy_raster
    native = (np.random.default_rng(123).random((3, 224, 224)) < .02).astype(np.uint8)
    actual = np.unpackbits(dense._pack(native), bitorder='little').reshape(dense.SHAPE)
    np.testing.assert_array_equal(actual, policy_raster(native, 96))


def test_parallel_dispatch_bounds_correction_memory(monkeypatch):
    from concurrent.futures import Future

    active = {}
    max_corrections = 0
    max_active = 0

    class Executor:
        def __init__(self, **kw):
            assert kw['max_workers'] == 8
            assert kw['mp_context'].get_start_method() == 'spawn'

        def submit(self, fn, job):
            nonlocal max_corrections, max_active
            future = Future()
            future.set_result(job)
            active[future] = job
            max_corrections = max(max_corrections, sum(x.startswith('cor') for x in active.values()))
            max_active = max(max_active, len(active))
            return future

        def shutdown(self, **kw):
            assert kw['cancel_futures']

    def wait_one(pending, **kw):
        future = next(iter(pending))
        del active[future]
        return {future}, set(pending) - {future}

    monkeypatch.setattr(dense, 'ProcessPoolExecutor', Executor)
    monkeypatch.setattr(dense, 'wait', wait_one)
    originals = [f'original{i}' for i in range(16)]
    corrections = [f'cor{i}' for i in range(8)]
    assert sorted(dense._results(iter(originals), iter(corrections), 8)) == sorted(originals + corrections)
    assert max_corrections == 2 and max_active == 8


def test_originals_phase_without_correction_module_then_reuse(tmp_path, monkeypatch):
    import json
    from drone_nav import dense_stella
    from drone_nav.catalog_collection import camera_metadata
    from drone_nav.catalog_replay import LOSS_RECOVERY_CONFIG

    original_digest = dense.digest
    def no_renderer(path):
        if path.name == 'correction_camera_replay.py':
            raise FileNotFoundError(path)
        return original_digest(path)
    monkeypatch.setattr(dense, 'digest', no_renderer)
    kinds = dense.SOURCES[:3]
    monkeypatch.setattr(dense, 'COUNTS', dict.fromkeys(kinds, 1))
    camera = camera_metadata()
    routes = [{'id': str(i), 'split': kinds[i % 3]} for i in range(363)]
    catalog = tmp_path/'catalog.json'
    catalog.write_text(json.dumps({'routes': routes}))
    binary = tmp_path/'binary'
    binary.write_bytes(b'native')
    paths = dict(bridge=binary, vocabulary=binary, catalog=catalog, data=tmp_path)
    for i, kind in enumerate(kinds):
        rid = str(i)
        p = _source(tmp_path/kind/rid, 1)
        row = dict(route_id=rid, directory=rid, n=1, sha256=dense.digest(p), split=kind,
                   qa_sha256=dense.digest(p.with_name('qa.npz')))
        m = dict(episodes=[row], status='complete', failures=[], split=kind, catalog_sha256=dense.digest(catalog),
                 camera=camera, mapper_config=LOSS_RECOVERY_CONFIG,
                 stella={field+'_sha256': dense.digest(binary) for field in ('bridge', 'vocabulary')})
        (tmp_path/kind/'manifest.json').write_text(json.dumps(m))
    profile = dense.check_inputs(paths, originals_only=True)
    assert 'correction_camera_replay' not in profile['code_sha256']
    # A short native-camera fixture is enough to exercise the complete persistence flow.
    monkeypatch.setattr(dense, '_jpegs', lambda path, n, camera: nullcontext([np.zeros((4,4,3), np.uint8)]))
    calls = []
    def update(img, stamp):
        calls.append(stamp)
        return SimpleNamespace(raster=np.zeros((3,224,224), np.uint8), status='lost', map_lineage=0, processing_ms=1.)
    monkeypatch.setattr(dense_stella, 'make_profile_slam', lambda *a, **kw: nullcontext(SimpleNamespace(update=update)))
    output = tmp_path/'maps'
    assert dense.build(paths, output, originals_only=True) == dense.build(paths, output, originals_only=True)
    assert len(calls) == 3 and not (output/'index.json').exists()
    final = dict(profile, code_sha256=dict(profile['code_sha256'], correction_camera_replay='new'),
                 sources=dict(profile['sources'], jitter='jitter', recovery='recovery'))
    for i, kind in enumerate(kinds):
        m = json.loads((tmp_path/kind/'manifest.json').read_bytes())
        dense._episode(paths, kind, m, m['episodes'][0], routes[i], final, output)
    assert len(calls) == 3
