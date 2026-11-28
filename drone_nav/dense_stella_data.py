"""Build a resumable, private 20 Hz Stella map bank from frozen simulator cameras."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from io import BytesIO
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image

from .prepare_gps_dataset import SOURCES, CORRECTION_MANIFESTS, digest

CONTRACT = 'stella-orb400-causal-packed96-v1'
COUNTS = dict(zip(SOURCES, (203, 140, 20, 8, 8)))
SHAPE = (3, 96, 96)
PACKED_WIDTH = int(np.prod(SHAPE)) // 8
STATUSES = ('initializing', 'tracked', 'lost')


def _hash_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def _json(path, obj):
    _atomic(path, lambda stream: stream.write((json.dumps(obj, sort_keys=True) + '\n').encode()))


def _manifest(paths, kind):
    return paths.get(kind + '_manifest', paths['data'] / kind / 'manifest.json')


def _code_hashes(originals_only=False):
    package = Path(__file__).resolve().parent
    shared = ('dense_stella_data', 'dense_stella', 'stella_anchor_pilot', 'visual_slam',
              'catalog_collection', 'catalog_replay', 'prepare_gps_dataset')
    correction = ('correction_camera_replay', 'velocity_control', 'hold_collection',
                  'attitude_collection', 'attitude_sim', 'scene_suite', 'scenes',
                  'real_slam_corrections', 'real_slam_train_probe', 'planner_sim', 'sim', 'outdoor_env')
    modules = shared if originals_only else shared + correction
    return {name: digest(package / (name + '.py')) for name in modules}


def _source_config(cfg, kind):
    return dict(contract=cfg['contract'], profile=cfg['profile'], stella=cfg['stella'],
                catalog_sha256=cfg['catalog_sha256'], manifest_sha256=cfg['sources'][kind],
                code_sha256=cfg['original_code_sha256'] if kind not in CORRECTION_MANIFESTS else cfg['code_sha256'])


def _plan(paths, originals_only=False):
    from .dense_stella import DENSE_CONFIG
    from .catalog_collection import camera_metadata
    from .catalog_replay import LOSS_RECOVERY_CONFIG

    catalog = json.loads(paths['catalog'].read_bytes())['routes']
    routes = {r['id']: r for r in catalog}
    if len(routes) != 363 or len(catalog) != len(routes):
        raise ValueError('Expected the original 363 unique routes')
    binaries = {k + '_sha256': digest(paths[k]) for k in ('bridge', 'vocabulary')}
    cfg = dict(contract=CONTRACT, profile=DENSE_CONFIG, stella=binaries,
               catalog_sha256=digest(paths['catalog']), sources={}, code_sha256=_code_hashes(originals_only),
               original_code_sha256=_code_hashes(True))
    manifests = {}
    for kind in SOURCES[:3] if originals_only else SOURCES:
        p = _manifest(paths, kind)
        m = json.loads(p.read_bytes())
        h = digest(p)
        rows = m['episodes']
        split = 'train' if kind in CORRECTION_MANIFESTS else kind
        ids = {r['route_id'] for r in rows}
        if (len(ids) != len(rows) or len(rows) != COUNTS[kind] or m['status'] != 'complete'
                or m['failures'] or m['split'] != split or m['catalog_sha256'] != cfg['catalog_sha256']
                or m['camera'] != camera_metadata() or m['mapper_config'] != LOSS_RECOVERY_CONFIG
                or any(m['stella'].get(k) != v for k, v in binaries.items())
                or kind in CORRECTION_MANIFESTS and h != CORRECTION_MANIFESTS[kind]):
            raise ValueError(f'Unexpected camera recording manifest: {kind}')
        for row in rows:
            rid = row['route_id']
            if (rid != row['directory'] or Path(rid).name != rid or not rid or row['n'] < 1
                    or row['split'] != split or routes[rid]['split'] != split):
                raise ValueError(f'Invalid original route: {rid}')
        cfg['sources'][kind] = h
        manifests[kind] = m
    return cfg, manifests, routes


def check_inputs(paths, *, originals_only=False):
    """Inspect small manifests and native binary fingerprints; no replay or output writes."""
    cfg, _, _ = _plan(paths, originals_only)
    return cfg


@contextmanager
def _jpegs(path, n, camera):
    """Stream the packed JPEG member without decompressing the archived policy images."""
    with np.load(path, allow_pickle=False) as a:
        offsets = a['slam_frame_jpeg_offsets']
    if (offsets.shape != (n + 1,) or offsets.dtype.kind not in 'iu' or offsets[0] != 0
            or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError('Invalid JPEG offsets')
    with zipfile.ZipFile(path) as archive, archive.open('slam_frame_jpeg_bytes.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version != (1, 0):
            raise ValueError('Unexpected JPEG array version')
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        if dtype != np.uint8 or shape != (int(offsets[-1]),):
            raise ValueError('JPEG member and offsets disagree')

        def images():
            for i in range(n):
                size = int(offsets[i + 1]) - int(offsets[i])
                blob = stream.read(size)
                if len(blob) != size:
                    raise ValueError('Truncated JPEG member')
                with Image.open(BytesIO(blob)) as im:
                    if im.format != 'JPEG' or im.size != (camera['width'], camera['height']):
                        raise ValueError('Unexpected Stella JPEG exposure')
                    yield np.asarray(im.convert('RGB'))
            if stream.read(1):
                raise ValueError('Unexpected trailing JPEG bytes')
        yield images()


def _pack(raster):
    if raster.shape != (3, 224, 224) or raster.dtype != np.uint8 or raster.max() > 1:
        raise ValueError('Expected a binary native Stella raster')
    starts = np.arange(96) * 224 // 96
    pooled = np.maximum.reduceat(np.maximum.reduceat(raster, starts, axis=1), starts, axis=2)
    return np.packbits(pooled, bitorder='little')


def _replay(images, timestamps, slam, fps):
    n = len(timestamps)
    if not n or not np.allclose(timestamps, np.arange(n) / fps, rtol=0, atol=1e-7):
        raise ValueError('Camera timestamps disagree with recording cadence')
    rows = np.empty((n, PACKED_WIDTH), np.uint8)
    status = np.empty(n, np.uint8)
    lineage = np.empty(n, np.int32)
    processing_ms = np.empty(n, np.float32)
    submission_lag_ms = np.empty(n, np.float32)
    completion_lag_ms = np.empty(n, np.float32)
    start = None
    for i, (img, stamp) in enumerate(zip(images, timestamps, strict=True)):
        if start is None:
            start = time.monotonic() - stamp
        due = start + stamp
        time.sleep(max(0., due - time.monotonic()))
        submission_lag_ms[i] = 1000 * (time.monotonic() - due)
        frame = slam.update(img, float(stamp))
        completion_lag_ms[i] = 1000 * (time.monotonic() - due)
        rows[i] = _pack(frame.raster)
        status[i] = STATUSES.index(frame.status)
        lineage[i] = frame.map_lineage
        processing_ms[i] = frame.processing_ms
    return dict(maps=rows, timestamps=timestamps, status=status, lineage=lineage,
                processing_ms=processing_ms, submission_lag_ms=submission_lag_ms, completion_lag_ms=completion_lag_ms)


def _row_identity(kind, row, cfg, route):
    return dict(kind=kind, route_id=row['route_id'], n=row['n'], data_sha256=row['sha256'],
                qa_sha256=row['qa_sha256'], manifest_sha256=cfg['sources'][kind],
                config_sha256=_hash_json(_source_config(cfg, kind)), route_sha256=_hash_json(route))


def _episode(paths, kind, manifest, row, route, cfg, output):
    from .dense_stella import DENSE_CONFIG, make_profile_slam

    rid = row['route_id']
    p = output / kind / (rid + '.npz')
    receipt = p.with_suffix('.json')
    identity = _row_identity(kind, row, cfg, route)
    if receipt.exists():
        prior = json.loads(receipt.read_bytes())
        if prior['identity'] != identity or digest(p) != prior['sha256']:
            raise ValueError(f'Existing dense episode differs: {kind}/{rid}')
        return prior
    manifest_path = _manifest(paths, kind)
    source = manifest_path.parent / rid / 'data.npz'
    qa = source.with_name('qa.npz')
    if digest(source) != row['sha256'] or digest(qa) != row['qa_sha256']:
        raise ValueError(f'Original recording hash differs: {kind}/{rid}')
    with np.load(source, allow_pickle=False) as archive:
        timestamps = archive['timestamps']
    if timestamps.shape != (row['n'],):
        raise ValueError(f'Incorrect camera frame count: {rid}')
    if kind in CORRECTION_MANIFESTS:
        from .correction_camera_replay import correction_exposures
        images = correction_exposures(manifest_path, row, route)
    else:
        images = _jpegs(source, row['n'], manifest['camera'])
    env = SimpleNamespace(slam_size=manifest['camera']['width'])
    with images as exposures, make_profile_slam(env, bridge=paths['bridge'], vocabulary=paths['vocabulary'],
                                              mapper_config=DENSE_CONFIG) as slam:
        arrays = _replay(exposures, timestamps, slam, manifest['camera']['fps'])
    _atomic(p, lambda stream: np.savez_compressed(stream, **arrays))
    info = dict(identity=identity, sha256=digest(p), tracked=int((arrays['status'] == 1).sum()),
                lag_p95_ms=float(np.percentile(arrays['submission_lag_ms'], 95)),
                completion_over_period=int((arrays['completion_lag_ms'] > 1000 / manifest['camera']['fps']).sum()))
    _json(receipt, info)
    return info


def _work(job):
    return _episode(*job)


def _results(originals, corrections, workers):
    if workers == 1:
        yield from map(_work, corrections)
        yield from map(_work, originals)
        return
    # Bounded dispatch permits prompt cancellation if an archive fails verification.
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'))
    pending = {}
    try:
        while True:
            while len(pending) < workers:
                correction = sum(pending.values()) < min(2, workers)
                job = next(corrections, None) if correction else None
                if job is None:
                    job = next(originals, None)
                    correction = False
                if job is None:
                    break
                pending[executor.submit(_work, job)] = correction
            if not pending:
                return
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                del pending[future]
                yield future.result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


def build(paths, output, *, workers=1, originals_only=False):
    """Resume each whole episode independently. Workers share no mapper or simulator state."""
    if type(workers) is not int or workers < 1:
        raise ValueError('Worker count must be a positive integer')
    output = Path(output)
    cfg, manifests, routes = _plan(paths, originals_only)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prefix = 'originals-' if originals_only else ''
        plan = output / (prefix + 'plan.json')
        if plan.exists() and json.loads(plan.read_bytes()) != cfg:
            raise ValueError('Dense map build inputs differ from prior plan')
        _json(plan, cfg)
        entries = {kind: {} for kind in manifests}
        # Surface failures in exact correction-camera reconstruction early while avoiding
        # copying the entire source manifest (including its other episodes) into each job.
        def jobs(kinds):
            for kind in kinds:
                m = manifests[kind]
                for row in m['episodes']:
                    yield paths, kind, {'camera': m['camera']}, row, routes[row['route_id']], cfg, output

        limits = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                  'MKL_NUM_THREADS', 'OPENCV_FOR_THREADS_NUM')
        old = {key: os.environ.get(key) for key in limits}
        try:
            os.environ.update(dict.fromkeys(limits, '1'))
            for entry in _results(jobs(SOURCES[:3]), jobs(() if originals_only else SOURCES[3:]), workers):
                identity = entry['identity']
                kind, rid = identity['kind'], identity['route_id']
                entries[kind][rid] = entry
                counts = {k: len(e) for k, e in entries.items()}
                _json(output / 'progress.json', dict(completed=sum(counts.values()), total=sum(COUNTS[k] for k in entries),
                                                    counts=counts, workers=workers, last_route=rid))
                print(f'dense maps {kind} {counts[kind]}/{COUNTS[kind]} {rid}', flush=True)
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        index = output / (prefix + 'index.json')
        _json(index, dict(config=cfg, episodes=entries))
        if originals_only:
            return dict(originals_only=True, episodes=sum(len(x) for x in entries.values()), index_sha256=digest(index))
        return read_identity(output)


def read_identity(root):
    root = Path(root)
    path = root / 'index.json'
    index = json.loads(path.read_bytes())
    from .dense_stella import DENSE_CONFIG
    cfg = index['config']
    if (cfg['contract'] != CONTRACT or cfg['profile'] != DENSE_CONFIG or cfg['code_sha256'] != _code_hashes()
            or cfg['original_code_sha256'] != _code_hashes(True)
            or cfg != json.loads((root / 'plan.json').read_bytes())
            or {k: len(e) for k, e in index['episodes'].items()} != COUNTS):
        raise ValueError('Unexpected dense map bank')
    return dict(contract=CONTRACT, profile=cfg['profile'], index_sha256=digest(path),
                config_sha256=_hash_json(cfg), stella=cfg['stella'], catalog_sha256=cfg['catalog_sha256'])


def bind_dense_records(root, kind, records, manifest_sha256):
    root = Path(root)
    index = json.loads((root / 'index.json').read_bytes())
    cfg = index['config']
    episodes = index['episodes'][kind]
    if (cfg['contract'] != CONTRACT or cfg['sources'][kind] != manifest_sha256
            or set(episodes) != {row['route_id'] for row in records} or len(episodes) != len(records)):
        raise ValueError(f'Dense routes or manifest differ for {kind}')
    for row in records:
        rid = row['route_id']
        entry = episodes[rid]
        expect = dict(kind=kind, route_id=rid, n=row['n'], data_sha256=row['sha256'],
                      qa_sha256=row['qa_sha256'], manifest_sha256=manifest_sha256,
                      config_sha256=_hash_json(_source_config(cfg, kind)))
        if Path(rid).name != rid or any(entry['identity'].get(k) != v for k, v in expect.items()):
            raise ValueError(f'Dense provenance differs for {rid}')
        path = root / kind / (rid + '.npz')
        before = path.stat()
        fingerprint = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        actual = digest(path)
        after = path.stat()
        if (actual != entry['sha256'] or fingerprint !=
                (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError(f'Dense map archive differs for {rid}')
        row.update(dense_maps_path=path, dense_maps_signature=fingerprint)


def check(paths, output):
    output = Path(output)
    cfg, manifests, _ = _plan(paths)
    if json.loads((output / 'plan.json').read_bytes()) != cfg:
        raise ValueError('Dense map inputs differ from staged bank')
    identity = read_identity(output)
    for kind in SOURCES:
        bind_dense_records(output, kind, manifests[kind]['episodes'], cfg['sources'][kind])
    return identity


def load_dense_maps(path, start=0, stop=None):
    with np.load(path, allow_pickle=False) as archive:
        packed = archive['maps']
    if packed.ndim != 2 or packed.shape[1] != PACKED_WIDTH or packed.dtype != np.uint8:
        raise ValueError('Unexpected dense map shape or dtype')
    return np.unpackbits(packed[start:stop], axis=1, bitorder='little').reshape(-1, *SHAPE)
