"""Prepare small GPS sidecars from authoritative recordings without loading camera tensors or PyTorch."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .simulator_gps import DATA_CONTRACT, FIELDS, gps_features, identity

SOURCES = ('train', 'validation', 'development', 'jitter', 'recovery')
# The correction recordings were collected with an earlier policy and evaluator source revision.
CORRECTION_MANIFESTS = {'jitter': 'ab862d4b09bf4da00286ecb2570b4a872c0aec171920e0cc1b85dc769d070ac7',
                        'recovery': '35932f6258e41119ac0a40e563f19b11d616ba62dc4610146b823e7ba8a21cfc'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def convert(row, route, root, out, kind):
    rid, n = row['route_id'], row['n']
    if Path(rid).name != rid or row['directory'] != rid or route['split'] != row['split']:
        raise ValueError(f'Unexpected source directory or split: {rid}')
    data, qa = ((root/rid/f'{key}.npz').resolve() for key in ('data', 'qa'))
    for p, key in ((data, 'sha256'), (qa, 'qa_sha256')):
        if not p.is_relative_to(root.resolve()) or digest(p) != row[key]:
            raise ValueError(f'Archive identity differs: {p}')
    with np.load(data, allow_pickle=False) as raw, np.load(qa, allow_pickle=False) as audit:
        t, imu, physics = raw['timestamps'], raw['state'], audit['physics_state']
        if (physics.shape != (12*n+1, 20) or imu.shape != (n, 13) or t.shape != (n,)
                or not np.array_equal(t, audit['timestamps']) or not np.allclose(t, np.arange(n)/20, rtol=0, atol=1e-7)):
            raise ValueError(f'Exposure and physics timeline disagree: {rid}')
        pre = physics[:-1:12]
        goal = np.asarray([*route['goal'], 1.])
        features = gps_features(pre[:, :3], pre[:, 9], pre[:, 10:13], goal)
        if (not np.allclose(features[0, :3], imu[0, :3], rtol=0, atol=1e-5)
                or not np.allclose(np.linalg.norm(features[:, :3], axis=1), features[:, 4], atol=3e-6)
                or not np.isfinite(imu).all() or not np.isfinite(raw['actions']).all()):
            raise ValueError(f'Invalid launch frame or observations: {rid}')
        if 'goal_distance_m' in audit and not np.allclose(features[1:, 4], audit['goal_distance_m'][:-1], atol=2e-6):
            raise ValueError(f'Range disagrees with independent post-control trace: {rid}')
        labels = n
        if kind in CORRECTION_MANIFESTS:
            mask = raw['expert_mask']
            if not np.array_equal(mask, np.arange(n) >= row['takeover_step']):
                raise ValueError(f'Correction prefix alignment differs: {rid}')
            labels = int(mask.sum())
    p = out/f'{rid}.npy'
    np.save(p, features, allow_pickle=False)
    if not np.array_equal(np.load(p, allow_pickle=False), features):
        raise ValueError(f'Failed sidecar readback: {rid}')
    return dict(n=n, supervised_frames=labels, sha256=digest(p),
                data_sha256=row['sha256'], qa_sha256=row['qa_sha256'])


def build(data, catalog, corrections, output):
    catalog_bytes = catalog.read_bytes()
    routes_list = json.loads(catalog_bytes)['routes']
    routes = {r['id']:r for r in routes_list}
    seeds = [{r['seed'] for r in routes_list if r['split'] == split} for split in SOURCES[:3]]
    if (len(routes) != 363 or len(routes_list) != len(routes)
            or sum(map(len, seeds)) != len(set.union(*seeds))):
        raise ValueError('Expected the complete split-disjoint approved route catalog')
    index = dict(contract=DATA_CONTRACT, sensor=identity(), fields=list(FIELDS),
                 catalog_sha256=hashlib.sha256(catalog_bytes).hexdigest(), sources={})
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Use a fresh output directory: {output}')
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/'dataset'
        for kind in SOURCES:
            root = (corrections if kind in CORRECTION_MANIFESTS else data)/kind
            blob = (root/'manifest.json').read_bytes()
            mh = hashlib.sha256(blob).hexdigest()
            m = json.loads(blob)
            split = 'train' if kind in CORRECTION_MANIFESTS else kind
            if (m['catalog_sha256'] != index['catalog_sha256'] or m['status'] != 'complete' or m['failures']
                    or m['split'] != split or (kind in CORRECTION_MANIFESTS and mh != CORRECTION_MANIFESTS[kind])):
                raise ValueError(f'Unexpected original manifest: {kind}')
            ids = [r['route_id'] for r in m['episodes']]
            if len(set(ids)) != len(ids) or any(routes[r]['split'] != split for r in ids):
                raise ValueError(f'Unexpected routes: {kind}')
            if kind not in CORRECTION_MANIFESTS and set(ids) != {r['id'] for r in routes_list if r['split']==split}:
                raise ValueError(f'Incomplete original split: {kind}')
            folder = staged/kind
            folder.mkdir(parents=True)
            entries = {row['route_id']:convert(row, routes[row['route_id']], root, folder, kind)
                       for row in m['episodes']}
            index['sources'][kind] = dict(manifest_sha256=mh, episodes=entries)
            print(kind, len(entries), sum(r['n'] for r in entries.values()), flush=True)
        (staged/'index.json').write_text(json.dumps(index, sort_keys=True, indent=2)+'\n')
        staged.rename(output)


def bind_records(folder, index, kind, records, manifest_hash):
    source = index['sources'][kind]
    if (source['manifest_sha256'] != manifest_hash
            or set(source['episodes']) != {row['route_id'] for row in records}):
        raise ValueError(f'GPS sidecars do not match original {kind} manifest')
    for row in records:
        entry = source['episodes'][row['route_id']]
        p = folder/kind/(row['route_id']+'.npy')
        if (entry['data_sha256'] != row['sha256'] or entry['qa_sha256'] != row['qa_sha256']
                or entry['n'] != row['n'] or digest(p) != entry['sha256']):
            raise ValueError(f'GPS sidecar provenance differs: {p}')
        # Immutable bytes are tiny and stable even if the sidecar subsequently changes on disk.
        features = np.load(p, allow_pickle=False)
        if (features.shape != (row['n'], 5) or features.dtype != np.float32 or not np.isfinite(features).all()
                or digest(p) != entry['sha256']):
            raise ValueError(f'Invalid GPS sidecar: {p}')
        row.update(dataset_contract=DATA_CONTRACT, gps_features=features.tobytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'catalog', 'corrections', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    build(**vars(parser.parse_args()))
