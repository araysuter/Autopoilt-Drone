"""Authenticated training-only labels queried at the warmstarted policy's simulator states."""
import json
from pathlib import Path

import numpy as np
import torch

from .dense_stella import HISTORY_DATA_CONTRACT
from .prepare_gps_dataset import digest
from .real_slam_data import signature

CONTRACT = 'unified150-on-policy-expert-query-v1'
SEED_BASE = 4921000


def records(corpus_root, *, parent_sha256, bridge_sha256, vocabulary_sha256, forbidden_seeds):
    root = Path(corpus_root)
    manifest = root/'manifest.json'
    body = json.loads(manifest.read_bytes())
    if (body['contract'] != CONTRACT or body['status'] != 'complete'
            or body['parent_sha256'] != parent_sha256 or body['bridge_sha256'] != bridge_sha256
            or body['vocabulary_sha256'] != vocabulary_sha256 or len(body['episodes']) != 20
            or body.get('coverage', {}).get('training_family_count') != 20):
        raise ValueError('On-policy corpus contract or input fingerprints differ')
    seen, output = set(forbidden_seeds), []
    for row in body['episodes']:
        seed = row['seed']
        rid = f'onpolicy-{seed}'
        if (row['route_id'] != rid or seed in seen or not SEED_BASE <= seed < SEED_BASE + 20
                or row['split'] != 'train' or not 0 < row['takeover_step'] < row['n']):
            raise ValueError('Invalid on-policy route, training split, or supervision boundary')
        seen.add(seed)
        path = root / (rid + '.npz')
        before = signature(path)
        if digest(path) != row['sha256'] or signature(path) != before:
            raise ValueError(f'On-policy episode changed: {rid}')
        output.append(dict(row, path=path, signature=before, source='recovery', kind='recovery',
                           improved_correction=True, disturbed_launch=False, dataset_contract=HISTORY_DATA_CONTRACT))
    return output, digest(manifest)


def load(record, map_size):
    path = record['path']
    if map_size != 96 or signature(path) != record['signature']:
        raise ValueError('On-policy episode or map resolution changed')
    with np.load(path, allow_pickle=False) as a:
        images, states, actions = (a[k] for k in ('images','state','expert_actions'))
        packed, timestamps, prefix = a['packed_maps'], a['timestamps'], a['expert_mask']
        behavior = a['policy_actions']
    n = record['n']
    if (images.shape != (n,224,224,3) or images.dtype != np.uint8 or
            states.shape != (n,19) or states.dtype != np.float32 or not np.isfinite(states).all()
            or actions.shape != (n,3) or actions.dtype != np.float32 or not np.isfinite(actions).all()
            or np.max(abs(actions)) > 1.000001 or behavior.shape != actions.shape or not np.isfinite(behavior).all()
            or packed.shape != (n,3456) or packed.dtype != np.uint8 or timestamps.shape != (n,)
            or not np.allclose(timestamps,np.arange(n)/20,rtol=0,atol=1e-7)
            or prefix.dtype != np.bool_ or not np.array_equal(prefix,np.arange(n)>=record['takeover_step'])
            or signature(path) != record['signature']):
        raise ValueError('Malformed on-policy expert-labelled episode')
    maps = np.unpackbits(packed,axis=1,bitorder='little').reshape(n,3,96,96)
    return dict(images=torch.from_numpy(images), state=torch.from_numpy(states),
                maps=torch.from_numpy(maps), actions=torch.from_numpy(actions))


def seal(shards, destination, reference, catalog):
    """Seal independent training shards and annotate geometry-family coverage."""
    import hashlib
    import os
    from tempfile import TemporaryDirectory

    from .attitude_collection import atomic_json
    from .scene_suite import DIVERSE_FAMILIES

    destination = Path(destination)
    inputs = [json.loads((Path(shard)/'manifest.json').read_bytes()) for shard in shards]
    fixed = ('contract', 'source_sha256', 'steps', 'parent_sha256', 'bridge_sha256','vocabulary_sha256')
    base = {k: inputs[0][k] for k in fixed}
    if any(any(m[k] != v for k,v in base.items()) or m['status'] != 'complete' for m in inputs):
        raise ValueError('Incompatible correction shards')
    routes = {r['id']:r for r in json.loads(Path(catalog).read_bytes())['routes']}
    reference_blob = Path(reference).read_bytes()
    evaluation=json.loads(reference_blob)
    if not evaluation['complete'] or evaluation['partial'] or len(evaluation['flights'])!=60:
        raise ValueError('Expected a completed reference full60')
    collision_families = sorted({routes[f['route_id']]['family'] for f in evaluation['flights']
                                 if f['scenario']=='baseline' and f['status']=='collision'})
    package = Path(__file__).parent
    source_names = ('improved_correction_collect', 'catalog_collection', 'hold_collection',
                    'catalog_replay', 'attitude_sim', 'planner_sim', 'sim', 'outdoor_env',
                    'velocity_control', 'scene_suite', 'scenes', 'visual_slam', 'dense_stella',
                    'stella_anchor_pilot', 'real_slam_model', 'simulator_gps',
                    'simulator_goal_velocity', 'simulator_goal_history')
    source_hashes = {name: digest(package / (name + '.py')) for name in source_names}
    if source_hashes['improved_correction_collect'] != base['source_sha256']:
        raise ValueError('Sealing must use the collector source snapshot')
    rows = []
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged=Path(tmp)/'bank'
        staged.mkdir()
        for path, manifest in zip(shards,inputs,strict=True):
            for supplied in manifest['episodes']:
                row=dict(supplied)
                src=Path(path)/(row['route_id']+'.npz')
                if digest(src)!=row['sha256']:
                    raise ValueError('Correction shard archive differs')
                with np.load(src,allow_pickle=False) as a:
                    status,mask=a['tracking'],a['expert_mask']
                    if status.shape!=(row['n'],) or not np.isin(status,['lost','initializing','tracked']).all():
                        raise ValueError('Unexpected tracking trace')
                    tracked=status=='tracked'
                    # Count only loss after actual acquisition, irrespective of whether the mapper
                    # reported initialization or lost status before its first confirmed track.
                    loss=(status=='lost') & np.maximum.accumulate(tracked)
                    row.update(post_acquisition_loss_frames=int(loss.sum()),
                               supervised_post_acquisition_loss_frames=int((loss & mask).sum()),
                               post_acquisition_loss_events=int((loss & ~np.r_[False,loss[:-1]]).sum()),
                               never_initialized=not bool(tracked.any()))
                os.link(src,staged/src.name)
                rows.append(row)
        rows.sort(key=lambda r:r['seed'])
        if ([r['seed'] for r in rows] != list(range(SEED_BASE,SEED_BASE+20))
                or [r['family'] for r in rows]!=list(DIVERSE_FAMILIES)
                or not set(collision_families)<=set(r['family'] for r in rows)):
            raise ValueError('Training-only sibling family coverage incomplete')
        result=dict(**base,simulator_only=True,status='complete',episodes=rows,
                    collection_sources=source_hashes, label_source=inputs[0]['label_source'],coverage=dict(
                        reference_sha256=hashlib.sha256(reference_blob).hexdigest(),
                        baseline_collision_families=collision_families, training_family_count=len(rows)),
                    shards=[digest(Path(s)/'manifest.json') for s in shards])
        atomic_json(staged/'manifest.json',result)
        if destination.exists():
            if digest(destination/'manifest.json') != digest(staged/'manifest.json'):
                raise ValueError('Existing sealed correction corpus differs')
        else:
            staged.rename(destination)
    return digest(destination/'manifest.json')

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Seal all twenty training-only correction families.')
    parser.add_argument('--shards', nargs='+', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, required=True)
    args = parser.parse_args()
    print(seal(args.shards, args.destination, args.reference, args.catalog))
