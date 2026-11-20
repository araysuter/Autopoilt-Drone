#!/usr/bin/env python3
"""Validate and archive the approved simulator-only Stella VSLAM corpus.

Validation is the default. Publication requires explicit flags. Upload creates the fixed private dataset
repository if absent; it never changes an existing repository's visibility. Credentials use HF's normal
local authentication and are not written to this dataset.
"""
from __future__ import annotations
import argparse
import io
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

spec = importlib.util.spec_from_file_location('backup_base', Path(__file__).with_name('backup-dataset-hf.py'))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
SUITE = 'approved363-visualslam-v1'
REPO = 'araysuter/Drone-Approved363-VisualSLAM'
COUNTS = {'train': 203, 'validation': 140, 'development': 20}
CONTRACT = 'catalog-stella-velocity-v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_public_metadata(value):
    """Reject credential-like fields and machine-local paths before staging."""
    if isinstance(value, dict):
        for key, child in value.items():
            require(not re.fullmatch(r'(?:access[_-]?token|refresh[_-]?token|hf[_-]?token|password|secret|credentials?|api[_-]?key)', str(key), re.I), 'Sensitive metadata field forbidden')
            check_public_metadata(child)
    elif isinstance(value, list):
        for child in value:
            check_public_metadata(child)
    elif isinstance(value, str):
        require(not re.search(r'(?:^|[\s=])(?:/Users/|/Volumes/|/private/|/home/|/tmp/)', value), 'Machine-local path forbidden in metadata')
        require(not re.search(r'\bhf_[A-Za-z0-9]{20,}\b', value), 'Credential-like value forbidden')


def validate(catalog, roots, native_runtime=None, *, profile='v1', source_root=None):
    require(profile in ('v1', 'v2'), 'Unknown archive profile')
    source_root = Path(source_root).resolve(strict=True) if source_root else None
    if profile == 'v2':
        require(source_root is not None, 'V2 requires its frozen source root')
        sys.path.insert(0, str(source_root))
        from drone_nav.hold_collection import HOLD_CONFIG, verify_hold
        from drone_nav.hold_replay import SOURCE_NAMES
    contract = CONTRACT if profile == 'v1' else 'catalog-stella-goalhold-velocity-v2'
    replay_version = 'causal-camera-replay-v1' if profile == 'v1' else 'causal-held-camera-replay-v2'
    catalog = Path(catalog).resolve(strict=True)
    catalog_hash = base.digest(catalog)
    approved = base.read_object(catalog)
    check_public_metadata(approved)
    require(approved.get('counts', {}).get('complete') is True, 'Catalog review is incomplete')
    routes = approved.get('routes', [])
    require(len(routes) == 363 and len({r['id'] for r in routes}) == 363, 'Catalog must contain 363 distinct routes')
    by_id = {r['id']: r for r in routes}
    result, seen = {}, set()
    shared_source_hashes = None
    receipt = None
    if native_runtime is not None:
        receipt = base.read_object(Path(native_runtime))
        check_public_metadata(receipt)
        require(receipt.get('schema') == 'stella-native-runtime-sha256-v1' and receipt.get('architecture') == 'arm64', 'Invalid native runtime receipt')
        libraries = receipt.get('libraries')
        require(isinstance(libraries, dict) and libraries and all(isinstance(k,str) and Path(k).name == k and re.fullmatch(r'[0-9a-f]{64}', v or '') for k,v in libraries.items()), 'Invalid native runtime libraries')
    for split, count in COUNTS.items():
        root, marker = base.manifest_location(roots[split])
        manifest = base.read_object(marker)
        check_public_metadata(manifest)
        require(manifest.get('schema') == contract or manifest.get('schema_version') == contract or manifest.get('contract') == contract, 'Wrong collection contract')
        require(manifest.get('status') == 'complete' and manifest.get('split') == split and manifest.get('physics_only') is False and manifest.get('replay_version') == replay_version and manifest.get('replay_realtime') is True, 'Incomplete, physics-only, or wrong split')
        require(isinstance(manifest.get('stella'), dict) and all(re.fullmatch(r'[0-9a-f]{64}', manifest['stella'].get(k, '')) for k in ('bridge_sha256', 'vocabulary_sha256')), 'Missing Stella engine provenance')
        require(manifest.get('mapper_config') == {'reset_after_tracking_loss_seconds': 1., 'tracking_confirmation_frames': 3, 'fixed_initializer_seed': True} and manifest.get('camera', {}).get('initialization_anchor_seconds') == 2., 'Replay mapper configuration differs')
        require(manifest.get('catalog_sha256') == catalog_hash, 'Catalog hash differs')
        if receipt is not None: require(all(receipt.get(k) == manifest['stella'][k] for k in ('bridge_sha256', 'vocabulary_sha256')), 'Native receipt differs from replay engine')
        if profile == 'v2':
            require(manifest.get('goal_hold') == HOLD_CONFIG, 'Wrong goal-hold configuration')
            source_hashes = manifest.get('source_hashes', {})
            require(set(source_hashes) == set(SOURCE_NAMES) and all(re.fullmatch(r'[0-9a-f]{64}', source_hashes.get(name, '')) for name in SOURCE_NAMES), 'Missing v2 source hashes')
            if shared_source_hashes is None:
                shared_source_hashes = source_hashes
            require(source_hashes == shared_source_hashes, 'Split source hashes differ')
            for name, digest in source_hashes.items():
                require(base.digest(source_root/'drone_nav'/name) == digest, 'Replay source differs from the archiver checkout: '+name)
        require(not manifest.get('failures'), 'Failed attempts cannot be published as completed flights')
        episodes, plan = manifest.get('episodes', []), manifest.get('plan', [])
        require(len(episodes) == count and len(plan) == count, 'Split count differs')
        plan_by_id = {x['route_id']: x for x in plan}
        require(len(plan_by_id) == count, 'Duplicate route in plan')
        files = [base.source_record(root, 'manifest.json')]
        coverage = {'slam_qualified': 0, 'cold_start_sample': 0, 'tracked_frames': 0, 'total_frames': 0, 'tracking_degraded': 0}
        for episode in episodes:
            route_id = episode['route_id']
            require(route_id not in seen and route_id in plan_by_id and route_id in by_id, 'Duplicate or unknown route')
            seen.add(route_id)
            route, item = by_id[route_id], plan_by_id[route_id]
            require(route['split'] == split and item['split'] == split and episode['split'] == split, 'Route split mismatch')
            require(route.get('review', {}).get('status') == 'approved' and item.get('review_revision') == route['review'].get('revision'), 'Route approval differs')
            require(all(item[k] == route[k] for k in ('seed', 'family', 'scenario')) and item.get('training_eligible') == (split == 'train') and item.get('original_training_eligible') == route.get('trainingEligible'), 'Plan differs from approved catalog')
            require(all(episode[k] == item[k] for k in ('seed', 'family', 'scenario', 'training_eligible', 'original_training_eligible', 'review_revision')), 'Episode differs from route plan')
            require(episode.get('directory') == route_id, 'Flight directory differs from route identity')
            require(type(item.get('training_eligible')) is bool and item.get('review_revision') is not None, 'Missing eligibility or review revision')
            n = episode['n']
            require(type(n) is int and n > 0, 'Empty flight')
            for name, checksum in [('data.npz', episode['sha256']), ('qa.npz', episode['qa_sha256'])]:
                files.append(base.source_record(root, episode['directory'] + '/' + name, checksum))
            with np.load(files[-2]['_source'], allow_pickle=False) as data:
                shapes = {'frames': (n,224,224,3), 'slam_raster': (n,3,224,224), 'timestamps': (n,), 'actions': (n,3), 'state': (n,13), 'slam_status': (n,), 'slam_frame_jpeg_offsets': (n+1,)}
                require(set(data.files) == set(shapes) | {'slam_frame_jpeg_bytes'}, 'Unexpected learner arrays')
                for key, shape in shapes.items():
                    arr = data[key]
                    require(arr.shape == shape, 'Incorrect array shape')
                    if key in ('frames','slam_raster'): require(arr.dtype == np.uint8, 'Incorrect image dtype')
                    if key == 'timestamps': require(arr.dtype == np.float64 and np.isfinite(arr).all() and np.allclose(arr, np.arange(n)/20, rtol=0, atol=1e-7), 'Invalid 20 Hz timestamps')
                    if key in ('actions','state'): require(arr.dtype == np.float32 and np.isfinite(arr).all(), 'Invalid numeric array')
                    if key == 'actions': require((np.abs(arr) <= 1).all(), 'Action outside normalized bounds')
                    if key == 'slam_status': require(arr.dtype.kind == 'U' and np.isin(arr, ('initializing', 'tracked', 'lost')).all(), 'Invalid SLAM status')
                statuses = data['slam_status']
                tracked = int(np.count_nonzero(statuses == 'tracked'))
                first = int(np.flatnonzero(statuses == 'tracked')[0]) if tracked else None
                run = longest = 0
                for status in statuses[first:] if first is not None else []:
                    run = 0 if status == 'tracked' else run + 1
                    longest = max(longest, run)
                qualified = tracked >= 8 and tracked / n >= .35 and longest / 20 <= 2.
                require(episode.get('tracked_frames') == tracked and np.isclose(episode.get('tracked_fraction', -1), tracked / n) and episode.get('first_tracked_frame') == first, 'Tracking coverage differs')
                require(episode.get('longest_consecutive_tracking_loss_s') == (longest / 20 if tracked else None), 'Tracking loss differs')
                require(episode.get('slam_qualified') is qualified, 'SLAM qualification differs')
                cold = not qualified and episode['scenario'] in ('cross-track-late-correction', 'near-goal-overshoot') and episode.get('path_length_m', float('inf')) <= 1.15 and n <= 80
                require(episode.get('cold_start_sample') is cold, 'Cold-start qualification differs')
                require(episode.get('physics_qualified') is True and episode.get('tracking_degraded') is (not (qualified or cold)), 'Physical or degraded qualification differs')
                require(all(re.fullmatch(r'[0-9a-f]{64}', episode.get('raw_capture', {}).get(k, '')) for k in ('manifest_sha256','data_sha256','qa_sha256')), 'Raw capture provenance missing')
                coverage['tracking_degraded'] += int(episode['tracking_degraded'])
                coverage['slam_qualified'] += int(qualified)
                coverage['cold_start_sample'] += int(cold)
                coverage['tracked_frames'] += tracked
                coverage['total_frames'] += n
                jpeg = data['slam_frame_jpeg_bytes']
                offsets = data['slam_frame_jpeg_offsets']
                require(jpeg.ndim == 1 and jpeg.dtype == np.uint8 and offsets.dtype == np.int64 and offsets[0] == 0 and offsets[-1] == len(jpeg) and (np.diff(offsets) > 4).all(), 'Invalid packed native JPEGs')
                from PIL import Image
                for index in sorted({0, n//2, n-1}):
                    a,b = int(offsets[index]), int(offsets[index+1])
                    with Image.open(io.BytesIO(jpeg[a:b].tobytes())) as image:
                        require(image.mode == 'RGB' and image.size == (manifest['camera']['width'], manifest['camera']['height']), 'JPEG camera calibration differs')
                        decoded = np.asarray(image.resize((224,224), Image.Resampling.LANCZOS), dtype=np.uint8)
                    require(np.array_equal(decoded, data['frames'][index]), 'Policy RGB differs from native JPEG')
                require(all(jpeg[a] == 255 and jpeg[a+1] == 216 and jpeg[b-2] == 255 and jpeg[b-1] == 217 for a,b in zip(offsets[:-1],offsets[1:])), 'Invalid JPEG boundaries')
                require(not any(np.any(frame) for frame, status in zip(data['slam_raster'], data['slam_status']) if status != 'tracked'), 'Stale raster on untracked frame')
            with np.load(files[-1]['_source'], allow_pickle=False) as qa:
                qa_fields = {'physics_state', 'smoothed_xy', 'attitude_setpoints', 'slam_metrics', 'slam_camera_position', 'slam_camera_rotation', 'timestamps', 'slam_map_lineage', 'slam_live_cadence_ms'}
                if profile == 'v2': qa_fields |= {'goal_hold_steps', 'goal_distance_m', 'horizontal_speed_m_s'}
                require(set(qa.files) == qa_fields, 'Unexpected QA arrays')
                require(qa['slam_camera_position'].shape == (n, 3) and qa['slam_camera_rotation'].shape == (n, 3, 3) and qa['slam_metrics'].shape == (n, 3) and np.allclose(qa['timestamps'], np.arange(n)/20, rtol=0, atol=1e-7), 'Misaligned camera QA')
                require(qa['slam_map_lineage'].shape == (n,) and qa['slam_map_lineage'].dtype == np.int32 and qa['slam_live_cadence_ms'].shape == (n,2) and qa['slam_live_cadence_ms'].dtype == np.float64 and np.isfinite(qa['slam_live_cadence_ms']).all(), 'Invalid causal replay QA')
                for key in qa.files: require(not qa[key].dtype.hasobject, 'Object QA array forbidden')
                if profile == 'v2':
                    with np.load(files[-2]['_source'], allow_pickle=False) as held_data:
                        verify_hold(held_data, qa, episode)
                path = qa['smoothed_xy']
                require(path.ndim == 2 and path.shape[1] == 2 and len(path) >= 2 and np.isfinite(path).all() and np.isclose(np.linalg.norm(np.diff(path, axis=0), axis=1).sum(), episode['path_length_m']), 'QA path length differs')
        result[split] = {'root':root, 'files':files, 'episodes':count, 'coverage':coverage}
    require(seen == set(by_id), 'Catalog coverage differs')
    return result, catalog_hash


def prepare(splits, catalog, catalog_hash, staging, native_runtime=None, *, profile='v1', source_root=None):
    require(profile in ('v1', 'v2'), 'Unknown archive profile')
    suite = SUITE if profile == 'v1' else 'approved363-visualslam-v2'
    staging = Path(staging).expanduser()
    require(not staging.is_symlink(), 'Symlinked staging forbidden')
    staging = staging.resolve()
    require(all(not staging.is_relative_to(v['root']) and not v['root'].is_relative_to(staging) for v in splits.values()), 'Staging overlaps source')
    staging.mkdir(parents=True, exist_ok=True)
    identity = {'suite':suite, 'catalog_sha256':catalog_hash, 'splits':{k:{'episodes':v['episodes'], 'coverage':v['coverage'], 'manifest_sha256':base.digest(v['root']/'manifest.json')} for k,v in splits.items()}}
    if native_runtime is not None: identity['native_runtime_sha256'] = base.digest(native_runtime)
    plan = staging/'dataset-plan.json'
    if plan.exists(): require(not plan.is_symlink() and base.read_object(plan) == identity, 'Staging identity differs')
    else:
        require(not any(staging.iterdir()), 'New staging directory must be empty')
        base.atomic_json(plan, identity)
    sources = [('approved-routes.json', Path(catalog), catalog_hash)]
    for split, value in splits.items():
        sources.extend((split+'/'+r['path'],r['_source'],r['sha256']) for r in value['files'])
    if profile == 'v2':
        require(source_root is not None, 'V2 requires its frozen source root')
        source_hashes = base.read_object(splits['train']['root']/'manifest.json')['source_hashes']
        for name, digest in sorted(source_hashes.items()):
            sources.append(('source/drone_nav/'+name, Path(source_root)/'drone_nav'/name, digest))
    if native_runtime is not None: sources.append(('native-runtime-sha256.json', Path(native_runtime), identity['native_runtime_sha256']))
    card = 'APPROVED_SLAM_DATASET_CARD.md' if profile == 'v1' else 'APPROVED_SLAM_V2_DATASET_CARD.md'
    sources.append(('README.md', Path(__file__).resolve().parents[1]/'docs'/card, None))
    rows=[]
    for name, source, expected in sources:
        target=staging/name
        require(not any(p.is_symlink() for p in (target,*target.parents) if p == staging or p.is_relative_to(staging)), 'Symlinked staging forbidden')
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            tmp=target.with_name(target.name+'.copying')
            require(not tmp.is_symlink(), 'Symlinked temporary file forbidden')
            shutil.copyfile(source,tmp)
            require(base.digest(tmp)==(expected or base.digest(source)), 'Copied file checksum differs')
            tmp.replace(target)
        digest=base.digest(target)
        require(digest==(expected or base.digest(source)) and base.digest(source)==digest, 'Existing file or source checksum differs')
        rows.append({'path':name,'bytes':target.stat().st_size,'sha256':digest})
    manifest={**identity,'status':'complete','files':rows,'upload_bytes':sum(r['bytes'] for r in rows)}
    marker=staging/'backup-manifest.json'
    encoded=base.encoded(manifest)
    if marker.exists(): require(not marker.is_symlink() and marker.read_bytes()==encoded, 'Completion marker differs')
    else: marker.write_bytes(encoded)
    return 'datasets/'+suite+'/'+base.digest(marker),manifest


def upload(staging,prefix,manifest, *, profile='v1'):
    require(profile in ('v1', 'v2'), 'Unknown archive profile')
    if profile == 'v2':
        require(manifest.get('suite') == 'approved363-visualslam-v2', 'V2 publication requires the v2 suite')
    from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd
    api=HfApi()
    # Explicit --upload authorizes creating this fixed dataset repository.
    if profile == 'v1':
        api.create_repo(repo_id=REPO, repo_type='dataset', private=True, exist_ok=True)
    require(api.repo_info(REPO,repo_type='dataset').private is True, 'Dataset repository must be private')
    staging,marker=base.verify_prepared(staging,prefix,manifest)
    rows=manifest['files']+[{'path':'backup-manifest.json','bytes':marker.stat().st_size,'sha256':base.digest(marker)}]
    remote=set(api.list_repo_files(REPO,repo_type='dataset'))
    expected={prefix+'/'+r['path'] for r in rows}
    actual={p for p in remote if p.startswith(prefix+'/')}
    require(actual <= expected, 'Unexpected files in immutable prefix')
    marker_path=prefix+'/backup-manifest.json'
    require(marker_path not in actual or actual==expected, 'Remote completion marker without all payloads')
    with tempfile.TemporaryDirectory(prefix='slam-hf-verify-', dir=Path(staging).parent if profile == 'v2' else None) as tmp:
        # Each batch is committed once; all payloads are restored and hashed
        # before the completion marker is sent in its own final commit.
        for offset in range(0, len(rows)-1, 8):
            group=rows[offset:min(offset+8,len(rows)-1)]
            missing=[row for row in group if prefix+'/'+row['path'] not in actual]
            if missing:
                require(api.repo_info(REPO,repo_type='dataset').private is True, 'Repository is no longer private')
                api.create_commit(repo_id=REPO, repo_type='dataset', commit_message='Archive simulator flight batch',
                    operations=[CommitOperationAdd(path_in_repo=prefix+'/'+row['path'], path_or_fileobj=str(base.safe_file(staging,row['path']))) for row in missing])
            for row in group:
                path=prefix+'/'+row['path']
                restored=hf_hub_download(repo_id=REPO,repo_type='dataset',filename=path,local_dir=tmp,force_download=True)
                require(Path(restored).stat().st_size==row['bytes'] and base.digest(restored)==row['sha256'], 'Remote restore checksum differs')
                Path(restored).unlink()
        require(api.repo_info(REPO,repo_type='dataset').private is True, 'Repository is no longer private')
        if marker_path not in actual:
            api.create_commit(repo_id=REPO, repo_type='dataset', commit_message='Complete simulator dataset archive',
                operations=[CommitOperationAdd(path_in_repo=marker_path, path_or_fileobj=str(marker))])
        info=api.repo_info(REPO,repo_type='dataset')
        require(info.private is True and re.fullmatch(r'[0-9a-f]{40}', info.sha or ''), 'Private immutable revision unavailable')
        revision=info.sha
        restored=hf_hub_download(repo_id=REPO,repo_type='dataset',filename=marker_path,revision=revision,local_dir=tmp,force_download=True)
        require(base.digest(restored)==base.digest(marker), 'Remote completion marker checksum differs at immutable revision')
        # Reverify every object at the pinned revision, not the moving branch.
        for row in manifest['files']:
            restored=hf_hub_download(repo_id=REPO,repo_type='dataset',filename=prefix+'/'+row['path'],revision=revision,local_dir=tmp,force_download=True)
            require(Path(restored).stat().st_size==row['bytes'] and base.digest(restored)==row['sha256'], 'Pinned revision payload checksum differs')
            Path(restored).unlink()
        version_url=f'https://huggingface.co/datasets/{REPO}/tree/{revision}/{prefix}'
        # Preserve any existing homepage verbatim, including user-authored cards.
        homepage='existing_preserved'
        if profile == 'v1' and 'README.md' not in api.list_repo_files(REPO,repo_type='dataset',revision=revision):
            card=(Path(__file__).resolve().parents[1]/'docs/APPROVED_SLAM_DATASET_CARD.md').read_text()
            card += f'\n\n[Browse the verified immutable dataset version]({version_url})\n'
            api.create_commit(repo_id=REPO,repo_type='dataset',commit_message='Add dataset homepage',parent_commit=revision,
                operations=[CommitOperationAdd(path_in_repo='README.md',path_or_fileobj=card.encode())])
            homepage='created'
    require(api.repo_info(REPO,repo_type='dataset').private is True, 'Repository privacy changed after publication')
    return {'status':'complete_restore_verified','repo':REPO,'prefix':prefix,'revision':revision,'version_url':version_url,'homepage':homepage}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,required=True)
    for split in COUNTS: p.add_argument('--'+split,type=Path,required=True)
    p.add_argument('--staging',type=Path)
    p.add_argument('--native-runtime',type=Path,help='Verified native runtime SHA256 receipt to preserve')
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--publish-nas',action='store_true')
    p.add_argument('--upload',action='store_true')
    a=p.parse_args()
    if (a.prepare or a.publish_nas or a.upload) and not a.staging: p.error('Publication requires --staging')
    try:
        splits,h=validate(a.catalog,{k:getattr(a,k) for k in COUNTS},a.native_runtime)
        result={'action':'validated','episodes':COUNTS,'coverage':{k:v['coverage'] for k,v in splits.items()},'catalog_sha256':h}
        if a.prepare or a.publish_nas or a.upload:
            prefix,manifest=prepare(splits,a.catalog,h,a.staging,a.native_runtime)
            result.update(action='prepared',prefix=prefix,bytes=manifest['upload_bytes'])
            if a.publish_nas:
                require(os.path.ismount('/Volumes/ML_Checkpoints'), 'Expected NAS volume is not mounted')
                result['nas']=base.publish_nas(a.staging,Path('/Volumes/ML_Checkpoints/drone-model'),prefix,manifest)
            if a.upload: result['hf']=upload(a.staging,prefix,manifest)
        print(json.dumps(result,sort_keys=True))
    except ValueError as e:
        print('Validation failed: '+str(e),file=sys.stderr)
        return 1
    except Exception:
        print('Validation or publication failed; check source, mount and authentication. Credentials withheld.',file=sys.stderr)
        return 1
    return 0

if __name__=='__main__': raise SystemExit(main())
