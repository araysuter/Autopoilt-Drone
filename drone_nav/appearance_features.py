"""Audited material-only compatibility around unchanged frozen RGB caches.

The original recovery cache implementation and headers stay intact. New RGB is
encoded through that implementation; this sidecar binds its exact source,
material assignment, encoder, and a batch1 live-feature parity check. Canonical
metadata views are in-memory comparison objects, never rewritten cache headers.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from .recovery_features import (build_recovery_feature_cache, validate_recovery_cache,
    sha256, _canonical, _json, _paths, _read_ref, _source_ref)

SCHEMA = 'planner-material-feature-cache-v1'
COMPATIBILITY = 'appearance-version-only-fixed-dynamics-camera-state-actions-v1'
PARITY_SCHEMA = 'material-rgb-cached-live-feature-parity-v1'
MATERIAL_CONTRACT = 'planner-material-dagger-dataset-v1'


def implementation_sha256():
    root = Path(__file__).resolve().parent
    return _canonical({'appearance_features.py': sha256(root / 'appearance_features.py'),
        'scripts/cache-appearance-features.py': sha256(root.parent / 'scripts/cache-appearance-features.py')})


def _load_material_manifest(path, *, check_hashes=True, require_complete=True):
    from .material_collection import validate_material_manifest
    return validate_material_manifest(path, check_hashes=check_hashes, require_complete=require_complete)


def _profile():
    from .material_profile import PROFILE_VERSION, profile_metadata, material_assignment
    return PROFILE_VERSION, profile_metadata(), material_assignment


def _canonical_environment(environment, profile_version):
    from .planner_sim import planner_settings
    expected = planner_settings('diverse20-v1')
    if environment.get('appearance_version') != profile_version:
        raise ValueError('material environment appearance_version differs from declared profile')
    canonical = {**environment, 'appearance_version': expected['appearance_version']}
    if canonical != expected:
        raise ValueError('material compatibility permits only appearance_version; physics/camera/state/action metadata changed')
    return canonical, [{'field': 'appearance_version', 'original': expected['appearance_version'],
                        'actual': profile_version}]


def _material_provenance(source):
    version, profile, assignment = _profile()
    if source.get('material_dataset_contract') != MATERIAL_CONTRACT or source.get('material_profile_version') != version:
        raise ValueError('unsupported material dataset contract/profile')
    config = source['collection']
    for key in ('material_dataset_contract', 'material_profile_version', 'material_source_hashes'):
        if source.get(key) != config.get(key):
            raise ValueError('material manifest/config provenance differs')
    hashes = source.get('material_source_hashes')
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('material source hashes are required')
    for name, digest in hashes.items():
        if (not isinstance(name, str) or Path(name).name != name or not isinstance(digest, str)
                or len(digest) != 64 or any(char not in '0123456789abcdef' for char in digest)):
            raise ValueError('invalid material source identity')
        current = Path(__file__).parent / name
        if not current.is_file() or sha256(current) != digest:
            raise ValueError('material implementation source SHA256 differs')
    environment = config['environment_metadata']
    canonical, differences = _canonical_environment(environment, version)
    episodes = []
    seen_seeds = set()
    for episode in source['episodes']:
        appearance_seed = episode.get('appearance_seed')
        if type(appearance_seed) is not int or appearance_seed < 0 or appearance_seed in seen_seeds:
            raise ValueError('material episodes require distinct nonnegative appearance seeds')
        seen_seeds.add(appearance_seed)
        material = episode.get('material_assignment')
        expected_material = assignment(appearance_seed)
        if (material != expected_material or _canonical(material) != episode.get('materials_sha256')
                or episode.get('material_profile_version') != version
                or episode.get('material_source_hashes') != hashes):
            raise ValueError('material assignment/profile/palette SHA256 differs')
        planned = episode['flight_plan_item']
        for key in ('appearance_seed', 'material_profile_version', 'materials_sha256'):
            if planned.get(key) != episode.get(key):
                raise ValueError('material episode differs from immutable appearance plan')
        episodes.append({'episode_id': episode['episode_id'], 'scene_id': episode['scene_id'],
            'scene_group_id': episode['scene_group_id'], 'seed': episode['seed'], 'n': episode['n'],
            'appearance_seed': appearance_seed, 'materials_sha256': episode['materials_sha256'],
            'rgb_array_sha256': episode['hashes']['frames']})
    return {'material_dataset_contract': MATERIAL_CONTRACT, 'material_profile_version': version,
            'material_profile': profile, 'material_profile_sha256': _canonical(profile),
            'material_source_hashes': hashes, 'base_source_hashes': source['source_hashes'],
            'actual_environment_metadata': environment, 'canonical_environment_metadata': canonical,
            'allowed_metadata_differences': differences, 'episodes': episodes}


def _feature_parity(base_path, base, source_path, source, encode_frames, max_frames=8):
    """Compare stored batch128 features against actual new-RGB batch1 features."""
    samples, accepted = [], True
    for cached, raw in zip(base['episodes'], source['episodes']):
        if len(samples) >= max_frames:
            break
        rgb_path = source_path.parent / raw['frames']
        if sha256(rgb_path) != raw['hashes']['frames']:
            raise ValueError('actual new RGB SHA256 differs before live-feature parity')
        frames = np.load(rgb_path, mmap_mode='r', allow_pickle=False)
        features = np.load(base_path.parent / cached['features'], mmap_mode='r', allow_pickle=False)
        # Cover both a prefix and a later observation from several appearances.
        rows = sorted(set((0, min(raw['n'] - 1, 15), raw['n'] - 1)))
        for row in rows:
            if len(samples) >= max_frames:
                break
            pixels = np.array(frames[row:row + 1], copy=True)
            live = np.asarray(encode_frames(pixels))
            if live.dtype != np.float32 or live.shape != (1, 3840) or not np.isfinite(live).all():
                raise ValueError('live feature parity requires finite FP32[1,3840]')
            cached_feature = np.asarray(features[row:row + 1])
            error = float(np.max(np.abs(live - cached_feature)))
            matches = bool(np.allclose(live, cached_feature, rtol=1e-4, atol=1e-5))
            accepted &= matches
            samples.append({'episode_id': raw['episode_id'], 'row': row, 'matches': matches,
                'max_abs_error': error, 'rgb_array_sha256': raw['hashes']['frames'],
                'rgb_sample_sha256': hashlib.sha256(pixels.tobytes()).hexdigest(),
                'cached_features_array_sha256': cached['hashes']['features'],
                'live_features_sha256': hashlib.sha256(live.tobytes()).hexdigest()})
    if not samples:
        raise ValueError('material live-feature parity needs completed observations')
    return {'schema_version': PARITY_SCHEMA, 'accepted': accepted,
            'base_cache_ref': _source_ref(base_path), 'raw_source_ref': _source_ref(source_path),
            'parent_checkpoint_sha256': base['parent_checkpoint_sha256'], 'encoder_sha256': base['encoder_sha256'],
            'appearance_cache_implementation_sha256': implementation_sha256(), 'device': base['device'],
            'atol': 1e-5, 'rtol': 1e-4, 'samples': samples,
            'max_abs_error': max(sample['max_abs_error'] for sample in samples)}


def build_material_feature_cache(source_manifest, output_dir, encode_frames, *, parent_checkpoint,
                                 expected_parent_sha256, encoder_sha256, teacher_quality_report,
                                 expected_source_manifest_sha256, teacher_quality_report_sha256,
                                 batch_size=128, max_seconds=300., device='mps', _test_mode=False,
                                 progress_callback=None):
    """Encode actual material RGB and publish a verified sidecar, never feature noise."""
    raw_ref = _source_ref(source_manifest, expected_source_manifest_sha256)
    raw_path = Path(raw_ref['path'])
    source = _load_material_manifest(raw_path, check_hashes=False)
    if not _test_mode and source.get('production_eligible') is not True:
        raise ValueError('production feature caching rejects test-only material data')
    provenance = _material_provenance(source)
    base_path = build_recovery_feature_cache(raw_path, output_dir, encode_frames,
        parent_checkpoint=parent_checkpoint, expected_parent_sha256=expected_parent_sha256,
        encoder_sha256=encoder_sha256, teacher_quality_report=teacher_quality_report,
        expected_source_manifest_sha256=expected_source_manifest_sha256,
        teacher_quality_report_sha256=teacher_quality_report_sha256, batch_size=batch_size,
        max_seconds=max_seconds, device=device, _test_mode=_test_mode, progress_callback=progress_callback)
    base = validate_recovery_cache(base_path, require_complete=False)
    sidecar = base_path.parent / 'appearance-cache.json'
    parity_ref = None
    if base['status'] == 'complete':
        parity = _feature_parity(base_path, base, raw_path, source, encode_frames)
        parity_path = base_path.parent / 'appearance-feature-parity.json'
        _json(parity_path, parity)
        if not parity['accepted']:
            raise ValueError(f'cached/live actual-RGB features differ; max_abs_error={parity["max_abs_error"]}')
        parity_ref = _source_ref(parity_path)
    value = {'schema_version': SCHEMA, 'compatibility_contract': COMPATIBILITY,
        'status': base['status'], 'base_cache_ref': _source_ref(base_path), 'raw_source_ref': raw_ref,
        'appearance_cache_implementation_sha256': implementation_sha256(),
        'base_cache_implementation_sha256': base['cache_implementation_sha256'],
        'parent_checkpoint_sha256': base['parent_checkpoint_sha256'], 'encoder_sha256': base['encoder_sha256'],
        'teacher_contract': base['teacher_contract'], 'teacher_source_sha256': base['teacher_source_sha256'],
        'teacher_quality_report_sha256': base['teacher_quality_report_sha256'],
        'material_provenance': provenance, 'parity_report_ref': parity_ref}
    _json(sidecar, value)
    validate_material_feature_cache(sidecar, require_complete=base['status'] == 'complete')
    return sidecar


def validate_material_feature_cache(path, *, check_hashes=True, require_complete=True):
    path = Path(path).resolve()
    sidecar = json.loads(path.read_text())
    if (sidecar.get('schema_version') != SCHEMA or sidecar.get('compatibility_contract') != COMPATIBILITY
            or sidecar.get('appearance_cache_implementation_sha256') != implementation_sha256()):
        raise ValueError('material feature cache contract/implementation differs')
    base_path, _ = _read_ref(sidecar['base_cache_ref'])
    base = validate_recovery_cache(base_path, check_hashes=check_hashes, require_complete=require_complete)
    raw_path, _ = _read_ref(sidecar['raw_source_ref'])
    source = _load_material_manifest(raw_path, check_hashes=check_hashes)
    if base['source_ref'] != sidecar['raw_source_ref'] or base['source_name'] != 'dagger':
        raise ValueError('material feature cache must encode its actual new raw DAgger RGB')
    if sidecar['status'] != base['status'] or sidecar['material_provenance'] != _material_provenance(source):
        raise ValueError('material profile/RGB/source provenance differs')
    for key in ('parent_checkpoint_sha256', 'encoder_sha256', 'teacher_contract', 'teacher_source_sha256', 'teacher_quality_report_sha256'):
        if sidecar[key] != base[key]:
            raise ValueError(f'material cache {key} differs from verified frozen cache')
    if sidecar['base_cache_implementation_sha256'] != base['cache_implementation_sha256']:
        raise ValueError('base recovery cache implementation changed')
    if base['source_environment_metadata'] != sidecar['material_provenance']['actual_environment_metadata']:
        raise ValueError('material RGB cache appearance environment differs')
    if base['status'] == 'complete':
        _, parity = _read_ref(sidecar['parity_report_ref'])
        if (parity.get('schema_version') != PARITY_SCHEMA or parity.get('accepted') is not True
                or parity.get('base_cache_ref') != sidecar['base_cache_ref']
                or parity.get('raw_source_ref') != sidecar['raw_source_ref']
                or parity.get('appearance_cache_implementation_sha256') != implementation_sha256()
                or parity.get('encoder_sha256') != base['encoder_sha256'] or not parity.get('samples')
                or any(sample.get('matches') is not True for sample in parity['samples'])):
            raise ValueError('material cache lacks accepted cached/live actual-RGB feature parity')
    return sidecar


def validated_appearance_manifest(path, *, check_hashes=True):
    """Return an explicit canonical comparison COPY, retaining actual provenance."""
    path = Path(path).resolve()
    header = json.loads(path.read_text())
    sidecar = None
    if header.get('schema_version') == SCHEMA:
        sidecar = validate_material_feature_cache(path, check_hashes=check_hashes)
        base_path = Path(sidecar['base_cache_ref']['path'])
    else:
        base_path = path
        base = validate_recovery_cache(base_path, check_hashes=check_hashes)
        _, raw = _read_ref(base['source_ref'])
        if raw.get('material_dataset_contract') is not None:
            raise ValueError('new material RGB requires its verified appearance-cache.json sidecar')
    base = validate_recovery_cache(base_path, check_hashes=check_hashes)
    view = deepcopy(base)
    actual = view['source_environment_metadata']
    if sidecar is not None:
        canonical = sidecar['material_provenance']['canonical_environment_metadata']
        proof = {'contract': COMPATIBILITY, 'sidecar_ref': _source_ref(path),
                 'allowed_metadata_differences': sidecar['material_provenance']['allowed_metadata_differences'],
                 'material_profile_sha256': sidecar['material_provenance']['material_profile_sha256'],
                 'parity_report_ref': sidecar['parity_report_ref']}
    else:
        from .planner_sim import planner_settings
        canonical = planner_settings('diverse20-v1')
        if actual != canonical:
            raise ValueError('old cache physics/camera/appearance contract differs from canonical environment')
        proof = {'contract': COMPATIBILITY, 'sidecar_ref': None, 'allowed_metadata_differences': []}
    view.update(actual_source_environment_metadata=actual, actual_source_contract_hash=view['source_contract_hash'],
                source_environment_metadata=canonical, source_contract_hash=_canonical(canonical),
                appearance_compatibility=proof, resolved_cache_ref=_source_ref(base_path))
    return view


def validate_appearance_cache_splits(train_paths, val_paths, *, check_hashes=True):
    pairs = [[validated_appearance_manifest(path, check_hashes=check_hashes) for path in _paths(paths)]
             for paths in (train_paths, val_paths)]
    if not all(pairs):
        raise ValueError('both appearance-compatible training and validation caches are required')
    manifests = pairs[0] + pairs[1]
    for key in ('parent_checkpoint_sha256', 'encoder_sha256', 'source_contract_hash', 'source_environment_metadata'):
        if any(manifest.get(key) != manifests[0].get(key) for manifest in manifests):
            raise ValueError(f'appearance-compatible cache {key} differs')
    for split, values in zip(('train', 'validation'), pairs):
        if any(manifest['split'] != split for manifest in values):
            raise ValueError('appearance cache split differs')
    for key in ('seed', 'scene_group_id'):
        groups = [{episode[key] for manifest in values for episode in manifest['episodes']} for values in pairs]
        if groups[0] & groups[1]:
            raise ValueError('appearance geometry group/seed overlap crosses splits')
    anchors = {episode['seed'] for manifest in manifests if manifest['source_name'] == 'anchor' for episode in manifest['episodes']}
    if any(episode['seed'] in anchors for manifest in manifests if manifest['source_name'] == 'dagger' for episode in manifest['episodes']):
        raise ValueError('appearance DAgger geometry overlaps immutable old anchors')
    daggers = [manifest for manifest in manifests if manifest['source_name'] == 'dagger']
    for key in ('teacher_quality_report_sha256', 'teacher_contract', 'teacher_source_sha256'):
        if daggers and any(manifest[key] != daggers[0][key] for manifest in daggers):
            raise ValueError(f'appearance DAgger {key} differs')
    # Appearance seeds may repeat within a split only when producer provenance
    # allows it; this pilot declares unique assignments and split-disjoint seeds.
    appearance_sets = []
    for values in pairs:
        seeds = set()
        for manifest in values:
            ref = manifest['appearance_compatibility']['sidecar_ref']
            if ref:
                _, sidecar = _read_ref(ref)
                seeds.update(episode['appearance_seed'] for episode in sidecar['material_provenance']['episodes'])
        appearance_sets.append(seeds)
    if appearance_sets[0] & appearance_sets[1]:
        raise ValueError('material appearance seed overlaps training and validation')
    report = {'contract': COMPATIBILITY, 'canonical_environment_metadata': manifests[0]['source_environment_metadata'],
              'canonical_contract_hash': manifests[0]['source_contract_hash'],
              'cache_comparisons': [{'cache_ref': manifest['resolved_cache_ref'],
                  'actual_environment_metadata': manifest['actual_source_environment_metadata'],
                  'actual_contract_hash': manifest['actual_source_contract_hash'],
                  'proof': manifest['appearance_compatibility']} for manifest in manifests]}
    return pairs[0], pairs[1], report
