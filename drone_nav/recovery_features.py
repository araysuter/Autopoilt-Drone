"""Context-independent frozen features and causal recovery-DAgger windows.

Only features, physical state13 and the previous executed interval's action9
enter a window. Teacher validity, suffix and focus masks select endpoints, never
compact history or become actor inputs. Legacy temporal sources stay unchanged.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

CACHE_SCHEMA = 'planner-recovery-feature-cache-v1'
FOCUS_SCHEMA = 'recovery-failure40-firststall20-suffix-v1'
FEATURE_DIM, STATE_DIM, ACTION_DIM, SAMPLE_HZ = 3840, 13, 9, 10
CONTEXT_LENGTHS = (64, 128)
ARRAY_SPECS = {'features': (np.float32, (FEATURE_DIM,)), 'states': (np.float32, (STATE_DIM,)),
               'actions': (np.float32, (ACTION_DIM,)), 'targets': (np.float32, (3, 3)),
               'timestamps': (np.float64, ()), 'mask': (np.bool_, ()), 'focus_mask': (np.bool_, ())}
CONSUMED_SEEDS = frozenset(range(700000, 700120))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def implementation_sha256():
    root = Path(__file__).parent
    return _canonical({name: sha256(root / name) for name in
                       ('recovery_features.py', 'action_temporal_model.py', 'planner_model.py', 'dagger_data.py')})


def _path(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('cache arrays must use safe relative paths')
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('cache array path leaves its root')
    return path


def _manifest_path(path):
    path = Path(path).expanduser().resolve()
    return path / 'manifest.json' if path.is_dir() else path


def _paths(paths):
    return [_manifest_path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]


def _json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def _npy(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def _output_directory(output):
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(Path('/Volumes')):
        # Check an existing ancestor, never manufacture a missing volume root.
        from .training import mounted_nas
        existing = output
        while not existing.exists():
            existing = existing.parent
        mounted_nas(existing)
    output.mkdir(parents=True, exist_ok=True)
    return output


def _source_ref(path, expected=None):
    path = _manifest_path(path)
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError('source manifest SHA256 differs')
    return {'path': str(path), 'sha256': digest}


def _read_ref(ref):
    path = Path(ref['path'])
    if not path.is_absolute() or sha256(path) != ref['sha256']:
        raise ValueError('immutable provenance reference SHA256 differs')
    return path, json.loads(path.read_text())


def _quality(path, *, expected_sha256=None, teacher_contract=None, teacher_source_sha256=None):
    ref = _source_ref(path, expected_sha256)
    _, report = _read_ref(ref)
    if report.get('schema_version', report.get('schema')) != 'recovery-teacher-quality-v1' or report.get('status') != 'complete' or report.get('gate', {}).get('accepted') is not True:
        raise ValueError('teacher quality report must be complete and accepted')
    if report.get('teacher_contract') != teacher_contract or report.get('teacher_source_sha256') != teacher_source_sha256:
        raise ValueError('teacher quality report contract/source differs')
    prior = report.get('prior_report')
    if report.get('gate_profile') == 'bounded-safe-prefix-recovery-plus-unsafe-rejection-v1' or prior is not None:
        if not isinstance(prior, dict) or prior.get('gate_accepted') is not False or prior.get('preserved_unchanged') is not True:
            raise ValueError('teacher quality report must preserve the rejected prior gate')
        prior_ref = {'path': prior.get('path'), 'sha256': prior.get('sha256')}
        _, rejected = _read_ref(prior_ref)
        if rejected.get('gate', {}).get('accepted') is not False:
            raise ValueError('prior teacher gate must remain rejected')
        ref['prior_rejected_report_ref'] = prior_ref
    return ref


def endpoint_focus_mask(episode, endpoint_mask):
    """Versioned selection-only failure/stall windows; observations stay intact."""
    mask = np.asarray(endpoint_mask)
    if mask.dtype != np.bool_ or mask.shape != (episode['n'],):
        raise ValueError('invalid endpoint mask')
    focused = np.zeros_like(mask)
    if episode.get('mode') == 'expert_recovery':
        start = episode.get('teacher_start_row')
        if type(start) is not int or not 1 <= start < len(mask) or mask[:start].any():
            raise ValueError('recovery endpoint mask must exclude student prefix')
        focused[start:] = True
    else:
        if episode.get('mode') == 'student' and not episode.get('outcome', {}).get('success', False):
            focused[max(0, len(mask) - 40):] = True
        stalls = episode.get('stall_rows', [])
        if any(type(row) is not int or not 0 <= row < len(mask) for row in stalls):
            raise ValueError('stall row outside episode')
        # A long stalled suffix must not turn the entire flight into focus.
        # The first recorded stall contributes one backward20 window only.
        if stalls:
            row = min(stalls)
            focused[max(0, row - 20):row + 1] = True
    return focused & mask


def _identity(source_name, source_ref, parent_checkpoint, parent_sha, encoder_sha, environment):
    if len(encoder_sha) != 64 or any(c not in '0123456789abcdef' for c in encoder_sha):
        raise ValueError('encoder_sha256 must be a SHA256 digest')
    if sha256(parent_checkpoint) != parent_sha:
        raise ValueError('frozen encoder parent checkpoint SHA256 differs')
    return {'schema_version': CACHE_SCHEMA, 'source_name': source_name, 'source_ref': source_ref,
            'parent_checkpoint': str(Path(parent_checkpoint).resolve()), 'parent_checkpoint_sha256': parent_sha,
            'encoder_sha256': encoder_sha, 'cache_implementation_sha256': implementation_sha256(),
            'feature_dim': FEATURE_DIM, 'feature_dtype': 'float32', 'state_dim': STATE_DIM,
            'action_dim': ACTION_DIM, 'sample_hz': SAMPLE_HZ, 'focus_schema': FOCUS_SCHEMA,
            'source_environment_metadata': environment, 'source_contract_hash': _canonical(environment)}


def register_anchor_cache(legacy_cache, output_dir, *, parent_checkpoint, expected_parent_sha256,
                          encoder_sha256, expected_source_manifest_sha256, expected_legacy_cache_sha256=None):
    """Wrap verified old features without copying RGB/features or inventing actions."""
    from .temporal_data import validate_feature_cache
    legacy_path = _manifest_path(legacy_cache)
    _source_ref(legacy_path, expected_legacy_cache_sha256)
    legacy = validate_feature_cache(legacy_path, check_hashes=True)
    if legacy.get('source_name') != 'original_' + legacy['split']:
        raise ValueError('anchor reuse requires the original source feature cache')
    if legacy['encoder_sha256'] != encoder_sha256 or legacy['parent_checkpoint_sha256'] != expected_parent_sha256:
        raise ValueError('anchor encoder or frozen parent differs')
    raw_ref = _source_ref(legacy['source_manifest'], expected_source_manifest_sha256)
    if raw_ref['sha256'] != legacy['source_manifest_sha256']:
        raise ValueError('anchor raw source manifest differs from legacy cache')
    if sha256(Path(legacy['audit_path'])) != legacy['audit_sha256']:
        raise ValueError('anchor legacy audit SHA256 differs')
    output = _output_directory(output_dir)
    identity = _identity('anchor', _source_ref(legacy_path), parent_checkpoint, expected_parent_sha256,
                         encoder_sha256, legacy['source_environment_metadata'])
    identity.update(split=legacy['split'], raw_source_ref=raw_ref, source_manifest_sha256=raw_ref['sha256'],
                    legacy_encode_implementation_sha256=legacy['encode_implementation_sha256'],
                    actions_semantics='missing_all_zero_availability_zero', source_contract_hash=legacy['source_contract_hash'])
    import fcntl
    with (output / '.cache.lock').open('a') as cache_lock:
        fcntl.flock(cache_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / 'manifest.json'
        if path.exists():
            existing = validate_recovery_cache(path)
            if any(existing.get(k) != v for k, v in identity.items()):
                raise ValueError('anchor registration resume identity differs')
            return path
        episodes = []
        for index, episode in enumerate(legacy['episodes']):
            folder = output / f'episodes/{index:05d}'
            folder.mkdir(parents=True, exist_ok=True)
            _npy(folder / 'actions.npy', np.zeros((episode['n'], ACTION_DIM), np.float32))
            _npy(folder / 'focus_mask.npy', np.zeros(episode['n'], np.bool_))
            copied = {key: str((legacy_path.parent / episode[key]).resolve()) for key in ('features', 'states', 'targets', 'timestamps', 'mask')}
            copied.update(actions=str((folder / 'actions.npy').relative_to(output)),
                          focus_mask=str((folder / 'focus_mask.npy').relative_to(output)))
            hashes = {key: episode['hashes'][key] for key in ('features', 'states', 'targets', 'timestamps', 'mask')}
            hashes.update(actions=sha256(folder / 'actions.npy'), focus_mask=sha256(folder / 'focus_mask.npy'))
            episodes.append({'episode_id': f'anchor-{index:05d}', 'scene_id': episode['scene_id'],
                             'scene_group_id': episode['scene_id'], 'seed': episode['seed'], 'n': episode['n'],
                             'source_episode_index': index, 'included_count': episode['included_count'], 'focus_count': 0,
                             **copied, 'hashes': hashes})
        _json(path, {**identity, 'episodes': episodes, 'n': sum(e['n'] for e in episodes),
                     'included_count': sum(e['included_count'] for e in episodes), 'status': 'complete'})
        validate_recovery_cache(path)
        return path


def build_recovery_feature_cache(source_manifest, output_dir, encode_frames, *, parent_checkpoint,
                                  expected_parent_sha256, encoder_sha256, teacher_quality_report,
                                  expected_source_manifest_sha256=None, teacher_quality_report_sha256=None,
                                  batch_size=128, max_seconds=300., check_source_hashes=True,
                                  device='mps', _test_mode=False, progress_callback=None):
    """Bounded resumable FP32 MPS frame cache; no context length is encoded."""
    started = time.monotonic()
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0').lower() not in ('0', 'false', ''):
        raise ValueError('disable silent MPS CPU fallback')
    if (device != 'mps' or batch_size != 128) and not _test_mode:
        raise ValueError('recovery caching requires Studio MPS and batch128')
    if type(batch_size) is not int or batch_size < 1 or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError('batch size and max_seconds must be positive')
    from .dagger_data import ARRAY_SPECS as RAW_SPECS, previous_interval_action9, safe_path, validate_dagger_manifest
    source_ref = _source_ref(source_manifest, expected_source_manifest_sha256)
    source_path = Path(source_ref['path'])
    # Structural validation first; current-episode hashes are checked within the budget.
    source = validate_dagger_manifest(source_path, check_hashes=False)
    teacher_sha = source['source_hashes']['recovery_teacher.py']
    quality_ref = _quality(teacher_quality_report, expected_sha256=teacher_quality_report_sha256,
                           teacher_contract=source['teacher_contract'], teacher_source_sha256=teacher_sha)
    declared_quality = source.get('teacher_quality_report_sha256', source.get('collection', {}).get('teacher_quality_report_sha256'))
    if declared_quality is not None and declared_quality != quality_ref['sha256']:
        raise ValueError('raw DAgger teacher quality report differs')
    environment = source['collection']['environment_metadata']
    identity = _identity('dagger', source_ref, parent_checkpoint, expected_parent_sha256, encoder_sha256, environment)
    identity.update(split=source['split'], source_manifest_sha256=source_ref['sha256'], device=device,
                    behavior_checkpoint_sha256=source['parent_checkpoint_sha256'],
                    endpoint_policy=source.get('endpoint_policy', source.get('collection', {}).get('endpoint_policy')),
                    teacher_quality_report_ref=quality_ref, teacher_quality_report_sha256=quality_ref['sha256'],
                    teacher_contract=source['teacher_contract'], teacher_source_sha256=teacher_sha,
                    protected_scene_seeds=sorted(set(source['collection'].get('reserved_scene_seeds', [])) | CONSUMED_SEEDS),
                    actions_semantics='previous_interval_mean4_last4_available1')
    output = _output_directory(output_dir)
    import fcntl
    with (output / '.cache.lock').open('a') as cache_lock:
        fcntl.flock(cache_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / 'manifest.json'
        if path.exists():
            manifest = validate_recovery_cache(path, require_complete=False)
            if any(manifest.get(k) != v for k, v in identity.items()):
                raise ValueError('feature cache resume identity differs')
        else:
            manifest = {**identity, 'episodes': [], 'n': 0, 'included_count': 0, 'status': 'building'}
            _json(path, manifest)
        for index, episode in enumerate(source['episodes']):
            if index < len(manifest['episodes']):
                continue
            if time.monotonic() - started >= max_seconds:
                break
            if episode['seed'] in identity['protected_scene_seeds']:
                raise ValueError('DAgger seed overlaps historical/consumed reservations')
            if check_source_hashes:
                for key in RAW_SPECS:
                    if sha256(safe_path(source_path.parent, episode[key])) != episode['hashes'][key]:
                        raise ValueError(f'raw DAgger {key} SHA256 differs')
            n = episode['n']
            folder = output / f'episodes/{index:05d}'
            folder.mkdir(parents=True, exist_ok=True)
            partial, progress = folder / 'features.partial.npy', folder / 'progress.json'
            progress_identity = {'identity_sha256': _canonical(identity), 'episode_id': episode['episode_id'], 'n': n}
            completed = 0
            if progress.exists() and not partial.exists() and (folder / 'features.npy').exists():
                os.replace(folder / 'features.npy', partial)
            if progress.exists():
                state = json.loads(progress.read_text())
                if any(state.get(k) != v for k, v in progress_identity.items()):
                    raise ValueError('partial feature identity differs')
                completed = state['completed_rows']
                features = np.load(partial, mmap_mode='r+', allow_pickle=False)
                if features.shape != (n, FEATURE_DIM) or features.dtype != np.float32 or not 0 <= completed <= n:
                    raise ValueError('partial feature shape/progress differs')
                if hashlib.sha256(features[:completed].tobytes()).hexdigest() != state['completed_features_sha256']:
                    raise ValueError('partial feature SHA256 differs')
            else:
                features = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=(n, FEATURE_DIM))
            digest = hashlib.sha256(features[:completed].tobytes())
            frames = np.load(safe_path(source_path.parent, episode['frames']), mmap_mode='r', allow_pickle=False)
            while completed < n and time.monotonic() - started < max_seconds:
                end = min(n, completed + batch_size)
                encoded = np.asarray(encode_frames(np.array(frames[completed:end], copy=True)))
                if encoded.dtype != np.float32 or encoded.shape != (end - completed, FEATURE_DIM) or not np.isfinite(encoded).all():
                    raise ValueError('encoder must return finite FP32[B,3840]')
                features[completed:end] = encoded
                features.flush()
                with partial.open('rb') as durable_features:
                    os.fsync(durable_features.fileno())
                digest.update(encoded.tobytes()); completed = end
                _json(progress, {**progress_identity, 'completed_rows': completed, 'completed_features_sha256': digest.hexdigest()})
                if progress_callback:
                    progress_callback({'source_name': 'dagger', 'episode': index, 'completed_rows': completed, 'episode_rows': n})
            del features, frames
            if completed != n:
                break
            os.replace(partial, folder / 'features.npy')
            raw = {key: np.load(safe_path(source_path.parent, episode[key]), mmap_mode='r', allow_pickle=False)
                   for key in ('states', 'targets', 'timestamps', 'executed_commands', 'action_counts', 'endpoint_masks')}
            arrays = {key: np.array(raw[key][:n], copy=True) for key in ('states', 'targets', 'timestamps')}
            arrays['actions'] = np.stack([previous_interval_action9(raw['executed_commands'], raw['action_counts'], row) for row in range(n)])
            arrays['mask'] = np.array(raw['endpoint_masks'][:n], copy=True)
            arrays['focus_mask'] = endpoint_focus_mask(episode, arrays['mask'])
            for key, values in arrays.items():
                _npy(folder / f'{key}.npy', values)
            paths = {key: folder / f'{key}.npy' for key in ARRAY_SPECS}
            cached = {key: episode[key] for key in ('episode_id', 'scene_id', 'scene_group_id', 'seed', 'n', 'mode', 'teacher_start_row')}
            for key in ('endpoint_exclusion_reason', 'excluded_teacher_failure_rows'):
                if key in episode:
                    cached[key] = episode[key]
            cached.update(source_episode_index=index, included_count=int(arrays['mask'].sum()),
                          focus_count=int(arrays['focus_mask'].sum()),
                          **{key: str(array_path.relative_to(output)) for key, array_path in paths.items()},
                          hashes={key: sha256(array_path) for key, array_path in paths.items()})
            manifest['episodes'].append(cached)
            manifest['n'] += n; manifest['included_count'] += cached['included_count']
            _json(path, manifest)
            progress.unlink(missing_ok=True)
        if len(manifest['episodes']) == len(source['episodes']):
            manifest['status'] = 'complete'
            _json(path, manifest)
        return path


def _array_path(manifest_path, manifest, episode, key, source=None):
    value = episode[key]
    if Path(value).is_absolute():
        if manifest['source_name'] != 'anchor' or key not in ('features', 'states', 'targets', 'timestamps', 'mask') or source is None:
            raise ValueError('unauthorized external cache array reference')
        source_episode = source['episodes'][episode['source_episode_index']]
        expected = (Path(manifest['source_ref']['path']).parent / source_episode[key]).resolve()
        if Path(value).resolve() != expected or episode['hashes'][key] != source_episode['hashes'][key]:
            raise ValueError('anchor array reference differs from verified legacy cache')
        return expected
    return _path(manifest_path.parent, value)


def validate_recovery_cache(path, *, check_hashes=True, require_complete=True):
    path = _manifest_path(path)
    manifest = json.loads(path.read_text())
    expected = {'schema_version': CACHE_SCHEMA, 'feature_dim': FEATURE_DIM, 'feature_dtype': 'float32',
                'state_dim': STATE_DIM, 'action_dim': ACTION_DIM, 'sample_hz': SAMPLE_HZ, 'focus_schema': FOCUS_SCHEMA}
    if any(manifest.get(k) != v for k, v in expected.items()) or 'context_length' in manifest:
        raise ValueError('incompatible context-independent recovery feature cache')
    if manifest.get('source_name') not in ('anchor', 'dagger') or manifest.get('split') not in ('train', 'validation'):
        raise ValueError('invalid recovery source/split')
    if manifest.get('status') not in ('building', 'complete') or (require_complete and manifest.get('status') != 'complete'):
        raise ValueError('incomplete recovery feature cache')
    if manifest.get('cache_implementation_sha256') != implementation_sha256():
        raise ValueError('recovery cache implementation SHA256 differs')
    source_path, source = _read_ref(manifest['source_ref'])
    if sha256(Path(manifest['parent_checkpoint'])) != manifest['parent_checkpoint_sha256']:
        raise ValueError('frozen encoder parent checkpoint SHA256 differs')
    if manifest['source_name'] == 'anchor':
        from .temporal_data import validate_feature_cache
        source = validate_feature_cache(source_path, check_hashes=check_hashes)
        _read_ref(manifest['raw_source_ref'])
        if source['source_environment_metadata'] != manifest['source_environment_metadata'] or source['source_contract_hash'] != manifest['source_contract_hash']:
            raise ValueError('anchor environment provenance differs')
        if source['encoder_sha256'] != manifest['encoder_sha256'] or source['parent_checkpoint_sha256'] != manifest['parent_checkpoint_sha256']:
            raise ValueError('anchor encoder lineage differs')
    else:
        if source['collection']['environment_metadata'] != manifest['source_environment_metadata'] or _canonical(manifest['source_environment_metadata']) != manifest['source_contract_hash']:
            raise ValueError('DAgger environment provenance differs')
        if manifest['teacher_quality_report_ref']['sha256'] != manifest['teacher_quality_report_sha256']:
            raise ValueError('teacher quality reference SHA256 differs')
        verified_quality = _quality(manifest['teacher_quality_report_ref']['path'], expected_sha256=manifest['teacher_quality_report_sha256'],
                                    teacher_contract=manifest['teacher_contract'], teacher_source_sha256=manifest['teacher_source_sha256'])
        if verified_quality != manifest['teacher_quality_report_ref']:
            raise ValueError('teacher quality/prior rejection references differ')
        if source['teacher_contract'] != manifest['teacher_contract'] or source['source_hashes']['recovery_teacher.py'] != manifest['teacher_source_sha256']:
            raise ValueError('cached teacher provenance differs from raw source')
    seen, total, included = set(), 0, 0
    for index, episode in enumerate(manifest['episodes']):
        if episode.get('source_episode_index') != index:
            raise ValueError('cache source episode order differs')
        n, identity = episode['n'], episode['episode_id']
        if type(n) is not int or n < 1 or identity in seen:
            raise ValueError('invalid/duplicate recovery cache episode')
        seen.add(identity)
        source_episode = source['episodes'][episode['source_episode_index']]
        expected_id = source_episode['episode_id'] if manifest['source_name'] == 'dagger' else f'anchor-{index:05d}'
        expected_group = source_episode['scene_group_id'] if manifest['source_name'] == 'dagger' else source_episode['scene_id']
        if episode['episode_id'] != expected_id or episode['scene_group_id'] != expected_group:
            raise ValueError('cache source episode/group identity differs')
        if (episode['n'], episode['seed'], episode['scene_id']) != (source_episode['n'], source_episode['seed'], source_episode['scene_id']):
            raise ValueError('cache source episode identity/order differs')
        if manifest['source_name'] == 'dagger' and episode['seed'] in (set(manifest['protected_scene_seeds']) | CONSUMED_SEEDS):
            raise ValueError('DAgger seed overlaps historical/consumed reservations')
        arrays = {}
        for key, (dtype, tail) in ARRAY_SPECS.items():
            array_path = _array_path(path, manifest, episode, key, source)
            if check_hashes and sha256(array_path) != episode['hashes'][key]:
                raise ValueError(f'recovery cache {key} SHA256 differs')
            value = np.load(array_path, mmap_mode='r', allow_pickle=False)
            if value.dtype != dtype or value.shape != (n, *tail) or not np.isfinite(value).all():
                raise ValueError(f'invalid recovery cache {key} dtype/shape/values')
            arrays[key] = value
        if not np.allclose(arrays['timestamps'], np.arange(n) / SAMPLE_HZ, rtol=0, atol=1e-8):
            raise ValueError('recovery timestamps must remain consecutive 10 Hz')
        actions = arrays['actions']
        if not np.isin(actions[:, 8], (0., 1.)).all() or np.any(actions[actions[:, 8] == 0., :8] != 0.) or np.any(actions[0] != 0.):
            raise ValueError('invalid causal action availability')
        if manifest['source_name'] == 'anchor' and np.any(actions != 0.):
            raise ValueError('legacy anchor actions must remain missing zeros')
        if np.any(arrays['focus_mask'] & ~arrays['mask']) or int(arrays['mask'].sum()) != episode['included_count'] or int(arrays['focus_mask'].sum()) != episode['focus_count']:
            raise ValueError('cache endpoint/focus mask count differs')
        if manifest['source_name'] == 'dagger':
            from .dagger_data import previous_interval_action9, safe_path
            for key in ('states', 'targets', 'timestamps'):
                raw_values = np.load(safe_path(source_path.parent, source_episode[key]), mmap_mode='r', allow_pickle=False)[:n]
                if not np.array_equal(arrays[key], raw_values):
                    raise ValueError(f'cached {key} differs from raw contiguous observations')
            raw_mask = np.load(safe_path(source_path.parent, source_episode['endpoint_masks']), mmap_mode='r', allow_pickle=False)[:n]
            if not np.array_equal(arrays['mask'], raw_mask) or not np.array_equal(arrays['focus_mask'], endpoint_focus_mask(source_episode, raw_mask)):
                raise ValueError('cached endpoint/focus selection differs from raw episode')
            commands = np.load(safe_path(source_path.parent, source_episode['executed_commands']), mmap_mode='r', allow_pickle=False)
            counts = np.load(safe_path(source_path.parent, source_episode['action_counts']), mmap_mode='r', allow_pickle=False)
            for row in range(n):
                if not np.array_equal(actions[row], previous_interval_action9(commands, counts, row)):
                    raise ValueError('cached actions differ from previous executed interval')
        total += n; included += episode['included_count']
    if manifest['n'] != total or manifest['included_count'] != included or (require_complete and len(manifest['episodes']) != len(source['episodes'])):
        raise ValueError('recovery cache totals/completion differ')
    return manifest


def validate_recovery_cache_splits(train_paths, val_paths, *, check_hashes=True):
    pairs = [[validate_recovery_cache(p, check_hashes=check_hashes) for p in _paths(paths)] for paths in (train_paths, val_paths)]
    if not all(pairs):
        raise ValueError('both recovery training and validation caches are required')
    all_manifests = pairs[0] + pairs[1]
    for key in ('parent_checkpoint_sha256', 'encoder_sha256', 'source_contract_hash', 'source_environment_metadata'):
        if any(m.get(key) != all_manifests[0].get(key) for m in all_manifests):
            raise ValueError(f'recovery cache {key} differs')
    for split, manifests in zip(('train', 'validation'), pairs):
        if any(m['split'] != split for m in manifests):
            raise ValueError('recovery cache split differs')
    for key in ('seed', 'scene_group_id'):
        groups = [{e[key] for m in manifests for e in m['episodes']} for manifests in pairs]
        if groups[0] & groups[1]:
            raise ValueError('recovery scene group/seed overlap crosses splits')
    anchors = {e['seed'] for m in all_manifests if m['source_name'] == 'anchor' for e in m['episodes']}
    if any(e['seed'] in anchors for m in all_manifests if m['source_name'] == 'dagger' for e in m['episodes']):
        raise ValueError('DAgger scenes overlap immutable old anchor reservations')
    daggers = [m for m in all_manifests if m['source_name'] == 'dagger']
    for key in ('teacher_quality_report_sha256', 'teacher_contract', 'teacher_source_sha256'):
        if daggers and any(m[key] != daggers[0][key] for m in daggers):
            raise ValueError(f'DAgger {key} differs')
    return tuple(pairs)


def estimate_recovery_cache_bytes(paths):
    manifests = [validate_recovery_cache(path, check_hashes=False) for path in _paths(paths)]
    row_bytes = sum(np.dtype(dtype).itemsize * int(np.prod(tail or (1,))) for dtype, tail in ARRAY_SPECS.values())
    return sum(m['n'] * row_bytes + m['included_count'] * 32 for m in manifests)


class RecoverySequenceDataset:
    def __init__(self, cache_paths, *, split=None, context_length=128, resident=False, max_ram_gib=None,
                 check_hashes=True, max_cached_episodes=16, progress_callback=None):
        if type(context_length) is not int or context_length not in CONTEXT_LENGTHS:
            raise ValueError('context_length must explicitly be 64 or 128')
        if type(max_cached_episodes) is not int or max_cached_episodes < 1:
            raise ValueError('max_cached_episodes must be positive')
        self.context_length = context_length
        self.paths = _paths(cache_paths)
        if not self.paths or len(set(self.paths)) != len(self.paths):
            raise ValueError('choose distinct nonempty recovery cache manifests')
        self.cache_manifests = [validate_recovery_cache(path, check_hashes=check_hashes) for path in self.paths]
        self.split = split or self.cache_manifests[0]['split']
        if any(m['split'] != self.split for m in self.cache_manifests):
            raise ValueError('dataset cache splits differ')
        for key in ('parent_checkpoint_sha256', 'encoder_sha256', 'source_contract_hash', 'source_environment_metadata'):
            if any(m[key] != self.cache_manifests[0][key] for m in self.cache_manifests):
                raise ValueError(f'dataset cache {key} differs')
        self.source_names = sorted({m['source_name'] for m in self.cache_manifests})
        self.manifest_hash = _canonical([sha256(path) for path in self.paths])
        self.resident_bytes = estimate_recovery_cache_bytes(self.paths) if resident else 0
        if resident and (max_ram_gib is None or not math.isfinite(max_ram_gib) or max_ram_gib <= 0):
            raise ValueError('resident loading requires explicit positive max_ram_gib')
        if resident and self.resident_bytes > max_ram_gib * 1024**3:
            raise MemoryError('recovery feature caches exceed explicit RAM budget')
        self._resident, self._mapped, self._max_cached_episodes = resident, OrderedDict(), max_cached_episodes
        self.episodes, self._arrays, endpoints = [], [], []
        self.scene_ids, self.scene_seeds = set(), set()
        seen_episodes, offset = set(), 0
        for path, manifest in zip(self.paths, self.cache_manifests):
            _, source = _read_ref(manifest['source_ref'])
            for episode in manifest['episodes']:
                unique = (manifest['source_ref']['sha256'], episode['episode_id'])
                if unique in seen_episodes:
                    raise ValueError('duplicate recovery episode artifact')
                seen_episodes.add(unique)
                paths = {key: _array_path(path, manifest, episode, key, source) for key in ARRAY_SPECS}
                arrays = {key: np.load(p, allow_pickle=False) for key, p in paths.items()} if resident else None
                mask = arrays['mask'] if resident else np.load(paths['mask'], allow_pickle=False)
                focus = arrays['focus_mask'] if resident else np.load(paths['focus_mask'], allow_pickle=False)
                rows = np.flatnonzero(mask)
                indices = np.arange(offset, offset + len(rows), dtype=np.int64)
                offset += len(rows)
                endpoints.append(np.column_stack((np.full(len(rows), len(self.episodes), np.int64), rows)))
                self.episodes.append({**episode, 'source_name': manifest['source_name'], 'endpoint_indices': indices,
                                      'focus_endpoint_indices': indices[focus[rows]],
                                      'background_endpoint_indices': indices[~focus[rows]]})
                self._arrays.append(arrays if resident else paths)
                self.scene_ids.add(episode['scene_id']); self.scene_seeds.add(episode['seed'])
                if progress_callback:
                    progress_callback({'source_name': manifest['source_name'], 'loaded_rows': sum(e['n'] for e in self.episodes),
                                       'resident_bytes': self.resident_bytes})
        self.endpoints = np.concatenate(endpoints) if endpoints else np.empty((0, 2), np.int64)
        self.endpoints.flags.writeable = False
        if not len(self):
            raise ValueError('cache leaves no valid recovery endpoints')

    def __len__(self):
        return len(self.endpoints)

    def _episode_arrays(self, index):
        if self._resident:
            return self._arrays[index]
        if index not in self._mapped:
            self._mapped[index] = {key: np.load(p, mmap_mode='r', allow_pickle=False) for key, p in self._arrays[index].items()}
            while len(self._mapped) > self._max_cached_episodes:
                self._mapped.popitem(last=False)
        self._mapped.move_to_end(index)
        return self._mapped[index]

    def source_labels(self, indices):
        indices = self._checked_indices(indices)
        return [self.episodes[int(episode)]['source_name'] for episode in self.endpoints[indices, 0]]

    def _checked_indices(self, indices):
        indices = np.asarray(list(indices), dtype=np.int64)
        if indices.ndim != 1 or not len(indices) or (indices < 0).any() or (indices >= len(self)).any():
            raise IndexError('batch indices outside recovery dataset')
        return indices

    def batch(self, indices):
        indices = self._checked_indices(indices)
        b, t = len(indices), self.context_length
        features = np.zeros((b, t, FEATURE_DIM), np.float32)
        states, actions = np.zeros((b, t, STATE_DIM), np.float32), np.zeros((b, t, ACTION_DIM), np.float32)
        lengths, targets = np.empty(b, np.int64), np.empty((b, 3, 3), np.float32)
        for position, (episode, row) in enumerate(self.endpoints[indices]):
            arrays = self._episode_arrays(int(episode))
            start, length = max(0, int(row) + 1 - t), min(t, int(row) + 1)
            for dest, key in ((features, 'features'), (states, 'states'), (actions, 'actions')):
                dest[position, :length] = arrays[key][start:row + 1]
            lengths[position], targets[position] = length, arrays['targets'][row]
        return features, states, actions, lengths, targets

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        return tuple(values[0] for values in self.batch([index]))

    def epoch_order(self, seed, num_samples=None, source_weights=None, episode_balanced=True, focus_fraction=.5):
        count = len(self) if num_samples is None else int(num_samples)
        if count < 1 or not math.isfinite(focus_fraction) or not 0 <= focus_fraction <= 1:
            raise ValueError('positive sample count and focus_fraction in[0,1] required')
        active = sorted({e['source_name'] for e in self.episodes if len(e['endpoint_indices'])})
        weights = source_weights or {name: 1. / len(active) for name in active}
        if set(weights) != set(active) or any(not math.isfinite(w) or w <= 0 for w in weights.values()):
            raise ValueError('source weights must match usable sources and be positive finite')
        exact = count * np.array([weights[name] for name in active], np.float64) / sum(weights.values())
        quotas = np.floor(exact).astype(np.int64)
        quotas[np.argsort(-(exact - quotas), kind='stable')[:count - int(quotas.sum())]] += 1
        rng, selected = np.random.default_rng(seed), []
        def take(rows, n):
            cycles, tail = divmod(int(n), len(rows))
            selected.extend(rng.permutation(rows) for _ in range(cycles))
            if tail:
                selected.append(rng.permutation(rows)[:tail])
        for name, quota in zip(active, quotas):
            episodes = [e for e in self.episodes if e['source_name'] == name and len(e['endpoint_indices'])]
            if not episode_balanced:
                take(np.concatenate([e['endpoint_indices'] for e in episodes]), quota)
                continue
            allocations = np.full(len(episodes), int(quota) // len(episodes), np.int64)
            allocations[rng.permutation(len(episodes))[:int(quota) % len(episodes)]] += 1
            for episode, allocation in zip(episodes, allocations):
                focus, background = episode['focus_endpoint_indices'], episode['background_endpoint_indices']
                if name == 'dagger' and len(focus) and len(background):
                    n_focus = int(math.floor(int(allocation) * focus_fraction + .5))
                    take(focus, n_focus); take(background, int(allocation) - n_focus)
                else:
                    take(episode['endpoint_indices'], allocation)
        return rng.permutation(np.concatenate(selected)).astype(np.int64, copy=False)
