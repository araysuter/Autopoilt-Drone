"""Reference-only parent retention on real-action successful TRAIN trajectories.

The retention objective may address teacher-invalid rows, using parent targets
computed by the trainer. Their original DAgger masks and labels remain intact.
No legacy cache implementation or array is rewritten by this module.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .recovery_features import (RecoverySequenceDataset, estimate_recovery_cache_bytes,
    sha256, validate_recovery_cache, validate_recovery_cache_splits)

RETENTION_SCHEMA = 'planner-action-matched-retention-view-v1'
SELECTION_POLICY = 'original-parent-success-training-episodes-v1'
TARGET_SEMANTICS = 'frozen-parent-current-observation-prediction-computed-at-training'
PARENT_MODEL_CONTRACT = 'mobilenetv3large224-state13-world-waypoints3-v1'
MASK_ALGORITHM = 'all-observed-rows-v1'


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _paths(values):
    return [Path(p).expanduser().resolve() for p in ([values] if isinstance(values, (str, Path)) else values)]


def _ref(path, expected=None):
    path = Path(path).expanduser().resolve()
    digest = sha256(path)
    if expected is not None and digest != expected:
        raise ValueError('immutable retention source SHA256 differs')
    return {'path': str(path), 'sha256': digest}


def _array(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('retention source array must be a safe relative path')
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('retention source array leaves its root')
    return path


def _mask(n):
    return {'algorithm': MASK_ALGORITHM, 'dtype': 'bool', 'shape': [n],
            'encoding': 'contiguous-bool-bytes',
            'sha256': hashlib.sha256(np.ones(n, dtype=np.bool_).tobytes()).hexdigest()}


def _eligible(outcome):
    return outcome.get('success') is True and all(outcome.get(k) is False for k in
        ('collision', 'out_of_bounds', 'altitude_violation'))


def _verified_sources(cache_path, *, expected_cache_sha256, expected_raw_manifest_sha256,
                      expected_behavior_checkpoint_sha256, check_hashes):
    cache_ref = _ref(cache_path, expected_cache_sha256)
    cache_path = Path(cache_ref['path'])
    cache = validate_recovery_cache(cache_path, check_hashes=check_hashes)
    raw_ref = _ref(cache['source_ref']['path'], expected_raw_manifest_sha256)
    if raw_ref != cache['source_ref']:
        raise ValueError('retention raw manifest differs from the frozen feature source')
    from .dagger_data import validate_dagger_manifest
    raw = validate_dagger_manifest(raw_ref['path'], check_hashes=check_hashes)
    if cache['source_name'] != 'dagger' or cache['split'] != 'train' or raw['split'] != 'train':
        raise ValueError('retention requires original-parent DAgger TRAIN observations')
    actor = expected_behavior_checkpoint_sha256
    if cache['behavior_checkpoint_sha256'] != actor or raw['parent_checkpoint_sha256'] != actor or cache['parent_checkpoint_sha256'] != actor:
        raise ValueError('retention behavior actor must equal the unchanged frozen original parent')
    collection = raw['collection']
    if collection.get('parent_checkpoint_sha256') != actor or sha256(Path(collection['parent_checkpoint'])) != actor:
        raise ValueError('retention original behavior checkpoint bytes/identity differ')
    if collection.get('control_noise_mps_std') != 0.:
        raise ValueError('retention requires noiseless original-parent behavior')
    actor_settings = collection.get('actor_settings', {})
    if actor_settings.get('model_contract') != PARENT_MODEL_CONTRACT or actor_settings.get('device') != 'mps' or actor_settings.get('mps_fallback') is not False:
        raise ValueError('retention requires the actual original-parent MPS actor')
    if len(cache['episodes']) != len(raw['episodes']):
        raise ValueError('retention source cache/raw episode count differs')
    if any(ep.get('mode') != 'student' or ep.get('teacher_start_row') is not None for ep in raw['episodes']):
        raise ValueError('retention source must contain only student original-parent trajectories')
    return cache_path, cache_ref, cache, raw_ref, raw


def _selection(cache_path, cache, raw_ref, raw, *, check_hashes):
    selected = []
    for index, (episode, source) in enumerate(zip(cache['episodes'], raw['episodes'])):
        if episode['episode_id'] != source['episode_id'] or episode['n'] != source['n']:
            raise ValueError('retention cache/raw episode order differs')
        if not _eligible(source['outcome']):
            continue
        n = source['n']
        actor_path = _array(Path(raw_ref['path']).parent, source['behavior_actor'])
        expert_path = _array(Path(raw_ref['path']).parent, source['expert_valid'])
        if check_hashes and (sha256(actor_path) != source['hashes']['behavior_actor'] or sha256(expert_path) != source['hashes']['expert_valid']):
            raise ValueError('retention actor/teacher-validity proof SHA256 differs')
        actors = np.load(actor_path, mmap_mode='r', allow_pickle=False)[:n]
        expert_valid = np.load(expert_path, mmap_mode='r', allow_pickle=False)[:n]
        if actors.dtype != np.uint8 or actors.shape != (n,) or np.any(actors != 0):
            raise ValueError('retention contains a teacher-controlled observation')
        if expert_valid.dtype != np.bool_ or expert_valid.shape != (n,):
            raise ValueError('retention source teacher-validity array differs')
        mask_path = _array(cache_path.parent, episode['mask'])
        source_mask = np.load(mask_path, mmap_mode='r', allow_pickle=False)
        # For a pure student source, the original DAgger mask is the original
        # teacher-validity mask. Neither is promoted by parent-target retention.
        if not np.array_equal(source_mask, expert_valid):
            raise ValueError('retention source DAgger teacher mask differs')
        selected.append({
            'source_episode_index': index, 'episode_id': episode['episode_id'],
            'scene_id': episode['scene_id'], 'scene_group_id': episode['scene_group_id'],
            'seed': episode['seed'], 'family': source['family'], 'n': n,
            'outcome_success': True, 'source_outcome_sha256': _canonical(source['outcome']),
            'source_array_sha256': dict(episode['hashes']),
            'source_endpoint_mask_ref': {'path': str(mask_path), 'sha256': episode['hashes']['mask']},
            'source_expert_valid_ref': {'path': str(expert_path), 'sha256': source['hashes']['expert_valid']},
            'source_behavior_actor_ref': {'path': str(actor_path), 'sha256': source['hashes']['behavior_actor']},
            'source_teacher_endpoint_count': int(source_mask.sum()),
            'teacher_invalid_parent_target_rows': int((~expert_valid).sum()),
            'retention_endpoint_count': n, 'retention_mask': _mask(n),
        })
    if not selected:
        raise ValueError('no successful original-parent training trajectories for retention')
    return selected


def _manifest(cache_ref, cache, raw_ref, raw, episodes):
    n = sum(ep['n'] for ep in episodes)
    valid = sum(ep['source_teacher_endpoint_count'] for ep in episodes)
    return {
        'schema_version': RETENTION_SCHEMA, 'source_name': 'retention', 'split': 'train',
        'selection_policy': SELECTION_POLICY, 'target_semantics': TARGET_SEMANTICS,
        'source_cache_ref': cache_ref, 'source_raw_manifest_ref': raw_ref,
        'behavior_checkpoint_sha256': cache['behavior_checkpoint_sha256'],
        'parent_checkpoint_sha256': cache['parent_checkpoint_sha256'], 'encoder_sha256': cache['encoder_sha256'],
        'source_contract_hash': cache['source_contract_hash'], 'source_environment_metadata': cache['source_environment_metadata'],
        'retention_implementation_sha256': sha256(Path(__file__)),
        'actions_semantics': 'unchanged-source-previous-interval-mean4-last4-availability1',
        'teacher_labels_not_supervision': True, 'source_DAgger_masks_unchanged': True,
        'no_array_payloads': True, 'episodes': episodes, 'n': n, 'included_count': n,
        'source_teacher_endpoint_count': valid, 'teacher_invalid_parent_target_rows': n - valid,
        'intentional_training_overlap': {'allowed': True, 'with_source_name': 'dagger',
            'source_cache_sha256': cache_ref['sha256'], 'reason': 'same TRAIN observations, distinct parent-retention objective'},
        'selection_audit': {'source_episodes': len(raw['episodes']), 'selected_episodes': len(episodes),
            'families': sorted({ep['family'] for ep in episodes}), 'behavior_actor': 'all-student-zero-code',
            'control_noise_mps_std': 0., 'success_without_collision_bounds_or_altitude_violation': True},
    }


def build_retention_view(source_cache, output_path, *, expected_cache_sha256,
                         expected_raw_manifest_sha256, expected_behavior_checkpoint_sha256,
                         expected_selected_episodes=None, expected_rows=None, required_families=None,
                         check_hashes=True):
    """Publish one JSON descriptor exclusively; no data/feature/mask files written."""
    output = Path(output_path).expanduser().resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError('retention view already exists; choose a new immutable identifier')
    if not output.parent.is_dir():
        raise ValueError('retention view output directory must already exist')
    cache_path, cache_ref, cache, raw_ref, raw = _verified_sources(source_cache,
        expected_cache_sha256=expected_cache_sha256, expected_raw_manifest_sha256=expected_raw_manifest_sha256,
        expected_behavior_checkpoint_sha256=expected_behavior_checkpoint_sha256, check_hashes=check_hashes)
    episodes = _selection(cache_path, cache, raw_ref, raw, check_hashes=check_hashes)
    manifest = _manifest(cache_ref, cache, raw_ref, raw, episodes)
    if expected_selected_episodes is not None and len(episodes) != expected_selected_episodes:
        raise ValueError('retention selected episode count differs from predeclared expectation')
    if expected_rows is not None and manifest['n'] != expected_rows:
        raise ValueError('retention row count differs from predeclared expectation')
    if required_families is not None and set(manifest['selection_audit']['families']) != set(required_families):
        raise ValueError('retention family coverage differs from predeclared expectation')
    if sha256(cache_path) != cache_ref['sha256'] or sha256(Path(raw_ref['path'])) != raw_ref['sha256']:
        raise ValueError('retention sources changed during selection')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', prefix='.retention-', dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output


create_retention_view = build_retention_view


def validate_retention_view(path, *, check_hashes=True):
    path = Path(path).expanduser().resolve()
    value = json.loads(path.read_text())
    if value.get('schema_version') != RETENTION_SCHEMA or value.get('source_name') != 'retention' or value.get('split') != 'train':
        raise ValueError('incompatible retention view schema/source/split')
    cache_path, cache_ref, cache, raw_ref, raw = _verified_sources(value['source_cache_ref']['path'],
        expected_cache_sha256=value['source_cache_ref']['sha256'],
        expected_raw_manifest_sha256=value['source_raw_manifest_ref']['sha256'],
        expected_behavior_checkpoint_sha256=value['behavior_checkpoint_sha256'], check_hashes=check_hashes)
    if raw_ref != value['source_raw_manifest_ref']:
        raise ValueError('retention raw reference path differs')
    expected = _manifest(cache_ref, cache, raw_ref, raw, _selection(cache_path, cache, raw_ref, raw, check_hashes=check_hashes))
    if value != expected:
        raise ValueError('retention selection/mask/provenance differs from exact parent-success source')
    return value


def validate_retention_training_splits(train_cache_paths, val_cache_paths, retention_view_paths=(), *, check_hashes=True):
    train, val = validate_recovery_cache_splits(train_cache_paths, val_cache_paths, check_hashes=check_hashes)
    train_refs = {(str(path), sha256(path)) for path in _paths(train_cache_paths)}
    val_seeds = {e['seed'] for m in val for e in m['episodes']}
    val_groups = {e['scene_group_id'] for m in val for e in m['episodes']}
    views, seen = [], set()
    for path in _paths(retention_view_paths):
        view = validate_retention_view(path, check_hashes=check_hashes)
        ref = view['source_cache_ref']
        if (ref['path'], ref['sha256']) not in train_refs:
            raise ValueError('retention source must be the exact cache already in TRAIN inputs')
        for ep in view['episodes']:
            identity = (ref['sha256'], ep['episode_id'])
            if identity in seen:
                raise ValueError('duplicate retention source episode across views')
            seen.add(identity)
            if ep['seed'] in val_seeds or ep['scene_group_id'] in val_groups or 700000 <= ep['seed'] < 700120:
                raise ValueError('retention train rows overlap validation/consumed evaluation scenes')
        views.append(view)
    return train, val, views


def _validated_views(cache_paths, retention_view_paths, *, check_hashes):
    refs = {(str(p), sha256(p)) for p in _paths(cache_paths)}
    paths = _paths(retention_view_paths)
    if len(paths) != len(set(paths)):
        raise ValueError('duplicate retention view manifest')
    views, seen = [], set()
    for path in paths:
        view = validate_retention_view(path, check_hashes=check_hashes)
        ref = view['source_cache_ref']
        if (ref['path'], ref['sha256']) not in refs:
            raise ValueError('retention source must be the exact cache already in TRAIN inputs')
        for ep in view['episodes']:
            identity = (ref['sha256'], ep['episode_id'])
            if identity in seen:
                raise ValueError('duplicate retention source episode across views')
            seen.add(identity)
        views.append(view)
    return paths, views


def estimate_retention_cache_bytes(cache_paths, retention_view_paths=()):
    _, views = _validated_views(cache_paths, retention_view_paths, check_hashes=False)
    # Frame/action arrays alias existing caches.32bytes/endpoint conservatively
    # covers endpoint pairs and episode index arrays; no duplicated feature data.
    return estimate_recovery_cache_bytes(cache_paths) + sum(v['included_count'] * 32 for v in views)


class RetentionSequenceDataset(RecoverySequenceDataset):
    def __init__(self, cache_paths, *, retention_view_paths=(), split=None, context_length=128,
                 resident=False, max_ram_gib=None, check_hashes=True, max_cached_episodes=16,
                 progress_callback=None):
        view_paths, views = _validated_views(cache_paths, retention_view_paths, check_hashes=check_hashes)
        if views and split == 'validation':
            raise ValueError('retention views are TRAIN-only')
        extra_bytes = sum(v['included_count'] * 32 for v in views)
        if resident:
            if max_ram_gib is None or not math.isfinite(max_ram_gib) or max_ram_gib <= 0:
                raise ValueError('resident loading requires explicit positive max_ram_gib')
            if estimate_recovery_cache_bytes(cache_paths) + extra_bytes > max_ram_gib * 1024**3:
                raise MemoryError('retention indexes plus feature caches exceed explicit RAM budget')
        super().__init__(cache_paths, split=split, context_length=context_length, resident=resident,
            max_ram_gib=max_ram_gib, check_hashes=check_hashes, max_cached_episodes=max_cached_episodes,
            progress_callback=progress_callback)
        if views and self.split != 'train':
            raise ValueError('retention views are TRAIN-only')
        self.base_epoch_samples = len(self.endpoints)
        self.epoch_samples = self.base_epoch_samples
        self.retention_view_paths, self.retention_view_manifests = view_paths, views
        source_episode_map = {}
        offset = 0
        for path, manifest in zip(self.paths, self.cache_manifests):
            for ep in manifest['episodes']:
                source_episode_map[(sha256(path), ep['episode_id'])] = offset
                offset += 1
        endpoint_parts = [self.endpoints]
        next_endpoint = len(self.endpoints)
        rows = valid = invalid = 0
        families, artifacts = set(), []
        for view_path, view in zip(view_paths, views):
            artifacts.append(view['source_cache_ref'])
            for selected in view['episodes']:
                original_index = source_episode_map[(view['source_cache_ref']['sha256'], selected['episode_id'])]
                original = self.episodes[original_index]
                n = selected['n']
                indices = np.arange(next_endpoint, next_endpoint + n, dtype=np.int64)
                next_endpoint += n
                endpoint_parts.append(np.column_stack((np.full(n, len(self.episodes), np.int64), np.arange(n, dtype=np.int64))))
                self.episodes.append({**original, 'source_name': 'retention', 'family': selected['family'],
                    'endpoint_indices': indices, 'focus_endpoint_indices': np.empty(0, np.int64),
                    'background_endpoint_indices': indices, 'retention_source_episode_index': original_index,
                    'retention_view_sha256': sha256(view_path), 'retention_mask': selected['retention_mask'],
                    'included_count': n, 'focus_count': 0})
                self._arrays.append(self._arrays[original_index])  # Deliberate alias: no feature/action copy.
                rows += n; valid += selected['source_teacher_endpoint_count']
                invalid += selected['teacher_invalid_parent_target_rows']; families.add(selected['family'])
        if views:
            self.endpoints = np.concatenate(endpoint_parts)
            self.endpoints.flags.writeable = False
            self.source_names = sorted(set(self.source_names) | {'retention'})
        self.resident_bytes += extra_bytes if resident else 0
        self.manifest_hash = _canonical({'base_cache_sha256': [sha256(p) for p in self.paths],
                                        'retention_view_sha256': [sha256(p) for p in view_paths]})
        self.retention_overlap_report = {
            'retention_rows': rows, 'rows_also_dagger_valid': valid, 'rows_dagger_invalid': invalid,
            'episodes': sum(len(v['episodes']) for v in views), 'families': sorted(families),
            'source_cache_refs': artifacts, 'intentional_same_train_rows_across_distinct_objectives': bool(views),
            'original_DAgger_masks_unchanged': True, 'retention_target_semantics': TARGET_SEMANTICS,
            'feature_action_payload_bytes_copied': 0, 'retention_index_bytes_estimate': extra_bytes,
            'base_epoch_samples': self.base_epoch_samples, 'addressable_dataset_samples': len(self),
        }

    def _episode_arrays(self, index):
        episode = self.episodes[index]
        return super()._episode_arrays(episode.get('retention_source_episode_index', index))

    def epoch_order(self, seed, num_samples=None, source_weights=None, episode_balanced=True, focus_fraction=.5):
        return super().epoch_order(seed, num_samples=self.base_epoch_samples if num_samples is None else num_samples,
            source_weights=source_weights, episode_balanced=episode_balanced, focus_fraction=focus_fraction)
