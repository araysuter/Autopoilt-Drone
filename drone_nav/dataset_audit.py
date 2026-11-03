"""Immutable, original-row target masks and diagnostics for planner sequences.

Masking is a label decision, never a trajectory compaction: observations and
timestamps remain in their source shards. Discontinuities are diagnostics only.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .planner_data import file_hash, validate_manifest, _manifest_path, _safe_array_path

SCHEMA = 'planner-sequence-audit-v1'
POLICY = {
    'version': 'memory-round-001-conservative-targets-v1',
    'invalid_expert_targets': 'exclude',
    'original_failed_expert_episodes': 'exclude',
    'replanned_route': 'provisional_quarantine_hidden_recovery_route_history',
    'corrective_failed_flights': 'retain_otherwise_valid_targets',
    'target_discontinuities': 'diagnostic_only',
    'source_rows': 'preserve_original_indexes_and_timestamps',
}


def write_json(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


class ExactConflictIndex:
    """Exact state prefilter; read images only for different-target candidates.

    All row references are retained, so a differing image at an earlier duplicate
    cannot hide a later conflict. No quantization or scene/route inference is used.
    """
    def __init__(self):
        self.states = {}
        self.comparisons = self.conflicts = self.duplicate_states = 0
        self.examples = []

    def add_episode(self, source, episode, root, states, targets):
        frame_path = _safe_array_path(root, episode['frames'])
        frames = None
        for row, (state, target) in enumerate(zip(states, targets)):
            state_key, target_key = state.tobytes(), target.tobytes()
            previous = self.states.get(state_key)
            reference = (str(frame_path), row, target_key, source, episode['scene_id'])
            if previous is None:
                self.states[state_key] = [reference]
                continue
            self.duplicate_states += 1
            for old_path, old_row, old_target, old_source, old_scene in previous:
                if target_key == old_target:
                    continue
                if frames is None:
                    frames = np.load(frame_path, mmap_mode='r', allow_pickle=False)
                old_frames = frames if old_path == str(frame_path) else np.load(old_path, mmap_mode='r', allow_pickle=False)
                self.comparisons += 1
                if np.array_equal(frames[row], old_frames[old_row]):
                    self.conflicts += 1
                    if len(self.examples) < 30:
                        self.examples.append({'a': [old_source, old_scene, old_row],
                                              'b': [source, episode['scene_id'], row]})
            previous.append(reference)

    def report(self):
        return {'scope': 'all_audited_sources_all_observed_rows_exact_float32_state_and_uint8_image',
                'unique_state_byte_patterns': len(self.states),
                'repeated_exact_state_rows': self.duplicate_states,
                'different_target_candidate_image_comparisons': self.comparisons,
                'identical_state_image_different_target_pairs': self.conflicts,
                'examples': self.examples,
                'limitation': 'Exact equality only; does not prove absence of perceptual aliasing or hidden teacher history.'}


def target_mask(episode, valid, status_names, original):
    """Return a bool mask and disjoint exclusion reason counts."""
    n = episode['n']
    reasons = np.full(n, 'included', dtype=object)
    reasons[~valid] = 'invalid_expert_target'
    recovery = status_names == 'replanned_route'
    reasons[(reasons == 'included') & recovery] = 'provisional_recovery_cache_quarantine'
    if original and episode.get('collection_mode', 'expert') == 'expert' and not episode.get('outcome', {}).get('success', False):
        reasons[reasons == 'included'] = 'original_failed_expert_episode'
    return reasons == 'included', dict(Counter(reasons.tolist()))


def audit_source(source_name, source, destination, *, conflict_index=None):
    """Validate every declared shard hash, then publish a separate audit overlay."""
    path = _manifest_path(source).resolve()
    manifest = validate_manifest(path, check_hashes=True)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination/'masks').mkdir()
    episodes, totals, statuses, family_rows, modes = [], Counter(), Counter(), Counter(), Counter()
    failed_episodes = Counter()
    original = source_name.startswith('original_')
    for index, episode in enumerate(manifest['episodes']):
        n = episode['n']
        arrays = {key: np.load(_safe_array_path(path.parent, episode[key]), mmap_mode='r', allow_pickle=False)[:n]
                  for key in ('states', 'targets', 'timestamps')}
        states, targets, timestamps = (arrays[key] for key in ('states', 'targets', 'timestamps'))
        valid = (np.load(_safe_array_path(path.parent, episode['expert_valid']), mmap_mode='r', allow_pickle=False)[:n]
                 if 'expert_valid' in episode else np.ones(n, dtype=bool))
        if 'expert_status' in episode:
            codes = np.load(_safe_array_path(path.parent, episode['expert_status']), mmap_mode='r', allow_pickle=False)[:n]
            names = np.array([episode['expert_status_legend'][str(int(code))] for code in codes])
        else:
            names = np.full(n, 'legacy_untracked', dtype=object)
        mask, reasons = target_mask(episode, valid, names, original)
        mask_path = destination/'masks'/f'{index:05d}.npy'
        np.save(mask_path, mask, allow_pickle=False)
        jump = np.max(np.linalg.norm(np.diff(targets, axis=0), axis=-1), axis=-1) if n > 1 else np.empty(0)
        distance = np.linalg.norm(states[:, :3], axis=1)
        best = np.minimum.accumulate(distance)
        progress = float(distance[0]) - distance
        horizon = float(distance[0])
        bins = np.histogram(np.clip(progress/max(horizon, 1e-12), 0, 1), bins=np.linspace(0, 1, 11))[0]
        diagnostics = {
            'state_channel_min': states.min(axis=0).astype(float).tolist(),
            'state_channel_max': states.max(axis=0).astype(float).tolist(),
            'target_coordinate_min_m': targets.min(axis=(0, 1)).astype(float).tolist(),
            'target_coordinate_max_m': targets.max(axis=(0, 1)).astype(float).tolist(),
            'target_jump_over_0_5m': int((jump > .5).sum()),
            'target_jump_over_1m': int((jump > 1.).sum()),
            'max_target_jump_m': float(jump.max()) if len(jump) else 0.,
            'near_stationary_rows': int((np.linalg.norm(np.diff(states[:, :3], axis=0), axis=1) < .005).sum()),
            'distance_to_goal_start_m': float(distance[0]), 'distance_to_goal_end_m': float(distance[-1]),
            'distance_to_goal_best_m': float(best[-1]),
            'rows_more_than_2s_without_0_05m_best_progress': int(sum(best[i-20]-best[i] < .05 for i in range(20, n))),
            'goal_progress_decile_rows': bins.tolist(),
            'replanned_route_rows': int((names == 'replanned_route').sum()),
            'explicit_invalid_rows': int((~valid).sum()),
            'timestamps_start_s': float(timestamps[0]), 'timestamps_end_s': float(timestamps[-1]),
        }
        if conflict_index is not None:
            conflict_index.add_episode(source_name, episode, path.parent, states, targets)
        episodes.append({'scene_id': episode['scene_id'], 'seed': episode['seed'],
                         'family': episode['family'], 'collection_mode': episode.get('collection_mode', 'expert'),
                         'success': bool(episode.get('outcome', {}).get('success', False)),
                         'n': n, 'mask': str(mask_path.relative_to(destination)),
                         'mask_sha256': file_hash(mask_path), 'included_count': int(mask.sum()),
                         'reason_counts': reasons, 'status_counts': dict(Counter(names.tolist())),
                         'diagnostics': diagnostics})
        totals.update(reasons)
        totals['rows'] += n
        if 'expert_valid' in episode:
            totals['explicit_valid_rows'] += int(valid.sum())
            totals['explicit_invalid_rows'] += int((~valid).sum())
        else:
            totals['legacy_untracked_rows'] += n
        totals['target_jump_over_0_5m'] += diagnostics['target_jump_over_0_5m']
        totals['target_jump_over_1m'] += diagnostics['target_jump_over_1m']
        totals['near_stationary_rows'] += diagnostics['near_stationary_rows']
        statuses.update(names.tolist())
        family_rows[episode['family']] += n
        modes[episode.get('collection_mode', 'expert')] += 1
        if not episode.get('outcome', {}).get('success', False):
            failed_episodes[episode.get('collection_mode', 'expert')] += 1
    report = {'schema_version': SCHEMA, 'source_name': source_name,
              'audit_implementation_sha256': file_hash(__file__),
              'source_manifest': str(path), 'source_manifest_sha256': file_hash(path),
              'source_split': manifest['split'], 'source_contract': manifest['contract'],
              'source_contract_hash': manifest['contract_hash'], 'policy': POLICY,
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'validation': {'all_declared_array_sha256': 'passed', 'shape_dtype_finite': 'passed',
                             'timestamps_strictly_10hz_original_order': 'passed', 'target_contract_range': 'passed'},
              'episodes': episodes, 'totals': dict(totals), 'status_counts': dict(statuses),
              'family_rows': dict(family_rows), 'collection_mode_episodes': dict(modes),
              'failed_episodes_by_mode': dict(failed_episodes),
              'limitations': ['Legacy labels have no stored validity or recovery-route status.',
                             'Recovery quarantine is provisional; status does not distinguish newly computed and reused recovery routes.',
                             'Target jumps, low progress, and failed corrective flights are diagnostics, not automatic corruption.']}
    write_json(destination/'audit.json', report)
    return report


def audit_sources(sources, output):
    """Audit named original/corrective train/validation sources without mutation."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'Choose a new versioned audit directory: {output}')
    output.mkdir(parents=True)
    manifests = {name: json.loads(_manifest_path(path).read_text()) for name, path in sources.items()}
    train = {e['scene_id'] for name, m in manifests.items() if m['split'] == 'train' for e in m['episodes']}
    validation = {e['scene_id'] for name, m in manifests.items() if m['split'] == 'validation' for e in m['episodes']}
    overlap = sorted(train & validation)
    reserved = sorted({int(e['seed']) for m in manifests.values() if m['split'] == 'train' for e in m['episodes']
                       if 600000 <= int(e['seed']) < 600120 or 600200 <= int(e['seed']) < 600280})
    if overlap or reserved:
        raise ValueError(f'scene split leakage: overlaps={overlap}, fresh reserved train seeds={reserved}')
    conflicts = ExactConflictIndex()
    reports = {}
    for name, source in sources.items():
        report = audit_source(name, source, output/name, conflict_index=conflicts)
        reports[name] = {'audit': f'{name}/audit.json', 'audit_sha256': file_hash(output/name/'audit.json'),
                         'source_manifest_sha256': report['source_manifest_sha256'],
                         'episodes': len(report['episodes']), 'totals': report['totals'],
                         'status_counts': report['status_counts'],
                         'failed_episodes_by_mode': report['failed_episodes_by_mode']}
        print(json.dumps({'source': name, **reports[name]}), flush=True)
    summary = {'schema_version': SCHEMA, 'policy': POLICY, 'sources': reports,
               'audit_implementation_sha256': file_hash(__file__),
               'split_validation': {'train_validation_scene_overlap': overlap,
                                    'reserved_fresh600000_600119_600200_600279_training_seeds': reserved},
               'exact_input_conflicts': conflicts.report(),
               'recovery_cache_audit': {
                   'teacher_history': 'recovery route cached in env._expert_recovery_route until scene reset',
                   'student_input': 'RGB frame plus state13; recovery route/cache absent',
                   'stored_status': 'replanned_route conflates recomputation and reuse; cannot reconstruct cache from shards',
                   'decision': 'provisional quarantine of all explicitly tagged replanned_route rows; no source rows removed'}}
    write_json(output/'summary.json', summary)
    return summary
