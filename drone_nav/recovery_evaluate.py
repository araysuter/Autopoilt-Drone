"""Bounded MPS simulator evaluation of frozen action-conditioned recovery policies.

Normal flights use the training window and actual preceding 80 Hz commands.
Optional shorter-context/action-zero modes are explicit inference interventions,
not newly trained contracts. Geometry and teacher outputs never enter inference.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from .planner_evaluate import (checkpoint_sha256, checkpoint_suite, evaluate_rollouts,
    evaluation_families, evaluation_profile, family_for_seed, summarize)

SCHEMA = 'recovery-evaluation-v1'
TRAINER_V1 = 'action-recovery-training-v1'
TRAINER_RETENTION = 'action-recovery-training-v2-retention'
TRAINER_APPEARANCE = 'action-recovery-training-v3-appearance-origins'
CURRENT_POLICY_CACHE_SCHEMA = 'planner-current-policy-material-feature-cache-v1'
MODES = ('normal', 'short_context16', 'action_zero')
HISTORICAL_DEVELOPMENT = tuple(range(600000, 600120)) + tuple(range(600200, 600280)) + tuple(range(650000, 650040))
CONSUMED_TEST_SEEDS = tuple(range(700000, 700120))
SEED_ALIASES = {
    'training': ('train_scene_seeds', 'reserved_train_scene_seeds', 'train_used_scene_seeds'),
    'validation': ('validation_scene_seeds', 'reserved_validation_scene_seeds', 'validation_used_scene_seeds', 'eval_scene_seeds'),
    'retired_test': ('retired_test_scene_seeds', 'retired_test_seeds'),
    'development': ('development_scene_seeds', 'development_used_scene_seeds', 'observed_test_scene_seeds', 'previously_evaluated_test_scene_seeds'),
    'test_selection': ('test_selection_scene_seeds', 'test_selection_seeds', 'selection_scene_seeds',
                       'test_used_for_selection_scene_seeds', 'consumed_test_scene_seeds', 'consumed_scene_seeds'),
    'reserved_test': ('reserved_test_scene_seeds',),
}
SOURCE_FILES = ('recovery_evaluate.py', 'action_temporal_model.py', 'dagger_data.py',
                'planner_evaluate.py', 'planner_model.py', 'planner_sim.py', 'outdoor_env.py',
                'scene_suite.py', 'scenes.py', 'sim.py', 'recovery_training.py', 'recovery_teacher.py', 'retention_features.py',
                'appearance_features.py', 'appearance_sampling.py',
                'current_policy_features.py', 'current_policy_collection.py')
INFERENCE_SOURCE_FILES = ('action_temporal_model.py', 'dagger_data.py', 'planner_model.py',
                          'planner_sim.py', 'outdoor_env.py', 'scene_suite.py', 'scenes.py', 'sim.py')


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def seed_list(values, location):
    if not isinstance(values, (list, tuple, set)) or any(
            not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0 for seed in values):
        raise ValueError(f'Invalid seed reservations at {location}')
    return {int(seed) for seed in values}


def source_identity():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True, check=False)
    revision = result.stdout.strip() if result.returncode == 0 else None
    return {'git_revision': revision,
            'source_sha256': {name: checkpoint_sha256(root / 'drone_nav' / name) for name in SOURCE_FILES}}


def validate_supervision_policy(identity):
    """The retention schema changes supervision/sampling, not inference inputs."""
    schema = identity.get('schema')
    if schema not in (TRAINER_V1, TRAINER_RETENTION, TRAINER_APPEARANCE):
        raise ValueError('Unsupported recovery training schema')
    if schema in (TRAINER_RETENTION, TRAINER_APPEARANCE):
        expected = {'train_source_weights': {'anchor': .25, 'retention': .25, 'dagger': .5},
                    'validation_source_weights': {'anchor': .5, 'dagger': .5},
                    'anchor_supervision': 'frozen_parent_prediction',
                    'retention_supervision': 'frozen_parent_prediction',
                    'dagger_supervision': 'verified_new_teacher_valid_endpoints'}
        if 'source_weights' in identity or any(identity.get(key) != value for key, value in expected.items()):
            raise ValueError('Retention training/validation weights or supervision semantics differ')
    if schema == TRAINER_APPEARANCE:
        from .appearance_sampling import ORIGIN_WEIGHTS, origin_quotas
        count, appearance = identity.get('epoch_samples'), identity.get('appearance')
        expected = {'origin_weights': ORIGIN_WEIGHTS, 'epoch_budget': 'old_anchor_plus_old_dagger_only',
                    'validation_selection': 'unchanged_old_anchor_and_old_dagger_balanced',
                    'new_appearance_validation': 'reported_separately_not_used_for_checkpoint_selection'}
        required = set(expected) | {'origin_sample_quotas', 'compatibility_report_sha256', 'resolved_cache_refs'}
        if (type(count) is not int or count < 1 or not isinstance(appearance, dict)
                or set(appearance) != required
                or any(appearance.get(key) != value for key, value in expected.items())
                or not isinstance(appearance.get('origin_sample_quotas'), dict)
                or any(type(value) is not int for value in appearance['origin_sample_quotas'].values())
                or appearance.get('origin_sample_quotas') != origin_quotas(count)
                or not is_sha256(appearance.get('compatibility_report_sha256'))
                or not isinstance(appearance.get('resolved_cache_refs'), list)
                or not 2 <= len(appearance['resolved_cache_refs']) <= 32):
            raise ValueError('Appearance origins, fixed epoch budget or validation selection differ')
    return schema


def validate_checkpoint(saved, expected_settings, seeds, *, expected_model_metadata=None,
                        evaluation_role='development', selected_candidate=False):
    from .action_temporal_model import context_length_from_contract, contract_metadata
    if not isinstance(saved, dict):
        raise ValueError('Checkpoint must be a dictionary')
    context = context_length_from_contract(saved.get('model_contract'))
    if (saved.get('checkpoint_type') != 'recovery-training' or saved.get('resumable') is not True
            or not isinstance(saved.get('identity'), dict)
            or saved['identity'].get('schema') not in (TRAINER_V1, TRAINER_RETENTION, TRAINER_APPEARANCE)):
        raise ValueError('Only unedited recovery-training checkpoints may be evaluated')
    validate_supervision_policy(saved['identity'])
    if evaluation_role not in ('development', 'held_out'):
        raise ValueError('Invalid evaluation role')
    if evaluation_role == 'held_out' and not selected_candidate:
        raise ValueError('Held-out evaluation requires an explicitly selected candidate')
    requested = seed_list(seeds, 'evaluation_scene_seeds')
    if not requested or len(requested) != len(seeds):
        raise ValueError('Choose nonempty distinct evaluation seeds')
    if saved.get('environment_metadata') != expected_settings or saved.get('contract_hash') != canonical_sha256(expected_settings):
        raise ValueError('Checkpoint environment metadata/contract hash differs')
    metadata = saved.get('model_metadata')
    if not isinstance(metadata, dict) or any(metadata.get(key) != value for key, value in contract_metadata(context).items()):
        raise ValueError('Checkpoint action temporal model metadata differs')
    if metadata.get('parent_loaded') is not True or any(not is_sha256(metadata.get(key))
            for key in ('encoder_sha256', 'parent_checkpoint_sha256')):
        raise ValueError('Checkpoint lacks frozen parent/encoder provenance')
    if expected_model_metadata is not None and metadata != expected_model_metadata:
        raise ValueError('Checkpoint metadata differs from restored model')
    evidence = saved.get('update_evidence', {})
    if not isinstance(evidence, dict) or evidence.get('frozen_unchanged') is not True or not is_sha256(evidence.get('frozen_sha256')):
        raise ValueError('Checkpoint lacks frozen-parent update evidence')
    identity = saved['identity']
    if (identity.get('model_contract') != saved['model_contract'] or identity.get('context_length') != context
            or identity.get('environment_metadata') != expected_settings
            or identity.get('contract_hash') != saved['contract_hash']):
        raise ValueError('Checkpoint training identity differs from its contract')
    reservations = {category: set() for category in SEED_ALIASES}
    reservations['development'].update(HISTORICAL_DEVELOPMENT)
    reservations['test_selection'].update(CONSUMED_TEST_SEEDS)
    aliases = {alias: category for category, keys in SEED_ALIASES.items() for alias in keys}
    def walk(node, path):
        if isinstance(node, (list, tuple)):
            for index, item in enumerate(node):
                walk(item, f'{path}[{index}]')
        elif isinstance(node, dict):
            for key, value in node.items():
                if key in aliases:
                    reservations[aliases[key]].update(seed_list(value, f'{path}.{key}'))
                elif isinstance(value, (dict, list, tuple)):
                    walk(value, f'{path}.{key}')
    walk(saved, 'checkpoint')
    if not reservations['training'] or not reservations['validation']:
        raise ValueError('Checkpoint must declare training and validation scene reservations')
    if reservations['training'] & reservations['validation']:
        raise ValueError('Checkpoint training and validation reservations overlap')
    excluded = reservations['training'] | reservations['validation'] | reservations['retired_test']
    if evaluation_role == 'held_out':
        excluded |= reservations['development'] | reservations['test_selection']
    if requested & excluded:
        raise ValueError(f'Evaluation seeds overlap excluded lineage: {sorted(requested & excluded)}')
    if evaluation_role == 'held_out' and not requested <= reservations['reserved_test']:
        raise ValueError('Held-out seeds must be declared reserved_test_scene_seeds')
    return {'evaluation_role': evaluation_role, 'unseen_test_claim': evaluation_role == 'held_out',
            'selected_candidate': bool(selected_candidate), 'evaluation_scene_seeds': list(seeds),
            'scene_counts': {key: len(values) for key, values in reservations.items()},
            'reservation_sha256': canonical_sha256({key: sorted(values) for key, values in reservations.items()}),
            'development_overlap': sorted(requested & reservations['development']),
            'test_selection_overlap': sorted(requested & reservations['test_selection']), 'overlap': []}


def uses_current_policy_sidecars(references):
    """Dispatch only a hash-bound explicit sidecar schema, never a filename."""
    found = False
    for key in ('appearance_train_caches', 'appearance_validation_caches'):
        values = references.get(key, [])
        if not isinstance(values, list) or len(values) > 16:
            raise ValueError('Appearance cache references must be a bounded list')
        for reference in values:
            if (not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}
                    or not isinstance(reference['path'], str) or not Path(reference['path']).is_absolute()
                    or not is_sha256(reference['sha256'])):
                raise ValueError('Malformed immutable appearance reference')
            path = Path(reference['path'])
            if not path.is_file() or checkpoint_sha256(path) != reference['sha256']:
                raise ValueError('Appearance sidecar reference file hash differs')
            header = json.loads(path.read_text())
            if not isinstance(header, dict):
                raise ValueError('Appearance sidecar header must be an object')
            found |= header.get('schema_version') == CURRENT_POLICY_CACHE_SCHEMA
    return found


def validate_training_source(saved, current_source):
    identity = saved['identity'].get('source')
    recorded = identity.get('source_sha256') if isinstance(identity, dict) else None
    current = current_source.get('source_sha256')
    schema = saved['identity'].get('schema')
    required = INFERENCE_SOURCE_FILES + (('retention_features.py',) if schema in (TRAINER_RETENTION, TRAINER_APPEARANCE) else ())
    if schema == TRAINER_APPEARANCE:
        required += ('appearance_features.py', 'appearance_sampling.py')
        if uses_current_policy_sidecars(saved['identity'].get('references', {})):
            required += ('current_policy_features.py', 'current_policy_collection.py')
    if not isinstance(recorded, dict) or not isinstance(current, dict) or any(
            not is_sha256(recorded.get(name)) or recorded.get(name) != current.get(name)
            for name in required):
        raise ValueError('Inference model/command/simulator source differs from training identity')


def verify_references(saved):
    """Check small immutable manifest/report references; never embed ancestry."""
    from .recovery_training import verify_teacher_quality, load_evaluation_ledger
    references = saved.get('identity', {}).get('references')
    if not isinstance(references, dict):
        raise ValueError('Checkpoint lacks immutable training references')
    required = {'parent', 'teacher_quality', 'evaluation_ledger', 'train_caches', 'validation_caches'}
    schema = validate_supervision_policy(saved['identity'])
    expected_keys = required | ({'retention_views'} if schema in (TRAINER_RETENTION, TRAINER_APPEARANCE) else set())
    if schema == TRAINER_APPEARANCE:
        expected_keys |= {'appearance_train_caches', 'appearance_validation_caches'}
    if set(references) != expected_keys:
        raise ValueError('Checkpoint training reference keys differ')
    checked = {}
    def check(reference):
        if (not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}
                or not isinstance(reference['path'], str) or not Path(reference['path']).is_absolute()
                or not is_sha256(reference['sha256'])):
            raise ValueError('Malformed immutable training reference')
        path = Path(reference['path'])
        if not path.is_file() or checkpoint_sha256(path) != reference['sha256']:
            raise ValueError('Training reference file hash differs')
        return {'path': str(path), 'sha256': reference['sha256']}
    manifests = []
    for key in required:
        if key.endswith('_caches'):
            values = references[key]
            if not isinstance(values, list) or not values or len(values) > 16:
                raise ValueError('Training cache references must be a bounded nonempty list')
            checked[key] = [check(value) for value in values]
            for value in checked[key]:
                manifest = json.loads(Path(value['path']).read_text())
                split = 'train' if key == 'train_caches' else 'validation'
                if manifest.get('split') != split:
                    raise ValueError('Training cache reference split differs')
                if (manifest.get('source_name') not in ('anchor', 'dagger') or manifest.get('status') != 'complete'
                        or manifest.get('parent_checkpoint_sha256') != saved['model_metadata']['parent_checkpoint_sha256']
                        or manifest.get('encoder_sha256') != saved['model_metadata']['encoder_sha256']
                        or manifest.get('source_environment_metadata') != saved['environment_metadata']
                        or manifest.get('source_contract_hash') != saved['contract_hash']):
                    raise ValueError('Training cache provenance differs from checkpoint')
                reserved = seed_list(saved.get('train_scene_seeds' if split == 'train' else 'validation_scene_seeds'), split)
                episodes = manifest.get('episodes')
                if (not isinstance(episodes, list) or not episodes or any(not isinstance(episode, dict)
                        or type(episode.get('seed')) is not int or episode['seed'] not in reserved for episode in episodes)):
                    raise ValueError('Training cache scenes differ from checkpoint split lineage')
                manifests.append(manifest)
        else:
            checked[key] = check(references[key])
    base_manifests = list(manifests)
    if schema == TRAINER_APPEARANCE:
        for key in ('appearance_train_caches', 'appearance_validation_caches'):
            values = references[key]
            if not isinstance(values, list) or not values or len(values) > 16:
                raise ValueError('Appearance cache references must be a bounded nonempty list')
            checked[key] = [check(value) for value in values]
        all_refs = [value for key in ('train_caches', 'validation_caches',
                    'appearance_train_caches', 'appearance_validation_caches') for value in checked[key]]
        if len({(value['path'], value['sha256']) for value in all_refs}) != len(all_refs):
            raise ValueError('Appearance origins cannot duplicate or relabel existing cache references')
        if uses_current_policy_sidecars(checked):
            from .current_policy_features import validate_appearance_cache_splits
            # The adapter and raw producer are part of this checkpoint's source
            # contract, in addition to the immutable original inference files.
            validate_training_source(saved, source_identity())
        else:
            from .appearance_features import validate_appearance_cache_splits
        train, validation, compatibility = validate_appearance_cache_splits(
            [item['path'] for item in checked['train_caches'] + checked['appearance_train_caches']],
            [item['path'] for item in checked['validation_caches'] + checked['appearance_validation_caches']],
            check_hashes=True)
        new_train = train[len(checked['train_caches']):]
        new_validation = validation[len(checked['validation_caches']):]
        new_manifests = new_train + new_validation
        sidecars = checked['appearance_train_caches'] + checked['appearance_validation_caches']
        if (len(new_manifests) != len(sidecars) or any(
                manifest.get('appearance_compatibility', {}).get('sidecar_ref') != reference
                for manifest, reference in zip(new_manifests, sidecars))):
            raise ValueError('New appearance origins require their exact verified material sidecars')
        resolved = [manifest['resolved_cache_ref'] for manifest in new_manifests]
        if (len({(value['path'], value['sha256']) for value in resolved}) != len(resolved)
                or any((value['path'], value['sha256']) in
                       {(old['path'], old['sha256']) for old in checked['train_caches'] + checked['validation_caches']}
                       for value in resolved)):
            raise ValueError('Appearance origins must resolve to distinct new RGB caches')
        appearance = saved['identity']['appearance']
        report_sha = hashlib.sha256(json.dumps(compatibility, sort_keys=True).encode()).hexdigest()
        if (appearance['resolved_cache_refs'] != resolved
                or appearance['compatibility_report_sha256'] != report_sha):
            raise ValueError('Appearance compatibility report or resolved cache references differ')
        for split, values in (('train', new_train), ('validation', new_validation)):
            reserved = seed_list(saved.get('train_scene_seeds' if split == 'train' else 'validation_scene_seeds'), split)
            for manifest in values:
                if (manifest.get('source_name') != 'dagger' or manifest.get('split') != split
                        or manifest.get('status') != 'complete'
                        or manifest.get('parent_checkpoint_sha256') != saved['model_metadata']['parent_checkpoint_sha256']
                        or manifest.get('encoder_sha256') != saved['model_metadata']['encoder_sha256']
                        or manifest.get('source_environment_metadata') != saved['environment_metadata']
                        or manifest.get('source_contract_hash') != saved['contract_hash']
                        or not manifest.get('episodes') or any(type(episode.get('seed')) is not int
                            or episode['seed'] not in reserved for episode in manifest['episodes'])):
                    raise ValueError('Appearance cache parent/environment/split lineage differs from checkpoint')
        # The teacher gate sees all actual DAgger sources, as in training; only
        # the original caches below determine the unchanged optimizer budget.
        manifests = train + validation
    if checked['parent']['sha256'] != saved['model_metadata']['parent_checkpoint_sha256']:
        raise ValueError('Frozen parent reference differs from model metadata')
    quality = json.loads(Path(checked['teacher_quality']['path']).read_text())
    teacher = verify_teacher_quality(quality, manifests, checked['teacher_quality']['sha256'])
    if teacher != saved['identity'].get('teacher'):
        raise ValueError('Accepted teacher quality reference differs from training identity')
    ledger = load_evaluation_ledger(Path(checked['evaluation_ledger']['path']))
    for key, values in ledger.items():
        if not set(values) <= seed_list(saved.get(key), key):
            raise ValueError('Checkpoint does not preserve evaluation ledger reservations')
    if schema in (TRAINER_RETENTION, TRAINER_APPEARANCE):
        from .retention_features import validate_retention_view, RETENTION_SCHEMA, SELECTION_POLICY, TARGET_SEMANTICS
        if any({manifest['source_name'] for manifest in base_manifests if manifest['split'] == split} != {'anchor', 'dagger'}
               for split in ('train', 'validation')):
            raise ValueError('Retention pilot requires separate anchor/DAgger base sources in each split')
        base_counts = [manifest.get('included_count') for manifest in base_manifests if manifest['split'] == 'train']
        if (any(type(count) is not int or count < 1 for count in base_counts)
                or type(saved['identity'].get('epoch_samples')) is not int
                or saved['identity']['epoch_samples'] != sum(base_counts)):
            raise ValueError('Retention epoch sample count must equal unchanged base training endpoints')
        values = references['retention_views']
        if not isinstance(values, list) or not values or len(values) > 16:
            raise ValueError('Retention references must be a bounded nonempty list')
        checked['retention_views'] = [check(value) for value in values]
        train_refs = {(item['path'], item['sha256']) for item in checked['train_caches']}
        train_seeds = seed_list(saved.get('train_scene_seeds'), 'training')
        val_seeds = seed_list(saved.get('validation_scene_seeds'), 'validation')
        val_groups = {episode['scene_group_id'] for manifest in manifests if manifest['split'] == 'validation'
                      for episode in manifest['episodes'] if 'scene_group_id' in episode}
        seen = set()
        for reference in checked['retention_views']:
            view = validate_retention_view(reference['path'], check_hashes=True)
            source = view.get('source_cache_ref', {})
            expected = {'schema_version': RETENTION_SCHEMA, 'source_name': 'retention', 'split': 'train',
                        'selection_policy': SELECTION_POLICY, 'target_semantics': TARGET_SEMANTICS,
                        'parent_checkpoint_sha256': saved['model_metadata']['parent_checkpoint_sha256'],
                        'behavior_checkpoint_sha256': saved['model_metadata']['parent_checkpoint_sha256'],
                        'encoder_sha256': saved['model_metadata']['encoder_sha256'],
                        'source_contract_hash': saved['contract_hash'], 'source_environment_metadata': saved['environment_metadata'],
                        'teacher_labels_not_supervision': True, 'source_DAgger_masks_unchanged': True,
                        'actions_semantics': 'unchanged-source-previous-interval-mean4-last4-availability1'}
            if any(view.get(key) != value for key, value in expected.items()):
                raise ValueError('Retention view parent/action/selection supervision differs from checkpoint')
            if (source.get('path'), source.get('sha256')) not in train_refs:
                raise ValueError('Retention view does not alias the exact existing TRAIN cache')
            for episode in view['episodes']:
                key = (source['sha256'], episode['episode_id'])
                if key in seen:
                    raise ValueError('Duplicate retention episode across objective views')
                seen.add(key)
                if episode['seed'] not in train_seeds or episode['seed'] in val_seeds or episode['scene_group_id'] in val_groups:
                    raise ValueError('Retention view crosses training/validation seed or group lineage')
    return checked


def mode_semantics(mode, context_length):
    return {'trained_context_length': context_length,
            'inference_context_limit': 16 if mode == 'short_context16' else context_length,
            'action_history': 'all_zero_unavailable' if mode == 'action_zero' else 'actual_previous_interval_mean4_last4_available1',
            'inference_ablation': mode != 'normal',
            'interpretation': 'inference_dependency_probe_not_separately_trained_model' if mode != 'normal' else 'training_contract'}


def _summary(rows):
    result = summarize(rows)
    complete = [row for row in rows if row['complete']]
    result['timeout'] = float(np.mean([row['timeout'] for row in complete])) if complete else None
    return result


def _resume_rows(previous_report, *, modes, seeds, suite, environment, profile):
    if previous_report is None:
        return [], 0
    if not isinstance(previous_report, dict) or previous_report.get('schema') != SCHEMA or previous_report.get('status') != 'partial':
        raise ValueError('Resume requires a partial recovery evaluation report')
    rows, seen, partial = [], set(), 0
    previous = previous_report.get('episodes')
    if not isinstance(previous, list):
        raise ValueError('Resume report episodes must be a list')
    for row in previous:
        if not isinstance(row, dict):
            raise ValueError('Malformed resumed episode')
        key = (row.get('mode'), row.get('seed'))
        if (not isinstance(key[0], str) or type(key[1]) is not int or key[0] not in modes or key[1] not in seeds
                or key in seen or row.get('suite') != suite
                or row.get('family') != family_for_seed(environment, key[1], suite)
                or row.get('evaluation_profile') != profile['evaluation_profile']
                or type(row.get('complete')) is not bool):
            raise ValueError('Resume episode identity differs')
        seen.add(key)
        if row['complete']:
            for field in ('success', 'collision', 'out_of_bounds', 'altitude_violation', 'distance', 'simulation_time', 'timeout'):
                if not isinstance(row.get(field), (int, float, bool)) or not np.isfinite(row[field]):
                    raise ValueError('Malformed completed resumed episode')
            rows.append(dict(row))
        else:
            partial += 1
    return rows, partial


def evaluate_recovery_rollouts(session, *, env_factory, tracker_factory, context_length=128,
                               environment='mixed', start_seed=650040, episodes=40, max_steps=4800,
                               modes=('normal',), max_seconds=None, clock=time.monotonic,
                               started_at=None, suite='diverse20-v1', scene_perturbation=None,
                               previous_report=None, progress_callback=None):
    """Reuse checked physics, recording executed commands through an env proxy.

    session.predict receives copied numpy frame/state/action9 only. Commands are
    clipped to PlannerEnv's public limits before being passed to its step(), then
    recorded. Thus prediction at t cannot see any commands chosen after t.
    Partial episodes restart from reset on resume; completed episodes are reused.
    """
    if type(context_length) is not int or context_length not in (64, 128):
        raise ValueError('context_length must be 64 or 128')
    if (type(episodes) is not int or episodes < 1 or type(max_steps) is not int or max_steps < 1
            or type(start_seed) is not int or start_seed < 0):
        raise ValueError('Positive episodes/steps and nonnegative integer seed required')
    if not modes or len(set(modes)) != len(modes) or any(mode not in MODES for mode in modes):
        raise ValueError('Choose distinct normal, short_context16, or action_zero modes')
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('max_seconds must be positive and finite')
    if not callable(getattr(session, 'set_context_limit', None)):
        raise ValueError('Session must explicitly support an inference context limit')
    from .dagger_data import COMMAND_LOW, COMMAND_HIGH, previous_interval_action9
    families = evaluation_families(suite, environment)
    profile = evaluation_profile(suite, scene_perturbation)
    seeds = list(range(start_seed, start_seed + episodes))
    records, restarted = _resume_rows(previous_report, modes=modes, seeds=seeds, suite=suite,
                                      environment=environment, profile=profile)
    completed_keys = {(row['mode'], row['seed']) for row in records}
    started = clock() if started_at is None else started_at
    resets, stopped = 0, False

    def report():
        ordered = sorted(records, key=lambda row: (modes.index(row['mode']), row['seed']))
        completed = sum(row['complete'] for row in ordered)
        requested = episodes * len(modes)
        coverage = {}
        for mode in modes:
            covered = {row['family'] for row in ordered if row['mode'] == mode and row['complete']}
            coverage[mode] = {'expected_families': len(families), 'completed_families': len(covered),
                              'missing_families': sorted(set(families) - covered),
                              'all_families_evaluated': set(families) <= covered}
        return {'schema': SCHEMA, 'evaluation_kind': 'simulator_learned_action_temporal_policy_replay',
                'status': 'complete' if completed == requested else 'partial',
                'stop_reason': 'all_requested_episodes_completed' if completed == requested else 'wall_time_budget',
                'requested_episodes': requested, 'completed_episodes': completed,
                'episodes_per_mode': episodes, 'start_seed': start_seed, 'max_steps': max_steps,
                'max_seconds': max_seconds, 'wall_seconds': clock() - started,
                'environment': environment, 'scene_suite': suite, 'environment_families': list(families), **profile,
                'modes': list(modes), 'mode_semantics': {mode: mode_semantics(mode, context_length) for mode in modes},
                'summary': {mode: _summary([row for row in ordered if row['mode'] == mode]) for mode in modes},
                'summary_by_family': {family: {mode: _summary([row for row in ordered if row['mode'] == mode and row['family'] == family])
                                              for mode in modes} for family in families},
                'family_coverage': coverage, 'episodes': ordered,
                'memory': {'context_length': context_length, 'observation_hz': 10, 'resets': resets,
                           'reset_between_episodes_and_modes': True, 'hidden_state': 'zero_at_every_window'},
                'commands': {'hz': 80, 'substeps_per_observation': 8,
                             'alignment': 'observation_i_uses_only_executed_interval_i_minus_1',
                             'meaning': 'clipped_world_velocity_xyz_mps_yaw_rate_radps_setpoints_not_motor_commands'},
                'resume': {'completed_episodes_reused': len(completed_keys), 'partial_episodes_restarted': restarted},
                'limits': 'Simulator-only local-history evidence; no whole-flight memory or real-flight certification.'}

    try:
        for mode in modes:
            session.set_context_limit(16 if mode == 'short_context16' else context_length)
            for seed in seeds:
                if (mode, seed) in completed_keys:
                    continue
                remaining = None if max_seconds is None else max_seconds - (clock() - started)
                if remaining is not None and remaining <= 0:
                    stopped = True
                    break
                session.reset()
                resets += 1
                pending, observation_count, executed_steps = [], 0, 0

                class EnvProxy:
                    def __init__(self, **kwargs):
                        self.manager = self.env = env_factory(**kwargs)
                    def __enter__(self):
                        self.env = self.manager.__enter__()
                        return self
                    def __exit__(self, *args):
                        return self.manager.__exit__(*args)
                    def __getattr__(self, name):
                        return getattr(self.env, name)
                    def reset(self, value):
                        return self.env.reset(value)
                    def step(self, action):
                        nonlocal executed_steps
                        executed = np.clip(np.asarray(action, dtype=np.float32), COMMAND_LOW, COMMAND_HIGH).astype(np.float32)
                        result = self.env.step(executed.copy())
                        pending.append(executed.copy())
                        executed_steps += 1
                        return result

                def predict(frame, state):
                    nonlocal observation_count
                    if observation_count == 0:
                        if pending:
                            raise ValueError('First observation unexpectedly has executed commands')
                        action9 = np.zeros(9, dtype=np.float32)
                    else:
                        if len(pending) != 8:
                            raise ValueError('Observation must follow exactly eight executed 80 Hz commands')
                        intervals = np.zeros((2, 8, 4), dtype=np.float32)
                        intervals[0] = np.stack(pending)
                        action9 = previous_interval_action9(intervals, np.array([8, 0], dtype=np.uint8), 1)
                    pending.clear()
                    observation_count += 1
                    if mode == 'action_zero':
                        action9.fill(0)
                    return session.predict(frame.copy(), state.copy(), action9)

                def no_expert(_):
                    raise RuntimeError('Recovery student evaluation cannot invoke an expert')

                result = evaluate_rollouts(predict, env_factory=EnvProxy, tracker_factory=tracker_factory,
                    expert=no_expert, environment=environment, start_seed=seed, episodes=1,
                    max_steps=max_steps, modes=('normal',), max_seconds=remaining, clock=clock,
                    suite=suite, scene_perturbation=scene_perturbation)
                for raw in result['episodes']:
                    row = dict(raw, mode=mode, inference_ablation=mode != 'normal', executed_command_steps=executed_steps)
                    row['timeout'] = bool(row['complete'] and row['stop_reason'] == 'episode_time_limit'
                                          and not any(row[key] for key in ('success', 'collision', 'out_of_bounds')))
                    records.append(row)
                if progress_callback:
                    progress_callback(report())
                if result['status'] != 'complete':
                    stopped = True
                    break
            if stopped:
                break
    finally:
        session.reset()
        resets += 1
    return report()


def validate_resume(previous, identity):
    if (not isinstance(previous, dict) or previous.get('schema') != SCHEMA or previous.get('status') != 'partial'
            or previous.get('identity') != identity):
        raise ValueError('Resume report checkpoint/source/references/configuration identity differs')


def atomic_report(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.recovery-evaluation-', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--checkpoint', required=True, type=Path)
    result.add_argument('--output', required=True, type=Path)
    result.add_argument('--resume', type=Path, help='Explicitly resume this same partial --output report')
    result.add_argument('--environment', default='mixed')
    result.add_argument('--suite', choices=('outdoor-v1', 'diverse20-v1'))
    result.add_argument('--scene-perturbation', choices=('corrective-geometry-v1',))
    result.add_argument('--start-seed', type=int, default=650040)
    result.add_argument('--episodes', type=int, default=40)
    result.add_argument('--evaluation-role', choices=('development', 'held_out'), default='development')
    result.add_argument('--selected-candidate', action='store_true', help='Declare this candidate selected before consuming reserved tests')
    result.add_argument('--max-steps', type=int, default=4800)
    result.add_argument('--max-seconds', type=float, default=3600)
    result.add_argument('--source-commit', help='Require this exact current Git revision')
    result.add_argument('--device', choices=('mps',), default='mps')
    result.add_argument('--modes', choices=MODES, nargs='+', default=['normal'])
    return result


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if (args.start_seed < 0 or args.episodes < 1 or args.max_steps < 1
            or not np.isfinite(args.max_seconds) or args.max_seconds <= 0 or len(set(args.modes)) != len(args.modes)):
        cli.error('Require nonnegative seeds, positive episode/step/time budgets, and distinct modes')
    if args.output.exists() and not args.resume:
        cli.error('Choose a new output file or explicitly resume the same partial report')
    if args.resume and (not args.resume.is_file() or args.resume.resolve() != args.output.resolve()):
        cli.error('--resume must identify the existing partial --output file')
    if args.evaluation_role == 'held_out' and not args.selected_candidate:
        cli.error('Held-out evaluation requires --selected-candidate')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0').lower() not in ('0', 'false', ''):
        cli.error('Disable MPS fallback; strict Studio MPS is required')
    started = time.monotonic()
    import torch
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        cli.error('Studio MPS is required; no device fallback')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    before_source = source_identity()
    if not before_source['git_revision'] or (args.source_commit and args.source_commit != before_source['git_revision']):
        raise ValueError('Current source revision cannot be verified or differs from --source-commit')
    before = checkpoint_sha256(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    from .action_temporal_model import (ActionTemporalWaypointPlanner, ActionTemporalPlannerSession,
                                       context_length_from_contract, load_action_temporal_state, PARENT_MODEL_CONTRACT)
    from .planner_sim import PlannerEnv, WaypointTracker, planner_settings
    from .temporal_training import tensor_fingerprint
    suite = checkpoint_suite(saved, args.suite)
    settings = planner_settings(suite)
    seeds = list(range(args.start_seed, args.start_seed + args.episodes))
    split = validate_checkpoint(saved, settings, seeds, evaluation_role=args.evaluation_role, selected_candidate=args.selected_candidate)
    validate_training_source(saved, before_source)
    references = verify_references(saved)
    context = context_length_from_contract(saved['model_contract'])
    model = ActionTemporalWaypointPlanner(context_length=context)
    load_action_temporal_state(model, saved)
    validate_checkpoint(saved, settings, seeds, expected_model_metadata=model.parameter_metadata(),
                        evaluation_role=args.evaluation_role, selected_candidate=args.selected_candidate)
    parent_saved = torch.load(references['parent']['path'], map_location='cpu', weights_only=False)
    if parent_saved.get('model_contract') != PARENT_MODEL_CONTRACT or set(parent_saved.get('model', {})) != set(model.parent.state_dict()):
        raise ValueError('Original frozen parent reference contract/tensors differ')
    if any(not torch.equal(value.detach().cpu(), parent_saved['model'][name].detach().cpu())
           for name, value in model.parent.state_dict().items()):
        raise ValueError('Restored parent differs from original frozen parent checkpoint')
    del parent_saved
    frozen_before = tensor_fingerprint(model, trainable=False)
    temporal_before = tensor_fingerprint(model, trainable=True)
    if frozen_before != saved['update_evidence']['frozen_sha256']:
        raise ValueError('Restored frozen tensors differ from training update evidence')
    model.to('mps').eval()
    if any(parameter.requires_grad for parameter in model.parent.parameters()):
        raise ValueError('Restored parent is not frozen')
    inner = ActionTemporalPlannerSession(model)

    class NumpySession:
        context_limit = context
        def reset(self):
            inner.reset()
        def set_context_limit(self, value):
            if value not in (16, context):
                raise ValueError('Unsupported inference context limit')
            self.context_limit = value
        def predict(self, frame, state, action9):
            for history in (inner.features, inner.states, inner.actions):
                while len(history) >= self.context_limit:
                    history.popleft()
            return inner.predict(torch.from_numpy(frame), torch.from_numpy(state), torch.from_numpy(action9)).cpu().numpy()

    identity = {'schema': SCHEMA, 'checkpoint_sha256': before, 'model_contract': model.model_contract,
                'model_metadata_sha256': canonical_sha256(saved['model_metadata']),
                'source': before_source, 'training_references_sha256': canonical_sha256(references),
                'suite': suite, 'environment': args.environment, 'scene_perturbation': args.scene_perturbation,
                'evaluation_role': args.evaluation_role, 'selected_candidate': args.selected_candidate,
                'scene_seeds': seeds, 'max_steps': args.max_steps, 'modes': args.modes}
    previous = json.loads(args.resume.read_text()) if args.resume else None
    if previous is not None:
        validate_resume(previous, identity)
    base = {'created_utc': datetime.now(timezone.utc).isoformat(), 'identity': identity,
            'source_commit': before_source['git_revision'], 'source_sha256': before_source['source_sha256'],
            'checkpoint': str(args.checkpoint), 'checkpoint_sha256': before,
            'model_contract': model.model_contract, 'model_metadata': saved['model_metadata'],
            'environment_metadata': settings, 'device': 'mps', 'mps_fallback': False,
            'training_source_commit': saved.get('source_commit'),
            'training_source_identity_sha256': canonical_sha256(saved['identity'].get('source', {})),
            'training_references': references, 'teacher_provenance': saved['identity']['teacher'],
            'split_validation': split, 'evaluation_role': args.evaluation_role,
            'unseen_test_claim': args.evaluation_role == 'held_out',
            'physics_and_render': 'CPU PyBullet TinyRenderer; learned planner inference strictly Studio MPS'}
    latest = {'schema': SCHEMA, 'status': 'partial', 'stop_reason': 'setup_complete', 'episodes': []}
    def progress(result):
        nonlocal latest
        latest = result
        atomic_report(args.output, {**result, **base, 'status': 'partial',
                                  'stop_reason': 'final_verification_pending', 'verification_status': 'pending'})
    if not args.resume:
        progress(latest)
    try:
        result = evaluate_recovery_rollouts(NumpySession(), env_factory=PlannerEnv, tracker_factory=WaypointTracker,
            context_length=context, environment=args.environment, start_seed=args.start_seed, episodes=args.episodes,
            max_steps=args.max_steps, modes=tuple(args.modes), max_seconds=args.max_seconds, started_at=started,
            suite=suite, scene_perturbation=args.scene_perturbation, previous_report=previous, progress_callback=progress)
        after = checkpoint_sha256(args.checkpoint)
        after_source = source_identity()
        if after != before or after_source != before_source or verify_references(saved) != references:
            raise RuntimeError('Checkpoint, source, or immutable training references changed during evaluation')
        if tensor_fingerprint(model, trainable=False) != frozen_before:
            raise RuntimeError('Frozen parent tensors changed during evaluation')
        if tensor_fingerprint(model, trainable=True) != temporal_before:
            raise RuntimeError('Learned model tensors changed during evaluation')
        result.update(base, checkpoint_sha256_after=after, checkpoint_unchanged=True, source_unchanged=True,
                      frozen_parent_unchanged=True, learned_weights_unchanged=True, verification_status='verified')
        atomic_report(args.output, result)
        print(json.dumps({'output': str(args.output), 'status': result['status'], 'summary': result['summary']}), flush=True)
        return 0 if result['status'] == 'complete' else 2
    except BaseException as error:
        atomic_report(args.output, {**latest, **base, 'status': 'failed', 'verification_status': 'failed',
                                  'error': f'{type(error).__name__}: {error}'})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
