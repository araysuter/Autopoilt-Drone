"""Bounded simulator evaluation of the causal 16-observation waypoint planner.

The existing physical rollout checks and tracker are reused without changing
their cadence or student inputs. Flight memory is reset at every episode and
ablation boundary. This evaluator never supplies geometry or expert state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from numbers import Integral
import os
from pathlib import Path
import time

import numpy as np

from .planner_evaluate import (checkpoint_sha256, checkpoint_suite, evaluate_rollouts,
    evaluation_families, evaluation_profile, source_commit, summarize)


MODEL_CONTRACT = 'mobilenetv3large224-state13-context16-gru256-waypoints3-v1'
MODES = ('normal', 'blank', 'shuffle', 'memory_reset')
# These 200 scenes have already informed the corrective-model comparison. They
# remain useful development evidence, but cannot become unseen tests again.
PREVIOUSLY_OBSERVED_TEST_SEEDS = tuple(range(600000, 600120)) + tuple(range(600200, 600280))
TEMPORAL_METADATA = {
    'model_contract': MODEL_CONTRACT,
    'parent_model_contract': 'mobilenetv3large224-state13-world-waypoints3-v1',
    'context_length': 16, 'observation_hz': 10,
    'maximum_context_span_seconds': 1.5,
    'feature_dim': 3840, 'state_dim': 13, 'hidden_dim': 256,
    'padding': 'left_aligned_prefix_right_padding',
    'hidden_state': 'zero_at_every_window_no_cross_flight_state',
    'previous_commands': 'unavailable_not_used',
    'image_shape': [224, 224, 3], 'waypoint_shape': [3, 3],
    'waypoint_frame': 'world_relative_to_current_position',
    'waypoint_axis_limits_m': [2., 2., .5], 'batch_norm_running_stats': 'frozen',
}


def _seed_list(values, path):
    if not isinstance(values, (list, tuple, set)) or any(
            not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0 for seed in values):
        raise ValueError(f'Invalid checkpoint seed reservations at {path}')
    return {int(seed) for seed in values}


def validate_checkpoint(saved: dict, expected_settings: dict, seeds: list[int], *,
                        expected_model_metadata: dict | None = None,
                        evaluation_role='development') -> dict:
    """Validate the new contract and preserve ancestral split reservations.

    Reserved tests are intended for evaluation and are not contamination.
    Development and test-selection use are tracked separately from untouched
    reservations. Even a new geometry recipe cannot restore unseen status.
    """
    if evaluation_role not in ('development', 'held_out'):
        raise ValueError('evaluation_role must be development or held_out')
    requested = _seed_list(seeds, 'evaluation_scene_seeds')
    if not requested or len(requested) != len(seeds):
        raise ValueError('Choose nonempty distinct evaluation scene seeds')
    if saved.get('model_contract') != MODEL_CONTRACT:
        raise ValueError('Incompatible temporal model contract')
    if saved.get('environment_metadata') != expected_settings:
        raise ValueError('Checkpoint environment metadata mismatch')
    metadata = saved.get('model_metadata')
    if not isinstance(metadata, dict):
        raise ValueError('Checkpoint is missing model_metadata')
    differences = [key for key, value in TEMPORAL_METADATA.items() if metadata.get(key) != value]
    if differences:
        raise ValueError('Checkpoint temporal metadata mismatch: ' + ', '.join(differences))
    if expected_model_metadata is not None and metadata != expected_model_metadata:
        raise ValueError('Checkpoint model_metadata differs from restored model metadata')
    for key in ('encoder_sha256', 'parent_checkpoint_sha256'):
        value = metadata.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'Checkpoint model_metadata must declare {key}')
    if metadata.get('parent_loaded') is not True:
        raise ValueError('Temporal checkpoint must declare its loaded frozen parent')
    fields = {
        'training': ('train_scene_seeds', 'reserved_train_scene_seeds', 'train_used_scene_seeds'),
        'validation': ('validation_scene_seeds', 'reserved_validation_scene_seeds',
                       'validation_used_scene_seeds', 'eval_scene_seeds'),
        'retired_test': ('retired_test_scene_seeds', 'retired_test_seeds'),
        'development': ('development_scene_seeds', 'development_used_scene_seeds',
                        'observed_test_scene_seeds', 'previously_evaluated_test_scene_seeds'),
        'test_selection': ('test_selection_scene_seeds', 'selection_scene_seeds',
                           'test_used_for_selection_scene_seeds', 'test_selection_seeds'),
        'reserved_test': ('reserved_test_scene_seeds',),
    }
    reservations = {category: set() for category in fields}
    reservations['development'].update(PREVIOUSLY_OBSERVED_TEST_SEEDS)
    sources = [{'path': 'evaluator.previously_observed_200_scene_comparison',
                'category': 'development', 'scene_count': len(PREVIOUSLY_OBSERVED_TEST_SEEDS)}]
    def collect(node, path):
        if isinstance(node, list):
            for index, entry in enumerate(node):
                collect(entry, f'{path}[{index}]')
        elif isinstance(node, dict):
            for key, value in node.items():
                for category, keys in fields.items():
                    if key in keys:
                        values = _seed_list(value, f'{path}.{key}')
                        reservations[category].update(values)
                        sources.append({'path': f'{path}.{key}', 'category': category,
                                        'scene_count': len(values)})
                if isinstance(value, (dict, list)):
                    collect(value, f'{path}.{key}')
    collect(saved, 'checkpoint')
    if not any(row['category'] == 'training' for row in sources) or not any(
            row['category'] == 'validation' for row in sources):
        raise ValueError('Checkpoint must declare training and validation scene reservations')
    excluded_categories = ['training', 'validation', 'retired_test']
    if evaluation_role == 'held_out':
        excluded_categories += ['development', 'test_selection']
    excluded = set().union(*(reservations[key] for key in excluded_categories))
    overlap = requested & excluded
    if overlap:
        raise ValueError(f'Evaluation scene seeds overlap {"/".join(excluded_categories)}: {sorted(overlap)}')
    if evaluation_role == 'held_out' and not requested <= reservations['reserved_test']:
        raise ValueError('Held-out scenes must belong to declared reserved_test_scene_seeds')
    return {
        'evaluation_role': evaluation_role, 'unseen_test_claim': evaluation_role == 'held_out',
        'evaluation_scene_seeds': list(seeds), 'excluded_scene_seeds': sorted(excluded),
        'overlap': [], 'reservation_sources': sources,
        'scene_counts': {key: len(values) for key, values in reservations.items()},
        'development_overlap': sorted(requested & reservations['development']),
        'test_selection_overlap': sorted(requested & reservations['test_selection']),
        'reserved_test_scene_seeds': sorted(reservations['reserved_test']),
    }


def evaluate_temporal_rollouts(session, *, env_factory, tracker_factory,
                               environment='mixed', start_seed=650000, episodes=20,
                               max_steps=4800, modes=('normal',), max_seconds=None,
                               clock=time.monotonic, started_at=None,
                               suite='diverse20-v1', scene_perturbation=None,
                               reset_memory_each_frame=False) -> dict:
    """Reuse checked physics with one reset per flight and one shared budget.

    ``session.predict`` receives only RGB and state13 numpy arrays. A tensor
    adapter belongs at the model boundary in main, keeping this testable without
    PyTorch. In memory_reset mode the identical frozen model sees one frame.
    """
    if episodes < 1 or max_steps < 1 or start_seed < 0:
        raise ValueError('episodes/max_steps must be positive and start_seed nonnegative')
    if not modes or len(set(modes)) != len(modes) or any(mode not in MODES for mode in modes):
        raise ValueError('Choose distinct normal, blank, shuffle, or memory_reset modes')
    if max_seconds is not None and (not np.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError('max_seconds must be positive and finite')
    families = evaluation_families(suite, environment)
    profile = evaluation_profile(suite, scene_perturbation)
    started = clock() if started_at is None else started_at
    records, stopped = [], False
    resets = 0
    def forbidden_expert(_):
        raise RuntimeError('Temporal student evaluation cannot invoke an expert')
    try:
        for mode in modes:
            for seed in range(start_seed, start_seed + episodes):
                remaining = None if max_seconds is None else max_seconds - (clock() - started)
                if remaining is not None and remaining <= 0:
                    stopped = True
                    break
                session.reset()
                resets += 1
                def predict(frame, state):
                    nonlocal resets
                    if reset_memory_each_frame or mode == 'memory_reset':
                        session.reset()
                        resets += 1
                    return session.predict(frame, state)
                # Reset/setup time belongs to the same outer budget too.
                remaining = None if max_seconds is None else max_seconds - (clock() - started)
                if remaining is not None and remaining <= 0:
                    stopped = True
                    break
                result = evaluate_rollouts(predict, env_factory=env_factory,
                    tracker_factory=tracker_factory, expert=forbidden_expert,
                    environment=environment, start_seed=seed, episodes=1,
                    max_steps=max_steps, modes=('normal' if mode == 'memory_reset' else mode,),
                    max_seconds=remaining, clock=clock, suite=suite,
                    scene_perturbation=scene_perturbation)
                for row in result['episodes']:
                    row['mode'] = mode
                    row['memory_reset_each_frame'] = bool(reset_memory_each_frame or mode == 'memory_reset')
                    records.append(row)
                if result['status'] != 'complete':
                    stopped = True
                    break
            if stopped:
                break
    finally:
        # Also release the final flight history on success, budget exhaustion,
        # or exceptions. No evaluator invocation can hand off stale memory.
        session.reset()
        resets += 1
    requested = episodes * len(modes)
    completed = sum(row['complete'] for row in records)
    coverage = {}
    for mode in modes:
        covered = {row['family'] for row in records if row['mode'] == mode and row['complete']}
        missing = sorted(set(families) - covered)
        coverage[mode] = {'expected_families': len(families), 'completed_families': len(covered),
                          'missing_families': missing, 'all_families_evaluated': not missing}
    return {
        'evaluation_kind': 'simulator_learned_temporal_policy_replay',
        'status': 'complete' if completed == requested else 'partial',
        'stop_reason': 'wall_time_budget' if stopped else 'all_requested_episodes_completed',
        'requested_episodes': requested, 'completed_episodes': completed,
        'episodes_per_mode': episodes, 'start_seed': start_seed, 'max_steps': max_steps,
        'max_seconds': max_seconds, 'wall_seconds': clock() - started,
        'environment': environment, 'scene_suite': suite, 'environment_families': list(families),
        **profile, 'family_coverage': coverage, 'modes': list(modes),
        'summary': {mode: summarize([r for r in records if r['mode'] == mode]) for mode in modes},
        'summary_by_family': {family: {mode: summarize([r for r in records
            if r['family'] == family and r['mode'] == mode]) for mode in modes} for family in families},
        'memory': {'context_length': 16, 'observation_hz': 10, 'resets': resets,
                   'reset_between_episodes_and_modes': True,
                   'reset_memory_each_frame': bool(reset_memory_each_frame),
                   'memory_reset_ablation': 'same frozen model with a single current observation'},
        'shuffle_definition': 'seeded fixed spatial pixel permutation, RGB channels retained; state unchanged',
        'episodes': records,
        'limits': 'Simulator-only evidence; no real flight or hardware safety claims.',
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--environment', default='mixed')
    parser.add_argument('--suite', choices=('outdoor-v1', 'diverse20-v1'))
    parser.add_argument('--scene-perturbation', choices=('corrective-geometry-v1',))
    parser.add_argument('--start-seed', type=int, required=True,
                        help='Choose explicitly; 650000 series is development, 700000 series reserved final test')
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--evaluation-role', choices=('development', 'held_out'), default='development')
    parser.add_argument('--max-steps', type=int, default=4800)
    parser.add_argument('--max-seconds', type=float, default=3600,
                        help='One wall budget including checkpoint loading and every rollout mode')
    parser.add_argument('--source-commit')
    parser.add_argument('--device', choices=('mps', 'cpu'), default='mps')
    parser.add_argument('--allow-cpu-smoke', action='store_true')
    parser.add_argument('--modes', choices=MODES, nargs='+', default=['normal'])
    parser.add_argument('--reset-memory-each-frame', action='store_true')
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error('Choose a new output file')
    if args.start_seed < 0 or args.episodes < 1 or args.max_steps < 1 or not np.isfinite(args.max_seconds) or args.max_seconds <= 0:
        parser.error('Seeds must be nonnegative; episodes, steps, and wall budget must be positive')
    if len(set(args.modes)) != len(args.modes):
        parser.error('Choose distinct modes')
    if args.device == 'cpu' and (not args.allow_cpu_smoke or args.episodes > 2 or args.max_steps > 80 or args.max_seconds > 60):
        parser.error('CPU requires --allow-cpu-smoke and at most 2 episodes/mode, 80 steps, and 60 seconds')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0').lower() not in ('0', 'false', ''):
        parser.error('Disable PYTORCH_ENABLE_MPS_FALLBACK; silent CPU fallback is forbidden')
    started = time.monotonic()
    import torch
    if args.device == 'mps' and not torch.backends.mps.is_available():
        parser.error('Studio MPS is required; no automatic device fallback')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    before = checkpoint_sha256(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    from .planner_sim import PlannerEnv, WaypointTracker, planner_settings
    from .temporal_model import TemporalWaypointPlanner, TemporalPlannerSession, load_temporal_state
    suite = checkpoint_suite(saved, args.suite)
    settings = planner_settings(suite)
    seeds = list(range(args.start_seed, args.start_seed + args.episodes))
    split = validate_checkpoint(saved, settings, seeds, evaluation_role=args.evaluation_role)
    model = TemporalWaypointPlanner()
    load_temporal_state(model, saved)
    validate_checkpoint(saved, settings, seeds, expected_model_metadata=model.parameter_metadata(),
                        evaluation_role=args.evaluation_role)
    model.to(args.device).eval()
    model.requires_grad_(False)
    session = TemporalPlannerSession(model)
    class NumpySession:
        reset = session.reset
        @staticmethod
        def predict(frame, state):
            return session.predict(torch.from_numpy(frame), torch.from_numpy(state)).cpu().numpy()
    result = evaluate_temporal_rollouts(NumpySession(), env_factory=PlannerEnv,
        tracker_factory=WaypointTracker, environment=args.environment,
        start_seed=args.start_seed, episodes=args.episodes, max_steps=args.max_steps,
        modes=tuple(args.modes), max_seconds=args.max_seconds, started_at=started,
        suite=suite, scene_perturbation=args.scene_perturbation,
        reset_memory_each_frame=args.reset_memory_each_frame)
    after = checkpoint_sha256(args.checkpoint)
    if after != before:
        raise RuntimeError('Checkpoint changed during evaluation')
    result.update({
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': args.source_commit or source_commit(),
        'source_sha256': {name: checkpoint_sha256(Path(__file__).with_name(name)) for name in
            ('temporal_evaluate.py', 'temporal_model.py', 'planner_model.py',
             'planner_evaluate.py', 'planner_sim.py', 'outdoor_env.py', 'scene_suite.py')},
        'evaluator_source_sha256': checkpoint_sha256(Path(__file__)),
        'model_contract': MODEL_CONTRACT, 'model_metadata': saved['model_metadata'],
        'environment_metadata': settings, 'device': args.device,
        'checkpoint': str(args.checkpoint), 'checkpoint_sha256': before,
        'checkpoint_sha256_after': after, 'checkpoint_unchanged': True,
        'training_source_commit': saved.get('source_commit'),
        'training_source_identity': saved.get('source_identity', saved.get('identity')),
        'split_validation': split, 'evaluation_role': args.evaluation_role,
        'unseen_test_claim': args.evaluation_role == 'held_out',
        'physics_and_render': 'CPU PyBullet TinyRenderer; planner inference on declared device',
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as destination:
        json.dump(result, destination, indent=2, allow_nan=False)
        destination.write('\n')
    print(json.dumps({'output': str(args.output), 'status': result['status'], 'summary': result['summary']}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
