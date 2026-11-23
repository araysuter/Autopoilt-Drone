"""Freeze one repair finalist and compare it with the pinned parent on fresh simulator routes."""
from __future__ import annotations

import argparse
import fcntl
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import time

import torch

from .attitude_collection import atomic_json, file_hash
from .catalog_collection import camera_metadata, load_catalog
from .catalog_replay import LOSS_RECOVERY_CONFIG, make_replay_slam
from .real_slam_evaluation import _check_completed_row, _scheduled_flights, full60_worker_count
from .real_slam_model import MAP_PREPROCESSING, MODEL_CONTRACTS, RealSlamPolicy
from .recovery96_env import GOAL_HOLD_STEPS
from .recovery96_evaluation import OUTCOME_POINTS
from .repair_evaluation_metrics import KEY_FIELDS, SCHEMA as SELECTION_SCHEMA, UNSAFE, selection_metrics
from .scene_suite import DIVERSE_FAMILIES, DIVERSE_SUITE, generate_suite_scene
from .velocity_training import strict_mps


REGISTRATION = 'stella-repair4-heldout-baseline20-paired-v1'
PARENT_SHA256 = '2436097fc67801d4a962bac41e5382c97d711499241660e01f36c1855496124e'
PARENT_EPOCH = 45
RESERVED_SEEDS = range(2934000, 2934020)
ROLES = ('parent', 'finalist')
ARM_NAMES = ('control', 'jitter', 'recovery', 'combined')
DEVELOPMENT_EPOCHS = tuple(range(5, 51, 5))
ASYNC_TRAINING = dict(evaluation_execution='asynchronous_checkpoint_jobs',
                      evaluation_job_schema='stella-repair-full60-job-v1')
SOURCE_FILES = (
    'repair_finalist_audit.py', 'repair_evaluation_metrics.py', 'real_slam_evaluation.py',
    'real_slam_model.py', 'recovery96_model.py', 'slam96_model.py', 'slam_model.py', 'velocity_model.py',
    'catalog_collection.py', 'catalog_replay.py', 'visual_slam.py', 'recovery96_env.py',
    'velocity_control.py', 'planner_sim.py', 'outdoor_env.py', 'attitude_sim.py', 'scene_suite.py', 'scenes.py',
)


def audit_plan(excluded_seeds=()):
    shared = set(RESERVED_SEEDS).intersection(excluded_seeds)
    if shared:
        raise ValueError(f'Held-out seeds appear in training, validation or development: {sorted(shared)}')
    return [dict(episode_id=f'heldout-{i:02d}-baseline', seed=seed, family=family,
                 layout_id=f'{seed}:{family}', scenario='baseline')
            for i, (seed, family) in enumerate(zip(RESERVED_SEEDS, DIVERSE_FAMILIES, strict=True))]


def _file_receipt(path):
    return {'path': str(path.resolve()), 'sha256': file_hash(path)}


def _read_json_receipt(path):
    raw = path.read_bytes()
    return json.loads(raw), {'path': str(path.resolve()), 'sha256': hashlib.sha256(raw).hexdigest()}


def _artifact_path(directory, recorded):
    path = Path(recorded)
    if path.parent == Path('.'):
        path = directory / path
    path = path.resolve()
    if path.parent != directory.resolve():
        raise ValueError(f'Arm artifact is outside its run directory: {path}')
    return path


def _checkpoint_evidence(checkpoint, evaluation, *, expected_epoch=None, expected_sha256=None):
    result, evaluation_info = _read_json_receipt(evaluation)
    metrics = selection_metrics(result)
    size = result.get('map_size')
    checkpoint_info = _file_receipt(checkpoint)
    if (type(metrics['epoch']) is not int or metrics['epoch'] < 1
            or (expected_epoch is not None and metrics['epoch'] != expected_epoch)
            or metrics['checkpoint_sha256'] != checkpoint_info['sha256']
            or (expected_sha256 is not None and checkpoint_info['sha256'] != expected_sha256)
            or type(size) is not int or size not in MODEL_CONTRACTS or result.get('model_contract') != MODEL_CONTRACTS[size]
            or result.get('map_preprocessing') != MAP_PREPROCESSING[size]):
        raise ValueError(f'Full60 result and pinned checkpoint identity differ: {checkpoint}')
    return dict(checkpoint_info, epoch=metrics['epoch'], map_size=size, model_contract=MODEL_CONTRACTS[size],
                development=evaluation_info, development_metrics=metrics), result


def _async_completion(arm, epoch, selection_receipt):
    from .real_slam_async_flights import verify_completion

    verified = verify_completion(arm, epoch)
    saved, receipt = _read_json_receipt(arm / 'evaluation-jobs' / f'status-{epoch:03d}.json')
    if saved != verified or verified['selection_sha256'] != selection_receipt['sha256']:
        raise ValueError(f'Completed async selection changed while reading epoch {epoch}: {arm}')
    return receipt


def _completed_campaign(path, arms):
    status = json.loads(path.read_bytes())
    expected = dict(schema='goalhold-training-campaign-v1', mode='training', simulator_only=True,
                    device='mps', epochs=50, through_epoch=50, state='complete', training_state='weights_complete',
                    evaluation_state='complete', async_evaluations=True,
                    verified_evaluations=len(ARM_NAMES) * len(DEVELOPMENT_EPOCHS))
    if any(status.get(key) != value for key, value in expected.items()):
        raise ValueError('Async campaign must finish all weights and independent evaluations before the audit')
    entries = status.get('arms', {})
    if (tuple(arm.name for arm in arms) != ARM_NAMES or set(entries) != set(ARM_NAMES)
            or any(entries[arm.name].get('status') != 'complete'
                   or entries[arm.name].get('output') != str(arm.resolve()) for arm in arms)):
        raise ValueError('Async campaign completion does not match the four registered arms')
    # A coordinator can refresh its PID and timestamps without changing completed work.
    return dict(expected, path=str(path.resolve()), campaign_id=status.get('campaign_id'),
                identity=status.get('identity'), arm_paths={arm.name: str(arm.resolve()) for arm in arms})


def _arm_evidence(arm, catalog_sha, engine, *, asynchronous=False):
    status_path = arm / 'status.json'
    best_path = arm / 'best-flight.json'
    status, status_info = _read_json_receipt(status_path)
    stage = 'weights_complete' if asynchronous else 'complete'
    if (status.get('stage') != stage or status.get('device') != 'mps'
            or status.get('simulator_only') is not True or status.get('last_complete_epoch') != 50
            or status.get('epochs') != 50):
        raise ValueError(f'Arm has not completed all scheduled epochs: {arm}')
    training, training_info = _read_json_receipt(arm / 'identity.json')
    base = dict(arm=arm.name, parent_sha256=PARENT_SHA256, map_size=96, model_contract=MODEL_CONTRACTS[96])
    expected = dict(base, catalog_sha256=catalog_sha, stella=engine, total_epochs=50, evaluation_every=5)
    if asynchronous:
        expected.update(ASYNC_TRAINING)
    if (any(training.get(key) != value for key, value in expected.items())
            or any(status.get(key) != value for key, value in base.items())):
        raise ValueError(f'Arm must use the pinned parent, reviewed catalog and matched runtime: {arm}')
    selections = []
    async_completions = []
    for epoch in DEVELOPMENT_EPOCHS:
        selection, receipt = _read_json_receipt(arm / f'selection-{epoch:03d}.json')
        key = selection.get('selection_key')
        if (selection.get('schema') != SELECTION_SCHEMA or selection.get('epoch') != epoch
                or selection.get('selection_key_fields') != list(KEY_FIELDS)
                or not isinstance(key, list) or len(key) != len(KEY_FIELDS)
                or any(type(value) is not int for value in key)
                or not re.fullmatch(r'[0-9a-f]{64}', str(selection.get('checkpoint_sha256', '')))
                or any(selection.get(k) != value for k, value in base.items())):
            raise ValueError(f'Invalid registered epoch {epoch} selection receipt: {arm}')
        if asynchronous:
            async_completions.append(_async_completion(arm, epoch, receipt))
        selections.append((selection, receipt))
    best, best_info = _read_json_receipt(best_path)
    if best != max((selection for selection, _ in selections), key=lambda selection: selection['selection_key']):
        raise ValueError(f'Arm best differs from its highest registered development selection: {arm}')
    weights = _artifact_path(arm, best['path'])
    evaluation = _artifact_path(arm, best['evaluation_path'])
    entry, result = _checkpoint_evidence(weights, evaluation, expected_epoch=best['epoch'],
                                         expected_sha256=best['checkpoint_sha256'])
    if (entry['map_size'] != status['map_size'] or training.get('mapper_config') != result.get('mapper_config')
            or training.get('camera') != camera_metadata(result['slam_size'])
            or any(best.get(key) != value for key, value in entry['development_metrics'].items())):
        raise ValueError(f'Arm best was not selected by the registered development rule: {arm}')
    evidence = dict(entry, arm=arm.name, completion=status_info, best_development=best_info,
                    training_identity=training_info, evaluated_checkpoints=[receipt for _, receipt in selections])
    if asynchronous:
        evidence['async_completions'] = async_completions
    return evidence, result


def select_finalist(candidates):
    if tuple(entry['arm'] for entry in candidates) != ARM_NAMES:
        raise ValueError(f'Supply the completed arms in registered order: {ARM_NAMES}')
    return max(candidates, key=lambda entry: entry['development_metrics']['selection_key'])


def freeze_identity(args, workers):
    campaign_path = getattr(args, 'completed_campaign', None)
    campaign = _completed_campaign(campaign_path, args.arm) if campaign_path else None
    engines = dict(bridge_sha256=file_hash(args.bridge), vocabulary_sha256=file_hash(args.vocabulary))
    catalog_sha, routes = load_catalog(args.catalog)
    if campaign is not None:
        expected = dict(engines, parent_sha256=PARENT_SHA256, catalog_sha256=catalog_sha, async_evaluations=True)
        scheduler_identity = campaign.get('identity')
        if not isinstance(scheduler_identity, dict) or any(scheduler_identity.get(k) != v for k, v in expected.items()):
            raise ValueError('Completed scheduler used a different parent, catalog or Stella runtime')
    catalogs = [{'path': str(args.catalog.resolve()), 'sha256': catalog_sha}]
    excluded = {route['seed'] for route in routes}
    for path in args.exclude_catalog:
        sha, extra = load_catalog(path)
        catalogs.append({'path': str(path.resolve()), 'sha256': sha})
        excluded.update(route['seed'] for route in extra)
    cases = audit_plan(excluded)
    parent, _ = _checkpoint_evidence(args.parent, args.parent_evaluation, expected_epoch=PARENT_EPOCH,
                                     expected_sha256=PARENT_SHA256)
    if parent['map_size'] != 96:
        raise ValueError('The audit parent must use the 96 map')
    arms = [_arm_evidence(path, catalog_sha, engines, asynchronous=campaign is not None) for path in args.arm]
    candidates = [entry for entry, _ in arms]
    finalist = select_finalist(candidates)
    first = arms[0][1]
    mapper_config = first.get('mapper_config')
    slam_size = first.get('slam_size')
    registered_route_ids = {route['id'] for route in routes if route['split'] == 'development'}
    if (mapper_config not in ({}, LOSS_RECOVERY_CONFIG) or type(slam_size) is not int
            or not 224 <= slam_size <= 640):
        raise ValueError('Unrecognized development mapper configuration')
    route_ids = first.get('route_ids')
    if (not isinstance(route_ids, list) or len(route_ids) != 20 or len(registered_route_ids) != 20
            or set(route_ids) != registered_route_ids):
        raise ValueError('Arm development routes differ from the catalog registration')
    for entry, evaluation in arms:
        if (evaluation.get('engine_identity') != engines or evaluation.get('mapper_realtime_target_fps') != 20
                or any(evaluation.get(key) != first.get(key) for key in ('mapper_config', 'slam_size', 'route_ids'))):
            raise ValueError(f'Arms must share development routes and the audit Stella runtime: {entry["arm"]}')
    module_dir = Path(__file__).resolve().parent
    identity = dict(registration=REGISTRATION, split='heldout', simulator_only=True, teacher_used=False,
                    selection_scope='completed-arm development Full60 only', tie_rule='first arm in registered order',
                    arm_order=list(ARM_NAMES), used_for_training=False, automatic_promotion=False,
                    device='mps', plan=cases, layout_suite=DIVERSE_SUITE, host_platform=platform.platform(),
                    torch_version=str(torch.__version__), workers=workers,
                    source_sha256={name: file_hash(module_dir / name) for name in SOURCE_FILES},
                    excluded_catalogs=catalogs, excluded_seed_count=len(excluded), candidates=candidates,
                    policies={'parent': parent, 'finalist': finalist}, engine_identity=engines,
                    mapper_config=mapper_config, camera=camera_metadata(slam_size))
    if campaign is not None:
        identity['async_campaign'] = campaign
        filename = 'real_slam_async_flights.py'
        identity['source_sha256'][filename] = file_hash(module_dir / filename)
    return identity


def _load_policy(entry):
    path = Path(entry['path'])
    if file_hash(path) != entry['sha256']:
        raise ValueError(f'Frozen checkpoint digest differs: {path}')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if (file_hash(path) != entry['sha256'] or saved.get('trained') is not True
            or saved.get('epoch') != entry['epoch']
            or saved.get('metadata', {}).get('model_contract') != entry['model_contract']
            or saved.get('identity', {}).get('map_size') != entry['map_size']):
        raise ValueError(f'Frozen checkpoint metadata differs: {path}')
    if 'training_identity' in entry:
        current, receipt = _read_json_receipt(Path(entry['training_identity']['path']))
        if receipt != entry['training_identity'] or current != saved['identity']:
            raise ValueError(f'Frozen checkpoint training identity differs: {path}')
    model = RealSlamPolicy(map_size=entry['map_size'])
    model.load_state_dict(saved['model'], strict=True)
    return model.to('mps').eval()


def _validate_flight(row, case):
    _check_completed_row(row, case)
    xmin, xmax, ymin, ymax = generate_suite_scene(case['seed'], case['family']).bounds
    previous = 0
    for sample in row['trace']:
        steps = sample['post_action_privileged_diagnostic'].get('goal_hold_steps')
        if type(steps) is not int or steps not in (0, previous + 1) or steps > GOAL_HOLD_STEPS:
            raise ValueError('Held-out flight has an invalid stopped-hold trace')
        previous = steps
    diagnostic = row['trace'][-1]['post_action_privileged_diagnostic']
    x, y, z = diagnostic['world_position']
    outside = not (xmin < x < xmax and ymin < y < ymax and .5 <= z <= 1.5)
    if ((row['status'] == 'exit') != (outside and not diagnostic['collision'])
            or (row['status'] == 'success') != (previous == GOAL_HOLD_STEPS)):
        raise ValueError('Held-out flight terminal status disagrees with bounds or stopped hold')


def role_rows(directory, marker, plan):
    paths = {f'{case["episode_id"]}.json': case for case in plan}
    rows = {}
    for path in directory.glob('*.json'):
        case = paths.get(path.name)
        if case is None:
            raise ValueError(f'Unknown held-out case artifact: {path}')
        saved = json.loads(path.read_bytes())
        if saved.get('identity') != marker:
            raise ValueError(f'Held-out case identity differs: {path}')
        row = saved['flight']
        _validate_flight(row, case)
        rows[case['episode_id']] = row
    return rows


def audit_summary(plan, rows, identity_sha256):
    counts = {role: dict.fromkeys(OUTCOME_POINTS, 0) for role in ROLES}
    pairs = []
    transitions = {old: dict.fromkeys(OUTCOME_POINTS, 0) for old in OUTCOME_POINTS}
    for case in plan:
        episode_id = case['episode_id']
        outcomes = {role: rows[role][episode_id]['status'] for role in ROLES if episode_id in rows[role]}
        for role, outcome in outcomes.items():
            counts[role][outcome] += 1
        if len(outcomes) == 2:
            old, new = outcomes['parent'], outcomes['finalist']
            transitions[old][new] += 1
            pairs.append({**case, **outcomes})
    return dict(registration=REGISTRATION, frozen_selection_sha256=identity_sha256, split='heldout',
                simulator_only=True, teacher_used=False, automatic_promotion=False, counts=counts,
                expected_pairs=len(plan), completed_pairs=len(pairs), complete=len(pairs) == len(plan),
                paired_outcome_matrix=transitions, pairs=pairs,
                gained_success=sum(old['finalist'] == 'success' and old['parent'] != 'success' for old in pairs),
                lost_success=sum(old['parent'] == 'success' and old['finalist'] != 'success' for old in pairs),
                became_unsafe=sum(old['finalist'] in UNSAFE and old['parent'] not in UNSAFE for old in pairs),
                became_safe=sum(old['parent'] in UNSAFE and old['finalist'] not in UNSAFE for old in pairs))


def run(args):
    strict_mps()
    if not math.isfinite(args.wall_seconds) or args.wall_seconds <= 0:
        raise ValueError('Audit wall-time limit must be finite and positive')
    torch.mps.set_per_process_memory_fraction(.35)
    workers = full60_worker_count()
    output = args.output.resolve()
    if output.is_relative_to('/Volumes'):
        raise ValueError('Active audit results must be stored locally')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def guard():
        if time.monotonic() - started >= args.wall_seconds:
            raise RuntimeError('Held-out audit wall-time limit reached')

    lock_path = output / 'audit.lock'
    frozen_path = output / 'frozen-selection.json'
    summary_path = output / 'summary.json'
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = freeze_identity(args, workers)
        if frozen_path.exists():
            if json.loads(frozen_path.read_bytes()) != identity:
                raise ValueError('Frozen selection, registration, or simulator identity differs')
        else:
            unpublished = {lock_path, frozen_path.with_suffix('.json.tmp')}
            if any(path not in unpublished for path in output.iterdir()):
                raise ValueError('Cannot freeze a new selection after audit output exists')
            atomic_json(frozen_path, identity)
        identity_sha = file_hash(frozen_path)
        plan = identity['plan']
        factory = partial(make_replay_slam, bridge=args.bridge, vocabulary=args.vocabulary,
                          mapper_config=identity['mapper_config'])
        slam_size = identity['camera']['width']
        markers = {role: dict(frozen_selection_sha256=identity_sha, role=role,
                              checkpoint_sha256=identity['policies'][role]['sha256']) for role in ROLES}
        rows = {role: role_rows(output / role, markers[role], plan) for role in ROLES}
        atomic_json(summary_path, audit_summary(plan, rows, identity_sha))
        cases = {case['episode_id']: case for case in plan}
        for role in ROLES:
            pending = [case for case in plan if case['episode_id'] not in rows[role]]
            if not pending:
                continue
            guard()
            directory = output / role
            directory.mkdir(exist_ok=True)
            model = _load_policy(identity['policies'][role])

            def fallback(exc):
                print(f'{role} worker pool fell back to serial ({type(exc).__name__}: {exc})', flush=True)

            flights = _scheduled_flights(model, pending, rows[role], workers, factory, slam_size, guard, fallback)
            try:
                for row in flights:
                    episode_id = row['episode_id']
                    if episode_id not in cases or episode_id in rows[role]:
                        raise ValueError('Simulator returned an unknown or duplicate held-out case')
                    _validate_flight(row, cases[episode_id])
                    atomic_json(directory / f'{episode_id}.json', dict(identity=markers[role], flight=row))
                    rows[role][episode_id] = row
                    atomic_json(summary_path, audit_summary(plan, rows, identity_sha))
                    print(json.dumps(dict(role=role, episode_id=episode_id, status=row['status'])), flush=True)
            finally:
                flights.close()
                del model
                torch.mps.empty_cache()
        summary = audit_summary(plan, rows, identity_sha)
        if not summary['complete']:
            raise ValueError('Held-out audit lost registered pairs')
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('catalog', 'output', 'parent', 'parent-evaluation', 'bridge', 'vocabulary'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--arm', type=Path, action='append', required=True,
                        help='Four completed training directories in scheduler order')
    parser.add_argument('--completed-campaign', type=Path,
                        help='Completed scheduler status.json for asynchronous development flights')
    parser.add_argument('--exclude-catalog', type=Path, action='append', default=[],
                        help='Additional training, validation or development route catalogs')
    parser.add_argument('--wall-seconds', type=float, default=9000.)
    args = parser.parse_args(argv)
    if len(args.arm) != 4:
        parser.error('supply exactly four --arm directories')
    summary = run(args)
    print(json.dumps({key: summary[key] for key in ('complete', 'completed_pairs', 'counts',
                                                   'gained_success', 'lost_success')}), flush=True)


if __name__ == '__main__':
    main()
