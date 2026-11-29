"""Closed-loop simulator evaluation on the catalogue's held-out development routes."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch

from .attitude_collection import atomic_json
from .catalog_collection import CatalogVelocityEnv, PolicyInertialState, camera_metadata, reviewed_geometry
from .planner_sim import PlannerEnv
from . import simulator_gps, simulator_goal_history, simulator_goal_velocity
from .real_slam_model import MAP_SHAPE, RealSlamPolicy, estimator_identity, policy_raster
from .recovery96_env import RecoveryEnv, recovery_scenario
from .recovery96_evaluation import OUTCOME_POINTS, SCENARIOS, evaluation_plan

REGISTRATION = 'stella-full60-recovery96-task-v1'


class Full60Env(CatalogVelocityEnv):
    """Historical physical task and starts, with the collector's textured RGB."""

    step = RecoveryEnv.step
    _goal_capture = RecoveryEnv._goal_capture

    def _reset_suite(self, seed, family):
        self._launch_velocity = np.zeros(3)
        self._launch_angular = np.zeros(3)
        PlannerEnv._reset_suite(self, seed, family)

    def reset_case(self, case):
        self._goal_hold_steps = 0
        self.initial_position_jitter = .12
        self.initial_yaw_jitter = .2
        obs = self.reset(seed=case['seed'], family=case['family'])
        launch = recovery_scenario(self, case['scenario'])
        if launch is None:
            return obs
        RecoveryEnv._apply_initial_scenario(self, launch)
        return self._observation()



def fly(case, act, *, env, slam_factory, guard, map_size=224, live_goal=False, ground_goal=False, gps_goal=False, goal_velocity=False, goal_history=False):
    if goal_history and not goal_velocity:
        raise ValueError('Goal history requires signed goal velocity')
    history = simulator_goal_history.ExposureHistory() if goal_history else None
    obs = env.reset_case(case)
    inertial = PolicyInertialState(env)
    estimator = None
    if ground_goal:
        from .goal_estimator import GroundGoalEstimator, ground_launch_height

        launch_goal = np.asarray(inertial.mission_target, dtype=np.float32)
        estimator = GroundGoalEstimator(launch_goal, camera_metadata=camera_metadata(env.slam_size),
                                        launch_body_height_m=ground_launch_height(launch_goal))
    elif live_goal:
        from .goal_estimator import GoalEstimator
        launch_goal = np.asarray(inertial.mission_target, dtype=np.float32)
        estimator = GoalEstimator(launch_goal, camera_pitch_deg=camera_metadata(env.slam_size)['pitch_deg'])
    trace = []
    outcome = 'timeout'
    with slam_factory(env) as slam:
        start = time.monotonic()
        for step in range(env.max_steps):
            guard()
            stamp = float(obs['timestamp'])
            if not np.isclose(stamp, step / 20, rtol=0, atol=1e-7):
                raise ValueError('Development flight policy timestamps are out of sequence')
            frame = obs['frame']
            if not np.isclose(float(obs['frame_timestamp']), stamp, rtol=0, atol=1e-7):
                raise ValueError('Development flight camera timestamp differs from policy time')
            scheduled = start + stamp
            delay = scheduled - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            submitted = time.monotonic()
            vision = slam.update(env.slam_frame, stamp)
            mapper_completed = time.monotonic()
            if vision.raster.shape != MAP_SHAPE or vision.raster.dtype != np.uint8:
                raise ValueError('Development Stella raster contract differs')
            state = inertial.update(obs)
            if estimator is not None:
                goal_started = time.perf_counter_ns()
                if ground_goal:
                    state = estimator.update_state(stamp, state, vision, rgb=env.slam_frame)
                else:
                    state = estimator.update_state(stamp, state, vision)
                goal_elapsed_ms = (time.perf_counter_ns() - goal_started) / 1e6
            if gps_goal or goal_velocity:
                features = simulator_gps.gps_features(env.raw[:3], env.raw[9], env.raw[10:13], env.goal)
                state = simulator_gps.policy_state(state, features)
            if goal_velocity:
                velocity = simulator_goal_velocity.from_gps(features, env.raw[9], env.raw[10:13])
                state = simulator_goal_velocity.append_state(state, velocity)
            if history is not None:
                state = np.concatenate((state, history.update(stamp, features)))
            action = np.asarray(act(frame, state, policy_raster(vision.raster, map_size)), dtype=np.float32)
            if action.shape != (3,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1.000001):
                raise ValueError('Invalid autonomous action')
            obs, _, done, truncated, info = env.step(action)
            position = np.asarray(env.raw[:3])
            if not np.isfinite(position).all():
                raise ValueError('Invalid diagnostic position')
            trace.append(dict(step=step, timestamp=stamp, tracking_status=vision.status,
                              map_lineage=vision.map_lineage,
                              slam_submission_lag_ms=1000 * (submitted - scheduled),
                              slam_completion_lag_ms=1000 * (mapper_completed - scheduled),
                              action=action.tolist(), post_action_privileged_diagnostic=dict(
                                  timestamp=float(obs['timestamp']), world_position=position.tolist(),
                                  success=bool(info['success']), collision=bool(info['collision']),
                                  goal_hold_steps=info['goal_hold_steps'])))
            if gps_goal or goal_velocity:
                trace[-1]['simulator_gps'] = dict(forward_left_up_m=state[:3].tolist(),
                                                 horizontal_ground_speed_m_s=float(state[8]),
                                                 distance_m=float(state[12]))
            if goal_velocity:
                trace[-1]['goal_velocity'] = dict(zip(simulator_goal_velocity.FIELDS, state[13:15].tolist()))
            if goal_history:
                trace[-1]['goal_history'] = dict(zip(simulator_goal_history.FIELDS, state[15:].tolist()))
            if estimator is not None:
                trace[-1]['goal_estimate'] = dict(
                    forward_left_up_m=state[:3].tolist(), valid=bool(state[8]), distance_m=float(state[12]),
                    computation_ms=goal_elapsed_ms)
            if ground_goal:
                trace[-1]['goal_estimate']['source'] = estimator.source
            if done or truncated:
                if info.get('collision'):
                    outcome = 'collision'
                elif info.get('out_of_bounds') or info.get('altitude_violation'):
                    outcome = 'exit'
                elif info.get('success') and done and not truncated:
                    outcome = 'success'
                break
    return {**case, 'status': outcome, 'trace': trace}


def full60_worker_count():
    value = os.environ.get('DRONE_FULL60_WORKERS', '1')
    if value not in ('1', '2', '3', '4'):
        raise ValueError('DRONE_FULL60_WORKERS must be an integer from 1 through 4')
    return int(value)


def policy_flight(model, case, *, slam_factory, slam_size, guard):
    device = next(model.parameters()).device
    hidden = model.initial_state(1)

    @torch.inference_mode()
    def act(frame, state, raster):
        nonlocal hidden
        action, hidden = model(torch.from_numpy(frame[None]).to(device),
                               torch.from_numpy(state[None]).to(device),
                               torch.from_numpy(raster[None]).to(device), hidden)
        return action[0].cpu().numpy()

    env = Full60Env(slam_size=slam_size, max_steps=1200 if case['scenario'] == 'baseline' else 400)
    try:
        return fly(case, act, env=env, slam_factory=slam_factory, guard=guard, map_size=model.map_size,
                   live_goal=model.live_goal, ground_goal=model.ground_goal, gps_goal=model.gps_goal,
                   goal_velocity=getattr(model, 'goal_velocity', False), goal_history=getattr(model, 'goal_history', False))
    finally:
        env.close()


_worker_policy = None
_worker_settings = None


def _initialize_worker(snapshot, device, slam_factory, slam_size, map_size, goal_identity, ground_goal, gps_goal=False, goal_velocity=False, goal_history=False, dense_maps=False):
    global _worker_policy, _worker_settings
    torch.set_num_threads(1)
    torch.mps.set_per_process_memory_fraction(.20)
    if goal_identity is not None and estimator_identity(ground_goal) != goal_identity:
        raise ValueError('Full60 worker goal estimator differs from parent')
    _worker_policy = RealSlamPolicy(map_size=map_size, live_goal=goal_identity is not None, ground_goal=ground_goal, gps_goal=gps_goal, goal_velocity=goal_velocity, goal_history=goal_history, dense_maps=dense_maps)
    _worker_policy.load_state_dict(torch.load(snapshot, map_location='cpu', weights_only=True), strict=True)
    _worker_policy.to(device).eval()
    _worker_settings = dict(slam_factory=slam_factory, slam_size=slam_size)


def _worker_flight(case):
    # The parent calls the campaign guard while this isolated flight runs.
    return policy_flight(_worker_policy, case, guard=lambda: None, **_worker_settings)


def _parallel_flights(model, cases, workers, slam_factory, slam_size, guard):
    device = str(next(model.parameters()).device)
    if type(model) is not RealSlamPolicy or not device.startswith('mps'):
        raise ValueError('Parallel Full60 requires the real Stella policy on MPS')
    with tempfile.TemporaryDirectory(prefix='full60-snapshot-') as temp:
        snapshot = Path(temp) / 'weights.pt'
        torch.save({key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}, snapshot)
        context = multiprocessing.get_context('spawn')
        executor = ProcessPoolExecutor(max_workers=min(workers, len(cases)), mp_context=context,
                                       initializer=_initialize_worker,
                                       initargs=(snapshot, device, slam_factory, slam_size, model.map_size,
                                                 estimator_identity(model.ground_goal) if model.live_goal else None,
                                                 model.ground_goal, model.gps_goal, model.goal_velocity, model.goal_history, model.dense_maps))
        pending = set()
        try:
            for case in cases:
                pending.add(executor.submit(_worker_flight, case))
            while pending:
                guard()
                ready, pending = wait(pending, timeout=.15, return_when=FIRST_COMPLETED)
                for job in ready:
                    yield job.result()
        finally:
            if pending:
                # Python 3.10 has no public hard-stop method for active futures.
                for job in pending:
                    job.cancel()
                for process in tuple((executor._processes or {}).values()):
                    if process.is_alive():
                        process.terminate()
            executor.shutdown(cancel_futures=True)


def _scheduled_flights(model, pending, rows, workers, slam_factory, slam_size, guard, fallback):
    if workers > 1 and len(pending) > 1:
        try:
            yield from _parallel_flights(model, pending, workers, slam_factory, slam_size, guard)
            return
        except (BrokenProcessPool, torch.OutOfMemoryError) as exc:
            fallback(exc)
        except RuntimeError as exc:
            if 'mps backend out of memory' not in str(exc).lower():
                raise
            fallback(exc)
    for case in pending:
        if case['episode_id'] not in rows:
            yield policy_flight(model, case, slam_factory=slam_factory, slam_size=slam_size, guard=guard)


def _check_completed_row(row, case):
    if any(row.get(key) != value for key, value in case.items()) or row.get('status') not in OUTCOME_POINTS:
        raise ValueError('Completed flight differs from the registered case')
    trace = row.get('trace')
    cap = 1200 if case['scenario'] == 'baseline' else 400
    if not isinstance(trace, list) or not 1 <= len(trace) <= cap:
        raise ValueError('Completed flight has an invalid trace length')
    prior_pose_time = 0.
    for i, sample in enumerate(trace):
        diagnostic = sample['post_action_privileged_diagnostic']
        time_at_pose = diagnostic['timestamp']
        action = np.asarray(sample['action'])
        position = np.asarray(diagnostic['world_position'])
        if (sample['step'] != i or not np.isclose(sample['timestamp'], i/20, rtol=0, atol=1e-7)
                or not prior_pose_time < time_at_pose <= (i+1)/20+1e-7
                or action.shape != (3,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1.000001)
                or position.shape != (3,) or not np.isfinite(position).all()
                or sample['tracking_status'] not in ('initializing', 'tracked', 'lost')
                or type(diagnostic['success']) is not bool or type(diagnostic['collision']) is not bool
                or (i != len(trace)-1 and (diagnostic['success'] or diagnostic['collision']))):
            raise ValueError('Completed flight has an invalid control trace')
        prior_pose_time = time_at_pose
    last = trace[-1]['post_action_privileged_diagnostic']
    status = row['status']
    if ((status == 'collision') != last['collision']
            or (status == 'success') != last['success']
            or (status == 'timeout' and len(trace) != cap)):
        raise ValueError('Completed flight terminal status disagrees with its trace')


def _resume_flights(path, result, plan):
    raw = Path(path).read_bytes()
    previous = json.loads(raw)
    if (any(previous.get(key) != result[key] for key in (
            'model_contract', 'map_size', 'map_preprocessing', 'split', 'epoch', 'checkpoint_sha256', 'teacher_used', 'simulator_only',
            'registration', 'suite', 'registered_plan', 'route_ids', 'mapper_config',
            'mapper_realtime_target_fps', 'outcome_points'))
            or any(key in previous and previous[key] != result[key] for key in ('engine_identity', 'slam_size'))
            or previous.get('goal_estimator') != result.get('goal_estimator')
            or previous.get('selection_policy') != result.get('selection_policy')
            or previous.get('goal_history_sensor') != result.get('goal_history_sensor')
            or previous.get('goal_velocity_sensor') != result.get('goal_velocity_sensor')
            or previous.get('goal_sensor') != result.get('goal_sensor')
            or previous.get('complete') is not False):
        raise ValueError('Interrupted Full60 artifact identity differs')
    cases = {case['episode_id']: case for case in plan}
    rows = {}
    for row in previous['flights']:
        episode_id = row['episode_id']
        if episode_id not in cases or episode_id in rows:
            raise ValueError('Interrupted Full60 case is unknown or duplicated')
        _check_completed_row(row, cases[episode_id])
        rows[episode_id] = row
    return rows, {'path': str(Path(path).resolve()), 'sha256': hashlib.sha256(raw).hexdigest(),
                  'completed_cases': len(rows), 'legacy_engine_identity': 'engine_identity' not in previous}


def evaluate(model, routes, output, checkpoint_sha256, epoch, *, slam_factory, slam_size, mapper_config, guard,
             resume_from=None, engine_identity=None, selection_policy=None):
    from .dense_stella import DENSE_CONFIG
    if bool(getattr(model, 'dense_maps', False)) != (mapper_config == DENSE_CONFIG):
        raise ValueError('Full60 model and live mapper profiles differ')
    dev = {(route['seed'], route['family']): route for route in routes if route['split'] == 'development'}
    plan = evaluation_plan('full')
    layouts = {(row['seed'], row['family']) for row in plan}
    if len(dev) != 20 or set(dev) != layouts:
        raise ValueError('Reviewed development layouts differ from registered historical full60')
    for route in dev.values():
        reviewed_geometry(route)
    workers = full60_worker_count()
    output = Path(output)
    metadata = model.metadata()
    result = {'model_contract': metadata['model_contract'], 'map_size': model.map_size,
              'map_preprocessing': metadata['map_preprocessing'], 'split': 'development', 'epoch': epoch,
              'checkpoint_sha256': checkpoint_sha256, 'teacher_used': False,
              'simulator_only': True, 'registration': REGISTRATION, 'suite': 'full',
              'registered_plan': plan, 'route_ids': [route['id'] for route in dev.values()],
              'comparison': 'Historical full60 physical task and index, with textured RGB, Stella and IMU observations',
              'historical_reference_percent': 60.25, 'mapper_config': mapper_config,
              'engine_identity': engine_identity, 'slam_size': slam_size, 'evaluation_workers': workers,
              'mapper_realtime_target_fps': 20,
              'flights': [], 'complete': False, 'score': None,
              'score_definition': '0.7 baseline + 0.15 overshoot + 0.15 cross-track outcome index',
              'outcome_points': OUTCOME_POINTS}
    if selection_policy is not None:
        result['selection_policy'] = selection_policy
    if getattr(model, 'gps_goal', False):
        result['goal_sensor'] = simulator_gps.identity()
    if getattr(model, 'goal_history', False):
        result['goal_history_sensor'] = simulator_goal_history.identity()
    if getattr(model, 'goal_velocity', False):
        result['goal_velocity_sensor'] = simulator_goal_velocity.identity()
    if getattr(model, 'live_goal', False):
        result['goal_estimator'] = estimator_identity(model.ground_goal)
    rows = {}
    if resume_from is not None:
        if Path(resume_from).resolve() == output.resolve():
            raise ValueError('Use a fresh Full60 output when resuming')
        rows, result['resume_source'] = _resume_flights(resume_from, result, plan)
    cases = {case['episode_id']: case for case in plan}
    pending = [case for case in plan if case['episode_id'] not in rows]
    result['flights'] = [rows[key] for key in cases if key in rows]
    with output.open('x'):
        pass
    atomic_json(output, result)
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.mps.get_rng_state()
    was_training = model.training
    try:
        model.eval()
        def fallback(exc):
            result['worker_fallback'] = {'reason': f'{type(exc).__name__}: {exc}', 'cases_saved': len(rows)}
            atomic_json(output, result)

        flights = _scheduled_flights(model, pending, rows, workers, slam_factory, slam_size, guard, fallback)
        try:
            for row in flights:
                episode_id = row['episode_id']
                if episode_id in rows or episode_id not in cases:
                    raise ValueError('Evaluation returned an unknown or duplicated case')
                _check_completed_row(row, cases[episode_id])
                rows[episode_id] = row
                result['flights'] = [rows[key] for key in cases if key in rows]
                atomic_json(output, result)
                print(json.dumps(dict(evaluation_epoch=epoch, episode_id=episode_id, status=row['status'])), flush=True)
        finally:
            flights.close()
        if len(rows) != len(plan):
            raise ValueError('Evaluation lost registered cases')
        outcomes = Counter(row['status'] for row in result['flights'])
        indices = {scenario: sum(OUTCOME_POINTS[r['status']] for r in result['flights']
                                 if r['scenario'] == scenario) / 20 for scenario in SCENARIOS}
        score = .7 * indices['baseline'] + .15 * indices[SCENARIOS[1]] + .15 * indices[SCENARIOS[2]]
        result.update(complete=True, score=score, score_percent=100 * score,
                      counts=dict(outcomes), scenario_indices=indices)
    except Exception as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        torch.mps.set_rng_state(rng[3])
        model.train(was_training)
        atomic_json(output, result)
    return {key: value for key, value in result.items() if key != 'flights'}


def main(argv=None):
    """Run the registered Full60 directly against one completed checkpoint."""
    import argparse
    from .real_slam_async_flights import load_policy, simulator_inputs
    from .velocity_training import strict_mps

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'data', 'catalog', 'bridge', 'vocabulary', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--dense-maps', type=Path)
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args(argv)
    strict_mps()
    torch.mps.set_per_process_memory_fraction(.35)
    receipt = json.loads(args.checkpoint.with_suffix('.json').read_text())
    checksum, epoch = receipt['checkpoint_sha256'], receipt['epoch']
    model, identity = load_policy(args.checkpoint, checksum, epoch)
    routes, factory = simulator_inputs(args, identity)
    return evaluate(model, routes, args.output, checksum, epoch, slam_factory=factory,
                    slam_size=identity['camera']['width'], mapper_config=identity['mapper_config'],
                    engine_identity=identity['stella'], resume_from=args.resume_from, guard=lambda: None)


if __name__ == '__main__':
    main()
