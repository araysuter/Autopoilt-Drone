"""Closed-loop simulator evaluation on the catalogue's held-out development routes."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .attitude_collection import atomic_json
from .catalog_collection import CatalogVelocityEnv, PolicyInertialState, reviewed_geometry
from .planner_sim import PlannerEnv
from .real_slam_model import MAP_SHAPE, policy_raster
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



def fly(case, act, *, env, slam_factory, guard, map_size=224):
    obs = env.reset_case(case)
    inertial = PolicyInertialState(env)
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
            if done or truncated:
                if info.get('collision'):
                    outcome = 'collision'
                elif info.get('out_of_bounds') or info.get('altitude_violation'):
                    outcome = 'exit'
                elif info.get('success') and done and not truncated:
                    outcome = 'success'
                break
    return {**case, 'status': outcome, 'trace': trace}


def evaluate(model, routes, output, checkpoint_sha256, epoch, *, slam_factory, slam_size, mapper_config, guard):
    dev = {(route['seed'], route['family']): route for route in routes if route['split'] == 'development'}
    plan = evaluation_plan('full')
    layouts = {(row['seed'], row['family']) for row in plan}
    if len(dev) != 20 or set(dev) != layouts:
        raise ValueError('Reviewed development layouts differ from registered historical full60')
    for route in dev.values():
        reviewed_geometry(route)
    output = Path(output)
    with output.open('x'):
        pass
    metadata = model.metadata()
    result = {'model_contract': metadata['model_contract'], 'map_size': model.map_size,
              'map_preprocessing': metadata['map_preprocessing'], 'split': 'development', 'epoch': epoch,
              'checkpoint_sha256': checkpoint_sha256, 'teacher_used': False,
              'simulator_only': True, 'registration': REGISTRATION, 'suite': 'full',
              'registered_plan': plan, 'route_ids': [route['id'] for route in dev.values()],
              'comparison': 'Historical full60 physical task and index, with textured RGB, Stella and IMU observations',
              'historical_reference_percent': 60.25, 'mapper_config': mapper_config,
              'mapper_realtime_target_fps': 20,
              'flights': [], 'complete': False, 'score': None,
              'score_definition': '0.7 baseline + 0.15 overshoot + 0.15 cross-track outcome index',
              'outcome_points': OUTCOME_POINTS}
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.mps.get_rng_state()
    was_training = model.training
    device = next(model.parameters()).device
    try:
        model.eval()
        for case in plan:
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
                row = fly(case, act, env=env, slam_factory=slam_factory, guard=guard, map_size=model.map_size)
            finally:
                env.close()
            result['flights'].append(row)
            atomic_json(output, result)
            print(json.dumps(dict(evaluation_epoch=epoch, episode_id=case['episode_id'], status=row['status'])), flush=True)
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
