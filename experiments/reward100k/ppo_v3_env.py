"""Per-stream simulator, ordered route and terminal observation contract for PPO v3."""
from collections import Counter
from pathlib import Path
import traceback
import json

import numpy as np


class RouteProjection:
    def __init__(self, points, index=0):
        self.points = np.asarray(points, dtype=float)
        self.delta = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.delta, axis=1)
        if not len(self.lengths) or np.any(self.lengths <= 0):
            raise ValueError("Route must have nonzero consecutive segments")
        self.starts = np.r_[0., self.lengths.cumsum()[:-1]]
        self.index = index
        self.length = self.lengths.sum()

    def project(self, xy):
        indices = np.arange(max(0, self.index-1), min(len(self.lengths), self.index+2))
        offsets = xy-self.points[indices]
        along = np.clip(np.sum(offsets*self.delta[indices], axis=1)/self.lengths[indices]**2, 0, 1)
        errors = np.linalg.norm(offsets-along[:, None]*self.delta[indices], axis=1)
        best = np.argmin(errors)
        self.index = indices[best]
        return float(self.starts[self.index]+along[best]*self.lengths[self.index]), float(errors[best])


def choose_launch(routes, stream, episode, role, rng, suffix_start, streams):
    # Assign roles per stream to control transition shares despite differences in episode duration.
    # Small runs rotate a single-stream cohort externally using explicit --starts.
    mode = role
    if mode == 'fixed':
        selected = routes[(stream + episode * streams) % len(routes)]
        return selected, selected.get('initial_segment', 0)
    pool = [r for r in routes if (r['scenario']=='baseline') == (mode != 'recovery')]
    if not pool:
        raise ValueError(f'Empty route pool for {mode}')
    route = pool[int(rng.integers(len(pool)))]
    if mode != 'suffix':
        return route, 0
    from launch_setback import historical_route
    route = historical_route(route)
    project = RouteProjection(route['approved_path'])
    distance = rng.uniform(suffix_start, min(.95, suffix_start+.18))*project.length
    i = int(np.searchsorted(project.starts, distance, side='right')-1)
    start = project.points[i]+(distance-project.starts[i])*project.delta[i]/project.lengths[i]
    return dict(route, start=start.tolist(), initialScenario={}), i


def geometry(env, route):
    drone = int(env.aviary.DRONE_IDS[0])
    clear = .25
    for obstacle in env.obstacle_ids:
        for result in env.p.getClosestPoints(drone, obstacle, .25, physicsClientId=env.client):
            clear = min(clear, result[8])
    x, y = env.raw[:2]
    xmin, xmax, ymin, ymax = env.scene.bounds
    along, error = route.project(env.raw[:2])
    return dict(progress_m=along, path_error_m=error, clearance_m=clear,
                boundary_m=min(x-xmin, xmax-x, y-ymin, ymax-y)-.06)


def worker(conn, routes, stream, mode, cfg):
    from drone_nav.catalog_collection import PolicyInertialState
    from drone_nav.real_slam_model import policy_raster
    from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
    from drone_nav import simulator_gps, simulator_goal_velocity, simulator_goal_history
    from ppo_overnight import TrainingEnv
    from reward_v3 import RouteReward
    rng = np.random.default_rng(cfg.seed+stream)
    episode, suffix_start, suffix_results = 0, .72, []
    try:
        depth = None
        if cfg.action_prior=='camera-map':
            from camera_ppo_observer import CameraPPOObserver, load_depth_backend
            depth = load_depth_backend(cfg)
        advanced = []
        unlocked = False
        if getattr(cfg,'advanced_routes',None):
            from camera_curriculum_gate import gate_is_open
            advanced = json.loads(cfg.advanced_routes.read_text())['routes']
            if not advanced or any(r['split']!='train' or not r['trainingEligible'] for r in advanced):
                raise ValueError('Advanced training must contain training-eligible courses only')
            if {r['id'] for r in routes}.intersection(r['id'] for r in advanced):
                raise ValueError('Expansion duplicates the base catalog')
        env_class = TrainingEnv
        if advanced:
            from long_courses import environment_class
            env_class = environment_class()
        with env_class(slam_size=448, max_steps=cfg.max_episode_steps) as env:
            while True:
                if advanced and not unlocked:
                    unlocked = gate_is_open(cfg.output/'curriculum-gate.json', cfg.experiment_id, cfg.output)
                pool = advanced if unlocked and mode in ('suffix','full') and episode%2 else routes
                route, segment = choose_launch(pool, stream, episode, mode, rng, suffix_start, cfg.streams)
                episode += 1
                project = RouteProjection(route['approved_path'], segment)
                env.max_steps = cfg.advanced_episode_steps if advanced and pool is advanced else cfg.max_episode_steps
                current = env.reset_route(route)
                env._goal_hold_steps = 0
                start = geometry(env, project)
                reward = RouteReward(route_length_m=project.length, **start, gamma=cfg.gamma,
                                     exit_penalty=cfg.exit_cost, collision_penalty=cfg.collision_cost)
                totals = Counter()
                prior = None
                if cfg.action_prior == 'lidar':
                    from range_control import RangeActionPrior, blend_residual
                    prior = RangeActionPrior('lidar')
                furthest = start['progress_m']
                camera = CameraPPOObserver(env,cfg,depth) if depth is not None else None
                inertial = None if camera is not None else PolicyInertialState(env)
                history = simulator_goal_history.ExposureHistory()
                context = camera or make_profile_slam(env,bridge=Path(cfg.bridge),vocabulary=Path(cfg.vocabulary),
                                                       mapper_config=DENSE_CONFIG)
                with context as slam:
                    def observe(obs):
                        if camera is not None:
                            return camera.observe(obs)
                        stamp = float(obs['timestamp'])
                        mapped = slam.update(env.slam_frame, stamp)
                        gps = simulator_gps.gps_features(env.raw[:3], env.raw[9], env.raw[10:13], env.goal)
                        state = simulator_gps.policy_state(inertial.update(obs), gps)
                        vel = simulator_goal_velocity.from_gps(gps, env.raw[9], env.raw[10:13])
                        state = simulator_goal_velocity.append_state(state, vel)
                        state = np.r_[state, history.update(stamp, gps)].astype(np.float32)
                        return obs['frame'], state, policy_raster(mapped.raster, 96), mapped.status
                    conn.send(observe(current))
                    while True:
                        cmd = conn.recv()
                        if cmd is None:
                            return
                        if camera is not None:
                            cmd = camera.apply(cmd, cfg.residual_scale)
                        elif prior is not None:
                            cmd = blend_residual(prior.command(env), cmd, cfg.residual_scale)
                        before_xy = env.raw[:2].copy()
                        current, _, done, cut, info = env.step(cmd)
                        outcome = next((k for k, hit in [('collision',info['collision']),
                                        ('exit',info['out_of_bounds'] or info['altitude_violation']),
                                        ('success',info['success']), ('timeout',cut)] if hit), None)
                        if (done or cut) != (outcome is not None):
                            raise RuntimeError(f'Termination disagrees with simulator outcome: {info}')
                        fields = geometry(env, project)
                        travel_m = float(np.linalg.norm(env.raw[:2] - before_xy))
                        terms = reward.step(**fields, travel_m=travel_m, dt=.05, outcome=outcome)
                        furthest = max(furthest, fields['progress_m'])
                        totals.update(terms)
                        final_obs = observe(current) if outcome=='timeout' else None
                        summary = None
                        if outcome:
                            summary = dict(mode=mode, route=route['id'], outcome=outcome, steps=env.steps,
                                           route_fraction=float(furthest/project.length), reward_terms=dict(totals),
                                           start_fraction=float(start['progress_m']/project.length))
                            if camera is not None:
                                summary.update(camera_observations=dict(camera.stats),advanced_curriculum_unlocked=unlocked,
                                               advanced_course=bool(advanced and pool is advanced),horizon=env.max_steps)
                        conn.send((terms, outcome, final_obs, summary))
                        if outcome:
                            if mode=='suffix':
                                suffix_results.append(outcome=='success')
                                if len(suffix_results)==8:
                                    if sum(suffix_results)>=6:
                                        suffix_start = max(.05, suffix_start-.15)
                                    suffix_results.clear()
                            break
                        conn.send(observe(current))
    except (BrokenPipeError, EOFError):
        pass
    except BaseException:
        conn.send({'worker_error':traceback.format_exc()})
    finally:
        conn.close()
