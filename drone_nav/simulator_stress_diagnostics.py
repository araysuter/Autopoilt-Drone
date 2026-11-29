"""Separate closed-loop diagnostics for the fixed-altitude simulator."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256

import numpy as np

APPEARANCE_SEEDS = (291101, 291102, 291103)


@dataclass(frozen=True)
class CameraAppearance:
    """One fixed camera response for the whole simulated flight."""

    exposure: float
    contrast: float
    channel_gains: tuple[float, float, float]

    @classmethod
    def sample(cls, seed):
        rng = np.random.default_rng(seed)
        return cls(float(rng.uniform(.78, 1.20)), float(rng.uniform(.82, 1.18)),
                   tuple(map(float, rng.uniform(.85, 1.15, 3))))

    def apply(self, rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError('Expected one uint8 RGB exposure')
        pixels = (rgb.astype(np.float32) - 127.5) * self.contrast + 127.5
        pixels *= np.asarray(self.channel_gains, dtype=np.float32) * self.exposure
        return np.rint(pixels).clip(0, 255).astype(np.uint8)


class CameraAppearanceEnv:
    """Expose matching perturbed tracker and policy images at the original timestamp."""

    def __init__(self, env, appearance):
        self.env = env
        self.appearance_response = appearance
        self.launch = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _frame(self, observation):
        source = self.env.slam_frame
        self.slam_frame = (source if self.appearance_response is None
                           else self.appearance_response.apply(source))
        if self.appearance_response is None:
            return observation
        image = self.env.Image.fromarray(self.slam_frame)
        resized = image.resize((224, 224), self.env.Image.Resampling.LANCZOS)
        return {**observation, 'frame': np.asarray(resized, dtype=np.uint8)}

    def reset_case(self, case):
        from .novel_scene_suite import geometry_sha256

        obs = self._frame(self.env.reset_case(case))
        self.launch = dict(raw_sha256=sha256(self.env.raw.tobytes()).hexdigest(),
                           geometry_sha256=geometry_sha256(self.env.scene),
                           goal=np.asarray(self.env.goal).tolist(),
                           rgb_sha256=sha256(self.slam_frame.tobytes()).hexdigest())
        return obs

    def step(self, action):
        observation, reward, done, truncated, info = self.env.step(action)
        return self._frame(observation), reward, done, truncated, info


def appearance_flights(case, *, act_factory, env_factory, slam_factory, guard, options=None):
    """Run one unmodified camera control and three predetermined response shifts."""
    from .real_slam_evaluation import fly

    options = {} if options is None else options
    rows = []
    for seed in (None, *APPEARANCE_SEEDS):
        appearance = None if seed is None else CameraAppearance.sample(seed)
        with _managed_env(env_factory) as env:
            camera = CameraAppearanceEnv(env, appearance)
            flight = fly(case, act_factory(), env=camera, slam_factory=slam_factory,
                         guard=guard, **options)
            launch = camera.launch
        if rows:
            control = rows[0]['launch']
            if any(control[key] != launch[key] for key in ('raw_sha256', 'geometry_sha256', 'goal')):
                raise ValueError('Appearance diagnostic changed launch state, layout, or goal')
            if control['rgb_sha256'] == launch['rgb_sha256']:
                raise ValueError('Appearance variant reproduced the unmodified launch exposure')
        rows.append(dict(appearance_seed=seed,
                         response=None if appearance is None else asdict(appearance),
                         launch=launch, flight=flight))
    return {'schema': 'simulator-camera-response-v1', 'rows': rows}


@dataclass(frozen=True)
class SupervisorLimits:
    geofence_margin_m: float = .20
    horizon_s: float = .35
    min_altitude_m: float = .60
    max_altitude_m: float = 1.40
    obstacle_gap_m: float = .18


def stop_reasons(position, velocity, desired_xy, bounds, closest_gap_m, limits=SupervisorLimits()):
    """Gate a simulator control before stepping physics."""
    position, velocity, desired_xy, bounds = map(np.asarray, (position, velocity, desired_xy, bounds))
    if (position.shape != (3,) or velocity.shape != (3,) or desired_xy.shape != (2,)
            or bounds.shape != (4,) or not np.isfinite(np.r_[position, velocity, desired_xy, bounds]).all()
            or np.isnan(closest_gap_m)):
        raise ValueError('Invalid supervisor observation')
    xmin, xmax, ymin, ymax = bounds
    lower = np.array([xmin, ymin]) + limits.geofence_margin_m
    upper = np.array([xmax, ymax]) - limits.geofence_margin_m
    points = np.stack((position[:2], position[:2] + limits.horizon_s * velocity[:2],
                       position[:2] + limits.horizon_s * desired_xy))
    reasons = []
    if np.any((points <= lower) | (points >= upper)):
        reasons.append('geofence')
    heights = position[2] + limits.horizon_s * np.array([0., velocity[2]])
    if np.any((heights <= limits.min_altitude_m) | (heights >= limits.max_altitude_m)):
        reasons.append('altitude')
    if closest_gap_m <= limits.obstacle_gap_m:
        reasons.append('local_obstacle')
    return reasons


class _Stopped(RuntimeError):
    def __init__(self, detail):
        self.detail = detail


def supervisor_flight(case, act, *, env_factory, slam_factory, guard, options=None):
    """Run an independent simulator attempt and abort at the first gate violation."""
    from .real_slam_evaluation import fly
    from .velocity_control import heading_to_world, physical_velocity_action

    options = {} if options is None else options
    limits = SupervisorLimits()
    with _managed_env(env_factory) as env:
        def supervised_action(frame, state, raster):
            action = np.asarray(act(frame, state, raster))
            if action.shape != (3,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1.000001):
                raise ValueError('Invalid autonomous action')
            raw = env.raw
            desired = heading_to_world(physical_velocity_action(action)[:2], raw[9])
            drone = int(env.aviary.DRONE_IDS[0])
            points = (point for obstacle in env.obstacle_ids
                      for point in env.p.getClosestPoints(drone, obstacle, limits.obstacle_gap_m,
                                                         physicsClientId=env.client))
            gap = min((float(point[8]) for point in points), default=np.inf)
            reasons = stop_reasons(raw[:3], raw[10:13], desired, env.scene.bounds, gap, limits)
            if reasons:
                raise _Stopped(dict(step=env.steps, reasons=reasons, world_position_m=raw[:3].tolist(),
                                    closest_obstacle_gap_m=gap if np.isfinite(gap) else None,
                                    blocked_action=action.tolist()))
            return action

        try:
            flight = fly(case, supervised_action, env=env, slam_factory=slam_factory, guard=guard, **options)
            intervention = None
        except _Stopped as stop:
            flight = None
            intervention = stop.detail
    return dict(schema='simulator-abort-supervisor-v1', case=case, limits=asdict(limits),
                intervention=intervention, flight=flight)


@contextmanager
def _managed_env(factory):
    env = factory()
    try:
        yield env
    finally:
        env.close()
