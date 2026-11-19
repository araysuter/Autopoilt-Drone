"""224px, 10 Hz visual waypoint planner above an 80 Hz mathematical tracker.

The tracker consumes predicted world-relative waypoints and the original 13-state
telemetry only. Privileged geometry is confined to demonstration labels and
simulator termination. The 240 Hz DSLPID motor loop is a simulator stabilizer;
this module is not a real-flight motor bridge.
"""
from __future__ import annotations

from io import BytesIO
from copy import deepcopy
from dataclasses import replace
import numpy as np

from .outdoor_env import OutdoorDroneEnv
from .scenes import segment_clear
from .scene_suite import (DIVERSE_SUITE, LEGACY_SUITE, DIVERSE_FAMILIES,
                          generate_suite_scene, scene_appearance, scene_families,
                          scene_perturbation_settings)

CONTRACT = 'mobilenetv3large224-state13-world-waypoints3-v1'
IMAGE_SIZE = 224
TRACKER_HZ = 80
PLANNER_HZ = 10
PHYSICS_HZ = 240
PLAN_INTERVAL = TRACKER_HZ // PLANNER_HZ
WAYPOINT_LIMITS = np.array([2., 2., .5], dtype=np.float32)
LOOKAHEAD_METERS = (.35, .7, 1.2)
PLANNER_SETTINGS = {
    'contract': CONTRACT, 'scene_version': 'outdoor-v1',
    'image_size': IMAGE_SIZE, 'image_dtype': 'uint8', 'camera': 'body-forward-rgb-jpeg',
    'renderer': 'pybullet-tiny-renderer', 'jpeg_quality': 85, 'fov_degrees': 90,
    'near_m': .03, 'far_m': 25., 'camera_offset_body_m': [.06, 0., .025],
    'physics_hz': PHYSICS_HZ, 'tracker_hz': TRACKER_HZ, 'planner_hz': PLANNER_HZ,
    'physics_substeps': 3, 'waypoints': 3, 'waypoint_limits_m': [2., 2., .5],
    'lookahead_m': list(LOOKAHEAD_METERS), 'teacher_clearance_m': .35,
    'initial_position_jitter_m': .12, 'initial_yaw_jitter_rad': .2,
    'tracker_max_speed_mps': .60, 'tracker_acceleration_mps2': 1.2,
    'simulator_only': True,
}


def planner_settings(suite=LEGACY_SUITE):
    """Versioned environment metadata; legacy checkpoint metadata is unchanged."""
    scene_families(suite)
    settings = deepcopy(PLANNER_SETTINGS)
    if suite == DIVERSE_SUITE:
        settings.update(scene_version=DIVERSE_SUITE, scene_suite=DIVERSE_SUITE,
                        scene_families=list(DIVERSE_FAMILIES),
                        appearance_version='seeded-ground-obstacles-canopies-v1',
                        endpoint_version='seeded-start-goal-xy-v1')
    return settings


class PlannerEnv(OutdoorDroneEnv):
    """Outdoor dynamics with one genuinely rendered 224px frame per 0.1s.

    ``step`` takes world velocity xyz and yaw rate, running three physical/PID
    ticks. ``planner_due`` is true exactly when a newly rendered frame is ready.
    Image and telemetry align on those planner ticks; intervening observations
    deliberately retain the last frame and expose its separate timestamp.
    """
    def __init__(self, family='grove', max_steps=4800, jpeg_quality=85,
                 initial_position_jitter=.12, initial_yaw_jitter=.2,
                 suite=LEGACY_SUITE, scene_perturbation=None):
        families = scene_families(suite)
        if suite == DIVERSE_SUITE and family == 'grove':
            family = families[0]
        if family not in families:
            raise ValueError(f'Unknown family {family!r} for {suite!r}')
        scene_perturbation_settings(scene_perturbation)
        if scene_perturbation is not None and suite != DIVERSE_SUITE:
            raise ValueError('Scene perturbation requires diverse20-v1')
        self.scene_perturbation = scene_perturbation
        self.suite = suite
        self.scene_version = suite
        super().__init__(family=family, max_steps=max_steps, jpeg_quality=jpeg_quality,
                         initial_position_jitter=initial_position_jitter,
                         initial_yaw_jitter=initial_yaw_jitter)
        self.substeps = 3
        self.camera_renders = 0
        self._frame = None
        self._frame_timestamp = 0.

    def _camera(self):
        p = self.p
        rotation = np.asarray(p.getMatrixFromQuaternion(self.raw[3:7])).reshape(3, 3)
        eye = self.raw[:3] + rotation @ np.array([.06, 0., .025])
        view = p.computeViewMatrix(eye, eye + rotation[:, 0], rotation[:, 2])
        projection = p.computeProjectionMatrixFOV(90, 1., .03, 25.)
        pixels = p.getCameraImage(IMAGE_SIZE, IMAGE_SIZE, viewMatrix=view,
            projectionMatrix=projection, renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.client)[2]
        rgb = np.asarray(pixels, dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 4)[..., :3]
        buffer = BytesIO()
        self.Image.fromarray(rgb).save(buffer, format='JPEG', quality=self.jpeg_quality)
        buffer.seek(0)
        with self.Image.open(buffer) as decoded:
            self._frame = np.array(decoded.convert('RGB'), dtype=np.uint8)
        self._frame_timestamp = self._ticks * self.dt
        self.camera_renders += 1
        return self._frame

    def reset(self, seed=None, family=None):
        self.camera_renders = 0
        self._frame = None
        self._expert_recovery_route = None
        self._expert_recovery_scene = None
        # The parent builds only scene geometry and renders once through our
        # camera override. Its legacy four-frame observation is never returned.
        if self.suite == LEGACY_SUITE:
            super().reset(seed, family)
        else:
            self._reset_suite(0 if seed is None else seed, family or self.family)
        self.frames.clear()
        self.frame_times.clear()
        return self._observation()

    def _reset_suite(self, seed, family):
        from .scenes import plan_route
        scene = generate_suite_scene(seed, family, self.suite, self.scene_perturbation)
        self.route = np.asarray(plan_route(scene, clearance=.4), dtype=float)
        rng = np.random.default_rng(seed)
        offset = rng.uniform(-self.initial_position_jitter, self.initial_position_jitter, 3)
        offset[2] = np.clip(offset[2], -.1, .1)
        yaw = float(rng.uniform(-self.initial_yaw_jitter, self.initial_yaw_jitter))
        self._load_suite_scene(seed, scene, np.array([*scene.start, 1.])+offset, yaw)

    def _load_suite_scene(self, seed, scene, position, yaw):
        self.scene = scene
        self.family = scene.family
        self.goal = np.array([*scene.goal, 1.])
        self.aviary.INIT_XYZS = np.asarray(position, dtype=float).reshape(1, 3)
        self.aviary.INIT_RPYS = np.array([[0., 0., yaw]])
        raw, _ = self.aviary.reset(seed=seed)
        self.raw = np.asarray(raw[0], dtype=np.float64)
        self.controller.reset()
        self.steps = self._ticks = 0
        self._yaw_target = yaw
        self._done, self._ready = False, True
        self.obstacle_ids = []
        p, appearance = self.p, scene_appearance(seed, self.family)
        self.appearance = appearance
        # BaseAviary owns the existing ground collision plane. Recolor it in
        # place, without adding a raised floor that would change the dynamics.
        for index in range(p.getNumBodies(physicsClientId=self.client)):
            ident = p.getBodyUniqueId(index, physicsClientId=self.client)
            if ident not in set(int(value) for value in self.aviary.DRONE_IDS):
                p.changeVisualShape(ident, -1, rgbaColor=appearance['ground_rgba'], physicsClientId=self.client)
        for index, obj in enumerate(self.scene.obstacles):
            color = appearance['obstacle_rgba'][index % len(appearance['obstacle_rgba'])]
            if obj.kind == 'box':
                ident = self._box([obj.x, obj.y, obj.height/2], [obj.half_x, obj.half_y, obj.height/2], color)
            else:
                shape = p.createCollisionShape(p.GEOM_CYLINDER, radius=obj.half_x, height=obj.height, physicsClientId=self.client)
                visual = p.createVisualShape(p.GEOM_CYLINDER, radius=obj.half_x, length=obj.height,
                                            rgbaColor=color, physicsClientId=self.client)
                ident = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, baseVisualShapeIndex=visual,
                                         basePosition=[obj.x, obj.y, obj.height/2], physicsClientId=self.client)
                if obj.kind == 'tree':
                    canopy = p.createVisualShape(p.GEOM_SPHERE, radius=.8,
                        rgbaColor=appearance['tree_rgba'], physicsClientId=self.client)
                    crown = p.createCollisionShape(p.GEOM_SPHERE, radius=.8, physicsClientId=self.client)
                    self.obstacle_ids.append(p.createMultiBody(baseMass=0, baseCollisionShapeIndex=crown,
                        baseVisualShapeIndex=canopy, basePosition=[obj.x, obj.y, obj.height+.5], physicsClientId=self.client))
            self.obstacle_ids.append(ident)
        self._box([*self.scene.goal, .025], [.25, .25, .025], appearance['goal_rgba'], collision=False)
        self._prepare_suite_camera()
        self._camera()

    def _prepare_suite_camera(self):
        """Allow a suite consumer to finish visual setup before the first frame."""

    def _observation(self):
        state = np.concatenate((self.goal - self.raw[:3], self.raw[10:13],
                                self.raw[7:10], self.raw[13:16], self.raw[2:3]))
        return {'frame': self._frame, 'state': state.astype(np.float32),
                'timestamp': self._ticks * self.dt,
                'frame_timestamp': self._frame_timestamp,
                'planner_due': self.steps % PLAN_INTERVAL == 0}

    def step(self, action):
        self._check_ready()
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError('action must contain four finite velocity/yaw-rate values')
        action = np.clip(action, [-.65, -.65, -.5, -1.], [.65, .65, .5, 1.])
        before = np.linalg.norm(self.goal - self.raw[:3])
        collision = False
        for _ in range(self.substeps):
            self._yaw_target = (self._yaw_target + action[3] * self.dt + np.pi) % (2*np.pi) - np.pi
            rpm, _, _ = self.controller.computeControl(self.dt,
                cur_pos=self.raw[:3], cur_quat=self.raw[3:7],
                cur_vel=self.raw[10:13], cur_ang_vel=self.raw[13:16],
                target_pos=self.raw[:3], target_vel=action[:3],
                target_rpy=np.array([0., 0., self._yaw_target]),
                target_rpy_rates=np.array([0., 0., action[3]]))
            raw, _, _, _, _ = self.aviary.step(rpm.reshape(1, 4))
            self.raw = np.asarray(raw[0], dtype=np.float64)
            self._ticks += 1
            if self.p.getContactPoints(bodyA=int(self.aviary.DRONE_IDS[0]), physicsClientId=self.client):
                collision = True
                break
        self.steps += 1
        if self.steps % PLAN_INTERVAL == 0:
            self._camera()
        distance = float(np.linalg.norm(self.goal - self.raw[:3]))
        success = distance < .22
        altitude_violation = bool(self.raw[2] < .5 or self.raw[2] > 1.5)
        xmin, xmax, ymin, ymax = self.scene.bounds
        out_of_bounds = bool(altitude_violation or not (xmin < self.raw[0] < xmax and ymin < self.raw[1] < ymax))
        terminated = bool(collision or success or out_of_bounds)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self._done = terminated or truncated
        info = {'success': bool(success), 'collision': collision, 'out_of_bounds': out_of_bounds,
                'altitude_violation': altitude_violation, 'distance': distance,
                'steps': self.steps, 'simulation_time': self._ticks*self.dt,
                'camera_renders': self.camera_renders}
        reward = float(before - distance - .0005 + 5*success - 5*collision - 3*out_of_bounds)
        return self._observation(), reward, terminated, truncated, info


def expert_waypoints_with_status(env: PlannerEnv, clearance=.35):
    """Privileged labels plus validity; replan when drift hides the original route.

    Connect the current position to the furthest visible route vertex. March
    along that verified polyline at the requested cumulative distances, inserting
    each intervening corner rather than cutting across it. A safe off-route pose
    can require a new route before any original route vertex becomes visible.
    Unverifiable poses emit a braking fallback with ``valid=False`` so collectors
    can retain failure evidence without treating the fallback as an expert label.
    Geometry and this status remain teacher-only; student observations are unchanged.
    """
    env._check_ready()
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError('clearance must be nonnegative and finite')
    origin = env.raw[:3]
    altitude_hold = np.clip(1.-origin[2], -.5, .5) if np.isfinite(origin[2]) else 0.
    fallback = np.tile([0., 0., altitude_hold], (3, 1))
    status = {'valid': False, 'reason': 'unsafe_origin',
              'clearance_m': float(clearance), 'replanned': False}
    if not np.isfinite(origin).all() or not segment_clear(origin[:2], origin[:2], env.scene, clearance):
        return fallback.astype(np.float32), status
    route = env.route
    visible = [i for i, point in enumerate(route)
               if segment_clear(origin[:2], point, env.scene, clearance)]
    if not visible:
        status['replanned'] = True
        cached = getattr(env, '_expert_recovery_route', None)
        if getattr(env, '_expert_recovery_scene', None) is env.scene and cached is not None:
            route = cached
            visible = [i for i, point in enumerate(route)
                       if segment_clear(origin[:2], point, env.scene, clearance)]
        if not visible:
            from .scenes import plan_route
            recovery_scene = replace(env.scene, start=tuple(float(x) for x in origin[:2]))
            for resolution in (.25, .1):
                try:
                    route = np.asarray(plan_route(recovery_scene, clearance=clearance,
                                                  resolution=resolution), dtype=float)
                    break
                except ValueError:
                    route = None
            if route is None:
                status['reason'] = 'no_safe_route'
                return fallback.astype(np.float32), status
            env._expert_recovery_route, env._expert_recovery_scene = route, env.scene
            visible = [i for i, point in enumerate(route)
                       if segment_clear(origin[:2], point, env.scene, clearance)]
    if not visible:
        status['reason'] = 'no_safe_connection'
        return fallback.astype(np.float32), status
    suffix = [origin[:2].copy(), *[point.copy() for point in route[max(visible):]]]
    path = [suffix[0]]
    for point in suffix[1:]:
        if np.linalg.norm(point - path[-1]) > 1e-7:
            path.append(point)
    if len(path) == 1:
        status.update(valid=True, reason='at_goal')
        return fallback.astype(np.float32), status
    # Each target advances along the polyline, stopping at an unrepresented
    # corner even when its nominal lookahead would lie beyond that corner.
    result, segment, distance_done = [], 1, 0.
    cursor = path[0].copy()
    for desired in LOOKAHEAD_METERS:
        remaining = max(0., desired-distance_done)
        delta = path[segment]-cursor
        length = float(np.linalg.norm(delta))
        advance = min(remaining, length)
        target = cursor + delta*(advance/max(length, 1e-9))
        offset = np.r_[target-origin[:2], 1.-origin[2]]
        result.append(np.clip(offset, -WAYPOINT_LIMITS, WAYPOINT_LIMITS))
        cursor, distance_done = target, distance_done+advance
        if advance >= length-1e-8 and segment < len(path)-1:
            segment += 1
    labels = np.asarray(result, dtype=np.float32)
    previous = origin[:2]
    for offset in labels:
        point = origin[:2]+offset[:2]
        if not segment_clear(previous, point, env.scene, clearance):
            status['reason'] = 'unsafe_label_segment'
            return fallback.astype(np.float32), status
        previous = point
    status.update(valid=True, reason='replanned_route' if status['replanned'] else 'original_route')
    return labels, status


def expert_waypoints(env: PlannerEnv, clearance=.35) -> np.ndarray:
    """Compatibility labels-only API; collectors should also inspect validity."""
    return expert_waypoints_with_status(env, clearance)[0]


class WaypointTracker:
    """80 Hz, scene-blind velocity/yaw controller for a 10 Hz predicted path.

    Coordinates are anchored relative to the fixed goal: position=-state[:3].
    Thus anchoring a plan requires only public telemetry, no simulator pose or
    route. ``action`` returns a velocity setpoint, not individual motor commands.
    """
    def __init__(self, max_speed=.60, acceleration=1.2):
        if not .1 <= max_speed <= .65 or acceleration <= 0:
            raise ValueError('max_speed must be .1..65 m/s and acceleration positive')
        self.max_speed, self.acceleration = max_speed, acceleration
        self.reset()

    def reset(self):
        self.path = None
        self.velocity = np.zeros(3, dtype=np.float64)

    def set_plan(self, offsets, state):
        offsets, state = np.asarray(offsets, dtype=np.float64), np.asarray(state, dtype=np.float64)
        if offsets.shape != (3, 3) or state.shape != (13,) or not np.isfinite(offsets).all() or not np.isfinite(state).all():
            raise ValueError('plan must be finite [3,3] and telemetry finite [13]')
        self.path = -state[:3] + np.clip(offsets, -WAYPOINT_LIMITS, WAYPOINT_LIMITS)

    def action(self, state, dt=1/TRACKER_HZ):
        state = np.asarray(state, dtype=np.float64)
        if state.shape != (13,) or not np.isfinite(state).all() or not np.isfinite(dt) or dt <= 0:
            raise ValueError('finite state[13] and positive finite dt required')
        position = -state[:3]
        target = position if self.path is None else self.path[-1]
        if self.path is not None:
            for point in self.path:
                if np.linalg.norm(point-position) > .08:
                    target = point
                    break
        desired = 1.8*(target-position) - .08*state[3:6]
        speed = np.linalg.norm(desired)
        if speed > self.max_speed:
            desired *= self.max_speed/speed
        desired[2] = np.clip(desired[2], -.35, .35)
        change = desired-self.velocity
        change_size = np.linalg.norm(change)
        self.velocity += change*min(1., self.acceleration*dt/max(change_size, 1e-9))
        yaw_goal = np.arctan2(self.velocity[1], self.velocity[0]) if np.linalg.norm(self.velocity[:2]) > .03 else state[8]
        yaw_error = (yaw_goal-state[8]+np.pi) % (2*np.pi)-np.pi
        yaw_rate = np.clip(1.8*yaw_error, -1., 1.)
        return np.r_[self.velocity, yaw_rate].astype(np.float32)

    __call__ = action
