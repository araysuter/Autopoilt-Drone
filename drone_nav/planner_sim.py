"""224px, 10 Hz visual waypoint planner above an 80 Hz mathematical tracker.

The tracker consumes predicted world-relative waypoints and the original 13-state
telemetry only. Privileged geometry is confined to demonstration labels and
simulator termination. The 240 Hz DSLPID motor loop is a simulator stabilizer;
this module is not a real-flight motor bridge.
"""
from __future__ import annotations

from io import BytesIO
import numpy as np

from .outdoor_env import OutdoorDroneEnv
from .scenes import segment_clear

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


class PlannerEnv(OutdoorDroneEnv):
    """Outdoor dynamics with one genuinely rendered 224px frame per 0.1s.

    ``step`` takes world velocity xyz and yaw rate, running three physical/PID
    ticks. ``planner_due`` is true exactly when a newly rendered frame is ready.
    Image and telemetry align on those planner ticks; intervening observations
    deliberately retain the last frame and expose its separate timestamp.
    """
    def __init__(self, family='grove', max_steps=4800, jpeg_quality=85,
                 initial_position_jitter=.12, initial_yaw_jitter=.2):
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
        # The parent builds only scene geometry and renders once through our
        # camera override. Its legacy four-frame observation is never returned.
        super().reset(seed, family)
        self.frames.clear()
        self.frame_times.clear()
        return self._observation()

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


def expert_waypoints(env: PlannerEnv, clearance=.35) -> np.ndarray:
    """Privileged, segment-checked short path; corners are explicit targets.

    Connect the current position to the furthest visible route vertex. March
    along that verified polyline at the requested cumulative distances, inserting
    each intervening corner rather than cutting across it. If no safe connection
    exists, emit zero horizontal offsets (braking) and altitude hold.
    """
    env._check_ready()
    origin = env.raw[:3]
    fallback = np.tile([0., 0., np.clip(1.-origin[2], -.5, .5)], (3, 1))
    visible = [i for i, point in enumerate(env.route)
               if segment_clear(origin[:2], point, env.scene, clearance)]
    if not visible:
        return fallback.astype(np.float32)
    suffix = [origin[:2].copy(), *[point.copy() for point in env.route[max(visible):]]]
    path = [suffix[0]]
    for point in suffix[1:]:
        if np.linalg.norm(point - path[-1]) > 1e-7:
            path.append(point)
    if len(path) == 1:
        return fallback.astype(np.float32)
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
            return fallback.astype(np.float32)
        previous = point
    return labels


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
