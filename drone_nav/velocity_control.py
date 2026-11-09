"""Simulator-only 2.5D body-horizontal velocity and yaw-rate control.

The 20 Hz actor commands no altitude or collective. A conventional 240 Hz
velocity/altitude controller feeds the existing attitude PID and motor mixer.
Privileged geometry is used exclusively by the expert and disturbance guard.
"""
from __future__ import annotations

import numpy as np

from .attitude_sim import AttitudeEnv, wrapped
from .recovery_teacher import RecoveryTeacher
from .scenes import segment_clear

CONTRACT = 'velocity224-gru512-state13-bodyxyyaw20hz-altitudehold-v1'
CONTROL_HZ, PHYSICS_HZ, IMAGE_SIZE = 20, 240, 224
ACTION_SCALE = np.array([.55, .55, .8], dtype=np.float32)
ACTION_NAMES = ('heading_velocity_x_m_s', 'heading_velocity_y_m_s', 'yaw_rate_rad_s')
ALTITUDE_TARGET_M = 1.
DISTURBANCES = ('low-altitude', 'lateral-velocity', 'heading-overshoot')
LEGACY_DISTURBANCE_CONTRACT = 'teacher-route-guard-v1'
EVALUATION_DISTURBANCE_CONTRACT = 'physical-contact-no-route-guard-v2'
VELOCITY_TEACHER = 'canonical-route-euclidean-corner-escape-v1'


def segment_aabb_clearance(start, end, obstacle):
    """Exact Euclidean distance between a 2D segment and an obstacle AABB."""
    start, end = np.asarray(start), np.asarray(end)
    low = np.array([obstacle.x-obstacle.half_x, obstacle.y-obstacle.half_y])
    high = np.array([obstacle.x+obstacle.half_x, obstacle.y+obstacle.half_y])
    delta = end-start
    enter, leave = 0., 1.
    intersects = True
    for axis in range(2):
        if abs(delta[axis]) < 1e-12:
            if not low[axis] <= start[axis] <= high[axis]:
                intersects = False
                break
        else:
            edges = sorted(((low[axis]-start[axis])/delta[axis],
                            (high[axis]-start[axis])/delta[axis]))
            enter, leave = max(enter, edges[0]), min(leave, edges[1])
            if enter > leave:
                intersects = False
                break
    if intersects:
        return 0.
    endpoint = min(np.linalg.norm(np.maximum(np.maximum(low-point, point-high), 0.))
                   for point in (start, end))
    corners = np.array([[x, y] for x in (low[0], high[0]) for y in (low[1], high[1])])
    fraction = np.clip((corners-start)@delta/max(float(delta@delta), 1e-20), 0., 1.)
    return float(min(endpoint, np.linalg.norm(corners-start-fraction[:, None]*delta, axis=1).min()))


def physical_velocity_action(normalized):
    value = np.asarray(normalized, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError('Velocity action must contain three finite normalized values')
    return (np.clip(value, -1., 1.) * ACTION_SCALE).astype(np.float32)


def normalized_velocity_action(physical):
    value = np.asarray(physical, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError('Velocity action must contain three finite physical values')
    return np.clip(value / ACTION_SCALE, -1., 1.).astype(np.float32)


def heading_to_world(horizontal, yaw):
    x, y = horizontal
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c*x-s*y, s*x+c*y], dtype=np.float64)


def world_to_heading(horizontal, yaw):
    return heading_to_world(horizontal, -yaw)


class VelocityEnv(AttitudeEnv):
    """Twenty Hz heading-frame commands with an explicit fixed 1 m altitude."""

    def _observation(self):
        obs = super()._observation()
        obs.pop('previous_action', None)
        return obs

    def settings(self):
        return dict(contract=CONTRACT, control_hz=CONTROL_HZ, physics_hz=PHYSICS_HZ,
                    image_size=IMAGE_SIZE, image_layout='HWC', state_dim=13,
                    previous_action_dim=0, action_dim=3, action_names=list(ACTION_NAMES),
                    action_scale=ACTION_SCALE.tolist(), normalized_bounds=[-1., 1.],
                    command_frame='heading xy, yaw rotation only',
                    velocity_target_hold='world target frozen for 12 physics ticks',
                    altitude_target_m=ALTITUDE_TARGET_M, altitude_bounds_m=[.5, 1.5],
                    stage='2.5D-horizontal-navigation-fixed-altitude',
                    velocity_controller='world-velocity-p2.5-accelclip1.5-altitude-p5-d3-clip3-v1',
                    stabilizer='cf2x-dslpid-gains-rotation-error-body-rate-v1',
                    scene_suite=self.suite, jpeg_quality=self.jpeg_quality,
                    max_collective_n=self.max_collective_n, hover_fraction=self.hover_fraction,
                    mass_kg=float(self.aviary.M), gravity_m_s2=float(self.aviary.G),
                    simulator_only=True)

    def _velocity_attitude(self, desired_world_xy, yaw_rate):
        # Re-evaluate from fresh physics state at 240 Hz, including altitude.
        accel = np.empty(3, dtype=np.float64)
        accel[:2] = np.clip(2.5*(desired_world_xy-self.raw[10:12]), -1.5, 1.5)
        accel[2] = np.clip(5*(ALTITUDE_TARGET_M-self.raw[2])-3*self.raw[12], -3., 3.)
        force = self.aviary.M*(accel+np.array([0., 0., self.aviary.G]))
        fx, fy = world_to_heading(force[:2], self.raw[9])
        roll = np.arctan2(-fy, np.sqrt(fx*fx+force[2]**2))
        pitch = np.arctan2(fx, force[2])
        collective = np.linalg.norm(force)/self.max_collective_n
        return np.array([roll, pitch, yaw_rate, collective], dtype=np.float64)

    def step(self, action):
        self._check_ready()
        command = physical_velocity_action(action)
        applied = normalized_velocity_action(command)
        desired_world_xy = heading_to_world(command[:2], self.raw[9])
        before = np.linalg.norm(self.goal-self.raw[:3])
        collision, saturated, rpm_history, attitude_history = False, False, [], []
        start_tick = self._ticks
        for _ in range(self.substeps):
            attitude = self._velocity_attitude(desired_world_xy, command[2])
            self._yaw_target = wrapped(self._yaw_target+command[2]*self.dt)
            rpm, clipped = self._attitude_rpm(attitude)
            saturated |= clipped
            attitude_history.append(attitude.tolist())
            rpm_history.append(rpm.copy())
            raw, _, _, _, _ = self.aviary.step(rpm.reshape(1, 4))
            self.raw = np.asarray(raw[0], dtype=np.float64)
            self._ticks += 1
            if self.p.getContactPoints(bodyA=int(self.aviary.DRONE_IDS[0]), physicsClientId=self.client):
                collision = True
                break
        self.steps += 1
        self._camera()
        distance = float(np.linalg.norm(self.goal-self.raw[:3]))
        success = distance < .22
        altitude = bool(self.raw[2] < .5 or self.raw[2] > 1.5)
        xmin, xmax, ymin, ymax = self.scene.bounds
        outside = bool(altitude or not (xmin < self.raw[0] < xmax and ymin < self.raw[1] < ymax))
        terminated = bool(collision or success or outside)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self._done = terminated or truncated
        info = dict(success=bool(success), collision=collision, out_of_bounds=outside,
                    altitude_violation=altitude, distance=distance, steps=self.steps,
                    simulation_time=self._ticks*self.dt, physics_ticks=self._ticks-start_tick,
                    applied_action=applied.tolist(), physical_action=command.tolist(),
                    desired_world_velocity_xy=desired_world_xy.tolist(),
                    attitude_commands=attitude_history, motor_rpm=np.asarray(rpm_history).tolist(),
                    motor_saturated=saturated, simulator_only=True)
        return self._observation(), float(before-distance), terminated, truncated, info


class VelocityExpert:
    """Privileged canonical routing labels; no route information enters actor inputs."""

    def __init__(self, env):
        self.env = env
        self.route = RecoveryTeacher(env.scene, clearance=.4)

    def action(self):
        env = self.env
        waypoints, status = self.route.waypoints(env.raw[:3])
        if not status['valid']:
            if status.get('reason') != 'unsafe_origin':
                raise ValueError(f'Invalid velocity expert route: {status}')
            target, status = self._corner_escape(status)
            desired_world_xy = .35*(target-env.raw[:2])/np.linalg.norm(target-env.raw[:2])
        else:
            desired_world_xy = 1.5*waypoints[0, :2].astype(np.float64)
        status = {**status, 'velocity_teacher_contract': VELOCITY_TEACHER}
        speed = np.linalg.norm(desired_world_xy)
        desired_world_xy *= min(1., .55/max(speed, 1e-9))
        desired_heading_xy = world_to_heading(desired_world_xy, env.raw[9])
        yaw_goal = np.arctan2(desired_world_xy[1], desired_world_xy[0]) if speed > .04 else env.raw[9]
        yaw_rate = np.clip(1.5*wrapped(yaw_goal-env.raw[9]), -.8, .8)
        return normalized_velocity_action(np.r_[desired_heading_xy, yaw_rate]), status

    def _corner_escape(self, original_status):
        """Connect a conservative box-corner rejection to the unchanged route.

        Never reduce the 0.4 m physical margin. Only rectangular-inflation corner
        false positives qualify: the origin and entire connector must retain
        exact 0.4 m Euclidean distance to every obstacle's enclosing AABB.
        This geometry stays privileged and appears only in label provenance.
        """
        scene, origin, clearance = self.env.scene, self.env.raw[:2], .4
        xmin, xmax, ymin, ymax = scene.bounds
        def connector_clear(target):
            return (xmin+clearance < target[0] < xmax-clearance
                    and ymin+clearance < target[1] < ymax-clearance
                    and all(segment_aabb_clearance(origin, target, o) >= clearance
                            for o in scene.obstacles))
        if not connector_clear(origin):
            raise ValueError(f'Invalid velocity expert route: {original_status}')
        # Prefer short connectors pointing away from the nearest enclosing box.
        nearest = min(scene.obstacles, key=lambda o: segment_aabb_clearance(origin, origin, o), default=None)
        away = origin-np.array([nearest.x, nearest.y]) if nearest else np.array([1., 0.])
        directions = [np.array([np.cos(a), np.sin(a)]) for a in np.arange(32)*np.pi/16]
        directions.sort(key=lambda d: -float(d@away))
        for radius in (.05, .1, .2, .35, .5, .7, 1.):
            for direction in directions:
                target = origin+radius*direction
                if not segment_clear(target, target, scene, clearance) or not connector_clear(target):
                    continue
                _, destination_status = self.route.waypoints(np.r_[target, self.env.raw[2]])
                if destination_status['valid']:
                    return target, {**destination_status, 'reason': 'euclidean_corner_escape',
                                    'clearance_metric': 'exact-segment-to-obstacle-AABB-Euclidean',
                                    'escape_target_world_xy': target.tolist(),
                                    'rejected_route_reason': original_status['reason']}
        raise ValueError(f'No verified corner escape: {original_status}')


def perturb_velocity_env(env, kind, *, semantics=LEGACY_DISTURBANCE_CONTRACT):
    """Deterministic safe-pose disturbance; preserve yaw target and PID/GRU state.

    The actor owns its GRU, so this helper never touches it. Training collection
    retains its legacy expert-route guard by default. The separately versioned
    evaluation mode checks actual physical contact, without asking whether the
    privileged teacher can route from the learner's pose. Both modes apply only
    the registered perturbation; neither searches for or teleports to a safe pose.
    """
    aliases = {'low_altitude': 'low-altitude', 'drift': 'lateral-velocity',
               'overshoot': 'heading-overshoot'}
    kind = aliases.get(kind, kind)
    if kind not in DISTURBANCES:
        raise ValueError('Unknown velocity disturbance')
    if semantics not in (LEGACY_DISTURBANCE_CONTRACT, EVALUATION_DISTURBANCE_CONTRACT):
        raise ValueError('Unknown disturbance semantics')
    env._check_ready()
    if semantics == LEGACY_DISTURBANCE_CONTRACT:
        _, status = RecoveryTeacher(env.scene, clearance=.4).waypoints(env.raw[:3])
        if not status['valid']:
            raise ValueError(f'Unsafe disturbance origin: {status}')
    else:
        env.p.performCollisionDetection(physicsClientId=env.client)
        if env.p.getContactPoints(bodyA=int(env.aviary.DRONE_IDS[0]), physicsClientId=env.client):
            raise ValueError('Disturbance origin physically collides; state unchanged')
    old = env.raw.copy()
    position, rpy = old[:3].copy(), old[7:10].copy()
    velocity, angular = old[10:13].copy(), old[13:16].copy()
    if kind == 'low-altitude':
        position[2], velocity[2] = .65, -.15
    elif kind == 'lateral-velocity':
        velocity[:2] += heading_to_world([0., .5], rpy[2])
    else:
        rpy[2] = wrapped(rpy[2]+.6)
    p, body = env.p, int(env.aviary.DRONE_IDS[0])

    def restore(pos, quat, vel, ang):
        p.resetBasePositionAndOrientation(body, pos.tolist(), quat.tolist(), physicsClientId=env.client)
        p.resetBaseVelocity(body, linearVelocity=vel.tolist(), angularVelocity=ang.tolist(), physicsClientId=env.client)
        env.aviary._updateAndStoreKinematicInformation()
        env.raw = np.asarray(env.aviary._getDroneStateVector(0), dtype=np.float64)
        p.performCollisionDetection(physicsClientId=env.client)

    restore(position, np.asarray(p.getQuaternionFromEuler(rpy.tolist())), velocity, angular)
    if p.getContactPoints(bodyA=body, physicsClientId=env.client):
        restore(old[:3], old[3:7], old[10:13], old[13:16])
        env._camera()
        raise ValueError('Disturbance candidate physically collides; original pose restored')
    env._camera()
    return env._observation()
