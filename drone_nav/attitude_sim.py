"""224 RGB + state13, actual 20 Hz attitude commands over 240 Hz attitude PID.

No position/velocity controller runs inside step. The privileged expert alone
uses geometric routing and outer-loop acceleration; a learned policy replaces it.
Collective is desired body-z force fraction, not PWM, RPM, or battery voltage.
Motor mixer saturation is explicitly recorded and never relabels policy outputs.
"""
from __future__ import annotations
import numpy as np
from .planner_sim import PlannerEnv
from .scene_suite import DIVERSE_SUITE
from .recovery_teacher import RecoveryTeacher
from .attitude_contract import (CONTRACT, CONTROL_HZ, PHYSICS_HZ, physical_action,
                                normalized_action, contract_metadata)


def wrapped(value):
    return (value+np.pi) % (2*np.pi)-np.pi


class AttitudeEnv(PlannerEnv):
    def __init__(self, **kwargs):
        kwargs.setdefault('suite', DIVERSE_SUITE)
        kwargs.setdefault('max_steps', 1200)
        super().__init__(**kwargs)
        self.substeps = PHYSICS_HZ // CONTROL_HZ
        self.max_collective_n = float(4*self.aviary.KF*self.aviary.MAX_RPM**2)
        self.hover_fraction = float(self.aviary.GRAVITY/self.max_collective_n)
        self.previous_action = normalized_action([0., 0., 0., self.hover_fraction])
        self.integral_attitude = np.zeros(3)

    def reset(self, seed=None, family=None):
        self.previous_action = normalized_action([0., 0., 0., self.hover_fraction])
        self.integral_attitude = np.zeros(3)
        super().reset(seed, family)
        return self._observation()

    def _observation(self):
        value = super()._observation()
        value.pop('planner_due', None)
        value['previous_action'] = self.previous_action.copy()
        value['episode_start'] = self.steps == 0
        return value

    def settings(self):
        return {**contract_metadata(), 'scene_suite': self.suite, 'jpeg_quality': self.jpeg_quality,
                'max_collective_n': self.max_collective_n, 'hover_fraction': self.hover_fraction,
                'stabilizer': 'cf2x-dslpid-gains-rotation-error-body-rate-v1',
                'mass_kg': float(self.aviary.M), 'gravity_m_s2': float(self.aviary.G),
                'kf_n_rpm2': float(self.aviary.KF), 'max_motor_rpm': float(self.aviary.MAX_RPM)}

    def _attitude_rpm(self, command):
        # Same rotation-error, gains and mixer as DSLPID, with measured body
        # angular rate rather than Euler finite differences across yaw wrap.
        p, c = self.p, self.controller
        rotation = np.asarray(p.getMatrixFromQuaternion(self.raw[3:7])).reshape(3, 3)
        target_quat = p.getQuaternionFromEuler([command[0], command[1], self._yaw_target])
        target = np.asarray(p.getMatrixFromQuaternion(target_quat)).reshape(3, 3)
        error_matrix = target.T@rotation-rotation.T@target
        error = np.array([error_matrix[2, 1], error_matrix[0, 2], error_matrix[1, 0]])
        # Euler yaw-rate setpoint -> desired body angular velocity at target tilt.
        roll, pitch = command[:2]
        rates = command[2]*np.array([-np.sin(pitch), np.sin(roll)*np.cos(pitch), np.cos(roll)*np.cos(pitch)])
        rate_error = rates-rotation.T@self.raw[13:16]
        self.integral_attitude = np.clip(self.integral_attitude-error*self.dt, -1., 1.)
        torque = np.clip(-c.P_COEFF_TOR*error+c.D_COEFF_TOR*rate_error+
                         c.I_COEFF_TOR*self.integral_attitude, -3200, 3200)
        baseline_rpm = np.sqrt(command[3]*self.max_collective_n/(4*self.aviary.KF))
        pwm = (baseline_rpm-c.PWM2RPM_CONST)/c.PWM2RPM_SCALE+c.MIXER_MATRIX@torque
        # Zero collective explicitly cuts all motors; positive collective obeys
        # the established simulator motor operating envelope and its saturation.
        rpm = np.zeros(4) if command[3] == 0 else c.PWM2RPM_SCALE*np.clip(pwm, c.MIN_PWM, c.MAX_PWM)+c.PWM2RPM_CONST
        rpm = np.clip(rpm, 0., self.aviary.MAX_RPM)
        return rpm, bool(np.any((pwm < c.MIN_PWM) | (pwm > c.MAX_PWM)))

    def step(self, action):
        self._check_ready()
        command = physical_action(action)
        applied = normalized_action(command)
        before = np.linalg.norm(self.goal-self.raw[:3])
        collision, saturated, rpm_history = False, False, []
        start_tick = self._ticks
        for _ in range(self.substeps):
            self._yaw_target = wrapped(self._yaw_target+command[2]*self.dt)
            rpm, clipped = self._attitude_rpm(command)
            saturated |= clipped
            rpm_history.append(rpm.copy())
            raw, _, _, _, _ = self.aviary.step(rpm.reshape(1, 4))
            self.raw = np.asarray(raw[0], dtype=np.float64)
            self._ticks += 1
            if self.p.getContactPoints(bodyA=int(self.aviary.DRONE_IDS[0]), physicsClientId=self.client):
                collision = True
                break
        self.steps += 1
        self.previous_action = applied
        self._camera()
        distance = float(np.linalg.norm(self.goal-self.raw[:3]))
        success = distance < .22
        altitude = bool(self.raw[2] < .5 or self.raw[2] > 1.5)
        xmin, xmax, ymin, ymax = self.scene.bounds
        outside = bool(altitude or not (xmin < self.raw[0] < xmax and ymin < self.raw[1] < ymax))
        terminated = bool(collision or success or outside)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self._done = terminated or truncated
        info = {'success': bool(success), 'collision': collision, 'out_of_bounds': outside,
                'altitude_violation': altitude, 'distance': distance, 'steps': self.steps,
                'simulation_time': self._ticks*self.dt, 'physics_ticks': self._ticks-start_tick,
                'applied_action': applied.tolist(), 'physical_action': command.tolist(),
                'motor_rpm': np.asarray(rpm_history).tolist(), 'motor_saturated': saturated}
        return self._observation(), float(before-distance), terminated, truncated, info


class AttitudeExpert:
    """Geometry privileged 20 Hz expert; direct labels applied in same transition."""
    def __init__(self, env):
        self.env = env
        self.route = RecoveryTeacher(env.scene, clearance=.4)

    def action(self):
        env = self.env
        waypoints, status = self.route.waypoints(env.raw[:3])
        if not status['valid']:
            raise ValueError(f'Invalid expert route: {status}')
        # First safe lookahead avoids cutting corners. Velocity feedback damps
        # each direct-control transition; no 80 Hz latent waypoint tracker.
        offset = waypoints[0].astype(np.float64)
        desired_v = 1.5*offset
        speed = np.linalg.norm(desired_v[:2])
        desired_v[:2] *= min(1., .55/max(speed, 1e-9))
        accel = 2.5*(desired_v-env.raw[10:13])
        accel[:2] = np.clip(accel[:2], -1.5, 1.5)
        accel[2] = np.clip(5*(1.-env.raw[2])-3*env.raw[12], -3., 3.)
        force = env.aviary.M*(accel+np.array([0., 0., env.aviary.G]))
        yaw = env.raw[9]
        fx, fy = np.cos(yaw)*force[0]+np.sin(yaw)*force[1], -np.sin(yaw)*force[0]+np.cos(yaw)*force[1]
        roll = np.arctan2(-fy, np.sqrt(fx*fx+force[2]**2))
        pitch = np.arctan2(fx, force[2])
        yaw_goal = np.arctan2(desired_v[1], desired_v[0]) if speed > .04 else yaw
        yaw_rate = np.clip(1.5*wrapped(yaw_goal-yaw), -.8, .8)
        collective = np.linalg.norm(force)/env.max_collective_n
        return normalized_action([roll, pitch, yaw_rate, collective]), status
