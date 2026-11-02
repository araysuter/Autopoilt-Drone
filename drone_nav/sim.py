"""Small privileged-teacher visual navigation benchmark using real PyBullet dynamics.

Physics and motor control come from gym-pybullet-drones CtrlAviary/DSLPIDControl.
The policy receives no obstacle coordinates: state is relative goal xyz, world
velocity xyz, Euler roll/pitch/yaw, world angular velocity xyz, and altitude.
Actions are world vx/vy/vz (m/s) and yaw Euler rate (rad/s), not motor commands.
This is a static toy benchmark, not a hardware flight controller.
"""
from __future__ import annotations

from collections import deque
from io import BytesIO
import numpy as np

STATE_DIM = 13
FRAME_COUNT = 4
IMAGE_SIZE = 96
ACTION_LIMITS = np.array([0.8, 0.8, 0.5, 1.0], dtype=np.float32)


class VisualDroneEnv:
    """20 Hz navigation commands above a 240 Hz conventional PID stabilizer.

    reset returns an observation dictionary; step uses Gymnasium's five-value
    result. Frame timestamps use simulation seconds, aligned with state. Reset
    repeats the first image four times at t=0 (no invented prehistory). Rendering
    is a rigidly mounted forward RGB camera with a JPEG encode/decode roundtrip.
    """

    def __init__(self, gui: bool = False, max_steps: int = 400,
                 jpeg_quality: int = 75, initial_position_jitter: float = 0.,
                 initial_yaw_jitter: float = 0.):
        if max_steps < 1 or not 1 <= jpeg_quality <= 95:
            raise ValueError("max_steps must be positive; JPEG quality must be 1..95")
        try:
            import pybullet as p
            from PIL import Image
            from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
            from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
            from gym_pybullet_drones.utils.enums import DroneModel, Physics
        except ImportError as exc:
            raise ImportError("Install the simulator extras (gym-pybullet-drones, pybullet, Pillow).") from exc
        if not 0 <= initial_position_jitter <= .3 or not 0 <= initial_yaw_jitter <= .3:
            raise ValueError("Initial jitter must be between 0 and .3")
        self.initial_position_jitter = initial_position_jitter
        self.initial_yaw_jitter = initial_yaw_jitter
        self.p, self.Image = p, Image
        self.max_steps, self.jpeg_quality = max_steps, jpeg_quality
        self.dt, self.substeps = 1 / 240, 12
        self.goal = np.array([4., 0., 1.])
        self.aviary = CtrlAviary(drone_model=DroneModel.CF2X, num_drones=1,
            initial_xyzs=np.array([[0., 0., 1.]]), physics=Physics.PYB,
            pyb_freq=240, ctrl_freq=240, gui=gui, record=False,
            obstacles=False, user_debug_gui=False)
        self.controller = DSLPIDControl(drone_model=DroneModel.CF2X)
        self.client = self.aviary.getPyBulletClient()
        self.frames, self.frame_times = deque(maxlen=4), deque(maxlen=4)
        self._ready = False

    def reset(self, seed: int | None = None) -> dict:
        rng = np.random.default_rng(seed)
        offset = (rng.uniform(-self.initial_position_jitter, self.initial_position_jitter, 3)
                  if self.initial_position_jitter else np.zeros(3))
        offset[2] = np.clip(offset[2], -.1, .1)
        self.aviary.INIT_XYZS = np.array([[0., 0., 1.]]) + offset
        yaw = (rng.uniform(-self.initial_yaw_jitter, self.initial_yaw_jitter)
               if self.initial_yaw_jitter else 0.)
        self.aviary.INIT_RPYS = np.array([[0., 0., yaw]])
        raw, _ = self.aviary.reset(seed=seed)
        self.raw = np.asarray(raw[0], dtype=np.float64)
        self.controller.reset()
        self.steps = 0
        self._ticks = 0
        self._yaw_target = float(yaw)
        self._done = False
        self._ready = True
        # A broad wall crosses the direct route. Its side is hidden from state.
        self.obstacle_side = int(rng.choice([-1, 1]))
        self.obstacle_y = self.obstacle_side * float(rng.uniform(.8, 1.0))
        self.obstacle_ids = [self._box([2., self.obstacle_y, 1.5], [.18, 2. - abs(self.obstacle_y), 1.5], [.85, .16, .08, 1.])]
        # Fixed arena edges prevent unbounded detours while leaving either route open.
        for y in (-2., 2.):
            self.obstacle_ids.append(self._box([2., y, 1.5], [3., .08, 1.5], [.35, .4, .48, 1.]))
        self._box([4., 0., .025], [.25, .25, .025], [.1, .85, .15, 1.], collision=False)
        self.frames.clear()
        self.frame_times.clear()
        first = self._camera()
        for _ in range(FRAME_COUNT):
            self.frames.append(first.copy())
            self.frame_times.append(0.)
        return self._observation()

    def _box(self, center, half_extents, color, collision=True):
        p = self.p
        shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents,
                                      physicsClientId=self.client) if collision else -1
        visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents,
                                    rgbaColor=color, physicsClientId=self.client)
        return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape,
            baseVisualShapeIndex=visual, basePosition=center, physicsClientId=self.client)

    def _camera(self):
        p = self.p
        rot = np.asarray(p.getMatrixFromQuaternion(self.raw[3:7])).reshape(3, 3)
        eye = self.raw[:3] + rot @ np.array([.06, 0., .025])
        view = p.computeViewMatrix(eye, eye + rot[:, 0], rot[:, 2])
        projection = p.computeProjectionMatrixFOV(90, 1., .03, 15.)
        rgba = p.getCameraImage(IMAGE_SIZE, IMAGE_SIZE, viewMatrix=view,
            projectionMatrix=projection, renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.client)[2]
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(IMAGE_SIZE, IMAGE_SIZE, 4)[..., :3]
        buffer = BytesIO()
        self.Image.fromarray(rgb).save(buffer, format="JPEG", quality=self.jpeg_quality)
        buffer.seek(0)
        with self.Image.open(buffer) as decoded:
            return np.array(decoded.convert("RGB"), dtype=np.uint8)

    def _observation(self):
        state = np.concatenate((self.goal - self.raw[:3], self.raw[10:13],
                                self.raw[7:10], self.raw[13:16], self.raw[2:3]))
        return {"frames": np.stack(self.frames), "state": state.astype(np.float32),
                "timestamp": self._ticks * self.dt,
                "frame_times": np.array(self.frame_times, dtype=np.float64)}

    def teacher_action(self) -> np.ndarray:
        """Privileged geometric teacher; obstacle positions never enter observations."""
        self._check_ready()
        # Stateless recovery labels also apply to learner-visited states. Never
        # depend on whether an earlier waypoint happened to be visited exactly.
        x, y, _ = self.raw[:3]
        bypass_y = -self.obstacle_side * .85
        if x >= 2.6:
            target = self.goal
        elif x < 1.25:
            target = np.array([1.45, bypass_y, 1.])
        elif -self.obstacle_side * y < .65:
            target = np.array([min(x, 1.3), bypass_y, 1.])
        else:
            target = np.array([2.8, bypass_y, 1.])
        velocity = 1.3 * (target - self.raw[:3])
        speed = np.linalg.norm(velocity)
        if speed > .65:
            velocity *= .65 / speed
        # Keep the forward camera aimed down the arena, so wall side stays visible.
        yaw_rate = np.clip(-1.5 * self.raw[9], -1., 1.)
        return np.clip(np.r_[velocity, yaw_rate], -ACTION_LIMITS, ACTION_LIMITS).astype(np.float32)

    def _check_ready(self):
        if not self._ready or self._done:
            raise RuntimeError("Call reset before stepping or requesting a teacher action.")

    def step(self, action):
        self._check_ready()
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError("action must contain four finite values")
        action = np.clip(action, -ACTION_LIMITS, ACTION_LIMITS)
        previous_distance = np.linalg.norm(self.goal - self.raw[:3])
        collision = False
        for _ in range(self.substeps):
            self._yaw_target += action[3] * self.dt
            # Integrate yaw into an attitude target: rate input alone is only a
            # derivative feed-forward in DSLPID, not a yaw-rate tracking interface.
            self._yaw_target = (self._yaw_target + np.pi) % (2 * np.pi) - np.pi
            rpm, _, _ = self.controller.computeControl(self.dt,
                cur_pos=self.raw[:3], cur_quat=self.raw[3:7],
                cur_vel=self.raw[10:13], cur_ang_vel=self.raw[13:16],
                target_pos=self.raw[:3], target_vel=action[:3],
                target_rpy=np.array([0., 0., self._yaw_target]),
                target_rpy_rates=np.array([0., 0., action[3]]))
            raw, _, _, _, _ = self.aviary.step(rpm.reshape(1, 4))
            self.raw = np.asarray(raw[0], dtype=np.float64)
            self._ticks += 1
            contacts = self.p.getContactPoints(bodyA=int(self.aviary.DRONE_IDS[0]),
                                              physicsClientId=self.client)
            if contacts:
                collision = True
                break
        self.steps += 1
        self.frames.append(self._camera())
        self.frame_times.append(self._ticks * self.dt)
        distance = float(np.linalg.norm(self.goal - self.raw[:3]))
        success = distance < .22
        altitude_violation = bool(self.raw[2] < .5 or self.raw[2] > 1.5)
        out_of_bounds = bool(altitude_violation or
                             abs(self.raw[1]) > 2.1 or self.raw[0] < -.75 or self.raw[0] > 5.)
        terminated = bool(collision or success or out_of_bounds)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        self._done = terminated or truncated
        reward = float(previous_distance - distance - .002 + 5 * success - 5 * collision - 3 * out_of_bounds)
        info = {"success": bool(success), "collision": collision,
                "out_of_bounds": out_of_bounds, "altitude_violation": altitude_violation, "distance": distance,
                "steps": self.steps, "simulation_time": self._ticks * self.dt}
        return self._observation(), reward, terminated, truncated, info

    def close(self):
        if self._ready is not None:
            self.aviary.close()
            self._ready = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


DroneNavEnv = VisualDroneEnv
