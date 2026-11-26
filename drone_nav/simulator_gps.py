"""Ideal simulator GPS and heading observation, sampled at exposure before control."""
from hashlib import sha256
from pathlib import Path

import numpy as np

DATA_CONTRACT = 'catalog-stella-goalhold-sim-gps-v5'
MODEL_CONTRACTS = {
    size: f'stella-rgb224-map3x{size}-gru512-sim-gps-flu-speed-range-v5'
    for size in (96, 224)
}
FIELDS = ('goal_forward_m', 'goal_left_m', 'goal_up_m', 'horizontal_ground_speed_m_s', 'goal_range_m')
SLOTS = (0, 1, 2, 8, 12)


def gps_features(position, yaw, velocity, goal):
    """Project a local Cartesian mission target onto current horizontal heading axes."""
    position, yaw, velocity, goal = (np.asarray(v, dtype=np.float64) for v in
                                    (position, yaw, velocity, goal))
    if (position.shape != (*yaw.shape, 3) or velocity.shape != position.shape or goal.shape != (3,)
            or not all(np.isfinite(a).all() for a in (position, yaw, velocity, goal))):
        raise ValueError('Expected synchronized finite position, heading, velocity and one target')
    dx, dy, dz = np.moveaxis(goal - position, -1, 0)
    c, s = np.cos(yaw), np.sin(yaw)
    result = np.stack((c*dx + s*dy, -s*dx + c*dy, dz, np.hypot(velocity[..., 0], velocity[..., 1]),
                       np.hypot(np.hypot(dx, dy), dz)), axis=-1)
    return result.astype(np.float32)


def policy_state(imu, features):
    state = np.array(imu, dtype=np.float32, copy=True)
    if state.shape[-1:] != (13,) or features.shape != (*state.shape[:-1], len(SLOTS)):
        raise ValueError('Simulator GPS and IMU time dimensions differ')
    state[..., SLOTS] = features
    return state


def identity():
    return {'contract': DATA_CONTRACT, 'source': 'ideal simulator position, heading and horizontal speed at exposure',
            'fields': list(FIELDS), 'rate_hz': 20, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
