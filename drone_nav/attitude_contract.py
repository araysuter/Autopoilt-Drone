"""Independent simulator-only 20 Hz direct attitude policy contract."""
import numpy as np
CONTRACT = 'levit224-gru512-state13-prevaction4-attitude20hz-v1'
DATASET_CONTRACT = 'levit-attitude-dataset-v1'
CONTROL_HZ, PHYSICS_HZ, IMAGE_SIZE = 20, 240, 224
ACTION_SCALE = np.array([.35, .35, 1., .5], dtype=np.float32)
ACTION_BIAS = np.array([0., 0., 0., .5], dtype=np.float32)
ACTION_NAMES = ('roll_rad', 'pitch_rad', 'yaw_rate_rad_s', 'collective_thrust_fraction')


def physical_action(normalized):
    value = np.asarray(normalized, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError('Action must contain four finite normalized values')
    return (np.clip(value, -1., 1.) * ACTION_SCALE + ACTION_BIAS).astype(np.float32)


def normalized_action(physical):
    value = np.asarray(physical, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all():
        raise ValueError('Action must contain four finite physical values')
    return np.clip((value-ACTION_BIAS)/ACTION_SCALE, -1., 1.).astype(np.float32)


def contract_metadata():
    return {'contract': CONTRACT, 'dataset_contract': DATASET_CONTRACT,
        'control_hz': CONTROL_HZ, 'physics_hz': PHYSICS_HZ, 'image_size': IMAGE_SIZE,
        'image_layout': 'HWC', 'state_dim': 13, 'previous_action_dim': 4,
        'state_fields': ['goal_relative_world_xyz_m', 'world_velocity_xyz_m_s',
                         'euler_roll_pitch_yaw_rad', 'world_angular_velocity_xyz_rad_s', 'altitude_m'],
        'action_names': list(ACTION_NAMES), 'action_scale': ACTION_SCALE.tolist(),
        'action_bias': ACTION_BIAS.tolist(), 'normalized_bounds': [-1., 1.],
        'collective_definition': 'total_requested_body_z_thrust_N / (4*KF*MAX_RPM**2)',
        'previous_action_reset': 'physical [0,0,0,hover_fraction] maps to normalized [0,0,0,2*hover_fraction-1]; no previous transition',
        'simulator_only': True}
