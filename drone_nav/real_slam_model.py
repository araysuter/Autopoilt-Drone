"""Simulator RGB224 and Stella VSLAM raster policy, warm-started from Recovery96."""
from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np
import torch
from torch.nn import functional as F

from .recovery96_model import MODEL_CONTRACT as PARENT_CONTRACT, RecoveryPolicy
from . import dense_stella, simulator_gps, simulator_goal_history, simulator_goal_velocity
from .visual_slam import MAP_CHANNELS, MAP_CONTRACT, MAP_SHAPE

MODEL_CONTRACT = 'stella-rgb224-map3x224-gru512-imu13-bodyxyyaw20hz-v1'
MODEL_CONTRACTS = {96: 'stella-rgb224-map3x96-gru512-imu13-bodyxyyaw20hz-v1', 224: MODEL_CONTRACT}
LIVE_GOAL_MODEL_CONTRACTS = {
    size: f'stella-rgb224-map3x{size}-gru512-imu13-livegoal-bodyxyyaw20hz-v3'
    for size in MODEL_CONTRACTS
}
GROUND_MODEL_CONTRACTS = {
    size: f'stella-rgb224-map3x{size}-gru512-imu13-groundgoal-bodyxyyaw20hz-v4'
    for size in MODEL_CONTRACTS
}
MAP_PREPROCESSING = {96: 'nonoverlapping binary presence pooling over native extent', 224: 'native raster'}
_BIN_STARTS_96 = np.arange(96) * 224 // 96
STATE_SCALE = (4., 4., 2., 9.81, 9.81, 9.81, 3.14159, 3.14159, 3.14159, 4., 4., 4., 2.)
STATE_ORDER = ('launch_goal_x_m', 'launch_goal_y_m', 'launch_goal_z_m',
               'specific_force_body_x_m_s2', 'specific_force_body_y_m_s2',
               'specific_force_body_z_m_s2', 'estimated_roll_rad', 'estimated_pitch_rad',
               'masked_yaw', 'gyro_body_x_rad_s', 'gyro_body_y_rad_s', 'gyro_body_z_rad_s',
               'masked_altitude')
GOAL_STATE_ORDER = ('remaining_forward_m', 'remaining_left_m', 'remaining_up_m',
                    *STATE_ORDER[3:8], 'goal_estimate_valid', *STATE_ORDER[9:12], 'remaining_distance_m')
GOAL_STATE_SCALE = (*STATE_SCALE[:8], 1., *STATE_SCALE[9:12], 4.)
PARENT_SHA256 = 'b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac'


def policy_raster(native, map_size):
    """Keep the full native extent and all occupied source pixels in each channel."""
    if native.shape[-3:] != MAP_SHAPE or native.dtype != np.uint8:
        raise ValueError('Expected native uint8 Stella raster[...,3,224,224]')
    if map_size == 224:
        return native
    if map_size != 96:
        raise ValueError('Policy map size must be 96 or 224')
    rows = np.maximum.reduceat(native, _BIN_STARTS_96, axis=-2)
    return np.maximum.reduceat(rows, _BIN_STARTS_96, axis=-1)



class RealSlamPolicy(RecoveryPolicy):
    """Preserve every learned tensor while resampling the larger encoded map grid."""

    def __init__(self, *, map_size=224, pretrained=False, backbone=None, live_goal=False, ground_goal=False, gps_goal=False, goal_velocity=False, goal_history=False, dense_maps=False):
        if map_size not in MODEL_CONTRACTS:
            raise ValueError('Policy map size must be 96 or 224')
        super().__init__(pretrained=pretrained, backbone=backbone)
        gps_goal = gps_goal or goal_velocity
        if dense_maps and (not goal_velocity or map_size != 96):
            raise ValueError('Dense Stella inputs require the signed-velocity map96 policy')
        self.dense_maps = dense_maps
        if goal_history and not goal_velocity:
            raise ValueError('Goal history requires signed goal velocity')
        self.goal_history = goal_history
        self.goal_velocity = goal_velocity
        self.state_dim = 15 if goal_velocity else 13
        if goal_history:
            self.state_dim = 19
            self.history_projection = torch.nn.Linear(4, 13, bias=False)
            torch.nn.init.zeros_(self.history_projection.weight)
        if goal_velocity:
            self.velocity_projection = torch.nn.Linear(2, 13, bias=False)
            torch.nn.init.zeros_(self.velocity_projection.weight)
        if gps_goal and (live_goal or ground_goal):
            raise ValueError("Select one goal sensor contract")
        self.gps_goal = gps_goal
        self.ground_goal = ground_goal
        self.live_goal = live_goal or ground_goal
        self.map_size = map_size
        self.map_shape = (3, map_size, map_size)
        self.state_scale.copy_(self.state_scale.new_tensor(GOAL_STATE_SCALE if self.live_goal or self.gps_goal else STATE_SCALE))

    def encode_map(self, maps):
        if maps.ndim != 4 or tuple(maps.shape[1:]) != self.map_shape:
            raise ValueError(f'Expected SLAM maps[B,{self.map_shape}]')
        if maps.dtype != torch.uint8:
            raise ValueError('Expected uint8 SLAM raster')
        maps = maps.float()
        if self.map_size == 96:
            return self.map_encoder(maps)
        for layer in self.map_encoder[:6]:
            maps = layer(maps)
        maps = F.interpolate(maps, size=(12, 12), mode='bilinear', align_corners=False)
        for layer in self.map_encoder[6:]:
            maps = layer(maps)
        return maps

    def forward_encoded(self, visual, states, map_features, hidden):
        if self.goal_velocity:
            if states.shape != (visual.shape[0], self.state_dim):
                raise ValueError(f'Expected {self.state_dim} simulator policy inputs per frame')
            base = states[:, :13] + self.velocity_projection(states[:, 13:15].float())
            if self.goal_history:
                base = base + self.history_projection(states[:, 15:].float())
            states = base
        return super().forward_encoded(visual, states, map_features, hidden)

    def sequence(self, images, states, maps, hidden=None):
        if images.ndim != 5 or images.shape[1] < 1:
            raise ValueError('Expected nonempty RGB[B,T,224,224,3]')
        batch, steps = images.shape[:2]
        if states.shape != (batch, steps, self.state_dim) or maps.shape != (batch, steps, *self.map_shape):
            raise ValueError('RGB, state and raster must share B,T dimensions')
        if hidden is None:
            hidden = self.initial_state(batch)
        visual = self.encode(images.flatten(0, 1)).reshape(batch, steps, 512)
        mapped = self.encode_map(maps.flatten(0, 1)).reshape(batch, steps, 64)
        actions = []
        for step in range(steps):
            action, hidden = self.forward_encoded(visual[:, step], states[:, step], mapped[:, step], hidden)
            actions.append(action)
        return torch.stack(actions, dim=1), hidden

    def metadata(self):
        metadata = super().metadata()
        for old_key in ('ablation', 'map_resolution_m', 'map_extent_m', 'map_axes'):
            metadata.pop(old_key, None)
        contracts = LIVE_GOAL_MODEL_CONTRACTS if self.live_goal else MODEL_CONTRACTS
        if self.ground_goal:
            contracts = GROUND_MODEL_CONTRACTS
            metadata['goal_validity_definition'] = 'coarse registration available; no terminal accuracy bound'
            metadata['goal_source'] = 'metric Stella registered to level-floor optical odometry with source-tagged fallback'
        order = GOAL_STATE_ORDER if self.live_goal else STATE_ORDER
        frame = ('estimated remaining target in current heading axes, metric validity and body IMU'
                 if self.live_goal else 'fixed launch-frame mission command and body IMU; masked yaw and altitude')
        if self.gps_goal:
            contracts = simulator_gps.MODEL_CONTRACTS
            order = (*simulator_gps.FIELDS[:3], *STATE_ORDER[3:8], simulator_gps.FIELDS[3],
                     *STATE_ORDER[9:12], simulator_gps.FIELDS[4])
            frame = 'ideal local simulator position and heading, relative goal, horizontal ground speed, body IMU'
            metadata['goal_source'] = simulator_gps.DATA_CONTRACT
        scales = GOAL_STATE_SCALE if self.live_goal or self.gps_goal else STATE_SCALE
        if self.goal_velocity:
            contracts = simulator_goal_velocity.MODEL_CONTRACTS
            order = (*order, *simulator_goal_velocity.FIELDS)
            metadata.update(gps_input=True, goal_source=simulator_goal_velocity.DATA_CONTRACT)
            scales = (*scales, 1., 1.)
            frame += ', signed horizontal goal-closing and lateral velocity at exposure'
        if self.goal_history:
            contracts = simulator_goal_history.MODEL_CONTRACTS
            order = (*order, *simulator_goal_history.FIELDS)
            scales = (*scales, 1., 1., 1., 1.)
            metadata['goal_source'] = simulator_goal_history.DATA_CONTRACT
            frame += ', causal five-control backward differences'
        if self.dense_maps:
            contracts = {96: dense_stella.HISTORY_MODEL_CONTRACT if self.goal_history else dense_stella.MODEL_CONTRACT}
            metadata['mapper_config'] = dict(dense_stella.DENSE_CONFIG)
        return {**metadata, 'state_dim': self.state_dim, 'model_contract': contracts[self.map_size], 'map_shape': list(self.map_shape),
                'native_map_shape': list(MAP_SHAPE), 'map_preprocessing': MAP_PREPROCESSING[self.map_size],
                'map_dtype': 'uint8 binary 0/1', 'map_normalization': 'cast to float32',
                'map_projection': ('native 12x12 learned features' if self.map_size == 96
                                   else 'learned 28x28 features resampled to 12x12 before projection'),
                'map_channels': list(MAP_CHANNELS), 'map_contract': MAP_CONTRACT,
                'state_order': list(order),
                'state_scale': list(scales),
                'state_frame': frame,
                'map_source': 'Stella VSLAM monocular egocentric nonmetric raster',
                'sensor_profile': ('simulator GPS, heading, IMU and RGB through Stella VSLAM'
                                   if self.goal_velocity else 'simulated RGB through Stella VSLAM'),
                'warmstart_contract': PARENT_CONTRACT}


def load_warmstart(model, saved):
    if (saved.get('metadata', {}).get('model_contract') != PARENT_CONTRACT
            or saved.get('trained') is not True or saved.get('epoch') != 5):
        raise ValueError('Selected completed Recovery96 epoch-five checkpoint required')
    incoming = saved.get('model', {})
    expected = model.state_dict()
    if model.goal_velocity:
        incoming = dict(incoming)
        if 'velocity_projection.weight' in incoming:
            raise ValueError('Unexpected velocity projection in Recovery96 checkpoint')
        incoming['velocity_projection.weight'] = torch.zeros_like(model.velocity_projection.weight)
    if model.goal_history:
        if 'history_projection.weight' in incoming:
            raise ValueError('Unexpected history projection in Recovery96 checkpoint')
        incoming['history_projection.weight'] = torch.zeros_like(model.history_projection.weight)
    if incoming.keys() != expected.keys():
        raise ValueError('Selected parent model tensor keys differ')
    for name, target in expected.items():
        value = incoming[name]
        if (not isinstance(value, torch.Tensor) or value.shape != target.shape
                or value.dtype != target.dtype or not torch.isfinite(value).all()):
            raise ValueError(f'Parent tensor differs: {name}')
    model.load_state_dict({**incoming, "state_scale": model.state_scale.detach().clone()}, strict=True)


def policy_from_identity(identity):
    size = identity['map_size']
    contract = identity['model_contract']
    dense = dense_stella.verify_profile(identity)
    velocity_contract = dense or (size in MODEL_CONTRACTS and contract == simulator_goal_velocity.MODEL_CONTRACTS[size])
    history_contract = (contract == dense_stella.HISTORY_MODEL_CONTRACT or
                        (size in MODEL_CONTRACTS and contract == simulator_goal_history.MODEL_CONTRACTS[size]))
    if history_contract and identity.get('goal_history_sensor') != simulator_goal_history.identity():
        raise ValueError('Simulator goal history checkpoint sensor identity differs')
    velocity_contract = velocity_contract or history_contract
    if velocity_contract and identity.get('goal_velocity_sensor') != simulator_goal_velocity.identity():
        raise ValueError('Simulator goal velocity checkpoint sensor identity differs')
    if velocity_contract or (size in MODEL_CONTRACTS and contract == simulator_gps.MODEL_CONTRACTS[size]):
        if identity.get('goal_sensor') != simulator_gps.identity():
            raise ValueError('Simulator GPS checkpoint sensor identity differs')
        return RealSlamPolicy(map_size=size, gps_goal=True, goal_velocity=velocity_contract, goal_history=history_contract, dense_maps=dense)
    if size not in MODEL_CONTRACTS or contract not in (
            MODEL_CONTRACTS[size], LIVE_GOAL_MODEL_CONTRACTS[size], GROUND_MODEL_CONTRACTS[size]):
        raise ValueError('Checkpoint model contract and map size differ')
    ground_goal = contract == GROUND_MODEL_CONTRACTS[size]
    live_goal = ground_goal or contract == LIVE_GOAL_MODEL_CONTRACTS[size]
    if live_goal and identity.get('goal_estimator') != estimator_identity(ground_goal):
        raise ValueError('Checkpoint goal estimator differs from runtime')
    return RealSlamPolicy(map_size=size, live_goal=live_goal, ground_goal=ground_goal)


def estimator_identity(ground_goal=False):
    from .goal_estimator import CONTRACT, library_sha256

    crate = Path(__file__).resolve().parents[1] / 'native' / 'goal_estimator'
    rust_files = sorted(p.relative_to(crate).as_posix() for p in (crate / 'src').rglob('*.rs'))
    sources = {name: hashlib.sha256((crate / name).read_bytes()).hexdigest()
               for name in ('Cargo.toml', 'Cargo.lock', *rust_files)}
    package = Path(__file__).resolve().parent
    sources['goal_estimator.py'] = hashlib.sha256((package / 'goal_estimator.py').read_bytes()).hexdigest()
    identity = dict(contract=CONTRACT, library_sha256=library_sha256(), source_sha256=sources)
    if ground_goal:
        import cv2
        from .goal_estimator import GROUND_CALIBRATION, GROUND_CONTRACT

        sources['ground_odometry.py'] = hashlib.sha256((package / 'ground_odometry.py').read_bytes()).hexdigest()
        identity.update(contract=GROUND_CONTRACT, calibration=GROUND_CALIBRATION,
                        opencv_version=cv2.__version__)
    return identity
