"""Simulator RGB224 and Stella VSLAM raster policy, warm-started from Recovery96."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .recovery96_model import MODEL_CONTRACT as PARENT_CONTRACT, RecoveryPolicy
from .visual_slam import MAP_CHANNELS, MAP_CONTRACT, MAP_SHAPE

MODEL_CONTRACT = 'stella-rgb224-map3x224-gru512-imu13-bodyxyyaw20hz-v1'
MODEL_CONTRACTS = {96: 'stella-rgb224-map3x96-gru512-imu13-bodyxyyaw20hz-v1', 224: MODEL_CONTRACT}
MAP_PREPROCESSING = {96: 'nonoverlapping binary presence pooling over native extent', 224: 'native raster'}
_BIN_STARTS_96 = np.arange(96) * 224 // 96
STATE_SCALE = (4., 4., 2., 9.81, 9.81, 9.81, 3.14159, 3.14159, 3.14159, 4., 4., 4., 2.)
STATE_ORDER = ('launch_goal_x_m', 'launch_goal_y_m', 'launch_goal_z_m',
               'specific_force_body_x_m_s2', 'specific_force_body_y_m_s2',
               'specific_force_body_z_m_s2', 'estimated_roll_rad', 'estimated_pitch_rad',
               'masked_yaw', 'gyro_body_x_rad_s', 'gyro_body_y_rad_s', 'gyro_body_z_rad_s',
               'masked_altitude')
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

    def __init__(self, *, map_size=224, pretrained=False, backbone=None):
        if map_size not in MODEL_CONTRACTS:
            raise ValueError('Policy map size must be 96 or 224')
        super().__init__(pretrained=pretrained, backbone=backbone)
        self.map_size = map_size
        self.map_shape = (3, map_size, map_size)
        self.state_scale.copy_(self.state_scale.new_tensor(STATE_SCALE))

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

    def sequence(self, images, states, maps, hidden=None):
        if images.ndim != 5 or images.shape[1] < 1:
            raise ValueError('Expected nonempty RGB[B,T,224,224,3]')
        batch, steps = images.shape[:2]
        if states.shape != (batch, steps, 13) or maps.shape != (batch, steps, *self.map_shape):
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
        return {**metadata, 'model_contract': MODEL_CONTRACTS[self.map_size], 'map_shape': list(self.map_shape),
                'native_map_shape': list(MAP_SHAPE), 'map_preprocessing': MAP_PREPROCESSING[self.map_size],
                'map_dtype': 'uint8 binary 0/1', 'map_normalization': 'cast to float32',
                'map_projection': ('native 12x12 learned features' if self.map_size == 96
                                   else 'learned 28x28 features resampled to 12x12 before projection'),
                'map_channels': list(MAP_CHANNELS), 'map_contract': MAP_CONTRACT,
                'state_order': list(STATE_ORDER), 'state_scale': list(STATE_SCALE),
                'state_frame': 'fixed launch-frame mission command and body IMU; masked yaw and altitude',
                'map_source': 'Stella VSLAM monocular egocentric nonmetric raster',
                'sensor_profile': 'simulated RGB through Stella VSLAM',
                'warmstart_contract': PARENT_CONTRACT}


def load_warmstart(model, saved):
    if (saved.get('metadata', {}).get('model_contract') != PARENT_CONTRACT
            or saved.get('trained') is not True or saved.get('epoch') != 5):
        raise ValueError('Selected completed Recovery96 epoch-five checkpoint required')
    incoming = saved.get('model', {})
    expected = model.state_dict()
    if incoming.keys() != expected.keys():
        raise ValueError('Selected parent model tensor keys differ')
    for name, target in expected.items():
        value = incoming[name]
        if (not isinstance(value, torch.Tensor) or value.shape != target.shape
                or value.dtype != target.dtype or not torch.isfinite(value).all()):
            raise ValueError(f'Parent tensor differs: {name}')
    model.load_state_dict({**incoming, "state_scale": model.state_scale.new_tensor(STATE_SCALE)}, strict=True)
