"""Simulator-only RGB/local-map policy under an independent GPS-free contract."""
from __future__ import annotations

import torch
from torch import nn

from .velocity_model import VelocityPolicy

MODEL_CONTRACT = 'slam224-map3x32-gru512-localstate13-bodyxyyaw20hz-v1'
CONTRACT = MODEL_CONTRACT
MAP_SHAPE = (3, 32, 32)
STATE_ORDER = (
    'estimated_body_goal_x_m', 'estimated_body_goal_y_m', 'estimated_body_goal_z_m',
    'estimated_body_vx_m_s', 'estimated_body_vy_m_s', 'estimated_body_vz_m_s',
    'roll_rad', 'pitch_rad', 'local_yaw_rad',
    'angular_velocity_x_rad_s', 'angular_velocity_y_rad_s', 'angular_velocity_z_rad_s',
    'altitude_m',
)


class SlamVelocityPolicy(VelocityPolicy):
    """RGB224 + estimated local state13 + map3x32x32 -> bounded body action3.

    The caller supplies the local map and estimated state. This module neither
    constructs SLAM observations nor consumes global position or an obstacle map.
    A conventional controller separately holds one-metre altitude. Memory is
    carried across ordered observations and reset by the caller only per flight.
    For matched map ablations, supply zeros to the same model initialized with
    the same seed; no map-mode branch changes the architecture or parameters.
    Only the original pretrained visual backbone may be copied at initialization;
    visual projection, map/state encoders, memory, and action head remain fresh.
    """

    def __init__(self, *, pretrained=False, backbone=None):
        super().__init__(pretrained=pretrained, backbone=backbone)
        self.map_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64), nn.LayerNorm(64), nn.SiLU(),
        )
        self.memory = nn.GRUCell(640, 512)
        # The inherited train() keeps all visual weights trainable while holding
        # backbone BatchNorm statistics fixed and clearing eval attention caches.
        self.train()

    def encode_map(self, maps):
        if (maps.ndim != 4 or tuple(maps.shape[1:]) != MAP_SHAPE
                or not maps.is_floating_point()):
            raise ValueError('Expected floating local maps[B,3,32,32]')
        return self.map_encoder(maps.float())

    def forward_encoded(self, visual, states, map_features, hidden):
        batch = visual.shape[0]
        if (visual.shape != (batch, 512) or states.shape != (batch, 13)
                or map_features.shape != (batch, 64) or hidden.shape != (batch, 512)):
            raise ValueError('Expected visual512/localstate13/map64/hidden512 with matching batch')
        telemetry = self.telemetry(states.float() / self.state_scale)
        hidden = self.memory(torch.cat((visual, telemetry, map_features), dim=-1), hidden)
        return torch.tanh(self.control(hidden)), hidden

    def forward(self, images, states, maps, hidden):
        return self.forward_encoded(self.encode(images), states, self.encode_map(maps), hidden)

    def sequence(self, images, states, maps, hidden=None):
        """Causal flight sequence; no internal state resets or graph detaches."""
        if (images.ndim != 5 or tuple(images.shape[2:]) != (224, 224, 3)
                or images.dtype != torch.uint8 or images.shape[1] < 1):
            raise ValueError('Expected nonempty uint8 RGB[B,T,224,224,3]')
        batch, steps = images.shape[:2]
        if states.shape != (batch, steps, 13):
            raise ValueError('Expected estimated local state[B,T,13]')
        if maps.shape != (batch, steps, *MAP_SHAPE) or not maps.is_floating_point():
            raise ValueError('Expected floating local maps[B,T,3,32,32]')
        if hidden is None:
            hidden = self.initial_state(batch)
        visual = self.encode(images.reshape(-1, 224, 224, 3)).reshape(batch, steps, 512)
        mapped = self.encode_map(maps.reshape(-1, *MAP_SHAPE)).reshape(batch, steps, 64)
        outputs = []
        for index in range(steps):
            action, hidden = self.forward_encoded(visual[:, index], states[:, index], mapped[:, index], hidden)
            outputs.append(action)
        return torch.stack(outputs, dim=1), hidden

    def metadata(self):
        return {
            **super().metadata(),
            'model_contract': MODEL_CONTRACT,
            'state_order': list(STATE_ORDER),
            'state_frame': 'estimated body-relative goal/velocity; locally referenced yaw',
            'gps_input': False,
            'map_shape': list(MAP_SHAPE),
            'map_features': 64,
            'map_spatial_grid': [64, 4, 4],
            'map_projection': 'flattened spatial grid to 64; egocentric position retained',
            'map_channels': ['occupied', 'observed_free', 'visited'],
            'map_axes': 'robot[16,16]; forward decreases row; left decreases column',
            'map_dtype': 'floating',
            'map_normalization': 'caller supplied; model does not clip or normalize maps',
            'map_source': 'externally estimated local SLAM map; no privileged obstacle inputs',
            'memory_input_dim': 640,
            'ablation': 'same architecture/initialization; caller supplies visible or zero maps',
        }
