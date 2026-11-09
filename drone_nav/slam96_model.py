"""Separate RGB224/remembered map96 contract; legacy map32 weights stay intact."""
import torch
from torch import nn
from .slam_model import SlamVelocityPolicy as _Map32Policy, STATE_ORDER

MODEL_CONTRACT = 'slam224-map3x96-gru512-localstate13-bodyxyyaw20hz-v1'
CONTRACT = MODEL_CONTRACT
MAP_SHAPE = (3, 96, 96)


class SlamVelocityPolicy(_Map32Policy):
    """Same visual/state/action interface, with a spatial 24 m remembered raster.

    Three strided convolutions leave a 12x12 spatial grid. Flattening before the
    learned projection preserves position; there is no global average pooling.
    This architecture requires fresh training under its own checkpoint contract.
    """
    def __init__(self, *, pretrained=False, backbone=None):
        super().__init__(pretrained=pretrained, backbone=backbone)
        self.map_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(64 * 12 * 12, 64), nn.LayerNorm(64), nn.SiLU(),
        )
        self.train()

    def encode_map(self, maps):
        if maps.ndim != 4 or tuple(maps.shape[1:]) != MAP_SHAPE or not maps.is_floating_point():
            raise ValueError('Expected floating local maps[B,3,96,96]')
        return self.map_encoder(maps.float())

    def sequence(self, images, states, maps, hidden=None):
        if (images.ndim != 5 or tuple(images.shape[2:]) != (224,224,3)
                or images.dtype != torch.uint8 or images.shape[1] < 1):
            raise ValueError('Expected nonempty uint8 RGB[B,T,224,224,3]')
        batch, steps = images.shape[:2]
        if states.shape != (batch, steps, 13):
            raise ValueError('Expected estimated local state[B,T,13]')
        if maps.shape != (batch, steps, *MAP_SHAPE) or not maps.is_floating_point():
            raise ValueError('Expected floating local maps[B,T,3,96,96]')
        if hidden is None:
            hidden = self.initial_state(batch)
        visual = self.encode(images.reshape(-1,224,224,3)).reshape(batch,steps,512)
        mapped = self.encode_map(maps.reshape(-1,*MAP_SHAPE)).reshape(batch,steps,64)
        outputs = []
        for index in range(steps):
            action, hidden = self.forward_encoded(visual[:,index], states[:,index], mapped[:,index], hidden)
            outputs.append(action)
        return torch.stack(outputs, dim=1), hidden

    def metadata(self):
        return {**super().metadata(), 'model_contract': MODEL_CONTRACT,
            'map_shape': list(MAP_SHAPE), 'map_spatial_grid': [64,12,12],
            'map_axes': 'robot[48,48]; forward decreases row; left decreases column',
            'map_resolution_m': .25, 'map_extent_m': 24.,
            'map_projection': 'flattened 12x12 spatial grid to 64; egocentric position retained'}
