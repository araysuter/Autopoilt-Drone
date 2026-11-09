"""Simulator-only RGB/state recurrent body-velocity policy; independent contract."""
from __future__ import annotations

import math
import torch
from torch import nn

MODEL_CONTRACT = 'velocity224-gru512-state13-bodyxyyaw20hz-altitudehold-v1'
CONTRACT = MODEL_CONTRACT
BACKBONE = 'levit_256.fb_dist_in1k'
ACTION_SCALE = (.55, .55, .8)


class VelocityPolicy(nn.Module):
    """uint8 RGB224 + telemetry13 + GRU512 -> normalized body vx/vy/yaw rate.

    No previous action, privileged map, or altitude command enters this policy.
    The caller carries memory and zeros it only at the beginning of a flight.
    The conventional controller separately holds altitude at one metre.
    """
    def __init__(self, *, pretrained=False, backbone=None):
        super().__init__()
        if backbone is None:
            import timm
            backbone = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        self.backbone = backbone
        self.visual = nn.Sequential(nn.Linear(2048, 512), nn.LayerNorm(512), nn.SiLU())
        self.telemetry = nn.Sequential(nn.Linear(13, 64), nn.LayerNorm(64), nn.SiLU())
        self.memory = nn.GRUCell(576, 512)
        self.control = nn.Sequential(nn.Linear(512, 128), nn.SiLU(), nn.Linear(128, 3))
        self.register_buffer('image_mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.register_buffer('state_scale', torch.tensor([4,4,2,.8,.8,.5,math.pi,math.pi,math.pi,4,4,4,2.]))
        self.register_buffer('action_scale', torch.tensor(ACTION_SCALE))
        nn.init.normal_(self.control[-1].weight, mean=0., std=1e-4)
        nn.init.zeros_(self.control[-1].bias)
        self.backbone.requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Frozen running statistics avoid coupling frames/independent flights.
        # Affine parameters and every visual weight remain trainable.
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        # timm LeViT caches attention biases in eval mode. Drop cached tensors
        # after a mode transition so training never consumes detached weights.
        for module in self.backbone.modules():
            cache = getattr(module, 'attention_bias_cache', None)
            if isinstance(cache, dict):
                cache.clear()
        return self

    def initial_state(self, batch_size):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('Positive integer batch size required')
        return self.action_scale.new_zeros(batch_size, 512)

    def encode(self, images):
        if images.dtype != torch.uint8 or images.ndim != 4 or tuple(images.shape[1:]) != (224,224,3):
            raise ValueError('Expected uint8 RGB[B,224,224,3]')
        pixels = images.permute(0,3,1,2).contiguous().float() / 255.
        features = self.backbone.forward_features((pixels-self.image_mean) / self.image_std)
        if features.ndim == 3 and tuple(features.shape[1:]) == (16,512):
            features = features.transpose(1,2).reshape(-1,512,4,4)
        if features.ndim != 4 or tuple(features.shape[1:]) != (512,4,4):
            raise ValueError('LeViT requires spatial features [B,512,4,4]')
        return self.visual(torch.nn.functional.avg_pool2d(features,2).flatten(1))

    def forward_encoded(self, visual, state, hidden):
        batch = visual.shape[0]
        if visual.shape != (batch,512) or state.shape != (batch,13) or hidden.shape != (batch,512):
            raise ValueError('Expected visual512/state13/hidden512 with matching batch')
        telemetry = self.telemetry(state.float() / self.state_scale)
        hidden = self.memory(torch.cat((visual,telemetry),dim=-1),hidden)
        return torch.tanh(self.control(hidden)), hidden

    def forward(self, images, state, hidden):
        return self.forward_encoded(self.encode(images),state,hidden)

    def sequence(self, images, states, *, hidden=None):
        """Ordered flight sequence; no internal resets/detaches or feature cache."""
        if images.ndim != 5 or images.shape[1] < 1:
            raise ValueError('Expected nonempty RGB[B,T,224,224,3]')
        batch, steps = images.shape[:2]
        if states.shape != (batch,steps,13):
            raise ValueError('Expected telemetry[B,T,13]')
        if hidden is None:
            hidden = self.initial_state(batch)
        visual = self.encode(images.reshape(-1,224,224,3)).reshape(batch,steps,512)
        outputs = []
        for index in range(steps):
            action, hidden = self.forward_encoded(visual[:,index],states[:,index],hidden)
            outputs.append(action)
        return torch.stack(outputs,dim=1), hidden

    def physical_commands(self, normalized_action):
        if normalized_action.shape[-1] != 3:
            raise ValueError('Expected body vx/vy/yaw rate action3')
        return normalized_action * self.action_scale

    def metadata(self):
        return dict(model_contract=MODEL_CONTRACT, backbone=BACKBONE, image_size=224,
            policy_hz=20, hidden_dim=512, state_dim=13, previous_action_dim=0,
            action_order=['body_vx_m_s','body_vy_m_s','yaw_rate_rad_s'],
            action_scale=list(ACTION_SCALE), altitude_target_m=1., simulator_only=True,
            memory='persistent GRU512, reset only per flight',
            parameters=sum(p.numel() for p in self.parameters()))


LevitVelocityPolicy = VelocityPolicy
