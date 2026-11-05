"""20 Hz simulator attitude policy with persistent per-drone GRU512 state."""
from __future__ import annotations

import math
import torch
from torch import nn

from .attitude_contract import CONTRACT as MODEL_CONTRACT, ACTION_SCALE, ACTION_BIAS
BACKBONE = 'levit_256.fb_dist_in1k'


class LevitControlPolicy(nn.Module):
    """Images uint8[B,224,224,3], physical state13, normalized previous action4.

    Returns normalized roll/pitch/yaw-rate/thrust and the next persistent state.
    Callers own one hidden state per drone and reset it at episode boundaries.
    Pretrained downloads occur only with explicit pretrained=True on the Studio.
    """
    def __init__(self, *, hover_fraction: float, pretrained: bool = False,
                 backbone: nn.Module | None = None):
        super().__init__()
        if not math.isfinite(hover_fraction) or not 0 < hover_fraction < 1:
            raise ValueError('hover_fraction must be the simulator calibrated thrust fraction')
        if backbone is None:
            import timm
            backbone = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=0)
        self.backbone = backbone
        self.visual = nn.Sequential(nn.Linear(2048, 512), nn.LayerNorm(512), nn.SiLU())
        self.telemetry = nn.Sequential(nn.Linear(17, 64), nn.LayerNorm(64), nn.SiLU())
        self.memory = nn.GRUCell(576, 512)
        self.control = nn.Sequential(nn.Linear(512, 128), nn.SiLU(), nn.Linear(128, 4))
        self.register_buffer('image_mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('image_std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.register_buffer('state_scale', torch.tensor([4,4,2,.8,.8,.5,math.pi,math.pi,math.pi,4,4,4,2.]))
        self.register_buffer('action_scale', torch.tensor(ACTION_SCALE.copy()))
        self.register_buffer('action_bias', torch.tensor(ACTION_BIAS.copy()))
        self.register_buffer('hover_action', torch.tensor([0., 0., 0., 2 * hover_fraction - 1]))
        # Small learned residual around level flight and calibrated hover.
        # Nonzero weights allow gradients to reach memory on the first update.
        nn.init.normal_(self.control[-1].weight, mean=0., std=1e-4)
        with torch.no_grad():
            self.control[-1].bias.copy_(torch.atanh(self.hover_action))
        self.configure_backbone(trainable=False)

    def configure_backbone(self, *, trainable: bool):
        self.backbone.requires_grad_(trainable)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        # Batch statistics must not couple independent drones or padded frames.
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def initial_state(self, batch_size: int):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        return self.hover_action.new_zeros(batch_size, 512)

    def encode(self, images):
        if images.dtype != torch.uint8 or images.ndim != 4 or tuple(images.shape[1:]) != (224,224,3):
            raise ValueError('Expected uint8 RGB[B,224,224,3]')
        pixels = images.permute(0,3,1,2).contiguous().float() / 255.
        features = self.backbone.forward_features((pixels - self.image_mean) / self.image_std)
        # timm's token variant produces a 4x4 spatial grid of 512-wide tokens.
        if features.ndim == 3 and tuple(features.shape[1:]) == (16,512):
            features = features.transpose(1,2).reshape(-1,512,4,4)
        if features.ndim != 4 or tuple(features.shape[1:]) != (512,4,4):
            raise ValueError('LeViT feature contract requires 512 channels on a 4x4 grid')
        return self.visual(torch.nn.functional.avg_pool2d(features,2).flatten(1))

    def forward_encoded(self, visual, state, previous_action, hidden):
        batch = visual.shape[0]
        if (visual.shape != (batch,512) or state.shape != (batch,13)
                or previous_action.shape != (batch,4) or hidden.shape != (batch,512)):
            raise ValueError('Expected visual512/state13/previous_action4/hidden512 with matching batch')
        telemetry = self.telemetry(torch.cat((state.float() / self.state_scale, previous_action.float()),dim=-1))
        next_hidden = self.memory(torch.cat((visual,telemetry),dim=-1),hidden)
        return torch.tanh(self.control(next_hidden)), next_hidden

    def forward(self, images, state, previous_action, hidden):
        return self.forward_encoded(self.encode(images),state,previous_action,hidden)

    def physical_commands(self, normalized_action):
        return normalized_action * self.action_scale + self.action_bias

    def sequence(self, images, states, previous_actions, *, hidden=None, reset=None, valid=None):
        """Causal sequence training. Padded steps preserve hidden state.

        Hidden is never detached internally. Training can explicitly detach at
        chunk boundaries for truncated backpropagation while carrying memory.
        """
        if images.ndim != 5:
            raise ValueError('Expected images[B,T,224,224,3]')
        batch, steps = images.shape[:2]
        if steps < 1 or states.shape != (batch,steps,13) or previous_actions.shape != (batch,steps,4):
            raise ValueError('Sequence inputs must share B,T dimensions')
        if hidden is None:
            hidden = self.initial_state(batch)
        if valid is None:
            valid = torch.ones(batch,steps,dtype=torch.bool,device=images.device)
        if reset is None:
            reset = torch.zeros_like(valid)
        if valid.shape != (batch,steps) or reset.shape != valid.shape or valid.dtype != torch.bool or reset.dtype != torch.bool:
            raise ValueError('valid/reset must be boolean[B,T]')
        visual = self.encode(images.reshape(-1,224,224,3)).reshape(batch,steps,512)
        outputs = []
        for index in range(steps):
            active = valid[:,index,None]
            hidden = torch.where((reset[:,index,None] & active), torch.zeros_like(hidden), hidden)
            action, candidate = self.forward_encoded(visual[:,index],states[:,index],previous_actions[:,index],hidden)
            hidden = torch.where(active,candidate,hidden)
            outputs.append(torch.where(active,action,torch.zeros_like(action)))
        return torch.stack(outputs,dim=1),hidden

    def metadata(self):
        return {'model_contract':MODEL_CONTRACT,'backbone':BACKBONE,'image_size':224,
                'policy_hz':20,'hidden_dim':512,'state_dim':13,'previous_action_dim':4,
                'memory':'persistent GRU state, reset per episode',
                'action_order':['roll_rad','pitch_rad','yaw_rate_rad_s','collective_thrust_fraction'],
                'action_scale':self.action_scale.tolist(),'action_bias':self.action_bias.tolist(),
                'hover_action':self.hover_action.tolist(),
                'parameters':sum(p.numel() for p in self.parameters()),'simulator_only':True}
