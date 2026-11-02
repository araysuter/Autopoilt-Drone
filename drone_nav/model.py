"""Small temporal image/state policy for simulated navigation imitation."""
from __future__ import annotations

import torch
from torch import nn


MODEL_CONTRACT = "cnn96x4-state13-world-velocity-yaw-v1"


class NavigationPolicy(nn.Module):
    """Predict world vx/vy/vz and yaw rate from four RGB frames and state.

    Frames are uint8 NHWTC-style [B, 4, 96, 96, 3]; state is a raw
    [B, 13] physical state vector, normalized with fixed scales. Outputs use dataset action units.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("state_scale", torch.tensor([4, 4, 2, .8, .8, .5, torch.pi, torch.pi, torch.pi, 4, 4, 4, 2]))
        self.register_buffer("action_scale", torch.tensor([.8, .8, .5, 1.0]))
        self.encoder = nn.Sequential(
            nn.Conv2d(12, 24, 5, stride=3), nn.ReLU(),
            nn.Conv2d(24, 48, 3, stride=2), nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=2), nn.ReLU(),
            # Conv output is exactly7x7. Adaptive7->2 averages windows
            # [0:4] and [3:7]; fixed pooling is equivalent and MPS-compatible.
            nn.AvgPool2d(kernel_size=4, stride=3), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(256 + 13, 128), nn.ReLU(), nn.Linear(128, 4))

    def forward(self, frames: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if frames.ndim != 5 or tuple(frames.shape[1:]) != (4, 96, 96, 3):
            raise ValueError("frames must have shape [B,4,96,96,3]")
        if frames.dtype != torch.uint8:
            raise ValueError("frames must be uint8")
        if state.shape != (frames.shape[0], 13):
            raise ValueError("state must have shape [B,13]")
        pixels = frames.permute(0, 1, 4, 2, 3).reshape(-1, 12, 96, 96).float() / 255.0
        features = torch.cat((self.encoder(pixels), state.float() / self.state_scale), dim=1)
        return torch.tanh(self.head(features)) * self.action_scale


def load_policy_state(model: NavigationPolicy, checkpoint: dict) -> None:
    """Check explicit contracts; legacy checkpoints use equivalent7->2 pooling."""
    contract = checkpoint.get("model_contract")
    if contract is not None and contract != MODEL_CONTRACT:
        raise ValueError(f"Incompatible model contract: {contract}")
    if contract is None:
        import warnings
        warnings.warn("Legacy checkpoint: validating strict tensor shapes; fixed pooling is equivalent to original adaptive7->2 pooling.", UserWarning)
    model.load_state_dict(checkpoint["model"], strict=True)
