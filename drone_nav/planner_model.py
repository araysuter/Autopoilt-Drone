"""Single-frame MobileNet waypoint planner for simulator-only navigation.

This contract is deliberately separate from the temporal velocity policy.
Only ``pretrained=True`` may fetch ImageNet weights; checkpoint restoration
must construct the model with the default ``pretrained=False``.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


MODEL_CONTRACT = "mobilenetv3large224-state13-world-waypoints3-v1"
IMAGE_SIZE = 224
STATE_DIM = 13
WAYPOINT_COUNT = 3
PRETRAINED_WEIGHTS = "MobileNet_V3_Large_Weights.IMAGENET1K_V2"


class MobileNetWaypointPlanner(nn.Module):
    """Map RGB uint8 [B,224,224,3] and raw state [B,13] to [B,3,3].

    State follows the existing physical-state order: world goal displacement
    xyz, world velocity xyz, roll/pitch/yaw, angular velocity xyz, altitude.
    Each output is a world-coordinate displacement from the *current* drone
    position, in metres. Each x/y coordinate is bounded to +/-2 m and z to
    +/-0.5 m. Outputs are neither velocity commands nor real-flight controls.

    Spatial 2x2 pooling retains coarse image location. For MobileNet's 7x7
    feature output, fixed 4/3 pooling exactly matches adaptive average pooling
    to 2x2 and supports the Studio MPS backend.
    """

    def __init__(self, *, pretrained: bool = False, fine_tune_blocks: int = 3) -> None:
        super().__init__()
        if not isinstance(pretrained, bool):
            raise ValueError("pretrained must be an explicit bool")
        weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_large(weights=weights).features
        if not isinstance(fine_tune_blocks, int) or isinstance(fine_tune_blocks, bool) or not 1 <= fine_tune_blocks <= len(self.backbone):
            raise ValueError("fine_tune_blocks must select at least one valid backbone block")
        self.fine_tune_blocks = fine_tune_blocks
        self.initialized_from = PRETRAINED_WEIGHTS if pretrained else None
        self.pool = nn.AvgPool2d(kernel_size=4, stride=3)
        self.head = nn.Sequential(nn.Linear(960 * 2 * 2 + STATE_DIM, 512), nn.ReLU(), nn.Linear(512, WAYPOINT_COUNT * 3))
        self.register_buffer("image_mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        self.register_buffer("state_scale", torch.tensor([4, 4, 2, .8, .8, .5, torch.pi, torch.pi, torch.pi, 4, 4, 4, 2]))
        self.register_buffer("waypoint_scale", torch.tensor([2., 2., .5]).reshape(1, 1, 3))
        self.phase = "head"
        self.configure_phase(0)

    def train(self, mode: bool = True) -> MobileNetWaypointPlanner:
        super().train(mode)
        # Running ImageNet statistics stay fixed, including in unfrozen blocks.
        # This avoids small-batch drift and makes individual replays consistent.
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def configure_phase(self, epoch: int, warmup_epochs: int = 20) -> str:
        """Freeze the backbone for epochs [0,warmup_epochs), then its last N blocks.

        Call before building optimizer groups (or include all parameters in the
        optimizer from the start). This method never recreates model parameters.
        """
        if epoch < 0 or warmup_epochs < 0:
            raise ValueError("epoch and warmup_epochs must be nonnegative")
        self.phase = "head" if epoch < warmup_epochs else "finetune"
        self.backbone.requires_grad_(False)
        if self.phase == "finetune":
            for block in list(self.backbone.children())[-self.fine_tune_blocks:]:
                block.requires_grad_(True)
        self.head.requires_grad_(True)
        self.train(self.training)
        return self.phase

    def forward(self, images: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError("images must have shape [B,224,224,3]")
        if images.dtype != torch.uint8:
            raise ValueError("images must be uint8")
        if state.shape != (images.shape[0], STATE_DIM):
            raise ValueError("state must have shape [B,13]")
        # NHWC->NCHW permute alone keeps channels-last strides through float().
        # Studio MPS convolution backward needs contiguous NCHW in finetuning.
        pixels = images.permute(0, 3, 1, 2).contiguous().float() / 255.0
        pixels = (pixels - self.image_mean) / self.image_std
        spatial = self.pool(self.backbone(pixels)).flatten(1)
        features = torch.cat((spatial, state.float() / self.state_scale), dim=1)
        return torch.tanh(self.head(features).reshape(-1, WAYPOINT_COUNT, 3)) * self.waypoint_scale

    def parameter_metadata(self) -> dict[str, Any]:
        """Return exact architecture/provenance and current trainable counts."""
        def count(module: nn.Module, *, trainable: bool = False) -> int:
            return sum(p.numel() for p in module.parameters() if not trainable or p.requires_grad)
        return {
            "model_contract": MODEL_CONTRACT,
            "architecture": "torchvision.mobilenet_v3_large.features + spatial2x2 + state13 + mlp512",
            "initialized_from": self.initialized_from,
            "total_parameters": count(self),
            "backbone_parameters": count(self.backbone),
            "head_parameters": count(self.head),
            "trainable_parameters": count(self, trainable=True),
            "trainable_backbone_parameters": count(self.backbone, trainable=True),
            "phase": self.phase,
            "fine_tune_blocks": self.fine_tune_blocks,
            "batch_norm_running_stats": "frozen",
            "image_shape": [IMAGE_SIZE, IMAGE_SIZE, 3],
            "state_dim": STATE_DIM,
            "waypoint_shape": [WAYPOINT_COUNT, 3],
            "waypoint_frame": "world_relative_to_current_position",
            "waypoint_axis_limits_m": [2., 2., .5],
        }


def load_planner_state(model: MobileNetWaypointPlanner, checkpoint: Mapping[str, Any]) -> None:
    """Restore only this explicit contract, with strict tensor names and shapes.

    No legacy inference, pretrained download, or device fallback is performed.
    Training phase and optimizer state remain the trainer's responsibility.
    """
    if checkpoint.get("model_contract") != MODEL_CONTRACT:
        raise ValueError(f"Incompatible planner model contract: {checkpoint.get('model_contract')!r}")
    if "model" not in checkpoint:
        raise ValueError("Planner checkpoint is missing model state")
    model.load_state_dict(checkpoint["model"], strict=True)
