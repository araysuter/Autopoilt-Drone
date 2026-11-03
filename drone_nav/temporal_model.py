"""Bounded causal memory over a frozen simulator waypoint planner.

Only cached image features and the existing physical state enter the temporal
head. There are no invented previous-command fields or persistent hidden state.
The legacy planner and its checkpoint contract remain separate and unchanged.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
from typing import Any

import torch
from torch import nn


MODEL_CONTRACT = "mobilenetv3large224-state13-context16-gru256-waypoints3-v1"
PARENT_MODEL_CONTRACT = "mobilenetv3large224-state13-world-waypoints3-v1"
CONTEXT_LENGTH = 16
OBSERVATION_HZ = 10
FEATURE_DIM = 3840
STATE_DIM = 13
HIDDEN_DIM = 256
IMAGE_SIZE = 224
WAYPOINT_COUNT = 3


def encoder_sha256(parent: nn.Module) -> str:
    """Hash all encoder tensors, normalization, and fixed pooling semantics."""
    digest = hashlib.sha256()
    pool = parent.pool
    digest.update(json.dumps({
        "architecture": "mobilenet_v3_large.features+spatial2x2",
        "pool_class": type(pool).__name__,
        "kernel_size": pool.kernel_size,
        "stride": pool.stride,
        "padding": pool.padding,
        "ceil_mode": pool.ceil_mode,
        "count_include_pad": pool.count_include_pad,
        "divisor_override": pool.divisor_override,
    }, sort_keys=True).encode())
    tensors = dict(parent.backbone.state_dict())
    tensors["image_mean"] = parent.image_mean
    tensors["image_std"] = parent.image_std
    for name, tensor in sorted(tensors.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class TemporalWaypointPlanner(nn.Module):
    """Frozen parent plus a GRU residual over up to 16 observations at 10 Hz.

    Prefixes are left aligned and padding is on the right. Every call starts
    hidden state at zero; even streaming inference recomputes the bounded
    window, so no information older than 16 observations can persist. GRUCell
    is explicitly unrolled rather than relying on a fused recurrent backend.
    """

    def __init__(self, parent: nn.Module | None = None) -> None:
        super().__init__()
        if parent is None:
            # Lazy import permits lightweight tests with no torchvision and
            # checkpoint construction never fetches pretrained weights.
            from .planner_model import MobileNetWaypointPlanner
            parent = MobileNetWaypointPlanner(pretrained=False)
        self.parent = deepcopy(parent)
        self.parent_checkpoint_sha256: str | None = None
        self.parent_loaded = False
        self.projection = nn.Sequential(nn.Linear(FEATURE_DIM + STATE_DIM, HIDDEN_DIM), nn.ReLU())
        self.cell = nn.GRUCell(HIDDEN_DIM, HIDDEN_DIM)
        self.residual = nn.Linear(HIDDEN_DIM, WAYPOINT_COUNT * 3)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self._freeze_parent()
        self._encoder_sha256 = encoder_sha256(self.parent)

    def _freeze_parent(self) -> None:
        self.parent.requires_grad_(False)
        self.parent.eval()

    def train(self, mode: bool = True) -> TemporalWaypointPlanner:
        super().train(mode)
        self._freeze_parent()
        return self

    def load_parent(self, checkpoint: Mapping[str, Any], *, checkpoint_sha256: str | None = None) -> None:
        """Strictly restore the legacy parent, freezing its head and all BN."""
        if checkpoint.get("model_contract") != PARENT_MODEL_CONTRACT:
            raise ValueError(f"Incompatible parent model contract: {checkpoint.get('model_contract')!r}")
        if "model" not in checkpoint:
            raise ValueError("Parent checkpoint is missing model state")
        if checkpoint_sha256 is not None and (
            len(checkpoint_sha256) != 64 or any(c not in "0123456789abcdef" for c in checkpoint_sha256)
        ):
            raise ValueError("checkpoint_sha256 must be a lowercase SHA256 hex digest")
        self.parent.load_state_dict(checkpoint["model"], strict=True)
        self._freeze_parent()
        self.parent_checkpoint_sha256 = checkpoint_sha256
        self.parent_loaded = True
        self._encoder_sha256 = encoder_sha256(self.parent)

    @torch.no_grad()
    def encode_frames(self, images: torch.Tensor) -> torch.Tensor:
        """Encode uint8 NHWC frames once, without retaining image gradients."""
        if images.ndim != 4 or tuple(images.shape[1:]) != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError("images must have shape [B,224,224,3]")
        if images.dtype != torch.uint8:
            raise ValueError("images must be uint8")
        self._freeze_parent()
        pixels = images.permute(0, 3, 1, 2).contiguous().float() / 255.0
        pixels = (pixels - self.parent.image_mean) / self.parent.image_std
        features = self.parent.pool(self.parent.backbone(pixels)).flatten(1)
        if features.shape != (images.shape[0], FEATURE_DIM):
            raise ValueError("parent encoder must produce 3840 spatial features")
        return features.detach()

    def forward_features(self, features: torch.Tensor, states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Predict current world-relative waypoints from right-padded prefixes.

        features: float [B,T,3840], states: float [B,T,13], lengths: integer
        [B] with 1 <= length <= T <= 16. Only the endpoint target is predicted.
        Parent outputs receive a residual in pre-tanh coordinates, retaining
        the existing +/-[2,2,.5] metre bounds. Zero initialization reproduces
        the parent's current-frame prediction exactly.
        """
        if features.ndim != 3 or features.shape[2] != FEATURE_DIM or not 1 <= features.shape[1] <= CONTEXT_LENGTH:
            raise ValueError("features must have shape [B,T,3840] with 1 <= T <= 16")
        batch, steps, _ = features.shape
        if batch < 1 or states.shape != (batch, steps, STATE_DIM):
            raise ValueError("states must have shape [B,T,13] with B >= 1")
        if lengths.shape != (batch,) or lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("lengths must be integer [B]")
        if features.device != states.device:
            raise ValueError("features and states must be on the same device")
        lengths = lengths.to(device=features.device, dtype=torch.long)
        if bool(((lengths < 1) | (lengths > steps)).any()):
            raise ValueError("lengths must satisfy 1 <= length <= T")
        valid = torch.arange(steps, device=features.device).unsqueeze(0) < lengths.unsqueeze(1)
        # Sanitizing before the projection prevents even NaN/Inf padding from
        # contaminating outputs or parameter gradients through masked branches.
        clean_features = torch.where(valid.unsqueeze(-1), features.detach().float(), 0.0)
        clean_states = torch.where(valid.unsqueeze(-1), states.float(), 0.0)
        inputs = torch.cat((clean_features, clean_states / self.parent.state_scale), dim=-1)
        projected = self.projection(inputs)
        hidden = projected.new_zeros((batch, HIDDEN_DIM))
        for step in range(steps):
            candidate = self.cell(projected[:, step], hidden)
            hidden = torch.where(valid[:, step, None], candidate, hidden)
        rows = torch.arange(batch, device=features.device)
        with torch.no_grad():
            logits = self.parent.head(inputs[rows, lengths - 1]).reshape(batch, WAYPOINT_COUNT, 3)
        residual = self.residual(hidden).reshape(batch, WAYPOINT_COUNT, 3)
        return torch.tanh(logits + residual) * self.parent.waypoint_scale

    def forward(self, features: torch.Tensor, states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.forward_features(features, states, lengths)

    def parameter_metadata(self) -> dict[str, Any]:
        count = lambda module: sum(p.numel() for p in module.parameters())
        return {
            "model_contract": MODEL_CONTRACT,
            "parent_model_contract": PARENT_MODEL_CONTRACT,
            "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
            "parent_loaded": self.parent_loaded,
            "encoder_sha256": self._encoder_sha256,
            "architecture": "frozen_mobilenet_spatial2x2+state13+projection256+unrolled_grucell256+parent_logit_residual",
            "total_parameters": count(self),
            "parent_parameters": count(self.parent),
            "temporal_parameters": count(self.projection) + count(self.cell) + count(self.residual),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "trainable_parent_parameters": sum(p.numel() for p in self.parent.parameters() if p.requires_grad),
            "context_length": CONTEXT_LENGTH,
            "observation_hz": OBSERVATION_HZ,
            "maximum_context_span_seconds": (CONTEXT_LENGTH - 1) / OBSERVATION_HZ,
            "feature_dim": FEATURE_DIM,
            "state_dim": STATE_DIM,
            "hidden_dim": HIDDEN_DIM,
            "padding": "left_aligned_prefix_right_padding",
            "hidden_state": "zero_at_every_window_no_cross_flight_state",
            "previous_commands": "unavailable_not_used",
            "image_shape": [IMAGE_SIZE, IMAGE_SIZE, 3],
            "waypoint_shape": [WAYPOINT_COUNT, 3],
            "waypoint_frame": "world_relative_to_current_position",
            "waypoint_axis_limits_m": [2., 2., .5],
            "batch_norm_running_stats": "frozen",
        }


def load_temporal_state(model: TemporalWaypointPlanner, checkpoint: Mapping[str, Any]) -> None:
    """Restore a distinct temporal checkpoint, rejecting legacy contracts."""
    if checkpoint.get("model_contract") != MODEL_CONTRACT:
        raise ValueError(f"Incompatible temporal model contract: {checkpoint.get('model_contract')!r}")
    if "model" not in checkpoint:
        raise ValueError("Temporal checkpoint is missing model state")
    model.load_state_dict(checkpoint["model"], strict=True)
    model._freeze_parent()
    model._encoder_sha256 = encoder_sha256(model.parent)
    metadata = checkpoint.get("model_metadata", {})
    expected_hash = metadata.get("encoder_sha256")
    if expected_hash is not None and expected_hash != model._encoder_sha256:
        raise ValueError("Temporal checkpoint encoder hash does not match its tensors")
    model.parent_checkpoint_sha256 = metadata.get("parent_checkpoint_sha256")
    model.parent_loaded = bool(metadata.get("parent_loaded", True))


class TemporalPlannerSession:
    """Flight-local deque: encode each new frame once and recompute its window.

    Call reset at every simulator episode boundary. Stored feature/state tensors
    are cloned so callers cannot mutate historical observations afterward.
    """

    def __init__(self, model: TemporalWaypointPlanner) -> None:
        self.model = model
        self.features: deque[torch.Tensor] = deque(maxlen=CONTEXT_LENGTH)
        self.states: deque[torch.Tensor] = deque(maxlen=CONTEXT_LENGTH)

    def reset(self) -> None:
        self.features.clear()
        self.states.clear()

    @torch.inference_mode()
    def predict(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3) or image.dtype != torch.uint8:
            raise ValueError("image must be uint8 [224,224,3]")
        if state.shape != (STATE_DIM,):
            raise ValueError("state must have shape [13]")
        device = next(self.model.parameters()).device
        feature = self.model.encode_frames(image.unsqueeze(0).to(device))[0]
        self.features.append(feature.detach().clone())
        self.states.append(state.detach().to(device=device, dtype=torch.float32).clone())
        features = torch.stack(tuple(self.features)).unsqueeze(0)
        states = torch.stack(tuple(self.states)).unsqueeze(0)
        lengths = torch.tensor([len(self.features)], dtype=torch.long, device=device)
        return self.model.forward_features(features, states, lengths)[0]
