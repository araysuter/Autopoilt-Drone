"""Action-conditioned, bounded simulator memory; legacy contracts are untouched.

Action9 is the mean4 and last4 *executed* world velocity/yaw commands from the
previous 0.1-second observation interval, followed by an availability bit.
Current-interval commands and expert labels must never enter these inputs.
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


PARENT_MODEL_CONTRACT = "mobilenetv3large224-state13-world-waypoints3-v1"
SUPPORTED_CONTEXT_LENGTHS = (64, 128)
DEFAULT_CONTEXT_LENGTH = 128
CONTEXT_LENGTH = DEFAULT_CONTEXT_LENGTH
OBSERVATION_HZ = 10
TRACKER_HZ = 80
FEATURE_DIM = 3840
STATE_DIM = 13
ACTION_DIM = 9
HIDDEN_DIM = 256
IMAGE_SIZE = 224
WAYPOINT_COUNT = 3
ACTION_SCALE = (.65, .65, .5, 1., .65, .65, .5, 1., 1.)


def model_contract(context_length: int) -> str:
    if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length not in SUPPORTED_CONTEXT_LENGTHS:
        raise ValueError("context_length must be explicitly 64 or 128")
    return f"mobilenetv3large224-state13-action9-context{context_length}-gru256-waypoints3-v1"


MODEL_CONTRACT = model_contract(DEFAULT_CONTEXT_LENGTH)
MODEL_CONTRACTS = tuple(model_contract(length) for length in SUPPORTED_CONTEXT_LENGTHS)


def context_length_from_contract(contract: str) -> int:
    for length in SUPPORTED_CONTEXT_LENGTHS:
        if contract == model_contract(length):
            return length
    raise ValueError(f"Incompatible action temporal model contract: {contract!r}")


def encoder_sha256(parent: nn.Module) -> str:
    """Independently fingerprint frozen encoder semantics and tensors.

    This intentionally does not import or modify the legacy temporal module;
    existing source-bound feature-cache identities remain unchanged.
    """
    digest = hashlib.sha256()
    pool = parent.pool
    digest.update(json.dumps({
        "architecture": "mobilenet_v3_large.features+spatial2x2",
        "pool_class": type(pool).__name__, "kernel_size": pool.kernel_size,
        "stride": pool.stride, "padding": pool.padding,
        "ceil_mode": pool.ceil_mode, "count_include_pad": pool.count_include_pad,
        "divisor_override": pool.divisor_override,
    }, sort_keys=True).encode())
    tensors = dict(parent.backbone.state_dict())
    tensors["image_mean"], tensors["image_std"] = parent.image_mean, parent.image_std
    for name, tensor in sorted(tensors.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def contract_metadata(context_length: int) -> dict[str, Any]:
    """Static semantics for evaluator validation and checkpoint inspection."""
    return {
        "model_contract": model_contract(context_length),
        "parent_model_contract": PARENT_MODEL_CONTRACT,
        "architecture": "frozen_mobilenet_spatial2x2+state13+previous_action9+projection256+unrolled_grucell256+parent_logit_residual",
        "context_length": context_length, "observation_hz": OBSERVATION_HZ,
        "maximum_context_span_seconds": (context_length - 1) / OBSERVATION_HZ,
        "feature_dim": FEATURE_DIM, "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM, "hidden_dim": HIDDEN_DIM,
        "action_fields": ["previous_interval_mean_vx", "previous_interval_mean_vy",
                          "previous_interval_mean_vz", "previous_interval_mean_yaw_rate",
                          "previous_interval_last_vx", "previous_interval_last_vy",
                          "previous_interval_last_vz", "previous_interval_last_yaw_rate",
                          "previous_interval_available"],
        "action_frame": "world_xyz_velocity_mps_yaw_rate_radps",
        "action_alignment": "observation_i_uses_executed_commands_i_minus_1_only",
        "action_interval_seconds": 1 / OBSERVATION_HZ,
        "action_substeps": TRACKER_HZ // OBSERVATION_HZ,
        "action_scale": list(ACTION_SCALE),
        "missing_actions": "all_zero_values_and_availability_zero",
        "padding": "left_aligned_prefix_right_padding",
        "hidden_state": "zero_at_every_window_no_cross_flight_state",
        "image_shape": [IMAGE_SIZE, IMAGE_SIZE, 3],
        "waypoint_shape": [WAYPOINT_COUNT, 3],
        "waypoint_frame": "world_relative_to_current_position",
        "waypoint_axis_limits_m": [2., 2., .5],
        "batch_norm_running_stats": "frozen",
    }


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class ActionTemporalWaypointPlanner(nn.Module):
    """Frozen original parent plus a window-local action-conditioned residual."""

    def __init__(self, *, context_length: int = DEFAULT_CONTEXT_LENGTH, parent: nn.Module | None = None) -> None:
        super().__init__()
        self.model_contract = model_contract(context_length)
        self.context_length = context_length
        if parent is None:
            from .planner_model import MobileNetWaypointPlanner
            parent = MobileNetWaypointPlanner(pretrained=False)
        self.parent = deepcopy(parent)
        self.parent_checkpoint_sha256: str | None = None
        self.parent_loaded = False
        self.projection = nn.Sequential(nn.Linear(FEATURE_DIM + STATE_DIM + ACTION_DIM, HIDDEN_DIM), nn.ReLU())
        self.cell = nn.GRUCell(HIDDEN_DIM, HIDDEN_DIM)
        self.residual = nn.Linear(HIDDEN_DIM, WAYPOINT_COUNT * 3)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.register_buffer("action_scale", torch.tensor(ACTION_SCALE))
        self._freeze_parent()
        self._encoder_sha256 = encoder_sha256(self.parent)

    def _freeze_parent(self) -> None:
        self.parent.requires_grad_(False)
        self.parent.eval()

    def train(self, mode: bool = True) -> ActionTemporalWaypointPlanner:
        super().train(mode)
        self._freeze_parent()
        return self

    def load_parent(self, checkpoint: Mapping[str, Any], *, checkpoint_sha256: str | None = None) -> None:
        if checkpoint.get("model_contract") != PARENT_MODEL_CONTRACT:
            raise ValueError(f"Incompatible parent model contract: {checkpoint.get('model_contract')!r}")
        if "model" not in checkpoint:
            raise ValueError("Parent checkpoint is missing model state")
        if checkpoint_sha256 is not None and not _is_sha256(checkpoint_sha256):
            raise ValueError("checkpoint_sha256 must be a lowercase SHA256 hex digest")
        self.parent.load_state_dict(checkpoint["model"], strict=True)
        self.parent_checkpoint_sha256, self.parent_loaded = checkpoint_sha256, True
        self._freeze_parent()
        self._encoder_sha256 = encoder_sha256(self.parent)

    @torch.no_grad()
    def encode_frames(self, images: torch.Tensor) -> torch.Tensor:
        if not self.parent_loaded:
            raise ValueError("load the original parent checkpoint before encoding or inference")
        if images.ndim != 4 or tuple(images.shape[1:]) != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError("images must have shape [B,224,224,3]")
        if images.dtype != torch.uint8:
            raise ValueError("images must be uint8")
        self._freeze_parent()
        pixels = images.permute(0, 3, 1, 2).contiguous().float() / 255.
        pixels = (pixels - self.parent.image_mean) / self.parent.image_std
        features = self.parent.pool(self.parent.backbone(pixels)).flatten(1)
        if features.shape != (images.shape[0], FEATURE_DIM):
            raise ValueError("parent encoder must produce 3840 spatial features")
        return features.detach()

    def _window(self, features: torch.Tensor, states: torch.Tensor, lengths: torch.Tensor):
        if not self.parent_loaded:
            raise ValueError("load the original parent checkpoint before encoding or inference")
        if (features.ndim != 3 or features.shape[2] != FEATURE_DIM
                or not 1 <= features.shape[1] <= self.context_length):
            raise ValueError(f"features must have shape [B,T,3840] with 1 <= T <= {self.context_length}")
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
        clean_features = torch.where(valid.unsqueeze(-1), features.detach().float(), 0.)
        clean_states = torch.where(valid.unsqueeze(-1), states.float(), 0.)
        parent_inputs = torch.cat((clean_features, clean_states / self.parent.state_scale), dim=-1)
        return parent_inputs, lengths, valid

    def _actions(self, actions: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if actions.shape != (*valid.shape, ACTION_DIM) or actions.device != valid.device:
            raise ValueError("actions must have shape [B,T,9] on the features device")
        clean = torch.where(valid.unsqueeze(-1), actions.detach().float(), 0.)
        available = clean[..., -1]
        bad = (~torch.isfinite(clean)).any()
        bad = bad | ((available != 0) & (available != 1)).any()
        bad = bad | (clean.abs() > self.action_scale + 1e-6).any()
        bad = bad | ((available == 0).unsqueeze(-1) & (clean[..., :8] != 0)).any()
        if bool(bad):
            raise ValueError("actions require finite bounded previous commands, binary availability, and zero missing values")
        return clean / self.action_scale

    def _parent_logits(self, parent_inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            rows = torch.arange(parent_inputs.shape[0], device=parent_inputs.device)
            return self.parent.head(parent_inputs[rows, lengths - 1]).reshape(-1, WAYPOINT_COUNT, 3)

    @torch.no_grad()
    def parent_prediction(self, features: torch.Tensor, states: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Original frozen endpoint policy, useful for an explicit anchor loss."""
        parent_inputs, lengths, _ = self._window(features, states, lengths)
        return torch.tanh(self._parent_logits(parent_inputs, lengths)) * self.parent.waypoint_scale

    def forward_components(self, features: torch.Tensor, states: torch.Tensor,
                           actions: torch.Tensor, lengths: torch.Tensor) -> dict[str, torch.Tensor]:
        parent_inputs, lengths, valid = self._window(features, states, lengths)
        projected = self.projection(torch.cat((parent_inputs, self._actions(actions, valid)), dim=-1))
        hidden = projected.new_zeros((features.shape[0], HIDDEN_DIM))
        for step in range(features.shape[1]):
            candidate = self.cell(projected[:, step], hidden)
            hidden = torch.where(valid[:, step, None], candidate, hidden)
        logits = self._parent_logits(parent_inputs, lengths)
        residual = self.residual(hidden).reshape(-1, WAYPOINT_COUNT, 3)
        return {"prediction": torch.tanh(logits + residual) * self.parent.waypoint_scale,
                "parent_prediction": torch.tanh(logits) * self.parent.waypoint_scale,
                "logit_residual": residual}

    def forward_features(self, features: torch.Tensor, states: torch.Tensor,
                         actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.forward_components(features, states, actions, lengths)["prediction"]

    def forward(self, features: torch.Tensor, states: torch.Tensor,
                actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.forward_features(features, states, actions, lengths)

    def parameter_metadata(self) -> dict[str, Any]:
        count = lambda module: sum(p.numel() for p in module.parameters())
        return {**contract_metadata(self.context_length),
                "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
                "parent_loaded": self.parent_loaded, "encoder_sha256": self._encoder_sha256,
                "total_parameters": count(self), "parent_parameters": count(self.parent),
                "temporal_parameters": count(self.projection) + count(self.cell) + count(self.residual),
                "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "trainable_parent_parameters": sum(p.numel() for p in self.parent.parameters() if p.requires_grad)}


def load_action_temporal_state(model: ActionTemporalWaypointPlanner, checkpoint: Mapping[str, Any]) -> None:
    """Strict context, semantics, parent provenance, and tensor restoration."""
    if checkpoint.get("model_contract") != model.model_contract:
        raise ValueError(f"Incompatible action temporal model contract: {checkpoint.get('model_contract')!r}")
    metadata = checkpoint.get("model_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Action temporal checkpoint is missing model_metadata")
    if any(metadata.get(key) != value for key, value in contract_metadata(model.context_length).items()):
        raise ValueError("Action temporal checkpoint metadata semantics differ")
    if metadata.get("parent_loaded") is not True or any(not _is_sha256(metadata.get(key))
            for key in ("parent_checkpoint_sha256", "encoder_sha256")):
        raise ValueError("Action temporal checkpoint requires loaded parent and SHA256 provenance")
    if "model" not in checkpoint:
        raise ValueError("Action temporal checkpoint is missing model state")
    model.load_state_dict(checkpoint["model"], strict=True)
    if not torch.equal(model.action_scale.detach().cpu(), torch.tensor(ACTION_SCALE)):
        raise ValueError("Action temporal checkpoint action scale tensor differs")
    model._freeze_parent()
    model._encoder_sha256 = encoder_sha256(model.parent)
    model.parent_checkpoint_sha256, model.parent_loaded = metadata["parent_checkpoint_sha256"], True
    if model.parameter_metadata() != metadata:
        raise ValueError("Action temporal checkpoint metadata differs from restored model")


class ActionTemporalPlannerSession:
    """Flight-local cached window, recomputed exactly as in training.

    The caller supplies action9 reduced from the eight executed commands before
    the observation. First prediction after reset requires missing-action zeros.
    The model never sees the current interval's newly chosen commands.
    """

    def __init__(self, model: ActionTemporalWaypointPlanner) -> None:
        self.model = model
        self.features: deque[torch.Tensor] = deque(maxlen=model.context_length)
        self.states: deque[torch.Tensor] = deque(maxlen=model.context_length)
        self.actions: deque[torch.Tensor] = deque(maxlen=model.context_length)

    def reset(self) -> None:
        self.features.clear()
        self.states.clear()
        self.actions.clear()

    @torch.inference_mode()
    def predict(self, image: torch.Tensor, state: torch.Tensor, previous_action9: torch.Tensor) -> torch.Tensor:
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3) or image.dtype != torch.uint8:
            raise ValueError("image must be uint8 [224,224,3]")
        if state.shape != (STATE_DIM,):
            raise ValueError("state must have shape [13]")
        if previous_action9.shape != (ACTION_DIM,):
            raise ValueError("previous_action9 must have shape [9]")
        device = next(self.model.parameters()).device
        action = previous_action9.detach().to(device=device, dtype=torch.float32).clone()
        if not self.features and bool((action != 0).any()):
            raise ValueError("first observation after reset requires all-zero unavailable previous_action9")
        # Validate before changing the deque, so failed calls cannot add rows.
        self.model._actions(action.reshape(1, 1, ACTION_DIM), torch.ones((1, 1), dtype=torch.bool, device=device))
        feature = self.model.encode_frames(image.unsqueeze(0).to(device))[0]
        self.features.append(feature.detach().clone())
        self.states.append(state.detach().to(device=device, dtype=torch.float32).clone())
        self.actions.append(action)
        features = torch.stack(tuple(self.features)).unsqueeze(0)
        states = torch.stack(tuple(self.states)).unsqueeze(0)
        actions = torch.stack(tuple(self.actions)).unsqueeze(0)
        lengths = torch.tensor([len(self.features)], dtype=torch.long, device=device)
        return self.model.forward_features(features, states, actions, lengths)[0]
