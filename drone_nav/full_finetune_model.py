"""Full-student finetuning of the existing causal simulator waypoint policy.

This is a separate contract, initialized from an explicitly identified memory
checkpoint. All student parameters, including every MobileNet block, the
endpoint head, and the memory branch, receive gradients. BatchNorm running
statistics stay fixed for small batches; its affine parameters remain learnable.
The immutable original teacher belongs outside this module. In particular,
``parent_prediction`` is the *student's* current endpoint head, never a frozen
teacher target. No optimizer or feature-cache trainer state is imported.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import torch
from torch import nn

from .action_temporal_model import (
    ACTION_DIM, ACTION_SCALE, DEFAULT_CONTEXT_LENGTH, FEATURE_DIM, HIDDEN_DIM,
    IMAGE_SIZE, STATE_DIM, WAYPOINT_COUNT,
    ActionTemporalPlannerSession, ActionTemporalWaypointPlanner,
    _is_sha256, contract_metadata as memory_contract_metadata, encoder_sha256,
    load_action_temporal_state,
)


CONTEXT_LENGTH = DEFAULT_CONTEXT_LENGTH
MODEL_CONTRACT = "mobilenetv3large224-state13-action9-context128-gru256-waypoints3-fullfinetune-v1"
CHECKPOINT_SCHEMA = "drone-full-finetune-checkpoint-v1"


def _validate_fixed_buffers(state: Mapping[str, Any]) -> None:
    """Trainable weights cannot redefine observation normalization or units."""
    expected = {
        "action_scale": torch.tensor(ACTION_SCALE),
        "parent.image_mean": torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1),
        "parent.image_std": torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1),
        "parent.state_scale": torch.tensor([4, 4, 2, .8, .8, .5, torch.pi, torch.pi, torch.pi, 4, 4, 4, 2]),
        "parent.waypoint_scale": torch.tensor([2., 2., .5]).reshape(1, 1, 3),
    }
    for key, value in expected.items():
        actual = state.get(key)
        if (not isinstance(actual, torch.Tensor) or actual.dtype != value.dtype
                or not torch.equal(actual.detach().cpu(), value)):
            raise ValueError(f"Full finetune checkpoint fixed normalization/scale tensor differs: {key}")


def contract_metadata(context_length: int = CONTEXT_LENGTH) -> dict[str, Any]:
    if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length != CONTEXT_LENGTH:
        raise ValueError("full finetuning requires context_length=128")
    return {
        **memory_contract_metadata(context_length),
        "model_contract": MODEL_CONTRACT,
        "architecture": "trainable_mobilenet_spatial2x2+state13+previous_action9+projection256+unrolled_grucell256+trainable_parent_logit_residual",
        "training_input": "raw_uint8_rgb_sequences_no_frozen_feature_cache",
        "student_parameters": "all_trainable",
        "batch_norm_running_stats": "frozen",
        "batch_norm_affine_parameters": "trainable",
        "teacher": "separate_immutable_original_parent_not_part_of_student",
    }


class FullFinetuneWaypointPlanner(nn.Module):
    """The existing 6,335,810-parameter policy with all weights learnable.

    ``forward`` takes uint8 RGB [B,T,224,224,3], raw states [B,T,13], actual
    previous action9 [B,T,9], and valid prefix lengths [B]. T is at most 128.
    Outputs preserve the three world-relative waypoints bounded to ±2m x/y
    and ±0.5m z. Hidden state starts at zero for each individual window.
    """

    def __init__(self, *, context_length: int = CONTEXT_LENGTH, parent: nn.Module | None = None) -> None:
        super().__init__()
        contract_metadata(context_length)
        self.model_contract, self.context_length = MODEL_CONTRACT, context_length
        if parent is None:
            from .planner_model import MobileNetWaypointPlanner
            parent = MobileNetWaypointPlanner(pretrained=False)
        self.parent = deepcopy(parent)
        self.projection = nn.Sequential(nn.Linear(FEATURE_DIM + STATE_DIM + ACTION_DIM, HIDDEN_DIM), nn.ReLU())
        self.cell = nn.GRUCell(HIDDEN_DIM, HIDDEN_DIM)
        self.residual = nn.Linear(HIDDEN_DIM, WAYPOINT_COUNT * 3)
        self.register_buffer("action_scale", torch.tensor(ACTION_SCALE))
        self.parent_checkpoint_sha256: str | None = None
        self.initialization_checkpoint_sha256: str | None = None
        self.parent_loaded = False
        self._configure_student()

    def _configure_student(self) -> None:
        self.requires_grad_(True)
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    def train(self, mode: bool = True) -> FullFinetuneWaypointPlanner:
        super().train(mode)
        self._configure_student()
        return self

    def _require_initialized(self) -> None:
        if not self.parent_loaded or self.initialization_checkpoint_sha256 is None:
            raise ValueError("initialize from an explicitly identified memory checkpoint before inference")

    def encode_frames(self, images: torch.Tensor) -> torch.Tensor:
        """Differentiable current student encoder; no no_grad or detach path."""
        self._require_initialized()
        if images.ndim != 4 or tuple(images.shape[1:]) != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError("images must have shape [B,224,224,3]")
        if images.dtype != torch.uint8:
            raise ValueError("images must be uint8")
        pixels = images.permute(0, 3, 1, 2).contiguous().float() / 255.
        pixels = (pixels - self.parent.image_mean) / self.parent.image_std
        features = self.parent.pool(self.parent.backbone(pixels)).flatten(1)
        if features.shape != (images.shape[0], FEATURE_DIM):
            raise ValueError("parent encoder must produce 3840 spatial features")
        return features

    def _window(self, features: torch.Tensor, states: torch.Tensor, lengths: torch.Tensor):
        self._require_initialized()
        if (features.ndim != 3 or features.shape[2] != FEATURE_DIM
                or not 1 <= features.shape[1] <= self.context_length):
            raise ValueError("features must have shape [B,T,3840] with 1 <= T <= 128")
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
        # Keep the encoder graph intact, including its path through the GRU.
        clean_features = torch.where(valid.unsqueeze(-1), features.float(), 0.)
        clean_states = torch.where(valid.unsqueeze(-1), states.float(), 0.)
        parent_inputs = torch.cat((clean_features, clean_states / self.parent.state_scale), dim=-1)
        return parent_inputs, lengths, valid

    # Exactly the established executed-action bounds, missingness and scaling.
    _actions = ActionTemporalWaypointPlanner._actions

    def forward_feature_components(self, features: torch.Tensor, states: torch.Tensor,
                                   actions: torch.Tensor, lengths: torch.Tensor) -> dict[str, torch.Tensor]:
        """Current encoder features, used by inference sessions or this raw path.

        This method intentionally preserves autograd. Training must supply raw
        RGB through ``forward_components`` rather than old frozen cache rows.
        """
        parent_inputs, lengths, valid = self._window(features, states, lengths)
        projected = self.projection(torch.cat((parent_inputs, self._actions(actions, valid)), dim=-1))
        hidden = projected.new_zeros((features.shape[0], HIDDEN_DIM))
        for step in range(features.shape[1]):
            candidate = self.cell(projected[:, step], hidden)
            hidden = torch.where(valid[:, step, None], candidate, hidden)
        rows = torch.arange(features.shape[0], device=features.device)
        logits = self.parent.head(parent_inputs[rows, lengths - 1]).reshape(-1, WAYPOINT_COUNT, 3)
        residual = self.residual(hidden).reshape(-1, WAYPOINT_COUNT, 3)
        return {"prediction": torch.tanh(logits + residual) * self.parent.waypoint_scale,
                "parent_prediction": torch.tanh(logits) * self.parent.waypoint_scale,
                "logit_residual": residual}

    def forward_features(self, features: torch.Tensor, states: torch.Tensor,
                         actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.forward_feature_components(features, states, actions, lengths)["prediction"]

    def forward_components(self, images: torch.Tensor, states: torch.Tensor,
                           actions: torch.Tensor, lengths: torch.Tensor) -> dict[str, torch.Tensor]:
        self._require_initialized()
        if (images.ndim != 5 or tuple(images.shape[2:]) != (IMAGE_SIZE, IMAGE_SIZE, 3)
                or images.shape[0] < 1 or not 1 <= images.shape[1] <= self.context_length):
            raise ValueError("images must have shape [B,T,224,224,3] with B >= 1 and 1 <= T <= 128")
        batch, steps = images.shape[:2]
        features = self.encode_frames(images.reshape(batch * steps, IMAGE_SIZE, IMAGE_SIZE, 3))
        return self.forward_feature_components(features.reshape(batch, steps, FEATURE_DIM), states, actions, lengths)

    def forward(self, images: torch.Tensor, states: torch.Tensor,
                actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.forward_components(images, states, actions, lengths)["prediction"]

    def parameter_metadata(self) -> dict[str, Any]:
        count = lambda module: sum(p.numel() for p in module.parameters())
        return {**contract_metadata(self.context_length),
                "parent_checkpoint_sha256": self.parent_checkpoint_sha256,
                "initialization_checkpoint_sha256": self.initialization_checkpoint_sha256,
                "parent_loaded": self.parent_loaded,
                "encoder_sha256": encoder_sha256(self.parent),
                "total_parameters": count(self), "parent_parameters": count(self.parent),
                "backbone_parameters": count(self.parent.backbone),
                "head_parameters": count(self.parent.head),
                "temporal_parameters": count(self.projection) + count(self.cell) + count(self.residual),
                "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "trainable_parent_parameters": sum(p.numel() for p in self.parent.parameters() if p.requires_grad)}


def initialize_from_memory_checkpoint(model: FullFinetuneWaypointPlanner, checkpoint: Mapping[str, Any], *,
                                      checkpoint_sha256: str, expected_sha256: str) -> None:
    """Copy exact existing memory-policy tensors, never its optimizer state.

    The caller hashes the actual file and supplies the independently selected
    expected hash. Loading first validates all original contract and provenance
    checks using the unchanged legacy loader. A later new-contract checkpoint
    must instead use ``load_full_finetune_state``.
    """
    if not _is_sha256(checkpoint_sha256) or not _is_sha256(expected_sha256):
        raise ValueError("checkpoint_sha256 and expected_sha256 must be lowercase SHA256 digests")
    if checkpoint_sha256 != expected_sha256:
        raise ValueError("memory initialization checkpoint SHA256 does not match selected artifact")
    source = ActionTemporalWaypointPlanner(context_length=model.context_length, parent=model.parent)
    load_action_temporal_state(source, checkpoint)
    _validate_fixed_buffers(source.state_dict())
    model.load_state_dict(source.state_dict(), strict=True)
    model.parent_checkpoint_sha256 = source.parent_checkpoint_sha256
    model.initialization_checkpoint_sha256 = checkpoint_sha256
    model.parent_loaded = True
    model._configure_student()


def load_full_finetune_state(model: FullFinetuneWaypointPlanner, checkpoint: Mapping[str, Any]) -> None:
    """Restore new-contract student tensors for evaluation; no optimizer import."""
    if checkpoint.get("model_contract") != MODEL_CONTRACT:
        raise ValueError(f"Incompatible full finetune model contract: {checkpoint.get('model_contract')!r}")
    metadata = checkpoint.get("model_metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Full finetune checkpoint is missing model_metadata")
    if any(metadata.get(key) != value for key, value in contract_metadata(model.context_length).items()):
        raise ValueError("Full finetune checkpoint metadata semantics differ")
    if metadata.get("parent_loaded") is not True or any(not _is_sha256(metadata.get(key)) for key in (
            "parent_checkpoint_sha256", "initialization_checkpoint_sha256", "encoder_sha256")):
        raise ValueError("Full finetune checkpoint requires SHA256 initialization and parent provenance")
    if "model" not in checkpoint:
        raise ValueError("Full finetune checkpoint is missing model state")
    _validate_fixed_buffers(checkpoint["model"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.parent_checkpoint_sha256 = metadata["parent_checkpoint_sha256"]
    model.initialization_checkpoint_sha256 = metadata["initialization_checkpoint_sha256"]
    model.parent_loaded = True
    model._configure_student()
    if model.parameter_metadata() != metadata:
        raise ValueError("Full finetune checkpoint metadata differs from restored model")


class FullFinetunePlannerSession(ActionTemporalPlannerSession):
    """Same flight-local 128-frame causal window, for fixed student weights.

    The inherited inference-only session caches current student image features,
    rebuilds zero hidden state on every prediction, and requires reset between
    flights. Create a fresh session after any student-weight update.
    """

    def __init__(self, model: FullFinetuneWaypointPlanner) -> None:
        if not isinstance(model, FullFinetuneWaypointPlanner):
            raise TypeError("FullFinetunePlannerSession requires the new full finetune contract")
        super().__init__(model)
