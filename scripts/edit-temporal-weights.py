#!/usr/bin/env python3
"""Create one auditable, evaluation-only attenuation of a temporal residual.

This changes saved weights directly, without gradients or fitting. It is a
bounded hypothesis about residual amplitude, not neuron/circuit interpretation.
Input files are trusted local PyTorch checkpoints. Output parents must exist.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_nav.temporal_model import MODEL_CONTRACT, FEATURE_DIM, HIDDEN_DIM, STATE_DIM

EDIT_TYPE = "evaluation-only-weight-edit"
EDIT_KEYS = ("residual.weight", "residual.bias")
# Runtime state is intentionally absent even from ancestry metadata.
RUNTIME_KEYS = {"optimizer", "optimizer_state_dict", "scaler", "scheduler", "lr_scheduler"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_sha256(state: Mapping) -> str:
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(json.dumps([key, str(value.dtype), list(value.shape)], separators=(",", ":")).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def tensor_delta(before: torch.Tensor, after: torch.Tensor) -> dict:
    old, new = before.double(), after.double()
    delta = new - old
    base_norm = torch.linalg.vector_norm(old).item()
    delta_norm = torch.linalg.vector_norm(delta).item()
    return {"elements": before.numel(), "changed_elements": int((before != after).sum().item()),
            "delta_l2": delta_norm, "before_l2": base_norm,
            "relative_l2": delta_norm / base_norm if base_norm else (0.0 if not delta_norm else None),
            "maximum_absolute_delta": delta.abs().max().item() if delta.numel() else 0.0}


def attenuate_residual(checkpoint: Mapping, scale: float, *, source_sha256: str) -> tuple[dict, dict]:
    """Pure edit: original mapping/tensors remain untouched, all other weights exact."""
    if not math.isfinite(scale) or not 0 <= scale < 1:
        raise ValueError("residual scale must be finite and satisfy 0 <= scale < 1")
    if checkpoint.get("model_contract") != MODEL_CONTRACT:
        raise ValueError("Expected the fixed-context temporal model contract")
    if checkpoint.get("checkpoint_type") == EDIT_TYPE or checkpoint.get("resumable") is False:
        raise ValueError("Use an untouched trained temporal checkpoint, not an edited/evaluation-only descendant")
    state = checkpoint.get("model")
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Checkpoint is missing model tensors")
    expected = {"residual.weight": (9, HIDDEN_DIM), "residual.bias": (9,),
                "projection.0.weight": (HIDDEN_DIM, FEATURE_DIM + STATE_DIM),
                "cell.weight_hh": (3 * HIDDEN_DIM, HIDDEN_DIM)}
    for key, shape in expected.items():
        if key not in state or tuple(state[key].shape) != shape:
            raise ValueError(f"Unexpected temporal tensor shape: {key}")
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
            raise ValueError(f"Expected dense model tensor: {key}")
        if tensor.is_complex() or (tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())):
            raise ValueError(f"Nonfinite or unsupported model tensor: {key}")
    edited = {key: value.detach().cpu().clone() for key, value in state.items()}
    deltas = {}
    for key in EDIT_KEYS:
        if not state[key].is_floating_point():
            raise ValueError(f"Residual tensor must be floating point: {key}")
        edited[key].mul_(scale)
        deltas[key] = tensor_delta(state[key].cpu(), edited[key])
    changed = sum(item["changed_elements"] for item in deltas.values())
    if not changed:
        raise ValueError("Edit changed no weights; zero-initialized/untrained residual is not an experiment")
    for key in state:
        if key not in EDIT_KEYS and not torch.equal(state[key].cpu(), edited[key]):
            raise AssertionError(f"Unintended edit outside residual: {key}")
    base_squared = sum(float(torch.linalg.vector_norm(value.double()).item()) ** 2 for value in state.values())
    delta_squared = sum(item["delta_l2"] ** 2 for item in deltas.values())
    source_metadata = {key: deepcopy(value) for key, value in checkpoint.items()
                       if key != "model" and key not in RUNTIME_KEYS and not key.startswith("rng_")}
    before_hash, after_hash = model_sha256(state), model_sha256(edited)
    report = {"schema": "temporal-weight-edit-v1", "checkpoint_type": EDIT_TYPE, "resumable": False,
              "operation": "multiply_final_temporal_residual_weight_and_bias", "residual_scale": scale,
              "hypothesis": "Reduce temporal correction amplitude toward the frozen parent logits; may reduce overcorrection",
              "limitations": "Residual attenuation; no claim of mechanistic neuron identification or article replication",
              "source_checkpoint_sha256": source_sha256, "model_contract": MODEL_CONTRACT,
              "before_model_sha256": before_hash, "after_model_sha256": after_hash,
              "edited_keys": list(EDIT_KEYS), "per_key": deltas,
              "changed_elements": changed, "total_model_elements": sum(value.numel() for value in state.values()),
              "relative_l2_all_model_tensors": math.sqrt(delta_squared / base_squared),
              "parent_and_other_tensors_bitwise_unchanged": True,
              "evaluation": {"status": "not_evaluated", "development_seeds": {"start": 650000, "count": 40},
                             "fresh_final_seed_start": None,
                             "final_rule": "Reserve unused scenes from the immutable evaluation ledger after development selection; final outcomes cannot guide edits"},
              "created_at": datetime.now(timezone.utc).isoformat()}
    result = {"model_contract": MODEL_CONTRACT, "model": edited,
              "checkpoint_type": EDIT_TYPE, "resumable": False,
              "identity": {"checkpoint_type": EDIT_TYPE, "source_checkpoint_sha256": source_sha256,
                           "edited_model_sha256": after_hash, "source_identity": deepcopy(checkpoint.get("identity"))},
              "source_checkpoint_metadata": source_metadata, "weight_edit": report}
    # Keep evaluation/environment and data provenance where existing consumers expect it.
    inference_provenance = {
        "config", "model_metadata", "parameter_metadata", "environment_metadata", "contract_hash", "source_commit",
        "initialization", "parent_provenance", "lineage", "provenance", "manifest", "dataset_plan",
        "sources", "plan", "retired_test_seeds", "test_selection_seeds",
    }
    for key, value in checkpoint.items():
        if key in inference_provenance or key.endswith(("_scene_seeds", "_scene_ids")):
            result[key] = deepcopy(value)
    return result, report


def create_edit(source: Path, output: Path, scale: float = .5) -> dict:
    source, output = source.expanduser().resolve(), output.expanduser().resolve()
    report_path = output.with_suffix(output.suffix + ".edit.json")
    if source == output or output.exists() or report_path.exists():
        raise ValueError("Refusing to overwrite a source checkpoint or existing output/report")
    if not output.parent.is_dir():
        raise ValueError("Output directory must already exist; no storage/mount directories are created")
    source_hash = file_sha256(source)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    result, report = attenuate_residual(checkpoint, scale, source_sha256=source_hash)
    if file_sha256(source) != source_hash:
        raise ValueError("Source checkpoint changed while it was being read")
    report = dict(report, source_checkpoint=str(source), output_checkpoint=str(output))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".weight-edit-", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(result, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # A hard link atomically publishes without replacing an existing file.
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    report["output_checkpoint_sha256"] = file_sha256(output)
    # The checkpoint embeds the tensor audit; file hash lives outside to avoid circular hashing.
    with report_path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    if file_sha256(source) != source_hash:
        raise ValueError("Source checkpoint changed during publication; do not evaluate this candidate")
    return dict(report, report_path=str(report_path))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--residual-scale", type=float, default=.5)
    args = parser.parse_args(argv)
    try:
        report = create_edit(args.checkpoint, args.output, args.residual_scale)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
