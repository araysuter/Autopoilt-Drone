"""Bounded raw-RGB full-student finetuning; simulator-only, strict Studio MPS.

A new optimizer learns every student parameter. The original single-frame
teacher remains separate and immutable; cached features belong only to that
teacher. The existing four-origin recipe and valid DAgger masks stay intact.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from torch import nn

from .action_temporal_model import ActionTemporalWaypointPlanner, load_action_temporal_state
from .full_finetune_model import (CHECKPOINT_SCHEMA, MODEL_CONTRACT, FullFinetuneWaypointPlanner,
                                  initialize_from_memory_checkpoint, load_full_finetune_state)
from .memory_guard import GIB, MemoryGuard, MemoryGuardError
from .planner_training import atomic_json, source_identity
from .recovery_training import (EpochArchives, accumulate, appearance_cache_validator, compact_reservations,
                                file_ref, load_evaluation_ledger, reports, sampler_audit, split_provenance,
                                verify_teacher_quality)
from .temporal_training import require_mps, verified_environment
from .training import atomic_save, mounted_nas

TRAINER_SCHEMA = "full-finetune-training-v1"
CHECKPOINT_TYPE = "full-finetune-training"
ORIGINAL_TEACHER_SHA256 = "4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd"
INITIALIZATION_SHA256 = "6e76f635eb6d25ef843d29c62bbf72f2dc3d6d106a942dc4db9cbadb8ae3d4d7"
TRAIN_WEIGHTS = {"anchor": .25, "retention": .25, "dagger": .5}
VALIDATION_WEIGHTS = {"anchor": .5, "dagger": .5}


def fingerprint(tensors) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode()); digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_groups(model: nn.Module, *, encoder_lr=1e-5, head_lr=1e-4):
    """Every student parameter exactly once; all MobileNet blocks use encoder LR."""
    if any(not math.isfinite(v) or v <= 0 for v in (encoder_lr, head_lr)):
        raise ValueError("Optimizer learning rates must be finite and positive")
    named = list(model.named_parameters())
    if not named or any(not p.requires_grad for _, p in named):
        raise ValueError("Full finetuning requires every student parameter trainable")
    encoder = [(n, p) for n, p in named if n.startswith("parent.backbone.")]
    remaining = [(n, p) for n, p in named if not n.startswith("parent.backbone.")]
    if not encoder or not remaining:
        raise ValueError("Expected separate student backbone and endpoint/memory parameters")
    all_ids = [id(p) for _, p in encoder + remaining]
    if len(set(all_ids)) != len(named):
        raise ValueError("Optimizer parameter coverage contains aliases or duplicates")
    groups = [{"params": [p for _, p in encoder], "lr": encoder_lr, "name": "encoder"},
              {"params": [p for _, p in remaining], "lr": head_lr, "name": "head_and_memory"}]
    metadata = [{"name": g["name"], "lr": g["lr"], "parameters": [n for n, _ in rows],
                 "parameter_count": sum(p.numel() for _, p in rows)}
                for g, rows in zip(groups, (encoder, remaining))]
    return groups, metadata


def component_fingerprints(model):
    named = list(model.named_parameters())
    prefixes = {"encoder": "parent.backbone.", "endpoint_head": "parent.head.",
                "projection": "projection.", "memory": "cell.", "residual": "residual."}
    return {key: fingerprint((n, p) for n, p in named if n.startswith(prefix)) for key, prefix in prefixes.items()}


def gradient_evidence(model):
    """Measure real backward gradients, including early/late vision and BN affine."""
    named = list(model.named_parameters())
    if any(p.grad is None for _, p in named):
        missing = [n for n, p in named if p.grad is None]
        raise RuntimeError(f"Student parameters missing gradients: {missing[:8]}")
    if any(not bool(torch.isfinite(p.grad).all()) for _, p in named):
        raise FloatingPointError("Nonfinite student gradients")
    groups = {"encoder": [], "endpoint_head": [], "projection": [], "memory": [], "residual": [], "bn_affine": []}
    bn_ids = {id(p) for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)
              for p in module.parameters(recurse=False)}
    prefix = {"encoder": "parent.backbone.", "endpoint_head": "parent.head.",
              "projection": "projection.", "memory": "cell.", "residual": "residual."}
    for name, parameter in named:
        norm = float(parameter.grad.detach().float().norm().cpu())
        for key, start in prefix.items():
            if name.startswith(start): groups[key].append((name, norm))
        if id(parameter) in bn_ids: groups["bn_affine"].append((name, norm))
    result = {key: {"finite": True, "nonzero_parameters": sum(norm > 0 for _, norm in rows),
                    "parameter_tensors": len(rows), "gradient_norm_sum": sum(norm for _, norm in rows)}
              for key, rows in groups.items()}
    encoder = groups["encoder"]
    result["encoder_edge_parameters"] = [{"name": name, "gradient_norm": norm}
                                         for name, norm in (encoder[:2] + encoder[-2:])]
    return result


def frozen_teacher_prediction(teacher, endpoint_features, endpoint_states):
    if any(p.requires_grad for p in teacher.parameters()) or teacher.training:
        raise ValueError("The original target teacher must be separate, frozen and in eval mode")
    with torch.no_grad():
        inputs = torch.cat((endpoint_features.float(), endpoint_states.float() / teacher.state_scale), dim=1)
        return torch.tanh(teacher.head(inputs).reshape(-1, 3, 3)) * teacher.waypoint_scale


def objective(student, batch, labels, teacher_predictions, residual_penalty=0.):
    """Parent distillation is external; student's mutable endpoint head is no target."""
    images, states, actions, lengths, targets = batch
    if images.dtype != torch.uint8 or images.ndim != 5 or images.shape[1] != 128:
        raise ValueError("Student training requires raw uint8 context128 RGB")
    if len(labels) != len(images) or set(labels) - {"anchor", "retention", "dagger"}:
        raise ValueError("Unknown full finetune supervision source")
    if not math.isfinite(residual_penalty) or residual_penalty < 0:
        raise ValueError("Residual penalty must be finite and nonnegative")
    components = student.forward_components(images, states, actions, lengths)
    prediction = components["prediction"].float()
    teacher = teacher_predictions.detach().float()
    if teacher.shape != prediction.shape or not bool(torch.isfinite(teacher).all()):
        raise ValueError("Frozen teacher predictions must be finite [B,3,3]")
    dagger = torch.tensor([name == "dagger" for name in labels], device=prediction.device)
    selected = torch.where(dagger[:, None, None], targets.float(), teacher)
    if not bool(torch.isfinite(selected).all()):
        raise ValueError("Selected full finetune targets are nonfinite")
    supervision = (prediction - selected).square().mean((1, 2))
    deviation = (prediction - teacher).square().mean((1, 2))
    residual = components["logit_residual"].float().square().flatten(1).mean(1)
    loss = supervision + residual_penalty * torch.where(dagger, residual, 0.)
    return loss.mean(), torch.stack((loss, supervision, deviation, residual), dim=1)


def check_resume(checkpoint, identity):
    if (checkpoint.get("schema") != CHECKPOINT_SCHEMA or checkpoint.get("checkpoint_type") != CHECKPOINT_TYPE
            or checkpoint.get("resumable") is not True or checkpoint.get("identity") != identity):
        raise ValueError("Only an identical new full-finetune contract can resume")
    if checkpoint.get("model_contract") != MODEL_CONTRACT:
        raise ValueError("Full finetune resume model contract differs")
    for key in ("model", "optimizer", "rng_python", "rng_numpy", "rng_torch", "rng_mps",
                "epoch", "batch_offset", "optimizer_updates", "update_evidence"):
        if key not in checkpoint:
            raise ValueError(f"Full finetune resume lacks {key}")


def restore_training_state(model, optimizer, checkpoint, *, device):
    load_full_finetune_state(model, checkpoint)
    optimizer.load_state_dict(checkpoint["optimizer"])
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value): state[key] = value.to(device)
    random.setstate(checkpoint["rng_python"]); np.random.set_state(checkpoint["rng_numpy"])
    torch.set_rng_state(checkpoint["rng_torch"])
    if device.type == "mps": torch.mps.set_rng_state(checkpoint["rng_mps"])


def build_datasets(args, guard, teacher_checkpoint, refs, *, check_hashes=True):
    """Reuse audited masks/quotas/splits; raw wrapper changes only student RGB I/O."""
    from .appearance_sampling import AppearanceSequenceDataset, ORIGIN_WEIGHTS, origin_quotas
    from .finetune_data import RawRGBSequenceDataset
    from .retention_features import RetentionSequenceDataset, validate_retention_training_splits
    train, val, views = validate_retention_training_splits(args.train_cache, args.val_cache, args.retention_view, check_hashes=check_hashes)
    validate = appearance_cache_validator([*args.appearance_train_cache, *args.appearance_val_cache])
    all_train, all_val, compatibility = validate([*args.train_cache, *args.appearance_train_cache],
                                                [*args.val_cache, *args.appearance_val_cache], check_hashes=check_hashes)
    new_train, new_val = all_train[len(train):], all_val[len(val):]
    if any(not m.get("appearance_compatibility", {}).get("sidecar_ref") for m in new_train + new_val):
        raise ValueError("Appearance inputs require audited sidecar contracts")
    settings, contract_hash = verified_environment(teacher_checkpoint, all_train + all_val)
    quality = json.loads(args.teacher_quality_report.read_text())
    verified_teacher = verify_teacher_quality(quality, all_train + all_val, refs["teacher_quality"]["sha256"])
    if any(m["parent_checkpoint_sha256"] != refs["teacher_checkpoint"]["sha256"] for m in all_train + all_val):
        raise ValueError("Original teacher and feature cache encoder provenance differ")
    def dataset(paths, split, retention=()):
        guard.check()
        return RetentionSequenceDataset(paths, retention_view_paths=retention, split=split, context_length=128,
                                        resident=False, check_hashes=False, progress_callback=lambda _: guard.check())
    old_train = dataset(args.train_cache, "train", args.retention_view)
    old_val = dataset(args.val_cache, "validation")
    new_train_data = dataset([Path(m["resolved_cache_ref"]["path"]) for m in new_train], "train")
    new_val_data = dataset([Path(m["resolved_cache_ref"]["path"]) for m in new_val], "validation")
    recipes = [AppearanceSequenceDataset(old_train, new_train_data, split="train"),
               AppearanceSequenceDataset(old_val, new_val_data, split="validation")]
    raw = [RawRGBSequenceDataset(recipe, max_compressed_ram_gib=args.rgb_cache_gib,
            max_batch_bytes=int(args.max_batch_mib * 1024**2), max_mapped_episodes=args.max_mapped_episodes)
           for recipe in recipes]
    appearance = {"origin_weights": ORIGIN_WEIGHTS,
        "origin_sample_quotas": origin_quotas(raw[0].base_epoch_samples),
        "epoch_budget": "old_anchor_plus_old_dagger_only", "validation_selection": "unchanged_old_anchor_and_old_dagger_balanced",
        "new_appearance_validation": "reported_separately_not_used_for_checkpoint_selection",
        "compatibility_report_sha256": hashlib.sha256(json.dumps(compatibility, sort_keys=True).encode()).hexdigest(),
        "resolved_cache_refs": [m["resolved_cache_ref"] for m in new_train + new_val]}
    return *raw, {"manifests": all_train + all_val, "settings": settings, "contract_hash": contract_hash,
                 "teacher": verified_teacher, "appearance": appearance, "retention_views": views}


def verify_references(saved, *, check_hashes=True):
    """CPU-only reconstruction of exact raw recipe, teacher and split provenance.

    Frame-file SHA checks remain lazy in the raw loader: every requested RGB
    payload is verified before its first use. The immutable raw manifests and
    every recorded frame identity are compared here without reading all RGB.
    """
    from types import SimpleNamespace
    identity = saved.get("identity", {})
    if identity.get("schema") != TRAINER_SCHEMA or identity.get("model_contract") != MODEL_CONTRACT:
        raise ValueError("Expected the explicit full finetune identity")
    refs = identity["references"]
    def verify(node):
        if isinstance(node, dict):
            if "path" in node and "sha256" in node and file_ref(node["path"]) != node:
                raise ValueError("Immutable full finetune reference changed")
            for value in node.values(): verify(value)
        elif isinstance(node, list):
            for value in node: verify(value)
    verify(refs)
    if refs["initial_checkpoint"]["sha256"] != INITIALIZATION_SHA256 or refs["teacher_checkpoint"]["sha256"] != ORIGINAL_TEACHER_SHA256:
        raise ValueError("Selected initializer or separate original teacher differs")
    args = SimpleNamespace(
        train_cache=[Path(v["path"]) for v in refs["train_caches"]],
        val_cache=[Path(v["path"]) for v in refs["validation_caches"]],
        retention_view=[Path(v["path"]) for v in refs["retention_views"]],
        appearance_train_cache=[Path(v["path"]) for v in refs["appearance_train_caches"]],
        appearance_val_cache=[Path(v["path"]) for v in refs["appearance_validation_caches"]],
        teacher_quality_report=Path(refs["teacher_quality"]["path"]),
        rgb_cache_gib=0, max_batch_mib=128, max_mapped_episodes=1)
    class MetadataGuard:
        def check(self): pass
    original = torch.load(refs["teacher_checkpoint"]["path"], map_location="cpu", weights_only=False)
    initial = torch.load(refs["initial_checkpoint"]["path"], map_location="cpu", weights_only=False)
    train, val, info = build_datasets(args, MetadataGuard(), original, refs, check_hashes=check_hashes)
    try:
        ledger = load_evaluation_ledger(Path(refs["evaluation_ledger"]["path"]))
        reservations = split_provenance({"teacher": original, "initializer": initial}, train, val, ledger)
        raw = {"schema": "planner-full-finetune-raw-rgb-windows-v1", "train_manifest_hash": train.manifest_hash,
               "validation_manifest_hash": val.manifest_hash, "train_raw_frame_refs": train.raw_frame_refs,
               "validation_raw_frame_refs": val.raw_frame_refs}
        checked = {"references": refs, "raw_data": raw, "appearance": info["appearance"], "teacher": info["teacher"],
                   "environment_metadata": info["settings"], "contract_hash": info["contract_hash"], "seed_reservations": reservations}
        if any(identity.get(key) != value for key, value in checked.items()):
            raise ValueError("Full finetune reconstructed references/provenance differ")
        if int(train.base_epoch_samples) != identity["epoch_samples"]:
            raise ValueError("Full finetune base epoch budget changed")
        return checked
    finally:
        train.close(); val.close()


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial-checkpoint", type=Path, required=True)
    p.add_argument("--initial-checkpoint-sha256", default=INITIALIZATION_SHA256)
    p.add_argument("--teacher-checkpoint", type=Path, required=True)
    p.add_argument("--teacher-quality-report", type=Path, required=True)
    p.add_argument("--evaluation-ledger", type=Path, required=True)
    for key in ("train-cache", "val-cache", "appearance-train-cache", "appearance-val-cache", "retention-view"):
        p.add_argument("--" + key, action="append", type=Path, required=True)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--nas-root", required=True, type=Path)
    p.add_argument("--stage", choices=("preflight", "pilot"), default="preflight")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--stop-after-epochs", type=int, default=1)
    p.add_argument("--stop-after-updates", type=int, default=1)
    p.add_argument("--max-seconds", type=float, default=300)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--encoder-lr", type=float, default=1e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1)
    p.add_argument("--residual-penalty", type=float, default=0)
    p.add_argument("--focus-fraction", type=float, default=.5)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rgb-cache-gib", type=float, default=0)
    p.add_argument("--max-batch-mib", type=float, default=128)
    p.add_argument("--max-mapped-episodes", type=int, default=4)
    p.add_argument("--memory-reserve-gib", type=float, default=8)
    p.add_argument("--model-memory-reserve-gib", type=float, default=12)
    p.add_argument("--memory-check-seconds", type=float, default=2)
    return p


def main(argv=None):
    started = time.monotonic()
    parser = build_parser(); args = parser.parse_args(argv)
    positives = (args.epochs, args.stop_after_epochs, args.max_seconds, args.batch_size, args.encoder_lr,
                 args.head_lr, args.grad_clip, args.threads, args.max_batch_mib, args.max_mapped_episodes,
                 args.model_memory_reserve_gib)
    if (any(not math.isfinite(v) or v <= 0 for v in positives) or args.epochs > 50
            or args.stop_after_epochs > args.epochs or args.stop_after_updates < 1
            or not 8 <= args.memory_reserve_gib <= 64 or not 0 < args.memory_check_seconds <= 10
            or not 0 <= args.focus_fraction <= 1
            or any(not math.isfinite(v) or v < 0 for v in (args.weight_decay, args.residual_penalty, args.rgb_cache_gib))):
        parser.error("Invalid bounded budget, optimizer, sampler or memory setting")
    if args.stage == "preflight" and (args.max_seconds > 300 or args.batch_size != 1 or args.stop_after_updates > 5):
        parser.error("Initial preflight is limited to 300 seconds, batch1, and five updates")
    if args.max_seconds > 1800:
        parser.error("Each full-finetune stage must fit within 1800 seconds")
    device = require_mps()
    nas = mounted_nas(args.nas_root)
    run = args.run_dir.expanduser().resolve()
    if not args.resume and (run.exists() or (nas / run.name).exists()):
        raise ValueError("Fresh full-finetune run must use new local/NAS paths")
    if args.resume and (not run.is_dir() or args.resume.resolve().parent != run):
        raise ValueError("Resume checkpoint must belong to this full-finetune run")
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    refs = {"initial_checkpoint": file_ref(args.initial_checkpoint), "teacher_checkpoint": file_ref(args.teacher_checkpoint),
            "teacher_quality": file_ref(args.teacher_quality_report), "evaluation_ledger": file_ref(args.evaluation_ledger),
            "train_caches": [file_ref(p) for p in args.train_cache], "validation_caches": [file_ref(p) for p in args.val_cache],
            "retention_views": [file_ref(p) for p in args.retention_view],
            "appearance_train_caches": [file_ref(p) for p in args.appearance_train_cache],
            "appearance_validation_caches": [file_ref(p) for p in args.appearance_val_cache]}
    if refs["initial_checkpoint"]["sha256"] != args.initial_checkpoint_sha256 or args.initial_checkpoint_sha256 != INITIALIZATION_SHA256:
        raise ValueError("Full finetune initialization must be the explicitly selected immutable best2")
    if refs["teacher_checkpoint"]["sha256"] != ORIGINAL_TEACHER_SHA256:
        raise ValueError("Full finetune distillation teacher must remain original4c")
    initial = torch.load(args.initial_checkpoint, map_location="cpu", weights_only=False)
    original = torch.load(args.teacher_checkpoint, map_location="cpu", weights_only=False)
    if initial.get("checkpoint_type") != "recovery-training" or initial.get("resumable") is not True:
        raise ValueError("Initialization requires an unedited memory-training checkpoint")
    ledger = load_evaluation_ledger(args.evaluation_ledger)
    guard = MemoryGuard(reserve_bytes=int(args.memory_reserve_gib * GIB), interval_seconds=args.memory_check_seconds,
                        baseline=checkpoint.get("memory", {}).get("baseline") if checkpoint else None)
    guard.preflight(int((2 * args.rgb_cache_gib + args.model_memory_reserve_gib) * GIB), stage="raw RGB full finetune")
    train, val, data_info = build_datasets(args, guard, original, refs)
    provenance = split_provenance({"teacher": original, "initializer": initial}, train, val, ledger)
    epoch_samples = int(train.base_epoch_samples)
    if epoch_samples < 1:
        raise ValueError("Full finetune epoch budget is empty")
    torch.set_num_threads(args.threads); torch.use_deterministic_algorithms(True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    model = FullFinetuneWaypointPlanner()
    initialize_from_memory_checkpoint(model, initial, checkpoint_sha256=refs["initial_checkpoint"]["sha256"],
                                      expected_sha256=args.initial_checkpoint_sha256)
    from .planner_model import MobileNetWaypointPlanner, load_planner_state
    teacher = MobileNetWaypointPlanner(pretrained=False); load_planner_state(teacher, original)
    teacher.requires_grad_(False); teacher.eval()
    if any(m["encoder_sha256"] != initial["model_metadata"]["encoder_sha256"] for m in data_info["manifests"]):
        raise ValueError("Original teacher cached feature encoder differs")
    groups, group_metadata = parameter_groups(model, encoder_lr=args.encoder_lr, head_lr=args.head_lr)
    teacher_hash = fingerprint(teacher.state_dict().items())
    identity = {"schema": TRAINER_SCHEMA, "model_contract": MODEL_CONTRACT, "references": refs, "source": source_identity(),
        "context_length": 128, "batch_size": args.batch_size, "epochs": args.epochs, "seed": args.seed,
        "threads": args.threads, "precision": "fp32", "batch_norm_running_stats": "frozen", "batch_norm_affine": "trainable",
        "optimizer": {"fresh_start": True, "encoder_lr": args.encoder_lr, "head_lr": args.head_lr,
                      "weight_decay": args.weight_decay, "groups": group_metadata},
        "objective": {"anchor_supervision": "frozen_original_parent_prediction",
                      "retention_supervision": "frozen_original_parent_prediction",
                      "dagger_supervision": "verified_new_teacher_valid_endpoints",
                      "teacher_input": "original_frozen_encoder_endpoint_features_only"},
        "train_source_weights": TRAIN_WEIGHTS, "validation_source_weights": VALIDATION_WEIGHTS,
        "residual_penalty": args.residual_penalty, "grad_clip": args.grad_clip, "focus_fraction": args.focus_fraction,
        "episode_balanced": True, "epoch_samples": epoch_samples, "appearance": data_info["appearance"],
        "teacher": data_info["teacher"], "teacher_state_sha256": teacher_hash,
        "raw_data": {"schema": "planner-full-finetune-raw-rgb-windows-v1", "train_manifest_hash": train.manifest_hash,
                     "validation_manifest_hash": val.manifest_hash, "train_raw_frame_refs": train.raw_frame_refs,
                     "validation_raw_frame_refs": val.raw_frame_refs},
        "environment_metadata": data_info["settings"], "contract_hash": data_info["contract_hash"], "seed_reservations": provenance,
        "preflight_full_context": args.stage == "preflight"}
    if checkpoint: check_resume(checkpoint, identity)
    if args.stop_after_epochs > (checkpoint["epoch"] if checkpoint else 0) + 5:
        raise ValueError("Each stage may complete at most five additional epochs")
    model.to(device=device, dtype=torch.float32); teacher.to(device=device, dtype=torch.float32)
    groups, _ = parameter_groups(model, encoder_lr=args.encoder_lr, head_lr=args.head_lr)
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    epoch, offset, updates, best, totals, origin_totals, previous = 0, 0, 0, None, {}, {}, 0.
    initial_components = component_fingerprints(model)
    fixed_buffers = fingerprint(model.named_buffers())
    evidence = {"initial_components": initial_components, "teacher_sha256": teacher_hash,
                "fixed_student_buffers_sha256": fixed_buffers, "optimizer_fresh_at_initialization": not optimizer.state,
                "epoch0_initialization_policy_equivalence": None, "gradient_evidence": {}, "observed_context_lengths": []}
    if checkpoint:
        restore_training_state(model, optimizer, checkpoint, device=device)
        epoch, offset, updates = checkpoint["epoch"], checkpoint["batch_offset"], checkpoint["optimizer_updates"]
        if not 0 <= epoch <= args.epochs or not 0 <= offset <= epoch_samples or updates < 0:
            raise ValueError("Full finetune resume counters are invalid")
        best, totals, origin_totals = checkpoint["best_validation_objective"], checkpoint["train_source_totals"], checkpoint["train_origin_totals"]
        previous = checkpoint["cumulative_wall_seconds"]; evidence = checkpoint["update_evidence"]
        initial_components = evidence["initial_components"]; fixed_buffers = evidence["fixed_student_buffers_sha256"]
        if evidence["teacher_sha256"] != teacher_hash:
            raise ValueError("Original full finetune teacher changed on resume")
    run.mkdir(parents=True, exist_ok=True)
    config = {key: str(v) if isinstance(v, Path) else [str(p) for p in v] if isinstance(v, list) else v for key, v in vars(args).items()}
    atomic_json(run / "config.json", config)
    atomic_json(run / "manifest.json", {"identity": identity, "simulator_only": True, "raw_RGB_student": True})
    metrics_path = run / "metrics.jsonl"
    if checkpoint and metrics_path.exists():
        rows = [json.loads(row) for row in metrics_path.read_text().splitlines() if row.strip()]
        metrics_path.write_text("".join(json.dumps(row) + "\n" for row in rows if row["epoch"] <= epoch))
    metrics_path.touch(exist_ok=True)
    from .checkpoint_mirror import CheckpointMirror
    mirror = CheckpointMirror(run, nas); archives = EpochArchives(run, nas, identity)
    preparation_seconds = time.monotonic() - started
    session_updates = 0; session_samples = 0; stopped = False
    def stop(_sig, _frame):
        nonlocal stopped
        stopped = True
    old_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    status = {"status": "running", "run_name": run.name, "model_contract": MODEL_CONTRACT, "device": device.type,
              "precision": "fp32", "simulator_only": True, "requested_epochs": args.epochs, "stage": args.stage,
              "preparation_seconds": preparation_seconds, "epoch_sample_budget": epoch_samples}
    def expired():
        return stopped or time.monotonic() - started >= args.max_seconds or session_updates >= args.stop_after_updates or epoch >= args.stop_after_epochs
    def update_evidence():
        if source_identity() != identity["source"]:
            raise RuntimeError("Full finetune source changed during this stage")
        if fingerprint(teacher.state_dict().items()) != teacher_hash:
            raise RuntimeError("Original distillation teacher changed")
        if fingerprint(model.named_buffers()) != fixed_buffers:
            raise RuntimeError("Frozen BN statistics or student normalization buffers changed")
        current = component_fingerprints(model)
        evidence.update(teacher_unchanged=True, fixed_student_buffers_unchanged=True, current_components=current,
            component_updates={key: value != initial_components[key] for key, value in current.items()},
            optimizer_updates=updates, optimizer_state_finite=all(
                not torch.is_tensor(v) or not v.is_floating_point() or bool(torch.isfinite(v).all())
                for s in optimizer.state.values() for v in s.values()))
    def write_status():
        status.update(completed_epochs=epoch, batch_offset=offset, optimizer_updates=updates, session_optimizer_updates=session_updates,
            timestamp_utc=datetime.now(timezone.utc).isoformat(), cumulative_wall_seconds=previous + time.monotonic() - started,
            actual_samples_this_partial_epoch=sum(v["samples"] for v in totals.values()),
            session_samples=session_samples,
            memory=guard.report(), nas_mirror=mirror.report(), epoch_archives=archives.report(), update_evidence=evidence)
        atomic_json(run / "heartbeat.json", status); atomic_json(run / "experiment.json", status)
    def save(name="latest.pt"):
        update_evidence()
        value = {"schema": CHECKPOINT_SCHEMA, "checkpoint_type": CHECKPOINT_TYPE, "resumable": True,
            "model_contract": MODEL_CONTRACT, "model": model.state_dict(), "model_metadata": model.parameter_metadata(),
            "identity": identity, "config": config, "optimizer": optimizer.state_dict(), "epoch": epoch, "completed_epochs": epoch,
            "batch_offset": offset, "optimizer_updates": updates, "best_validation_objective": best,
            "train_source_totals": totals, "train_origin_totals": origin_totals,
            "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
            "rng_mps": torch.mps.get_rng_state() if device.type == "mps" else None,
            "cumulative_wall_seconds": previous + time.monotonic() - started, "memory": guard.report(),
            "update_evidence": evidence, "environment_metadata": data_info["settings"], "contract_hash": data_info["contract_hash"],
            "source_commit": identity["source"]["git_revision"], **provenance}
        atomic_save(value, run / name)
        mirror.enqueue(run / name, metadata=tuple(run / p for p in ("config.json", "manifest.json", "metrics.jsonl", "heartbeat.json")))
        write_status()
    def tensors(dataset, ids):
        raw = tuple(torch.from_numpy(v).to(device) for v in dataset.batch(ids))
        features, states = dataset.endpoint_features(ids)
        target = frozen_teacher_prediction(teacher, torch.from_numpy(features).to(device), torch.from_numpy(states).to(device))
        return raw, target
    def order_for_epoch():
        order = train.epoch_order(args.seed + epoch, num_samples=epoch_samples, source_weights=TRAIN_WEIGHTS,
                                  episode_balanced=True, focus_fraction=args.focus_fraction)
        if args.stage == "preflight":
            # Deliberate real length128 windows, preserving each selected label;
            # this bounded probe is not presented as a full-recipe epoch.
            order = np.asarray([i for i in order if train.endpoints[i, 1] >= 127], dtype=np.int64)
            if not len(order): raise ValueError("Preflight requires genuine 128-observation training windows")
        return order
    try:
        write_status()
        while not expired():
            order = order_for_epoch()
            if offset > len(order): raise ValueError("Resume offset exceeds deterministic endpoint order")
            while offset < len(order) and not expired():
                guard.check(force=True, mps=torch.mps if device.type == "mps" else None)
                ids = order[offset:offset + args.batch_size]; batch, target = tensors(train, ids)
                if evidence["epoch0_initialization_policy_equivalence"] is None:
                    reference = ActionTemporalWaypointPlanner(context_length=128)
                    load_action_temporal_state(reference, initial); reference.to(device).eval(); model.eval()
                    with torch.no_grad():
                        rgb, states, actions, lengths, _ = batch
                        encoded = reference.encode_frames(rgb.reshape(-1, 224, 224, 3)).reshape(len(ids), 128, -1)
                        expected = reference.forward_features(encoded, states, actions, lengths)
                        actual = model(*batch[:4]); error = float((actual - expected).abs().max().cpu())
                    if error > 1e-5: raise RuntimeError("Epoch0 raw student does not match selected memory initialization")
                    evidence["epoch0_initialization_policy_equivalence"] = {"max_absolute_error": error, "tolerance": 1e-5,
                        "initial_checkpoint_sha256": refs["initial_checkpoint"]["sha256"], "samples": len(ids),
                        "context_lengths": batch[3].detach().cpu().tolist(), "raw_RGB": True}
                    del reference
                model.train(); optimizer.zero_grad(set_to_none=True)
                step_start = time.monotonic()
                loss, detail = objective(model, batch, train.source_labels(ids), target, args.residual_penalty)
                if not bool(torch.isfinite(loss)): raise FloatingPointError("Nonfinite full finetune loss")
                loss.backward(); grads = gradient_evidence(model)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                if device.type == "mps": torch.mps.synchronize()
                if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
                    raise FloatingPointError("Nonfinite full finetune student parameters")
                evidence["gradient_evidence"] = grads
                evidence["last_step_seconds"] = time.monotonic() - step_start
                evidence["observed_context_lengths"] = sorted(set(evidence["observed_context_lengths"]) | set(batch[3].detach().cpu().tolist()))
                rows = detail.detach().cpu().numpy(); accumulate(totals, train.source_labels(ids), rows)
                accumulate(origin_totals, train.origin_labels(ids), rows)
                offset += len(ids); updates += 1; session_updates += 1; session_samples += len(ids)
                guard.check(force=True, mps=torch.mps if device.type == "mps" else None)
                write_status()
            if offset < len(order) or expired(): break
            if args.stage == "preflight":
                # This order is a context-length probe, not the complete
                # recipe. Exhausting it never completes an epoch.
                break
            evaluations, appearance_evaluations = {}, {}
            model.eval()
            for begin in range(0, len(val), args.batch_size):
                if expired(): break
                ids = np.arange(begin, min(begin + args.batch_size, len(val)))
                batch, target = tensors(val, ids)
                with torch.no_grad(): _, detail = objective(model, batch, val.source_labels(ids), target, args.residual_penalty)
                rows = detail.detach().cpu().numpy(); labels = val.source_labels(ids); origins = val.origin_labels(ids)
                old = np.asarray(origins) != "new_dagger"
                accumulate(evaluations, np.asarray(labels)[old], rows[old])
                accumulate(appearance_evaluations, np.asarray(labels)[~old], rows[~old])
                guard.check(mps=torch.mps if device.type == "mps" else None)
            if expired(): break
            evaluated = reports(evaluations)
            if set(evaluated) != {"anchor", "dagger"}: raise ValueError("Incomplete old validation sources")
            score = sum(VALIDATION_WEIGHTS[k] * evaluated[k]["objective"] for k in VALIDATION_WEIGHTS)
            epoch += 1; offset = 0
            metric = {"epoch": epoch, "training_sources": reports(totals), "training_origins": reports(origin_totals),
                      "validation_sources": evaluated, "validation_appearance_sources": reports(appearance_evaluations),
                      "validation_objective": score, "optimizer_updates": updates, "sampler_audit": sampler_audit(train, order),
                      "training_source_weights": TRAIN_WEIGHTS, "validation_source_weights": VALIDATION_WEIGHTS}
            metric["training_objective"] = sum(TRAIN_WEIGHTS[k] * metric["training_sources"][k]["objective"] for k in TRAIN_WEIGHTS)
            with metrics_path.open("a") as stream: stream.write(json.dumps(metric, allow_nan=False) + "\n")
            totals, origin_totals = {}, {}
            if best is None or score < best: best = score; save("best.pt")
            save(); archives.snapshot(epoch); write_status()
        status["status"] = "interrupted" if stopped else "epoch_budget" if epoch >= args.stop_after_epochs else "update_budget" if session_updates >= args.stop_after_updates else "time_budget" if time.monotonic() - started >= args.max_seconds else "preflight_window_budget" if args.stage == "preflight" else "incomplete"
        save()
        status["nas_mirror"] = mirror.close(timeout_seconds=max(0., min(15., args.max_seconds - (time.monotonic() - started))))
        archives.close(timeout_seconds=max(0., min(15., args.max_seconds - (time.monotonic() - started)))); write_status()
        return 0 if epoch == args.epochs else 2
    except BaseException as error:
        status.update(status="memory_guard" if isinstance(error, MemoryGuardError) else "failed", error=f"{type(error).__name__}: {error}")
        # Nonfinite updates are never made resumable; preserve the last valid save.
        write_status(); mirror.close(timeout_seconds=5); archives.close(timeout_seconds=5)
        raise
    finally:
        for sig, previous_handler in old_handlers.items(): signal.signal(sig, previous_handler)
        train.close(); val.close()


if __name__ == "__main__":
    raise SystemExit(main())
