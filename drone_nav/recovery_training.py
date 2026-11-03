"""Bounded MPS recovery learning from verified DAgger and frozen-parent anchors.

Original demonstrations supply observation history, never teacher supervision:
their targets are the frozen parent's current prediction. Only verified new
DAgger endpoint labels supervise corrections. This is simulator-only learning.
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

from .action_temporal_model import (ActionTemporalWaypointPlanner, PARENT_MODEL_CONTRACT,
                                    load_action_temporal_state, model_contract)
from .memory_guard import GIB, MemoryGuard, MemoryGuardError
from .planner_training import atomic_json, source_identity
from .temporal_training import file_sha256, immutable_file, require_mps, tensor_fingerprint, verified_environment
from .training import atomic_save, mounted_nas

TRAINER_SCHEMA = "action-recovery-training-v1"
SEED_ALIASES = {
    "train_scene_seeds": ("train_scene_seeds", "reserved_train_scene_seeds", "train_used_scene_seeds"),
    "validation_scene_seeds": ("validation_scene_seeds", "reserved_validation_scene_seeds", "validation_used_scene_seeds", "eval_scene_seeds"),
    "reserved_test_scene_seeds": ("reserved_test_scene_seeds",),
    "retired_test_scene_seeds": ("retired_test_scene_seeds", "retired_test_seeds"),
    "development_scene_seeds": ("development_scene_seeds", "development_used_scene_seeds", "observed_test_scene_seeds", "previously_evaluated_test_scene_seeds"),
    "test_selection_scene_seeds": ("test_selection_scene_seeds", "test_selection_seeds", "selection_scene_seeds", "test_used_for_selection_scene_seeds"),
}


def load_evaluation_ledger(path: Path) -> dict:
    ledger = json.loads(path.read_text())
    allowed = {"development_scene_seeds", "test_selection_scene_seeds", "reserved_test_scene_seeds"}
    if not isinstance(ledger, dict) or set(ledger) - allowed:
        raise ValueError("Recovery evaluation ledger contains unknown reservation fields")
    for key, values in ledger.items():
        if not isinstance(values, list) or any(type(seed) is not int or seed < (1 if key == "reserved_test_scene_seeds" else 0) for seed in values):
            raise ValueError("Recovery evaluation ledger requires integer scene-seed lists")
    consumed = set(ledger.get("development_scene_seeds", [])) | set(ledger.get("test_selection_scene_seeds", []))
    if consumed & set(ledger.get("reserved_test_scene_seeds", [])):
        raise ValueError("Fresh reserved test scenes must be separate from consumed/development scenes")
    return ledger


def compact_reservations(*nodes) -> dict:
    """Extract all ancestral aliases without embedding their large metadata trees."""
    result = {key: set() for key in SEED_ALIASES}
    aliases = {alias: key for key, names in SEED_ALIASES.items() for alias in names}
    def walk(node):
        if isinstance(node, (list, tuple)):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for key, value in node.items():
                if key in aliases:
                    if not isinstance(value, (list, tuple)) or any(type(seed) is not int or seed < 0 for seed in value):
                        raise ValueError(f"Invalid ancestral seed reservation {key}")
                    result[aliases[key]].update(value)
                elif isinstance(value, (dict, list, tuple)):
                    walk(value)
    for node in nodes:
        walk(node)
    return {key: sorted(values) for key, values in result.items()}


def split_provenance(parent, train_data, val_data, ledger) -> dict:
    result = compact_reservations(parent, ledger)
    train = {int(e["seed"]) for e in train_data.episodes}
    val = {int(e["seed"]) for e in val_data.episodes}
    if train & val or train & set(result["validation_scene_seeds"]) or val & set(result["train_scene_seeds"]):
        raise ValueError("Recovery dataset crosses an ancestral training/validation split")
    # All tests observed during the preceding model search remain consumed.
    result["development_scene_seeds"] = sorted(set(result["development_scene_seeds"]) | set(range(600000, 600120)) |
                                               set(range(600200, 600280)) | set(range(650000, 650040)))
    result["test_selection_scene_seeds"] = sorted(set(result["test_selection_scene_seeds"]) | set(range(700000, 700120)))
    excluded = set().union(*(set(result[key]) for key in ("reserved_test_scene_seeds", "retired_test_scene_seeds",
                                                         "development_scene_seeds", "test_selection_scene_seeds")))
    if (train | val) & excluded:
        raise ValueError("Recovery dataset contains reserved/consumed evaluation seeds")
    result["train_scene_seeds"] = sorted(set(result["train_scene_seeds"]) | train)
    result["validation_scene_seeds"] = sorted(set(result["validation_scene_seeds"]) | val)
    result.update(train_used_scene_seeds=sorted(train), validation_used_scene_seeds=sorted(val),
                  train_used_scene_ids=sorted(train_data.scene_ids), validation_used_scene_ids=sorted(val_data.scene_ids))
    return result


def teacher_source_identity() -> dict:
    from . import recovery_teacher
    root = Path(__file__).parent
    return {"teacher_contract": recovery_teacher.TEACHER_CONTRACT,
            "teacher_source_sha256": file_sha256(Path(recovery_teacher.__file__)),
            "simulator_source_hashes": {name: file_sha256(root / name) for name in (
                "planner_sim.py", "scenes.py", "scene_suite.py", "outdoor_env.py")}}


def verify_teacher_quality(report: dict, manifests: list[dict], report_hash: str) -> dict:
    expected = teacher_source_identity()
    if (report.get("schema") != "recovery-teacher-quality-v1" or report.get("status") != "complete"
            or report.get("gate", {}).get("accepted") is not True):
        raise ValueError("Teacher quality report must be complete and explicitly accepted")
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("Teacher quality report source/contract differs from current teacher/simulator")
    cases = {case["case_id"]: case for case in report.get("cases", [])}
    required = report["gate"].get("required_case_ids")
    if (not isinstance(required, list) or not required or not set(required) <= set(cases)
            or not any(case.get("kind") == "actual_failure_prefix" for case in cases.values())
            or any(cases[key].get("result", {}).get("complete") is not True for key in required)):
        raise ValueError("Teacher quality report lacks completed required/actual-failure-prefix cases")
    gate_details = {}
    if report.get("gate_profile") is not None:
        profile = "bounded-safe-prefix-recovery-plus-unsafe-rejection-v1"
        gate = report["gate"]
        negatives = {case["case_id"]: case for case in report.get("negative_cases", [])}
        negative_required = gate.get("required_negative_case_ids", [])
        if (report["gate_profile"] != profile or len(cases) != len(report["cases"])
                or len(required) != len(set(required)) or len(required) != 51
                or gate.get("positive_required_cases") != 51 or gate.get("positive_successful_cases") != 51
                or any(cases[key]["result"].get("success") is not True or cases[key]["result"].get("collision") is not False
                       or cases[key]["result"].get("out_of_bounds") is not False for key in required)
                or len(negatives) != len(report.get("negative_cases", [])) or len(negative_required) != 2
                or len(set(negative_required)) != 2 or not set(negative_required) <= set(negatives)
                or gate.get("negative_required_cases") != 2 or gate.get("negative_passed_cases") != 2):
            raise ValueError("Teacher gate002 positive/negative profile counts or outcomes differ")
        for key in negative_required:
            case, result = negatives[key], negatives[key].get("result", {})
            if (case.get("kind") != "unsafe_origin_negative" or case.get("expected_invalid") is not True
                    or case.get("passed") is not True or result.get("planner_inferences") != 1
                    or result.get("stop_reason") != "unsafe_origin" or result.get("initial_routecost_m") is not None
                    or any(result.get(flag) is not False for flag in ("complete", "success", "collision", "out_of_bounds"))):
                raise ValueError("Teacher gate002 unsafe-origin negative did not reject immediately")
        prior = report.get("prior_report", {})
        if prior.get("gate_accepted") is not False or prior.get("preserved_unchanged") is not True:
            raise ValueError("Teacher gate002 must preserve the rejected prior quality report")
        prior_path, prior_sha = immutable_file(Path(prior["path"]), expected_sha256=prior["sha256"])
        if json.loads(prior_path.read_text()).get("gate", {}).get("accepted") is not False:
            raise ValueError("Teacher gate002 prior report must remain rejected")
        gate_details = {"gate_profile": profile, "positive_required_cases": 51, "negative_required_cases": 2,
                        "prior_report": {"path": str(prior_path), "sha256": prior_sha}}
    dagger = [m for m in manifests if m.get("source_name") == "dagger"]
    if not dagger or any(m.get("teacher_quality_report_sha256") != report_hash or any(
        m.get(key) != expected[key] for key in ("teacher_contract", "teacher_source_sha256")) for m in dagger):
        raise ValueError("DAgger cache teacher provenance differs from accepted quality report")
    return {**expected, "quality_report_sha256": report_hash, "required_case_count": len(required), **gate_details}


def objective(model, batch, labels, residual_penalty: float):
    """Return differentiable source-specific loss and per-example diagnostics.

The residual penalty is a configurable hypothesis in pre-tanh coordinates.
It applies only to DAgger; no clamp or edited ancestor is introduced.
"""
    features, states, actions, lengths, targets = batch
    if len(labels) != len(targets) or set(labels) - {"anchor", "dagger"}:
        raise ValueError("Recovery objective requires anchor/dagger labels for every example")
    components = model.forward_components(features, states, actions, lengths)
    prediction = components["prediction"].float()
    parent = components["parent_prediction"].detach().float()
    dagger = torch.tensor([name == "dagger" for name in labels], device=prediction.device)
    # Do not even construct an anchor error against old teacher labels. This
    # sanitization also makes NaN/ambiguous historical labels irrelevant.
    selected_targets = torch.where(dagger[:, None, None], targets.float(), parent)
    supervision = (prediction - selected_targets).square().mean(dim=(1, 2))
    parent_deviation = (prediction - parent).square().mean(dim=(1, 2))
    residual = components["logit_residual"].float().square().flatten(1).mean(dim=1)
    losses = supervision + residual_penalty * torch.where(dagger, residual, 0.)
    diagnostics = torch.stack((losses, supervision, parent_deviation, residual), dim=1)
    return losses.mean(), diagnostics


def accumulate(totals: dict, labels, rows: np.ndarray) -> None:
    for label in sorted(set(labels)):
        selected = rows[np.asarray(labels) == label]
        item = totals.setdefault(label, {"sums": [0., 0., 0., 0.], "samples": 0})
        item["sums"] = [a + float(b) for a, b in zip(item["sums"], selected.sum(axis=0, dtype=np.float64))]
        item["samples"] += len(selected)


def reports(totals: dict) -> dict:
    names = ("objective", "supervision_mse", "parent_deviation_mse", "logit_residual_l2")
    return {source: {"samples": values["samples"], **dict(zip(names, (v / values["samples"] for v in values["sums"])))}
            for source, values in totals.items() if values["samples"]}


def file_ref(path) -> dict:
    path, sha = immutable_file(Path(path))
    return {"path": str(path), "sha256": sha}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-checkpoint", required=True, type=Path)
    parser.add_argument("--train-cache", required=True, action="append", type=Path)
    parser.add_argument("--val-cache", required=True, action="append", type=Path)
    parser.add_argument("--teacher-quality-report", required=True, type=Path)
    parser.add_argument("--evaluation-ledger", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--nas-root", type=Path)
    parser.add_argument("--allow-local-smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--context-length", type=int, choices=(64, 128), default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--stop-after-epochs", type=int, default=5)
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-seconds", type=float, default=180)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.)
    parser.add_argument("--anchor-weight", type=float, default=.5)
    parser.add_argument("--focus-fraction", type=float, default=.5)
    parser.add_argument("--residual-penalty", type=float, default=0.)
    parser.add_argument("--max-resident-gib", type=float, default=12)
    parser.add_argument("--memory-reserve-gib", type=float, default=8)
    parser.add_argument("--model-memory-reserve-gib", type=float, default=4)
    parser.add_argument("--memory-check-seconds", type=float, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (not all(math.isfinite(v) and v > 0 for v in (args.epochs, args.stop_after_epochs, args.batch_size,
            args.max_seconds, args.learning_rate, args.grad_clip, args.max_resident_gib,
            args.model_memory_reserve_gib, args.threads)) or args.epochs > 50 or args.stop_after_epochs > args.epochs
            or any(not math.isfinite(v) or v < 0 for v in (args.weight_decay, args.residual_penalty))
            or not 0 < args.anchor_weight < 1 or not 0 <= args.focus_fraction <= 1
            or not 8 <= args.memory_reserve_gib <= 64 or not 0 < args.memory_check_seconds <= 10
            or (args.stop_after_updates is not None and args.stop_after_updates < 1)):
        parser.error("Invalid positive budget/rate, source/focus weight, regularization or memory guard setting")
    if not args.nas_root and not args.allow_local_smoke:
        parser.error("A mounted --nas-root is required unless --allow-local-smoke is explicit")
    if args.allow_local_smoke and (args.max_seconds > 180 or args.stop_after_epochs > 5):
        parser.error("Local smoke must be bounded to 180 seconds and at most five completed epochs")
    device = require_mps()
    nas = mounted_nas(args.nas_root) if args.nas_root else None
    run = args.run_dir.expanduser().resolve()
    if not args.resume and (run.exists() or (nas and (nas / run.name).exists())):
        raise ValueError("Refusing to overwrite an existing fresh local/NAS run")
    if args.resume and (not run.is_dir() or args.resume.resolve().parent != run):
        raise ValueError("Resume checkpoint must belong to this run directory")
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if checkpoint and (checkpoint.get("checkpoint_type") != "recovery-training" or checkpoint.get("resumable") is not True):
        raise ValueError("Only unedited recovery-training checkpoints can resume")
    if args.stop_after_epochs > (checkpoint["epoch"] if checkpoint else 0) + 5:
        raise ValueError("Each recovery invocation may complete at most five additional epochs before review")
    refs = {"parent": file_ref(args.parent_checkpoint), "teacher_quality": file_ref(args.teacher_quality_report),
            "evaluation_ledger": file_ref(args.evaluation_ledger),
            "train_caches": [file_ref(p) for p in args.train_cache], "validation_caches": [file_ref(p) for p in args.val_cache]}
    parent = torch.load(refs["parent"]["path"], map_location="cpu", weights_only=False)
    if parent.get("model_contract") != PARENT_MODEL_CONTRACT or parent.get("resumable") is False:
        raise ValueError("Recovery parent must be the unchanged original single-frame planner")
    ledger = load_evaluation_ledger(Path(refs["evaluation_ledger"]["path"]))
    if not set(range(700000, 700120)) <= set(ledger.get("development_scene_seeds", [])) | set(ledger.get("test_selection_scene_seeds", [])):
        raise ValueError("Evaluation ledger must explicitly record all consumed tests 700000..700119")
    report = json.loads(Path(refs["teacher_quality"]["path"]).read_text())
    guard = MemoryGuard(reserve_bytes=int(args.memory_reserve_gib * GIB), interval_seconds=args.memory_check_seconds,
                        baseline=checkpoint.get("memory", {}).get("baseline") if checkpoint else None)
    from .recovery_features import RecoverySequenceDataset, estimate_recovery_cache_bytes, validate_recovery_cache_splits
    train_manifests, val_manifests = validate_recovery_cache_splits(args.train_cache, args.val_cache)
    manifests = [*train_manifests, *val_manifests]
    settings, contract_hash = verified_environment(parent, manifests)
    teacher = verify_teacher_quality(report, manifests, refs["teacher_quality"]["sha256"])
    if any(m.get("parent_checkpoint_sha256") != refs["parent"]["sha256"] for m in manifests):
        raise ValueError("Recovery feature cache frozen parent differs")
    estimated = estimate_recovery_cache_bytes(args.train_cache) + estimate_recovery_cache_bytes(args.val_cache)
    headroom = guard.preflight(estimated + int(args.model_memory_reserve_gib * GIB), stage="recovery resident features")
    budget = min(int(args.max_resident_gib * GIB), max(0, headroom - int(args.model_memory_reserve_gib * GIB)))
    if estimated > budget:
        raise MemoryGuardError("Combined recovery features exceed the explicit resident RAM ceiling")
    train_data = RecoverySequenceDataset(args.train_cache, split="train", context_length=args.context_length,
        resident=True, max_ram_gib=budget / GIB, check_hashes=False, progress_callback=lambda _: guard.check())
    val_data = RecoverySequenceDataset(args.val_cache, split="validation", context_length=args.context_length,
        resident=True, max_ram_gib=(budget - train_data.resident_bytes) / GIB, check_hashes=False, progress_callback=lambda _: guard.check())
    provenance = split_provenance(parent, train_data, val_data, ledger)
    if set(train_data.source_names) != {"anchor", "dagger"} or set(val_data.source_names) != {"anchor", "dagger"}:
        raise ValueError("Both anchor and DAgger sources are required in each grouped split")
    weights = {"anchor": args.anchor_weight, "dagger": 1 - args.anchor_weight}
    identity = {"schema": TRAINER_SCHEMA, "model_contract": model_contract(args.context_length), "references": refs,
                "source": source_identity(), "teacher": teacher, "seed": args.seed, "epochs": args.epochs,
                "context_length": args.context_length, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay, "grad_clip": args.grad_clip, "threads": args.threads,
                "source_weights": weights, "focus_fraction": args.focus_fraction, "episode_balanced": True,
                "residual_penalty": args.residual_penalty, "anchor_supervision": "frozen_parent_prediction",
                "dagger_supervision": "verified_new_teacher_valid_endpoints", "precision": "fp32",
                "environment_metadata": settings, "contract_hash": contract_hash, "seed_reservations": provenance}
    if checkpoint and checkpoint.get("identity") != identity:
        raise ValueError("Recovery resume identity differs: source/parent/cache/teacher/ledger/objective changed")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    model = ActionTemporalWaypointPlanner(context_length=args.context_length)
    model.load_parent(parent, checkpoint_sha256=refs["parent"]["sha256"])
    if any(m.get("encoder_sha256") != model.parameter_metadata()["encoder_sha256"] for m in manifests):
        raise ValueError("Recovery cached encoder differs from the frozen parent")
    parent_fingerprint = tensor_fingerprint(model, trainable=False)
    if checkpoint:
        load_action_temporal_state(model, checkpoint)
        if tensor_fingerprint(model, trainable=False) != parent_fingerprint:
            raise ValueError("Recovery checkpoint changed the provided frozen parent")
    model.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=args.weight_decay)
    epoch, offset, updates, best, totals, previous_seconds = 0, 0, 0, None, {}, 0.
    learning_signal_batches = 0
    temporal_initial = tensor_fingerprint(model, trainable=True)
    if checkpoint:
        epoch, offset, updates = checkpoint["epoch"], checkpoint["batch_offset"], checkpoint["optimizer_updates"]
        if not 0 <= epoch <= args.epochs or not 0 <= offset <= len(train_data):
            raise ValueError("Invalid recovery checkpoint epoch/batch offset")
        best, totals, previous_seconds = checkpoint["best_validation_objective"], checkpoint["train_source_totals"], checkpoint["cumulative_wall_seconds"]
        temporal_initial = checkpoint["update_evidence"]["initial_temporal_sha256"]
        learning_signal_batches = checkpoint["learning_signal_batches"]
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        random.setstate(checkpoint["rng_python"])
        np.random.set_state(checkpoint["rng_numpy"])
        torch.set_rng_state(checkpoint["rng_torch"])
        if device.type == "mps":
            torch.mps.set_rng_state(checkpoint["rng_mps"])
    run.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else [str(p) for p in value] if isinstance(value, list) else value
              for key, value in vars(args).items()}
    atomic_json(run / "config.json", config)
    atomic_json(run / "manifest.json", {"identity": identity, "simulator_only": True, "train_samples": len(train_data),
                                        "validation_samples": len(val_data), "resident_bytes": train_data.resident_bytes + val_data.resident_bytes})
    metrics_path = run / "metrics.jsonl"
    if checkpoint and metrics_path.exists():
        rows = [json.loads(row) for row in metrics_path.read_text().splitlines() if row.strip()]
        metrics_path.write_text("".join(json.dumps(row) + "\n" for row in rows if row["epoch"] <= epoch))
    metrics_path.touch(exist_ok=True)
    mirror = None
    if nas:
        from .checkpoint_mirror import CheckpointMirror
        mirror = CheckpointMirror(run, nas)
    started, session_updates, stopped = time.monotonic(), 0, False
    status = {"status": "running", "model_contract": model.model_contract, "device": device.type,
              "run_name": run.name, "simulator_only": True, "precision": "fp32"}

    def expired():
        return stopped or time.monotonic() - started >= args.max_seconds or epoch >= args.stop_after_epochs or (
            args.stop_after_updates is not None and session_updates >= args.stop_after_updates)

    def write_status():
        status.update(completed_epochs=epoch, requested_epochs=args.epochs, batch_offset=offset,
                      optimizer_updates=updates, session_optimizer_updates=session_updates,
                      timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      cumulative_wall_seconds=previous_seconds + time.monotonic() - started, memory=guard.report())
        if mirror:
            status["nas_mirror"] = mirror.report()
        atomic_json(run / "heartbeat.json", status)
        atomic_json(run / "experiment.json", status)

    def diagnostic(stage):
        guard.check(force=True, mps=torch.mps if device.type == "mps" else None)
        with (run / "memory-diagnostics.jsonl").open("a") as stream:
            stream.write(json.dumps({"stage": stage, "optimizer_updates": updates,
                                     "timestamp_utc": datetime.now(timezone.utc).isoformat(), "snapshot": guard.latest}, allow_nan=False) + "\n")
        write_status()

    def save(name="latest.pt"):
        frozen = tensor_fingerprint(model, trainable=False)
        if frozen != parent_fingerprint:
            raise RuntimeError("Frozen recovery parent changed during training")
        temporal = tensor_fingerprint(model, trainable=True)
        value = {"model_contract": model.model_contract, "model": model.state_dict(), "model_metadata": model.parameter_metadata(),
                 "checkpoint_type": "recovery-training", "resumable": True, "identity": identity, "config": config,
                 "optimizer": optimizer.state_dict(), "epoch": epoch, "completed_epochs": epoch, "batch_offset": offset,
                 "optimizer_updates": updates, "best_validation_objective": best, "train_source_totals": totals,
                 "learning_signal_batches": learning_signal_batches,
                 "cumulative_wall_seconds": previous_seconds + time.monotonic() - started,
                 "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                 "rng_mps": torch.mps.get_rng_state() if device.type == "mps" else None, "memory": guard.report(),
                 "environment_metadata": settings, "contract_hash": contract_hash, "source_commit": identity["source"]["git_revision"],
                 "update_evidence": {"frozen_sha256": frozen, "frozen_unchanged": True,
                    "initial_temporal_sha256": temporal_initial, "temporal_sha256": temporal,
                    "temporal_updated": temporal != temporal_initial, "optimizer_updates": updates}, **provenance}
        atomic_save(value, run / name)
        write_status()
        if mirror:
            mirror.enqueue(run / name, metadata=tuple(run / p for p in ("config.json", "manifest.json", "metrics.jsonl", "heartbeat.json", "experiment.json")))

    def tensors(dataset, ids):
        return tuple(torch.from_numpy(a).to(device) for a in dataset.batch(ids))

    def stop(_sig, _frame):
        nonlocal stopped
        stopped = True
    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        diagnostic("training_start")
        while epoch < args.epochs and not expired():
            order = train_data.epoch_order(args.seed + epoch, source_weights=weights, episode_balanced=True, focus_fraction=args.focus_fraction)
            model.train()
            while offset < len(order) and not expired():
                guard.check(mps=torch.mps if device.type == "mps" else None)
                ids = order[offset:offset + args.batch_size]
                labels = train_data.source_labels(ids)
                optimizer.zero_grad(set_to_none=True)
                loss, detail = objective(model, tensors(train_data, ids), labels, args.residual_penalty)
                rows = detail.detach().cpu().numpy()
                if not np.isfinite(rows).all():
                    raise ValueError("Nonfinite recovery loss before optimizer update")
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                learning_signal_batches += int(bool((rows[:, 0] > 0).any()))
                accumulate(totals, labels, rows)
                offset += len(ids)
                updates += 1
                session_updates += 1
                diagnostic("after_update")
            if offset < len(order) or expired():
                break
            model.eval()
            validation, seen = {}, 0
            with torch.no_grad():
                for begin in range(0, len(val_data), args.batch_size):
                    if expired():
                        break
                    guard.check(mps=torch.mps if device.type == "mps" else None)
                    ids = np.arange(begin, min(begin + args.batch_size, len(val_data)))
                    _, detail = objective(model, tensors(val_data, ids), val_data.source_labels(ids), args.residual_penalty)
                    rows = detail.cpu().numpy()
                    if not np.isfinite(rows).all():
                        raise ValueError("Nonfinite recovery validation objective")
                    accumulate(validation, val_data.source_labels(ids), rows)
                    seen += len(ids)
                    write_status()
            if seen != len(val_data):
                break
            evaluations = reports(validation)
            if set(evaluations) != set(weights):
                raise ValueError("Validation lacks a usable anchor/DAgger source")
            score = sum(weights[name] * evaluations[name]["objective"] for name in weights)
            metric = {"epoch": epoch + 1, "training_sources": reports(totals), "validation_sources": evaluations,
                      "validation_objective": score, "validation_source_weights": weights,
                      "optimizer_updates": updates, "residual_penalty": args.residual_penalty,
                      "device": device.type, "precision": "fp32", "simulator_only": True}
            with metrics_path.open("a") as stream:
                stream.write(json.dumps(metric, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            epoch += 1
            offset, totals = 0, {}
            improved = best is None or score < best
            best = score if improved else best
            diagnostic("epoch_end")
            if improved:
                save("best.pt")
            save()
            print(json.dumps(metric), flush=True)
        status["status"] = "complete" if epoch == args.epochs else "interrupted" if stopped else "epoch_budget" if epoch >= args.stop_after_epochs else (
            "update_budget" if args.stop_after_updates is not None and session_updates >= args.stop_after_updates else "time_budget")
        diagnostic("training_end")
        save()
        if learning_signal_batches and tensor_fingerprint(model, trainable=True) == temporal_initial:
            raise RuntimeError("Recovery optimizer updates did not change temporal parameters")
        return 0 if epoch == args.epochs else 2
    except BaseException as error:
        status.update(status="memory_guard" if isinstance(error, MemoryGuardError) else "failed", error=f"{type(error).__name__}: {error}")
        optimizer.zero_grad(set_to_none=True)
        save()
        if isinstance(error, MemoryGuardError):
            return 3
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if mirror:
            status["nas_mirror"] = mirror.close(timeout_seconds=5)
        write_status()


if __name__ == "__main__":
    raise SystemExit(main())
