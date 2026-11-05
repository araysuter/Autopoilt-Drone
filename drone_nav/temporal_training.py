"""Bounded, resumable MPS training of cached-feature simulator memory heads.

The parent encoder and planner head remain frozen. A fresh run defaults to a
three-minute preflight; a longer experiment must be requested explicitly.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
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

from .memory_guard import GIB, MemoryGuard, MemoryGuardError
from .planner_training import atomic_json, source_identity
from .training import atomic_save, mounted_nas
from .temporal_model import MODEL_CONTRACT, PARENT_MODEL_CONTRACT, TemporalWaypointPlanner, load_temporal_state

TRAINER_SCHEMA = "temporal-cached-training-v1"
RUNTIME_CHECKPOINT_KEYS = {"model", "optimizer", "optimizer_state_dict", "scaler", "scheduler", "lr_scheduler"}


def checkpoint_metadata(saved: dict) -> dict:
    """Retain all JSON provenance, including nested edit ancestry, without runtime state."""
    def copy(value):
        if isinstance(value, dict):
            return {key: copy(item) for key, item in value.items()
                    if key not in RUNTIME_CHECKPOINT_KEYS and not key.startswith("rng_")}
        if isinstance(value, (list, tuple)):
            return [copy(item) for item in value]
        return deepcopy(value)
    metadata = copy(saved)
    # Checkpoints contain trusted local tensors, but ancestry must remain reviewable
    # JSON and must never smuggle optimizer/RNG tensors into a new run's identity.
    json.dumps(metadata, allow_nan=False)
    return metadata


def initialize_temporal_weights(model: nn.Module, saved: dict, *, environment_metadata: dict,
                                contract_hash: str) -> None:
    """Load only temporal weights after proving the supplied frozen parent is exact."""
    if saved.get("model_contract") != MODEL_CONTRACT or saved.get("checkpoint_type") not in (
        "temporal-training", "evaluation-only-weight-edit"
    ):
        raise ValueError("Temporal initialization requires a temporal-training or evaluation-only-weight-edit checkpoint")
    if saved.get("environment_metadata") != environment_metadata or saved.get("contract_hash") != contract_hash:
        raise ValueError("Temporal initialization environment metadata or contract hash differs")
    expected_metadata = model.parameter_metadata()
    if saved.get("model_metadata") != expected_metadata:
        raise ValueError("Temporal initialization model metadata differs from the supplied parent/contract")
    expected = model.state_dict()
    actual = saved.get("model")
    if not isinstance(actual, dict) or set(actual) != set(expected):
        raise ValueError("Temporal initialization model tensor names differ")
    trainable_names = {name for name, value in model.named_parameters() if value.requires_grad}
    for name, reference in expected.items():
        value = actual[name]
        if (not torch.is_tensor(value) or value.layout != torch.strided or value.dtype != reference.dtype
                or value.shape != reference.shape):
            raise ValueError(f"Temporal initialization tensor dtype/shape differs: {name}")
        if value.is_complex() or (value.is_floating_point() and not bool(torch.isfinite(value).all())):
            raise ValueError(f"Temporal initialization tensor is nonfinite/unsupported: {name}")
        if name not in trainable_names and not torch.equal(value.detach().cpu(), reference.detach().cpu()):
            raise ValueError(f"Temporal initialization frozen parent tensor differs: {name}")
    load_temporal_state(model, saved)
    if model.parameter_metadata() != expected_metadata:
        raise ValueError("Temporal initialization restored incompatible model metadata")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def immutable_file(path: Path, *, expected_sha256: str | None = None) -> tuple[Path, str]:
    path = Path(path).expanduser().resolve(strict=True)
    digest = file_sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Immutable initialization/ledger file changed: {path}")
    return path, digest


def evaluation_ledger(path: Path) -> dict:
    content = json.loads(path.read_text())
    keys = {"development_scene_seeds", "test_selection_scene_seeds"}
    if not isinstance(content, dict) or set(content) - keys:
        raise ValueError("Evaluation ledger must contain only development_scene_seeds/test_selection_scene_seeds")
    for key, values in content.items():
        if not isinstance(values, list) or any(type(seed) is not int or seed < 0 for seed in values):
            raise ValueError(f"Evaluation ledger {key} must be a list of nonnegative integer seeds")
    return content


def tensor_fingerprint(model: nn.Module, *, trainable: bool) -> str:
    """Include frozen buffers as well as parameters so BN changes cannot hide."""
    names = {name for name, value in model.named_parameters() if value.requires_grad}
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if (name in names) != trainable:
            continue
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def require_mps() -> torch.device:
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0").lower() not in ("0", "false", ""):
        raise ValueError("Disable PYTORCH_ENABLE_MPS_FALLBACK; silent CPU fallback is forbidden")
    if not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable: run temporal training on the Mac Studio")
    return torch.device("mps")


def verified_environment(parent: dict, cache_manifests: list[dict]) -> tuple[dict, str]:
    from .planner_sim import planner_settings
    settings = parent.get("environment_metadata")
    if not isinstance(settings, dict):
        raise ValueError("Parent checkpoint is missing environment_metadata")
    expected = planner_settings(settings.get("scene_suite", "outdoor-v1"))
    if settings != expected:
        raise ValueError("Parent environment metadata differs from the current simulator contract")
    contract_hash = hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if parent.get("contract_hash") != contract_hash or any(
        item.get("source_environment_metadata") != settings or item.get("source_contract_hash") != contract_hash
        for item in cache_manifests
    ):
        raise ValueError("Parent/cache environment metadata or contract hash differs")
    return settings, contract_hash


def source_labels(dataset, ids) -> list[str]:
    return [str(dataset.episodes[int(dataset.endpoints[int(i), 0])]["source_name"]) for i in ids]


def add_losses(totals: dict, labels: list[str], squared_errors: np.ndarray) -> None:
    for label in sorted(set(labels)):
        selected = squared_errors[np.asarray(labels) == label]
        previous = totals.setdefault(label, {"sum": 0.0, "elements": 0, "samples": 0})
        previous["sum"] += float(selected.sum(dtype=np.float64))
        previous["elements"] += int(selected.size)
        previous["samples"] += len(selected)


def loss_report(totals: dict) -> dict:
    return {name: {"mse": row["sum"] / row["elements"], "samples": row["samples"]}
            for name, row in totals.items() if row["elements"]}


def lineage(parent: dict, train_data, val_data, *, initialization=None, ledger=None) -> dict:
    """Propagate full parent reservations, including frames filtered from training."""
    fields = {key: parent[key] for key in (
        "train_scene_seeds", "validation_scene_seeds", "train_scene_ids", "validation_scene_ids",
        "reserved_train_scene_seeds", "reserved_validation_scene_seeds", "reserved_test_scene_seeds",
        "train_used_scene_seeds", "validation_used_scene_seeds", "retired_test_scene_seeds", "retired_test_seeds",
        "development_scene_seeds", "development_used_scene_seeds", "observed_test_scene_seeds",
        "test_selection_scene_seeds", "test_used_for_selection_scene_seeds", "initialization") if key in parent}
    fields["parent_provenance"] = checkpoint_metadata(parent)
    if initialization is not None:
        fields["temporal_initialization"] = initialization
    if ledger is not None:
        fields["evaluation_ledger"] = ledger
    ancestry = {"parent": fields["parent_provenance"], "initialization": initialization, "evaluation_ledger": ledger}
    actual_train = sorted({int(e["seed"]) for e in train_data.episodes})
    actual_val = sorted({int(e["seed"]) for e in val_data.episodes})
    def seeds(value, key):
        found = set()
        if isinstance(value, (list, tuple)):
            for item in value:
                found.update(seeds(item, key))
        if isinstance(value, dict):
            for name, item in value.items():
                if name == key:
                    if not isinstance(item, (list, tuple)) or any(type(seed) is not int or seed < 0 for seed in item):
                        raise ValueError(f"Invalid ancestral seed reservations: {key}")
                    found.update(item)
                elif isinstance(item, (dict, list, tuple)):
                    found.update(seeds(item, key))
        return found
    previous_train = set().union(*(seeds(ancestry, key) for key in (
        "train_scene_seeds", "reserved_train_scene_seeds", "train_used_scene_seeds")))
    previous_val = set().union(*(seeds(ancestry, key) for key in (
        "validation_scene_seeds", "reserved_validation_scene_seeds", "validation_used_scene_seeds", "eval_scene_seeds")))
    if previous_val.intersection(actual_train) or previous_train.intersection(actual_val):
        raise ValueError("Temporal cache training/validation seeds overlap an ancestral opposite split")
    reserved_test = seeds(ancestry, "reserved_test_scene_seeds") | set(range(700000, 700200))
    # Existing comparison tests and development tests never enter the learner.
    excluded = reserved_test | set(range(600000, 600120)) | set(range(600200, 600280)) | set(range(650000, 650040))
    development = set(range(600000, 600120)) | set(range(600200, 600280)) | set(range(650000, 650040))
    for key in ("development_scene_seeds", "development_used_scene_seeds", "observed_test_scene_seeds",
                "previously_evaluated_test_scene_seeds"):
        development |= seeds(ancestry, key)
    selection = set()
    for key in ("test_selection_scene_seeds", "test_selection_seeds", "selection_scene_seeds", "test_used_for_selection_scene_seeds"):
        selection |= seeds(ancestry, key)
    excluded |= development | selection | seeds(ancestry, "retired_test_scene_seeds") | seeds(ancestry, "retired_test_seeds")
    if excluded.intersection(actual_train + actual_val):
        raise ValueError("Temporal cache contains reserved evaluation/development seeds")
    fields.update(train_used_scene_seeds=actual_train, validation_used_scene_seeds=actual_val,
                  train_used_scene_ids=sorted(train_data.scene_ids), validation_used_scene_ids=sorted(val_data.scene_ids),
                  reserved_train_scene_seeds=sorted(previous_train | set(actual_train)),
                  reserved_validation_scene_seeds=sorted(previous_val | set(actual_val)),
                  reserved_test_scene_seeds=sorted(reserved_test), development_scene_seeds=sorted(development),
                  test_selection_scene_seeds=sorted(selection))
    return fields


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--parent-checkpoint", required=True, type=Path)
    result.add_argument("--train-cache", action="append", required=True, type=Path)
    result.add_argument("--val-cache", action="append", required=True, type=Path)
    result.add_argument("--run-dir", required=True, type=Path)
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--init-temporal-checkpoint", type=Path,
                      help="Fresh run: verified temporal weights only; reset optimizer/RNG/counters")
    result.add_argument("--evaluation-ledger", type=Path,
                        help="Immutable JSON development/test-selection seed provenance; never a model input")
    result.add_argument("--epochs", type=int, default=1)
    result.add_argument("--batch-size", type=int, default=512)
    result.add_argument("--max-seconds", type=float, default=180)
    result.add_argument("--stop-after-updates", type=int, help="Per-invocation preflight stop; leaves an exactly resumable checkpoint")
    result.add_argument("--learning-rate", type=float, default=1e-3)
    result.add_argument("--weight-decay", type=float, default=1e-4)
    result.add_argument("--grad-clip", type=float, default=1)
    result.add_argument("--original-weight", type=float, default=.75)
    result.add_argument("--no-episode-balance", action="store_true", help="Explicit source-weighted uniform-frame sampling instead of equal episode weights")
    result.add_argument("--max-resident-gib", type=float, default=12)
    result.add_argument("--memory-reserve-gib", type=float, default=8)
    result.add_argument("--model-memory-reserve-gib", type=float, default=2)
    result.add_argument("--memory-check-seconds", type=float, default=5)
    result.add_argument("--seed", type=int, default=17)
    result.add_argument("--threads", type=int, default=4)
    result.add_argument("--nas-root", type=Path)
    result.add_argument("--allow-local-smoke", action="store_true")
    return result


def main(argv=None) -> int:
    cli = parser()
    args = cli.parse_args(argv)
    positives = (args.epochs, args.batch_size, args.max_seconds, args.learning_rate, args.grad_clip,
                 args.max_resident_gib, args.model_memory_reserve_gib, args.threads)
    if not all(math.isfinite(v) and v > 0 for v in positives) or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        cli.error("Epochs, batch, rates, time and memory limits must be positive; weight decay nonnegative")
    if not 0 < args.original_weight < 1 or not 8 <= args.memory_reserve_gib <= 64 or not 0 < args.memory_check_seconds <= 10:
        cli.error("Original weight must be (0,1), reserve 8..64 GiB and memory checks (0,10] seconds")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        cli.error("--stop-after-updates must be positive")
    if not args.nas_root and not args.allow_local_smoke:
        cli.error("--nas-root is required unless --allow-local-smoke is explicit")
    if args.allow_local_smoke and (args.epochs > 2 or args.max_seconds > 180):
        cli.error("Local preflights are limited to two epochs and 180 seconds")
    device = require_mps()
    nas = mounted_nas(args.nas_root) if args.nas_root else None
    run = args.run_dir.expanduser().resolve()
    if not args.resume and run.exists():
        raise ValueError(f"Refusing to overwrite existing fresh run {run}")
    if args.resume and (not run.is_dir() or args.resume.resolve().parent != run):
        raise ValueError("Resume checkpoint must belong to the existing --run-dir")
    if nas and not args.resume and (nas / run.name).exists():
        raise ValueError("Refusing to overwrite existing NAS run")
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if checkpoint and (checkpoint.get("resumable") is False or checkpoint.get("checkpoint_type") == "evaluation-only-weight-edit"):
        raise ValueError("Evaluation-only weight edits are not resumable training checkpoints")
    initialization, initial_weights = None, None
    if args.init_temporal_checkpoint:
        init_path, init_hash = immutable_file(args.init_temporal_checkpoint)
        initial_weights = torch.load(init_path, map_location="cpu", weights_only=False)
        immutable_file(init_path, expected_sha256=init_hash)
        initialization = {"checkpoint": str(init_path), "checkpoint_sha256": init_hash,
                          "mode": "weights_only_fresh_optimizer_rng_counters",
                          "source_checkpoint_metadata": checkpoint_metadata(initial_weights)}
    elif checkpoint and checkpoint.get("identity", {}).get("initialization") is not None:
        initialization = checkpoint["identity"]["initialization"]
        immutable_file(Path(initialization["checkpoint"]), expected_sha256=initialization["checkpoint_sha256"])
    ledger = None
    old_ledger = checkpoint.get("identity", {}).get("evaluation_ledger") if checkpoint else None
    ledger_path = args.evaluation_ledger or (Path(old_ledger["path"]) if old_ledger else None)
    if ledger_path:
        ledger_path, ledger_hash = immutable_file(ledger_path,
            expected_sha256=old_ledger["sha256"] if old_ledger else None)
        ledger = {"path": str(ledger_path), "sha256": ledger_hash, "content": evaluation_ledger(ledger_path)}
        immutable_file(ledger_path, expected_sha256=ledger_hash)
    if checkpoint and ledger != old_ledger:
        raise ValueError("Resume evaluation ledger identity differs")
    parent_hash = file_sha256(args.parent_checkpoint)
    parent = torch.load(args.parent_checkpoint, map_location="cpu", weights_only=False)
    if parent.get("model_contract") != PARENT_MODEL_CONTRACT:
        raise ValueError("Parent must use the frozen single-frame planner contract")
    if parent.get("resumable") is False or parent.get("checkpoint_type") == "evaluation-only-weight-edit":
        raise ValueError("Evaluation-only weight edits cannot initialize training")
    guard = MemoryGuard(reserve_bytes=int(args.memory_reserve_gib * GIB),
                        interval_seconds=args.memory_check_seconds,
                        baseline=checkpoint.get("memory", {}).get("baseline") if checkpoint else None)
    from .temporal_data import TemporalSequenceDataset, estimate_cache_bytes, validate_cache_splits
    train_manifests, val_manifests = validate_cache_splits(args.train_cache, args.val_cache)
    environment_metadata, contract_hash = verified_environment(parent, [*train_manifests, *val_manifests])
    for item in (*train_manifests, *val_manifests):
        if item.get("parent_checkpoint_sha256") != parent_hash:
            raise ValueError("Feature cache parent checkpoint differs from the requested parent")
    estimated = estimate_cache_bytes(args.train_cache) + estimate_cache_bytes(args.val_cache)
    available = guard.preflight(estimated + int(args.model_memory_reserve_gib * GIB), stage="temporal feature cache loading")
    budget = min(int(args.max_resident_gib * GIB), max(0, available - int(args.model_memory_reserve_gib * GIB)))
    if estimated > budget:
        raise MemoryGuardError(f"Combined feature caches need {estimated / GIB:.2f} GiB; ceiling {budget / GIB:.2f} GiB")
    train_data = TemporalSequenceDataset(args.train_cache, split="train", resident=True, max_ram_gib=budget / GIB,
                                         check_hashes=False, progress_callback=lambda _: guard.check())
    guard.check(force=True)
    val_data = TemporalSequenceDataset(args.val_cache, split="validation", resident=True,
                                       max_ram_gib=(budget - train_data.resident_bytes) / GIB, check_hashes=False,
                                       progress_callback=lambda _: guard.check())
    guard.check(force=True)
    provenance = lineage(parent, train_data, val_data, initialization=initialization, ledger=ledger)
    weights = {name: (args.original_weight if name.startswith("original_") else 1 - args.original_weight)
               for name in train_data.source_names}
    if set(weights) - {"original_train", "corrective_train"}:
        raise ValueError("Training sources must be original_train/corrective_train for explicit 75/25 sampling")
    identity = {"schema": TRAINER_SCHEMA, "model_contract": MODEL_CONTRACT,
                "parent_model_contract": PARENT_MODEL_CONTRACT, "parent_checkpoint_sha256": parent_hash,
                "train_cache_manifest_hash": train_data.manifest_hash, "validation_cache_manifest_hash": val_data.manifest_hash,
                "cache_provenance": {"train": train_manifests, "validation": val_manifests},
                "source": source_identity(), "seed": args.seed, "epochs": args.epochs,
                "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay, "grad_clip": args.grad_clip, "threads": args.threads,
                "source_weights": weights, "sampler": "source-weighted-episode-balanced-shuffled-cycles-v1",
                "episode_balanced": not args.no_episode_balance,
                "environment_metadata": environment_metadata, "contract_hash": contract_hash,
                "precision": "fp32", "device": device.type, "lineage": provenance}
    if initialization is not None:
        identity["initialization"] = initialization
    if ledger is not None:
        identity["evaluation_ledger"] = ledger
    if checkpoint and checkpoint.get("identity") != identity:
        raise ValueError("Resume identity differs: parent/cache/source/model or training configuration changed")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    model = TemporalWaypointPlanner()
    model.load_parent(parent, checkpoint_sha256=parent_hash)
    if any(item.get("encoder_sha256") != model.parameter_metadata()["encoder_sha256"]
           for item in (*train_manifests, *val_manifests)):
        raise ValueError("Cache encoder hash differs from frozen parent encoder")
    if initial_weights is not None:
        initialize_temporal_weights(model, initial_weights, environment_metadata=environment_metadata,
                                    contract_hash=contract_hash)
    if checkpoint:
        load_temporal_state(model, checkpoint)
    model.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.learning_rate, weight_decay=args.weight_decay)
    epoch, batch_offset, updates, best = 0, 0, 0, None
    train_totals = {}
    previous_seconds = 0.0
    frozen_initial = tensor_fingerprint(model, trainable=False)
    temporal_initial = tensor_fingerprint(model, trainable=True)
    if checkpoint:
        epoch, batch_offset, updates = checkpoint["epoch"], checkpoint["batch_offset"], checkpoint["optimizer_updates"]
        if not 0 <= epoch <= args.epochs or not 0 <= batch_offset <= len(train_data):
            raise ValueError("Invalid checkpoint epoch/batch offset")
        best, train_totals = checkpoint["best_eval_mse"], checkpoint["train_source_totals"]
        previous_seconds = checkpoint["cumulative_wall_seconds"]
        optimizer.load_state_dict(checkpoint["optimizer"])
        for item in optimizer.state.values():
            for key, value in item.items():
                if torch.is_tensor(value):
                    item[key] = value.to(device)
        random.setstate(checkpoint["rng_python"])
        np.random.set_state(checkpoint["rng_numpy"])
        torch.set_rng_state(checkpoint["rng_torch"])
        if device.type == "mps":
            torch.mps.set_rng_state(checkpoint["rng_mps"])
        frozen_initial = checkpoint["update_evidence"]["initial_frozen_sha256"]
        temporal_initial = checkpoint["update_evidence"]["initial_temporal_sha256"]
        if tensor_fingerprint(model, trainable=False) != frozen_initial:
            raise ValueError("Frozen parent differs from the original run")
    run.mkdir(parents=True, exist_ok=True)
    config = {key: str(v) if isinstance(v, Path) else [str(p) for p in v] if isinstance(v, list) else v
              for key, v in vars(args).items()}
    if initialization is not None:
        config["init_temporal_checkpoint"] = initialization["checkpoint"]
        config["init_temporal_checkpoint_sha256"] = initialization["checkpoint_sha256"]
    if ledger is not None:
        config["evaluation_ledger"] = ledger["path"]
        config["evaluation_ledger_sha256"] = ledger["sha256"]
    atomic_json(run / "config.json", config)
    atomic_json(run / "manifest.json", {"identity": identity, "simulator_only": True,
                                        "train_samples": len(train_data), "validation_samples": len(val_data),
                                        "resident_bytes": train_data.resident_bytes + val_data.resident_bytes})
    metrics = run / "metrics.jsonl"
    if checkpoint and metrics.exists():
        rows = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        metrics.write_text("".join(json.dumps(r) + "\n" for r in rows if r["epoch"] <= epoch))
    metrics.touch(exist_ok=True)
    mirror = None
    if nas:
        from .checkpoint_mirror import CheckpointMirror
        mirror = CheckpointMirror(run, nas)
    started = time.monotonic()
    session_updates = 0
    stopped = False
    status = {"status": "running", "device": device.type, "simulator_only": True,
              "model_contract": MODEL_CONTRACT, "run_name": run.name, "precision": "fp32"}

    def expired():
        return stopped or time.monotonic() - started >= args.max_seconds or (
            args.stop_after_updates is not None and session_updates >= args.stop_after_updates)

    def write_status():
        status.update(completed_epochs=epoch, requested_epochs=args.epochs, batch_offset=batch_offset,
                      optimizer_updates=updates, session_optimizer_updates=session_updates,
                      timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      cumulative_wall_seconds=previous_seconds + time.monotonic() - started,
                      memory=guard.report())
        if mirror:
            status["nas_mirror"] = mirror.report()
        atomic_json(run / "heartbeat.json", status)
        atomic_json(run / "experiment.json", status)

    def diagnostic(stage):
        guard.check(force=True, mps=torch.mps if device.type == "mps" else None)
        row = {"stage": stage, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "optimizer_updates": updates, "snapshot": guard.latest, "baseline": guard.baseline}
        with (run / "memory-diagnostics.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
        write_status()

    def save(name="latest.pt"):
        if initialization is not None:
            immutable_file(Path(initialization["checkpoint"]), expected_sha256=initialization["checkpoint_sha256"])
        if ledger is not None:
            immutable_file(Path(ledger["path"]), expected_sha256=ledger["sha256"])
        frozen_now = tensor_fingerprint(model, trainable=False)
        temporal_now = tensor_fingerprint(model, trainable=True)
        if frozen_now != frozen_initial:
            raise RuntimeError("Frozen parent tensors changed during temporal training")
        evidence = {"initial_frozen_sha256": frozen_initial, "frozen_sha256": frozen_now,
                    "frozen_unchanged": True, "initial_temporal_sha256": temporal_initial,
                    "temporal_sha256": temporal_now, "temporal_updated": temporal_now != temporal_initial,
                    "optimizer_updates": updates}
        value = {"model_contract": MODEL_CONTRACT, "model": model.state_dict(),
                 "checkpoint_type": "temporal-training", "resumable": True,
                 "model_metadata": model.parameter_metadata(), "identity": identity, "config": config,
                 "environment_metadata": environment_metadata, "contract_hash": contract_hash,
                 "optimizer": optimizer.state_dict(), "epoch": epoch, "completed_epochs": epoch,
                 "batch_offset": batch_offset, "optimizer_updates": updates, "best_eval_mse": best,
                 "train_source_totals": train_totals, "update_evidence": evidence,
                 "cumulative_wall_seconds": previous_seconds + time.monotonic() - started,
                 "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                 "rng_torch": torch.get_rng_state(), "rng_mps": torch.mps.get_rng_state() if device.type == "mps" else None,
                 "memory": guard.report(), "source_commit": identity["source"]["git_revision"], **provenance}
        atomic_save(value, run / name)
        write_status()
        if mirror:
            mirror.enqueue(run / name, metadata=tuple(run / p for p in (
                "config.json", "manifest.json", "metrics.jsonl", "heartbeat.json", "experiment.json")))

    def tensors(dataset, ids):
        return tuple(torch.from_numpy(a).to(device) for a in dataset.batch(ids))

    def stop(_sig, _frame):
        nonlocal stopped
        stopped = True
    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        diagnostic("training_start")
        while epoch < args.epochs and not expired():
            # Order is a pure function of epoch and seed; offset and sums are checkpointed.
            order = train_data.epoch_order(args.seed + epoch, source_weights=weights,
                                           episode_balanced=not args.no_episode_balance)
            model.train()
            while batch_offset < len(order) and not expired():
                guard.check(mps=torch.mps if device.type == "mps" else None)
                ids = order[batch_offset:batch_offset + args.batch_size]
                features, states, lengths, targets = tensors(train_data, ids)
                optimizer.zero_grad(set_to_none=True)
                predictions = model.forward_features(features, states, lengths)
                squared = (predictions.float() - targets.float()).square()
                loss = squared.mean()
                observed = squared.detach().cpu().numpy()
                if not np.isfinite(observed).all():
                    raise ValueError("Nonfinite training loss before optimizer update")
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                add_losses(train_totals, source_labels(train_data, ids), observed)
                batch_offset += len(ids)
                updates += 1
                session_updates += 1
                diagnostic("after_update")
            if batch_offset < len(order) or expired():
                break
            model.eval()
            validation = {}
            seen = 0
            with torch.no_grad():
                for offset in range(0, len(val_data), args.batch_size):
                    if expired():
                        break
                    guard.check(mps=torch.mps if device.type == "mps" else None)
                    ids = np.arange(offset, min(offset + args.batch_size, len(val_data)))
                    features, states, lengths, targets = tensors(val_data, ids)
                    squared = (model.forward_features(features, states, lengths).float() - targets.float()).square().cpu().numpy()
                    if not np.isfinite(squared).all():
                        raise ValueError("Nonfinite validation loss")
                    add_losses(validation, source_labels(val_data, ids), squared)
                    seen += len(ids)
                    write_status()
            if seen != len(val_data):
                break  # Resume redoes validation from its beginning; no optimizer state changes.
            evaluation = sum(v["sum"] for v in validation.values()) / sum(v["elements"] for v in validation.values())
            metric = {"epoch": epoch + 1, "train_mse": sum(v["sum"] for v in train_totals.values()) / sum(v["elements"] for v in train_totals.values()),
                      "eval_mse": evaluation, "training_sources": loss_report(train_totals),
                      "validation_sources": loss_report(validation), "optimizer_updates": updates,
                      "device": device.type, "precision": "fp32", "simulator_only": True}
            with metrics.open("a") as stream:
                stream.write(json.dumps(metric, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            epoch += 1
            batch_offset, train_totals = 0, {}
            improved = best is None or evaluation < best
            best = evaluation if improved else best
            diagnostic("epoch_end")
            if improved:
                save("best.pt")
            save()
            print(json.dumps(metric), flush=True)
        status["status"] = "complete" if epoch == args.epochs else "interrupted" if stopped else "update_budget" if (
            args.stop_after_updates is not None and session_updates >= args.stop_after_updates) else "time_budget"
        diagnostic("training_end")
        save()
        if updates and not status.get("error") and tensor_fingerprint(model, trainable=True) == temporal_initial:
            raise RuntimeError("Optimizer updates did not change temporal parameters")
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
