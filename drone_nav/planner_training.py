"""Resumable simulator-only MobileNet planner training on the Studio MPS device."""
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
import subprocess
import tempfile
import threading
import time

import numpy as np
import torch
from torch import nn

from .training import atomic_save, mounted_nas
from .memory_guard import GIB, MemoryGuard, MemoryGuardError
from .planner_precision import precision_context, validate_precision

MODEL_CONTRACT = "mobilenetv3large224-state13-world-waypoints3-v1"
TRAINER_SCHEMA = "planner-training-v1"


def source_identity() -> dict:
    """Record the Git revision and actual relevant source, including uncommitted edits."""
    root = Path(__file__).resolve().parent.parent
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    return {"git_revision": result.stdout.strip() if result.returncode == 0 else None,
            "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted((root / "drone_nav").glob("*.py"))}}


def atomic_json(destination: Path, value: dict) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".metadata-", dir=destination.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, default=str, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_pair(train_path: Path, val_path: Path, *, check_hashes: bool = True) -> tuple[dict, dict]:
    from .planner_data import validate_manifest
    train = validate_manifest(train_path, check_hashes=check_hashes)
    val = validate_manifest(val_path, check_hashes=check_hashes)
    if train.get("split") != "train" or val.get("split") != "validation":
        raise ValueError("Expected train and validation manifest splits")
    for manifest in (train, val):
        if manifest.get("contract") != MODEL_CONTRACT:
            raise ValueError("Incompatible planner dataset contract")
        if not manifest.get("episodes"):
            raise ValueError("Planner datasets must contain episodes")
    for key in ("seed", "scene_id"):
        if {episode[key] for episode in train["episodes"]} & {episode[key] for episode in val["episodes"]}:
            raise ValueError(f"Training and validation {key} sets overlap")
    if {episode["family"] for episode in train["episodes"]} != {episode["family"] for episode in val["episodes"]}:
        raise ValueError("Training and validation family coverage differs")
    return train, val


def shard_fingerprint(path: Path, manifest: dict) -> dict:
    """Catch shard replacement or writes between epochs without rehashing huge RGB files."""
    result = {}
    for episode in manifest["episodes"]:
        for key in ("frames", "states", "targets", "timestamps", "expert_valid", "expert_status"):
            if key in episode:
                shard = path.resolve().parent / episode[key]
                stat = shard.stat()
                result[str(shard)] = [stat.st_size, stat.st_mtime_ns, stat.st_ino]
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--val-data", type=Path)
    parser.add_argument("--dataset-plan", type=Path, help="Named immutable sources and sampling weights")
    parser.add_argument("--init-checkpoint", type=Path, help="Weights only into a fresh run")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--stop-after-epochs", type=int, help="Operational completed-epoch stop; resume keeps the original requested epochs")
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fine-tune-blocks", type=int, default=3)
    parser.add_argument("--head-learning-rate", type=float, default=1e-3)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=float, default=14400)
    parser.add_argument("--checkpoint-seconds", type=float, default=60, help="Periodic local checkpoint interval; 0 saves at epoch/end/stop only")
    parser.add_argument("--heartbeat-seconds", type=float, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--nas-root", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--exclude-failed-experts", action="store_true",
                        help="Explicitly exclude failed expert episodes; retain all corrective episodes and original data")
    parser.add_argument("--data-residency", choices=("mmap", "ram", "compressed-ram"), default="mmap")
    parser.add_argument("--max-resident-gib", type=float, help="Combined train/validation resident-data ceiling; never a fallback")
    parser.add_argument("--memory-guard", action="store_true", help="Also monitor macOS memory for the default mmap path")
    parser.add_argument("--memory-reserve-gib", type=float, default=12)
    parser.add_argument("--model-memory-reserve-gib", type=float, default=8,
                        help="Additional model/batch headroom retained during dataset loading")
    parser.add_argument("--memory-check-seconds", type=float, default=5)
    parser.add_argument("--max-compressor-growth-gib", type=float, default=1,
                        help="Explicit compressor-growth ceiling from original memory baseline; never relaxes swap/reserve guards")
    parser.add_argument("--no-pretrained", action="store_true", help="Explicit scratch initialization; never download weights")
    parser.add_argument("--allow-local-smoke", action="store_true")
    parser.add_argument("--allow-cpu-smoke", action="store_true", help="Explicit tiny CPU test only; real training requires MPS")
    args = parser.parse_args(argv)
    positive = (args.epochs, args.batch_size, args.fine_tune_blocks, args.head_learning_rate,
                args.backbone_learning_rate, args.grad_clip, args.max_seconds,
                args.heartbeat_seconds, args.threads)
    if (not all(math.isfinite(value) and value > 0 for value in positive) or args.warmup_epochs < 0 or args.weight_decay < 0
            or not math.isfinite(args.checkpoint_seconds) or args.checkpoint_seconds < 0):
        parser.error("Epochs, batch, rates, clipping and time limits must be positive; warmup and weight decay nonnegative")
    if args.stop_after_epochs is not None and not 1 <= args.stop_after_epochs <= args.epochs:
        parser.error("--stop-after-epochs must be positive and no larger than --epochs")
    if not math.isfinite(args.max_compressor_growth_gib) or not 0 < args.max_compressor_growth_gib <= 16:
        parser.error("--max-compressor-growth-gib must be finite and in (0,16]")
    if bool(args.dataset_plan) == bool(args.train_data or args.val_data) or (not args.dataset_plan and not (args.train_data and args.val_data)):
        parser.error("Choose --dataset-plan or both --train-data and --val-data")
    if args.resume and args.init_checkpoint:
        parser.error("--resume and --init-checkpoint are mutually exclusive")
    if args.heartbeat_seconds > 60:
        parser.error("Heartbeat interval must be at most 60 seconds")
    if (not 8 <= args.memory_reserve_gib <= 64 or not 1 <= args.model_memory_reserve_gib <= 64
            or not 0 < args.memory_check_seconds <= 10
            or (args.max_resident_gib is not None and (not math.isfinite(args.max_resident_gib) or args.max_resident_gib <= 0))):
        parser.error("Memory reserve must be 8..64 GiB, model reserve 1..64 GiB, checks 0..10s, resident ceiling positive")
    if not args.nas_root and not args.allow_local_smoke:
        parser.error("--nas-root is required unless --allow-local-smoke is explicit")
    if args.allow_local_smoke or args.allow_cpu_smoke:
        if args.epochs > 2 or args.max_seconds > 60:
            parser.error("Explicit smoke runs are limited to two epochs and 60 seconds")
    if args.allow_cpu_smoke and not args.no_pretrained:
        parser.error("CPU smoke requires --no-pretrained; pretrained training belongs on Studio MPS")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0").lower() not in ("0", "false", ""):
        parser.error("Disable PYTORCH_ENABLE_MPS_FALLBACK: silent CPU fallback is forbidden")
    if not args.allow_cpu_smoke and not torch.backends.mps.is_available():
        parser.error("MPS unavailable: run training on the Mac Studio; no automatic device fallback")
    device = torch.device("cpu" if args.allow_cpu_smoke else "mps")
    validate_precision(args.precision, device.type)
    nas = mounted_nas(args.nas_root) if args.nas_root else None
    run = args.run_dir.expanduser().resolve()
    if not args.resume and run.exists():
        parser.error(f"Refusing to overwrite existing fresh run {run}")
    if args.resume and (not run.is_dir() or args.resume.resolve().parent != run):
        parser.error("Resume checkpoint must belong to the existing --run-dir")
    if nas and not args.resume and (nas / run.name).exists():
        parser.error(f"Refusing to overwrite existing NAS run {nas / run.name}")
    # Load once before resident-data allocation so resume checks the original
    # memory baseline throughout cache loading as well as optimizer updates.
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    run.mkdir(parents=True, exist_ok=True)
    diagnostic_path = run / "memory-diagnostics.jsonl"
    diagnostic_updates = 0
    session_updates = 0
    diagnostic_epoch = checkpoint["epoch"] if checkpoint else 0
    diagnostic_batch_offset = checkpoint["batch_offset"] if checkpoint else 0
    last_diagnostic = time.monotonic()
    def memory_diagnostic(stage):
        nonlocal last_diagnostic
        guard_error = None
        try:
            snapshot = guard.check(force=True, mps=torch.mps if device.type == "mps" else None) if guard else None
        except MemoryGuardError as error:
            snapshot, guard_error = guard.latest, error
        recommended = None
        if device.type == "mps" and hasattr(torch.mps, "recommended_max_memory"):
            recommended = int(torch.mps.recommended_max_memory())
        row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "stage": stage,
               "optimizer_updates": diagnostic_updates, "session_optimizer_updates": session_updates,
               "completed_epochs": diagnostic_epoch, "batch_offset": diagnostic_batch_offset, "device": device.type,
               "snapshot": snapshot, "mps_recommended_max_bytes": recommended,
               "memory_baseline": guard.baseline if guard else None,
               "max_compressor_growth_bytes": guard.max_compressor_growth_bytes if guard else None,
               "guard_error": str(guard_error) if guard_error else None}
        with diagnostic_path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        last_diagnostic = time.monotonic()
        if guard_error is not None:
            raise guard_error
    from . import planner_data
    from .planner_model import MobileNetWaypointPlanner, load_planner_state
    guard = MemoryGuard(reserve_bytes=int(args.memory_reserve_gib * GIB), interval_seconds=args.memory_check_seconds,
                        max_compressor_growth_bytes=int(args.max_compressor_growth_gib * GIB),
                        baseline=checkpoint.get("memory", {}).get("baseline") if checkpoint else None) if (
        args.memory_guard or args.data_residency != "mmap") else None
    from .mixed_data import (MixedPlannerDataset, ValidExpertDataset, initialization_lineage,
                             load_plan, validate_sources)
    plan, sources = load_plan(args.dataset_plan) if args.dataset_plan else ({}, [
        {"name": "original", "train_data": args.train_data, "val_data": args.val_data, "weight": 1.0}])
    pairs, train_manifest, val_manifest = validate_sources(sources, validate_pair)
    fingerprints = [[shard_fingerprint(item[key], pair[split]) for split, key in enumerate(("train_data", "val_data"))]
                    for item, pair in zip(sources, pairs)]
    manifest_hashes = [[hashlib.sha256(item[key].read_bytes()).hexdigest() for key in ("train_data", "val_data")]
                       for item in sources]
    residency = {"mode": args.data_residency}
    datasets = []
    budget, resident_total = None, 0
    if args.data_residency != "mmap":
        raw_bytes = sum(planner_data.estimate_resident_bytes(manifest) for pair in pairs for manifest in pair)
        headroom = guard.preflight(0, stage="resident-data loading")
        budget = max(0, headroom - int(args.model_memory_reserve_gib * GIB))
        if args.max_resident_gib is not None:
            budget = min(budget, int(args.max_resident_gib * GIB))
        if args.data_residency == "ram" and raw_bytes > budget:
            raise MemoryGuardError(f"Raw resident datasets need {raw_bytes / GIB:.2f} GiB; combined ceiling is {budget / GIB:.2f} GiB. "
                                   "Choose compressed-ram explicitly or reduce other authorized memory use")
        residency.update(raw_estimated_bytes=raw_bytes, combined_ceiling_bytes=budget)
    selection_audit = {} if (args.exclude_failed_experts or args.dataset_plan or any(
        "expert_valid" in e for pair in pairs for manifest in pair for e in manifest["episodes"])) else None
    for item, pair in zip(sources, pairs):
        loaded, audits = [], {}
        for split, key in enumerate(("train_data", "val_data")):
            if args.data_residency == "mmap":
                dataset = planner_data.PlannerDataset(item[key])
            else:
                dataset_class = (planner_data.ResidentPlannerDataset if args.data_residency == "ram"
                                 else planner_data.CompressedResidentPlannerDataset)
                dataset = dataset_class(item[key], max_ram_bytes=budget - resident_total,
                                        progress_callback=lambda _progress: guard.check())
            validity = None
            if any("expert_valid" in episode for episode in pair[split]["episodes"]):
                dataset = ValidExpertDataset(dataset)
                validity = dataset.validity_audit
            if args.exclude_failed_experts:
                from .data_selection import SelectedPlannerDataset
                dataset = SelectedPlannerDataset(dataset)
            if selection_audit is not None:
                audit = dict(getattr(dataset, "selection", {}))
                if validity is not None:
                    audit["expert_validity"] = validity
                audits["train" if split == 0 else "validation"] = audit
            resident_total += getattr(dataset, "resident_bytes", 0)
            if budget is not None and resident_total > budget:
                raise MemoryGuardError("Resident data plus selection indices exceed the combined data ceiling")
            loaded.append(dataset)
        if {e["family"] for e in loaded[0].manifest["episodes"]} != {e["family"] for e in loaded[1].manifest["episodes"]}:
            raise ValueError("Selected training/validation family coverage differs")
        datasets.append(loaded)
        if selection_audit is not None:
            selection_audit[item["name"]] = audits
    if args.dataset_plan:
        names = [item["name"] for item in sources]
        train_data = MixedPlannerDataset([pair[0] for pair in datasets], names, [item["weight"] for item in sources])
        val_data = MixedPlannerDataset([pair[1] for pair in datasets], names)
    else:
        train_data, val_data = datasets[0]
        if selection_audit is not None:
            selection_audit = selection_audit["original"]
    if guard:
        guard.check(force=True)
    if args.data_residency != "mmap":
        residency["resident_bytes"] = resident_total
    if selection_audit is not None:
        residency["selection"] = selection_audit
    residency.update(train_samples=len(train_data), validation_samples=len(val_data))
    if not len(train_data) or not len(val_data):
        raise ValueError("Training and validation datasets must be nonempty")
    if checkpoint:
        diagnostic_updates = checkpoint.get("optimizer_updates", checkpoint["epoch"] * math.ceil(len(train_data) / args.batch_size) +
                                            math.ceil(checkpoint["batch_offset"] / args.batch_size))
    memory_diagnostic("after_cache_load")
    source = source_identity()
    identity = {"schema": TRAINER_SCHEMA, "model_contract": MODEL_CONTRACT,
                "model_config": {"fine_tune_blocks": args.fine_tune_blocks, "pretrained": not args.no_pretrained},
                "train_manifest_sha256": manifest_hashes[0][0],
                "val_manifest_sha256": manifest_hashes[0][1],
                "source": source, "seed": args.seed, "device": device.type,
                "batch_size": args.batch_size, "epochs": args.epochs, "warmup_epochs": args.warmup_epochs,
                "threads": args.threads, "head_learning_rate": args.head_learning_rate,
                "backbone_learning_rate": args.backbone_learning_rate, "weight_decay": args.weight_decay,
                "grad_clip": args.grad_clip, "deterministic_algorithms": True,
                "batch_norm_running_stats": "frozen"}
    if args.max_compressor_growth_gib != 1:
        identity["max_compressor_growth_gib"] = args.max_compressor_growth_gib
    if args.data_residency != "mmap":
        identity["data_residency"] = args.data_residency
    if args.exclude_failed_experts:
        identity.update(exclude_failed_experts=True, data_selection=selection_audit)
    if selection_audit is not None:
        identity["data_selection"] = selection_audit
    if args.precision != "fp32":
        identity["precision"] = args.precision
    if args.dataset_plan:
        identity["dataset_plan"] = {"sha256": hashlib.sha256(args.dataset_plan.read_bytes()).hexdigest(),
                                    "sources": [{"name": item["name"], "weight": item["weight"],
                                                 "manifest_sha256": hashes} for item, hashes in zip(sources, manifest_hashes)],
                                    "sampler": "balanced-shuffled-cycles-v1", "epoch_samples": len(train_data)}
    initialization = None
    init_checkpoint = None
    if args.init_checkpoint:
        init_checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        if init_checkpoint.get("model_contract") != MODEL_CONTRACT:
            raise ValueError("Incompatible initialization model contract")
        initialization = initialization_lineage(init_checkpoint, args.init_checkpoint, plan, pairs, sources)
        identity["initialization"] = initialization
    elif args.resume:
        # The immutable child identity includes provenance; resume need not retain the parent file.
        stored = checkpoint
        if "initialization" in stored.get("identity", {}):
            initialization = stored["identity"]["initialization"]
            identity["initialization"] = initialization
    if initialization is not None:
        identity["model_config"]["pretrained"] = False
    if args.resume:
        if checkpoint.get("identity") != identity:
            raise ValueError("Resume identity differs: dataset, source, model, seed or training configuration changed")
        if checkpoint.get("model_contract") != MODEL_CONTRACT:
            raise ValueError("Incompatible planner model contract")
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    # Restoring a checkpoint must never fetch ImageNet weights.
    model = MobileNetWaypointPlanner(pretrained=not args.no_pretrained and not args.resume and not args.init_checkpoint,
                                    fine_tune_blocks=args.fine_tune_blocks).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW([
        {"params": list(model.head.parameters()), "lr": args.head_learning_rate, "name": "head"},
        {"params": list(model.backbone.parameters()), "lr": args.backbone_learning_rate, "name": "backbone"},
    ], weight_decay=args.weight_decay)
    if init_checkpoint is not None:
        load_planner_state(model, init_checkpoint)
        model.initialized_from = {"checkpoint_sha256": initialization["checkpoint_sha256"], "weights_only": True}
    epoch, batch_offset, best = 0, 0, float("inf")
    train_sum, train_count, epoch_elapsed, cumulative_before = 0.0, 0, 0.0, 0.0
    if checkpoint:
        epoch, batch_offset, best = checkpoint["epoch"], checkpoint["batch_offset"], checkpoint["best_eval_mse"]
        if not 0 <= epoch <= args.epochs or not 0 <= batch_offset <= len(train_data):
            raise ValueError("Invalid checkpoint epoch or batch offset")
        load_planner_state(model, checkpoint)
        model.initialized_from = checkpoint.get("parameter_metadata", {}).get("initialized_from")
        model.configure_phase(epoch, args.warmup_epochs)
        if checkpoint["trainable_parameters"] != [name for name, p in model.named_parameters() if p.requires_grad]:
            raise ValueError("Resume model trainability differs")
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for name, value in state.items():
                if torch.is_tensor(value):
                    state[name] = value.to(device)
        train_sum, train_count = checkpoint["train_sum"], checkpoint["train_count"]
        epoch_elapsed, cumulative_before = checkpoint["epoch_elapsed"], checkpoint["cumulative_wall_seconds"]
        random.setstate(checkpoint["rng_python"])
        np.random.set_state(checkpoint["rng_numpy"])
        torch.set_rng_state(checkpoint["rng_torch"])
        if device.type == "mps":
            torch.mps.set_rng_state(checkpoint["rng_mps"])
    diagnostic_updates = epoch * math.ceil(len(train_data) / args.batch_size) + math.ceil(batch_offset / args.batch_size)
    model.configure_phase(epoch, args.warmup_epochs)
    run.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    atomic_json(run / "config.json", config)
    atomic_json(run / "manifest.json", {"identity": identity, "train_samples": len(train_data),
                                        "eval_samples": len(val_data), "simulator_only": True,
                                        "train_episode_count": len(train_data.manifest["episodes"]),
                                        "validation_episode_count": len(val_data.manifest["episodes"]),
                                        "train_scenes": [e["scene_id"] for e in train_data.manifest["episodes"]],
                                        "validation_scenes": [e["scene_id"] for e in val_data.manifest["episodes"]],
                                        "data_selection": selection_audit})
    mirror = None
    if nas:
        from .checkpoint_mirror import CheckpointMirror
        mirror = CheckpointMirror(run, nas)
    metrics_path = run / "metrics.jsonl"
    # The checkpoint is authoritative after a crash between writing metrics and saving latest.
    if checkpoint and metrics_path.exists():
        rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line.strip()]
        rows = [row for row in rows if row["epoch"] <= epoch]
        metrics_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    metrics_path.touch(exist_ok=True)
    started = epoch_started = last_saved = time.monotonic()
    stopped = False
    status = {"status": "running", "completed_epochs": epoch, "requested_epochs": args.epochs,
              "model_contract": MODEL_CONTRACT, "device": device.type, "simulator_only": True,
              "run_name": run.name, "batch_offset": batch_offset, "source": identity["source"], "data_residency": residency,
              "precision": args.precision, "parameter_precision": "fp32"}
    status_lock = threading.Lock()
    heartbeat_stop = threading.Event()

    def elapsed():
        return cumulative_before + time.monotonic() - started

    def write_status():
        with status_lock:
            observed = datetime.now(timezone.utc).isoformat()
            status.update(timestamp_utc=observed, observed_at_utc=observed, elapsed_seconds=elapsed())
            if guard:
                status["memory"] = guard.report()
            if mirror:
                status["nas_mirror"] = mirror.report()
            atomic_json(run / "experiment.json", status)
            atomic_json(run / "heartbeat.json", status)

    def heartbeat():
        while not heartbeat_stop.wait(args.heartbeat_seconds):
            write_status()

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}

    def expired():
        return (stopped or elapsed() >= args.max_seconds or
                (args.stop_after_epochs is not None and epoch >= args.stop_after_epochs))

    def save(name="latest.pt"):
        nonlocal last_saved
        model.configure_phase(epoch, args.warmup_epochs)
        value = {"model_contract": MODEL_CONTRACT, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "identity": identity, "config": config,
                 "parameter_metadata": model.parameter_metadata(),
                 "trainable_parameters": [name for name, p in model.named_parameters() if p.requires_grad],
                 "epoch": epoch, "completed_epochs": epoch, "batch_offset": batch_offset,
                 "best_eval_mse": best, "train_sum": train_sum, "train_count": train_count, "optimizer_updates": diagnostic_updates,
                 "epoch_elapsed": epoch_elapsed + time.monotonic() - epoch_started,
                 "cumulative_wall_seconds": elapsed(), "rng_python": random.getstate(),
                 "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                 "rng_mps": torch.mps.get_rng_state() if device.type == "mps" else None}
        if initialization is not None:
            value["initialization"] = initialization
            value["reserved_test_scene_seeds"] = initialization["reserved_test_scene_seeds"]
        value["data_residency"] = residency
        value.update(precision=args.precision, parameter_precision="fp32")
        if selection_audit is not None:
            value["data_selection"] = selection_audit
            value.update(train_used_scene_ids=sorted(train_data.scene_ids), validation_used_scene_ids=sorted(val_data.scene_ids),
                         train_used_scene_seeds=sorted({e["seed"] for e in train_data.manifest["episodes"]}),
                         validation_used_scene_seeds=sorted({e["seed"] for e in val_data.manifest["episodes"]}))
        if guard:
            value["memory"] = guard.report()
        value.update(environment_metadata=train_manifest.get("environment_metadata", train_manifest.get("environment")),
                     contract_hash=train_manifest.get("contract_hash"),
                     source_commit=identity["source"]["git_revision"],
                     train_scene_seeds=sorted({e["seed"] for e in train_manifest["episodes"]}),
                     validation_scene_seeds=sorted({e["seed"] for e in val_manifest["episodes"]}),
                     train_scene_ids=[e["scene_id"] for e in train_manifest["episodes"]],
                     validation_scene_ids=[e["scene_id"] for e in val_manifest["episodes"]],
                     data_identity={key: identity[key] for key in ("train_manifest_sha256", "val_manifest_sha256")})
        if initialization is not None:
            value["train_scene_seeds"] = initialization["reserved_train_scene_seeds"]
            value["validation_scene_seeds"] = initialization["reserved_validation_scene_seeds"]
        target = run / name
        atomic_save(value, target)  # Local safety always precedes the NAS write.
        write_status()
        if mirror:
            mirror.enqueue(target, metadata=tuple(run / item for item in
                ("config.json", "manifest.json", "metrics.jsonl", "heartbeat.json", "experiment.json", "memory-diagnostics.jsonl")))
        last_saved = time.monotonic()

    def tensors(dataset, ids):
        if hasattr(dataset, "batch"):
            return tuple(torch.from_numpy(array).to(device) for array in dataset.batch(ids))
        samples = [dataset[int(i)] for i in ids]
        return tuple(torch.from_numpy(np.stack([sample[column] for sample in samples])).to(device)
                     for column in range(3))

    write_status()
    thread = threading.Thread(target=heartbeat, name="planner-heartbeat", daemon=True)
    thread.start()
    try:
        while epoch < args.epochs and not expired():
            if guard:
                guard.check(force=True, mps=torch.mps if device.type == "mps" else None)
            # Full hashes are checked at startup/resume; epoch boundaries recheck the
            # manifest identity and file fingerprints without re-reading all RGB data.
            validate_sources(sources, validate_pair, check_hashes=False)
            current_fingerprints = [[shard_fingerprint(item[key], pair[split]) for split, key in enumerate(("train_data", "val_data"))]
                                    for item, pair in zip(sources, pairs)]
            if fingerprints != current_fingerprints:
                raise ValueError("Dataset shard changed during training")
            current_hashes = [[hashlib.sha256(item[key].read_bytes()).hexdigest() for key in ("train_data", "val_data")] for item in sources]
            if current_hashes != manifest_hashes or (args.dataset_plan and
                    hashlib.sha256(args.dataset_plan.read_bytes()).hexdigest() != identity["dataset_plan"]["sha256"]):
                raise ValueError("Dataset identity changed during training")
            memory_diagnostic("epoch_start")
            model.train()
            phase = model.configure_phase(epoch, args.warmup_epochs)
            trainable = model.parameter_metadata()["trainable_parameters"]
            with status_lock:
                status.update(phase=phase, trainable_parameters=trainable)
            order = (train_data.epoch_order(args.seed + epoch) if args.dataset_plan
                     else np.random.default_rng(args.seed + epoch).permutation(len(train_data)))
            while batch_offset < len(order) and not expired():
                if guard:
                    guard.check(mps=torch.mps if device.type == "mps" else None)
                ids = order[batch_offset:batch_offset + args.batch_size]
                images, states, targets = tensors(train_data, ids)
                optimizer.zero_grad(set_to_none=True)
                with precision_context(args.precision, device.type):
                    loss = nn.functional.mse_loss(model(images, states).float(), targets.float())
                value = loss.item()
                if session_updates == 0:
                    memory_diagnostic("first_forward")
                if not math.isfinite(value):
                    raise ValueError("Nonfinite training loss before optimizer update")
                loss.backward()
                if session_updates == 0:
                    memory_diagnostic("first_backward")
                # error_if_nonfinite checks the un-clipped total gradient norm before step.
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                train_sum += value * targets.numel()
                train_count += targets.numel()
                batch_offset += len(ids)
                diagnostic_updates += 1
                session_updates += 1
                diagnostic_batch_offset = batch_offset
                if session_updates <= 20:
                    memory_diagnostic("after_update")
                elif time.monotonic() - last_diagnostic >= 30:
                    memory_diagnostic("training_interval")
                if guard:
                    guard.check(mps=torch.mps if device.type == "mps" else None)
                with status_lock:
                    status.update(batch_offset=batch_offset, completed_epochs=epoch)
                if args.checkpoint_seconds and time.monotonic() - last_saved >= args.checkpoint_seconds:
                    save()
            if batch_offset < len(order) or expired():
                break
            memory_diagnostic("validation_start")
            model.eval()
            total, count = 0.0, 0
            source_evaluations = {}
            validation_sources = list(zip(val_data.names, val_data.datasets)) if args.dataset_plan else [("original", val_data)]
            with torch.no_grad():
                for source_name, validation in validation_sources:
                    source_total, source_count = 0.0, 0
                    for offset in range(0, len(validation), args.batch_size):
                        if guard:
                            guard.check(mps=torch.mps if device.type == "mps" else None)
                        if expired():
                            break
                        images, states, targets = tensors(validation, range(offset, min(offset + args.batch_size, len(validation))))
                        with precision_context(args.precision, device.type):
                            loss = nn.functional.mse_loss(model(images, states).float(), targets.float(), reduction="sum")
                        value = loss.item()
                        if not math.isfinite(value):
                            raise ValueError("Nonfinite validation loss")
                        source_total += value
                        source_count += targets.numel()
                        if time.monotonic() - last_diagnostic >= 30:
                            memory_diagnostic("validation_interval")
                    total += source_total
                    count += source_count
                    if source_count:
                        source_evaluations[source_name] = {"mse": source_total / source_count, "samples": source_count // 9}
            if count != len(val_data) * 9:
                break
            memory_diagnostic("validation_end")
            evaluation = total / count
            duration = epoch_elapsed + time.monotonic() - epoch_started
            metric = {"epoch": epoch + 1, "train_mse": train_sum / train_count, "eval_mse": evaluation,
                      "epoch_seconds": duration, "samples_per_second": len(train_data) / max(duration, 1e-9),
                      "cumulative_wall_seconds": elapsed(), "phase": phase, "trainable_parameters": trainable,
                      "batch_size": args.batch_size, "device": device.type, "cpu_threads": args.threads}
            metric.update(precision=args.precision, parameter_precision="fp32")
            if args.dataset_plan:
                metric["validation_sources"] = source_evaluations
            if selection_audit is not None:
                metric["data_selection"] = selection_audit
            with metrics_path.open("a") as stream:
                stream.write(json.dumps(metric, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            epoch += 1
            diagnostic_epoch, diagnostic_batch_offset = epoch, 0
            batch_offset, train_sum, train_count, epoch_elapsed = 0, 0.0, 0, 0.0
            epoch_started = time.monotonic()
            with status_lock:
                status.update(completed_epochs=epoch, batch_offset=0, best_eval_mse=min(best, evaluation))
            improved = evaluation < best
            best = min(best, evaluation)
            memory_diagnostic("epoch_end")
            if improved:
                save("best.pt")
            save()
            print(json.dumps(metric), flush=True)
        with status_lock:
            status["status"] = ("complete" if epoch == args.epochs else ("interrupted" if stopped else
                                ("epoch_budget" if args.stop_after_epochs is not None and epoch >= args.stop_after_epochs else "time_budget")))
        save()
        return 0 if epoch == args.epochs else 2
    except BaseException as error:
        with status_lock:
            status.update(status="memory_guard" if isinstance(error, MemoryGuardError) else "failed",
                          error=f"{type(error).__name__}: {error}")
        optimizer.zero_grad(set_to_none=True)
        if isinstance(error, MemoryGuardError) and device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        try:
            save()
        except BaseException as save_error:
            with status_lock:
                status["checkpoint_error"] = f"{type(save_error).__name__}: {save_error}"
            write_status()
        if isinstance(error, MemoryGuardError):
            return 3
        raise
    finally:
        heartbeat_stop.set()
        thread.join(timeout=1)
        if mirror:
            mirror.close(timeout_seconds=5)
            write_status()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
