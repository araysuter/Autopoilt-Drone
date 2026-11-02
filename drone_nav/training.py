"""Reproducible, resumable imitation training on local simulated datasets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import tempfile
import time

import numpy as np
import torch
from torch import nn

from .model import NavigationPolicy, MODEL_CONTRACT, load_policy_state


def load_dataset(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as source:
        data = {key: source[key] for key in ("frames", "state", "actions", "scene_seeds")}
    n = len(data["frames"])
    shapes = {"frames": (n, 4, 96, 96, 3), "state": (n, 13), "actions": (n, 4), "scene_seeds": (n,)}
    for key, shape in shapes.items():
        if data[key].shape != shape:
            raise ValueError(f"{key} must have shape {shape}")
    if n == 0 or data["frames"].dtype != np.uint8:
        raise ValueError("dataset must be nonempty with uint8 frames")
    if not np.issubdtype(data["scene_seeds"].dtype, np.integer):
        raise ValueError("scene_seeds must be integers")
    for key in ("state", "actions"):
        if not np.issubdtype(data[key].dtype, np.floating) or not np.isfinite(data[key]).all():
            raise ValueError(f"{key} must contain finite floats")
    return data


def mounted_nas(path: Path) -> Path:
    """Require an existing NAS path below a distinct mounted filesystem."""
    path = path.expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError("NAS root must be an existing directory")
    if not any(os.path.ismount(p) for p in (path, *path.parents) if p != Path(p.anchor)):
        raise ValueError("NAS root is not under a mounted volume; refusing local fallback")
    return path


def atomic_save(value: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".checkpoint-", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, destination)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def sync_checkpoint(source: Path, nas_root: Path, run_name: str) -> None:
    root = mounted_nas(nas_root)  # Recheck before every write after possible disconnect.
    target = root / run_name
    if target.is_symlink():
        raise ValueError("NAS run directory must not be a symlink")
    target.mkdir(exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".sync-", dir=target)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, target / source.name)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--eval-dataset", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--max-seconds", type=float, default=3600)
    start_group = parser.add_mutually_exclusive_group()
    start_group.add_argument("--resume", type=Path)
    start_group.add_argument("--initialize", type=Path, help="load model weights only, with fresh optimizer and dataset")
    parser.add_argument("--patience", type=int, default=0, help="stop after this many epochs without validation improvement; 0 disables")
    parser.add_argument("--nas-root", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--checkpoint-seconds", type=float, default=60.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args(argv)
    if min(args.epochs, args.batch_size, args.threads, args.max_seconds, args.learning_rate, args.checkpoint_seconds) <= 0:
        parser.error("epochs, batch size, threads, duration and learning rate must be positive")
    if args.patience < 0:
        parser.error("patience must be nonnegative")
    nas = mounted_nas(args.nas_root) if args.nas_root else None
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    data = load_dataset(args.dataset)
    scenes = np.unique(data["scene_seeds"])
    if args.eval_dataset:
        evaluation = load_dataset(args.eval_dataset)
        if np.intersect1d(scenes, evaluation["scene_seeds"]).size:
            raise ValueError("training and evaluation scene seeds overlap")
        train_ids = np.arange(len(data["frames"]))
        eval_ids = np.arange(len(evaluation["frames"]))
    else:
        if len(scenes) < 2:
            raise ValueError("at least two scene seeds or a separate --eval-dataset are required")
        heldout = np.random.default_rng(args.seed).permutation(scenes)[:max(1, len(scenes) // 5)]
        mask = np.isin(data["scene_seeds"], heldout)
        train_ids, eval_ids = np.flatnonzero(~mask), np.flatnonzero(mask)
        evaluation = data
    device = torch.device(args.device)
    model = NavigationPolicy().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    epoch, batch_offset, best = 0, 0, float("inf")
    stale_epochs, cumulative_before, epoch_elapsed, train_sum, train_count = 0, 0.0, 0.0, 0.0, 0
    config = vars(args).copy()
    # Include source content hashes so resume cannot silently change its samples.
    import hashlib
    def digest(path):
        h = hashlib.sha256()
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()
    identity = {"dataset": digest(args.dataset), "eval_dataset": digest(args.eval_dataset) if args.eval_dataset else None,
                "seed": args.seed, "batch_size": args.batch_size, "learning_rate": args.learning_rate}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["identity"] != identity:
            raise ValueError("resume dataset, seed, batch size or learning rate differs")
        for key, default in (("patience", 0), ("device", "cpu"), ("threads", 2)):
            if checkpoint["config"].get(key, default) != getattr(args, key):
                raise ValueError(f"resume {key} differs; use --initialize for a fresh training run")
        load_policy_state(model, checkpoint)
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        epoch, batch_offset, best = checkpoint["epoch"], checkpoint["batch_offset"], checkpoint["best"]
        stale_epochs = checkpoint.get("stale_epochs", 0)
        cumulative_before = checkpoint.get("cumulative_wall_seconds", 0.0)
        epoch_elapsed = checkpoint.get("epoch_elapsed", 0.0)
        train_sum, train_count = checkpoint.get("train_sum", 0.0), checkpoint.get("train_count", 0)
        random.setstate(checkpoint["rng_python"])
        np.random.set_state(checkpoint["rng_numpy"])
        torch.set_rng_state(checkpoint["rng_torch"])
        if device.type == "cuda" and checkpoint.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(checkpoint["rng_cuda"])
        if device.type == "mps" and checkpoint.get("rng_mps") is not None:
            torch.mps.set_rng_state(checkpoint["rng_mps"])
    elif args.initialize:
        checkpoint = torch.load(args.initialize, map_location="cpu", weights_only=False)
        load_policy_state(model, checkpoint)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    def write_json(name, value):
        destination = args.run_dir / name
        fd, temporary = tempfile.mkstemp(prefix=".metadata-", dir=args.run_dir)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(value, stream, indent=2, default=str)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    write_json("config.json", config)
    write_json("manifest.json", {"identity": identity,
        "train_scene_seeds": np.unique(data["scene_seeds"][train_ids]).tolist(),
        "eval_scene_seeds": np.unique(evaluation["scene_seeds"][eval_ids]).tolist(),
        "train_samples": len(train_ids), "eval_samples": len(eval_ids)})
    (args.run_dir / "metrics.jsonl").touch(exist_ok=True)
    stopping = False
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    old_handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    started = time.monotonic()
    def expired():
        return stopping or time.monotonic() - started >= args.max_seconds
    epoch_started = started
    last_saved = started
    def save(name="latest.pt"):
        nonlocal last_saved
        value = {"model_contract": MODEL_CONTRACT, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config,
                 "identity": identity, "seed": args.seed, "epoch": epoch, "batch_offset": batch_offset, "best": best,
                 "rng_python": random.getstate(), "rng_numpy": np.random.get_state(), "rng_torch": torch.get_rng_state(),
                 "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                 "rng_mps": torch.mps.get_rng_state() if device.type == "mps" else None,
                 "stale_epochs": stale_epochs, "train_sum": train_sum, "train_count": train_count,
                 "epoch_elapsed": epoch_elapsed + time.monotonic() - epoch_started,
                 "cumulative_wall_seconds": cumulative_before + time.monotonic() - started}
        target = args.run_dir / name
        atomic_save(value, target)
        write_json("heartbeat.json", {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_name": args.run_dir.resolve().name, "checkpoint": name,
            "epoch": epoch, "batch_offset": batch_offset, "train_samples": len(train_ids),
            "cumulative_wall_seconds": cumulative_before + time.monotonic() - started,
            "best_eval_mse": best if np.isfinite(best) else None,
            "device": args.device})
        if nas:
            for source in (target, *(args.run_dir / item for item in ("config.json", "manifest.json", "metrics.jsonl", "heartbeat.json"))):
                sync_checkpoint(source, nas, args.run_dir.resolve().name)
        last_saved = time.monotonic()
    def tensors(source, ids):
        return (torch.from_numpy(source[key][ids]).to(device) for key in ("frames", "state", "actions"))
    try:
        while epoch < args.epochs and not expired() and (not args.patience or stale_epochs < args.patience):
            order = np.random.default_rng(args.seed + epoch).permutation(train_ids)
            model.train()
            while batch_offset < len(order) and not expired():
                ids = order[batch_offset:batch_offset + args.batch_size]
                frames, state, actions = tensors(data, ids)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(model(frames, state), actions.float())
                # One device-to-host scalar read supplies both the safety check
                # and metrics, preserving the check before backward/optimizer.
                loss_value = loss.item()
                if not math.isfinite(loss_value):
                    raise ValueError("nonfinite training loss")
                loss.backward()
                optimizer.step()
                train_sum += loss_value * len(ids) * 4
                train_count += len(ids) * 4
                batch_offset += len(ids)
                if time.monotonic() - last_saved >= args.checkpoint_seconds:
                    save()
            if batch_offset < len(order) or expired():
                break
            model.eval()
            total, count = 0.0, 0
            with torch.no_grad():
                for offset in range(0, len(eval_ids), args.batch_size):
                    if expired():
                        break
                    ids = eval_ids[offset:offset + args.batch_size]
                    frames, state, actions = tensors(evaluation, ids)
                    total += nn.functional.mse_loss(model(frames, state), actions.float(), reduction="sum").item()
                    count += len(ids) * 4
            if count != len(eval_ids) * 4:
                break  # Resume re-evaluates this completed epoch.
            metric = total / count
            epoch += 1
            batch_offset = 0
            improved = metric < best
            best = min(best, metric)
            stale_epochs = 0 if improved else stale_epochs + 1
            duration = epoch_elapsed + time.monotonic() - epoch_started
            with (args.run_dir / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps({"epoch": epoch, "eval_mse": metric, "best_eval_mse": best,
                    "train_mse": train_sum / train_count if train_count else None,
                    "epoch_seconds": duration, "samples_per_second": (train_count / 4) / max(duration, 1e-9),
                    "cumulative_wall_seconds": cumulative_before + time.monotonic() - started,
                    "device": args.device, "cpu_threads": args.threads}) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            print(f"epoch={epoch} eval_mse={metric:.6g} best={best:.6g}", flush=True)
            train_sum, train_count, epoch_elapsed = 0.0, 0, 0.0
            epoch_started = time.monotonic()
            if improved:
                save("best.pt")
            save()
    finally:
        try:
            save()
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
    return 0
