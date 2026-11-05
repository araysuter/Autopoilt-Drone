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

TRAINER_SCHEMA = "action-recovery-training-v2-retention"
APPEARANCE_TRAINER_SCHEMA = "action-recovery-training-v3-appearance-origins"
CURRENT_APPEARANCE_CACHE_SCHEMA = "planner-current-policy-material-feature-cache-v1"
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


def appearance_cache_validator(paths):
    """Dispatch only the explicit new sidecar contract; preserve old validation."""
    if any(json.loads(Path(path).read_text()).get("schema_version") == CURRENT_APPEARANCE_CACHE_SCHEMA
           for path in paths):
        from .current_policy_features import validate_appearance_cache_splits
    else:
        from .appearance_features import validate_appearance_cache_splits
    return validate_appearance_cache_splits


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
    if len(labels) != len(targets) or set(labels) - {"anchor", "retention", "dagger"}:
        raise ValueError("Recovery objective requires anchor/retention/dagger labels for every example")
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


def sampler_audit(dataset, order) -> dict:
    """Record realized quotas and repeated endpoints, including intentional views."""
    counts = np.bincount(dataset.endpoints[order, 0], minlength=len(dataset.episodes))
    episodes, source_counts = [], {}
    for index, episode in enumerate(dataset.episodes):
        source = episode["source_name"]
        selected = order[dataset.endpoints[order, 0] == index]
        eligible = len(episode["endpoint_indices"])
        source_counts[source] = source_counts.get(source, 0) + len(selected)
        episodes.append({"source": source, **({"origin": episode["sampling_origin"]} if "sampling_origin" in episode else {}),
                         "episode_id": episode["episode_id"], "seed": int(episode["seed"]),
                         "eligible_endpoints": eligible, "sampled_endpoints": int(counts[index]),
                         "unique_sampled_endpoints": len(np.unique(selected)),
                         "mean_repetitions_per_eligible_endpoint": len(selected) / eligible if eligible else 0.})
    origins = dataset.origin_labels(order) if hasattr(dataset, "origin_labels") else []
    return {"epoch_samples": len(order), "source_counts": source_counts, "episodes": episodes,
            **({"origin_counts": {name: origins.count(name) for name in sorted(set(origins))}} if origins else {}),
            "retention_overlap": getattr(dataset, "retention_overlap_report", {})}


class EpochArchives:
    """Local-first immutable epoch versions with recoverable, bounded NAS queues.

    Each version name hashes BOTH checkpoint file digests and the training
    identity. Ordinary mutable latest/best paths remain separate. NAS I/O uses
    the existing isolated mirror worker; the learner only writes local files.
    """
    def __init__(self, run, nas_root, identity, *, mirror_factory=None):
        self.run, self.nas_root = Path(run), nas_root
        self.root = self.run / "epoch-archives"
        self.root.mkdir(exist_ok=True)
        self.identity_sha256 = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if mirror_factory is None:
            from .checkpoint_mirror import CheckpointMirror
            mirror_factory = CheckpointMirror
        self.mirror_factory = mirror_factory
        self.entries, self.managers = {}, {}
        old_index = self.root / "index.json"
        previous = json.loads(old_index.read_text()).get("versions", []) if old_index.exists() else []
        previous = {item["version"]: item for item in previous}
        for path in sorted(self.root.glob("*/epoch.json")):
            manifest = json.loads(path.read_text())
            if manifest["identity_sha256"] != self.identity_sha256:
                raise ValueError("Immutable epoch archive training identity differs")
            self._verify_version(path.parent, manifest)
            entry = {**manifest, "directory": str(path.parent), "mirror": previous.get(path.parent.name, {}).get("mirror", {"status": "pending"})}
            self.entries[path.parent.name] = entry
            if nas_root and entry["mirror"].get("status") != "complete":
                self._queue(path.parent)
        self._persist()

    def _verify_version(self, directory, manifest):
        content = {key: manifest[key] for key in ("epoch", "identity_sha256", "checkpoints")}
        digest = hashlib.sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()
        expected = f"{self.run.name}.epoch-{manifest['epoch']:03d}-{digest}"
        if directory.name != expected or manifest.get("version") != expected:
            raise ValueError("Immutable epoch archive version name differs")
        if set(manifest["checkpoints"]) != {"latest.pt", "best.pt"}:
            raise ValueError("Immutable epoch archive requires latest and best")
        for name, digest in manifest["checkpoints"].items():
            path = directory / name
            if path.is_symlink() or file_sha256(path) != digest:
                raise ValueError("Immutable epoch checkpoint SHA256 differs")

    def _queue(self, directory):
        manager = self.mirror_factory(directory, self.nas_root, immutable=True)
        self.managers[directory.name] = manager
        manager.enqueue(directory / "latest.pt", metadata=(directory / "epoch.json",))
        manager.enqueue(directory / "best.pt")

    def _persist(self):
        atomic_json(self.root / "index.json", {"schema": "recovery-immutable-epoch-archives-v1",
                    "identity_sha256": self.identity_sha256, "versions": list(self.entries.values())})

    def snapshot(self, epoch):
        checkpoints = {name: file_sha256(self.run / name) for name in ("latest.pt", "best.pt")}
        content = {"epoch": epoch, "identity_sha256": self.identity_sha256, "checkpoints": checkpoints}
        digest = hashlib.sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()
        version = f"{self.run.name}.epoch-{epoch:03d}-{digest}"
        directory = self.root / version
        manifest = {**content, "version": version}
        if directory.exists():
            self._verify_version(directory, manifest)
            return self.entries[version]
        directory.mkdir()
        for name in checkpoints:
            try:
                os.link(self.run / name, directory / name)
            except OSError:
                import shutil
                with (self.run / name).open("rb") as source, (directory / name).open("xb") as target:
                    shutil.copyfileobj(source, target)
                    target.flush(); os.fsync(target.fileno())
        atomic_json(directory / "epoch.json", manifest)
        self._verify_version(directory, manifest)
        self.entries[version] = {**manifest, "directory": str(directory),
                                 "mirror": {"status": "pending" if self.nas_root else "local_only"}}
        self._persist()
        if self.nas_root:
            self._queue(directory)
        return self.entries[version]

    def report(self):
        changed = False
        for name, manager in list(self.managers.items()):
            state = manager.report()
            if not state.get("pending") and state.get("status") in ("idle", "complete"):
                state = manager.close(timeout_seconds=0)
                del self.managers[name]
            if self.entries[name]["mirror"] != state:
                self.entries[name]["mirror"] = state
                changed = True
        if changed:
            self._persist()
        return list(self.entries.values())

    def close(self, *, timeout_seconds=5):
        deadline = time.monotonic() + timeout_seconds
        for name, manager in list(self.managers.items()):
            self.entries[name]["mirror"] = manager.close(timeout_seconds=max(0., deadline - time.monotonic()))
            del self.managers[name]
        self._persist()
        return self.report()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-checkpoint", required=True, type=Path)
    parser.add_argument("--train-cache", required=True, action="append", type=Path)
    parser.add_argument("--val-cache", required=True, action="append", type=Path)
    parser.add_argument("--appearance-train-cache", action="append", type=Path, default=[],
                        help="Verified appearance sidecar; new DAgger origin gets a fixed quarter of the old epoch budget")
    parser.add_argument("--appearance-val-cache", action="append", type=Path, default=[],
                        help="Appearance validation sidecar; reported separately from unchanged old validation selection")
    parser.add_argument("--retention-view", required=True, action="append", type=Path,
                        help="Verified successful parent flights with real previous-action history; parent targets only")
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
    parser.add_argument("--anchor-weight", type=float, default=.25)
    parser.add_argument("--retention-weight", type=float, default=.25)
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
    appearance_mode = bool(args.appearance_train_cache or args.appearance_val_cache)
    schema = APPEARANCE_TRAINER_SCHEMA if appearance_mode else TRAINER_SCHEMA
    if appearance_mode and (not args.appearance_train_cache or not args.appearance_val_cache or
                            args.anchor_weight != .25 or args.retention_weight != .25):
        parser.error("Appearance pilot requires train/validation sidecars and fixed .25 anchor/.25 retention weights")
    if (not all(math.isfinite(v) and v > 0 for v in (args.epochs, args.stop_after_epochs, args.batch_size,
            args.max_seconds, args.learning_rate, args.grad_clip, args.max_resident_gib,
            args.model_memory_reserve_gib, args.threads)) or args.epochs > 50 or args.stop_after_epochs > args.epochs
            or any(not math.isfinite(v) or v < 0 for v in (args.weight_decay, args.residual_penalty))
            or not 0 < args.anchor_weight < 1 or not 0 < args.retention_weight < 1
            or args.anchor_weight + args.retention_weight >= 1 or not 0 <= args.focus_fraction <= 1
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
    if checkpoint and (checkpoint.get("checkpoint_type") != "recovery-training" or checkpoint.get("resumable") is not True
                       or checkpoint.get("identity", {}).get("schema") != schema):
        raise ValueError("Only unedited recovery-training checkpoints with this exact supervision schema can resume; legacy v1 requires a fresh run; changed origins also require a fresh run")
    if args.stop_after_epochs > (checkpoint["epoch"] if checkpoint else 0) + 5:
        raise ValueError("Each recovery invocation may complete at most five additional epochs before review")
    refs = {"parent": file_ref(args.parent_checkpoint), "teacher_quality": file_ref(args.teacher_quality_report),
            "evaluation_ledger": file_ref(args.evaluation_ledger),
            "train_caches": [file_ref(p) for p in args.train_cache], "validation_caches": [file_ref(p) for p in args.val_cache],
            "retention_views": [file_ref(p) for p in args.retention_view]}
    if appearance_mode:
        refs.update(appearance_train_caches=[file_ref(p) for p in args.appearance_train_cache],
                    appearance_validation_caches=[file_ref(p) for p in args.appearance_val_cache])
    parent = torch.load(refs["parent"]["path"], map_location="cpu", weights_only=False)
    if parent.get("model_contract") != PARENT_MODEL_CONTRACT or parent.get("resumable") is False:
        raise ValueError("Recovery parent must be the unchanged original single-frame planner")
    ledger = load_evaluation_ledger(Path(refs["evaluation_ledger"]["path"]))
    if not set(range(700000, 700120)) <= set(ledger.get("development_scene_seeds", [])) | set(ledger.get("test_selection_scene_seeds", [])):
        raise ValueError("Evaluation ledger must explicitly record all consumed tests 700000..700119")
    report = json.loads(Path(refs["teacher_quality"]["path"]).read_text())
    guard = MemoryGuard(reserve_bytes=int(args.memory_reserve_gib * GIB), interval_seconds=args.memory_check_seconds,
                        baseline=checkpoint.get("memory", {}).get("baseline") if checkpoint else None)
    from .retention_features import RetentionSequenceDataset, estimate_retention_cache_bytes, validate_retention_training_splits
    train_manifests, val_manifests, view_manifests = validate_retention_training_splits(args.train_cache, args.val_cache, args.retention_view)
    appearance_train, appearance_val, appearance_report = [], [], None
    if appearance_mode:
        validate_appearance_cache_splits = appearance_cache_validator(
            [*args.appearance_train_cache, *args.appearance_val_cache])
        train_views, val_views, appearance_report = validate_appearance_cache_splits(
            [*args.train_cache, *args.appearance_train_cache], [*args.val_cache, *args.appearance_val_cache])
        appearance_train, appearance_val = train_views[len(train_manifests):], val_views[len(val_manifests):]
        if any(not m.get("appearance_compatibility", {}).get("sidecar_ref") for m in [*appearance_train, *appearance_val]):
            raise ValueError("New appearance origins require verified material sidecars; old caches cannot be relabeled")
        train_manifests, val_manifests = train_views, val_views
    manifests = [*train_manifests, *val_manifests]
    settings, contract_hash = verified_environment(parent, manifests)
    teacher = verify_teacher_quality(report, manifests, refs["teacher_quality"]["sha256"])
    if any(m.get("parent_checkpoint_sha256") != refs["parent"]["sha256"] for m in manifests):
        raise ValueError("Recovery feature cache frozen parent differs")
    estimated = estimate_retention_cache_bytes(args.train_cache, retention_view_paths=args.retention_view) + estimate_retention_cache_bytes(args.val_cache)
    if appearance_mode:
        appearance_train_paths = [Path(m["resolved_cache_ref"]["path"]) for m in appearance_train]
        appearance_val_paths = [Path(m["resolved_cache_ref"]["path"]) for m in appearance_val]
        estimated += estimate_retention_cache_bytes(appearance_train_paths) + estimate_retention_cache_bytes(appearance_val_paths)
        # Composition preserves old/new datasets for array ownership and adds
        # one global endpoint/index view (32bytes per addressable endpoint).
        estimated += 32 * (sum(m["included_count"] for m in manifests) + sum(v["included_count"] for v in view_manifests))
    headroom = guard.preflight(estimated + int(args.model_memory_reserve_gib * GIB), stage="recovery resident features")
    budget = min(int(args.max_resident_gib * GIB), max(0, headroom - int(args.model_memory_reserve_gib * GIB)))
    if estimated > budget:
        raise MemoryGuardError("Combined recovery features exceed the explicit resident RAM ceiling")
    train_data = RetentionSequenceDataset(args.train_cache, retention_view_paths=args.retention_view, split="train", context_length=args.context_length,
        resident=True, max_ram_gib=budget / GIB, check_hashes=False, progress_callback=lambda _: guard.check())
    val_data = RetentionSequenceDataset(args.val_cache, split="validation", context_length=args.context_length,
        resident=True, max_ram_gib=(budget - train_data.resident_bytes) / GIB, check_hashes=False, progress_callback=lambda _: guard.check())
    if appearance_mode:
        from .appearance_sampling import AppearanceSequenceDataset, ORIGIN_WEIGHTS, origin_quotas
        remaining = budget - train_data.resident_bytes - val_data.resident_bytes
        new_train = RetentionSequenceDataset(appearance_train_paths, split="train", context_length=args.context_length,
            resident=True, max_ram_gib=remaining / GIB, check_hashes=False, progress_callback=lambda _: guard.check())
        new_val = RetentionSequenceDataset(appearance_val_paths, split="validation", context_length=args.context_length,
            resident=True, max_ram_gib=(remaining - new_train.resident_bytes) / GIB, check_hashes=False,
            progress_callback=lambda _: guard.check())
        train_data = AppearanceSequenceDataset(train_data, new_train, split="train")
        val_data = AppearanceSequenceDataset(val_data, new_val, split="validation")
        if train_data.resident_bytes + val_data.resident_bytes > budget:
            raise MemoryGuardError("Appearance composition indexes exceed the explicit resident RAM ceiling")
    provenance = split_provenance(parent, train_data, val_data, ledger)
    if set(train_data.source_names) != {"anchor", "retention", "dagger"} or set(val_data.source_names) != {"anchor", "dagger"}:
        raise ValueError("Training requires anchor/retention/DAgger; validation remains anchor/DAgger only")
    weights = {"anchor": args.anchor_weight, "retention": args.retention_weight,
               "dagger": 1 - args.anchor_weight - args.retention_weight}
    validation_weights = {"anchor": .5, "dagger": .5}
    epoch_samples = int(train_data.base_epoch_samples)
    if epoch_samples < 1:
        raise ValueError("Retention training requires an unchanged positive base epoch sample count")
    identity = {"schema": schema, "model_contract": model_contract(args.context_length), "references": refs,
                "source": source_identity(), "teacher": teacher, "seed": args.seed, "epochs": args.epochs,
                "context_length": args.context_length, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay, "grad_clip": args.grad_clip, "threads": args.threads,
                "train_source_weights": weights, "validation_source_weights": validation_weights,
                "epoch_samples": epoch_samples, "focus_fraction": args.focus_fraction, "episode_balanced": True,
                "residual_penalty": args.residual_penalty, "anchor_supervision": "frozen_parent_prediction",
                "retention_supervision": "frozen_parent_prediction",
                "retention_overlap": getattr(train_data, "retention_overlap_report", {}),
                "dagger_supervision": "verified_new_teacher_valid_endpoints", "precision": "fp32",
                "environment_metadata": settings, "contract_hash": contract_hash, "seed_reservations": provenance}
    if appearance_mode:
        identity["appearance"] = {"origin_weights": ORIGIN_WEIGHTS, "epoch_budget": "old_anchor_plus_old_dagger_only",
            "origin_sample_quotas": origin_quotas(epoch_samples),
            "validation_selection": "unchanged_old_anchor_and_old_dagger_balanced",
            "new_appearance_validation": "reported_separately_not_used_for_checkpoint_selection",
            "compatibility_report_sha256": hashlib.sha256(json.dumps(appearance_report, sort_keys=True).encode()).hexdigest(),
            "resolved_cache_refs": [m["resolved_cache_ref"] for m in [*appearance_train, *appearance_val]]}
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
    origin_totals = {}
    temporal_initial = tensor_fingerprint(model, trainable=True)
    if checkpoint:
        epoch, offset, updates = checkpoint["epoch"], checkpoint["batch_offset"], checkpoint["optimizer_updates"]
        if not 0 <= epoch <= args.epochs or not 0 <= offset <= epoch_samples:
            raise ValueError("Invalid recovery checkpoint epoch/batch offset")
        best, totals, previous_seconds = checkpoint["best_validation_objective"], checkpoint["train_source_totals"], checkpoint["cumulative_wall_seconds"]
        if appearance_mode:
            origin_totals = checkpoint["train_origin_totals"]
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
    atomic_json(run / "manifest.json", {"identity": identity, "simulator_only": True, "train_samples": epoch_samples,
                                        "eligible_train_endpoints_including_views": len(train_data),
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
    epoch_archives = EpochArchives(run, nas, identity)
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
        status["epoch_archives"] = epoch_archives.report()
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
                 **({"train_origin_totals": origin_totals} if appearance_mode else {}),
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
            order = train_data.epoch_order(args.seed + epoch, num_samples=epoch_samples, source_weights=weights,
                                          episode_balanced=True, focus_fraction=args.focus_fraction)
            if len(order) != epoch_samples:
                raise ValueError("Retention sampler changed the base epoch sample count")
            epoch_sampling = sampler_audit(train_data, order)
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
                if appearance_mode:
                    accumulate(origin_totals, train_data.origin_labels(ids), rows)
                offset += len(ids)
                updates += 1
                session_updates += 1
                diagnostic("after_update")
            if offset < len(order) or expired():
                break
            model.eval()
            validation, appearance_validation, seen = {}, {}, 0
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
                    labels = np.asarray(val_data.source_labels(ids))
                    if appearance_mode:
                        is_new = np.asarray(val_data.origin_labels(ids)) == "new_dagger"
                        accumulate(validation, labels[~is_new], rows[~is_new])
                        accumulate(appearance_validation, labels[is_new], rows[is_new])
                    else:
                        accumulate(validation, labels, rows)
                    seen += len(ids)
                    write_status()
            if seen != len(val_data):
                break
            evaluations = reports(validation)
            if set(evaluations) != set(validation_weights):
                raise ValueError("Validation lacks a usable anchor/DAgger source")
            score = sum(validation_weights[name] * evaluations[name]["objective"] for name in validation_weights)
            training_reports = reports(totals)
            metric = {"epoch": epoch + 1, "training_sources": training_reports, "validation_sources": evaluations,
                      "training_objective": sum(weights[name] * training_reports[name]["objective"] for name in weights),
                      "training_source_weights": weights,
                      "validation_objective": score, "validation_source_weights": validation_weights,
                      "validation_actual_action_dagger_parent_drift_mse": evaluations["dagger"]["parent_deviation_mse"],
                      "sampler_audit": epoch_sampling,
                      "optimizer_updates": updates, "residual_penalty": args.residual_penalty,
                      "device": device.type, "precision": "fp32", "simulator_only": True}
            if appearance_mode:
                if set(appearance_validation) != {"dagger"}:
                    raise ValueError("Appearance validation has no usable canonical teacher endpoints")
                metric.update(training_origins=reports(origin_totals), validation_appearance_sources=reports(appearance_validation),
                              training_origin_weights=ORIGIN_WEIGHTS)
            with metrics_path.open("a") as stream:
                stream.write(json.dumps(metric, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            epoch += 1
            offset, totals, origin_totals = 0, {}, {}
            improved = best is None or score < best
            best = score if improved else best
            diagnostic("epoch_end")
            if improved:
                save("best.pt")
            save()
            epoch_archives.snapshot(epoch)
            write_status()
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
        status["epoch_archives"] = epoch_archives.close(timeout_seconds=5)
        write_status()


if __name__ == "__main__":
    raise SystemExit(main())
