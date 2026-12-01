"""Train-only camera repair and physical qualification of a 19-input simulator policy.

Run from the simulator artifact directory with its checkout on PYTHONPATH.
The visual branch stays frozen. The small repair learns expert controls on
true camera, map and inertial histories, including short learner-driven prefixes.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from ppo_overnight import TrainingEnv

from drone_nav import simulator_goal_history, simulator_goal_velocity, simulator_gps
from drone_nav.attitude_collection import file_hash as digest
from drone_nav.catalog_collection import (
    CatalogTeacher,
    PolicyInertialState,
    smooth_route,
)
from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
from drone_nav.real_slam_model import (
    PARENT_SHA256,
    RealSlamPolicy,
    load_warmstart,
    policy_raster,
)


def policy(path, device):
    net = RealSlamPolicy(
        map_size=96, gps_goal=True, goal_velocity=True, goal_history=True, dense_maps=True
    )
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("action_prior", "none") != "none":
        raise ValueError("Vision repair requires a direct-control checkpoint")
    if "velocity_projection.weight" in saved["model"]:
        net.load_state_dict(saved["model"], strict=True)
    else:
        if digest(path) != PARENT_SHA256:
            raise ValueError("The 13-input warm start must be the registered Recovery96 parent")
        load_warmstart(net, saved)
    return net.to(device).eval()


def teacher_type(name):
    if name == "v3":
        from route_teacher import ProgressAwareTeacher

        return ProgressAwareTeacher
    if name == "historical":
        return CatalogTeacher
    raise ValueError("Unknown route teacher")


def teacher_contract(name):
    if name in ("lidar", "active-depth"):
        from range_control import ACTIVE_DEPTH_CONTRACT, CONTRACT

        return CONTRACT if name == "lidar" else ACTIVE_DEPTH_CONTRACT
    return getattr(teacher_type(name), "contract", "historical-catalog-teacher")


def setup_worker(model_path, teacher_name, bridge_path, vocabulary_path):
    global actor, teacher_mode, bridge, vocabulary
    teacher_mode = teacher_name
    bridge, vocabulary = bridge_path, vocabulary_path
    torch.set_num_threads(1)
    actor = policy(model_path, "cpu")


def infer(net, frame, state, raster, hidden):
    device = next(net.parameters()).device
    inputs = [torch.as_tensor(np.array(o[None]), device=device) for o in (frame, state, raster)]
    with torch.inference_mode():
        action, h = net(*inputs, hidden)
    return action[0].cpu().numpy(), h


def flight(job):
    route, out, mode, steps, prefix = job
    if route["split"] != "train" or not route["trainingEligible"]:
        raise ValueError("Vision repair and checkpoint selection require training launches")
    stem = out / str(route["seed"])
    if stem.with_suffix(".json").exists():
        return json.loads(stem.with_suffix(".json").read_text())
    with TrainingEnv(slam_size=448, max_steps=steps) as env:
        obs = env.reset_route(route)
        env._goal_hold_steps = 0
        if teacher_mode in ("lidar", "active-depth"):
            from functools import partial
            from range_control import RangeActionPrior
            from ppo_v3_env import RouteProjection

            label_action = partial(RangeActionPrior(teacher_mode).command, env)
            projection = RouteProjection(route["approved_path"])
        else:
            path = smooth_route(route, env.scene)
            expert = teacher_type(teacher_mode)(env, path)
            label_action = expert.action
            projection = None
            arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        inertial = PolicyInertialState(env)
        history = simulator_goal_history.ExposureHistory()
        h = actor.initial_state(1)
        arrays = {k: [] for k in ("frame", "state", "map", "label")}
        errors = []
        decisions = []
        recorded = []
        with make_profile_slam(
            env,
            bridge=bridge,
            vocabulary=vocabulary,
            mapper_config=DENSE_CONFIG,
        ) as slam:
            for i in range(steps):
                stamp = obs["timestamp"]
                vis = slam.update(env.slam_frame, stamp)
                raster = policy_raster(vis.raster, 96)
                gps = simulator_gps.gps_features(env.raw[:3], env.raw[9], env.raw[10:13], env.goal)
                state = simulator_gps.policy_state(inertial.update(obs), gps)
                state = simulator_goal_velocity.append_state(
                    state, simulator_goal_velocity.from_gps(gps, env.raw[9], env.raw[10:13])
                )
                state = np.r_[state, history.update(stamp, gps)]
                label = label_action()
                if projection is not None:
                    progress_m, _ = projection.project(env.raw[:2])
                if mode == "assess" or i < prefix:
                    cmd, h = infer(actor, obs["frame"], state, raster, h)
                else:
                    cmd = label
                if mode == "collect":
                    for k, val in zip(arrays, (obs["frame"], state, raster, label)):
                        arrays[k].append(val)
                else:
                    errors.append(np.square(label - cmd))
                    if abs(label[1]) > 0.15:
                        decisions.append(bool(label[1] * cmd[1] > 0))
                recorded.append(env.raw[:2].tolist())
                obs, _, done, trunc, info = env.step(cmd)
                if done or trunc:
                    break
        result = {
            "seed": route["seed"],
            "family": route["family"],
            "mode": mode,
            "steps": i + 1,
            "outcome": next(
                (
                    key
                    for key, flag in [
                        ("collision", info["collision"]),
                        ("exit", info["out_of_bounds"]),
                        ("success", info["success"]),
                        ("cutoff", trunc),
                    ]
                    if flag
                ),
                "cutoff",
            ),
            "progress_m": float(arc[expert.progress]) if projection is None else progress_m,
            "duration_s": float(info["simulation_time"]),
            "dist_to_goal_m": float(np.linalg.norm(env.raw[:2] - env.goal[:2])),
        }
        if mode == "collect":
            np.savez_compressed(stem.with_suffix(".npz"), **arrays)
            result["learner_steps"] = min(prefix, i + 1)
        else:
            result["action_mse"] = np.mean(errors, axis=0).tolist()
            result["lateral_sign_agreed"] = sum(decisions)
            result["lateral_decisions"] = len(decisions)
            result["positions"] = recorded + [env.raw[:2].tolist()]
    temp = stem.with_suffix(".tmp")
    temp.write_text(json.dumps(result))
    temp.replace(stem.with_suffix(".json"))
    print(
        route["family"],
        result["outcome"],
        result["steps"],
        round(result["progress_m"], 2),
        flush=True,
    )
    return result


def batch_flight(a):
    rows = json.loads(a.routes.read_text())["routes"]
    required = set(a.seeds)
    if (
        not required
        or len(required) != len(a.seeds)
        or a.steps < 1
        or a.workers < 1
        or a.prefix < 0
    ):
        raise ValueError(
            "Provide unique training seeds, a positive step limit and worker count, and a nonnegative prefix"
        )
    routes = [r for r in rows if r["seed"] in required and r["scenario"] == a.scenario]
    if len(routes) != len(required):
        raise ValueError("Missing training route")
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "checkpoint_sha256": digest(a.checkpoint),
        "mode": a.mode,
        "limit": a.steps,
        "seeds": sorted(required),
        "learner_prefix": a.prefix,
        "scenario": a.scenario,
        "teacher_contract": teacher_contract(a.teacher),
        "bridge_sha256": digest(a.bridge),
        "vocabulary_sha256": digest(a.vocabulary),
        "source_sha256": digest(__file__),
        "routes_sha256": digest(a.routes),
    }
    identity = a.out / "manifest.json"
    if identity.exists() and json.loads(identity.read_text()) != manifest:
        raise ValueError("Output already belongs to a different run")
    identity.write_text(json.dumps(manifest))
    jobs = [(r, a.out, a.mode, a.steps, a.prefix if a.mode == "collect" else 0) for r in routes]
    with ProcessPoolExecutor(
        max_workers=a.workers, initializer=setup_worker,
        initargs=(a.checkpoint, a.teacher, a.bridge.resolve(), a.vocabulary.resolve())
    ) as pool:
        results = list(pool.map(flight, jobs))
    summary = [{k: v for k, v in r.items() if k != "positions"} for r in results]
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))


def fit(a):
    torch.set_num_threads(2)
    torch.manual_seed(538)
    if a.epochs < 1 or not np.isfinite(a.lr) or a.lr <= 0:
        raise ValueError("Expected positive training epochs and learning rate")
    net = policy(a.checkpoint, a.device)
    for module in (net.backbone, net.visual, net.map_encoder):
        module.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=a.lr)
    episodes = []
    manifest = json.loads((a.data / "manifest.json").read_text())
    if manifest["mode"] != "collect" or manifest["checkpoint_sha256"] != digest(a.checkpoint):
        raise ValueError("Training episodes and initializer differ")
    for seed in manifest["seeds"]:
        with np.load(a.data / f"{seed}.npz") as d, torch.no_grad():
            rgb, state, maps, y = [
                torch.from_numpy(d[k]).to(a.device) for k in ("frame", "state", "map", "label")
            ]
            v = torch.cat([net.encode(x) for x in rgb.split(16)])
            m = torch.cat([net.encode_map(x) for x in maps.split(16)])
            episodes.append((v, state, m, y))
    if len({s for s in manifest["seeds"]}) != len(episodes):
        raise ValueError("Duplicate training route")
    rng = np.random.default_rng(538)
    # Start at a true zero-memory launch for each episode, and detach at truncation boundaries.
    losses = []
    for epoch in range(1, a.epochs + 1):
        order = rng.permutation(len(episodes))
        meters = []
        for batch in (order[i : i + 4] for i in range(0, len(order), 4)):
            selected = [episodes[i] for i in batch]
            lengths = torch.tensor([len(e[0]) for e in selected], device=a.device)
            visual, states, mapped, labels = [
                torch.nn.utils.rnn.pad_sequence(x, batch_first=True) for x in zip(*selected)
            ]
            h = net.initial_state(len(batch))
            for start in range(0, int(lengths.max()), 24):
                end = min(start + 24, visual.shape[1])
                preds = []
                for t in range(start, end):
                    cmd, h = net.forward_encoded(visual[:, t], states[:, t], mapped[:, t], h)
                    preds.append(cmd)
                pred = torch.stack(preds, dim=1)
                target = labels[:, start:end]
                active = torch.arange(start, end, device=a.device)[None, :] < lengths[:, None]
                # Early turns are scarce among long straight teacher segments.
                weight = (1.0 + target[..., 1].abs() + target[..., 2].abs()) * active
                err = torch.nn.functional.smooth_l1_loss(
                    pred, target, reduction="none", beta=0.15
                ).mean(-1)
                loss = (weight * err).sum() / weight.sum().clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                h = h.detach()
                meters.append(loss.item())
        losses.append(float(np.mean(meters)))
    a.out.mkdir(parents=True, exist_ok=True)
    identity = {
        "contract": "train-only-frozen-vision-repair-v1",
        "model": net.metadata(),
        "parent_sha256": digest(a.checkpoint),
        "seeds": manifest["seeds"],
        "collection_manifest_sha256": digest(a.data / "manifest.json"),
        "teacher_contract": manifest.get("teacher_contract", "historical-catalog-teacher"),
        "frames": sum(len(e[0]) for e in episodes),
        "epochs": a.epochs,
        "lr": a.lr,
        "losses": losses,
    }
    dest = a.out / "candidate.pt"
    if dest.exists():
        raise FileExistsError(dest)
    temp = dest.with_suffix(".tmp")
    torch.save(
        {"model": net.state_dict(), "metadata": net.metadata(), "vision_repair": identity}, temp
    )
    temp.replace(dest)
    identity["sha256"] = digest(dest)
    (a.out / "fit.json").write_text(json.dumps(identity, indent=2))
    print(identity["sha256"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("collect", "assess"):
        s = sub.add_parser(mode)
        s.add_argument("--checkpoint", type=Path, required=True)
        s.add_argument("--routes", type=Path, default=Path("data/reward-training-routes.json"))
        s.add_argument("--seeds", nargs="+", type=int, required=True)
        s.add_argument("--workers", type=int, default=3)
        s.add_argument(
            "--scenario",
            choices=("baseline", "cross-track-late-correction", "near-goal-overshoot"),
            default="baseline",
        )
        s.add_argument("--teacher", choices=("historical", "v3", "lidar", "active-depth"), default="historical")
        s.add_argument("--bridge", type=Path, default=Path("linux-stella/run-bridge"))
        s.add_argument("--vocabulary", type=Path, default=Path("linux-stella/orb_vocab.fbow"))
        s.add_argument("--steps", type=int, default=180)
        s.add_argument("--prefix", type=int, default=12)
        s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("fit")
    s.add_argument("--checkpoint", type=Path, required=True)
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--epochs", type=int, default=8)
    s.add_argument("--lr", type=float, default=0.00025)
    s.add_argument("--device", default="cpu")
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("stage-parent")
    s.add_argument("--checkpoint", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.mode == "fit":
        fit(a)
    elif a.mode == "stage-parent":
        torch.set_num_threads(1)
        net = policy(a.checkpoint, "cpu")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.exists():
            raise FileExistsError(a.out)
        temp = a.out.with_suffix(".tmp")
        torch.save(
            {
                "model": net.state_dict(),
                "metadata": net.metadata(),
                "parent_sha256": digest(a.checkpoint),
                "experiment": "healthy-parent-sim-v7-zero-new-projections",
            },
            temp,
        )
        temp.replace(a.out)
    else:
        batch_flight(a)
