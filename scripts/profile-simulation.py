#!/usr/bin/env python3
"""Bounded headless expert profile; writes no datasets, checkpoints, or videos."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_nav.sim import VisualDroneEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error("--steps must be 1..1000")
    totals = defaultdict(float)
    counts = defaultdict(int)

    def wrap(owner, name, label):
        original = getattr(owner, name)
        def timed(*a, **kw):
            start = perf_counter()
            try:
                return original(*a, **kw)
            finally:
                totals[label] += perf_counter() - start
                counts[label] += 1
        setattr(owner, name, timed)
        return original

    with VisualDroneEnv(gui=False, max_steps=max(args.steps + 1, 400)) as env:
        env.reset(seed=0)
        for _ in range(5):
            _, _, done, truncated, _ = env.step(env.teacher_action())
            if done or truncated:
                env.reset(seed=0)
        wrap(env, "_camera", "camera_total")
        original_render = wrap(env.p, "getCameraImage", "render")
        wrap(env.controller, "computeControl", "pid")
        wrap(env.aviary, "step", "aviary_step")
        wrap(env.p, "getContactPoints", "contacts")
        sim_seconds = 0.
        start = perf_counter()
        try:
            for i in range(args.steps):
                action_start = perf_counter()
                action = env.teacher_action()
                totals["teacher"] += perf_counter() - action_start
                previous = env._ticks
                _, _, done, truncated, _ = env.step(action)
                sim_seconds += (env._ticks - previous) * env.dt
                if (done or truncated) and i + 1 < args.steps:
                    reset_start = perf_counter()
                    env.reset(seed=i + 1)
                    totals["reset"] += perf_counter() - reset_start
        finally:
            wall = perf_counter() - start
            env.p.getCameraImage = original_render
    print(json.dumps({"platform": platform.platform(), "steps": args.steps,
        "wall_seconds": wall, "simulation_seconds": sim_seconds,
        "steps_per_second": args.steps / wall, "realtime_factor": sim_seconds / wall,
        "seconds": dict(totals), "calls": dict(counts),
        "camera_nonrender_seconds": totals["camera_total"] - totals["render"],
        "note": "camera nonrender includes camera setup and JPEG encode/decode; nested timings are not additive"}, indent=2))


if __name__ == "__main__":
    main()
