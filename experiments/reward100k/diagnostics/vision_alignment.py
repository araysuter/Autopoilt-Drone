"""Counterfactual camera swaps on synchronized, held-out training-layout approach sequences.

Replay each episode with its own camera or each other layout's camera. Telemetry,
SLAM, frame order, teacher targets, and initial memory are identical within a pair.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from vision_repair import policy


def evaluate(model, records, device):
    sequences = []
    for rgb, state, raster, label in records:
        features = model.encode(torch.as_tensor(rgb, device=device))
        maps = model.encode_map(torch.as_tensor(raster, device=device))
        sequences.append(
            (
                features,
                torch.as_tensor(state, device=device),
                maps,
                torch.as_tensor(label, device=device),
            )
        )
    pairs = []
    n = len(sequences)
    for i, (features, state, raster, labels) in enumerate(sequences):
        h = model.initial_state(n)
        commands = []
        for t in range(len(state)):
            images = torch.stack([s[0][t] for s in sequences])
            mu, h = model.forward_encoded(
                images, state[t].expand(n, -1), raster[t].expand(n, -1), h
            )
            commands.append(mu)
        commands = torch.stack(commands, dim=1).cpu().numpy()
        actual = commands[i]
        other = np.delete(commands, i, axis=0)
        labels = labels.cpu().numpy()
        pairs.append(
            {
                "own_mse": float(np.mean((actual - labels) ** 2)),
                "swapped_mse": float(np.mean((other - labels) ** 2)),
                "own_turn_mse": float(np.mean((actual[:, 1:] - labels[:, 1:]) ** 2)),
                "swapped_turn_mse": float(np.mean((other[:, :, 1:] - labels[:, 1:]) ** 2)),
                "action_rms_delta": float(np.sqrt(np.mean((actual - other) ** 2))),
            }
        )
    return {"pairs": pairs, "mean": {k: float(np.mean([d[k] for d in pairs])) for k in pairs[0]}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("checkpoints", nargs="+", type=Path)
    a = p.parse_args()
    manifest = json.loads((a.data / "manifest.json").read_text())
    seeds = manifest["seeds"]
    samples = []
    torch.set_num_threads(2)
    for s in seeds:
        with np.load(a.data / f"{s}.npz") as d:
            samples.append(tuple(d[k][:40] for k in ("frame", "state", "map", "label")))
    steps = min(len(s[0]) for s in samples)
    samples = [[x[:steps] for x in s] for s in samples]
    report = {"steps": steps, "seeds": seeds, "models": {}}
    with torch.inference_mode():
        for file in a.checkpoints:
            saved = torch.load(file, map_location="cpu", weights_only=False)
            if set(saved.get("vision_repair", {}).get("seeds", [])) & set(seeds):
                raise RuntimeError("Fit/evaluation route overlap")
            del saved
            model = policy(file, a.device)
            report["models"][str(file)] = evaluate(model, samples, a.device)
    a.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v["mean"] for k, v in report["models"].items()}))
