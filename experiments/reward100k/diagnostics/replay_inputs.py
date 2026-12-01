"""Compare the same simulator launch under native or prerecorded actions.

Writes the first 96 RGB, state and map observations for input substitution and
a compact step trace for the entire launch. No weights or training data change.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random

import numpy as np
import torch

from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
from drone_nav.real_slam_evaluation import Full60Env, fly
from drone_nav.real_slam_model import RealSlamPolicy
from drone_nav.recovery96_evaluation import evaluation_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--bridge', type=Path, required=True)
    parser.add_argument('--vocab', type=Path, required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--actions', type=Path)
    parser.add_argument('--limit', type=int, default=1200)
    args = parser.parse_args()
    torch.manual_seed(415)
    np.random.seed(415)
    random.seed(415)
    torch.set_num_threads(1)
    if args.device == 'cuda':
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    args.out.mkdir(parents=True, exist_ok=False)
    case = next(c for c in evaluation_plan('full')
                if c['family'] == 'staggered_poles' and c['scenario'] == 'baseline')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True,
                           goal_history=True, dense_maps=True).to(args.device).eval()
    model.load_state_dict(saved['model'])
    del saved
    preset = None if args.actions is None else json.loads(args.actions.read_text())
    archive = {k: [] for k in ('rgb', 'state', 'raster', 'raw', 'mu')}
    actions = []
    hidden = model.initial_state(1)
    with Full60Env(slam_size=448, max_steps=args.limit) as env:
        @torch.inference_mode()
        def act(rgb, state, raster):
            nonlocal hidden
            inputs = [torch.as_tensor(np.array(x[None]), device=args.device) for x in (rgb, state, raster)]
            mu, hidden = model(*inputs, hidden)
            mu = mu[0].cpu().numpy()
            index = len(actions)
            if index < 96:
                for key, x in zip(archive, (rgb, state, raster, env.raw, mu)):
                    archive[key].append(x.copy())
            actions.append(mu.tolist())
            return mu if preset is None else preset[index]

        def factory(environment):
            return make_profile_slam(environment, bridge=args.bridge.resolve(),
                                     vocabulary=args.vocab.resolve(), mapper_config=DENSE_CONFIG)

        row = fly(case, act, env=env, slam_factory=factory, guard=lambda: None, map_size=96,
                  gps_goal=True, goal_velocity=True, goal_history=True)
        meta = dict(dt=env.dt, substeps=env.substeps, device=args.device,
                    software={p: version(p) for p in ['torch', 'numpy', 'Pillow', 'pybullet']},
                    arch=platform.machine(), checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(),
                    vocab_sha256=sha256(args.vocab.read_bytes()).hexdigest(),
                    bridge_sha256=sha256(args.bridge.read_bytes()).hexdigest())
    np.savez_compressed(args.out/'inputs.npz', **{key: np.stack(vals) for key, vals in archive.items()})
    (args.out/'flight.json').write_text(json.dumps(dict(**row, policy_actions=actions, meta=meta)))
    print(json.dumps(dict(case=case['episode_id'], status=row['status'], steps=len(actions), **meta)), flush=True)


if __name__ == '__main__':
    main()
