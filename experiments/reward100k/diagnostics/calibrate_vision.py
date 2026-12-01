"""Change only BatchNorm running statistics in memory and measure RGB sensitivity.

Calibration uses camera renders on training routes. The independent probe keeps
the map and telemetry fixed while it substitutes eleven different simulator images.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from drone_nav.catalog_collection import CatalogVelocityEnv
from drone_nav.real_slam_model import RealSlamPolicy
from visual_signal import describe


def training_frames(routes):
    frames = []
    with CatalogVelocityEnv(slam_size=448) as env:
        for route in routes:
            assert route['split'] == 'train' and route['trainingEligible']
            env.reset_route(route)
            points = np.array(route['approved_path'])
            delta = np.diff(points, axis=0)
            lengths = np.linalg.norm(delta, axis=1)
            cumulative = np.r_[0., np.cumsum(lengths)]
            for k, fraction in enumerate(np.linspace(.015, .96, 8)):
                s = cumulative[-1] * fraction
                i = cumulative.searchsorted(s, side='right') - 1
                xy = points[i] + (s - cumulative[i]) * delta[i] / lengths[i]
                yaw = np.arctan2(delta[i, 1], delta[i, 0]) + (-.45, .0, .45, .12)[k % 4]
                quat = env.p.getQuaternionFromEuler((0., 0., yaw))
                pose = [*xy, 1.]
                env.p.resetBasePositionAndOrientation(int(env.aviary.DRONE_IDS[0]), pose, quat,
                                                       physicsClientId=env.client)
                env.raw[:3], env.raw[3:7] = pose, quat
                frames.append(env._camera().copy())
    return np.stack(frames)


def measure(model, probe):
    model.eval()
    obs = [torch.from_numpy(np.array(probe['rgb']))]
    for field in ('state', 'raster'):
        obs.append(torch.from_numpy(np.stack([probe[field]] * len(obs[0]))))
    visual = model.encode(obs[0])
    actions, _ = model.forward_encoded(visual, obs[1], model.encode_map(obs[2]), model.initial_state(len(visual)))
    return dict(features=describe(visual)['different_image_rms'], actions=describe(actions)['different_image_rms'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--save-stats', type=Path)
    args = p.parse_args()
    root = args.out.parent
    torch.set_num_threads(2)
    model = RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True, goal_history=True, dense_maps=True)
    final = torch.load('ppo-overnight-extension-1140/latest.pt', map_location='cpu', weights_only=False)['model']
    model.load_state_dict(final)
    probe = np.load(root/'visual-sample.npz')
    routes = [r for r in json.loads(Path('data/reward-training-routes.json').read_text())['routes'] if r['scenario']=='baseline']
    frames = training_frames(routes)
    rng = np.random.default_rng(538)
    batchnorm = [m for m in model.backbone.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    with torch.inference_mode():
        before = measure(model, probe)
        for m in batchnorm:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        for indices in np.array_split(rng.permutation(len(frames)), len(frames)//16):
            model.encode(torch.from_numpy(frames[indices]))
        after = measure(model, probe)
    assert all(torch.equal(param.cpu(), final[name]) for name, param in model.named_parameters())
    parent = torch.load('hf-parent/epoch-005.pt', map_location='cpu', weights_only=False)['model']
    keys = [name for name, _ in model.named_buffers()
            if name.startswith('backbone.') and name.endswith(('running_mean', 'running_var', 'num_batches_tracked'))]
    inherited = sum(torch.equal(parent[name], final[name]) for name in keys)
    if args.save_stats:
        torch.save({name: model.state_dict()[name].cpu() for name in keys}, args.save_stats)
    result = dict(routes=len(routes), training_frames=len(frames), independent_images=len(probe['rgb']),
                  layers=len(batchnorm), inherited_buffers=inherited, checked_buffers=len(keys),
                  before=before, after=after)
    args.out.write_text(json.dumps(result))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
