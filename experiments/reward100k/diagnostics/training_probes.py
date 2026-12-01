"""Paired development-free checks of cycle 538 on four exact full training launches."""
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from drone_nav.catalog_collection import CatalogTeacher, smooth_route
from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
from drone_nav.real_slam_evaluation import fly
from drone_nav.real_slam_model import RealSlamPolicy
from ppo_overnight import TrainingEnv


class ProbeEnv(TrainingEnv):
    def reset_case(self, route):
        observation = self.reset_route(route)
        self._goal_hold_steps = 0
        return observation


def run(route):
    assert route['split'] == 'train' and route['trainingEligible'] and route['scenario'] == 'baseline'
    torch.set_num_threads(1)
    model = RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True, goal_history=True, dense_maps=True)
    model.load_state_dict(torch.load('ppo-overnight-extension-1140/latest.pt', map_location='cpu', weights_only=False)['model'])
    model.cuda().eval()
    hidden = model.initial_state(1)

    @torch.inference_mode()
    def act(frame, state, raster):
        nonlocal hidden
        v = [torch.from_numpy(np.array(x[None])).cuda() for x in (frame, state, raster)]
        action, hidden = model(*v, hidden)
        return action[0].cpu().numpy()

    mapper = partial(make_profile_slam, bridge=Path('linux-stella/run-bridge').resolve(),
                     vocabulary=Path('linux-stella/orb_vocab.fbow').resolve(), mapper_config=DENSE_CONFIG)
    with ProbeEnv(slam_size=448, max_steps=3600) as env:
        row = fly(route, act, env=env, slam_factory=mapper, guard=lambda: None, map_size=96,
                  gps_goal=True, goal_velocity=True, goal_history=True)
        learned = dict(outcome=row['status'], duration_s=row['trace'][-1]['post_action_privileged_diagnostic']['timestamp'])
        env.reset_case(route)
        teacher = CatalogTeacher(env, smooth_route(route, env.scene))
        env._camera = lambda: None
        for _ in range(env.max_steps):
            _, _, done, trunc, info = env.step(teacher.action())
            if done or trunc:
                break
        expert_status = next((k for k, v in [('collision', info['collision']), ('exit', info['out_of_bounds']),
                                              ('success', info['success']), ('timeout', trunc)] if v))
    result = dict(route_id=route['id'], seed=route['seed'], family=route['family'], learned=learned,
                  expert=dict(outcome=expert_status, duration_s=info['simulation_time']))
    return result


if __name__ == '__main__':
    routes = json.loads(Path('data/reward-training-routes.json').read_text())['routes']
    selected = [r for r in routes if r['scenario'] == 'baseline' and r['seed'] in (1840001,1840002,1840003,1840005)]
    assert len(selected) == 4
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, selected))
    Path('ppo-audit-dec1/train-probes.json').write_text(json.dumps(results))
