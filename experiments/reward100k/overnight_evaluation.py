"""Matched simulator flights at historical and extended time limits."""
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import torch
from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
from drone_nav.real_slam_evaluation import Full60Env, fly
from drone_nav.real_slam_model import RealSlamPolicy
from drone_nav.recovery96_evaluation import evaluation_plan

RUN = Path('ppo-overnight-01')


def initialize():
    global policy, loaded, factory
    torch.set_num_threads(1)
    policy = RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True,
                            goal_history=True, dense_maps=True).cuda().eval()
    loaded = None
    factory = partial(make_profile_slam, bridge=Path('linux-stella/run-bridge'),
                      vocabulary=Path('linux-stella/orb_vocab.fbow'), mapper_config=DENSE_CONFIG)


def evaluate(job):
    global loaded
    label, path, case = job
    if loaded != path:
        policy.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model'])
        loaded = path
    full = case['scenario'] == 'baseline'
    old_limit = 1200 if full else 400
    new_limit = 3600 if full else 1200
    hidden = policy.initial_state(1)

    @torch.inference_mode()
    def act(frame, state, raster):
        nonlocal hidden
        inputs = [torch.from_numpy(x[None]).cuda() for x in (frame, state, raster)]
        action, hidden = policy(*inputs, hidden)
        return action[0].cpu().numpy()

    with Full60Env(slam_size=448, max_steps=new_limit) as env:
        row = fly(case, act, env=env, slam_factory=factory, guard=lambda: None,
                  map_size=96, gps_goal=True, goal_velocity=True, goal_history=True)
    dest = RUN/'development'/label
    dest.mkdir(parents=True, exist_ok=True)
    file = dest/(case['episode_id']+'.json')
    tmp = file.with_suffix('.tmp')
    tmp.write_text(json.dumps(row))
    tmp.replace(file)
    old_status = row['status'] if len(row['trace']) <= old_limit else 'timeout'
    return label, case['scenario'], old_status, row['status']


if __name__ == '__main__':
    while not (RUN/'final.json').exists():
        time.sleep(10)
    final = json.loads((RUN/'final.json').read_text())
    models = [('initial', 'studio-improved150/epoch-020.pt'), ('final', final['checkpoint'])]
    jobs = [(label, path, case) for case in evaluation_plan('full') for label, path in models]
    counts = Counter()
    with ProcessPoolExecutor(max_workers=4, initializer=initialize) as pool:
        for i, (label, scenario, old, extended) in enumerate(pool.map(evaluate, jobs), 1):
            counts[label, scenario, 'historical', old] += 1
            counts[label, scenario, 'extended', extended] += 1
            rows = [dict(checkpoint=k[0], scenario=k[1], horizon=k[2], outcome=k[3], flights=v)
                    for k, v in sorted(counts.items())]
            tmp = RUN/'evaluation.tmp'
            tmp.write_text(json.dumps(dict(completed=i, expected=len(jobs), outcomes=rows)))
            tmp.replace(RUN/'evaluation.json')
