"""Rescore saved development actions in matched Bullet physics; compare an oracle.

The replay skips unused camera renders after reset. The position and terminal
outcome checks ensure that this shortcut preserves each recorded flight.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np
from drone_nav.catalog_collection import CatalogTeacher, smooth_route
from drone_nav.real_slam_evaluation import Full60Env
from drone_nav.velocity_control import heading_to_world, physical_velocity_action
from reward_v2 import RouteReward

GAMMA = .997


class OrderedRoute:
    def __init__(self, path, start):
        self.points = np.asarray(path)
        self.delta = np.diff(self.points, axis=0)
        self.length = np.linalg.norm(self.delta, axis=1)
        self.starts = np.r_[0., self.length.cumsum()[:-1]]
        self.index = 0
        self.reward = RouteReward(self.project(start)[0])

    def project(self, pos):
        inds = np.arange(max(0, self.index-1), min(len(self.delta), self.index+2))
        t = np.clip(((pos-self.points[inds])*self.delta[inds]).sum(axis=1)/self.length[inds]**2, 0, 1)
        error = np.linalg.norm(pos-self.points[inds]-t[:,None]*self.delta[inds], axis=1)
        j = error.argmin()
        self.index = inds[j]
        return self.starts[self.index]+t[j]*self.length[self.index], error[j]

    def score(self, env, outcome):
        pos = env.raw[:2]
        s, error = self.project(pos)
        target_s = min(s+1, self.starts[-1]+self.length[-1])
        i = min(len(self.length)-1, self.starts.searchsorted(target_s, side='right')-1)
        direction = self.points[i]+self.delta[i]*(target_s-self.starts[i])/self.length[i]-pos
        speed = float(env.raw[10:12]@direction/max(np.linalg.norm(direction), 1e-6))
        clearance = .25
        drone = int(env.aviary.DRONE_IDS[0])
        for obstacle in env.obstacle_ids:
            for contact in env.p.getClosestPoints(drone, obstacle, .25, physicsClientId=env.client):
                clearance = min(clearance, contact[8])
        r = self.reward.step(s, error, clearance, .05, 1., outcome, speed)
        return [r, s, error, clearance, speed]


def run(job):
    root, output, label, ref = job
    with (root/'development'/('final' if label=='oracle' else label)/(ref['episode_id']+'.json')).open() as f:
        flight = json.load(f)
    path = np.asarray(ref['teacher'])
    columns = ['reward','s_m','error_m','clearance_m_capped','aligned_m_s','x','y','z','vx','vy','yaw',
               'command_world_x','command_world_y','command_left','command_yaw_rate','teacher_world_x','teacher_world_y']
    with Full60Env(slam_size=448, max_steps=3600) as env:
        env.reset_case(flight)
        boxes = [[o.x-o.half_x,o.x+o.half_x,o.y-o.half_y,o.y+o.half_y] for o in env.scene.obstacles]
        assert np.allclose(boxes, ref['boxes']) and np.allclose(env.goal[:2], ref['goal'])
        scorer = OrderedRoute(path, env.raw[:2])
        expert = CatalogTeacher(env, smooth_route(dict(approved_path=path,radius=.12),env.scene))
        env._camera = lambda: None
        data = []
        drift = 0.
        for step in range(env.max_steps):
            teacher = expert.action()
            a = teacher if label=='oracle' else flight['trace'][step]['action']
            yaw = float(env.raw[9])
            command = physical_velocity_action(a)
            glob = heading_to_world(command[:2],yaw)
            teacher_world = heading_to_world(physical_velocity_action(teacher)[:2],yaw)
            _, _, done, cut, info = env.step(a)
            outcome = next((k for k,v in [('collision',info['collision']),('exit',info['out_of_bounds']),
                                            ('success',info['success']),('timeout',cut)] if v),None)
            data.append([*scorer.score(env,outcome),*env.raw[:3],*env.raw[10:12],yaw,
                         *glob,command[1],command[2],*teacher_world])
            if label!='oracle':
                old=flight['trace'][step]['post_action_privileged_diagnostic']['world_position']
                drift=max(drift,float(np.linalg.norm(env.raw[:3]-old)))
            if done or cut:
                break
        if label!='oracle':
            if len(data)!=len(flight['trace']) or outcome!=flight['status'] or drift>1e-5:
                raise RuntimeError(f'Replay drift {label} {flight["family"]}: {len(data)}, {outcome}, {drift}')
        contacts=env.p.getContactPoints(bodyA=int(env.aviary.DRONE_IDS[0]),physicsClientId=env.client)
        hit=sorted({env.obstacle_ids.index(c[2]) for c in contacts if c[2] in env.obstacle_ids})
        arr=np.asarray(data)
        result=dict(family=ref['family'],seed=ref['seed'],checkpoint=label,outcome=outcome,steps=len(data),
                    duration=info['simulation_time'],max_replay_drift_m=drift,hit_indices=hit,
                    total=float(arr[:,0].sum()),discounted=float((GAMMA**np.arange(len(arr)))@arr[:,0]),
                    obstacles=[dict(x=o.x,y=o.y,half_x=o.half_x,half_y=o.half_y,kind=o.kind,
                                    height=o.height) for o in env.scene.obstacles])
    np.savez_compressed(output/f'{label}-{ref["family"]}.npz', columns=columns, data=arr)
    (output/f'{label}-{ref["family"]}.json').write_text(json.dumps(result))
    return {k:v for k,v in result.items() if k!='obstacles'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--geometry',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    refs=[r for r in json.loads(args.geometry.read_text())['cycle50'] if r['scenario']=='baseline']
    assert len(refs)==20
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=[(args.root,args.out,label,r) for label in ('final','initial','oracle') for r in refs
          if not (args.out/f"{label}-{r['family']}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run,jobs):
            print(json.dumps(result),flush=True)
