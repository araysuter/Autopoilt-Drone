"""Find recoverable, policy-exposed exits for a diagnostic PPO penalty comparison.

Selection deliberately conditions on a failure of the specified policy and uses only
training layouts. Each case keeps the native goal and the cleared connector from
terminal_smoke_routes.py. The boundary clearance exception applies to the short
new connector only. The probe is not a generalization or success-rate benchmark.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import atan2, cos, sin, pi
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_nav.attitude_collection import atomic_json, file_hash
from drone_nav.catalog_collection import CatalogTeacher, reviewed_geometry, smooth_route
from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
from drone_nav.real_slam_evaluation import fly
from drone_nav.real_slam_model import RealSlamPolicy
from evaluate_v3 import CatalogProbeEnv
from terminal_smoke_routes import SIDES

# Small candidates first. Distance is from the centre to the horizontal bound.
GRID = [(.16,.55, pi/2),(.12,.5,0.),(.22,.75,pi/2),(.16,.55,-pi/2),
        (.12,.50,pi),(.22,.75,-pi/2),(.35,.95,pi),(.30,.8,0.),(.16,.70,0.)]
MILD_GRID = [(.24,.40,pi/2),(.25,.45,0.),(.23,.40,-pi/2),
             (.20,.36,0.),(.32,.55,pi/2),(.36,.62,0.),
             (.18,.30,pi/2),(.20,.32,pi),(.29,.46,pi)]
PARENT_STEPS = 32


def derive(base, gap, speed, heading_offset, grid_index):
    edge = base['initialScenario']['label']
    normal = np.array(dict(SIDES)[edge]); lo_x,hi_x,lo_y,hi_y=base['bounds']
    old = np.array(base['start']); start=old.copy()
    side_x=normal[0]!=0
    axis=0 if side_x else 1
    bound = (hi_x if normal[0]>0 else lo_x) if side_x else (hi_y if normal[1]>0 else lo_y)
    start[axis] = bound-normal[axis]*gap
    yaw = atan2(normal[1],normal[0])+heading_offset
    yaw = atan2(sin(yaw),cos(yaw))
    route = dict(base, id=f"power-{base['seed']}-{edge}-g{grid_index}", cohort='train-parent-exit-sensitivity-v2',
                 start=start.tolist(), approved_path=[start.tolist(),*base['approved_path']],
                 radius=min(.12, gap-.02), initialScenario=dict(base['initialScenario'],position_world_xyz=[*start,1.],
                 velocity_world_xyz=[*(normal*speed),0.],yaw=yaw))
    scene=reviewed_geometry(route)
    # Keep the original obstacle margin along the extra connector. The only
    # intentional exception to the review radius is proximity to the room edge.
    from dataclasses import replace
    from drone_nav.scenes import segment_clear
    padded=replace(scene,bounds=(lo_x-1,hi_x+1,lo_y-1,hi_y+1))
    if not segment_clear(start,old,padded,.4):
        raise ValueError('New boundary connector intersects a buffered obstacle')
    return route


def init(checkpoint,bridge,vocab):
    global actor, mapper
    torch.set_num_threads(1)
    actor=RealSlamPolicy(map_size=96,gps_goal=True,goal_velocity=True,goal_history=True,dense_maps=True)
    actor.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=False)['model']);actor.eval()
    mapper=partial(make_profile_slam,bridge=bridge.resolve(),vocabulary=vocab.resolve(),mapper_config=DENSE_CONFIG)


def verify(route):
    with CatalogProbeEnv(slam_size=448,max_steps=2400) as env:
        env.reset_case(route)
        reference=env.raw.copy();env._camera=lambda:None
        expert=CatalogTeacher(env,smooth_route(route,env.scene))
        for step in range(env.max_steps):
            _,_,done,cut,info=env.step(expert.action())
            if done or cut:break
        er=next(k for k,v in [('success',info['success']),('exit',info['out_of_bounds']),('collision',info['collision']),('timeout',cut)] if v)
        data=dict(route=route['id'],side=route['initialScenario']['label'],expert=er,expert_s=info['simulation_time'])
        if er!='success':return data
    with CatalogProbeEnv(slam_size=448,max_steps=PARENT_STEPS) as env:
        h=actor.initial_state(1);start=None
        @torch.inference_mode()
        def act(frame,state,raster):
            nonlocal h,start
            if start is None:
                start=env.raw.copy();np.testing.assert_array_equal(start,reference)
            inputs=[torch.from_numpy(np.array(o[None])) for o in (frame,state,raster)]
            a,h=actor(*inputs,h);return a[0].numpy()
        flight=fly(route,act,env=env,slam_factory=mapper,guard=lambda:None,map_size=96,
                   gps_goal=True,goal_velocity=True,goal_history=True)
        data.update(parent=flight['status'],parent_steps=len(flight['trace']), final_position=env.raw[:3].tolist())
        return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--bridge',type=Path,default=Path('linux-stella/run-bridge'));p.add_argument('--vocabulary',type=Path,default=Path('linux-stella/orb_vocab.fbow'))
    p.add_argument('--preset',choices=('outward','mild'),default='outward')
    args=p.parse_args();source=json.loads(args.input.read_text());assert source['contract']=='train-terminal-sensitivity-v1'
    grid = GRID if args.preset=='outward' else MILD_GRID
    bases=[r for r in source['routes'] if r['initialScenario']['label']!='obstacle'];assert len(bases)==8
    assert all(r['split']=='train' and r['trainingEligible'] for r in bases)
    args.out.mkdir(exist_ok=False,parents=True)
    receipt=dict(diagnostic_only=True,contract='train-parent-exit-sensitivity-v2',selection='first expert success and deterministic parent exit within 32 decisions per seed; training layouts only',grid=grid,preset=args.preset,
                 source_sha256=file_hash(args.input),checkpoint_sha256=file_hash(args.checkpoint),parent_horizon_steps=PARENT_STEPS)
    found={};search=[]
    with ProcessPoolExecutor(max_workers=2,initializer=init,initargs=(args.checkpoint,args.bridge,args.vocabulary)) as pool:
        for i,(gap,speed,heading) in enumerate(grid):
            candidates=[derive(r,gap,speed,heading,f'{args.preset}-{i}') for r in bases if r['seed'] not in found]
            for route,result in zip(candidates,pool.map(verify,candidates)):
                search.append(result)
                print(json.dumps(result),flush=True)
                if result.get('parent')=='exit' and result['expert']=='success':
                    found[route['seed']]=route
                    # Immutable snapshots; a running learner never gets changed data.
                    atomic_json(args.out/f'qualified-{len(found):02}.json',dict(**receipt,routes=list(found.values()),
                                qualification=[r for r in search if r.get('parent')=='exit' and r['expert']=='success']))
                atomic_json(args.out/'search.json',dict(**receipt,probes=search))
            if len(found)==len(bases):break
    if found:
        atomic_json(args.out/'terminal-smoke-routes.json',dict(**receipt,routes=list(found.values()),
                             qualification=[r for r in search if r.get('parent')=='exit' and r['expert']=='success']))


if __name__=='__main__':main()
