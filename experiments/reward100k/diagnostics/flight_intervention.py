"""Paired simulator diagnostics, with one intervention per flight and no gradients."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
from pathlib import Path
import numpy as np
import torch
from drone_nav.catalog_collection import CatalogTeacher, smooth_route
from drone_nav.real_slam_evaluation import Full60Env, fly
from drone_nav.real_slam_model import RealSlamPolicy
from drone_nav.dense_stella import make_profile_slam, DENSE_CONFIG
from launch_vision import CASES


def setup(calibrated=None):
    global models, factory
    torch.set_num_threads(1)
    final=torch.load('ppo-overnight-extension-1140/latest.pt',map_location='cpu',weights_only=False)['model']
    parent=torch.load('hf-parent/epoch-005.pt',map_location='cpu',weights_only=False)['model']
    models={}
    for label in ('native','parent_rgb'):
        weights=final if label=='native' else {k:parent[k] if k.startswith(('visual.','backbone.')) else v for k,v in final.items()}
        model=RealSlamPolicy(map_size=96,gps_goal=True,goal_velocity=True,goal_history=True,dense_maps=True)
        model.load_state_dict(weights)
        models[label]=model.cuda().eval()
    if calibrated:
        stats=torch.load(calibrated,map_location='cpu',weights_only=True)
        assert all(k.startswith('backbone.') and k.endswith(('running_mean','running_var','num_batches_tracked')) for k in stats)
        m=RealSlamPolicy(map_size=96,gps_goal=True,goal_velocity=True,goal_history=True,dense_maps=True)
        m.load_state_dict({**final,**stats})
        models['train_bn']=m.cuda().eval()
    factory=partial(make_profile_slam,bridge=Path('linux-stella/run-bridge').resolve(),
                    vocabulary=Path('linux-stella/orb_vocab.fbow').resolve(),mapper_config=DENSE_CONFIG)


def run(job):
    mode,ref,out=job
    model=models.get(mode,models['native'])
    hidden=model.initial_state(1)
    expert=None
    pos=[]
    with Full60Env(slam_size=448,max_steps=1200) as env:
        @torch.inference_mode()
        def act(frame,state,raster):
            nonlocal expert,hidden
            if expert is None and mode=='expert_xy_4s':
                expert=CatalogTeacher(env,smooth_route(dict(approved_path=ref['teacher'],radius=.12),env.scene))
            xi=[torch.as_tensor(np.array(x[None]),device='cuda') for x in (frame,state,raster)]
            a,hidden=model(*xi,hidden)
            cmd=a[0].cpu().numpy().copy()
            if mode=='no_yaw':
                cmd[2]=0.
            if expert is not None and env.steps<80:
                cmd[:2]=expert.action()[:2]
            pos.append(env.raw[:3].tolist())
            return cmd
        case={k:ref[k] for k in ('episode_id','scenario','seed','family','layout_id')}
        row=fly(case,act,env=env,slam_factory=factory,guard=lambda:None,map_size=96,
                gps_goal=True,goal_velocity=True,goal_history=True)
        pos.append(env.raw[:3].tolist())
        contacts=env.p.getContactPoints(bodyA=int(env.aviary.DRONE_IDS[0]),physicsClientId=env.client)
        hit=sorted({env.obstacle_ids.index(c[2]) for c in contacts if c[2] in env.obstacle_ids})
        result=dict(mode=mode,family=ref['family'],status=row['status'],n=len(row['trace']),
                    duration=row['trace'][-1]['post_action_privileged_diagnostic']['timestamp'],
                    hit=hit,end=pos[-1],max_x=float(np.max(np.array(pos)[:,0])))
    np.savez_compressed(out/(mode+'-'+ref['family']+'.npz'),pos=pos)
    (out/(mode+'-'+ref['family']+'.json')).write_text(json.dumps(result))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--calibrated',type=Path,help='Evaluate a normalization-only intervention on the same seven early crashes')
    args=p.parse_args()
    d=Path('ppo-audit-dec1');out=d/'interventions';out.mkdir(exist_ok=True)
    refs=[r for r in json.load(open('heatmap-report/data.json'))['cycle50'] if r['scenario']=='baseline']
    jobs=[]
    for r in refs:
        final=json.loads((d/'rewards'/('final-'+r['family']+'.json')).read_text())
        if args.calibrated:
            modes=['train_bn'] if r['family'] in CASES else []
        else:
            modes=['native','no_yaw'] if final['outcome']=='exit' else ['native','parent_rgb','expert_xy_4s'] if r['family'] in CASES else []
        jobs.extend((m,r,out) for m in modes if not (out/(m+'-'+r['family']+'.json')).exists())
    with ProcessPoolExecutor(max_workers=args.workers,initializer=setup,initargs=(args.calibrated,)) as pool:
        for f in as_completed([pool.submit(run,j) for j in jobs]):
            print(json.dumps(f.result()),flush=True)
