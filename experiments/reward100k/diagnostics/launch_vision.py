"""Measure what the actor sees before its first collision on seven matched launches."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from drone_nav.catalog_collection import CAMERA_PITCH_DEG, CAMERA_RENDER_SIZE, PolicyInertialState
from drone_nav.dense_stella import make_profile_slam, DENSE_CONFIG
from drone_nav.real_slam_evaluation import Full60Env
from drone_nav.real_slam_model import RealSlamPolicy, policy_raster
from drone_nav import simulator_gps, simulator_goal_velocity, simulator_goal_history

CASES=('wide_slalom','offset_corridor','central_islands','dense_forest','double_chicane','crate_maze','side_switch')


def mask_and_range(env, body):
    p = env.p
    rot = np.asarray(p.getMatrixFromQuaternion(env.raw[3:7])).reshape(3,3)
    eye = env.raw[:3]+rot@np.array([.06,0.,.025])
    pitch = np.deg2rad(CAMERA_PITCH_DEG)
    forward = rot@np.array([np.cos(pitch),0.,np.sin(pitch)])
    up = rot@np.array([-np.sin(pitch),0.,np.cos(pitch)])
    view = p.computeViewMatrix(eye,eye+forward,up)
    near, far = .03,25.
    proj = p.computeProjectionMatrixFOV(90,1.,near,far)
    _,_,_,depth,ids = p.getCameraImage(CAMERA_RENDER_SIZE,CAMERA_RENDER_SIZE,
        viewMatrix=view,projectionMatrix=proj,renderer=p.ER_TINY_RENDERER,
        flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX,physicsClientId=env.client)
    dims = (CAMERA_RENDER_SIZE, CAMERA_RENDER_SIZE)
    mask = (np.asarray(ids).reshape(dims) & ((1<<24)-1))==body
    dist = far*near/(far-(far-near)*np.asarray(depth).reshape(dims)[mask])
    return mask, (float(dist.min()) if dist.size else None)


def run(flight, model, hit, root, label):
    hidden = model.initial_state(2)
    rows=[]
    with Full60Env(slam_size=448,max_steps=3600) as env:
        obs=env.reset_case(flight)
        body=env.obstacle_ids[hit]
        inertial=PolicyInertialState(env)
        hist=simulator_goal_history.ExposureHistory()
        loc,orn=env.p.getBasePositionAndOrientation(body,physicsClientId=env.client)
        with make_profile_slam(env,bridge=Path('linux-stella/run-bridge').resolve(),
                               vocabulary=Path('linux-stella/orb_vocab.fbow').resolve(),mapper_config=DENSE_CONFIG) as slam:
            for i in range(40):
                frame=obs['frame']
                stamp=obs['timestamp']
                vis=slam.update(env.slam_frame,stamp)
                raster=policy_raster(vis.raster,96)
                gps=simulator_gps.gps_features(env.raw[:3],env.raw[9],env.raw[10:13],env.goal)
                state=simulator_gps.policy_state(inertial.update(obs),gps)
                state=simulator_goal_velocity.append_state(state,simulator_goal_velocity.from_gps(gps,env.raw[9],env.raw[10:13]))
                state=np.r_[state,hist.update(stamp,gps)]
                mask,dist=mask_and_range(env,body)
                # Remove only the physically contacted object for an alternative RGB exposure.
                # Both actor histories keep the same real map, IMU, simulator GPS and applied action.
                env.p.resetBasePositionAndOrientation(body,[loc[0],loc[1],-100.],orn,physicsClientId=env.client)
                try:
                    empty=env._camera().copy()
                finally:
                    env.p.resetBasePositionAndOrientation(body,loc,orn,physicsClientId=env.client)
                with torch.inference_mode():
                    inputs=[torch.as_tensor(v,device='cuda') for v in (np.stack([frame,empty]),np.stack([state,state]),np.stack([raster,raster]))]
                    a,hidden=model(*inputs,hidden)
                if i in (0,20) and label=='final':
                    stem=f'{flight["family"]}-{i:02}'
                    Image.fromarray(frame).save(root/(stem+'.png'))
                    Image.fromarray((mask*255).astype(np.uint8)).resize((224,224),Image.Resampling.NEAREST).save(root/(stem+'-mask.png'))
                act=a.cpu().numpy()
                applied=flight['trace'][i]['action']
                obs,_,done,cut,_=env.step(applied)
                old=flight['trace'][i]['post_action_privileged_diagnostic']['world_position']
                assert np.linalg.norm(np.asarray(old)-env.raw[:3])<1e-5 and not(done or cut)
                rows.append(dict(t=stamp,visible_pct=100*float(mask.mean()),optical_depth_m=dist,status=vis.status,
                                 nonzero=int(np.count_nonzero(raster)),mu=act[0].tolist(),without_hit=act[1].tolist(),
                                 recorded=applied,changed_rgb_pct=100*float(np.any(frame!=empty,axis=2).mean())))
    return rows


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--rewards',type=Path,required=True)
    opt=parser.parse_args()
    root=opt.out
    root.mkdir(parents=True,exist_ok=True)
    model=RealSlamPolicy(map_size=96,gps_goal=True,goal_velocity=True,goal_history=True,dense_maps=True).cuda()
    for label,snap in [('initial','studio-improved150/epoch-020.pt'),('final','ppo-overnight-extension-1140/latest.pt')]:
        model.load_state_dict(torch.load(snap,map_location='cpu',weights_only=False)['model'])
        model.eval()
        src=Path('ppo-class-evaluation-1100/development')/label
        for path in sorted(src.glob('*-baseline.json')):
            flight=json.loads(path.read_text())
            fam=flight['family']
            if fam not in CASES:
                continue
            hit=json.loads((opt.rewards/f'{label}-{fam}.json').read_text())['hit_indices']
            assert len(hit)==1
            rows=run(flight,model,hit[0],root,label)
            (root/f'{label}-{fam}.json').write_text(json.dumps(rows))
            print(label,fam,rows[0]['visible_pct'],flush=True)
