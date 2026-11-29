"""Collect DAgger expert queries on actual policy trajectory prefixes in the simulator."""
import argparse
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import dense_stella, simulator_goal_velocity, simulator_gps
from .attitude_collection import atomic_json
from .catalog_collection import CatalogTeacher, PolicyInertialState, smooth_route
from .hold_collection import HoldEnv, stop_action
from .improved_correction_data import CONTRACT, SEED_BASE
from .prepare_gps_dataset import digest
from .real_slam_model import PARENT_SHA256, RealSlamPolicy, load_warmstart, policy_raster
from .scene_suite import CORRECTIVE_PERTURBATION, DIVERSE_FAMILIES, generate_suite_scene
from .scenes import plan_route, segment_clear
from .simulator_goal_history import ExposureHistory

STYLES = ('warm-sun', 'cool-shadow', 'dusty-dusk', 'light-transition')


class TrainingEnv(HoldEnv):
    def _prepare_suite_camera(self):
        super()._prepare_suite_camera()
        # Seeded textures are produced by the registered native camera. Vary
        # physical material tint/specular response independently of geometry.
        rng = np.random.default_rng(self.scene.seed+703)
        for body in self.obstacle_ids:
            self.p.changeVisualShape(body,-1,rgbaColor=[*rng.uniform(.55,1,3),1],
                                     specularColor=rng.uniform(.02,.7,3),physicsClientId=self.client)

    def _camera(self):
        super()._camera()
        # Calibrated post-exposure color gain acts identically on mapper and policy.
        gains = {'warm-sun':(1.16,1.03,.85), 'cool-shadow':(.73,.85,.98),
                 'dusty-dusk':(.83,.66,.50), 'light-transition':(.82,.82,.93)}
        step = self._ticks // self.substeps
        gain = np.asarray(gains[self.style])
        if self.style == 'light-transition' and 45 <= step < 90:
            gain = gain * .08
        pixels = np.clip(self.slam_frame * gain,0,255).astype(np.uint8)
        img = self.Image.fromarray(pixels)
        raw = BytesIO()
        img.save(raw,format='JPEG',quality=self.jpeg_quality)
        self.slam_frame_jpeg = raw.getvalue()
        raw.seek(0)
        with self.Image.open(raw) as encoded:
            decoded = encoded.convert('RGB')
            self.slam_frame = np.asarray(decoded)
            self._frame = np.asarray(decoded.resize((224,224),self.Image.Resampling.LANCZOS))
        return self._frame


def geometry(i):
    seed, family = SEED_BASE+i, DIVERSE_FAMILIES[i]
    scene = generate_suite_scene(seed,family,perturbation=CORRECTIVE_PERTURBATION)
    points = plan_route(scene,clearance=.40)
    # Use an interior, clearance-checked approach so a short on-policy probe
    # encounters the actual geometry before the collection cutoff.
    original = smooth_route(dict(approved_path=points,radius=.4),scene)
    index = min(len(original)-3, max(1,len(original)//4+i%5))
    points = original[index:]
    yaw = float(np.arctan2(*(points[1]-points[0])[::-1]))
    route = dict(seed=seed,family=family,start=points[0].tolist(),goal=list(scene.goal),bounds=list(scene.bounds),
                 obstacles=[[o.x-o.half_x,o.x+o.half_x,o.y-o.half_y,o.y+o.half_y] for o in scene.obstacles],
                 initialScenario=dict(position_world_xyz=[*points[0],1.],velocity_world_xyz=[0.,0.,0.],
                                      angular_velocity_world_xyz=[0.,0.,0.],yaw=yaw))
    return route,points


@torch.inference_mode()
def flight(model, paths, i, steps):
    route, path = geometry(i)
    style = STYLES[i%len(STYLES)]
    data = {k:[] for k in ('images','state','packed_maps','policy_actions','expert_actions','timestamps',
                            'tracking','lineage','pre_xyz','post_xyz','applied_actions','completion_lag_ms')}
    trigger, first = None,None
    outcome = 'bounded_probe'
    hidden = model.initial_state(1)
    history = ExposureHistory()
    with TrainingEnv(slam_size=448,max_steps=steps+1) as env:
        env.style = style
        obs = env.reset_route(route)
        teacher = CatalogTeacher(env,path)
        imu = PolicyInertialState(env)
        with dense_stella.make_profile_slam(env,bridge=paths['bridge'],vocabulary=paths['vocabulary'],
                                           mapper_config=dense_stella.DENSE_CONFIG) as slam:
            start=time.monotonic()
            for j in range(steps):
                t=float(obs['timestamp'])
                if abs(t-j/20)>1e-7 or obs['frame_timestamp'] != t:
                    raise ValueError('Simulator camera timestamp disagrees with policy step')
                due=start+t
                time.sleep(max(0,due-time.monotonic()))
                vision=slam.update(env.slam_frame,t)
                lag=1000*(time.monotonic()-due)
                gps=simulator_gps.gps_features(env.raw[:3],env.raw[9],env.raw[10:13],env.goal)
                state=simulator_gps.policy_state(imu.update(obs),gps)
                state=simulator_goal_velocity.append_state(state,simulator_goal_velocity.from_gps(gps,env.raw[9],env.raw[10:13]))
                state=np.concatenate([state,history.update(t,gps)]).astype(np.float32)
                raster=policy_raster(vision.raster,96)
                action,hidden=model(*(torch.from_numpy(np.array(x,copy=True)[None]) for x in (obs['frame'],state,raster)),hidden)
                action=action[0].numpy()
                expert=teacher.action()
                if np.linalg.norm(env.raw[:2]-env.goal[:2])<.55 and segment_clear(env.raw[:2],env.goal[:2],env.scene,.40):
                    expert=stop_action(env,teacher.headings[-1])
                pre=env.raw[:3].copy()
                if j>=10 and first is None:
                    if vision.status=='lost':
                        trigger='observed_tracking_loss'
                    elif np.min(np.linalg.norm(path-pre[:2],axis=1))>.25:
                        trigger='observed_cross_track'
                    elif np.max(np.abs(expert-action))>.22:
                        trigger='expert_policy_disagreement'
                    if trigger:
                        first=j
                frame=obs['frame'].copy()
                obs,_,done,truncated,info=env.step(action)
                values=(frame,state,np.packbits(raster,bitorder='little'),action,np.asarray(expert,np.float32),t,
                        vision.status,vision.map_lineage,pre,env.raw[:3].copy(),info['applied_action'],lag)
                for key,v in zip(data,values,strict=True): data[key].append(v)
                if done or truncated:
                    outcome='collision' if info['collision'] else 'exit' if info['out_of_bounds'] or info.get('altitude_violation') else 'success' if info['success'] else 'timeout'
                    break
    n=len(data['state'])
    row=dict(route_id=f"onpolicy-{route['seed']}",seed=route['seed'],family=route['family'],scenario='interior-approach',
             style=style,n=n,takeover_step=first,trigger=trigger,outcome=outcome,split='train',
             tracking=dict(Counter(data['tracking'])),tracked_frames=data['tracking'].count('tracked'))
    return row,{**{k:np.asarray(v) for k,v in data.items()},'expert_mask':np.arange(n)>=(first if first is not None else n)}


def collect(config,output,indices,steps):
    output.mkdir(parents=True,exist_ok=True)
    paths={k:Path(v) for k,v in json.loads(config.read_bytes())['inputs'].items()}
    frozen={k+'_sha256':digest(paths[k]) for k in ('bridge','vocabulary','parent')}
    if frozen['parent_sha256']!=PARENT_SHA256:
        raise ValueError('Unexpected warmstart')
    forbidden={r['seed'] for r in json.loads(paths['catalog'].read_bytes())['routes']}
    if any(SEED_BASE+i in forbidden for i in indices):
        raise ValueError('New training seed overlaps existing catalogue')
    torch.set_num_threads(1)
    torch.manual_seed(173)
    model=RealSlamPolicy(map_size=96,goal_velocity=True,goal_history=True,dense_maps=True).eval()
    load_warmstart(model,torch.load(paths['parent'],map_location='cpu',weights_only=False))
    plan=dict(contract=CONTRACT,indices=indices,steps=steps,source_sha256=digest(Path(__file__)),**frozen)
    plan_path=output/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_bytes())!=plan:
        raise ValueError('Collection plan changed')
    atomic_json(plan_path,plan)
    rows=[]
    for i in indices:
        rid=f'onpolicy-{SEED_BASE+i}'
        receipt=output/(rid+'.json')
        episode=output/(rid+'.npz')
        if receipt.exists():
            row=json.loads(receipt.read_text())
            if row.get('sha256') and digest(episode)!=row['sha256']:
                raise ValueError('Existing episode changed')
        else:
            row,data=flight(model,paths,i,steps)
            if row['takeover_step'] is not None:
                tmp=episode.with_suffix('.partial')
                with tmp.open('wb') as f: np.savez_compressed(f,**data)
                os.replace(tmp,episode)
                row['sha256']=digest(episode)
            atomic_json(receipt,row)
        rows.append(row)
        print(json.dumps(row),flush=True)
    qualified=[r for r in rows if r.get('sha256')]
    if not qualified:
        raise ValueError('No observed on-policy correction triggers')
    atomic_json(output/'manifest.json',dict(**plan,status='complete',simulator_only=True,
                label_source='expert queried at actual learner states; all executed controls use learner',
                episodes=qualified,attempts=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--indices',type=int,nargs='+',required=True)
    p.add_argument('--steps',type=int,default=180)
    a=p.parse_args()
    if len(set(a.indices))!=len(a.indices) or any(i not in range(20) for i in a.indices) or not 20<=a.steps<=1800:
        p.error('Use unique training family indices 0..19 and 20..1800 controls')
    collect(a.config,a.output,a.indices,a.steps)
