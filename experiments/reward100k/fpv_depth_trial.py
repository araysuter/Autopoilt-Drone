"""Run the existing planner with metric depth predicted from the single Stella RGB stream."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from drone_nav.catalog_collection import CAMERA_PITCH_DEG
from drone_nav.dense_stella import make_profile_slam, DENSE_CONFIG
from drone_nav.real_slam_evaluation import Full60Env
from drone_nav.recovery96_evaluation import evaluation_plan
from range_control import DIRECTIONS, RANGE, RangeActionPrior


class EstimatedScan:
    def __init__(self, weights):
        self.processor = AutoImageProcessor.from_pretrained(weights, use_fast=False)
        self.model = AutoModelForDepthEstimation.from_pretrained(weights).eval().cuda()

    @torch.inference_mode()
    def __call__(self, env):
        frame = env.slam_frame
        pixels = self.processor(images=frame, return_tensors='pt').pixel_values.cuda()
        depth = self.model(pixels).predicted_depth[:, None]
        depth = torch.nn.functional.interpolate(depth, size=frame.shape[:2], mode='bilinear',
                                                align_corners=False)[0, 0].cpu().numpy()
        if not np.isfinite(depth).all() or depth.min() <= 0:
            raise ValueError('Invalid metric depth prediction')
        size = frame.shape[0]
        rot = np.array(env.p.getMatrixFromQuaternion(env.raw[3:7])).reshape(3, 3)
        pitch = np.deg2rad(CAMERA_PITCH_DEG)
        forward = rot @ [np.cos(pitch), 0., np.sin(pitch)]
        up = rot @ [-np.sin(pitch), 0., np.cos(pitch)]
        yaw = env.raw[9]
        ca, sa = np.cos(yaw), np.sin(yaw)
        rays = np.column_stack((DIRECTIONS @ [[ca, sa], [-sa, ca]], np.zeros(len(DIRECTIONS))))
        along = rays @ forward
        denom = np.where(along > .001, along, 1.)
        col = np.floor(size*.5*(1+rays@np.cross(forward, up)/denom)).astype(int)
        row = np.floor(size*.5*(1-rays@up/denom)).astype(int)
        visible = (along>.001)&(col>=0)&(col<size)&(row>=0)&(row<size)
        dist = depth[row[visible], col[visible]] / along[visible]
        endpoints = (rot @ [.06, 0., .025])[:2] + rays[visible,:2]*dist[:,None]
        bearing = np.rint(np.rad2deg(np.arctan2(endpoints[:,1],endpoints[:,0])-yaw)).astype(int)%360
        result = np.full(360,RANGE)
        np.minimum.at(result,bearing,np.linalg.norm(endpoints,axis=1))
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--indices',type=int,nargs='+',help='Zero-based indices into the twenty baseline layouts')
    args=p.parse_args()
    scan=EstimatedScan(args.weights)
    args.output.mkdir(exist_ok=False,parents=True)
    cases=[c for c in evaluation_plan('full') if c['scenario']=='baseline']
    if args.indices is not None:
        if len(set(args.indices))!=len(args.indices) or any(i<0 or i>=len(cases) for i in args.indices):
            p.error('Expected unique baseline layout indices')
        cases=[cases[i] for i in args.indices]
    for case in cases:
        states=Counter()
        prior=RangeActionPrior('active-depth',depth_scan=scan)
        with Full60Env(slam_size=448,max_steps=3600) as env:
            obs=env.reset_case(case)
            with make_profile_slam(env,bridge=Path('linux-stella/run-bridge').resolve(),
                    vocabulary=Path('linux-stella/orb_vocab.fbow').resolve(),mapper_config=DENSE_CONFIG) as slam:
                for _ in range(env.max_steps):
                    states[slam.update(env.slam_frame,obs['timestamp']).status]+=1
                    obs,_,done,cut,info=env.step(prior.command(env))
                    if done or cut:
                        break
            outcome=next(k for k,v in [('collision',info['collision']),('exit',info['out_of_bounds'] or info['altitude_violation']),('hold',info['success']),('timeout',cut)] if v)
            record=dict(family=case['family'],seed=case['seed'],outcome=outcome,seconds=info['simulation_time'],tracking=states,weights=args.weights.name)
            (args.output/(case['episode_id']+'.json')).write_text(json.dumps(record,indent=2))
            print(json.dumps(record),flush=True)


if __name__=='__main__':
    main()
