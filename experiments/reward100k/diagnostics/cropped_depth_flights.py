"""Four predeclared simulator flights using the frozen metric model on a 258-pixel crop."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from drone_nav.catalog_collection import CAMERA_PITCH_DEG
from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
from drone_nav.real_slam_evaluation import Full60Env
from drone_nav.recovery96_evaluation import evaluation_plan
from fpv_depth_trial import EstimatedScan
from range_control import DIRECTIONS, RANGE, RangeActionPrior

CONTRACT = 'sim-fpv-da2-metric-indoor-small-crop258-of448-active-depth-dev4-v1'
CASES = {0: 'orchard_rows', 4: 'wide_slalom', 11: 'dense_forest', 13: 'double_chicane'}
REVISION = '8078d68a9c75a972131914f6afd0c1723be0da7f'
WEIGHTS_SHA256 = 'e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3'
CROP_WIDTH = 258
FOCAL = 224.


class CroppedScan(EstimatedScan):
    @torch.inference_mode()
    def __call__(self, env):
        frame = env.slam_frame
        if frame.shape != (448, 448, 3):
            raise ValueError('Expected calibrated Stella 448 RGB')
        offset = (frame.shape[0]-CROP_WIDTH)//2
        crop = frame[offset:offset+CROP_WIDTH, offset:offset+CROP_WIDTH]
        pixels = self.processor(images=crop, return_tensors='pt').pixel_values.cuda()
        depth = self.model(pixels).predicted_depth[:, None]
        depth = torch.nn.functional.interpolate(depth, size=crop.shape[:2], mode='bilinear',
                                                align_corners=False)[0,0].cpu().numpy()
        if not np.isfinite(depth).all() or depth.min() <= 0:
            raise ValueError('Invalid predicted optical-axis depth')
        rotation = np.asarray(env.p.getMatrixFromQuaternion(env.raw[3:7])).reshape(3,3)
        pitch = np.deg2rad(CAMERA_PITCH_DEG)
        forward = rotation @ [np.cos(pitch), 0., np.sin(pitch)]
        up = rotation @ [-np.sin(pitch), 0., np.cos(pitch)]
        yaw = env.raw[9]
        c, s = np.cos(yaw), np.sin(yaw)
        rays = np.column_stack((DIRECTIONS @ [[c,s],[-s,c]], np.zeros(len(DIRECTIONS))))
        along = rays @ forward
        denom = np.where(along > .001, along, 1.)
        # Integer pixel centres have cx=cy=(258-1)/2. Round to nearest by floor(x+0.5).
        col = np.floor(CROP_WIDTH/2 + FOCAL * (rays @ np.cross(forward,up))/denom).astype(int)
        row = np.floor(CROP_WIDTH/2 - FOCAL * (rays @ up)/denom).astype(int)
        visible = (along > .001) & (col >= 0) & (col < CROP_WIDTH) & (row >= 0) & (row < CROP_WIDTH)
        ranges = depth[row[visible], col[visible]] / along[visible]
        endpoints = (rotation @ [.06,0.,.025])[:2] + rays[visible,:2]*ranges[:,None]
        bearings = np.rint(np.rad2deg(np.arctan2(endpoints[:,1],endpoints[:,0])-yaw)).astype(int)%360
        result = np.full(360,RANGE)
        np.minimum.at(result,bearings,np.linalg.norm(endpoints,axis=1))
        return result


def fly(case, scanner, weights, output):
    tracking = Counter()
    prior = RangeActionPrior('active-depth', depth_scan=scanner)
    with Full60Env(slam_size=448, max_steps=3600) as env:
        obs = env.reset_case(case)
        start = env.raw[:3].tolist()
        track = [[0., *start]]
        with make_profile_slam(env, bridge=Path('linux-stella/run-bridge').resolve(),
                vocabulary=Path('linux-stella/orb_vocab.fbow').resolve(), mapper_config=DENSE_CONFIG) as slam:
            for step in range(1, env.max_steps+1):
                tracking[slam.update(env.slam_frame, obs['timestamp']).status] += 1
                obs, _, done, cut, info = env.step(prior.command(env))
                if step % 4 == 0 or done or cut:
                    track.append([info['simulation_time'], *env.raw[:3].tolist()])
                if done or cut:
                    break
        outcome = next(k for k,v in [('collision',info['collision']),
            ('exit',info['out_of_bounds'] or info['altitude_violation']),('hold',info['success']),('timeout',cut)] if v)
        receipt = dict(contract=CONTRACT, split='development', launch='historical full-course baseline',
                       family=case['family'], seed=case['seed'], episode_id=case['episode_id'],
                       outcome=outcome, seconds=info['simulation_time'], goal_error_m=info['distance'],
                       model_revision=weights.name, model_sha256=WEIGHTS_SHA256, cap_seconds=180, tracking=tracking,
                       start=start, goal=env.goal.tolist(), trace_t_xyz=track)
        with (output/(case['episode_id']+'.json')).open('x') as handle:
            json.dump(receipt,handle)
        print(case['episode_id'],outcome,info['simulation_time'],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--indices',type=int,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if len(set(args.indices)) != len(args.indices) or not set(args.indices) <= CASES.keys():
        parser.error('Use distinct predeclared layout indices 0, 4, 11 or 13')
    if args.weights.name != REVISION or hashlib.sha256((args.weights/'model.safetensors').read_bytes()).hexdigest() != WEIGHTS_SHA256:
        parser.error('Expected the registered frozen model revision and SHA-256')
    baseline = [c for c in evaluation_plan('full') if c['scenario']=='baseline']
    if any(baseline[i]['family']!=family or baseline[i]['seed']!=1860000+i for i,family in CASES.items()):
        parser.error('Registered baseline entries differ from the prespecified cohort')
    args.output.mkdir(exist_ok=False,parents=True)
    scanner = CroppedScan(args.weights)
    for index in args.indices:
        fly(baseline[index], scanner, args.weights, args.output)
