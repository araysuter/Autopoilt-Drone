"""Replay registered RGB into the same estimated-pose stack and score it separately."""
from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image

from camera_depth_fusion import CameraProfile, HFMetricDepth, WideCenterDepth
from camera_map_prior import CameraMapPrior
from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam


def flight(tape, weights, bridge, vocabulary, interval):
    errors = []
    comparison = []
    status = Counter()
    last_valid = False
    with zipfile.ZipFile(tape) as z:
        data = json.loads(z.read('metadata.json'))
        profile = CameraProfile.simulator_90deg()
        depth = WideCenterDepth(profile, weights, interval_steps=interval)
        estimator = CameraMapPrior(profile, data['mission'])
        with make_profile_slam(SimpleNamespace(slam_size=448), bridge=bridge, vocabulary=vocabulary,
                               mapper_config=DENSE_CONFIG) as slam:
            for i, sample in enumerate(data['observations']):
                rgb = np.array(Image.open(BytesIO(z.read(f'{i:05d}.jpg'))).convert('RGB'))
                stamp = sample['stamp']
                mapped = slam.update(rgb, stamp)
                if i % interval:
                    continue
                estimator.update(rgb, mapped, depth.update(rgb, i), stamp)
                last_valid = bool(estimator.valid)
                status[estimator.status] += 1
                # Only the scorer reads the ideal goal vector.
                if last_valid:
                    err = float(np.linalg.norm(estimator.heading_goal - sample['truth_gps'][:3]))
                    errors.append([i,err])
                if i % 20 == 0 or i + interval >= len(data['observations']):
                    yaw = sample['true_yaw'] - data['observations'][0]['true_yaw']
                    c, s = np.cos(yaw), np.sin(yaw)
                    goal = np.asarray(sample['truth_gps'][:3])
                    truth_pos = np.asarray(data['mission']) - [c * goal[0] - s * goal[1], s * goal[0] + c * goal[1], goal[2]]
                    comparison.append(dict(step=i,source=estimator.status,valid=last_valid,
                                           true_displacement=truth_pos.tolist(),estimated_displacement=estimator.last_body.tolist(),
                                           true_yaw=yaw,estimated_yaw=float(estimator.yaw)))
    e = np.array([r[1] for r in errors])
    import camera_depth_fusion, camera_map_prior
    from drone_nav import visual_slam
    fingerprints = {m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                    for m in (camera_depth_fusion, camera_map_prior, visual_slam)}
    return dict(seed=data['seed'], family=data['family'], source_sha256=fingerprints, tape_sha256=sha256(tape.read_bytes()).hexdigest(), duration_s=data['observations'][-1]['stamp']-data['observations'][0]['stamp'],
                driving=data['driving'], evaluated_frames=sum(status.values()), valid_frames=len(e), status=dict(status),
                goal_rmse_m=float(np.sqrt(np.mean(e**2))) if e.size else None,
                last_sample_error_m=errors[-1][1] if last_valid else None, goal_errors=errors, comparison=comparison)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--tape',type=Path,nargs='+',required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--bridge',type=Path,required=True)
    p.add_argument('--vocabulary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cuda','mps','cpu'),required=True)
    p.add_argument('--interval',type=int,default=4)
    args=p.parse_args()
    if args.interval < 1:
        p.error('interval must be positive')
    import torch
    torch.set_num_threads(1)
    backend=HFMetricDepth(args.weights,args.device)
    args.output.mkdir(parents=True,exist_ok=True)
    for path in args.tape:
        result=flight(path,backend,args.bridge.resolve(),args.vocabulary.resolve(),args.interval)
        (args.output/f'{path.stem}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print({k:v for k,v in result.items() if k!='goal_errors'},flush=True)


if __name__ == '__main__':
    main()
