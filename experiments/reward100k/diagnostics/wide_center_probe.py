"""Score wide and two-view depth on exactly the same recorded training pixels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from camera_depth_fusion import CameraProfile, HFMetricDepth, WideCenterDepth


def metrics(truth, predicted):
    covered = np.isfinite(predicted)
    close = truth <= 1.
    nearby = truth <= 4.
    usable = covered & nearby
    return dict(rays=len(truth), observed=int(covered.sum()), near=int(close.sum()),
                near_unknown=int((~covered & close).sum()),
                near_predicted_clear=int((close & (predicted > 1.)).sum()),
                far_predicted_near=int((~close & (predicted <= 1.)).sum()),
                error_count=int(usable.sum()),
                mae_within_4m=float(np.abs(predicted[usable] - truth[usable]).mean()) if usable.any() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu','cuda','mps'), required=True)
    args = parser.parse_args()
    source = json.loads((args.archive/'receipt.json').read_text())
    if source['weights_sha256'] != hashlib.sha256((args.weights/'model.safetensors').read_bytes()).hexdigest():
        raise ValueError('Model bytes differ from the archived wide-view reference')
    p = CameraProfile.simulator_90deg(448,-20.)
    estimator = WideCenterDepth(p, HFMetricDepth(args.weights,args.device), center_fraction=258 / 448)
    samples = []
    for i, frame in enumerate(source['frames']):
        image_path = args.archive/f"{frame['seed']}-{frame['step']:03d}.jpg"
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != frame['camera_sha256']:
            raise ValueError(f'Camera image differs at {image_path.name}')
        result = estimator.update(np.array(Image.open(image_path).convert('RGB')), i)
        body_to_world = Rotation.from_quat(frame['quaternion_xyzw'])
        heading = body_to_world.as_matrix()[:,0]
        theta = np.arctan2(heading[1],heading[0]) + np.deg2rad(frame['heading_deg'])
        horizontal = np.stack((np.cos(theta),np.sin(theta),np.zeros_like(theta)),axis=1)
        optical = body_to_world.inv().apply(horizontal) @ np.array(p.optical_to_body)
        u = np.floor(p.cx+p.fx*optical[:,0]/optical[:,2]).astype(int)
        v = np.floor(p.cy+p.fy*optical[:,1]/optical[:,2]).astype(int)
        if not ((optical[:,2]>0) & (u>=0) & (v>=0) & (u<p.width) & (v<p.height)).all():
            raise ValueError('Invalid angular registration')
        estimate = result.optical_z_m[v,u] / optical[:,2]
        central = (u>=95) & (u<353) & (v>=95) & (v<353)
        samples.append(np.stack((frame['truth_m'], frame['estimate_m'], estimate, central)))
    truth, wide, fused, center = np.concatenate(samples, axis=1)
    report = {name: {label: metrics(truth[group], pred[group]) for label,pred in [('wide',wide),('wide_center',fused)]}
              for name,group in [('all',np.ones(len(truth),dtype=bool)),('in_crop',center==1),('outside_crop',center==0)]}
    data = dict(results=report, image_count=len(samples), routes=sorted({f['seed'] for f in source['frames']}),
                depth_model_sha256=source['weights_sha256'], crop_side=258, full_side=448,
                split='training diagnostics only', device=args.device)
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['all']))


if __name__ == '__main__':
    main()
