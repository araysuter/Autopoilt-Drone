"""Feed the identical 448 camera stream and timestamps through either native Stella build."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from drone_nav.dense_stella import make_profile_slam,DENSE_CONFIG
from drone_nav.real_slam_evaluation import Full60Env
from drone_nav.real_slam_model import policy_raster
from drone_nav.recovery96_evaluation import evaluation_plan


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actions',type=Path)
    p.add_argument('--frames',type=Path,required=True)
    p.add_argument('--bridge',type=Path)
    p.add_argument('--vocab',type=Path)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.actions:
        actions=json.loads(args.actions.read_text())[:96]
        case=next(c for c in evaluation_plan('full') if c['family']=='staggered_poles' and c['scenario']=='baseline')
        frames=[]
        with Full60Env(slam_size=448,max_steps=96) as env:
            env.reset_case(case)
            for a in actions:
                frames.append(env.slam_frame.copy())
                env.step(a)
        np.savez_compressed(args.frames,rgb=frames)
    if args.out:
        frames=np.load(args.frames)['rgb']
        rasters=[]; status=[]
        with make_profile_slam(SimpleNamespace(slam_size=448),bridge=args.bridge.resolve(),
                               vocabulary=args.vocab.resolve(),mapper_config=DENSE_CONFIG) as slam:
            start=time.monotonic()
            for i,x in enumerate(frames):
                time.sleep(max(0.,start+i/20-time.monotonic()))
                v=slam.update(x,i/20)
                rasters.append(policy_raster(v.raster,96))
                status.append(v.status)
        np.savez_compressed(args.out,raster=rasters,status=status)
