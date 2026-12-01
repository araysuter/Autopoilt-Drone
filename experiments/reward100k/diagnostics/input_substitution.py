"""Factor RGB, telemetry and map sources on a single frozen deterministic actor."""
import argparse
from itertools import product
import numpy as np
import torch
from drone_nav.real_slam_model import RealSlamPolicy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('studio','ubuntu','checkpoint','device','out'):
        p.add_argument('--'+k,required=True)
    a=p.parse_args()
    sources=[dict(np.load(f,allow_pickle=False)) for f in (a.studio,a.ubuntu)]
    assert np.array_equal(sources[0]['state'],sources[1]['state'])
    model=RealSlamPolicy(map_size=96,gps_goal=True,goal_velocity=True,goal_history=True,dense_maps=True).to(a.device)
    model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=False)['model'])
    model.eval()
    results={}
    with torch.inference_mode():
        for image,mapper in product(range(2),repeat=2):
            h=model.initial_state(1)
            actions=[]
            for rgb,state,raster in zip(sources[image]['rgb'],sources[0]['state'],sources[mapper]['raster']):
                xs=[torch.as_tensor(x[None],device=a.device) for x in (rgb,state,raster)]
                mu,h=model(*xs,h)
                actions.append(mu.cpu().numpy()[0])
            results[f'image{image}_map{mapper}']=actions
    np.savez(a.out,**results)


if __name__=='__main__':
    main()
