"""Trace image variation through checkpoint layers at a fixed telemetry/map state."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from drone_nav.real_slam_model import RealSlamPolicy


def describe(x):
    t=x.detach().to(torch.float64).reshape(x.shape[0],-1)
    diff=t[1:]-t[:1]
    rms=lambda v: v.square().mean().sqrt().item()
    return dict(rms=rms(t),different_image_rms=rms(diff),different_image_max=diff.abs().max().item(),
                max_abs=t.abs().max().item(),zero_fraction=(t==0).double().mean().item())


def inspect(path,rgb,state,raster,device):
    model=RealSlamPolicy(map_size=96,gps_goal=True,goal_velocity=True,goal_history=True,dense_maps=True)
    weights=torch.load(path,map_location='cpu',weights_only=False)['model']
    # For the older 13-sensor parent its visual path can still be inspected exactly.
    missing,unexpected=model.load_state_dict(weights,strict=False)
    assert set(missing)<= {'velocity_projection.weight','history_projection.weight'} and not unexpected
    model=model.to(device).eval()
    layers={}
    def hook(name):
        def save(module,inputs,output):
            layers[name]=describe(output)
        return save
    for name,module in model.named_modules():
        if (name.startswith('backbone.stem.') and name.count('.')==2 or
            name.startswith('backbone.stages.') and name.count('.')==2 or name in ('visual.0','visual.1','visual.2','memory','control')):
            module.register_forward_hook(hook(name))
    count=len(rgb)
    with torch.inference_mode():
        v=model.encode(torch.as_tensor(rgb,device=device))
        m=model.encode_map(torch.as_tensor(np.stack([raster]*count),device=device))
        mu,_=model.forward_encoded(v,torch.as_tensor(np.stack([state]*count),device=device),m,model.initial_state(count))
    return dict(checkpoint=path.name,missing=missing,layers=layers,action=describe(mu))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('checkpoints',nargs='+',type=Path)
    a=parser.parse_args();torch.set_num_threads(1)
    d=np.load(a.inputs)
    data=[]
    for p in a.checkpoints:
        row=inspect(p,d['rgb'],d['state'],d['raster'],a.device)
        row['source']=str(p)
        data.append(row)
        print(p.name, row['layers']['visual.2'],row['action'],flush=True)
    a.out.write_text(json.dumps(data))
