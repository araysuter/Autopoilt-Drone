"""Replay the saved visual student and export outside+actual camera views."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from .model import NavigationPolicy, load_policy_state
from .sim import VisualDroneEnv
from .training import mounted_nas


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def font(size):
    path=Path('/System/Library/Fonts/Supplemental/Arial.ttf')
    return ImageFont.truetype(str(path),size) if path.exists() else ImageFont.load_default(size=size)


def outside(env,trail):
    """Independent spectator renderer; no simulation steps or visual mutations."""
    p=env.p; width,height=848,600
    view=p.computeViewMatrix([1.,-3.,7.5],[2.,0.,.6],[0.,0.,1.])
    projection=p.computeProjectionMatrixFOV(55,width/height,.05,30.)
    pixels=p.getCameraImage(width,height,viewMatrix=view,projectionMatrix=projection,
                           renderer=p.ER_TINY_RENDERER,physicsClientId=env.client)[2]
    result=Image.fromarray(np.asarray(pixels,dtype=np.uint8).reshape(height,width,4)[...,:3])
    transform=np.array(projection).reshape(4,4,order='F') @ np.array(view).reshape(4,4,order='F')
    def screen(position):
        v=transform@np.r_[position,1.]; v=v[:3]/v[3]
        return ((v[0]+1)*width/2,(1-v[1])*height/2)
    draw=ImageDraw.Draw(result)
    if len(trail)>1: draw.line([screen(point) for point in trail],fill='#f5c451',width=3)
    x,y=screen(env.goal); draw.ellipse([x-10,y-10,x+10,y+10],outline='#28be79',width=4)
    draw.text((x+14,y-12),'GOAL',font=font(18),fill='#127745')
    x,y=screen(env.raw[:3]);draw.ellipse([x-7,y-7,x+7,y+7],fill='#ffc644',outline='#151c2b',width=2)
    return result


def composite(env,obs,trail,seed,episode_number,action,info,hold=False):
    image=Image.new('RGB',(1280,720),'#101827');draw=ImageDraw.Draw(image)
    draw.text((20,14),'TRAINED STUDENT  /  SIMULATION REPLAY',font=font(25),fill='#f4f6fb')
    draw.text((20,49),f'Episode {episode_number} | held-out seed {seed} | 1x playback',font=font(18),fill='#aebed3')
    image.paste(outside(env,trail),(16,86))
    image.paste(Image.fromarray(obs['frames'][-1]).resize((384,384),Image.Resampling.NEAREST),(880,86))
    draw.text((895,96),'ACTUAL STUDENT CAMERA',font=font(19),fill='#ffffff',stroke_width=1,stroke_fill='#172033')
    draw.text((880,485),'96 x 96 RGB | JPEG quality 75',font=font(17),fill='#aebed3')
    outcome='REACHING WAYPOINT'
    if info:
        outcome='GOAL REACHED' if info['success'] else ('COLLISION' if info['collision'] else ('OUT OF BOUNDS' if info['out_of_bounds'] else 'TIME LIMIT'))
    if hold: outcome+=' (final frame held)'
    draw.text((880,520),outcome,font=font(18),fill='#62e2ad' if info and info['success'] else '#f3c465')
    x,y,z=env.raw[:3]
    lines=[f'Simulation time: {obs["timestamp"]:.2f} s',f'Position: {x:.2f}, {y:.2f}, {z:.2f} m',
           f'Distance to goal: {np.linalg.norm(env.goal-env.raw[:3]):.2f} m',
           'Altitude constraint: 0.5 - 1.5 m',f'Applied velocity: {action[0]:+.2f}, {action[1]:+.2f}, {action[2]:+.2f}',
           f'Applied yaw rate: {action[3]:+.2f} rad/s']
    for index,line in enumerate(lines):draw.text((880,554+index*23),line,font=font(16),fill='#d3deed')
    draw.rounded_rectangle((27,96,370,128),radius=5,fill='#172033')
    draw.text((38,101),'OUTSIDE VIEW | gold dot = drone position',font=font(16),fill='#ffffff')
    return image


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--nas-root',type=Path)
    parser.add_argument('--seeds',type=int,nargs='+',required=True)
    parser.add_argument('--device',choices=('mps',),default='mps')
    args=parser.parse_args(argv)
    if not 1<=len(args.seeds)<=3:parser.error('Choose one to three recorded held-out episodes')
    if args.output.suffix!='.mp4' or args.output.exists():parser.error('Use a new .mp4 output')
    if not torch.backends.mps.is_available():parser.error('Replay inference must run on Studio MPS')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':parser.error('Disable CPU fallback for explicit MPS replay')
    nas=mounted_nas(args.nas_root) if args.nas_root else None
    before=sha(args.checkpoint)
    if nas and (nas/'final/best.pt').exists() and sha(nas/'final/best.pt')!=before:
        raise ValueError('Local and NAS selected checkpoints differ')
    recorded=json.loads(args.evaluation.read_text())
    expected={int(row['seed']):row for row in recorded['episodes'] if row['mode']=='normal'}
    if any(seed not in expected for seed in args.seeds):parser.error('Seed absent from recorded normal evaluation')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    model=NavigationPolicy().to('mps')
    load_policy_state(model,torch.load(args.checkpoint,map_location='mps',weights_only=False));model.eval()
    import imageio_ffmpeg
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=args.output.with_name('.'+args.output.stem+'.partial.mp4')
    writer=imageio_ffmpeg.write_frames(str(temporary),(1280,720),fps=20,codec='libx264',
        pix_fmt_in='rgb24',pix_fmt_out='yuv420p',output_params=['-crf','20','-movflags','+faststart'])
    writer.send(None)
    frame_count=0;episodes=[];poster=None
    try:
        with VisualDroneEnv(max_steps=400,initial_position_jitter=recorded.get('initial_position_jitter',0.),
                            initial_yaw_jitter=recorded.get('initial_yaw_jitter',0.)) as env:
            for number,seed in enumerate(args.seeds,1):
                obs=env.reset(seed);trail=[env.raw[:3].copy()];action=np.zeros(4);info=None
                frame=composite(env,obs,trail,seed,number,action,info)
                writer.send(np.asarray(frame));frame_count+=1
                trace=[]
                for step in range(400):
                    with torch.inference_mode():
                        action=model(torch.from_numpy(obs['frames'][None]).to('mps'),
                                     torch.from_numpy(obs['state'][None]).to('mps'))[0].cpu().numpy()
                    trace.append({'timestamp':obs['timestamp'],'state':obs['state'].tolist(),'action':action.tolist()})
                    obs,_,term,trunc,step_info=env.step(action)
                    trail.append(env.raw[:3].copy());info=step_info if term or trunc else None
                    frame=composite(env,obs,trail,seed,number,action,info)
                    writer.send(np.asarray(frame));frame_count+=1
                    if number==1 and step==80:poster=frame.copy()
                    if term or trunc:break
                match=all(step_info[key]==expected[seed][key] for key in ('success','collision','out_of_bounds','steps'))
                distance_delta=abs(step_info['distance']-expected[seed]['distance'])
                episodes.append({'seed':seed,'obstacle_side':env.obstacle_side,'replay':step_info,'recorded':expected[seed],
                    'outcome_and_steps_match':match,'distance_delta_m':distance_delta,'trace':trace})
                held=composite(env,obs,trail,seed,number,action,step_info,True)
                for _ in range(20):writer.send(np.asarray(held));frame_count+=1
                print(json.dumps({key:value for key,value in episodes[-1].items() if key!='trace'}),flush=True)
    finally:writer.close()
    os.replace(temporary,args.output)
    if sha(args.checkpoint)!=before:raise RuntimeError('Selected checkpoint unexpectedly changed')
    poster_path=args.output.with_suffix('.jpg');(poster or frame).save(poster_path,quality=92)
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'video':str(args.output),'poster':str(poster_path),
        'checkpoint':str(args.checkpoint),'checkpoint_sha256':before,'checkpoint_unchanged':True,
        'device':'mps','physics_and_render':'Studio CPU PyBullet TinyRenderer','frames':frame_count,'fps':20,
        'duration_seconds':frame_count/20,'playback':'1x simulation, plus1s frozen final frame per episode',
        'camera':'actual96x96JPEG75 student observation upscaled nearest neighbor; spectator view never enters student',
        'episodes':episodes}
    metadata=args.output.with_suffix('.json');metadata.write_text(json.dumps(result,indent=2)+'\n')
    if nas:
        target=mounted_nas(nas)/'videos';target.mkdir(exist_ok=True)
        for source in (args.output,poster_path,metadata):
            mounted_nas(nas)
            fd,temp=tempfile.mkstemp(prefix='.video-',dir=target);os.close(fd)
            try:shutil.copyfile(source,temp);os.replace(temp,target/source.name)
            finally:
                if os.path.exists(temp):os.unlink(temp)
    print(json.dumps({key:value for key,value in result.items() if key!='episodes'}),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
