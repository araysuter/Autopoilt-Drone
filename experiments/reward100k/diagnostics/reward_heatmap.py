"""Plot the current PPO reward on two simulator layouts and validate its color field.

The state-history assumptions and footprint approximation are printed on the chart.
The aircraft traces are the exact cycle-538 action replays, independent of the grid.
"""
import argparse
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reward_v2 import RouteReward

NAVY='#182f3c'
MUTED='#49636e'
FPS=20
VELOCITY=.5
HULL=.06


def field(ref,obstacles,moving):
    # For each landing point, the previous position was 2.5 cm west (or identical).
    # Explicitly initialize the local search to the nearest segment at that previous point.
    path=np.array(ref['teacher'])
    delta=np.diff(path,axis=0)
    lens=np.linalg.norm(delta,axis=1)
    starts=np.r_[0.,lens.cumsum()[:-1]]
    x,y=np.meshgrid(np.linspace(0,20,601),np.linspace(-7,7,421))
    speed=VELOCITY if moving else 0.
    def project(xx,anchor=None):
        best=np.full_like(xx,np.inf); progress=np.zeros_like(xx);idx=np.zeros(xx.shape,dtype=int)
        for j,(a,v,length) in enumerate(zip(path,delta,lens)):
            t=np.clip(((xx-a[0])*v[0]+(y-a[1])*v[1])/length**2,0,1)
            e=np.hypot(xx-a[0]-t*v[0],y-a[1]-t*v[1])
            better=e<best
            if anchor is not None: better &= abs(anchor-j)<=1
            best=np.where(better,e,best);progress=np.where(better,starts[j]+t*length,progress)
            idx=np.where(better,j,idx)
        return progress,best,idx
    previous,_,idx=project(x-speed/FPS)
    progress,error,_=project(x,idx)
    look=np.minimum(progress+1,lens.sum())
    seg=starts.searchsorted(look,side='right')-1
    target=path[seg]+delta[seg]*((look-starts[seg])/lens[seg])[...,None]
    align=speed*(target[...,0]-x)/np.maximum(1e-6,np.hypot(target[...,0]-x,target[...,1]-y))
    clear=np.full_like(x,.25);solid=np.zeros_like(x,dtype=bool)
    for o in obstacles:
        dx=abs(x-o['x']);dy=abs(y-o['y'])
        if o['kind']=='box':
            dist=np.hypot(np.maximum(dx-o['half_x'],0),np.maximum(dy-o['half_y'],0))
            inside=(dx<=o['half_x'])&(dy<=o['half_y'])
        else:
            dist=np.maximum(0,np.hypot(dx,dy)-o['half_x'])
            inside=np.hypot(dx,dy)<=o['half_x']
        clear=np.minimum(clear,dist-HULL)
        solid|=inside
    danger=np.clip(1-clear/.25,0,1)
    extra=np.maximum(0,error-1.5)
    advance=np.clip(progress-previous,0,.05)
    quality=(.95+.05*np.exp(-error**2))*np.exp(-extra**2)
    z=advance*quality*(.7+.3*np.maximum(0,align))*(1-danger)-.05*(danger+np.clip(extra/1.5,0,1)+.3*np.maximum(0,-align))
    rng=np.random.default_rng(538)
    sample=rng.integers(z.size,size=2048)
    p,e,c,a,prev=[arr.flat[sample] for arr in (progress,error,clear,align,previous)]
    slow=[RouteReward(last).step(s,err,gap,.05,1.,None,dot) for last,s,err,gap,dot in zip(prev,p,e,c,a)]
    assert np.max(abs(np.asarray(slow)-z.flat[sample]))<1e-12
    # Keep a shared scale for all four panels. Saturate only beyond the legend endpoints.
    knots=[-.10,-.05,0,.01,.025]
    colors=np.array([[18,55,112],[63,125,179],[248,247,240],[245,185,149],[175,40,48]])
    rgb=np.stack([np.interp(z,knots,colors[:,k]) for k in range(3)],axis=-1).astype(np.uint8)
    rgb[solid]=[72,83,88]
    return Image.fromarray(rgb[::-1].copy()),knots,colors


def make(geo,root,pdf):
    data=[r for r in json.loads(geo.read_text())['cycle50'] if r['scenario']=='baseline']
    c=Canvas(str(pdf),pagesize=(896,766))
    def label(x,y,s,sz=10,bold=False,color=NAVY):
        c.setFont('Helvetica-Bold' if bold else 'Helvetica',sz);c.setFillColor(HexColor(color));c.drawString(x,y,s)
    label(35,735,'SIMULATOR REWARD AUDIT     /     CYCLE 538     /     DECEMBER 2026',9,True,MUTED)
    label(35,699,'What does one more step actually earn?',27,True)
    label(35,674,'Red earns reward. Blue loses reward. The same position can score differently depending on motion and prior progress.',11)
    label(35,651,'Solid green = recorded final flight    |    Dashed = approved path    |    Gray = obstacle    |    Ring = goal    |    Cross = flight end',10,False,MUTED)
    for col,fam in enumerate(('crate_yard','alternating_gates')):
        ref=next(r for r in data if r['family']==fam)
        row=json.loads((root/f'final-{fam}.json').read_text())
        flight=np.load(root/f'final-{fam}.npz')['data'][:,5:7]
        x=73+435*col
        for rid,moving in enumerate((True,False)):
            y=384-267*rid; w=323;h=w*14/20
            img,knots,colors=field(ref,row['obstacles'],moving)
            label(x-8,y+h+14,ref['family'].replace('_',' ').title()+'   /   '+('Moving east at 0.5 m/s' if moving else 'Hovering'),13,True)
            c.drawImage(ImageReader(img),x,y,w,h)
            c.setStrokeColor(HexColor('#919fa5'));c.setLineWidth(.6);c.rect(x,y,w,h)
            def xy(pt):return x+pt[0]*w/20,y+(pt[1]+7)*h/14
            for points,stroke,dash,width in [(ref['teacher'],'#403446',[4,3],1.2),(flight,'#005d53',[],2.0)]:
                path=c.beginPath(); path.moveTo(*xy(points[0]))
                for pt in points[1:]:path.lineTo(*xy(pt))
                c.setStrokeColor(HexColor(stroke));c.setLineWidth(width);c.setDash(dash);c.drawPath(path);c.setDash([])
            c.setStrokeColor(HexColor(NAVY));c.setFillColor(HexColor(NAVY));c.circle(*xy(flight[0]),2.2,fill=1)
            c.circle(*xy(ref['goal']),3.4,fill=0)
            ex,ey=xy(flight[-1]);c.line(ex-3,ey-3,ex+3,ey+3);c.line(ex-3,ey+3,ex+3,ey-3)
            for v in (0,5,10,15,20):label(x+v*w/20-4,y-12,str(v),8,False,MUTED)
            for v in (-7,0,7):label(x-17,y+(v+7)*h/14-2,str(v),8,False,MUTED)
    label(35,89,'Reward per 0.05 s step',10,True)
    vals=np.linspace(-.10,.025,512)
    bar=np.uint8(np.stack([np.interp(vals,knots,colors[:,j]) for j in range(3)],axis=1))[None,:,:]
    c.drawImage(ImageReader(Image.fromarray(bar)),185,88,365,10)
    for v in (-.1,-.05,0,.025):label(185+365*(v+.1)/.125-8,75,f'{v:+.3f}',8)
    label(607,90,'Exit adds -5. Collision adds -10.',12,True)
    label(35,52,'Axes in metres. The top row assumes fresh eastward progress where the move advances along the route. Hover earns no new progress.',9)
    label(35,37,'The grid uses level flight and a 6 cm horizontal hull approximation. Exact flight returns in the report use Bullet hull-to-obstacle distances.',9)
    label(35,22,'Room edges have no separate approach penalty. Terminal events are labeled separately from the continuous color scale.',9)
    c.setTitle('Cycle 538 simulator reward heat map')
    c.save()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geometry',type=Path,required=True)
    p.add_argument('--rewards',type=Path,required=True)
    p.add_argument('--pdf',type=Path,required=True)
    args=p.parse_args()
    make(args.geometry,args.rewards,args.pdf)
