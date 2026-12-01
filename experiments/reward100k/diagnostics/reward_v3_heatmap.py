"""Render six conditional one-step heat maps using the production v3 reward."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reward_v3
from reward_v3 import DEFAULT_GAMMA, RouteReward
from archive import reward_v3_initial

DT = .05
WIDTH, HEIGHT = 1100, 800
INK, MUTED, GREEN = '#152f3b', '#4b626d', '#007765'
BREAKS = np.array([-.035, -.012, -.004, 0., .004, .012, .035])
COLORS = np.array([[26,68,125],[69,132,183],[180,211,230],[249,248,242],
                   [248,209,186],[216,109,89],[164,44,57]])
DIRECTIONS = (('Moving east', .5, 0.), ('Moving south', 0., -.5), ('Hovering', 0., 0.))


def project(path, x, y, initial=None):
    """Match nearest-at-start then ordered-local projection used for one map step."""
    segments = np.diff(path, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    starts = np.r_[0., lengths.cumsum()[:-1]]
    distance = np.full_like(x, np.inf)
    index = np.zeros_like(x, dtype=int)
    progress = np.zeros_like(x)
    for i, (p, delta, length) in enumerate(zip(path, segments, lengths)):
        dx, dy = x-p[0], y-p[1]
        t = np.clip((dx*delta[0]+dy*delta[1])/length**2,0.,1.)
        error = np.hypot(dx-t*delta[0], dy-t*delta[1])
        take = error < distance
        if initial is not None:
            take &= abs(initial-i) <= 1
        distance[take] = error[take]
        progress[take] = starts[i]+length*t[take]
        index[take] = i
    return progress, distance, index, lengths.sum()


def clearance(objects, x, y):
    gap = np.full_like(x, .25)
    for o in objects:
        dx, dy = abs(x-o['x']), abs(y-o['y'])
        if o['kind']=='box':
            distance = np.hypot(np.maximum(0., dx-o['half_x']), np.maximum(0., dy-o['half_y']))
        else:
            distance = np.hypot(dx,dy)-o['half_x']
        gap = np.minimum(gap, distance-.06)
    edge = np.minimum.reduce([x,20.-x,y+7.,7.-y])-.06
    return gap, edge


def rgb(value):
    return np.stack([np.interp(value, BREAKS, COLORS[:,i]) for i in range(3)],axis=-1).astype(np.uint8)


def field(ref, objects, vx, vy, audit_prior):
    x,y = np.meshgrid(np.linspace(0,20,401), np.linspace(-7,7,281))
    old_x, old_y = x-DT*vx, y-DT*vy
    start_s, start_d, index, length = project(ref,old_x,old_y)
    end_s, end_d, _, _ = project(ref,x,y,index)
    old_gap, old_edge = clearance(objects,old_x,old_y)
    new_gap, new_edge = clearance(objects,x,y)
    z = np.empty(x.size, dtype=np.float32)
    old = np.empty_like(z) if audit_prior else None
    distance = DT*np.hypot(vx,vy)
    for i, (s0,d0,c0,b0,s1,d1,c1,b1) in enumerate(zip(
            start_s.flat,start_d.flat,old_gap.flat,old_edge.flat,end_s.flat,end_d.flat,new_gap.flat,new_edge.flat)):
        start=dict(route_length_m=length,progress_m=s0,path_error_m=d0,clearance_m=c0,boundary_m=b0,gamma=DEFAULT_GAMMA)
        after=dict(progress_m=s1,path_error_m=d1,clearance_m=c1,boundary_m=b1,dt=DT)
        z[i] = sum(RouteReward(**start).step(**after, travel_m=distance).values())
        if audit_prior:
            old[i] = sum(reward_v3_initial.RouteReward(**start).step(**after).values())
    z = z.reshape(x.shape)
    valid=(old_gap>0)&(new_gap>0)&(old_edge>-.06)&(new_edge>-.06)
    colors = rgb(z)
    colors[~valid] = [112,123,128]
    def stats(values):
        cells=values[valid]
        return dict(min=float(cells.min()),max=float(cells.max()),valid=int(cells.size),
                    above_scale=int((cells>BREAKS[-1]).sum()),below_scale=int((cells<BREAKS[0]).sum()))
    metrics = {'current':stats(z)}
    if audit_prior:
        metrics['previous']=stats(old.reshape(x.shape))
    return Image.fromarray(colors[::-1]), metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geometry',type=Path,required=True)
    p.add_argument('--recorded',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--audit',type=Path,help='Record positive and negative extrema using both archived and current scorers')
    args=p.parse_args()
    geometry=json.loads(args.geometry.read_text())['cycle50']
    c=Canvas(str(args.out), pagesize=(WIDTH,HEIGHT), pageCompression=1)
    metrics=[]
    def label(x,y,value,size=10,font='Helvetica',color=INK):
        c.setFont(font,size);c.setFillColor(HexColor(color));c.drawString(x,y,value)
    label(40,766,'SIMULATOR REWARD    /    VERSION 3.1',10,'Helvetica-Bold',GREEN)
    label(40,729,'Where the next control step earns reward',31,'Helvetica-Bold')
    label(40,705,'Each cell scores one nonterminal 0.05 s move ending at that position. The moving columns travel 2.5 cm in world coordinates.',13)
    label(40,680,'Dashed = approved route     |     Green = observed cycle-538 flight     |     Dot = launch     |     Ring = goal     |     Cross = flight end     |     Gray = blocked move',10,'Helvetica',MUTED)
    for j,(heading,_,_) in enumerate(DIRECTIONS):
        label(75+j*350,652,heading+(' at 0.5 m/s' if j<2 else ' in place'),16,'Helvetica-Bold')
    for row,fam in enumerate(('crate_yard','alternating_gates')):
        ref=next(r for r in geometry if r['scenario']=='baseline' and r['family']==fam)
        objects=json.loads((args.recorded/f'final-{fam}.json').read_text())['obstacles']
        flight=np.load(args.recorded/f'final-{fam}.npz')['data'][:,5:7]
        y=418-260*row
        label(40,y+205,fam.replace('_',' ').title(),14,'Helvetica-Bold',GREEN)
        for j,(_,vx,vy) in enumerate(DIRECTIONS):
            x,w=69+j*349,274
            h=w*14/20
            heat,stats=field(np.asarray(ref['teacher']),objects,vx,vy,args.audit is not None)
            metrics.append(dict(layout=fam,vx=vx,vy=vy,**stats))
            c.drawImage(ImageReader(heat),x,y,w,h)
            c.setLineWidth(.65);c.setStrokeColor(HexColor('#768a91'));c.rect(x,y,w,h)
            def xy(p):return x+p[0]/20*w,y+(p[1]+7)/14*h
            for nodes,col,dash,width in ((ref['teacher'],'#27253c',[3.2,2.3],1.2),(flight,GREEN,[],2.0)):
                q=c.beginPath();q.moveTo(*xy(nodes[0]))
                for pt in nodes[1:]:q.lineTo(*xy(pt))
                c.setDash(dash);c.setLineWidth(width);c.setStrokeColor(HexColor(col));c.drawPath(q)
            c.setDash([]);c.setStrokeColor(HexColor(INK));c.setFillColor(HexColor(INK))
            c.circle(*xy(ref['teacher'][0]),2.4,fill=1);c.setStrokeColor(HexColor(GREEN))
            c.circle(*xy(ref['goal']),3.4,fill=0)
            xx,yy=xy(flight[-1]);c.line(xx-3,yy-3,xx+3,yy+3);c.line(xx-3,yy+3,xx+3,yy-3)
            for v in (0,5,10,15,20):label(x+w*v/20-4,y-12,str(v),8,'Helvetica',MUTED)
            for v in (-7,0,7):label(x-17,y+h*(v+7)/14-3,str(v),8,'Helvetica',MUTED)
    label(40,122,'Immediate reward',12,'Helvetica-Bold')
    strip=Image.fromarray(rgb(np.linspace(-.035,.035,620))[None,:,:])
    c.drawImage(ImageReader(strip),171,120,310,10)
    for v in (-.035,0,.035):label(171+(v+.035)*310/.07-10,105,f'{v:+.3f}',9)
    label(531,122,'At a true terminal, next potential becomes zero.',13,'Helvetica-Bold')
    label(531,105,'Final step = (+10 hold or -10 exit / collision) minus previous potential and step costs.',11)
    label(40,77,'Red earns immediate credit and blue incurs a cost for this motion and history. Each move assumes the prior route estimate matched its nearest segment.',11)
    label(40,58,'Axes in metres. Level-flight hull radius is approximated as 6 cm. Safety buffers extend 25 cm from obstacles and 50 cm from room edges.',11)
    label(40,39,'Colors saturate at the legend endpoints. Pictured flights used the earlier reward and original launches. Course completion depends on the entire return.',11)
    label(1030,22,'1 / 1',9,'Helvetica',MUTED)
    c.setTitle('Revised simulator reward | Crate Yard and Alternating Gates')
    c.save()
    if args.audit:
        hashes={m.CONTRACT:sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (reward_v3,reward_v3_initial)}
        args.audit.write_text(json.dumps(dict(reward_sha256=hashes,panels=metrics),indent=2)+'\n')


if __name__=='__main__':
    main()
