"""Render the short simulator-perception explainer from frozen evaluation receipts."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--trial', required=True, type=Path, help='Completed twenty-flight development receipt')
parser.add_argument('--audit', required=True, type=Path, help='Frozen forty-eight-frame training audit receipt')
parser.add_argument('--rgb', required=True, type=Path, help='Registered Staggered Poles launch JPEG')
parser.add_argument('--depth-pair', required=True, type=Path, help='Registered true and predicted depth arrays')
parser.add_argument('--output', required=True, type=Path)
parser.add_argument('--font-dir', type=Path, help='Directory containing Arial.ttf and Arial Bold.ttf')
args = parser.parse_args()
trial_data = args.trial.read_bytes()
if sha256(trial_data).hexdigest() != '73def0fe5e30f1f5bcc3bee2651a102cd6e416968977ec329a81bbf30600b131':
    parser.error('Expected the complete December 1 development flight receipt')
trial = json.loads(trial_data)
audit_data = args.audit.read_bytes()
if sha256(audit_data).hexdigest() != '1634b037453108a09f2dfe4da79758ae134213e7e8155d5bb5ab0978bf23c246':
    parser.error('Expected the registered December 1 training audit')
audit = json.loads(audit_data)
sample = next(f for f in audit['frames'] if f['seed'] == 1840001 and f['step'] == 0)
if sha256(args.rgb.read_bytes()).hexdigest() != sample['camera_sha256']:
    parser.error('The RGB image does not match the marked training exposure')
if sha256(args.depth_pair.read_bytes()).hexdigest() != '715b8aad3873416a48b1ea7cae51c9323464ac4a4dc6ba671fd208536bf948a2':
    parser.error('Expected the registered depth images for the marked training exposure')
rows = trial['routes']
if (trial['complete'] is not True or trial['count'] != 20 or len(rows) != 20
        or len({r['seed'] for r in rows}) != 20
        or dict(Counter(r['outcome'] for r in rows)) != trial['outcomes']
        or trial['model_revision'] != audit['revision']):
    parser.error('Expected one completed flight per baseline layout with the registered depth model')
stamp = datetime.fromisoformat(trial['observed_utc']).astimezone(ZoneInfo('America/Detroit'))
target = args.output
W, H = 864, 612
M = 46
if args.font_dir:
    for alias, name in [('Body', 'Arial.ttf'), ('Bold', 'Arial Bold.ttf')]:
        pdfmetrics.registerFont(TTFont(alias, str(args.font_dir / name)))
else:
    for alias, face in [('Body', 'Helvetica'), ('Bold', 'Helvetica-Bold')]:
        pdfmetrics.registerFont(pdfmetrics.Font(alias, face, 'WinAnsiEncoding'))

c = canvas.Canvas(str(target), pagesize=(W,H), pageCompression=1)
c.setTitle('Can one camera guide the simulator drone?')
c.setAuthor('Autopilot Drone simulator project')
ink = '#132e39'
secondary = '#405b65'
muted = '#536c73'
green = '#09654f'
line = '#c7d6d5'
light = '#edf5f2'
amber = '#a74516'

def color(value): return HexColor(value)
def rule(x1,y1,x2,y2,stroke=line,weight=1):
    c.setStrokeColor(color(stroke)); c.setLineWidth(weight); c.line(x1,y1,x2,y2)
def rect(x,y,w,h,fill,stroke=None):
    c.setFillColor(color(fill))
    if stroke: c.setStrokeColor(color(stroke)); c.setLineWidth(.7)
    c.rect(x,y,w,h,fill=1,stroke=int(stroke is not None))
def text(x,y,value,size=15,font='Body',tint=ink):
    c.setFont(font,size); c.setFillColor(color(tint)); c.drawString(x,y,value)
def dot(x,y,r,fill,stroke=None,sw=1):
    c.setFillColor(color(fill))
    if stroke: c.setStrokeColor(color(stroke)); c.setLineWidth(sw)
    c.circle(x,y,r,fill=1,stroke=int(stroke is not None))
def link(x,y,label,url):
    size = 10
    text(x,y,label,size,'Bold',green)
    wd=pdfmetrics.stringWidth(label,'Bold',size)
    rule(x,y-2,x+wd,y-2,green,.55)
    c.linkURL(url,(x,y-4,x+wd,y+size),relative=0,thickness=0)
    return x+wd
def wrap(x,y,body,width,size=15,leading=20,font='Body',tint=ink):
    words=body.split()
    cur=''
    for word in words:
        new=cur+' '+word if cur else word
        if cur and pdfmetrics.stringWidth(new,font,size)>width:
            text(x,y,cur,size,font,tint); y-=leading; cur=word
        else: cur=new
    if cur: text(x,y,cur,size,font,tint); y-=leading
    return y
def header(kicker,title,sub):
    text(M,574,kicker,12,'Bold',green)
    text(M,528,title,36,'Bold')
    wrap(M,494,sub,W-2*M,16,22,'Body',secondary)
def footer(page):
    rule(M,46,W-M,46)
    text(M,28,'Simulator navigation   /   December 1, 2026',10,'Body',muted)
    c.setFont('Body',10); c.setFillColor(color(muted))
    c.drawRightString(W-M,28,f'{page} / 3')
def curve(points,tint,width):
    p=c.beginPath(); p.moveTo(*points[0])
    for xy in points[1:]: p.lineTo(*xy)
    c.setStrokeColor(color(tint));c.setLineWidth(width);c.setLineJoin(1)
    c.drawPath(p,stroke=1)

def schematic(x,y,w,h):
    rect(x,y,w,h,light)
    # Geometric drawing in arbitrary layout units. Only a subset of the rays is shown.
    ox,oy=x+w*.28,y+h*.49
    boxes=[(x+w*.51,y+h*.34,w*.09,h*.29),(x+w*.67,y+h*.03,w*.09,h*.24),
           (x+w*.68,y+h*.74,w*.13,h*.18),(x+w*.12,y+h*.73,w*.10,h*.16)]
    def entry_distance(dx,dy,box):
        xmin,ymin,bw,bh=box
        limit0,limit1=0,float('inf')
        for v,start,lo,hi in [(dx,ox,xmin,xmin+bw),(dy,oy,ymin,ymin+bh)]:
            if abs(v)<1e-8:
                if start<lo or start>hi: return float('inf')
            else:
                a,b=sorted([(lo-start)/v,(hi-start)/v]);limit0=max(limit0,a);limit1=min(limit1,b)
        return limit0 if limit0<=limit1 else float('inf')
    for a in range(0,360,10):
        theta=math.radians(a);dx,dy=math.cos(theta),math.sin(theta)
        length=min(90, *(entry_distance(dx,dy,box) for box in boxes))
        endx=ox+dx*length;endy=oy+dy*length
        rule(ox,oy,endx,endy,'#a1bfba',.8)
    for box in boxes: rect(*box,'#7e9494')
    route=[(ox,oy),(x+w*.44,y+h*.66),(x+w*.56,y+h*.70),(x+w*.64,y+h*.65),(x+w*.78,y+h*.49)]
    curve(route,green,3.5)
    dot(ox,oy,5,ink);dot(*route[-1],5,'#ffffff',green,2)
    text(x+11,y+10,'Illustration of one planning update',9,'Body',muted)

header('01   /   THE CONTROLLER','The 20/20 planner used distance readings.',
       'The simulator measured the distance to the first obstacle in each of 360 directions around the drone.')
schematic(M,255,342,194)
tx=419
for y,num,head,desc in [
    (423,'1','Measure the surroundings','Each ray gave one distance, out to eight metres.'),
    (357,'2','Choose a way around','Code used those distances and the goal direction to pick a nearby point with room to pass.'),
    (277,'3','Steer and check again','It updated the plan five times a second as it moved.')]:
    dot(tx+9,y+4,10,light)
    text(tx+5.8,y+.2,num,11,'Bold',green)
    text(tx+30,y,head,18,'Bold')
    wrap(tx+30,y-23,desc,350,14,18,'Body',secondary)
text(M,215,'Full-course goal holds',17,'Bold')
rule(M,203,W-M,203)
rows=[
    ('Learned steering from camera, SLAM and flight data','0 / 20','50 PPO cycles'),
    ('360° distance planner with a small learned correction','20 / 20','6 PPO cycles'),
    ('360° distance planner by itself','20 / 20','Original launches')]
for i,(name,score,detail) in enumerate(rows):
    y=179-i*31
    text(M,y,name,14)
    text(550,y,score,16,'Bold',green if i else ink)
    text(669,y,detail,12,'Body',secondary)
    rule(M,y-10,W-M,y-10)
wrap(M,88,'Each row covers the same 20 development layouts. The two learned runs used adjusted launches and a 90 s cap. The planner alone used original launches and a 180 s cap. It also held 4/4 on a matched adjusted-launch check.',W-2*M,11,15,'Body',muted)
footer(1);c.showPage()

header('02   /   THE CAMERA','One camera can estimate obstacle distances.',
       'These three views show the same instant on the Staggered Poles training course. The ring marks the pole straight ahead.')
rgb = Image.open(args.rgb).convert('RGB')
with np.load(args.depth_pair, allow_pickle=False) as depth_pair:
    true_depth = depth_pair['truth_z']
    estimated_depth = depth_pair['estimate_z']
palette=np.array([[250,221,118],[238,151,82],[187,83,87],[111,66,119],[60,61,105],[35,54,76]], dtype=float)
ticks=np.array([0,1.5,3,4.5,6.5,8])
def rgbdepth(z):
    out=np.stack([np.interp(z,ticks,palette[:,i]) for i in range(3)],axis=-1)
    return Image.fromarray(np.rint(out).astype('uint8'))
ds=175
xx=[M,336,625]
figs=[rgb,rgbdepth(true_depth),rgbdepth(estimated_depth)]
for i,(x,img,head,px) in enumerate(zip(xx,figs,['Camera image','True simulator depth','Depth from RGB'],[(224,142,448),(320,203,640),(224,142,448)])):
    text(x,443,head,15,'Bold')
    bottom=253
    c.drawImage(ImageReader(img),x,bottom,ds,ds)
    u,v,n=px; mx=x+(u+.5)*ds/n; my=bottom+(1-(v+.5)/n)*ds
    for lw,sc in [(3.5,ink),(1.5,'#ffffff')]:
        c.setStrokeColor(color(sc));c.setLineWidth(lw);c.circle(mx,my,6.3,fill=0,stroke=1)
    value=['One forward view','Pole at 0.89 m','Pole estimated at 2.25 m'][i]
    text(x,234,value,14,'Bold',amber if i==2 else ink)
fx=336; fy=208
for j in range(160):
    z=8*j/159
    v=[int(np.interp(z,ticks,palette[:,i])) for i in range(3)]
    rect(fx+j,fy,1.1,7,'#%02x%02x%02x'%tuple(v))
text(fx,fy-14,'0 m',10,'Body',muted);text(fx+141,fy-14,'8+ m',10,'Body',muted)
text(510,fy,'Both depth images use the same colour scale.',10,'Body',muted)
rule(M,177,W-M,177)
success=trial['outcomes'].get('hold',0)
text(M,144,f'{success} / {trial["count"]}',29,'Bold',green)
wrap(M,119,'goals held with depth estimated from RGB',205,14,18,'Body',secondary)
text(297,145,'20 / 20',29,'Bold',ink)
wrap(297,119,'goals held with exact forward depth',189,14,18,'Body',secondary)
wrap(522,145,'Both used the same planner, original development launches and a 180 s cap. The drone turned to look around and remembered recent views. The simulator supplied its motion and goal direction.',284,13,17,'Body',secondary)
text(M,61,'The marked sample is a training-layout example. The flight counts come from separate development layouts.',10,'Body',muted)
footer(2);c.showPage()

header('03   /   THE NEXT EXPERIMENT','Give depth and SLAM different jobs.',
       'Keep the steering code that finished the courses. Change one source of information at a time.')
rows=[
    ('Depth from RGB','How far away is that obstacle?',
     'On 735 nearby readings, a narrower camera view cut average distance error from 1.09 m to 0.44 m. The tradeoff is that the camera sees less to either side.'),
    ('Motion from SLAM','Where was the camera when it saw it?',
     'Use estimated position and heading to line up past views. Stella tracks visible landmarks. A blank patch could still be a wall, and its one-camera distance scale can drift.'),
    ('A local map and planner','Which gap can the drone use next?',
     'Keep track of which directions the camera has seen and when. Give stale or unseen space its own label. Compare goal holds and collisions after each change.')]
for j,(head,question,body) in enumerate(rows):
    y=429-j*96
    rule(M,y+19,W-M,y+19)
    text(M,y-7,head,19,'Bold',green)
    text(M,y-33,question,12,'Body',secondary)
    wrap(354,y-7,body,448,15,20,'Body',ink)
rect(M,103,W-2*M,53,light)
wrap(M+14,134,'What still needs proving',180,14,17,'Bold',green)
wrap(269,135,'Can the camera track its own motion accurately enough to remember obstacles and stop at the goal when simulator position is removed?',520,14,18)
text(M,80,'Read more',10,'Bold',muted)
x=link(118,80,'Tested depth model','https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/tree/8078d68a9c75a972131914f6afd0c1723be0da7f')
x=link(x+21,80,'Stella camera mapping','https://stella-cv.readthedocs.io/en/stable/parameters.html')
x=link(x+21,80,'Princeton’s MonoNav study','https://natesimon.github.io/mononav/')
link(x+21,80,'Project evidence and methods','https://github.com/araysuter/Autopoilt-Drone/blob/main/docs/CAMERA_ONLY_NAVIGATION.md')
text(M,58,'Development snapshot through '+stamp.strftime('%B %d, %Y at %I:%M %p %Z').replace(' 0',' ')+'.',9,'Body',muted)
footer(3);c.showPage();c.save()
print(target)
