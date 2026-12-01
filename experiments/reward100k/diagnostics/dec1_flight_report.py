"""Reproduce the December 1 simulator flight comparison from its private snapshot."""
import argparse
import hashlib
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from textwrap import wrap

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--snapshot', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
snapshot = args.snapshot.read_bytes()
expected = 'eb1f0be4b81d570288622513e0ade9aa796a4064e0e37e4b3c16cf7ebbe6ae24'
if hashlib.sha256(snapshot).hexdigest() != expected:
    parser.error('Expected the December 1 evaluation snapshot ' + expected)
summary = json.loads(snapshot)
evals = summary['evaluations']
def joined(names):
    rows={}
    for n in names:
        assert evals[n]['complete'],n
        for r in evals[n]['flights']:
            assert r['episode_id'] not in rows
            rows[r['episode_id']] = r
    return rows

direct = joined(['direct-studio-fifty'])
hybrid = joined(['lidar-studio-six', 'lidar-studio-six-rest'])
assert direct.keys() == hybrid.keys() and len(direct) == 20
def assert_pair(a,b):
    for k in ('episode_id','family','seed','scenario','start','goal'):
        assert a[k]==b[k],(k,a[k],b[k])
for i in direct: assert_pair(direct[i],hybrid[i])
near_d = {r['episode_id']:r for r in evals['recovery-fifty-direct']['flights']}
near_h = joined(['recovery-lidar-learned'])
for i in near_d: assert_pair(near_d[i],near_h[i])
def counts(d): return Counter(v['status'] for v in d.values())
dc,hc=counts(direct),counts(hybrid)
stamp=datetime.fromisoformat(summary['as_of']).astimezone(ZoneInfo('America/Detroit')).strftime('%d %b %Y, %I:%M %p ET')
out = args.output
c=Canvas(str(out),pagesize=(840,595))
c.setTitle('What changed in simulator navigation')
navy='#172E37'; muted='#4B626C'; blue='#2863aa'; green='#13754F'; gray='#D5DBDB'; light='#DCE4E4'
def txt(x,y,s,size=11,bold=False,col=navy):
    c.setFont('Helvetica-Bold' if bold else 'Helvetica',size); c.setFillColor(HexColor(col)); c.drawString(x,y,s)
def ln(x,y,u,v,col=light,w=1):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(w); c.line(x,y,u,v)
def header(title,sub,n):
    txt(36,558,'SIMULATOR NAVIGATION   /   CAMERA, MAPPING AND CONTROL',9,True,muted)
    assert stringWidth(title,'Helvetica-Bold',22)<769,title
    txt(36,523,title,22,True);txt(36,500,sub,10.5)
    ln(36,39,804,39)
    txt(36,23,'Ubuntu flight evaluation   |   '+stamp+'   |   20 matched development layouts',9,False,muted)
    txt(769,23,f'{n} / 13',9,False,muted)
def table(xs, y, heads, rows, step=34):
    for x,t in zip(xs,heads): txt(x,y,t,10,True,muted)
    for j,row in enumerate(rows,1):
        yy=y-step*j
        for col,(x,t) in enumerate(zip(xs,row)): txt(x,yy,str(t),12,col==0)
        ln(40,yy-9,797,yy-9)
def paras(y,blocks,size=11,leading=16,width=115):
    for s in blocks:
        for line in wrap(s,width=width):
            txt(40,y,line,size);y-=leading
        y-=7
    return y

header(f'Direct PPO finished {dc["success"]}/20 courses. Range-assisted PPO finished {hc["success"]}/20.',
       'Planned endpoint checkpoints from one simulator training seed. Every score on this page counts a physical goal hold.',1)
table([40,309,451,573,688],455,['Policy and split','Holds / flights','Collisions','Exits','Timeouts'],[
    ['Direct RGB / SLAM, cycle 50',f'{dc["success"]} / 20',dc['collision'],dc['exit'],dc['timeout']],
    ['Range-assisted PPO, cycle 6',f'{hc["success"]} / 20',hc['collision'],hc['exit'],hc['timeout']],
    ['Range controller, original starts','20 / 20','0','0','0'],
    ['Forward depth, original starts','20 / 20','0','0','0']],32)
paras(271,[
'Both learned policies began with the same repaired vision initializer. Direct PPO trained for 102,400 transitions. The range-assisted actor trained for 6,144 and can adjust each command from the local range controller by up to 10% of full scale. The two runs answer different questions.',
'The matched flights used adjusted starts, RGB224, native Stella maps and the same Ubuntu evaluator with a 90-second full-course limit. Each learned checkpoint flew each of the 20 development layouts once. Additional recovery probes repeat two layouts. The original-start controller baselines used a 180-second limit.',
'The range controller gets an ideal simulated 360-degree scan. Forward depth uses a synthetic metric depth channel, a launch scan and recent observations. Both receive the relative goal and horizontal motion. They can steer without a learned policy or an approved route.',
'Checkpoints were selected at prespecified training budgets. The comparisons below use physical outcomes. The legacy weighted index gives exits partial credit and is excluded from this scoreboard. Reserved test layouts were kept out of this study.'],10.4,15,132)
c.showPage()

header('Boundary penalties were tested from recoverable exits',
       'Four training-layout starts place the drone near different room boundaries with outward momentum. Each expert recovered.',2)
d=summary['penalties']['penalty-four-sides-v31']; arms=d['complete']['training']; probes=d['complete']['paired_training_probes']
rows=[]
for a in (5,10,25,50,100):
    traj=arms[f'exit-{a}']; pr=probes[f'exit-{a}']['outcomes']; train=traj['outcomes']
    rows.append([f'-{a}',traj['transitions'],train.get('exit',0),pr.get('exit',0),pr.get('collision',0),pr.get('timeout',0)])
table([40,143,270,391,530,658],455,['Exit cost','Training steps','Training exits','Probe exits / 4','Collisions / 4','Survived / 4'],rows,32)
paras(248,[
'Each arm used four streams, four updates of 32 steps per stream, identical initialization and the same four starts. The expert held the goal on 4/4. The starting checkpoint exited all four in 0.35-0.45 s. A surviving probe reached the 3 s diagnostic cutoff. These deliberately selected starts measure immediate control.',
'In a separate comparison of physical outcomes, all tested costs preferred a successful recovery to continuing an exit on 15/15 feasible branches. At an exit penalty of -100 with collision fixed at -10, colliding could earn up to 88.47 points more than leaving the room. The full-course experiments used -10 for both failure types.',
'The revised reward accounts for ordered route progress, a 25 cm obstacle buffer and a 50 cm boundary buffer. Travel bounds prevent the scorer from crediting metres of progress for a small advance near a bend.',
'The launch audit moved 41 of 100 full starts across the 363-route catalog. Visibility improved on all 41 and 25 cleared both obstruction thresholds. The corrected teacher completed all 41 adjusted courses. The other 263 catalog entries are recovery or repair starts.'],10.1,14,137)
c.showPage()

def panel(row,x,top,label,zoom=False):
    g=summary['geometry'][row['family']]
    goal=row['goal'][:2];gx,gy=goal
    bounds=(gx-3,gx+2,gy-1.6,gy+1.6) if zoom else (0,20,-7,7)
    xmin,xmax,ymin,ymax=bounds;scale=45 if zoom else 9.5
    w=(xmax-xmin)*scale; h=(ymax-ymin)*scale; left=x+77; bottom=top-h-31
    def xy(p): return (left+(p[0]-xmin)*scale,bottom+(p[1]-ymin)*scale)
    txt(x,top,label+'   /   '+row['family'].replace('_',' ').title(),12,True)
    txt(x,top-15,f"{row['status'].title()}   |   {row['seconds']:.1f} s",10)
    c.saveState()
    rect=c.beginPath(); rect.rect(left,bottom,w,h); c.clipPath(rect,stroke=0)
    for a,b,e,f in g['boxes']:
        c.setFillColor(HexColor(gray)); c.rect(*xy([a,e]),(b-a)*scale,(f-e)*scale,fill=1,stroke=0)
    for pts,col,dash in [(g['teacher'],'#667D88',[4,3]),(row['path'],blue,[])]:
        p=c.beginPath(); p.moveTo(*xy(pts[0]))
        for point in pts[1:]: p.lineTo(*xy(point))
        c.setStrokeColor(HexColor(col));c.setDash(dash);c.setLineWidth(1.3 if dash else 2);c.drawPath(p)
    c.setDash([])
    c.setFillColor(HexColor(navy));c.circle(*xy(row['start']),2.8,fill=1,stroke=0)
    c.setStrokeColor(HexColor(green));c.setLineWidth(1.7);c.circle(*xy(goal),4.5,fill=0)
    u,v=xy(row['end']);col={'collision':'#ac343e','success':green,'timeout':'#936400','exit':'#703d8e'}[row['status']]
    ln(u-3,v-3,u+3,v+3,col,1.6);ln(u-3,v+3,u+3,v-3,col,1.6);c.restoreState()
    c.setStrokeColor(HexColor('#98A9AD'));c.setLineWidth(.6);c.rect(left,bottom,w,h)
    for a in range(math.ceil(xmin),math.floor(xmax)+1,1 if zoom else 5): txt(xy([a,ymin])[0]-3,bottom-10,str(a),8,False,muted)
    for b in range(math.ceil(ymin),math.floor(ymax)+1,1 if zoom else 7): txt(left-17,xy([xmin,b])[1]-2,str(b),8,False,muted)
def legend():
    txt(36,475,'Blue = recorded trajectory     |     Dashed = approved full route     |     Gray = obstacle footprint     |     Axes in metres',10,False,muted)
    txt(36,457,'Dot = launch     |     Green ring = goal     |     Terminal cross = hold (green), collision (red), exit (purple) or timeout (amber)',9.5,False,muted)
for j in range(10):
    pair=sorted(direct)[2*j:2*j+2]
    families=' and '.join(direct[i]['family'].replace('_',' ').title() for i in pair)
    cnt=sum(hybrid[i]['status']=='success' for i in pair)
    failures='/'.join(direct[i]['status'] for i in pair)
    notes={'collision/collision':'Direct PPO struck an obstacle on both routes','collision/exit':'Direct PPO struck one obstacle and exited one course','exit/collision':'Direct PPO exited one course and struck one obstacle','collision/timeout':'Direct PPO collided once and ran out of time once','timeout/collision':'Direct PPO ran out of time once and collided once','exit/timeout':'Direct PPO exited one course and timed out on the other','timeout/exit':'Direct PPO timed out once and exited once','timeout/timeout':'Direct PPO ran out of time on both courses','exit/exit':'Direct PPO left both courses'}
    header(notes.get(failures,f'{cnt} range-assisted holds on these two courses'),families+f'   |   The range-assisted policy held {cnt}/2 goals.',3+j)
    legend()
    for k,i in enumerate(pair):
        panel(direct[i],44,426-k*190,'Direct PPO')
        panel(hybrid[i],438,426-k*190,'Range-assisted PPO')
    c.showPage()
i=next(i for i in near_d if near_d[i]['scenario']=='near-goal-overshoot' and near_d[i]['family']=='offset_corridor')
header('Stopping from a near-goal overshoot','Offset Corridor, 60-second recovery limit. The lower panels enlarge the same goal area on both trajectories.',13);legend()
for j,(d,label) in enumerate(((near_d,'Direct PPO'),(near_h,'Range-assisted PPO'))):
    panel(d[i],44+394*j,428,label);panel(d[i],44+394*j,226,label+' / zoom',True)
c.showPage();c.save()
print(out)
