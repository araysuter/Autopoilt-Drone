import argparse,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle, Circle
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from long_courses import make_course
from reward_v3 import RouteReward

def proj(path,x,y,initial=None):
 distance=np.full_like(x,np.inf); ind=np.zeros_like(x,dtype=int); pos=np.zeros_like(x)
 starts=np.r_[0.,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()[:-1]]
 for i,(a,b) in enumerate(zip(path[:-1],path[1:])):
  d=b-a; leng=np.linalg.norm(d); t=np.clip(((x-a[0])*d[0]+(y-a[1])*d[1])/leng**2,0,1)
  e=np.hypot(x-a[0]-t*d[0],y-a[1]-t*d[1]); take=e<distance
  if initial is not None: take &= abs(initial-i)<=1
  distance[take]=e[take]; ind[take]=i; pos[take]=starts[i]+leng*t[take]
 return pos,distance,ind

def gaps(scene,x,y):
 gap=np.full_like(x,.25)
 for o in scene.obstacles:
  if o.kind=='box':
   dx=np.maximum(np.abs(x-o.x)-o.half_x,0); dy=np.maximum(np.abs(y-o.y)-o.half_y,0)
   distance=np.hypot(dx,dy)
  else:
   distance=np.hypot(x-o.x,y-o.y)-o.half_x
  gap=np.minimum(gap,distance-.06)
 xmin,xmax,ymin,ymax=scene.bounds
 return gap,np.minimum.reduce([x-xmin,xmax-x,y-ymin,ymax-y])-.06

def mapfield(scene,path,v):
 xmin,xmax,ymin,ymax=scene.bounds
 x,y=np.meshgrid(np.linspace(xmin,xmax,500),np.linspace(ymin,ymax,160)); dt=.05
 ox,oy=x-dt*v[0],y-dt*v[1]; s0,d0,idx=proj(path,ox,oy); s1,d1,_=proj(path,x,y,idx)
 c0,b0=gaps(scene,ox,oy); c1,b1=gaps(scene,x,y)
 length=np.linalg.norm(np.diff(path,axis=0),axis=1).sum(); travel=dt*np.hypot(*v)
 arc=np.clip(s1,s0-1.25*travel,s0+1.25*travel); offset=np.clip(d1,d0-travel,d0+travel)
 def pot(s,d,c,b):
  return 5*np.clip(s/length,0,1)+1.5*(1-np.clip((d-1.5)/1.5,0,1))+.5*np.clip(c/.25,0,1)+.5*np.clip(b/.5,0,1)
 danger=1-np.minimum(np.clip(c1/.25,0,1),np.clip(b1/.5,0,1))
 val=.9995*pot(arc,offset,c1,b1)-pot(s0,d0,c0,b0)-dt*.02-dt*.05*danger
 valid=(c0>0)&(c1>0)&(b0>-.06)&(b1>-.06)
 # Compare formula directly with production reward for representative valid cells.
 for k in np.flatnonzero(valid)[::max(1,int(valid.sum()/20))][:20]:
  f=lambda a:float(a.flat[k])
  a=RouteReward(route_length_m=length,progress_m=f(s0),path_error_m=f(d0),clearance_m=f(c0),boundary_m=f(b0))
  b=sum(a.step(progress_m=f(s1),path_error_m=f(d1),clearance_m=f(c1),boundary_m=f(b1),dt=dt,travel_m=travel).values())
  assert abs(b-f(val))<1e-10,(b,f(val))
 return np.ma.masked_where(~valid,val),dict(valid=int(valid.sum()),minimum=float(val[valid].min()),maximum=float(val[valid].max()),under=int((val[valid]<-.035).sum()),over=int((val[valid]>.035).sum()))

parser=argparse.ArgumentParser(description='Conditional nonterminal reward maps for representative long courses.')
parser.add_argument('--image',required=True,type=Path); parser.add_argument('--audit',required=True,type=Path)
parser.add_argument('--family',choices=('gates','islands'),default='gates'); args=parser.parse_args()
fig,axes=plt.subplots(2,3,figsize=(17,8)); fig.subplots_adjust(left=.055,right=.985,top=.89,bottom=.22,hspace=.44,wspace=.14)
metrics=[]
for row,(split,seed) in enumerate(([('train',3100000),('development',3200000)] if args.family=='gates' else [('train',3400000),('development',3500000)])):
 scene,route=make_course(split,seed); path=np.array(route['approved_path']); bounds=scene.bounds
 for col,(label,v) in enumerate([('East at 0.5 m/s',(.5,0)),('South at 0.5 m/s',(0,-.5)),('Hover',(0,0))]):
  ax=axes[row,col]; z,stats=mapfield(scene,path,v); metrics.append(dict(split=split,seed=seed,motion=label,**stats))
  cmap=plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#abb1b4')
  im=ax.imshow(z,origin='lower',extent=[bounds[0],bounds[1],bounds[2],bounds[3]],aspect='equal',cmap=cmap,norm=TwoSlopeNorm(vmin=-.035,vcenter=0,vmax=.035),interpolation='nearest')
  for o in scene.obstacles:
   patch=Rectangle((o.x-o.half_x,o.y-o.half_y),2*o.half_x,2*o.half_y,color='#70777b') if o.kind=='box' else Circle((o.x,o.y),o.half_x,color='#70777b')
   ax.add_patch(patch)
  ax.plot(path[:,0],path[:,1],'--',lw=1.2,color='#1e2433',label='generated reference')
  ax.plot(*scene.start,'o',color='black',ms=3); ax.plot(*scene.goal,'o',mfc='none',mec='green',ms=7)
  ax.set_title(f'{split.title()} {seed} · {label}',fontsize=10); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
fig.suptitle('Historical v3.1 reward: conditional one-step maps on synthetic long courses',fontsize=16,fontweight='bold')
cax=fig.add_axes([.2,.125,.6,.025]); fig.colorbar(im,cax=cax,orientation='horizontal',label='Immediate reward per 0.05 s step (color clipped at ±0.035)')
fig.text(.5,.025,'Dashed: generated geometric reference (not human approved). Dot: launch. Green ring: goal. Gray: obstacle / blocked step.\nApprox. 6 cm hull. Each cell starts at nearest local segment; terminal rewards excluded. Hover has no positive progress. Retracing re-earns progress after giveback.',ha='center',fontsize=9)
fig.savefig(args.image,dpi=140,bbox_inches='tight'); args.audit.write_text(json.dumps(metrics,indent=2)+'\n')
