"""Seeded outdoor geometry and collision-clear geometric route previews.

Independent of the trained environment: animated markers are kinematic, not policy
outputs or dynamically feasible drone trajectories.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import heapq
import json
import math
from pathlib import Path
import random

SCENE_VERSION = "outdoor-v1"


@dataclass(frozen=True)
class Obstacle:
    kind: str
    x: float
    y: float
    half_x: float
    half_y: float
    height: float


@dataclass(frozen=True)
class Scene:
    seed: int
    bounds: tuple[float, float, float, float]
    start: tuple[float, float]
    goal: tuple[float, float]
    obstacles: tuple[Obstacle, ...]
    family: str = "grove"


def generate_scene(seed: int, family: str = "grove") -> Scene:
    """Create staggered rows of trees, poles and boxes with traversable gaps."""
    if family not in ('grove', 'yard', 'slalom'):
        raise ValueError('Unknown scene family')
    rng = random.Random(seed)
    obstacles = []
    if family == 'slalom':
        sign = rng.choice((-1, 1))
        for index, x in enumerate((4., 8., 12., 16.)):
            gap = sign * (-1)**index * rng.uniform(2., 2.6)
            for lo, hi in ((-7., gap-1.3), (gap+1.3, 7.)):
                obstacles.append(Obstacle('box', x, (lo+hi)/2, .25, (hi-lo)/2, 2.5))
        return Scene(seed, (0.,20.,-7.,7.), (1.,0.), (19.,0.), tuple(obstacles), family)
    if family == 'yard':
        for index, x in enumerate((4., 8., 12., 16.)):
            center = (-1)**index * rng.uniform(.4, 1.4)
            obstacles.append(Obstacle('box',x,center,rng.uniform(.6,.9),rng.uniform(1.,1.5),2.8))
            for y in (-5.,5.):
                obstacles.append(Obstacle('pole',x+rng.uniform(-.6,.6),y,.22,.22,3.))
        return Scene(seed, (0.,20.,-7.,7.), (1.,0.), (19.,0.), tuple(obstacles), family)
    for x in (4., 8., 12., 16.):
        gap = rng.choice((-3., 0., 3.))
        for y in (-5., -3., -1., 0., 1., 3., 5.):
            if abs(y-gap) < 1.7:
                continue
            kind = rng.choice(('tree', 'pole', 'box'))
            radius = rng.uniform(.22, .4) if kind != 'box' else rng.uniform(.4, .6)
            obstacles.append(Obstacle(kind, x+rng.uniform(-.3, .3), y,
                                      radius, radius, rng.uniform(2.5, 4.)))
    return Scene(seed, (0., 20., -7., 7.), (1., 0.), (19., 0.), tuple(obstacles), family)


def segment_clear(a, b, scene: Scene, clearance=.4):
    """Exact slab intersection against inflated conservative XY obstacle boxes.

    Boundary contact counts as collision; clearance is radius plus safety margin.
    Trees and poles use circumscribed boxes, conservative relative to cylinders.
    """
    if clearance < 0:
        raise ValueError('clearance must be nonnegative')
    xmin, xmax, ymin, ymax = scene.bounds
    for x, y in (a, b):
        if not (xmin+clearance < x < xmax-clearance and ymin+clearance < y < ymax-clearance):
            return False
    for obj in scene.obstacles:
        low = (obj.x-obj.half_x-clearance, obj.y-obj.half_y-clearance)
        high = (obj.x+obj.half_x+clearance, obj.y+obj.half_y+clearance)
        enter, leave = 0., 1.
        for axis in (0, 1):
            delta = b[axis]-a[axis]
            if abs(delta) < 1e-12:
                if not low[axis] <= a[axis] <= high[axis]:
                    enter, leave = 1., 0.
                    break
            else:
                first, last = sorted(((low[axis]-a[axis])/delta, (high[axis]-a[axis])/delta))
                enter, leave = max(enter, first), min(leave, last)
        if enter <= leave:
            return False
    return True


def plan_route(scene: Scene, clearance=.4, resolution=.25):
    """A* with segment collision checks followed by line-of-sight simplification."""
    if not math.isfinite(resolution) or resolution <= 0:
        raise ValueError('resolution must be positive and finite')
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError('clearance must be nonnegative and finite')
    xmin, xmax, ymin, ymax = scene.bounds
    def point(node): return (xmin+node[0]*resolution, ymin+node[1]*resolution)
    def node(point): return (round((point[0]-xmin)/resolution), round((point[1]-ymin)/resolution))
    start, goal = node(scene.start), node(scene.goal)
    if not segment_clear(scene.start, point(start), scene, clearance) or not segment_clear(point(goal), scene.goal, scene, clearance):
        raise ValueError('Start/goal cannot connect to planning grid')
    queue = [(math.dist(point(start), point(goal)), 0., start)]
    costs, parents = {start: 0.}, {}
    while queue:
        _, cost, current = heapq.heappop(queue)
        if cost != costs[current]: continue
        if current == goal: break
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            nxt = (current[0]+dx, current[1]+dy)
            if not segment_clear(point(current), point(nxt), scene, clearance): continue
            proposed = cost+math.hypot(dx,dy)*resolution
            if proposed < costs.get(nxt, math.inf):
                costs[nxt], parents[nxt] = proposed, current
                heapq.heappush(queue, (proposed+math.dist(point(nxt),point(goal)), proposed, nxt))
    else:
        raise ValueError('No collision-clear route at this resolution')
    path = [goal]
    while path[-1] != start: path.append(parents[path[-1]])
    raw = [scene.start]+[point(n) for n in reversed(path)]+[scene.goal]
    route, index = [raw[0]], 0
    while index < len(raw)-1:
        farthest = next(j for j in range(len(raw)-1,index,-1) if segment_clear(raw[index], raw[j], scene, clearance))
        route.append(raw[farthest]); index = farthest
    return route


def render_preview(scene, route, output: Path, seconds=10., fps=20):
    import numpy as np
    import pybullet as p
    from PIL import Image, ImageDraw
    client = p.connect(p.DIRECT)
    def body(shape, pos, color, **kwargs):
        visual = p.createVisualShape(shape, rgbaColor=color, physicsClientId=client, **kwargs)
        return p.createMultiBody(baseMass=0, baseVisualShapeIndex=visual, basePosition=pos, physicsClientId=client)
    try:
        body(p.GEOM_BOX, [10,0,-.12], [.33,.46,.26,1], halfExtents=[10,7,.1])
        for obj in scene.obstacles:
            color = [.48,.32,.18,1] if obj.kind == 'tree' else [.5,.54,.58,1]
            if obj.kind == 'box':
                body(p.GEOM_BOX,[obj.x,obj.y,obj.height/2], [.7,.43,.22,1], halfExtents=[obj.half_x,obj.half_y,obj.height/2])
            else:
                body(p.GEOM_CYLINDER,[obj.x,obj.y,obj.height/2],color,radius=obj.half_x,length=obj.height)
                if obj.kind == 'tree':
                    # Decorative canopy remains above the fixed 1 m flight plane.
                    body(p.GEOM_SPHERE,[obj.x,obj.y,obj.height+.5],[.12,.36,.16,1],radius=.8)
        distances = [0.]
        for a,b in zip(route,route[1:]): distances.append(distances[-1]+math.dist(a,b))
        for a,b in zip(route,route[1:]):
            for t in np.linspace(0,1,max(2,int(math.dist(a,b)*5))):
                body(p.GEOM_SPHERE,[a[0]*(1-t)+b[0]*t,a[1]*(1-t)+b[1]*t,.08],[1,.8,.1,1],radius=.06)
        marker = body(p.GEOM_SPHERE,[*scene.start,1.],[.15,.6,1,1],radius=.2)
        view=p.computeViewMatrix([20,-18,20],[10,0,0],[0,0,1])
        projection=p.computeProjectionMatrixFOV(52,16/9,.1,100)
        def frame(fraction):
            d=fraction*distances[-1]
            i=min(next((j for j in range(len(distances)-1) if distances[j+1]>=d),len(route)-2),len(route)-2)
            t=(d-distances[i])/max(1e-12,distances[i+1]-distances[i])
            position=[route[i][k]*(1-t)+route[i+1][k]*t for k in (0,1)]
            p.resetBasePositionAndOrientation(marker,[*position,1.],[0,0,0,1],physicsClientId=client)
            pixels=p.getCameraImage(960,540,view,projection,renderer=p.ER_TINY_RENDERER,physicsClientId=client)[2]
            image=Image.fromarray(np.asarray(pixels,dtype=np.uint8).reshape(540,960,4)[...,:3])
            draw=ImageDraw.Draw(image);draw.rectangle((0,0,960,46),fill='#12202c')
            draw.text((14,9),f'{scene.family.upper()} | seed {scene.seed} | geometric route preview',fill='white')
            draw.text((14,27),'Kinematic marker at 1 m altitude. No learned policy or flight dynamics.',fill='#ffd578')
            return image
        output.parent.mkdir(parents=True,exist_ok=True)
        if output.suffix.lower() == '.png': frame(0).save(output)
        else:
            import imageio_ffmpeg
            writer=imageio_ffmpeg.write_frames(str(output),(960,540),fps=fps,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p')
            writer.send(None)
            try:
                for f in np.linspace(0,1,max(2,int(seconds*fps))): writer.send(np.asarray(frame(f)))
            finally: writer.close()
    finally: p.disconnect(client)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--family',choices=('grove','yard','slalom'),default='grove')
    parser.add_argument('--output',type=Path,required=True,help='New .json, .png or .mp4 file')
    parser.add_argument('--clearance',type=float,default=.4,help='Inflation radius in meters')
    parser.add_argument('--seconds',type=float,default=10.)
    args=parser.parse_args(argv)
    if args.output.exists() or args.output.with_suffix(args.output.suffix+'.json').exists(): parser.error('Output or metadata sidecar already exists')
    if args.output.suffix.lower() not in ('.json','.png','.mp4'): parser.error('Expected .json, .png or .mp4')
    if not math.isfinite(args.seconds) or args.seconds <= 0: parser.error('seconds must be positive and finite')
    scene=generate_scene(args.seed,args.family)
    route=plan_route(scene,args.clearance)
    payload={'scene_version':SCENE_VERSION,'scene':asdict(scene),'route_xy_m':route,'flight_altitude_m':1.,'clearance_m':args.clearance,
             'method':'A* on inflated XY boxes; line-of-sight simplification',
             'limitations':'Geometric kinematic preview only; no learned policy, PID, wind or flight dynamics.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.suffix.lower()=='.json': args.output.write_text(json.dumps(payload,indent=2)+'\n')
    else:
        render_preview(scene,route,args.output,args.seconds)
        args.output.with_suffix(args.output.suffix+'.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'obstacles':len(scene.obstacles),'waypoints':len(route)}))


if __name__=='__main__': main()
