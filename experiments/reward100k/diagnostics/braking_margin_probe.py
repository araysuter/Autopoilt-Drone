"""Explore a predeclared fine gap grid near the teacher's braking margin.

The preview evaluates 35 physical steps of teacher control. Every published
row is separately qualified to a complete hold and a live-map healthy-parent
exit using the exact same trial state and boundary_power.verify.
"""
import argparse
import json
from pathlib import Path
from math import pi

from boundary_power import derive, verify, init, CatalogProbeEnv, CatalogTeacher, smooth_route, atomic_json, file_hash


def survives(route):
    with CatalogProbeEnv(slam_size=448,max_steps=35) as env:
        env.reset_case(route)
        env._camera=lambda:None
        controller=CatalogTeacher(env,smooth_route(route,env.scene))
        for _ in range(35):
            _,_,done,cut,info=env.step(controller.action())
            if done or cut:
                return not info['collision'] and not info['out_of_bounds']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bridge',type=Path,default=Path('linux-stella/run-bridge'))
    p.add_argument('--vocabulary',type=Path,default=Path('linux-stella/orb_vocab.fbow'))
    a=p.parse_args();a.out.mkdir(exist_ok=False,parents=True)
    allowed=json.loads(a.source.read_text());assert allowed['contract']=='train-terminal-sensitivity-v1'
    bases=[r for r in allowed['routes'] if r['initialScenario']['label']!='obstacle']
    assert all(r['split']=='train' and r['trainingEligible'] for r in bases)
    # Take the first training seed per side, keeping one matched use of each side.
    bases=bases[:4]
    assert len(set(r['initialScenario']['label'] for r in bases))==4
    init(a.checkpoint,a.bridge,a.vocabulary)
    gaps=[.09,.10,.11,.12,.13,.14,.15,.16,.17,.18,.19,.20,.21,.22,.23,.24]
    yaws=[pi/2,-pi/2,0,pi]
    speed=.36
    receipt=dict(contract='train-parent-braking-margin-sensitivity-v1',diagnostic_only=True,source_sha256=file_hash(a.source),checkpoint_sha256=file_hash(a.checkpoint),speed=speed,gaps=gaps,yaws=yaws,selection='smallest gap on grid where teacher survives first 35 steps; then require both complete expert hold and policy exit within 32 steps. This is a failure-enriched train-only sensitivity probe.')
    rows=[];selected=[];observations=[]
    for i,yaw in enumerate(yaws):
        for base in bases:
            if any(r['seed']==base['seed'] for r in rows):continue
            # Search the ordered, fixed grid for the smallest viable teacher gap.
            lo=0;hi=len(gaps)
            while lo<hi:
                mid=(lo+hi)//2;route=derive(base,gaps[mid],speed,yaw,f'margin-{i}-{mid}')
                if survives(route):hi=mid
                else:lo=mid+1
            if lo==len(gaps):continue
            route=derive(base,gaps[lo],speed,yaw,f'margin-{i}-{lo}');record=verify(route)
            observations.append(dict(gap=gaps[lo],**record))
            print(json.dumps(observations[-1]),flush=True)
            if record.get('parent')=='exit' and record['expert']=='success':
                rows.append(route);selected.append(observations[-1]);atomic_json(a.out/f'qualified-{len(rows):02}.json',dict(**receipt,routes=rows,qualification=selected))
            atomic_json(a.out/'search.json',dict(**receipt,checks=observations))
    if rows:atomic_json(a.out/'terminal-smoke-routes.json',dict(**receipt,routes=rows,qualification=selected))


if __name__=='__main__':main()
