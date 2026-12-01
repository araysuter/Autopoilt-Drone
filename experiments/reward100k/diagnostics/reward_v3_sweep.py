"""Compare simulator outcomes under five terminal costs without updating policy weights.

The Ubuntu project root supplies the training catalog and historical development
flights. Simulation is CPU-only. Branches share the recorded physical state.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import reward_v3
from reward_v3 import DEFAULT_GAMMA, RouteReward, TIME_COST_PER_SECOND, PROXIMITY_COST_PER_SECOND

COSTS = (5., 10., 20., 50., 100.)
GAMMAS = (.997, DEFAULT_GAMMA)
DT = .05


def sample(env, route):
    s, error = route.project(env.raw[:2])
    gap = .25
    body = int(env.aviary.DRONE_IDS[0])
    for obj in env.obstacle_ids:
        contacts = env.p.getClosestPoints(body, obj, .25, physicsClientId=env.client)
        for info in contacts:
            gap = min(gap, info[8])
    xmin, xmax, ymin, ymax = env.scene.bounds
    x, y = env.raw[:2]
    return [s, error, gap, min(x-xmin, xmax-x, y-ymin, ymax-y)-.06, x, y]


def state_fields(row):
    return dict(zip(('progress_m', 'path_error_m', 'clearance_m', 'boundary_m'), row))


def returns(values, length, start, outcome):
    """First measure exact terms at the reference cost, then vary only the terminal."""
    result = []
    for gamma in GAMMAS:
        reward = RouteReward(route_length_m=length, gamma=gamma, **state_fields(start))
        total = 0.
        discount = 1.
        xy = start[4:6]
        for i, row in enumerate(values):
            motion = np.linalg.norm(np.subtract(row[4:6], xy))
            xy = row[4:6]
            terms = reward.step(**state_fields(row), dt=DT, travel_m=motion,
                                outcome=outcome if i+1 == len(values) else None)
            total += discount * sum(terms.values())
            discount *= gamma
        # For a stationary hover, extend identically beyond the artificial cutoff.
        # Raw episodic sums are still reported separately for every trajectory.
        tail = 0.
        if outcome == 'timeout':
            last = values[-1]
            safety = min(np.clip(last[2]/.25, 0, 1), np.clip(last[3]/.5, 0, 1))
            features = dict(state_fields(last), progress_m=reward.projected_m, path_error_m=reward.offset_m)
            repeated = RouteReward(route_length_m=length, gamma=gamma, **features)
            step_terms = repeated.step(**state_fields(last), dt=DT, travel_m=0.)
            assert np.isclose(step_terms['proximity'], -DT*PROXIMITY_COST_PER_SECOND*(1.-safety))
            assert np.isclose(step_terms['time'], -DT*TIME_COST_PER_SECOND)
            tail = discount * sum(step_terms.values()) / (1.-gamma)
        for cost in COSTS:
            switch_exit = (10.-cost)*gamma**(len(values)-1) if outcome == 'exit' else 0.
            switch_both = (10.-cost)*gamma**(len(values)-1) if outcome in ('exit','collision') else 0.
            result.append(dict(gamma=gamma,cost=cost,fixed_crash_return=total+switch_exit+tail,
                               matched_cost_return=total+switch_both+tail,timeout_tail=tail))
    return result


def label(info, done, trunc):
    if not(done or trunc):
        return None
    if info['collision']:
        return 'collision'
    if info['out_of_bounds'] or info.get('altitude_violation',False):
        return 'exit'
    if info['success']:
        return 'success'
    assert trunc
    return 'timeout'


def training_pair(job):
    from drone_nav.catalog_collection import CatalogTeacher, smooth_route
    from drone_nav.velocity_control import world_to_heading
    from ppo_overnight import TrainingEnv
    from replay_reward import OrderedRoute

    route, mode = job
    assert route['split']=='train' and route['trainingEligible'] and route['scenario']=='baseline'
    with TrainingEnv(slam_size=448,max_steps=3600) as env:
        env.reset_route(route)
        env._goal_hold_steps=0
        ordered=OrderedRoute(route['approved_path'],env.raw[:2])
        start=sample(env,ordered)
        teacher=CatalogTeacher(env,smooth_route(route,env.scene))
        # Physics and collisions are independent of camera readback.
        env._camera = lambda:None
        nearest=min(env.scene.obstacles,key=lambda ob:np.hypot(env.raw[0]-ob.x,env.raw[1]-ob.y))
        target = np.array([nearest.x,nearest.y]) if mode=='aim_at_obstacle' else np.array([env.scene.bounds[0]-1.,env.raw[1]])
        values=[]
        for i in range(env.max_steps):
            if mode=='teacher':
                action=teacher.action()
            elif mode=='hover':
                action=np.zeros(3)
            else:
                v=target-env.raw[:2]
                action=np.r_[world_to_heading(v,env.raw[9])/max(.01,np.linalg.norm(v)),0.]
            _,_,done,trunc,info=env.step(action)
            values.append(sample(env,ordered))
            if done or trunc:
                break
        outcome=label(info,done,trunc)
        final=env.raw[:3].tolist()
        # The continuing value for hover is physically justified at a steady final state.
        if outcome=='timeout':
            assert mode=='hover' and np.max(np.ptp(np.asarray(values)[-60:],axis=0))<1e-5
        return dict(split='train',family=route['family'],id=route['id'],mode=mode,start=start,
                    outcome=outcome,steps=i+1,final=final,scores=returns(values,ordered.length.sum(),start,outcome))


def development_pair(job):
    from drone_nav.real_slam_evaluation import Full60Env
    from drone_nav.recovery96_env import RecoveryExpert
    from replay_reward import OrderedRoute
    ref, lead, recording_root, exact_root=job
    flight=json.loads((recording_root/(ref['episode_id']+'.json')).read_text())
    trace=flight['trace']
    cut=len(trace)-lead
    exact=np.load(exact_root/f"final-{ref['family']}.npz")['data']
    with Full60Env(slam_size=448,max_steps=3600) as env:
        env.reset_case(flight)
        env._camera=lambda:None
        ordered=OrderedRoute(ref['teacher'],env.raw[:2])
        expert=RecoveryExpert(env)
        previous=sample(env,ordered)
        filter_state=RouteReward(route_length_m=ordered.length.sum(), **state_fields(previous))
        states=[]
        for i in range(env.max_steps):
            if i==cut:
                assert np.max(np.abs(env.raw[:3]-exact[i-1,5:8])) < 1e-6
                start=[filter_state.projected_m, filter_state.offset_m, *previous[2:]]
            try:
                action=trace[i]['action'] if i<cut else expert.action()[0]
            except ValueError as error:
                return dict(split='development',family=ref['family'],lead_s=lead*DT,unavailable=str(error))
            _,_,done,trunc,info=env.step(action)
            if i>=cut:
                states.append(sample(env,ordered))
            else:
                row=sample(env,ordered)
                motion=np.linalg.norm(np.subtract(row[4:6],previous[4:6]))
                filter_state.step(**state_fields(row), dt=DT, travel_m=motion)
                previous=row
            if done or trunc:
                break
        outcome=label(info,done,trunc)
        xmin,xmax,ymin,ymax=env.scene.bounds
        tail=exact[cut:]
        gap=np.minimum.reduce([tail[:,5]-xmin,xmax-tail[:,5],tail[:,6]-ymin,ymax-tail[:,6]])-.06
        recorded=np.column_stack([tail[:,1:4],gap,tail[:,5:7]])
        return dict(split='development',family=ref['family'],lead_s=lead*DT,outcome=outcome,expert_steps=len(states),
                    exit=returns(recorded,ordered.length.sum(),start,'exit'),expert=returns(states,ordered.length.sum(),start,outcome))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--geometry',type=Path,required=True)
    p.add_argument('--recordings',type=Path,required=True)
    p.add_argument('--exact',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    routes=[r for r in json.loads(args.training.read_text())['routes']
            if r['scenario']=='baseline' and r['seed'] in (1840001,1840002,1840003,1840005)]
    refs=[r for r in json.loads(args.geometry.read_text())['cycle50']
          if r['scenario']=='baseline' and json.loads((args.exact/f"final-{r['family']}.json").read_text())['outcome']=='exit']
    assert len(routes)==4 and len(refs)==8
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        training=list(pool.map(training_pair, [(r,m) for r in routes for m in ('teacher','aim_at_obstacle','exit','hover')]))
        development=list(pool.map(development_pair,[(r,i,args.recordings,args.exact) for r in refs for i in (80,160)]))
    args.out.write_text(json.dumps(dict(contract=reward_v3.CONTRACT,
        reward_sha256=sha256(Path(reward_v3.__file__).read_bytes()).hexdigest(),training=training,
        development=development),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
