"""Build and physically qualify train-only launch pairs for exit-cost PPO sensitivity.

These cases intentionally oversample imminent failures. They do not change the
approved catalog and do not estimate ordinary full-course success rates.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from math import atan2, cos, sin
from pathlib import Path

import numpy as np
from drone_nav.catalog_collection import CatalogVelocityEnv, CatalogTeacher, launch_conditions, reviewed_geometry, smooth_route
from drone_nav.scenes import segment_clear


CONTRACT = 'train-terminal-sensitivity-v1'
SIDES = (('west', (-1., 0.)), ('east', (1., 0.)), ('south', (0., -1.)), ('north', (0., 1.)))


def make_route(base, label, start, heading, speed, path):
    heading = atan2(sin(heading), cos(heading))
    velocity = speed * np.array([cos(heading), sin(heading)])
    # The derived path is machine-created. Keep its human-reviewed parent path
    # verifiable without attaching the human approval to the new connector.
    replaced_fields = {'approved_path', 'teacher', 'review', 'review_provenance',
                       'episodeSha256', 'episodeId', 'frames'}
    route = {key: value for key, value in base.items() if key not in replaced_fields}
    route.update(id=f"terminal-{base['seed']}-{label}", scenario='terminal-smoke', cohort=CONTRACT,
                 teacherKind='diagnostic geometrical connector and approved suffix', start=start.tolist(),
                 initialScenario=dict(label=label, position_world_xyz=[*start, 1.], velocity_world_xyz=[*velocity, 0.],
                                      angular_velocity_world_xyz=[0., 0., 0.], yaw=float(heading)),
                 approved_path=np.asarray(path).tolist(), source_route=dict(id=base['id'], review_revision=base['review']['revision']))
    launch_conditions(route)
    smooth_route(route, reviewed_geometry(route))
    return route


def boundary(base, side, axis, offset):
    scene = reviewed_geometry(base)
    normal = np.array(axis)
    xmin, xmax, ymin, ymax = scene.bounds
    if side in ('west', 'east'):
        start = np.array([xmin+.51 if side=='west' else xmax-.51, (base['start'] if side=='west' else base['goal'])[1]+offset*2.7])
    else:
        start = np.array([3.2 if offset < 0 else 10.8, ymin+.51 if side=='south' else ymax-.51])
    path = np.asarray(base['approved_path'])
    # Connect to a visible suffix vertex, minimizing total distance. Search
    # nearby free along-edge origins when a chosen map's wall meets the edge.
    tangential = np.array([-normal[1], normal[0]])
    segments = np.linalg.norm(np.diff(path, axis=0), axis=1)
    suffix_lengths = np.r_[segments[::-1].cumsum()[::-1], 0.]
    for slide in (0., -.6, .6, -1.2, 1.2, -2., 2., -3., 3.):
        point = start + tangential * slide
        order = np.argsort(np.linalg.norm(path-point,axis=1)+suffix_lengths)
        for i in order:
            if segment_clear(point, path[i], scene, base['radius']) and np.linalg.norm(path[i]-point)>.12:
                return make_route(base,side,point,atan2(normal[1],normal[0]) + offset*.08, .26, [point,*path[i:]])
    raise ValueError(f'No cleared connector to approved route: {base["id"]} {side}')


def approaching_obstacle(base):
    scene = reviewed_geometry(base)
    path = np.asarray(base['approved_path'])
    choices = []
    for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
        for f in np.linspace(.05,.95,19):
            point = a + f*(b-a)
            for obj in scene.obstacles:
                if obj.kind != 'box':
                    continue
                center = np.array([obj.x, obj.y])
                widths = np.array([obj.half_x, obj.half_y])
                closest = np.clip(point, center-widths, center+widths)
                gap = np.linalg.norm(closest-point)
                if .60 <= gap <= 1.45 and np.linalg.norm(point-path[-1])>3.:
                    choices.append((abs(gap-.76), i, f, point, closest))
    if not choices:
        raise ValueError('No appropriate box approach on '+base['id'])
    _, i, _, start, closest = min(choices, key=lambda item: item[:3])
    v = closest-start
    return make_route(base,'obstacle',start,atan2(v[1],v[0]),.22,[start,*path[i+1:]])


def build(routes):
    if any(r['split']!='train' or not r['trainingEligible'] for r in routes):
        raise ValueError('Explicitly training-only source manifest required')
    baseline = {}
    for route in routes:
        if route['scenario'] != 'baseline':
            continue
        if (route['seed'] in baseline or route['review']['status'] != 'approved'
                or route['approved_path'] != route['review']['points']):
            raise ValueError('Expected unique, reviewed full training launches')
        baseline[route['seed']] = route
    cases=[]
    for repetition in range(2):
        for j,(name, normal) in enumerate(SIDES):
            cases.append(boundary(baseline[1840000 + j + 20*repetition],name,normal,1 if repetition else -1))
    cases.extend(approaching_obstacle(baseline[seed]) for seed in (1840002,1840003,1840022,1840023))
    return cases


def check_one(route):
    from drone_nav.recovery96_env import RecoveryEnv

    class ProbeEnv(CatalogVelocityEnv):
        step = RecoveryEnv.step
        _goal_capture = RecoveryEnv._goal_capture

    results = {}
    launches = []
    for mode in ('straight','expert'):
        with ProbeEnv(slam_size=448,max_steps=2400) as env:
            env.reset_route(route)
            env._goal_hold_steps = 0
            drone = int(env.aviary.DRONE_IDS[0])
            env.p.performCollisionDetection(physicsClientId=env.client)
            if env.p.getContactPoints(bodyA=drone,physicsClientId=env.client):
                raise ValueError('Origin in contact '+route['id'])
            pos,vel,angular,yaw=launch_conditions(route)
            np.testing.assert_allclose(np.r_[env.raw[:3], env.raw[10:16], env.raw[9]], np.r_[pos,vel,angular,yaw], atol=1e-7,rtol=0)
            launches.append(env.raw.copy())
            # The two controls use only orientation, geometry and state. Keep the
            # real launch frame and skip the unused renders during physics replay.
            env._camera = lambda: None
            expert=CatalogTeacher(env,smooth_route(route,env.scene))
            for step in range(env.max_steps):
                _,_,done,cut,info=env.step(expert.action() if mode=='expert' else np.array([1.,0.,0.]))
                if done or cut:
                    break
            flags = [('collision', info['collision']), ('exit', info['out_of_bounds']),
                     ('success', info['success']), ('timeout', cut)]
            status = next(name for name, occurred in flags if occurred)
            results[mode]=dict(outcome=status, steps=step+1, seconds=info['simulation_time'],end=env.raw[:3].tolist())
    np.testing.assert_array_equal(launches[0], launches[1])
    return dict(case_id=route['id'],label=route['initialScenario']['label'],parent=route['source_route']['id'],**results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', default=2, type=int)
    args = parser.parse_args()
    if args.routes.resolve() == args.out.resolve():
        raise ValueError('The diagnostic output must be separate from the source routes')
    raw = args.routes.read_bytes()
    cases = build(json.loads(raw)['routes'])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        probes=list(pool.map(check_one,cases))
    payload=dict(contract=CONTRACT,diagnostic_only=True,source_sha256=hashlib.sha256(raw).hexdigest(),routes=cases,qualification=probes)
    for r in probes:
        print(r['case_id'],r['straight']['outcome'],r['straight']['steps'],r['expert']['outcome'],r['expert']['steps'])
    if any(r['expert']['outcome']!='success' or r['straight']['outcome']!=('collision' if r['label']=='obstacle' else 'exit') for r in probes):
        raise ValueError('A matched branch failed physical qualification')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    dest = args.out.with_suffix('.partial')
    dest.write_text(json.dumps(payload, allow_nan=False))
    dest.replace(args.out)


if __name__=='__main__':
    main()
