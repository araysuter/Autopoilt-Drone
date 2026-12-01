"""Verify adapted and historical simulation launches on the actual evaluation entry point."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from launch_setback import SetbackFull60Env, _blocked, _camera_view, _derive
from drone_nav.catalog_collection import CatalogTeacher, CatalogVelocityEnv, smooth_route
from drone_nav.recovery96_env import RecoveryEnv
from route_teacher import ProgressAwareTeacher


def verify(args):
    route, output = args
    case = {k: route[k] for k in ('seed', 'family', 'scenario')}
    with SetbackFull60Env(adaptive_launch=False, slam_size=448) as historical:
        original = historical.reset_case(case)
        initial_raw = historical.raw.copy()
        initial_obs = np.array(original['frame'])
        initial_goal = np.array(historical.goal)
    with SetbackFull60Env(adaptive_launch=True, slam_size=448) as adapted:
        obs = adapted.reset_case(case)
        change = adapted.launch_adjustment
        assert obs['timestamp'] == obs['frame_timestamp'] == 0.0
        np.testing.assert_array_equal(adapted.goal, initial_goal)
        if not change or not change['setback_m']:
            np.testing.assert_array_equal(initial_obs, obs['frame'])
            np.testing.assert_array_equal(initial_raw, adapted.raw)
        else:
            np.testing.assert_allclose(initial_raw[2:], adapted.raw[2:], atol=1e-8, rtol=0)
            np.testing.assert_allclose(change['new_start'], adapted.raw[:2], atol=1e-8, rtol=0)
            current = _camera_view(adapted, adapted.raw[:3], adapted.raw[3:7])
            assert current == change['after']
            if route['family'] in ('offset_corridor','double_chicane','central_islands'):
                image = np.concatenate((initial_obs, obs['frame']), axis=1)
                Image.fromarray(image).save(output / (route['family'] + '-before-after.png'))
        return dict(case=case, change=change)


class TeacherProbeEnv(CatalogVelocityEnv):
    step = RecoveryEnv.step
    _goal_capture = RecoveryEnv._goal_capture


def verify_teacher(job):
    route, teacher_class = job
    with TeacherProbeEnv(slam_size=448, max_steps=3600) as env:
        env.reset_route(route)
        env._goal_hold_steps = 0
        teacher = teacher_class(env, smooth_route(route, env.scene))
        # The privileged geometric teacher does not consume RGB. Preserve the
        # physics and terminal task while avoiding unused per-step image renders.
        env._camera = lambda: None
        for _ in range(env.max_steps):
            _, _, done, truncated, info = env.step(teacher.action())
            if done or truncated:
                break
        outcome = next(label for label, present in (
            ('collision', info['collision']), ('exit', info['out_of_bounds']),
            ('hold', info['success']), ('timeout', truncated)) if present)
    return dict(route=route['id'], split=route['split'], family=route['family'],
                outcome=outcome, duration_s=info['simulation_time'], assisted_steps=getattr(teacher, 'assisted_steps', 0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--teacher-audit', type=Path, help='Fly every adjusted approved route with the geometric teacher')
    parser.add_argument('--teacher-version', choices=('historical','v3'), default='v3')
    args = parser.parse_args()
    if args.teacher_audit:
        catalog = json.loads(args.catalog.read_text())['routes']
        receipts = {r['id']:r for r in json.loads(args.teacher_audit.read_text())['routes'] if r.get('setback_m')}
        changed = [_derive(r, receipts[r['id']]) for r in catalog if r['id'] in receipts]
        with ProcessPoolExecutor(max_workers=2) as pool:
            teacher_class = ProgressAwareTeacher if args.teacher_version=='v3' else CatalogTeacher
            rows = list(pool.map(verify_teacher, ((r,teacher_class) for r in changed)))
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out/f'setback-{args.teacher_version}-teacher-flights.json').write_text(json.dumps(rows, indent=2))
        print(json.dumps(dict(tested=len(rows), holds=sum(r['outcome']=='hold' for r in rows))))
        raise SystemExit(0)
    selected = [r for r in json.loads(args.catalog.read_text())['routes']
                if r['split']=='development' and r['scenario']=='baseline']
    assert len(selected)==20
    selected += [dict(selected[0], scenario=s) for s in ('near-goal-overshoot','cross-track-late-correction')]
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(verify, [(r, args.out) for r in selected]))
    (args.out/'paired-development-launches.json').write_text(json.dumps(results, indent=2))
    changed = [r['change'] for r in results if r['change'] and r['change']['setback_m']>0]
    print(json.dumps(dict(conditions=len(results), changed=len(changed),
                          cleared=sum(not _blocked(c['after']) for c in changed))))
