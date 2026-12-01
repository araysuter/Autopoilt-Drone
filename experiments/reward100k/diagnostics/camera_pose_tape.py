"""Record a teacher-view simulator tape. Physics targets are for offline scoring only."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from drone_nav.catalog_collection import CatalogTeacher, CatalogVelocityEnv, PolicyInertialState, smooth_route
from drone_nav.simulator_gps import gps_features


def capture(routes, seed, output, max_steps):
    matches = [r for r in routes if r['seed'] == seed and r['split'] == 'train'
               and r['trainingEligible'] and r['scenario'] == 'baseline']
    if len(matches) != 1:
        raise ValueError('Expected exactly one eligible training baseline')
    route = matches[0]
    rows = []
    outcome = 'probe_cutoff'
    final = output / f'{seed}.zip'
    partial = output / f'{seed}.partial'
    if final.exists():
        raise FileExistsError(final)
    with CatalogVelocityEnv(slam_size=448, max_steps=max_steps + 1) as env, zipfile.ZipFile(partial, 'w') as archive:
        obs = env.reset_route(route)
        sensors = PolicyInertialState(env)
        teacher = CatalogTeacher(env, smooth_route(route, env.scene))
        for i in range(max_steps + 1):
            archive.writestr(f'{i:05d}.jpg', env.slam_frame_jpeg)
            simulated = gps_features(env.raw[:3], env.raw[9], env.raw[10:13], env.goal)
            rows.append({'stamp': float(obs['timestamp']), 'inertial': sensors.update(obs).tolist(),
                         'truth_gps': simulated.tolist(), 'true_yaw': float(env.raw[9])})
            if i == max_steps:
                break
            obs, _, done, cut, info = env.step(teacher.action())
            if done or cut:
                outcome = 'hold' if info['success'] else 'terminal'
                break
        metadata = dict(seed=seed, family=route['family'], split='train',
                        mission=sensors.mission_target.tolist(), control_hz=20,
                        driving='privileged catalog teacher', outcome=outcome, observations=rows)
        archive.writestr('metadata.json', json.dumps(metadata))
    partial.rename(final)
    print(final.name, len(rows), hashlib.sha256(final.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--seeds', nargs='+', required=True, type=int)
    p.add_argument('--steps', default=800, type=int)
    args = p.parse_args()
    if args.steps <= 0:
        p.error('steps must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = json.loads(args.routes.read_text())['routes']
    for route_seed in args.seeds:
        capture(catalog, route_seed, args.output, args.steps)
