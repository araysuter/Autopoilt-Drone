"""Run a bounded selection of registered simulator flights with joint epoch-zero weights."""
import argparse
from collections import Counter
from functools import partial
import fcntl
import json
import os
from pathlib import Path

import torch

from . import dense_stella, simulator_goal_history, simulator_goal_velocity, simulator_gps
from .attitude_collection import atomic_json, file_hash
from .catalog_collection import camera_metadata, load_catalog, reviewed_geometry
from .catalog_replay import LOSS_RECOVERY_CONFIG
from .real_slam_evaluation import REGISTRATION, SCENARIOS, _check_completed_row, _scheduled_flights, full60_worker_count
from .real_slam_model import PARENT_SHA256, RealSlamPolicy, load_warmstart
from .real_slam_training import SOURCE_FILES
from .recovery96_evaluation import OUTCOME_POINTS, evaluation_plan
from .velocity_training import strict_mps


def select_cases(routes, max_routes, route_ids, scenarios):
    plan = evaluation_plan('full')
    by_layout = {(r['seed'], r['family']): r for r in routes if r['split'] == 'development'}
    if len(by_layout) != 20 or set(by_layout) != {(c['seed'], c['family']) for c in plan}:
        raise ValueError('Development routes differ from registered Full60 layouts')
    layouts = [by_layout[c['seed'], c['family']] for c in plan if c['scenario'] == 'baseline']
    if route_ids:
        known = {r['id']: r for r in layouts}
        if len(set(route_ids)) != len(route_ids) or len(route_ids) > max_routes or set(route_ids) - known.keys():
            raise ValueError('Select distinct reviewed development routes within --max-routes')
        chosen = [known[rid] for rid in route_ids]
    else:
        chosen = [layouts[i * len(layouts) // max_routes] for i in range(max_routes)]
    result = []
    for route in chosen:
        reviewed_geometry(route)
        result.extend((route['id'], c) for c in plan if c['seed'] == route['seed'] and c['family'] == route['family']
                      and c['scenario'] in scenarios)
    return result


def check_trace(flight, route_id, case, receipt_sha):
    _check_completed_row(flight, case)
    if (flight.get('receipt_sha256') != receipt_sha or flight.get('route_id') != route_id
            or flight.get('epoch') != 0):
        raise ValueError('Saved preflight trace has different provenance')


def summarize(flight, path):
    return dict(route_id=flight['route_id'], episode_id=flight['episode_id'], scenario=flight['scenario'],
                status=flight['status'], duration_s=flight['trace'][-1]['post_action_privileged_diagnostic']['timestamp'],
                controls=len(flight['trace']), sha256=file_hash(path))


def complete_report(out, routes, receipt_sha):
    full = select_cases(routes, 20, None, SCENARIOS)
    if any(not (out / (case['episode_id'] + '.json')).exists() for _, case in full):
        return
    outcomes = []
    for rid, case in full:
        path = out / (case['episode_id'] + '.json')
        flight = json.loads(path.read_bytes())
        check_trace(flight, rid, case, receipt_sha)
        outcomes.append(summarize(flight, path))
    indices = {s: sum(OUTCOME_POINTS[r['status']] for r in outcomes if r['scenario'] == s) / 20
               for s in SCENARIOS}
    score = .7 * indices['baseline'] + .15 * indices[SCENARIOS[1]] + .15 * indices[SCENARIOS[2]]
    atomic_json(out / 'warmstart-full60.json', dict(stage='warm start', epoch=0, optimizer_steps=0,
                registration=REGISTRATION, split='development', simulator_only=True, partial=False, complete=True,
                receipt_sha256=receipt_sha, flights=outcomes, measured_flights=60, unique_layouts=20,
                counts=dict(Counter(r['status'] for r in outcomes)), outcome_points=OUTCOME_POINTS,
                scenario_indices=indices, score=score, score_percent=100 * score))


@torch.inference_mode()
def run(args):
    strict_mps()
    config = json.loads(args.config.read_bytes())
    if (any(config.get(k) is not True for k in ('dense_stella', 'goal_history', 'goal_velocity'))
            or config.get('map_size', 96) != 96 or config['parent_sha256'] != PARENT_SHA256):
        raise ValueError('Expected joint map96 warm start with pinned Recovery96 parent')
    paths = {k: Path(config['inputs'][k]) for k in ('data', 'catalog', 'parent', 'bridge', 'vocabulary')}
    catalog_hash, routes = load_catalog(paths['catalog'])
    manifest_path = paths['data'] / 'train' / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    camera = manifest['camera']
    engines = {k + '_sha256': file_hash(paths[k]) for k in ('bridge', 'vocabulary')}
    if (manifest['catalog_sha256'] != catalog_hash or manifest['stella'] != engines
            or manifest['mapper_config'] != LOSS_RECOVERY_CONFIG or camera != camera_metadata(camera['width'])):
        raise ValueError('Historical camera, engine or route provenance differs')
    cases = select_cases(routes, args.max_routes, args.route_id, args.scenario or SCENARIOS)
    if file_hash(paths['parent']) != PARENT_SHA256:
        raise ValueError('Recovery96 checkpoint digest differs')
    model = RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True, goal_history=True, dense_maps=True)
    parent = torch.load(paths['parent'], map_location='cpu', weights_only=False)
    load_warmstart(model, parent)
    del parent
    model.to('mps').eval()
    factory = partial(dense_stella.make_profile_slam, bridge=paths['bridge'], vocabulary=paths['vocabulary'],
                      mapper_config=dense_stella.DENSE_CONFIG)
    out = args.output.resolve()
    if out.is_relative_to(Path('/Volumes')):
        raise ValueError('Preflight output must be private local storage')
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    identity = dict(schema='joint-warmstart-simulator-preflight-v1', stage='warm start', epoch=0, partial=True,
                    split='development', simulator_only=True, teacher_used=False, optimizer_steps=0,
                    device='mps', parent_sha256=PARENT_SHA256, registration=REGISTRATION, model=model.metadata(),
                    catalog_sha256=catalog_hash, train_manifest_sha256=file_hash(manifest_path),
                    mapper_config=dense_stella.DENSE_CONFIG, engine_identity=engines, camera=camera,
                    goal_sensor=simulator_gps.identity(), goal_velocity_sensor=simulator_goal_velocity.identity(),
                    goal_history_sensor=simulator_goal_history.identity(),
                    source_sha256={n: file_hash(Path(__file__).with_name(n)) for n in
                                   (*SOURCE_FILES, 'hold_collection.py', 'dense_stella.py', 'simulator_gps.py',
                                    'simulator_goal_velocity.py', 'simulator_goal_history.py', 'stella_anchor_pilot.py',
                                    Path(__file__).name)})
    with (out / 'preflight.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = out / 'receipt.json'
        if receipt.exists():
            if json.loads(receipt.read_bytes()) != identity:
                raise ValueError('Use a separate output directory for different preflight inputs')
        elif any(p != Path(lock.name) for p in out.iterdir()):
            raise ValueError('Use a dedicated preflight output directory')
        atomic_json(receipt, identity)
        receipt_sha = file_hash(receipt)
        planned = {case['episode_id']: (rid, case) for rid, case in cases}
        rows = {}
        for rid, case in cases:
            path = out / (case['episode_id'] + '.json')
            if path.exists():
                flight = json.loads(path.read_bytes())
                check_trace(flight, rid, case, receipt_sha)
                rows[case['episode_id']] = summarize(flight, path)
        pending = [case for _, case in cases if case['episode_id'] not in rows]
        def fallback(exc):
            print(f'Full60 worker fallback: {exc}', flush=True)
        flights = _scheduled_flights(model, pending, rows, full60_worker_count(), factory,
                                     camera['width'], lambda: None, fallback)
        try:
            for flight in flights:
                key = flight['episode_id']
                rid, case = planned[key]
                if key in rows:
                    raise ValueError('Duplicate flight returned by Full60 scheduler')
                path = out / (key + '.json')
                flight.update(route_id=rid, epoch=0, partial=True, receipt_sha256=receipt_sha)
                check_trace(flight, rid, case, receipt_sha)
                atomic_json(path, flight)
                rows[key] = summarize(flight, path)
                print(json.dumps(rows[key]), flush=True)
        finally:
            flights.close()
        outcomes = [rows[k] for k in planned]
        report = dict(stage='warm start', epoch=0, partial=True, registration=REGISTRATION, split='development',
                      receipt_sha256=file_hash(receipt), measured_flights=len(outcomes), registered_flights=60,
                      unique_layouts=len({rid for rid, _ in cases}), counts=dict(Counter(r['status'] for r in outcomes)),
                      flights=outcomes)
        atomic_json(out / 'last-selection.json', report)
        complete_report(out, routes, receipt_sha)
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-routes', type=int, choices=range(1, 21), default=3)
    parser.add_argument('--route-id', action='append')
    parser.add_argument('--scenario', action='append', choices=SCENARIOS)
    args = parser.parse_args(argv)
    os.umask(0o077)
    run(args)


if __name__ == '__main__':
    main()
