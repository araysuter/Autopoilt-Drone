"""Versioned, simulator-only launch adaptation for visually blocked full-course starts.

The privileged renderer runs at reset to define the scenario. Its occupancy and
the approved path are never passed to the policy. An adapted export is a derived
training artifact. Its review and review_provenance retain the original approval.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from drone_nav.catalog_collection import (
    CAMERA_PITCH_DEG, CAMERA_RENDER_SIZE, CatalogVelocityEnv, load_catalog, smooth_route,
)
from drone_nav.real_slam_evaluation import Full60Env
from drone_nav.recovery96_env import RecoveryEnv
from drone_nav.scenes import segment_clear

CONTRACT = 'simulator-visible-full-launch-setback-v1'
FULL_SCENARIOS = frozenset({'baseline', 'full-route-hardcase'})
CLEARANCE_M = .405  # Respect the existing 40 cm launch/connector clearance.
NEAR_DEPTH_M = 3.0
CENTRAL_THRESHOLD = .50
FRAME_THRESHOLD = .45
MIN_IMPROVEMENT = .015


def _camera_view(env, position, quaternion):
    p = env.p
    rot = np.asarray(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
    eye = position + rot @ [.06, 0., .025]
    pitch = np.deg2rad(CAMERA_PITCH_DEG)
    forward = rot @ [np.cos(pitch), 0., np.sin(pitch)]
    up = rot @ [-np.sin(pitch), 0., np.cos(pitch)]
    near, far = .03, 25.
    view = p.computeViewMatrix(eye, eye + forward, up)
    proj = p.computeProjectionMatrixFOV(90., 1., near, far)
    n = CAMERA_RENDER_SIZE
    _, _, _, depth, identifiers = p.getCameraImage(
        n, n, viewMatrix=view, projectionMatrix=proj, renderer=p.ER_TINY_RENDERER,
        flags=p.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX, physicsClientId=env.client)
    bodies = np.asarray(identifiers).reshape(n, n) & ((1 << 24) - 1)
    metric_depth = far * near / (far - (far - near) * np.asarray(depth).reshape(n, n))
    blocked = np.isin(bodies, env.obstacle_ids) & (metric_depth < NEAR_DEPTH_M)
    # Optical axis pitches down 20 degrees. Include the horizon and exclude the
    # lowest ground-only quarter. The side views measure visible alternatives.
    band = blocked[int(n * .10):int(n * .70)]
    return dict(central=float(band[:, n//4:3*n//4].mean()),
                full=float(blocked.mean()), left=float(band[:, :n//4].mean()),
                right=float(band[:, 3*n//4:].mean()))


def _blocked(view):
    return view['central'] >= CENTRAL_THRESHOLD or view['full'] >= FRAME_THRESHOLD


def _score(view):
    return .6 * view['central'] + .25 * view['full'] + .15 * min(view['left'], view['right'])


def _backward_distances(origin, heading, bounds, margin):
    direction = -np.array([np.cos(heading), np.sin(heading)])
    xmin, xmax, ymin, ymax = bounds
    room = []
    for x, dx, lo, hi in zip(origin, direction, (xmin, ymin), (xmax, ymax)):
        if dx > 1e-8:
            room.append((hi - margin - x) / dx)
        elif dx < -1e-8:
            room.append((lo + margin - x) / dx)
    maximum = min(2., min(room) - .001)
    if maximum < .15:
        return []
    distances = sorted(set(np.round(np.r_[np.arange(.25, maximum, .25), maximum], 5)))
    return [(float(d), origin + d * direction) for d in distances]


def choose_setback(env, clearance=CLEARANCE_M):
    """Inspect an already-reset actual simulator pose. Never advance physics."""
    original = env.raw[:3].copy()
    quat = env.raw[3:7].copy()
    yaw = float(env.raw[9])
    before = _camera_view(env, original, quat)
    result = dict(contract=CONTRACT, reason='clear view', old_start=original[:2].tolist(),
                  new_start=original[:2].tolist(), setback_m=0., before=before, after=before)
    if not _blocked(before):
        return result

    result['reason'] = 'no safe setback improved view'
    body = int(env.aviary.DRONE_IDS[0])
    client = env.client
    p = env.p
    old_body_xyz, old_body_quat = p.getBasePositionAndOrientation(body, physicsClientId=client)
    velocity, angular = p.getBaseVelocity(body, physicsClientId=client)
    try:
        for distance, xy in _backward_distances(original[:2], yaw, env.scene.bounds, clearance):
            if not segment_clear(xy, original[:2], env.scene, clearance):
                continue
            trial = np.r_[xy, original[2]]
            p.resetBasePositionAndOrientation(body, trial, quat, physicsClientId=client)
            p.performCollisionDetection(physicsClientId=client)
            if p.getContactPoints(bodyA=body, physicsClientId=client):
                continue
            after = _camera_view(env, trial, quat)
            improved = _score(before) - _score(after)
            if (improved >= MIN_IMPROVEMENT and _score(after) < _score(result['after'])
                    and after['central'] <= before['central'] + .005):
                result.update(reason='set back', new_start=xy.tolist(), setback_m=distance, after=after)
                # Use the shortest successful setback once there is usable view.
                if not _blocked(after):
                    break
    finally:
        p.resetBasePositionAndOrientation(body, old_body_xyz, old_body_quat, physicsClientId=client)
        p.resetBaseVelocity(body, velocity, angular, physicsClientId=client)
        p.performCollisionDetection(physicsClientId=client)
    return result


class SetbackFull60Env(Full60Env):
    """Opt-in development condition. Standard Full60Env remains the historical control."""
    def __init__(self, *, adaptive_launch=True, **kwargs):
        super().__init__(**kwargs)
        self.adaptive_launch = adaptive_launch
        self.launch_adjustment = None

    def reset_case(self, case):
        obs = super().reset_case(case)
        self.launch_adjustment = None
        if not self.adaptive_launch or case['scenario'] not in FULL_SCENARIOS:
            return obs
        adjustment = choose_setback(self)
        self.launch_adjustment = adjustment
        if adjustment['setback_m'] == 0:
            return obs
        RecoveryEnv._apply_initial_scenario(
            self, {'label': CONTRACT, 'position_world_xyz': [*adjustment['new_start'], self.raw[2]]})
        return self._observation()


def historical_route(route):
    """Use the exact source route before generating any suffix/non-full launch."""
    if 'launch_adjustment' not in route:
        return route
    change = route['launch_adjustment']
    if change['contract'] != CONTRACT or route['review']['points'] != route['approved_path'][1:]:
        raise ValueError('Derived approach disagrees with its original reviewed path')
    restored = dict(route, start=change['old_start'], approved_path=route['review']['points'])
    if 'position_world_xyz' in (restored.get('initialScenario') or {}):
        restored['initialScenario'] = dict(restored['initialScenario'], position_world_xyz=[
            *change['old_start'], restored['initialScenario']['position_world_xyz'][2]])
    del restored['launch_adjustment']
    return restored


def _derive(route, adjustment):
    if not adjustment or not adjustment['setback_m']:
        return route
    if route['scenario'] not in FULL_SCENARIOS or route['review']['points'] != route['approved_path']:
        raise ValueError('Only full approved source routes can receive an approach')
    if not np.allclose(adjustment['old_start'], route['approved_path'][0], atol=1e-6, rtol=0):
        raise ValueError('Connector must terminate at the reviewed launch point')
    start = adjustment['new_start']
    derived = dict(route, start=start, approved_path=[start, *route['approved_path']],
                   launch_adjustment=adjustment)
    initial = route.get('initialScenario') or {}
    if 'position_world_xyz' in initial:
        derived['initialScenario'] = dict(initial, position_world_xyz=[*start, initial['position_world_xyz'][2]])
    return derived


def _audit(route):
    details = {k: route[k] for k in ('id', 'family', 'scenario', 'split', 'seed')}
    if route['scenario'] not in FULL_SCENARIOS:
        return dict(**details, reason='preserve recovery or recorded repair launch')
    with CatalogVelocityEnv(slam_size=448) as env:
        env.reset_route(route)
        adjustment = choose_setback(env, max(CLEARANCE_M, route['radius']))
        derived = _derive(route, adjustment)
        if derived is not route:
            # The joined and smoothed route must still meet its original clearance.
            scene = replace(env.scene, start=tuple(derived['start']))
            smooth_route(derived, scene)
            env.reset_route(derived)
            assert np.allclose(env.raw[:2], adjustment['new_start'], atol=1e-7, rtol=0)
            observed = _camera_view(env, env.raw[:3], env.raw[3:7])
            if abs(_score(observed) - _score(adjustment['after'])) > .001:
                raise ValueError('Rendered launch did not reproduce the selected visibility')
            if historical_route(derived) != route:
                raise ValueError('Cannot reconstruct the exact source route')
        return {**details, **adjustment}


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(catalog, training, output, workers):
    source_hash, routes = load_catalog(catalog)
    training_input = json.loads(training.read_text())
    training_rows = training_input['routes']
    eligible = {r['id']: r for r in routes if r['split'] == 'train' and r['trainingEligible']}
    if len(training_rows) != len(eligible) or {r['id']:r for r in training_rows} != eligible:
        raise ValueError('Training input differs from train-eligible approved routes')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        receipts = list(pool.map(_audit, routes))
    by_id = {r['id']:r for r in receipts if r.get('setback_m', 0.) > 0}
    def derive(r):
        detail = by_id.get(r['id'])
        # Historical source coordinates are copied verbatim for lossless round trips.
        if detail:
            detail = dict(detail, old_start=r['start'])
        return _derive(r,detail)
    output.mkdir(exist_ok=True, parents=True)
    payloads = {
        'launch-audit.json':dict(contract=CONTRACT, source_sha256=source_hash, routes=receipts),
        'training-routes.json':dict(**{k:v for k,v in training_input.items() if k!='routes'},
            launch_contract=CONTRACT,parent_training_sha256=_hash(training),routes=[derive(r) for r in training_rows]),
        'evaluation-routes.json':dict(launch_contract=CONTRACT,source_sha256=source_hash,
            routes=[derive(r) for r in routes if r['split']!='train']),
    }
    for name, payload in payloads.items():
        destination = output/name
        temp = destination.with_suffix('.tmp')
        temp.write_text(json.dumps(payload, allow_nan=False))
        temp.replace(destination)
    print(json.dumps(dict(contract=CONTRACT, audited=len(routes), set_back=len(by_id),
                          training=len(training_rows), training_sha256=_hash(output/'training-routes.json'))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    build(args.catalog, args.training, args.output, args.workers)
