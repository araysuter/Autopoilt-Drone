"""Simulator positive control using an additional, explicitly modeled planar range sensor.

The controller receives a current 360-degree scan, relative goal and horizontal
velocity, all in heading coordinates. It constructs a transient local cost map
from that scan. The optional active forward-depth variant retains only recent
observed returns. Neither sensor controller receives the simulator's mesh, approved path or layout
bounds. This is a separate sensor contract from the monocular RGB/Stella actor.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


CONTRACT = 'sim-planar-lidar360-range8m-goal-body-local-planner-v1'
DEPTH_CONTRACT = 'sim-forward-depth160-90fov-range8m-goal-body-local-planner-v1'
ACTIVE_DEPTH_CONTRACT = 'sim-forward-depth160-active-scan-local-memory-v1'
RESIDUAL_CONTRACT = 'sim-range-prior-bounded-normalized-residual-v1'
RANGE = 8.
ANGLES = np.deg2rad(np.arange(360))
DIRECTIONS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], axis=-1)
RESOLUTION = .20
HALF = int(RANGE / RESOLUTION)
SIZE = 2 * HALF + 1
ORIGIN = HALF * SIZE + HALF


def local_edges():
    cells = np.arange(SIZE ** 2).reshape(SIZE, SIZE)
    starts, ends, distances = [], [], []
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a, b = np.roll(cells, shift=(-dr, -dc), axis=(0, 1)), cells
        rows = slice(0, SIZE - dr)
        cols = slice(max(0, -dc), SIZE - max(0, dc))
        src, dst = b[rows, cols].ravel(), a[rows, cols].ravel()
        starts.extend((src, dst))
        ends.extend((dst, src))
        distances.extend((np.full(src.shape, RESOLUTION * np.hypot(dr, dc)),) * 2)
    return tuple(np.concatenate(v) for v in (starts, ends, distances))


EDGES = local_edges()
GRID = (np.stack(np.indices((SIZE, SIZE)), axis=-1) - HALF) * RESOLUTION
RADIAL = np.linalg.norm(GRID, axis=-1)
BEARING = (np.rint(np.rad2deg(np.arctan2(GRID[..., 1], GRID[..., 0]))).astype(int) % len(ANGLES))


def observed_waypoint(ranges, goal):
    ranges = np.asarray(ranges, dtype=float)
    if ranges.shape != (len(ANGLES),) or not np.isfinite(ranges).all() or ranges.min() < 0 or ranges.max() > RANGE + 1e-8:
        raise ValueError('Expected 360 finite planar ranges in metres')
    hit = ranges < RANGE - 1e-5
    occupied = np.zeros((SIZE, SIZE), dtype=bool)
    cells = np.rint(DIRECTIONS[hit] * ranges[hit, None] / RESOLUTION).astype(int) + HALF
    occupied[cells[:, 0], cells[:, 1]] = True
    clearance = distance_transform_edt(~occupied) * RESOLUTION if occupied.any() else np.full_like(RADIAL, RANGE)
    # Unknown space past the observed surface remains traversable at greater cost.
    # The near-term command comes from the route immediately surrounding this scan.
    cost = 1 + 2 * np.exp(-np.maximum(clearance - .40, 0) / .25)
    cost += .65 * (RADIAL > ranges[BEARING] + .15)
    margin = min(.40, max(.15, clearance[HALF, HALF] - .04))
    cost[clearance < margin] = np.inf
    return waypoint_from_cost(cost, goal)


def waypoint_from_cost(cost, goal):
    """First four grid steps on the minimum-cost local path toward the goal."""
    src, dst, dist = EDGES
    weights = .5 * (cost.ravel()[src] + cost.ravel()[dst]) * dist
    allowed = np.isfinite(weights)
    graph = csr_matrix((weights[allowed], (src[allowed], dst[allowed])), shape=(SIZE**2, SIZE**2))
    travel, predecessor = dijkstra(graph, indices=ORIGIN, return_predecessors=True)
    local_goal = goal * min(1., (RANGE - .3) / max(np.linalg.norm(goal), 1e-8))
    remaining = np.linalg.norm(GRID - local_goal, axis=-1).ravel()
    end = int(np.argmin(travel + 2.8 * remaining))
    if end == ORIGIN:
        return np.zeros(2)
    path = []
    while end != ORIGIN:
        path.append(end)
        end = predecessor[end]
    return GRID.reshape(-1, 2)[path[-min(4, len(path))]]


class RangeController:
    def action(self, ranges, relative_goal, velocity):
        """Return a normalized body-forward, body-left, yaw-rate command."""
        from drone_nav.velocity_control import normalized_velocity_action
        goal = np.asarray(relative_goal, dtype=float)
        velocity = np.asarray(velocity, dtype=float)
        if goal.shape != (2,) or velocity.shape != (2,) or not np.isfinite(np.r_[goal, velocity]).all():
            raise ValueError('Expected finite heading-frame goal and velocity pairs')
        waypoint = observed_waypoint(ranges, goal)
        if np.linalg.norm(goal) < .5 and np.min(ranges) > np.linalg.norm(goal) + .15:
            waypoint = goal
        command = 1.35 * waypoint - .48 * velocity
        command *= min(1., .55 / max(np.linalg.norm(command), 1e-7))
        # A full-surround range instrument can translate sideways with fixed yaw.
        return normalized_velocity_action([*command, 0.])


def planar_scan(env):
    """Ideal, level, finite-range ray returns. Body IDs are used only inside the renderer."""
    yaw = env.raw[9]
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    direction = np.column_stack((DIRECTIONS @ rot.T, np.zeros(len(ANGLES))))
    start = env.raw[:3] + direction * .08
    end = env.raw[:3] + direction * RANGE
    hits = env.p.rayTestBatch(start.tolist(), end.tolist(), numThreads=1, physicsClientId=env.client)
    return np.array([.08 + (RANGE - .08) * h[2] if h[0] >= 0 else RANGE for h in hits])


def camera_depth_scan(env):
    """Sample horizontal first returns in the existing forward camera's optical cone.

    A synthetic metric depth channel is an additional sensor. RGB color and
    segmentation IDs are never consulted. Unknown bearings provide no hits.
    """
    from drone_nav.catalog_collection import CAMERA_PITCH_DEG
    p, size = env.p, 160
    rot = np.array(p.getMatrixFromQuaternion(env.raw[3:7])).reshape(3, 3)
    pitch = np.deg2rad(CAMERA_PITCH_DEG)
    eye = env.raw[:3] + rot @ np.array([.06, 0., .025])
    forward = rot @ np.array([np.cos(pitch), 0., np.sin(pitch)])
    up = rot @ np.array([-np.sin(pitch), 0., np.cos(pitch)])
    right = np.cross(forward, up)
    view = p.computeViewMatrix(eye, eye + forward, up)
    near, far = .03, 25.
    projection = p.computeProjectionMatrixFOV(90., 1., near, far)
    image = p.getCameraImage(size, size, viewMatrix=view, projectionMatrix=projection,
                             renderer=p.ER_TINY_RENDERER, physicsClientId=env.client)
    z = np.asarray(image[3]).reshape(size, size)
    yaw = env.raw[9]
    ca, sa = np.cos(yaw), np.sin(yaw)
    directions = np.column_stack((DIRECTIONS @ np.array([[ca, sa], [-sa, ca]]), np.zeros(len(ANGLES))))
    along = directions @ forward
    positive = along > .001
    denom = np.where(positive, along, 1.)
    col = np.floor(size*.5*(1. + directions @ right / denom)).astype(int)
    row = np.floor(size*.5*(1. - directions @ up / denom)).astype(int)
    seen = positive & (col >= 0) & (col < size) & (row >= 0) & (row < size)
    depth = z[row[seen], col[seen]]
    d = near*far / (far-(far-near)*depth) / along[seen]
    endpoints = (eye[:2]-env.raw[:2]) + directions[seen,:2]*d[:, None]
    bearings = (np.rint(np.rad2deg(np.arctan2(endpoints[:,1],endpoints[:,0])-yaw)).astype(int) % len(ANGLES))
    ranges = np.full(len(ANGLES), RANGE)
    np.minimum.at(ranges, bearings, np.linalg.norm(endpoints, axis=1))
    return ranges


class RecentDepth:
    """Short-lived local list of observed returns, registered by simulator GPS and heading."""
    def __init__(self):
        self.scans = deque(maxlen=90)  # eighteen seconds at the 5 Hz scan rate
        self.previous_yaw = None
        self.scan_complete = False
        self.turn = 0.

    def update(self, env, observed, goal):
        yaw = env.raw[9]
        if self.previous_yaw is not None:
            self.turn += np.arctan2(np.sin(yaw-self.previous_yaw), np.cos(yaw-self.previous_yaw))
        self.previous_yaw = yaw
        c, s = np.cos(yaw), np.sin(yaw)
        rotate = np.array([[c, s],[-s, c]])
        # Store points relative to the mission goal. Only measured surfaces enter memory.
        valid = observed < RANGE - .01
        self.scans.append((DIRECTIONS[valid] * observed[valid, None] - goal) @ rotate)
        points = np.concatenate(self.scans) @ rotate.T + goal
        azimuth = np.rint(np.rad2deg(np.arctan2(points[:,1], points[:,0]))).astype(int) % len(ANGLES)
        ranges = np.full(len(ANGLES), RANGE)
        np.minimum.at(ranges, azimuth, np.linalg.norm(points, axis=1))
        return ranges


class RangeActionPrior:
    """Per-flight adapter. Instantiate once at reset for each individual simulator."""
    def __init__(self, mode='lidar', *, depth_scan=camera_depth_scan):
        if mode not in ('lidar', 'depth', 'active-depth', 'blind'):
            raise ValueError('Select a supported range observation condition')
        self.depth_scan = depth_scan
        self.mode = mode
        self.history = RecentDepth() if mode == 'active-depth' else None
        self.controller = RangeController()
        self.last_step = None
        self.last_command = None

    def command(self, env):
        from drone_nav.simulator_gps import gps_features
        from drone_nav.velocity_control import world_to_heading
        if self.last_step is None or env.steps < self.last_step or env.steps - self.last_step >= 4:
            goal = gps_features(env.raw[:3], env.raw[9], env.raw[10:13], env.goal)[:2]
            if self.mode == 'lidar':
                ranges = planar_scan(env)
            elif self.mode in ('depth', 'active-depth'):
                ranges = self.depth_scan(env)
            else:
                ranges = np.full(len(ANGLES), RANGE)
            if self.history is not None:
                ranges = self.history.update(env, ranges, goal)
            self.last_command = self.controller.action(ranges, goal, world_to_heading(env.raw[10:12], env.raw[9]))
            if self.history is not None:
                # Acquire the launch surroundings before translating. During travel,
                # aim the forward depth sensor toward the local commanded motion.
                if self.history.turn < 2*np.pi - .35 and not self.history.scan_complete:
                    self.last_command = np.array([0., 0., .9], dtype=np.float32)
                else:
                    self.history.scan_complete = True
                    speed = np.linalg.norm(self.last_command[:2])
                    self.last_command[2] = np.clip(np.arctan2(self.last_command[1], self.last_command[0]), -1., 1.) if speed > .4 else 0.
            self.last_step = env.steps
        return self.last_command.copy()


def blend_residual(prior, residual, scale):
    """Combine normalized controls; preserves the exact baseline at zero residual."""
    if not 0. <= scale <= 1.:
        raise ValueError('Normalized residual magnitude must lie in [0, 1]')
    a, b = np.asarray(prior), np.asarray(residual)
    if a.shape != b.shape or a.shape[-1:] != (3,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Expected equal-shaped finite normalized controls ending in three channels')
    return np.clip(a + scale * np.clip(b, -1., 1.), -1., 1.).astype(np.float32)


def run(env, route, mode):
    if route.get('split') == 'train':
        env.reset_route(route)
    else:
        env.reset_case(route)
    env._goal_hold_steps = 0
    # Both sensor modes perform their own acquisition after reset.
    env._camera = lambda: None
    prior = RangeActionPrior(mode)
    track = []
    for i in range(env.max_steps):
        action = prior.command(env)
        if i % 4 == 0:
            track.append([*env.raw[:2].tolist(), *action.tolist()])
        _, _, done, cut, info = env.step(action)
        if done or cut:
            break
    outcome = next(k for k, v in [('collision',info['collision']),('exit',info['out_of_bounds']),('hold',info['success']),('timeout',cut)] if v)
    return dict(family=route['family'], seed=route['seed'], route=route.get('id',route.get('episode_id')), scenario=route['scenario'],
                split=route.get('split','development'), sensor=mode, outcome=outcome, seconds=info['simulation_time'], goal_error_m=info['distance'],
                max_x_m=max(v[0] for v in track), first_forward_left_cmd=track[0][2:4], positions_and_commands_5hz=track)


def main():
    from drone_nav.catalog_collection import CatalogVelocityEnv
    from drone_nav.recovery96_env import RecoveryEnv
    class RangeProbeEnv(CatalogVelocityEnv):
        step = RecoveryEnv.step
        _goal_capture = RecoveryEnv._goal_capture
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--routes', type=Path, help='Required for training launches')
    p.add_argument('--split', choices=('train','development'), default='train')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--condition', choices=('range', 'depth', 'active-depth', 'blind', 'both'), default='both')
    args = p.parse_args()
    if args.split == 'train':
        if not args.routes:
            p.error('--routes is required for the training split')
        rows = [r for r in json.loads(args.routes.read_text())['routes'] if r['split']=='train' and r['trainingEligible']]
        env_type = RangeProbeEnv
    else:
        from drone_nav.real_slam_evaluation import Full60Env
        from drone_nav.recovery96_evaluation import evaluation_plan
        rows, env_type = evaluation_plan('full'), Full60Env
    matches = [r for r in rows if r['seed'] in args.seeds and r['scenario'] == 'baseline']
    if len(matches) != len(args.seeds):
        p.error('Each seed must match an eligible training baseline')
    args.output.mkdir(parents=True,exist_ok=False)
    for r in matches:
        for name in ('range','blind') if args.condition=='both' else (args.condition,):
            with env_type(slam_size=448,max_steps=3600) as env:
                result = run(env,r,'lidar' if name=='range' else name)
            receipt = args.output / f"{r['seed']}-{name}.json"
            receipt.write_text(json.dumps(dict(contract={'depth':DEPTH_CONTRACT,'active-depth':ACTIVE_DEPTH_CONTRACT}.get(name,CONTRACT), **result)))
            print(receipt, result['outcome'], result['seconds'], flush=True)


if __name__ == '__main__':
    main()
