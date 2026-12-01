"""Deterministic, separate long-course simulator curriculum (geometric references only).

These generated paths are not human-reviewed routes or evidence of a successful
flight. The original development suite and catalog are not modified. Use the
adapter below explicitly; the ordinary catalog environment rejects these worlds.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
import random
from pathlib import Path

from drone_nav.scenes import Obstacle, Scene, segment_clear

CONTRACT = 'synthetic-long-gates-v1'
SPLIT_SEEDS = {'train': range(3100000, 3100048),
               'development': range(3200000, 3200012),
               'reserved': range(3300000, 3300012)}
ISLAND_SEEDS = {'train': range(3400000, 3400012),
                'development': range(3500000, 3500004),
                'reserved': range(3600000, 3600004)}
CLEARANCE = .4  # center to conservatively boxed obstacle, including hull


def make_course(split, seed):
    """Return (scene, route record), with a seeded winding 35-60 m arena."""
    if split not in SPLIT_SEEDS or type(seed) is not int or (seed not in SPLIT_SEEDS[split] and seed not in ISLAND_SEEDS[split]):
        raise ValueError('Seed is not registered in the requested split')
    if seed in ISLAND_SEEDS[split]:
        return _island_course(split, seed)
    rng = random.Random(seed)
    length = rng.uniform(38., 62.)
    width = rng.uniform(6.2, 7.5)
    rows = rng.randint(7, 11)
    bounds = (0., length, -width, width)
    start, goal = (1.0, rng.uniform(-.7, .7)), (length-1., rng.uniform(-.7, .7))
    xs = [4.0+i*(length-8.)/(rows-1) for i in range(rows)]
    sign = rng.choice((-1., 1.))
    centers = [sign*(-1.)**i*rng.uniform(1.3, 2.7) for i in range(rows)]
    obstacles = []
    for x, center in zip(xs, centers):
        # Exact rectangular wall extents, not point-obstacle approximations.
        gap = rng.uniform(3.0, 4.0)
        thick = rng.uniform(.18, .38)
        for low, high in ((-width, center-gap/2), (center+gap/2, width)):
            obstacles.append(Obstacle('box', x, (low+high)/2, thick, (high-low)/2,
                                      rng.uniform(2.5, 3.5)))
    # Reuse an existing appearance family; the contract and registered seed,
    # not this visual palette name, identify the new synthetic geometry.
    scene = Scene(seed, bounds, start, goal, tuple(obstacles), 'alternating_gates')
    points = [start, *zip(xs, centers), goal]
    if not all(segment_clear(a, b, scene, CLEARANCE) for a, b in zip(points, points[1:])):
        raise ValueError(f'Generated route failed clearance: {split}/{seed}')
    record = dict(contract=CONTRACT, id=f'long-{split}-{seed}', split=split, seed=seed,
                  family=scene.family, scenario='baseline', trainingEligible=split=='train',
                  bounds=list(bounds), start=list(start), goal=list(goal), radius=CLEARANCE,
                  obstacles=[[o.x-o.half_x, o.x+o.half_x, o.y-o.half_y, o.y+o.half_y]
                             for o in obstacles], approved_path=[list(p) for p in points],
                  initialScenario={}, path_provenance='generated geometric reference; not human reviewed')
    return scene, record


def _island_course(split, seed):
    """Staggered central crates, flanking posts and alternating bypasses."""
    rng = random.Random(seed)
    length = rng.uniform(40., 58.)
    width = rng.uniform(6.5, 7.5)
    rows = rng.randint(6, 8)
    bounds = (0., length, -width, width)
    start = (1., rng.uniform(-.5, .5))
    goal = (length-1., rng.uniform(-.5, .5))
    xs = [4.+i*(length-8.)/(rows-1) for i in range(rows)]
    sign = rng.choice((-1., 1.))
    centers = [sign*(-1.)**i*rng.uniform(2.8, 3.2) for i in range(rows)]
    obstacles = []
    for x in xs:
        obstacles.append(Obstacle('box', x, rng.uniform(-.15, .15),
                                  rng.uniform(.35, .48), rng.uniform(.65, .82),
                                  rng.uniform(2.5, 3.4)))
        for side in (-1., 1.):
            radius = rng.uniform(.22, .31)
            obstacles.append(Obstacle('pole', x+rng.uniform(-.2, .2), side*(width-.7),
                                      radius, radius, rng.uniform(2.5, 3.4)))
    scene = Scene(seed, bounds, start, goal, tuple(obstacles), 'central_islands')
    points = [start, *zip(xs, centers), goal]
    if not all(segment_clear(a, b, scene, CLEARANCE) for a, b in zip(points, points[1:])):
        raise ValueError(f'Generated island route failed clearance: {split}/{seed}')
    record = dict(contract=CONTRACT, id=f'long-islands-{split}-{seed}', split=split, seed=seed,
                  family=scene.family, scenario='baseline', trainingEligible=split=='train',
                  bounds=list(bounds), start=list(start), goal=list(goal), radius=CLEARANCE,
                  obstacles=[[o.x-o.half_x, o.x+o.half_x, o.y-o.half_y, o.y+o.half_y]
                             for o in obstacles], approved_path=[list(p) for p in points],
                  initialScenario={}, path_provenance='generated geometric reference; not human reviewed')
    return scene, record


def materialize_route(route):
    """Validate immutable geometry and path; allow a suffix start on the reference."""
    if route.get('contract') != CONTRACT:
        raise ValueError('Wrong long-course contract')
    scene, expected = make_course(route['split'], route['seed'])
    for key in ('id', 'family', 'scenario', 'trainingEligible', 'bounds', 'goal',
                'radius', 'obstacles', 'approved_path', 'path_provenance'):
        if route.get(key) != expected[key]:
            raise ValueError(f'Long-course {key} differs from registered generator')
    start = tuple(route['start'])
    if len(start) != 2 or not all(math.isfinite(x) for x in start):
        raise ValueError('Invalid start')
    points = expected['approved_path']
    # Training suffixes must be on a reference segment, not arbitrary launches.
    on_path = False
    for a, b in zip(points, points[1:]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        t = ((start[0]-a[0])*dx+(start[1]-a[1])*dy)/(dx*dx+dy*dy)
        if -1e-8 <= t <= 1+1e-8 and math.dist(start, (a[0]+t*dx, a[1]+t*dy)) < 1e-7:
            on_path = True
            break
    if not on_path or not segment_clear(start, start, scene, CLEARANCE):
        raise ValueError('Start must be on a clear generated reference')
    return replace(scene, start=start)


def catalog(split):
    rows = [make_course(split, seed)[1] for seeds in (SPLIT_SEEDS[split], ISLAND_SEEDS[split]) for seed in seeds]
    return dict(contract=CONTRACT, split=split, routes=rows,
                note='Synthetic geometric references; no privileged geometry is a policy input.')


def audit():
    """Check complete polylines, actual obstacle sizes, bounds and smoothed paths."""
    from drone_nav.catalog_collection import smooth_route
    seen, hashes, out = set(), set(), {}
    for split in SPLIT_SEEDS:
        lengths = []
        for seed in (*SPLIT_SEEDS[split], *ISLAND_SEEDS[split]):
            if seed in seen:
                raise ValueError('Seed reused across splits')
            seen.add(seed)
            scene, route = make_course(split, seed)
            # Exclude seed from identity to detect an identical physical world.
            physical = asdict(scene); physical.pop('seed')
            digest = hashlib.sha256(json.dumps(physical, sort_keys=True).encode()).hexdigest()
            if digest in hashes:
                raise ValueError('Physical geometry reused across splits or within catalog')
            hashes.add(digest)
            xmin, xmax, ymin, ymax = scene.bounds
            for obj in scene.obstacles:
                if (obj.half_x <= 0 or obj.half_y <= 0 or obj.height <= 0 or
                    obj.x-obj.half_x < xmin or obj.x+obj.half_x > xmax or
                    obj.y-obj.half_y < ymin-1e-10 or obj.y+obj.half_y > ymax+1e-10):
                    raise ValueError('Obstacle extent outside scene')
            for i, a in enumerate(scene.obstacles):
                for b in scene.obstacles[i+1:]:
                    if (abs(a.x-b.x) < a.half_x+b.half_x and
                            abs(a.y-b.y) < a.half_y+b.half_y):
                        raise ValueError('Obstacle footprints overlap')
            materialize_route(route)
            smooth_route(route, scene)
            lengths.append(sum(math.dist(a, b) for a, b in zip(route['approved_path'], route['approved_path'][1:])))
        out[split] = dict(count=len(lengths), min_route_m=min(lengths), max_route_m=max(lengths))
    return dict(contract=CONTRACT, clearance_m=CLEARANCE, splits=out,
                limitation='Geometric checks only; no dynamic or learned flight verified.')


# Imported lazily to let geometry-only tools work without simulator dependencies.
def environment_class():
    from drone_nav.catalog_collection import CatalogVelocityEnv, launch_conditions
    from drone_nav.recovery96_env import RecoveryEnv

    class LongCourseEnv(CatalogVelocityEnv):
        step = RecoveryEnv.step
        _goal_capture = RecoveryEnv._goal_capture

        def _reset_suite(self, seed, family):
            route = self._catalog_route
            if route is None or route['seed'] != seed or route['family'] != family:
                raise ValueError('Use reset_route with a matching long-course record')
            if 'contract' not in route:
                return super()._reset_suite(seed, family)
            if route['contract'] != CONTRACT:
                raise ValueError('Unknown route contract')
            scene = materialize_route(route)
            position, self._launch_velocity, self._launch_angular, yaw = launch_conditions(route)
            self._load_suite_scene(seed, scene, position, yaw)

    return LongCourseEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New empty output directory')
    args = parser.parse_args()
    report = audit()
    args.output.mkdir(parents=True, exist_ok=False)
    for split in SPLIT_SEEDS:
        (args.output/f'{split}.json').write_text(json.dumps(catalog(split), indent=2, allow_nan=False)+'\n')
    (args.output/'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
