"""Re-score four predeclared validation baselines before considering OpenVINS goal inputs.

Each route directory supplies sensors.npz, truth.npz, ground.npz, poses.csv and
mission.json (the three launch-command coordinates). The underlying replay
builds features from synchronized camera-time poses, floor observations, and
the launch command. The scoring stage loads simulator truth separately.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .metric_vio_goal_replay import score

VALIDATION_BASELINES = tuple(
    f'base_validation-{1850000+i}-validation-{i:02d}-baseline' for i in range(4)
)
GOAL_RADIUS_M = .22


def assess(scores):
    """This terminal check is necessary for stopping; coverage includes bootstrap."""
    if set(scores) != set(VALIDATION_BASELINES):
        raise ValueError('The four predeclared independent validation routes are required')
    checks = {}
    for route, row in scores.items():
        error = row['terminal_goal_vector_error_m']
        available = row['available']
        n = row['frames']
        checks[route] = bool(n > 0 and available == n and row['vio_frames'] > 0
                             and error is not None and np.isfinite(error) and 0 <= error <= GOAL_RADIUS_M)
    return dict(terminal_radius_m=GOAL_RADIUS_M, required_routes=len(checks),
                passed_routes=sum(checks.values()), passed=all(checks.values()),
                per_route_passed=checks, score_by_route=scores)


def score_validation(root):
    scores = {}
    for route in VALIDATION_BASELINES:
        base = root / route
        metadata = json.loads((base/'metadata.json').read_text())
        if (metadata.get('route_id') != route or metadata.get('schema') != 'simulator-vio-capture-v1'
                or metadata.get('imu_mode') != 'physics-240hz' or metadata.get('imu_hz') != 240
                or metadata.get('camera_hz') != 20):
            raise ValueError('Validation capture metadata does not match its registered route and rates')
        mission = np.array(json.loads((base/'mission.json').read_text()), dtype=float)
        result = score(base, base/'poses.csv', base/'ground.npz', mission)
        if metadata['camera_frames'] != result['frames']:
            raise ValueError('Validation capture does not cover the complete recorded route')
        scores[route] = result
    return scores


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    args = cli.parse_args()
    scores = score_validation(args.root)
    report = assess(scores)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
