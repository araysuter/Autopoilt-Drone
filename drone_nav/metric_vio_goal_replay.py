"""Score a causal metric-VIO goal stream against separately loaded simulation truth."""

import argparse
import json
from pathlib import Path

import numpy as np

from .metric_vio_goal import MetricVioGoal, heading, yaw_rotation
from .vio_replay_benchmark import import_csv


def replay(capture, vio_csv, observer_npz, mission):
    with np.load(capture / 'sensors.npz') as data:
        stamps, extrinsic = data['camera_timestamps_s'], data['T_body_camera']
    vio = import_csv(vio_csv, stamps, elapsed=0)
    estimator = MetricVioGoal(mission, extrinsic)
    positions = np.full((len(stamps), 3), np.nan)
    goals = np.zeros((len(stamps), 4))
    sources = []
    with np.load(observer_npz) as observed:
        if not np.array_equal(observed['camera_timestamps_s'], stamps):
            raise ValueError('Bootstrap observation timestamps must equal the exposure times')
        obs_xyz = observed['launch_body_xyz_m']
        obs_yaw = observed['launch_yaw_rad']
        available = observed['available']
        for i, t in enumerate(stamps):
            goals[i] = estimator.update(
                t, vio['T_world_camera'][i], vio['lineage'][i],
                obs_xyz[i] if available[i] else None, obs_yaw[i] if available[i] else None,
            )
            if estimator.position is not None:
                positions[i] = estimator.position
            sources.append(estimator.source)
    return stamps, extrinsic, positions, goals, np.asarray(sources)


def score(capture, vio_csv, observer_npz, mission):
    stamps, extrinsic, positions, goals, sources = replay(capture, vio_csv, observer_npz, mission)
    with np.load(capture / 'truth.npz') as truth:
        if not np.array_equal(stamps, truth['camera_timestamps_s']):
            raise ValueError('Truth must match the scored exposure times')
        world_body = truth['T_world_camera'] @ np.linalg.inv(extrinsic)
    start_yaw = heading(world_body[0, :3, :3])
    launch_xyz = np.einsum('ni,ij->nj', world_body[:, :3, 3] - world_body[0, :3, 3],
                           yaw_rotation(start_yaw))
    expected = np.array([yaw_rotation(heading(body[:3, :3]) - start_yaw).T @ (mission - xyz)
                         for body, xyz in zip(world_body, launch_xyz)])
    valid = goals[:, 3] == 1
    error = np.linalg.norm(goals[:, :3] - expected, axis=1)
    end = bool(valid[-1])
    anchor_frames = np.flatnonzero(sources == 'vio')
    anchor = int(anchor_frames[0]) if len(anchor_frames) else None
    return dict(frames=len(stamps), available=int(valid.sum()), vio_frames=len(anchor_frames),
                ground_frames=int((sources == 'ground').sum()),
                first_vio_s=float(stamps[anchor]) if anchor is not None else None,
                bootstrap_position_error_m=float(np.linalg.norm(positions[anchor] - launch_xyz[anchor])) if anchor is not None else None,
                current_heading_goal_rmse_m=float(np.sqrt(np.mean(error[valid]**2))) if valid.any() else None,
                terminal_body_position_error_m=float(np.linalg.norm(positions[-1] - launch_xyz[-1])) if end else None,
                terminal_goal_vector_error_m=float(error[-1]) if end else None,
                terminal_estimated_remaining_xyz_m=goals[-1, :3].tolist() if end else None,
                terminal_true_remaining_xyz_m=expected[-1].tolist())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('capture', type=Path)
    cli.add_argument('vio_csv', type=Path)
    cli.add_argument('observer_npz', type=Path)
    cli.add_argument('--mission', type=float, nargs=3, required=True,
                     help='Commanded launch-heading-frame goal in metres')
    args = cli.parse_args()
    print(json.dumps(score(args.capture, args.vio_csv, args.observer_npz, np.array(args.mission)), indent=2))
