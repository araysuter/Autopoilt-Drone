"""Reconstruct policy inputs from historical Stella and IMU samples in order."""
from types import SimpleNamespace

import numpy as np


def _stella_frames(timestamps, statuses, qa_path):
    with np.load(qa_path, allow_pickle=False) as qa:
        qa_timestamps = qa['timestamps']
        positions = qa['slam_camera_position']
        rotations = qa['slam_camera_rotation']
        lineages = qa['slam_map_lineage']
    n = len(timestamps)
    tracked = statuses == 'tracked'
    if (qa_timestamps.dtype != np.float64 or not np.array_equal(timestamps, qa_timestamps)
            or positions.shape != (n, 3) or positions.dtype != np.float32
            or rotations.shape != (n, 3, 3) or rotations.dtype != np.float32
            or not np.isfinite(positions[tracked]).all() or not np.isfinite(rotations[tracked]).all()
            or not np.isnan(positions[~tracked]).all() or not np.isnan(rotations[~tracked]).all()
            or lineages.shape != (n,) or lineages.dtype != np.int32
            or np.any(lineages[~tracked] != -1) or np.any(lineages[tracked] < 0)
            or np.any(np.diff(lineages[tracked]) < 0)):
        raise ValueError(f'Malformed or misaligned Stella pose samples: {qa_path}')

    for index in range(n):
        sample = None
        if tracked[index]:
            sample = SimpleNamespace(position=positions[index], rotation=rotations[index],
                                     map_lineage=int(lineages[index]), status='tracked')
        yield sample


def replay_goal_states(states, timestamps, statuses, qa_path, *, camera_pitch_deg):
    from .goal_estimator import GoalEstimator

    estimator = GoalEstimator(states[0, :3], camera_pitch_deg=camera_pitch_deg)
    output = np.empty_like(states)
    for index, sample in enumerate(_stella_frames(timestamps, statuses, qa_path)):
        output[index] = estimator.update_state(float(timestamps[index]), states[index], sample)
    return output


def replay_ground_goal_states(data, camera, statuses, qa_path):
    from .catalog_replay import frame_archive
    from .goal_estimator import GroundGoalEstimator, ground_launch_height

    states = data['state']
    mission_goal = states[0, :3]
    estimator = GroundGoalEstimator(mission_goal, camera_metadata=camera,
                                    launch_body_height_m=ground_launch_height(mission_goal))
    output = np.empty_like(states)
    poses = _stella_frames(data['timestamps'], statuses, qa_path)
    frames = frame_archive(data, len(states), camera)
    for index, ((stamp, rgb), pose) in enumerate(zip(frames, poses, strict=True)):
        output[index] = estimator.update_state(stamp, states[index], pose, rgb=rgb)
    return output
