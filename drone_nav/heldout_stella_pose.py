"""Offline simulator QA for monocular pose and scale after a fixed calibration window.

Fit each distinct Stella map using truth from only its first two seconds.
Rotation comes from the first camera orientation, so a straight calibration
trajectory needs no unobservable rotation fit. Scale and translation use the
calibration positions. This retrospective diagnostic never emits policy inputs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .vio_capture import TICKS_PER_FRAME, camera_extrinsic, world_from_body


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None


def score(stamps, labels, positions, rotations, truth, calibration_s=2., min_motion_m=.10):
    stamps, labels = np.asarray(stamps), np.asarray(labels)
    n = len(stamps)
    if (not n or stamps.shape != (n,) or not np.isfinite(stamps).all()
            or np.any(np.diff(stamps) <= 0) or labels.shape != (n,)
            or not np.issubdtype(labels.dtype, np.integer) or (labels < -1).any()
            or positions.shape != (n, 3) or rotations.shape != (n, 3, 3)
            or truth.shape != (n, 4, 4) or not np.isfinite(truth).all()
            or not np.isfinite(calibration_s) or calibration_s <= 0
            or not np.isfinite(min_motion_m) or min_motion_m <= 0):
        raise ValueError('Invalid timestamp, label, pose, or calibration input')
    tracked = labels >= 0
    if (np.any(np.diff(labels[tracked]) < 0) or not np.isfinite(positions[tracked]).all()
            or not np.isfinite(rotations[tracked]).all()):
        raise ValueError('Invalid or out-of-order tracked pose')
    runs = np.split(np.flatnonzero(~tracked), np.flatnonzero(np.diff(np.flatnonzero(~tracked)) != 1) + 1)
    losses = [len(r) for r in runs if len(r) and r[0] > 0]
    pos_all, rot_all, segments = [], [], []
    for label in np.unique(labels[tracked]):
        rows = np.flatnonzero(labels == label)
        first = rows[0]
        prefix = rows[stamps[rows] < stamps[first] + calibration_s]
        later = rows[stamps[rows] >= stamps[first] + calibration_s]
        entry = dict(lineage=int(label), first_s=float(stamps[first]), tracked=len(rows),
                     calibration_frames=len(prefix), heldout_candidates=len(later))
        segments.append(entry)
        if len(prefix) < 3 or not len(later):
            entry['excluded'] = 'insufficient calibration or held-out samples'
            continue
        orientation = truth[first, :3, :3] @ rotations[first].T
        estimate = positions[prefix] @ orientation.T
        reference = truth[prefix, :3, 3]
        x, y = estimate - estimate.mean(0), reference - reference.mean(0)
        denominator = float((x*x).sum())
        motion = float(np.linalg.norm(reference - reference[0], axis=1).max())
        if motion < min_motion_m or denominator < 1e-10:
            entry['excluded'] = 'insufficient calibration displacement'
            continue
        scale = float((x*y).sum() / denominator)
        if scale <= 0:
            entry['excluded'] = 'nonpositive fitted scale'
            continue
        shift = reference.mean(0) - scale * estimate.mean(0)
        predicted = scale * (positions[later] @ orientation.T) + shift
        pos = np.linalg.norm(predicted - truth[later, :3, 3], axis=1)
        predicted_r = orientation @ rotations[later]
        cosine = (np.einsum('nij,nij->n', predicted_r, truth[later, :3, :3]) - 1) / 2
        angles = np.degrees(np.arccos(np.clip(cosine, -1., 1.)))
        pos_all.extend(pos)
        rot_all.extend(angles)
        entry.update(scale_m_per_unit=scale, calibration_motion_m=motion,
                     heldout_frames=len(later), position_rmse_m=rmse(pos),
                     orientation_rmse_deg=rmse(angles), last_scored_error_m=float(pos[-1]))
    return dict(frames=n, tracked=int(tracked.sum()), untracked=int((~tracked).sum()),
                initial_untracked=int(np.argmax(tracked)) if tracked.any() else n,
                loss_runs=len(losses), longest_loss_frames=max(losses, default=0),
                observed_lineage_transitions=max(0, len(segments)-1),
                highest_tracked_map_generation=int(labels[tracked].max()) if tracked.any() else None,
                heldout_scored=len(pos_all),
                position_rmse_m=rmse(pos_all), orientation_rmse_deg=rmse(rot_all), lineages=segments)


def score_qa(path):
    with np.load(path, allow_pickle=False) as data:
        stamps = data['timestamps']
        physics = data['physics_state']
        if (physics.shape != (len(stamps)*TICKS_PER_FRAME+1, 20)
                or not np.allclose(stamps, np.arange(len(stamps))/20, atol=1e-9, rtol=0)):
            raise ValueError('Expected aligned full 240 Hz physics and 20 Hz camera timestamps')
        frames = physics[:-1:TICKS_PER_FRAME]
        body = np.broadcast_to(np.eye(4), (len(frames), 4, 4)).copy()
        body[:, :3, :3] = world_from_body(frames[:, 3:7])
        body[:, :3, 3] = frames[:, :3]
        return score(stamps, data['slam_map_lineage'], data['slam_camera_position'],
                     data['slam_camera_rotation'], body @ camera_extrinsic())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('qa', type=Path, nargs='+')
    args = cli.parse_args()
    print(json.dumps({str(path): score_qa(path) for path in args.qa}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
