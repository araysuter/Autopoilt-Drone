"""Score causal pose replay on synchronized simulator captures.

Generate a capture with `python -m drone_nav.vio_capture`. Run Stella and the
candidate on those sensor files at the same pacing. Import candidate CSV
poses with one row per exposure, using camera-to-world XYZW quaternions,
millisecond update and deadline timing, and a lineage of -1 on invalid frames.
Use NaN completion lag for an unpaced run. Fit SE3 for metric poses or Sim3
for free-scale monocular poses. Report only post-hoc alignment error and keep
the percentage of frames each estimator tracked alongside it.
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
from time import monotonic, sleep

import numpy as np


def read_npz(path, keys):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in keys}


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stella_replay(capture, bridge, vocabulary, *, paced, anchor_seconds):
    from PIL import Image

    from .visual_slam import StellaVisualSlam

    data = read_npz(
        capture / 'sensors.npz',
        ('camera_timestamps_s', 'slam_frame_jpeg_bytes', 'slam_frame_jpeg_offsets',
         'camera_matrix', 'image_size_hw', 'T_body_camera'),
    )
    stamps = data['camera_timestamps_s']
    packed = data['slam_frame_jpeg_bytes']
    offsets = data['slam_frame_jpeg_offsets']
    shape = tuple(data['image_size_hw'])
    if (len(stamps) < 2 or not np.isfinite(stamps).all()
            or not np.all(np.diff(stamps) > 0) or packed.dtype != np.uint8
            or offsets.shape != (len(stamps) + 1,) or offsets[0] != 0
            or offsets[-1] != len(packed) or not np.all(np.diff(offsets) > 0)):
        raise ValueError('Invalid archived camera stream')
    fps = 1 / float(np.median(np.diff(stamps)))
    forward = data['T_body_camera'][:3, 2]
    pitch = float(np.degrees(np.arctan2(forward[2], forward[0])))
    poses = np.full((len(stamps), 4, 4), np.nan)
    lineage = np.full(len(stamps), -1, dtype=int)
    timings = np.empty(len(stamps))
    lag = np.empty(len(stamps))
    with StellaVisualSlam(
        data['camera_matrix'], bridge=bridge, vocabulary=vocabulary, image_size=shape,
        fps=fps, camera_pitch_deg=pitch, initialization_anchor_seconds=anchor_seconds,
        reset_after_tracking_loss_seconds=1., tracking_confirmation_frames=3,
        fixed_initializer_seed=True,
    ) as slam:
        start = monotonic()
        for index, stamp in enumerate(stamps):
            scheduled = start + stamp - stamps[0]
            if paced:
                delay = scheduled - monotonic()
                if delay > 0:
                    sleep(delay)
            with Image.open(BytesIO(packed[offsets[index]:offsets[index + 1]])) as image:
                if image.format != 'JPEG' or image.size != shape[::-1]:
                    raise ValueError('Archived exposure differs from the camera calibration')
                rgb = np.asarray(image.convert('RGB'))
            submitted = monotonic()
            output = slam.update(rgb, stamp)
            completed = monotonic()
            timings[index] = (completed - submitted) * 1000
            lag[index] = (completed - scheduled) * 1000 if paced else np.nan
            if output.status == 'tracked':
                poses[index] = np.eye(4)
                poses[index, :3, :3] = output.rotation
                poses[index, :3, 3] = output.position
                lineage[index] = output.map_lineage if output.map_lineage is not None else 0
        elapsed = monotonic() - start
    return dict(camera_timestamps_s=stamps, T_world_camera=poses, lineage=lineage,
                process_ms=timings, completion_lag_ms=lag, elapsed_s=elapsed)


def align_points(estimate, truth, fit_scale):
    """Fit proper rotation, optional positive scale and translation."""
    center_estimate, center_truth = estimate.mean(axis=0), truth.mean(axis=0)
    x, y = estimate - center_estimate, truth - center_truth
    denominator = np.sum(x * x)
    if len(x) < 3 or denominator <= 1e-12 or np.linalg.matrix_rank(x, tol=1e-7) < 2:
        return None
    u, _, vt = np.linalg.svd(np.einsum('ni,nj->ij', x, y))
    signs = np.eye(3)
    signs[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ signs @ vt
    scale = float(np.einsum('ni,ij,nj->', x, rotation, y) / denominator) if fit_scale else 1.
    if scale <= 0:
        return None
    translation = center_truth - scale * np.einsum('i,ij->j', center_estimate, rotation)
    return rotation, scale, translation


def trajectory_errors(truth, poses, lineage, mask, timestamps, fps, *, fit_scale):
    errors, relative_errors, rotation_errors, segments = [], [], [], []
    for label in np.unique(lineage[mask]):
        indices = np.flatnonzero(mask & (lineage == label))
        if len(indices) < 3:
            continue
        estimate = poses[indices, :3, 3]
        reference = truth[indices, :3, 3]
        alignment = align_points(estimate, reference, fit_scale)
        if alignment is None:
            continue
        rotation, scale, translation = alignment
        aligned = scale * np.einsum('ni,ij->nj', estimate, rotation) + translation
        error = np.linalg.norm(aligned - reference, axis=1)
        errors.extend(error)
        segments.append({'lineage': int(label), 'aligned_frames': len(indices), 'scale': scale})
        segment_stamps = timestamps[indices]
        targets = segment_stamps + 1.
        nearest = np.searchsorted(segment_stamps, targets - .5 / fps)
        a = np.flatnonzero(nearest < len(indices))
        b = nearest[a]
        exact = np.abs(segment_stamps[b] - targets[a]) <= .5 / fps
        a, b = a[exact], b[exact]
        delta_est = scale * (estimate[b] - estimate[a])
        delta_ref = reference[b] - reference[a]
        delta_est = np.einsum('ni,nij->nj', delta_est, poses[indices[a], :3, :3])
        delta_ref = np.einsum('ni,nij->nj', delta_ref, truth[indices[a], :3, :3])
        relative_errors.extend(np.linalg.norm(delta_est - delta_ref, axis=1))
        reference_rotation = truth[indices, :3, :3]
        estimate_rotation = poses[indices, :3, :3]
        estimate_delta = np.einsum('nki,nkj->nij', estimate_rotation[a], estimate_rotation[b])
        reference_delta = np.einsum('nki,nkj->nij', reference_rotation[a], reference_rotation[b])
        cosine = (np.einsum('nij,nij->n', estimate_delta, reference_delta) - 1) / 2
        rotation_errors.extend(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return {
        'aligned_frames': len(errors), 'alignment_segments': segments,
        'ate_rmse_m': rmse(errors), 'relative_translation_1s_rmse_m': rmse(relative_errors),
        'relative_rotation_1s_rmse_deg': rmse(rotation_errors), 'relative_pairs': len(relative_errors),
    }


def rmse(values):
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None


def import_csv(input_path, stamps, elapsed):
    columns = ('timestamp_s', 'lineage', 'process_ms', 'completion_lag_ms',
               'tx', 'ty', 'tz', 'qx', 'qy', 'qz', 'qw')
    data = np.genfromtxt(input_path, delimiter=',', names=True, dtype=float, ndmin=1)
    if data.dtype.names != columns or data.shape != stamps.shape:
        raise ValueError('CSV requires one row per exposure in the documented column order')
    if not np.allclose(data['timestamp_s'], stamps, rtol=0, atol=1e-9):
        raise ValueError('CSV timestamps differ from camera timestamps')
    labels = data['lineage']
    if not np.isfinite(labels).all() or np.any(labels != np.floor(labels)) or np.any(labels < -1):
        raise ValueError('CSV lineage must contain integers greater than or equal to -1')
    valid = labels >= 0
    poses = np.full((len(stamps), 4, 4), np.nan)
    poses[valid] = np.eye(4)
    poses[valid, :3, 3] = np.column_stack([data[key][valid] for key in ('tx', 'ty', 'tz')])
    quaternion = np.column_stack([data[key][valid] for key in ('qx', 'qy', 'qz', 'qw')])
    norm = np.linalg.norm(quaternion, axis=1)
    if not np.allclose(norm, 1., rtol=0, atol=1e-5):
        raise ValueError('Tracked poses must contain unit quaternions')
    x, y, z, w = (quaternion / norm[:, None]).T
    poses[valid, 0, :3] = np.column_stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)))
    poses[valid, 1, :3] = np.column_stack((2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)))
    poses[valid, 2, :3] = np.column_stack((2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)))
    return dict(camera_timestamps_s=stamps, T_world_camera=poses, lineage=labels.astype(int),
                process_ms=data['process_ms'], completion_lag_ms=data['completion_lag_ms'],
                elapsed_s=elapsed)


def load_replay(path, stamps):
    keys = ('camera_timestamps_s', 'T_world_camera', 'lineage', 'process_ms')
    results = read_npz(path, keys + ('completion_lag_ms', 'elapsed_s'))
    if not np.array_equal(results['camera_timestamps_s'], stamps):
        raise ValueError(f'Camera timestamps differ in {path}')
    poses, lineage, timing = (results[key] for key in keys[1:])
    n = len(stamps)
    lag, elapsed = results['completion_lag_ms'], results['elapsed_s']
    if (poses.shape != (n, 4, 4) or lineage.shape != (n,) or timing.shape != (n,)
            or not np.issubdtype(lineage.dtype, np.integer) or np.any(lineage < -1)
            or not np.isfinite(poses[lineage >= 0]).all()
            or not np.isfinite(timing).all() or np.any(timing < 0)
            or lag.shape != (n,) or not (np.isfinite(lag).all() or np.isnan(lag).all())
            or elapsed.shape != () or not np.isfinite(elapsed) or elapsed <= 0):
        raise ValueError(f'Malformed frame-aligned result in {path}')
    return results


def summarize(capture, replay_paths):
    data = read_npz(capture / 'truth.npz', ('camera_timestamps_s', 'T_world_camera'))
    stamps, truth = data['camera_timestamps_s'], data['T_world_camera']
    n = len(stamps)
    if (n < 2 or not np.isfinite(stamps).all() or not np.all(np.diff(stamps) > 0)
            or truth.shape != (n, 4, 4) or not np.isfinite(truth).all()):
        raise ValueError('Invalid camera truth')
    fps = 1 / float(np.median(np.diff(stamps)))
    replays = [(name, scale, load_replay(path, stamps)) for name, scale, path in replay_paths]
    common = np.logical_and.reduce([replay['lineage'] >= 0 for _, _, replay in replays])
    report = {'camera_frames': n, 'camera_fps': fps, 'shared_tracked_frames': int(common.sum()),
              'sensors_sha256': sha256(capture / 'sensors.npz'), 'backends': {}}
    for name, scale, replay in replays:
        poses, lineage = replay['T_world_camera'], replay['lineage']
        tracked = lineage >= 0
        valid = np.flatnonzero(tracked)
        lag = replay['completion_lag_ms']
        latencies = replay['process_ms']
        elapsed = float(replay['elapsed_s'])
        result = {
            'tracked_frames': len(valid), 'tracked_fraction': float(tracked.mean()),
            'initialization_s': float(stamps[valid[0]] - stamps[0]) if len(valid) else None,
            'max_untracked_frames': int(np.diff(np.r_[-1, valid, n]).max() - 1),
            'update_latency_ms_p50_p95_p99': np.percentile(latencies, (50, 95, 99)).tolist(),
            'wall_throughput_fps': n / elapsed,
            'completion_deadline_misses': int(np.sum(lag > 1000 / fps)) if np.isfinite(lag).all() else None,
            'all_tracked': trajectory_errors(truth, poses, lineage, tracked, stamps, fps, fit_scale=scale),
            'shared_tracked': trajectory_errors(truth, poses, lineage, common, stamps, fps, fit_scale=scale),
            'alignment': 'Sim3 per lineage' if scale else 'SE3 per lineage',
        }
        report['backends'][name] = result
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    stella = commands.add_parser('stella')
    stella.add_argument('capture', type=Path)
    stella.add_argument('output', type=Path)
    stella.add_argument('--bridge', required=True, type=Path)
    stella.add_argument('--vocabulary', required=True, type=Path)
    stella.add_argument('--paced', action='store_true')
    stella.add_argument('--anchor-seconds', type=float, default=2.)
    convert = commands.add_parser('import-csv', help='Import frame-aligned camera poses')
    convert.add_argument('capture', type=Path)
    convert.add_argument('input', type=Path)
    convert.add_argument('output', type=Path)
    convert.add_argument('--elapsed-seconds', type=float, required=True)
    score = commands.add_parser('score')
    score.add_argument('capture', type=Path)
    score.add_argument('--backend', metavar=('NAME', 'SE3_OR_SIM3', 'REPLAY_NPZ'),
                       nargs=3, action='append', required=True)
    args = parser.parse_args()
    if args.action == 'stella':
        if args.output.exists():
            parser.error('Choose a new replay output path')
        results = stella_replay(args.capture, args.bridge, args.vocabulary,
                                paced=args.paced, anchor_seconds=args.anchor_seconds)
        with args.output.open('xb') as stream:
            np.savez_compressed(stream, **results)
        print(json.dumps(dict(bridge_sha256=sha256(args.bridge), vocabulary_sha256=sha256(args.vocabulary),
                              anchor_seconds=args.anchor_seconds, paced=args.paced)))
    elif args.action == 'import-csv':
        if not np.isfinite(args.elapsed_seconds) or args.elapsed_seconds <= 0:
            parser.error('Provide positive finite elapsed seconds')
        stamps = read_npz(args.capture / 'sensors.npz', ('camera_timestamps_s',))['camera_timestamps_s']
        results = import_csv(args.input, stamps, args.elapsed_seconds)
        with args.output.open('xb') as stream:
            np.savez_compressed(stream, **results)
    else:
        names = [name for name, _, _ in args.backend]
        if len(names) != len(set(names)) or any(mode not in ('se3', 'sim3') for _, mode, _ in args.backend):
            parser.error('Choose unique backend names and use se3 or sim3 alignment')
        report = summarize(args.capture, [(name, mode == 'sim3', Path(path))
                                          for name, mode, path in args.backend])
        report['host'] = platform.platform()
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
