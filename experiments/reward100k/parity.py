"""Qualify native Stella + recurrent inference on identical simulator observations.

Each host records a small receipt from the *same* timestamped 448 RGB stream,
224 policy RGB, 19-value telemetry and checkpoint. Compare the two receipts before
pooling flight scores across hosts. A failed receipt is still written for diagnosis.
"""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CONTRACT = 'stella-fixed-input-recurrent-parity-v1'
ACTION_TOLERANCE = 1e-5


def file_digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def record(args):
    import torch
    from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
    from drone_nav.real_slam_model import RealSlamPolicy, policy_raster
    from drone_nav.visual_slam import STELLA_REVISION

    if args.bridge.name == 'run-pinned-linux.sh' and args.runtime_id != os.environ.get('STELLA_RUNTIME_IMAGE'):
        raise ValueError('Runtime ID must match the immutable image selected by the bridge')
    with np.load(args.frames, allow_pickle=False) as src:
        frames = src['rgb']
        timestamps = src['timestamps'] if 'timestamps' in src else np.arange(len(frames), dtype=np.float64) / 20.0
    with np.load(args.inputs, allow_pickle=False) as src:
        images, states = src['rgb'], src['state']
    count = len(frames)
    shapes = [(frames, (count, 448, 448, 3), np.uint8),
              (images, (count, 224, 224, 3), np.uint8),
              (states, (count, 19), np.float32)]
    if count == 0 or any(a.shape != shape or a.dtype != dtype for a, shape, dtype in shapes):
        raise ValueError('Expected matching RGB448, RGB224 and float32 telemetry19 sequences')
    if timestamps.shape != (count,) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError('Capture times must be finite and strictly increasing')
    if not np.isfinite(states).all():
        raise ValueError('Nonfinite telemetry value')
    torch.set_num_threads(1)
    model = RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True, goal_history=True, dense_maps=True)
    weights = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(weights['model'], strict=True)
    del weights
    model.to(args.device).eval()
    hidden = model.initial_state(1)
    assets = {
        'frames_sha256': array_digest(frames),
        'timestamps_sha256': array_digest(timestamps.astype('<f8')),
        'actor_rgb_sha256': array_digest(images),
        'telemetry_sha256': array_digest(states.astype('<f4')),
        'vocabulary_sha256': file_digest(args.vocabulary),
        'checkpoint_sha256': file_digest(args.checkpoint),
    }
    receipt = {
        'contract': CONTRACT,
        'assets': assets,
        'mapper_config': DENSE_CONFIG,
        'source_revision': STELLA_REVISION,
        'architecture': platform.machine(),
        'device': args.device,
        'bridge_launcher_sha256': file_digest(args.bridge),
        'runtime_id': args.runtime_id,
        'frames': [],
    }
    with make_profile_slam(SimpleNamespace(slam_size=448), bridge=args.bridge.resolve(),
                           vocabulary=args.vocabulary.resolve(), mapper_config=DENSE_CONFIG) as slam, torch.inference_mode():
        start = time.monotonic()
        for i, stamp in enumerate(timestamps):
            time.sleep(max(0., start + float(stamp - timestamps[0]) - time.monotonic()))
            estimate = slam.update(frames[i], float(stamp))
            raster = policy_raster(estimate.raster, 96)
            tensors = [torch.as_tensor(x[None], device=args.device) for x in (images[i], states[i], raster)]
            action, hidden = model(*tensors, hidden)
            row = dict(timestamp=float(stamp), status=estimate.status, lineage=estimate.map_lineage,
                       nonzero=int(np.count_nonzero(raster)), map_sha256=array_digest(raster),
                       inliers=estimate.inliers, landmarks=estimate.landmarks,
                       action=action[0].cpu().tolist())
            receipt['frames'].append(row)
    return receipt


def compare(reference, candidate):
    for row in (reference, candidate):
        if row['contract'] != CONTRACT:
            raise ValueError('Unrecognized qualification contract')
    for key in ('assets', 'mapper_config', 'source_revision'):
        if reference[key] != candidate[key]:
            raise ValueError(f'Different {key}; these recordings do not isolate the runtime')
    left, right = reference['frames'], candidate['frames']
    if not left or len(left) != len(right):
        raise ValueError('Recordings must have the same nonempty frame count')
    mismatches = {k: [] for k in ('status', 'lineage', 'map_sha256', 'action')}
    max_delta = 0.
    for i, (a, b) in enumerate(zip(left, right)):
        if a['timestamp'] != b['timestamp']:
            raise ValueError(f'Capture time differs at frame {i}')
        for field in ('status', 'lineage', 'map_sha256'):
            if a[field] != b[field]:
                mismatches[field].append(i)
        actions = np.asarray([a['action'], b['action']], np.float64)
        if actions.shape != (2, 3) or not np.isfinite(actions).all():
            raise ValueError(f'Invalid action at frame {i}')
        delta = float(np.abs(actions[0] - actions[1]).max())
        max_delta = max(delta, max_delta)
        if delta > ACTION_TOLERANCE:
            mismatches['action'].append(i)
    meaningful = all(any(r['status'] == 'tracked' and r['nonzero'] > 0 for r in stream) for stream in (left, right))
    return dict(qualified=meaningful and not any(mismatches.values()), evidence_of_tracking=meaningful,
                frames=len(left), action_tolerance=ACTION_TOLERANCE, max_action_delta=max_delta,
                differences={k: dict(count=len(v), first_frame=v[0] if v else None) for k, v in mismatches.items()},
                reference_runtime=reference['runtime_id'], candidate_runtime=candidate['runtime_id'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    capture = sub.add_parser('record')
    for name in ('frames', 'inputs', 'vocabulary', 'bridge', 'checkpoint', 'out'):
        capture.add_argument('--' + name, type=Path, required=True)
    capture.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    capture.add_argument('--runtime-id', required=True, help='Immutable engine build or container digest')
    check = sub.add_parser('compare')
    check.add_argument('reference', type=Path)
    check.add_argument('candidate', type=Path)
    check.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.mode == 'record':
        receipt = record(args)
    else:
        receipt = compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
    content = json.dumps(receipt, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.write_text(content)
    if args.mode == 'compare':
        print(content, end='')
        return 0 if receipt['qualified'] else 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
