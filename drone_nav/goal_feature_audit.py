"""Score causal policy goal inputs against independent pre-control simulator truth."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def goal_errors(estimated_states, truth_states, goal_world):
    """Use the body position and yaw at the camera exposure, before applying its action."""
    count = len(estimated_states)
    if truth_states.shape != (12 * count + 1, 20) or estimated_states.shape != (count, 13):
        raise ValueError('Expected a v2 episode with twelve physics ticks per control')
    poses = truth_states[:-1:12]
    delta = np.asarray(goal_world, dtype=float) - poses[:, :3]
    c, s = np.cos(poses[:, 9]), np.sin(poses[:, 9])
    expected = np.column_stack((c * delta[:, 0] + s * delta[:, 1],
                                -s * delta[:, 0] + c * delta[:, 1], delta[:, 2]))
    if not np.isfinite(expected).all() or not np.isfinite(estimated_states).all():
        raise ValueError('Goal estimate and reference must be finite')
    valid = estimated_states[:, 8] == 1
    errors = np.linalg.norm(estimated_states[:, :3] - expected, axis=1)
    valid_errors = errors[valid]
    horizontal = np.linalg.norm(expected[:, :2], axis=1)
    estimated_xy = estimated_states[:, :2]
    measured_horizontal = np.linalg.norm(estimated_xy, axis=1)
    far = valid & (horizontal > 1.) & (measured_horizontal > .01)
    cross = expected[:, 0] * estimated_xy[:, 1] - expected[:, 1] * estimated_xy[:, 0]
    dot = (expected[:, :2] * estimated_xy).sum(axis=1)
    angles = np.abs(np.degrees(np.arctan2(cross[far], dot[far])))
    return dict(frames=count, available=int(valid.sum()), available_after_launch=int(valid[1:].sum()),
                vector_error_median_m=float(np.median(valid_errors)) if valid.any() else None,
                vector_error_p95_m=float(np.percentile(valid_errors, 95)) if valid.any() else None,
                terminal_vector_error_m=float(errors[-1]) if valid[-1] else None,
                terminal_predicted_range_m=float(estimated_states[-1, 12]) if valid[-1] else None,
                terminal_actual_range_m=float(np.linalg.norm(expected[-1])),
                available_within_22cm=int((valid_errors < .22).sum()),
                bearing_error_median_deg_when_beyond_1m=float(np.median(angles)) if angles.size else None)


def audit(manifest_path, catalog_path, backend, scenario, limit):
    from .catalog_collection import file_hash
    from .real_slam_live_goal_data import replay_goal_states, replay_ground_goal_states

    manifest_bytes = manifest_path.read_bytes()
    catalog_bytes = catalog_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest['catalog_sha256'] != sha256(catalog_bytes).hexdigest():
        raise ValueError('Route catalog differs from the recorded capture')
    routes = {r['id']: r for r in json.loads(catalog_bytes)['routes']}
    records = sorted((r for r in manifest['episodes'] if r['scenario'] == scenario),
                     key=lambda r: r['route_id'])
    if limit is not None:
        if limit < 1:
            raise ValueError('Limit must be positive')
        records = records[:limit]
    if not records:
        raise ValueError('No matching recorded episodes')
    results = []
    for row in records:
        episode = (manifest_path.parent / row['directory']).resolve()
        if episode.parent != manifest_path.parent.resolve() or episode.name != row['route_id']:
            raise ValueError('Invalid episode directory')
        data_path, qa_path = episode / 'data.npz', episode / 'qa.npz'
        for path, expected in ((data_path, row['sha256']), (qa_path, row['qa_sha256'])):
            if file_hash(path) != expected:
                raise ValueError(f'Capture checksum differs for {path}')
        with np.load(data_path, allow_pickle=False) as data:
            if backend == 'ground':
                estimated = replay_ground_goal_states(data, manifest['camera'], data['slam_status'], qa_path)
            else:
                estimated = replay_goal_states(data['state'], data['timestamps'], data['slam_status'],
                                               qa_path, camera_pitch_deg=manifest['camera']['pitch_deg'])
        # Privileged poses and absolute goal enter only here, after the observation sequence is final.
        with np.load(qa_path, allow_pickle=False) as qa:
            metrics = goal_errors(estimated, qa['physics_state'], [*routes[row['route_id']]['goal'], 1.])
        results.append(dict(route_id=row['route_id'], **metrics))
    return dict(split=manifest['split'], scenario=scenario, backend=backend,
                catalog_sha256=manifest['catalog_sha256'], manifest_sha256=sha256(manifest_bytes).hexdigest(),
                episodes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('catalog', type=Path)
    parser.add_argument('--backend', choices=('stella', 'ground'), required=True)
    parser.add_argument('--scenario', default='baseline')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest, args.catalog, args.backend, args.scenario, args.limit), indent=2))


if __name__ == '__main__':
    main()
