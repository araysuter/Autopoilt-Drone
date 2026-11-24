"""Export camera and synthetic IMU samples from one recorded simulator episode."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .attitude_collection import file_hash
from .catalog_collection import CAMERA_PITCH_DEG, SLAM_IMAGE_SIZE, camera_metadata
from .velocity_control import CONTROL_HZ, PHYSICS_HZ

SCHEMA = 'simulator-vio-capture-v1'
PHYSICS_IMU = 'physics-240hz'
POLICY_IMU = 'policy-20hz'
TICKS_PER_FRAME = PHYSICS_HZ // CONTROL_HZ
# The pinned CtrlAviary uses 9.8 m/s² and gives angular velocity in world axes.
GRAVITY_WORLD = np.array([0., 0., -9.8])
CAMERA_OFFSET_BODY_M = np.array([.06, 0., .025])


def camera_extrinsic():
    """Map optical coordinates (right/down/forward) into body (forward/left/up)."""
    pitch = np.deg2rad(CAMERA_PITCH_DEG)
    forward = np.array([np.cos(pitch), 0., np.sin(pitch)])
    down = np.array([np.sin(pitch), 0., -np.cos(pitch)])
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack(([0., -1., 0.], down, forward))
    transform[:3, 3] = CAMERA_OFFSET_BODY_M
    return transform


def world_from_body(quaternions):
    """Convert PyBullet's normalized xyzw quaternions to active rotations."""
    norms = np.linalg.norm(quaternions, axis=1)
    if not np.allclose(norms, 1., rtol=0., atol=1e-5):
        raise ValueError('Recorded physics contains invalid quaternions')
    x, y, z, w = (quaternions / norms[:, None]).T
    values = np.column_stack((
        1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
        2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y),
    ))
    return values.reshape(-1, 3, 3)


def _quantized_sensor(values, rng, bias_std, noise_std, resolution):
    bias = rng.normal(0., bias_std, 3)
    noise = rng.normal(0., noise_std, values.shape)
    return np.round((values + bias + noise) / resolution) * resolution


def physics_imu(physics, rotations, seed):
    """Sample one synthetic body IMU measurement at each recorded physics tick."""
    acceleration_world = np.zeros((len(physics), 3))
    # A causal backward difference. At reset there is no previous velocity.
    acceleration_world[1:] = np.diff(physics[:, 10:13], axis=0) * PHYSICS_HZ
    accel = np.einsum('nji,nj->ni', rotations, acceleration_world - GRAVITY_WORLD)
    gyro = np.einsum('nji,nj->ni', rotations, physics[:, 13:16])
    accel_seed, gyro_seed = np.random.SeedSequence(seed).spawn(2)
    return (
        _quantized_sensor(accel, np.random.default_rng(accel_seed), .025, .055, .01),
        _quantized_sensor(gyro, np.random.default_rng(gyro_seed), .004, .007, .001),
    )


def _validate_jpegs(encoded, offsets, frame_count):
    if (encoded.ndim != 1 or encoded.dtype != np.uint8
            or offsets.shape != (frame_count + 1,) or offsets.dtype != np.int64
            or offsets[0] != 0 or offsets[-1] != len(encoded) or np.any(np.diff(offsets) <= 0)):
        raise ValueError('Invalid recorded JPEG stream boundaries')
    for first, last in zip(offsets[:-1], offsets[1:]):
        with Image.open(BytesIO(encoded[first:last].tobytes())) as image:
            if (image.format != 'JPEG' or image.mode != 'RGB'
                    or image.size != (SLAM_IMAGE_SIZE, SLAM_IMAGE_SIZE)):
                raise ValueError('Episode must contain recorded 448×448 RGB JPEG exposures')


def export_episode(episode, output, *, imu_mode=PHYSICS_IMU, seed=750061):
    """Create a benchmark input bundle and an independent scoring-only truth file."""
    episode, output = Path(episode).resolve(), Path(output).absolute()
    if imu_mode not in (PHYSICS_IMU, POLICY_IMU) or type(seed) is not int or seed < 0:
        raise ValueError('Invalid IMU mode or seed')
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(episode):
        raise ValueError('Output must be a new directory outside the source episode')

    data_path, qa_path = episode / 'data.npz', episode / 'qa.npz'
    source_hashes = {path.name: file_hash(path) for path in (data_path, qa_path)}
    with np.load(data_path, allow_pickle=False) as data:
        camera_stamps = data['timestamps']
        encoded = data['slam_frame_jpeg_bytes']
        offsets = data['slam_frame_jpeg_offsets']
        state = data['state'] if imu_mode == POLICY_IMU else None
    with np.load(qa_path, allow_pickle=False) as qa:
        physics = qa['physics_state']
        qa_stamps = qa['timestamps']

    frame_count = camera_stamps.size
    if (not frame_count or camera_stamps.shape != (frame_count,)
            or not np.array_equal(camera_stamps, qa_stamps)
            or not np.allclose(camera_stamps, np.arange(frame_count) / CONTROL_HZ, rtol=0., atol=1e-9)
            or physics.shape != (TICKS_PER_FRAME * frame_count + 1, 20)
            or not np.isfinite(physics[:, :16]).all()):
        raise ValueError('Expected synchronized 20 Hz exposures with a full 240 Hz physics trace')
    _validate_jpegs(encoded, offsets, frame_count)
    # The archive includes one complete 20 Hz control interval after its last
    # recorded exposure. Trim that interval before providing an estimator input.
    last_tick = TICKS_PER_FRAME * (frame_count - 1)
    physics = physics[:last_tick+1].astype(np.float64)
    rotations = world_from_body(physics[:, 3:7])
    body_poses = np.broadcast_to(np.eye(4), (frame_count, 4, 4)).copy()
    body_poses[:, :3, :3] = rotations[::TICKS_PER_FRAME]
    body_poses[:, :3, 3] = physics[::TICKS_PER_FRAME, :3]
    extrinsic = camera_extrinsic()

    if imu_mode == PHYSICS_IMU:
        imu_stamps = np.arange(last_tick+1) / PHYSICS_HZ
        accel, gyro = physics_imu(physics, rotations, seed)
    else:
        if state.shape != (frame_count, 13) or not np.isfinite(state[:, [3, 4, 5, 9, 10, 11]]).all():
            raise ValueError('Invalid recorded 20 Hz policy IMU samples')
        imu_stamps = camera_stamps.copy()
        accel, gyro = state[:, 3:6], state[:, 9:12]
    # Snap shared ticks to the exact stored exposure times, even if their
    # float64 representations differ from tick/rate by one machine epsilon.
    if imu_mode == PHYSICS_IMU:
        imu_stamps[::TICKS_PER_FRAME] = camera_stamps
    if any(file_hash(path) != source_hashes[path.name] for path in (data_path, qa_path)):
        raise ValueError('Source episode changed during export')

    metadata = {
        'schema': SCHEMA,
        'route_id': episode.name,
        'source_sha256': source_hashes,
        'camera_hz': CONTROL_HZ,
        'imu_hz': PHYSICS_HZ if imu_mode == PHYSICS_IMU else CONTROL_HZ,
        'imu_mode': imu_mode,
        'sensor_provenance': (
            'synthetic from native-rate simulator physics' if imu_mode == PHYSICS_IMU
            else 'archived simulator policy IMU samples'),
        'noise_model': ({
            'seed': seed, 'accel_bias_std_m_s2': .025, 'accel_white_std_m_s2': .055,
            'accel_quantization_m_s2': .01, 'gyro_bias_std_rad_s': .004,
            'gyro_white_std_rad_s': .007, 'gyro_quantization_rad_s': .001,
        } if imu_mode == PHYSICS_IMU else None),
        'camera_frames': frame_count,
        'imu_samples': len(imu_stamps),
        'camera_model': 'pinhole',
        'distortion_coefficients': [0., 0., 0., 0.],
        'gravity_world_m_s2': GRAVITY_WORLD.tolist(),
        'body_axes': 'forward-left-up',
        'camera_axes': 'right-down-forward',
        'truth_usage': 'scoring-only',
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.vio-capture-', dir=output.parent) as temp:
        stage = Path(temp) / 'capture'
        stage.mkdir()
        np.savez(stage / 'sensors.npz', camera_timestamps_s=camera_stamps,
                 slam_frame_jpeg_bytes=encoded, slam_frame_jpeg_offsets=offsets,
                 imu_timestamps_s=imu_stamps, accel_body_m_s2=accel, gyro_body_rad_s=gyro,
                 camera_matrix=np.asarray(camera_metadata()['matrix']), T_body_camera=extrinsic,
                 image_size_hw=np.array([SLAM_IMAGE_SIZE, SLAM_IMAGE_SIZE]))
        np.savez(stage / 'truth.npz', camera_timestamps_s=camera_stamps,
                 T_world_camera=body_poses @ extrinsic)
        (stage / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        stage.rename(output)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path, help='Recorded episode directory containing data.npz and qa.npz')
    parser.add_argument('output', type=Path, help='New output directory outside the episode')
    parser.add_argument('--imu-mode', choices=(PHYSICS_IMU, POLICY_IMU), default=PHYSICS_IMU)
    parser.add_argument('--seed', type=int, default=750061, help='Noise seed for the 240 Hz synthetic IMU')
    args = parser.parse_args()
    try:
        metadata = export_episode(args.episode, args.output, imu_mode=args.imu_mode, seed=args.seed)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'Export failed: {exc}\n')
    print(json.dumps(metadata))


if __name__ == '__main__':
    main()
