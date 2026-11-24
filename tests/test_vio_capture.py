"""Regression checks for time, frame transforms, and sensor provenance."""

import hashlib
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

from drone_nav.vio_capture import export_episode, physics_imu, world_from_body


@pytest.fixture
def episode(tmp_path):
    episode = tmp_path / 'episode'
    episode.mkdir()
    frames = []
    for color in ('red', 'green', 'blue'):
        buffer = BytesIO()
        Image.new('RGB', (448, 448), color).save(buffer, format='JPEG')
        frames.append(buffer.getvalue())
    encoded = np.frombuffer(b''.join(frames), dtype=np.uint8)
    offsets = np.r_[0, np.cumsum([len(frame) for frame in frames])]
    stamps = np.arange(len(frames)) / 20.
    state = np.arange(13 * len(frames), dtype=np.float32).reshape(-1, 13)
    physics = np.zeros((12 * len(frames) + 1, 20))
    physics[:, 2] = 1.
    # Body +X points along world +Y.
    physics[:, 5:7] = np.sqrt(.5)
    seconds = np.arange(len(physics)) / 240.
    physics[:, 1] = seconds**2
    physics[:, 11] = 2 * seconds
    physics[:, 14] = .75
    np.savez(episode / 'data.npz', timestamps=stamps, state=state,
             slam_frame_jpeg_bytes=encoded, slam_frame_jpeg_offsets=offsets)
    np.savez(episode / 'qa.npz', timestamps=stamps, physics_state=physics)
    return episode


def test_native_imu_and_camera_are_aligned(episode, tmp_path):
    output = tmp_path / 'export'
    hashes = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in episode.iterdir()}
    metadata = export_episode(episode, output)
    assert metadata['source_sha256'] == hashes
    assert metadata['imu_hz'] == 240
    assert metadata['imu_samples'] == 25
    assert metadata['truth_usage'] == 'scoring-only'
    assert hashes == {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in episode.iterdir()}
    with np.load(output / 'sensors.npz') as sensors, np.load(output / 'truth.npz') as truth:
        stamps = sensors['camera_timestamps_s']
        np.testing.assert_array_equal(sensors['imu_timestamps_s'][::12], stamps)
        np.testing.assert_allclose(np.diff(sensors['imu_timestamps_s']), 1/240)
        np.testing.assert_array_equal(truth['camera_timestamps_s'], stamps)
        np.testing.assert_allclose(sensors['accel_body_m_s2'][0], [0, 0, 9.8], atol=.2)
        np.testing.assert_allclose(sensors['accel_body_m_s2'][1:].mean(axis=0), [2, 0, 9.8], atol=.1)
        np.testing.assert_allclose(sensors['gyro_body_rad_s'].mean(axis=0), [.75, 0, 0], atol=.02)
        assert 'T_world_camera' not in sensors.files
        camera = sensors['T_body_camera']
        assert np.linalg.det(camera[:3, :3]) == pytest.approx(1.)
        np.testing.assert_allclose(camera[:3, 3], [.06, 0., .025])
        np.testing.assert_allclose(camera[:3, 0], [0., -1., 0.])
        np.testing.assert_allclose(camera[:3, 2], [np.cos(np.deg2rad(20)), 0., -np.sin(np.deg2rad(20))])
        np.testing.assert_allclose(truth['T_world_camera'][1, :3, 3], [0, .06 + stamps[1]**2, 1.025],
                                   atol=1e-12)
        with np.load(episode / 'data.npz') as data:
            np.testing.assert_array_equal(sensors['slam_frame_jpeg_bytes'], data['slam_frame_jpeg_bytes'])
            np.testing.assert_array_equal(sensors['slam_frame_jpeg_offsets'], data['slam_frame_jpeg_offsets'])


def test_archived_policy_imu_is_unchanged(episode, tmp_path):
    output = tmp_path / 'export'
    assert export_episode(episode, output, imu_mode='policy-20hz')['imu_hz'] == 20
    with np.load(output / 'sensors.npz') as sensors, np.load(episode / 'data.npz') as data:
        np.testing.assert_array_equal(sensors['accel_body_m_s2'], data['state'][:, 3:6])
        np.testing.assert_array_equal(sensors['gyro_body_rad_s'], data['state'][:, 9:12])
        np.testing.assert_array_equal(sensors['imu_timestamps_s'], data['timestamps'])


def test_future_physics_cannot_change_prior_imu_samples(episode):
    with np.load(episode / 'qa.npz') as qa:
        physics = qa['physics_state']
    rotations = world_from_body(physics[:, 3:7])
    prefix = physics_imu(physics[:12], rotations[:12], 750061)
    entire = physics_imu(physics, rotations, 750061)
    for prior, longer in zip(prefix, entire):
        np.testing.assert_array_equal(prior, longer[:len(prior)])


def test_incomplete_trace_is_rejected(episode, tmp_path):
    qa_path = episode / 'qa.npz'
    with np.load(qa_path) as qa:
        stamps = qa['timestamps']
        truncated = qa['physics_state'][:-1]
    np.savez(qa_path, timestamps=stamps, physics_state=truncated)
    output = tmp_path / 'incomplete'
    with pytest.raises(ValueError, match='full 240 Hz physics trace'):
        export_episode(episode, output)
    assert not output.exists()
