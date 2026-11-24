from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

from drone_nav.goal_estimator import GoalEstimator
from drone_nav.real_slam_cache import EpisodeCache
from drone_nav.real_slam_data import (GROUND_GOAL_DATA_CONTRACT, LIVE_GOAL_DATA_CONTRACT, load_episode,
                                     retain_prepared_ground_goal_state, signature)
from drone_nav.visual_slam import VisualSlamFrame


@pytest.fixture
def archive(tmp_path):
    data, qa = tmp_path / 'data.npz', tmp_path / 'qa.npz'
    stamps = np.arange(5) / 20
    states = np.zeros((5, 13), np.float32)
    states[:, :3] = [5, 2, 0.4]
    states[:, 5] = 9.81
    states[:, 11] = 0.3
    maps = np.zeros((5, 3, 224, 224), np.uint8)
    statuses = np.array(['initializing', 'tracked', 'lost', 'tracked', 'tracked'])
    positions = np.full((5, 3), np.nan, dtype=np.float32)
    rotations = np.full((5, 3, 3), np.nan, dtype=np.float32)
    tracked = statuses == 'tracked'
    positions[tracked] = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    rotations[tracked] = np.eye(3)
    lineages = np.array([-1, 0, -1, 0, 1], np.int32)
    arrays = dict(timestamps=stamps, slam_camera_position=positions,
                  slam_camera_rotation=rotations, slam_map_lineage=lineages)
    np.savez(qa, **arrays)
    np.savez(data, frames=np.zeros((5, 224, 224, 3), np.uint8), state=states, slam_raster=maps,
             actions=np.zeros((5, 3), np.float32), timestamps=stamps, slam_status=statuses)
    record = dict(path=data, signature=signature(data), qa_path=qa, qa_signature=signature(qa),
                  dataset_contract=LIVE_GOAL_DATA_CONTRACT, camera_pitch_deg=-20., n=5, tracked_frames=3)
    return record, states, maps, statuses, arrays


def test_legacy_and_live_goal_inputs_share_archived_sensors(archive):
    record, states, maps, statuses, arrays = archive
    estimator = GoalEstimator(states[0, :3], camera_pitch_deg=record['camera_pitch_deg'])
    expected = []
    for index, stamp in enumerate(arrays['timestamps']):
        tracked = statuses[index] == 'tracked'
        vision = VisualSlamFrame(maps[index], arrays['slam_camera_position'][index] if tracked else None,
                                 arrays['slam_camera_rotation'][index] if tracked else None,
                                 statuses[index], 0, 0, 0., int(arrays['slam_map_lineage'][index]))
        expected.append(estimator.update_state(stamp, states[index], vision))
    converted = load_episode(record)['state'].numpy()
    np.testing.assert_array_equal(converted, expected)
    np.testing.assert_allclose(converted[:, 12], np.linalg.norm(converted[:, :3], axis=1))
    assert converted[2, 8] == 0.0  # No calibrated fix before this tracking loss.
    preserved = [3, 4, 5, 6, 7, 9, 10, 11]
    np.testing.assert_array_equal(converted[:, preserved], states[:, preserved])
    np.testing.assert_array_equal(load_episode(dict(record, dataset_contract=None))['state'].numpy(), states)
    assert signature(record['path']) == record['signature']
    assert signature(record['qa_path']) == record['qa_signature']


def test_archive_alignment_and_cache_qa_fingerprint(archive):
    record, _, _, _, arrays = archive
    cache = EpisodeCache([record], map_size=96, budget_bytes=10_000_000)
    cache.get(record)
    np.savez(record['qa_path'], **dict(arrays, timestamps=arrays['timestamps'][::-1]))
    with pytest.raises(ValueError, match='input changed'):
        cache.get(record)
    with pytest.raises(ValueError, match='misaligned Stella pose'):
        load_episode(dict(record, qa_signature=signature(record['qa_path'])))


def test_ground_goal_replays_registered_jpeg_exposures(archive, monkeypatch):
    from drone_nav import goal_estimator
    from drone_nav.catalog_collection import camera_metadata

    record, states, _, statuses, arrays = archive
    camera = camera_metadata(448)
    payloads, expected_rgb = [], []
    for index in range(record['n']):
        buffer = BytesIO()
        Image.new('RGB', (448, 448), color=(20 * index, 100, 150)).save(buffer, format='JPEG')
        payloads.append(buffer.getvalue())
        with Image.open(buffer) as encoded:
            expected_rgb.append(np.array(encoded.convert('RGB')))

    with np.load(record['path'], allow_pickle=False) as data:
        fields = dict(data)
    fields.update(slam_frame_jpeg_bytes=np.frombuffer(b''.join(payloads), np.uint8),
                  slam_frame_jpeg_offsets=np.r_[0, np.cumsum(list(map(len, payloads)), dtype=np.int64)])
    np.savez(record['path'], **fields)
    record.update(dataset_contract=GROUND_GOAL_DATA_CONTRACT, signature=signature(record['path']),
                  ground_camera_json=json.dumps(camera))

    seen = []

    class Ground:
        def __init__(self, target, *, camera_metadata, launch_body_height_m):
            np.testing.assert_array_equal(target, states[0, :3])
            assert camera_metadata == camera
            assert launch_body_height_m == goal_estimator.ground_launch_height(target)

        def update_state(self, stamp, state, slam_frame, *, rgb):
            index = len(seen)
            np.testing.assert_array_equal(rgb, expected_rgb[index])
            np.testing.assert_array_equal(state, states[index])
            if statuses[index] == 'tracked':
                np.testing.assert_array_equal(slam_frame.position, arrays['slam_camera_position'][index])
                np.testing.assert_array_equal(slam_frame.rotation, arrays['slam_camera_rotation'][index])
                assert slam_frame.map_lineage == arrays['slam_map_lineage'][index]
            else:
                assert slam_frame is None
            seen.append(stamp)
            # Ground rejection supplied by the live estimator must pass through.
            return goal_estimator.state_with_goal(state, np.zeros(4, np.float32))

    monkeypatch.setattr(goal_estimator, 'GroundGoalEstimator', Ground)
    episode = load_episode(record, map_size=96)
    out = episode['state'].numpy()
    np.testing.assert_array_equal(seen, arrays['timestamps'])
    assert not np.any(out[:, [0, 1, 2, 8, 12]])
    retain_prepared_ground_goal_state(record, episode)
    cache = EpisodeCache([record], map_size=96, budget_bytes=10_000_000)
    np.testing.assert_array_equal(cache.get(record)['state'].numpy(), out)
    assert len(seen) == record['n']
    record['qa_path'].write_bytes(b'changed')
    with pytest.raises(ValueError, match='input changed'):
        cache.get(record)
