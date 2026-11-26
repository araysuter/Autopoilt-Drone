from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from drone_nav import real_slam_evaluation, real_slam_model, simulator_gps
from tests.test_slam_model import TinyBackbone


def test_flight_and_recording_use_same_pre_action_coordinates(monkeypatch):
    goal = np.array([18., 0., 1.])
    raw = np.zeros(20)
    raw[2] = 1.
    base = np.arange(13, dtype=np.float32)
    calls = []
    xyz = [[0, 0, 1], [10, 0, 1], [19, 0, 1]]
    headings = [0., np.pi, 0.]
    velocity = [[0, 0, 0], [3, 4, 0], [0, 0, 0]]
    features = simulator_gps.gps_features(xyz, headings, velocity, goal)

    def obs(i):
        return dict(timestamp=i / 20, frame_timestamp=i / 20, frame=np.zeros((224, 224, 3), np.uint8))

    def step(action):
        i = len(calls)
        if i < len(xyz):
            raw[:3], raw[9], raw[10:13] = xyz[i], headings[i], velocity[i]
        return obs(i), 0., False, i == len(xyz), dict(success=False, collision=False, goal_hold_steps=0)

    def act(frame, received, raster):
        calls.append(received.copy())
        return np.zeros(3)

    env = SimpleNamespace(slam_size=448, slam_frame=None, reset_case=lambda _: obs(0),
                          step=step, raw=raw, goal=goal, max_steps=3)
    monkeypatch.setattr(real_slam_evaluation, 'PolicyInertialState', lambda _: SimpleNamespace(update=lambda _: base))
    vision = SimpleNamespace(status='lost', map_lineage=None, raster=np.zeros((3, 224, 224), np.uint8))
    result = real_slam_evaluation.fly({}, act, env=env, guard=lambda: None, map_size=96, gps_goal=True,
        slam_factory=lambda _: nullcontext(SimpleNamespace(update=lambda *args: vision)))
    np.testing.assert_allclose(features, [[18,0,0,0,18], [-8,0,0,5,8], [-1,0,0,0,1]], atol=1e-6)
    np.testing.assert_array_equal(np.asarray(calls)[:, simulator_gps.SLOTS], features)
    assert np.array_equal(base, np.arange(13))
    assert len(result['trace']) == 3


def test_left_up_axes_and_heading_wrap():
    args = ([2., 3., 1.], np.pi / 2, [0., 0., 5.], [4., 6., 3.])
    expected = [3., -2., 2., 0., np.sqrt(17.)]
    np.testing.assert_allclose(simulator_gps.gps_features(*args), expected, atol=1e-6)
    np.testing.assert_allclose(simulator_gps.gps_features(args[0], args[1] - 2*np.pi, *args[2:]), expected)
    with pytest.raises(ValueError):
        simulator_gps.gps_features(args[0], np.nan, *args[2:])


@pytest.mark.parametrize('size', (96, 224))
def test_gps_checkpoint_normalization_and_all_layers_trainable(monkeypatch, size):
    cls = real_slam_model.RealSlamPolicy
    monkeypatch.setattr(real_slam_model, 'RealSlamPolicy', lambda **kw: cls(backbone=TinyBackbone(), **kw))
    ident = dict(map_size=size, model_contract=simulator_gps.MODEL_CONTRACTS[size])
    with pytest.raises(ValueError, match='sensor identity'):
        real_slam_model.policy_from_identity(ident)
    model = real_slam_model.policy_from_identity(dict(ident, goal_sensor=simulator_gps.identity()))
    parent = real_slam_model.RecoveryPolicy(backbone=TinyBackbone())
    real_slam_model.load_warmstart(model, dict(metadata=parent.metadata(), trained=True, epoch=5, model=parent.state_dict()))
    for name, p in model.named_parameters():
        assert p.requires_grad and torch.equal(p, parent.state_dict()[name])
    assert [model.metadata()['state_order'][i] for i in simulator_gps.SLOTS] == list(simulator_gps.FIELDS)
    assert model.state_scale[list(simulator_gps.SLOTS)].tolist() == [4., 4., 2., 1., 4.]


def test_prepared_observation_reaches_loader_and_retains_actions(tmp_path):
    from drone_nav.prepare_gps_dataset import bind_records, digest
    from drone_nav.real_slam_data import load_episode, signature

    n = 3
    states = np.zeros((n, 13), np.float32)
    states[:, 0] = 18
    states[:, 5] = 9.81
    actions = np.eye(n, dtype=np.float32)
    arrays = dict(frames=np.zeros((n, 224, 224, 3), np.uint8), state=states, actions=actions,
                  timestamps=np.arange(n)/20, slam_status=np.array(['lost']*n),
                  slam_raster=np.zeros((n, 3, 224, 224), np.uint8))
    path = tmp_path/'data.npz'
    np.savez_compressed(path, **arrays)
    dataset = tmp_path/'train'
    dataset.mkdir()
    sidecar = dataset/'route.npy'
    gps = np.array([[18,0,0,0,18], [8,0,0,1,8], [-1,0,0,0,1]], dtype=np.float32)
    np.save(sidecar, gps)
    record = dict(route_id='route', path=path, signature=signature(path), n=n, tracked_frames=0,
                  sha256=digest(path), qa_sha256='q')
    entry = dict(sha256=digest(sidecar), n=n, data_sha256=record['sha256'], qa_sha256='q')
    index = dict(sources=dict(train=dict(manifest_sha256='m', episodes={'route':entry})))
    bind_records(tmp_path, index, 'train', [record], 'm')
    episode = load_episode(record, map_size=96)
    np.testing.assert_array_equal(episode['state'][:, list(simulator_gps.SLOTS)].numpy(), gps)
    np.testing.assert_array_equal(episode['actions'].numpy(), actions)
    assert episode['maps'].shape == (n, 3, 96, 96)
    np.save(sidecar, gps + 1)
    with pytest.raises(ValueError, match='provenance'):
        bind_records(tmp_path, index, 'train', [record], 'm')
