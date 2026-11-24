"""Keep the new goal observation explicit across model and simulator boundaries."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from drone_nav import real_slam_evaluation as evaluation
from drone_nav import real_slam_model as policies
from tests.test_slam_model import TinyBackbone


@pytest.mark.parametrize('size', [96, 224])
def test_goal_contract_is_required_for_restore(monkeypatch, size):
    policy_type = policies.RealSlamPolicy
    monkeypatch.setattr(policies, 'RealSlamPolicy',
                        lambda **kwargs: policy_type(backbone=TinyBackbone(), **kwargs))
    monkeypatch.setattr(policies, 'estimator_identity', lambda ground: {'contract': 'ground' if ground else 'expected'})
    legacy = policies.policy_from_identity(dict(map_size=size, model_contract=policies.MODEL_CONTRACTS[size]))
    identity = dict(map_size=size, model_contract=policies.LIVE_GOAL_MODEL_CONTRACTS[size])
    with pytest.raises(ValueError, match='goal estimator'):
        policies.policy_from_identity(identity)
    live = policies.policy_from_identity(dict(identity, goal_estimator={'contract': 'expected'}))
    ground_identity = dict(identity, model_contract=policies.GROUND_MODEL_CONTRACTS[size])
    with pytest.raises(ValueError, match='goal estimator'):
        policies.policy_from_identity(dict(ground_identity, goal_estimator={'contract': 'expected'}))
    ground = policies.policy_from_identity(dict(ground_identity, goal_estimator={'contract': 'ground'}))
    assert ground.live_goal and ground.ground_goal
    assert ground.metadata()['model_contract'] == policies.GROUND_MODEL_CONTRACTS[size]
    parent = policies.RecoveryPolicy(backbone=TinyBackbone())
    policies.load_warmstart(live, dict(metadata=parent.metadata(), trained=True, epoch=5, model=parent.state_dict()))
    assert all(p.requires_grad and torch.equal(p, parent.state_dict()[k]) for k, p in live.named_parameters())
    fields = live.metadata()['state_order']
    assert fields[:3] == ['remaining_forward_m', 'remaining_left_m', 'remaining_up_m']
    assert fields[8] == 'goal_estimate_valid' and fields[12] == 'remaining_distance_m'
    assert live.state_scale[8] == 1 and live.state_scale[12] == 4
    assert legacy.metadata()['state_order'] == list(policies.STATE_ORDER)


@pytest.mark.parametrize('live_goal', [True, False])
def test_live_flight_uses_current_sample_before_act(monkeypatch, live_goal):
    from contextlib import nullcontext

    def obs(step):
        return dict(timestamp=step / 20, frame_timestamp=step / 20, frame=np.zeros((224, 224, 3), np.uint8))

    goal = np.array([3., 4., 0.], np.float32)
    state = np.zeros(13, np.float32)
    state[:3] = goal
    state[5] = 9.81
    state[11] = 1.
    inertial = SimpleNamespace(mission_target=goal, update=lambda _: state)
    monkeypatch.setattr(evaluation, 'PolicyInertialState', lambda env: inertial)
    calls = []
    env = SimpleNamespace(slam_size=448, slam_frame=None, max_steps=2, reset_case=lambda case: obs(0),
                          raw=np.zeros(16), step=lambda action: (
                              obs(len(calls)), 0., len(calls) == 2, False,
                              dict(success=len(calls) == 2, collision=False, goal_hold_steps=0)))
    vision = SimpleNamespace(position=None, status='initializing', map_lineage=None,
                             raster=np.zeros(policies.MAP_SHAPE, np.uint8))

    def act(frame, received, raster):
        calls.append(received.copy())
        return np.zeros(3)
    result = evaluation.fly({}, act, env=env, slam_factory=lambda _: nullcontext(
        SimpleNamespace(update=lambda frame, stamp: vision)), guard=lambda: None, live_goal=live_goal)
    assert result['status'] == 'success' and len(calls) == 2
    if live_goal:
        assert calls[0][8] == 1 and np.isclose(calls[0][12], 5.)
        # No visual fix after launch: the estimate is masked before the next action.
        np.testing.assert_array_equal(calls[1][[0, 1, 2, 8, 12]], np.zeros(5))
        assert result['trace'][1]['goal_estimate']['distance_m'] == calls[1][12]
    else:
        np.testing.assert_array_equal(calls, [state, state])
        assert 'goal_estimate' not in result['trace'][1]


def test_checkpoint_cli_forwards_registered_full60_inputs(tmp_path, monkeypatch):
    import json
    from drone_nav import real_slam_async_flights, velocity_training

    checkpoint = tmp_path / 'epoch-005.pt'
    receipt = dict(epoch=5, checkpoint_sha256='b' * 64)
    checkpoint.with_suffix('.json').write_text(json.dumps(receipt))
    identity = dict(camera=dict(width=448), mapper_config={'seed': 1}, stella={'bridge': 'registered'})
    loads = []
    monkeypatch.setattr(velocity_training, 'strict_mps', lambda: None)
    monkeypatch.setattr(torch.mps, 'set_per_process_memory_fraction', lambda value: None)

    def load(path, checksum, epoch):
        loads.append((path, checksum, epoch))
        return 'model', identity

    monkeypatch.setattr(real_slam_async_flights, 'load_policy', load)
    monkeypatch.setattr(real_slam_async_flights, 'simulator_inputs', lambda args, ident: (['routes'], 'factory'))
    monkeypatch.setattr(evaluation, 'evaluate', lambda *args, **kwargs: (args, kwargs))
    output = tmp_path / 'eval.json'
    args, kw = evaluation.main(['--checkpoint', str(checkpoint), '--catalog', 'catalog', '--data', 'data',
                                '--bridge', 'bridge', '--vocabulary', 'vocabulary', '--output', str(output)])
    assert loads == [(checkpoint, 'b' * 64, 5)]
    assert args == ('model', ['routes'], output, 'b' * 64, 5)
    assert kw['slam_size'] == 448 and kw['mapper_config'] == identity['mapper_config']
    assert kw['engine_identity'] == identity['stella'] and kw['slam_factory'] == 'factory'


def test_ground_flight_forwards_both_synchronized_sensors(monkeypatch):
    from contextlib import nullcontext
    from drone_nav import goal_estimator

    state = np.zeros(13, np.float32)
    state[:3] = [2., 5., -.05]
    estimator_calls = []

    class CaptureGround:
        source = 'ground-only'

        def __init__(self, goal, *, camera_metadata, launch_body_height_m):
            np.testing.assert_array_equal(goal, state[:3])
            assert camera_metadata['width'] == 448
            assert launch_body_height_m == pytest.approx(1.047)

        def update_state(self, stamp, raw_state, vision, *, rgb):
            estimator_calls.append((stamp, vision, rgb))
            return goal_estimator.state_with_goal(raw_state, [2., 5., -.05, 1.])

    monkeypatch.setattr(goal_estimator, 'GroundGoalEstimator', CaptureGround)
    monkeypatch.setattr(evaluation, 'PolicyInertialState', lambda _: SimpleNamespace(
        mission_target=state[:3], update=lambda obs: state))
    exposure = np.zeros((448, 448, 3), np.uint8)
    vision = SimpleNamespace(raster=np.zeros(policies.MAP_SHAPE, np.uint8), status='lost', map_lineage=2)
    obs = dict(timestamp=0., frame_timestamp=0., frame=np.zeros((224, 224, 3), np.uint8))
    env = SimpleNamespace(slam_size=448, slam_frame=exposure, reset_case=lambda _: obs, max_steps=1,
                          raw=np.zeros(16), step=lambda _: (
                              dict(timestamp=.05), 0., False, True, dict(success=False, collision=False, goal_hold_steps=0)))
    result = evaluation.fly({}, lambda *args: np.zeros(3), ground_goal=True, env=env, guard=lambda: None,
                            slam_factory=lambda _: nullcontext(SimpleNamespace(update=lambda frame, stamp: vision)))
    stamp, received_vision, received_rgb = estimator_calls[0]
    assert stamp == 0. and received_vision is vision and received_rgb is exposure
    assert result['trace'][0]['goal_estimate']['source'] == 'ground-only'
