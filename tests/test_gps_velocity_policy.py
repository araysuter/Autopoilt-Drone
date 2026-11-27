"""Verify the opt-in simulator velocity inputs on the actual recurrent policy."""
import pytest
import torch

from drone_nav import real_slam_model as policies
from drone_nav import simulator_goal_velocity, simulator_gps
from tests.test_slam_model import TinyBackbone


@pytest.mark.parametrize('size', [96, 224])
def test_velocity_parent_transfer_sequence_and_restore(size, monkeypatch):
    torch.manual_seed(17)
    parent = policies.RecoveryPolicy(backbone=TinyBackbone())
    saved = dict(metadata=parent.metadata(), model=parent.state_dict(), trained=True, epoch=5)
    old = policies.RealSlamPolicy(map_size=size, gps_goal=True, backbone=TinyBackbone()).eval()
    new = policies.RealSlamPolicy(map_size=size, goal_velocity=True, backbone=TinyBackbone()).eval()
    for model in (old, new):
        policies.load_warmstart(model, saved)
    assert new.gps_goal and new.metadata()['state_dim'] == 15
    assert new.metadata()['state_order'][:13] == old.metadata()['state_order']
    assert new.metadata()['state_order'][13:] == list(simulator_goal_velocity.FIELDS)
    images = torch.randint(256, (1, 2, 224, 224, 3), dtype=torch.uint8)
    maps = torch.zeros(1, 2, 3, size, size, dtype=torch.uint8)
    states = torch.randn(1, 2, 15)
    expected, hidden = old.sequence(images, states[..., :13], maps)
    actual, new_hidden = new.sequence(images, states, maps)
    assert torch.equal(actual, expected) and torch.equal(new_hidden, hidden)
    actual.sum().backward()
    assert (new.velocity_projection.weight.grad.abs().sum(dim=0) > 0).all()
    with pytest.raises(ValueError):
        new.sequence(images, states[..., :13], maps)

    identity = dict(map_size=size, model_contract=new.metadata()['model_contract'],
                    goal_sensor=simulator_gps.identity(), goal_velocity_sensor=simulator_goal_velocity.identity())
    policy_type = policies.RealSlamPolicy
    monkeypatch.setattr(policies, 'RealSlamPolicy',
                        lambda **kwargs: policy_type(backbone=TinyBackbone(), **kwargs))
    with pytest.raises(ValueError, match='velocity'):
        policies.policy_from_identity(dict(identity, goal_velocity_sensor={}))
    with pytest.raises(ValueError, match='GPS'):
        policies.policy_from_identity(dict(identity, goal_sensor={}))
    restored = policies.policy_from_identity(identity)
    restored.load_state_dict(new.state_dict(), strict=True)
    assert restored.goal_velocity


def test_flight_uses_velocity_at_camera_exposure(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import numpy as np
    from drone_nav import real_slam_evaluation as evaluation

    raw = np.zeros(20)
    raw[10:12] = [-2., 3.]
    observation = dict(timestamp=0., frame_timestamp=0., frame=np.zeros((224, 224, 3), np.uint8))
    received = []

    def step(action):
        raw[10:12] = [9., 9.]
        return dict(timestamp=.05), 0., False, True, dict(success=False, collision=False, goal_hold_steps=0)

    def act(frame, state, raster):
        received.append(state.copy())
        return np.zeros(3)

    env = SimpleNamespace(reset_case=lambda _: observation, step=step, raw=raw, goal=np.array([2., 0., 0.]),
                          slam_frame=None, max_steps=1)
    monkeypatch.setattr(evaluation, 'PolicyInertialState', lambda _: SimpleNamespace(update=lambda _: np.zeros(13)))
    vision = SimpleNamespace(status='lost', map_lineage=None, raster=np.zeros((3, 224, 224), np.uint8))
    result = evaluation.fly({}, act, env=env, goal_velocity=True, guard=lambda: None,
                            slam_factory=lambda _: nullcontext(SimpleNamespace(update=lambda *args: vision)))
    np.testing.assert_array_equal(received[0][13:], [-2., 3.])
    assert result['trace'][0]['goal_velocity'] == dict(zip(simulator_goal_velocity.FIELDS, [-2., 3.]))
