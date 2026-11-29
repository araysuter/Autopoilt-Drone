import numpy as np
import pytest
from drone_nav.simulator_input_ablation import MODES, inputs


@pytest.mark.parametrize('mode', MODES)
def test_policy_visible_channels(mode):
    privileged = mode in ('full', 'blank-map')
    state = np.arange(1, 20 if privileged else 14, dtype=np.float32)
    raster = np.ones((3, 96, 96), np.uint8)
    observed, image = inputs(mode, state, raster)
    assert observed.shape == (19,)
    assert (image == (0 if mode == 'blank-map' else 1)).all()
    if privileged:
        np.testing.assert_array_equal(observed, state)
    else:
        assert (observed[13:] == 0).all() and observed[8] == 0
        np.testing.assert_array_equal(observed[3:8], state[3:8])
        np.testing.assert_array_equal(observed[9:12], state[9:12])
        for i in (0, 1, 2, 12):
            assert observed[i] == (state[i] if mode == 'stella-goal' else 0)
        with pytest.raises(ValueError):
            inputs(mode, np.ones(19), raster)


@pytest.mark.parametrize('mode', MODES)
def test_flight_selects_only_registered_sensors(monkeypatch, mode):
    import torch
    from drone_nav import simulator_input_ablation as ablation

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def initial_state(self, batch):
            return None

        def forward(self, image, state, raster, hidden):
            assert torch.is_inference_mode_enabled() and state.shape == (1, 19)
            assert bool(raster.any()) == (mode != 'blank-map')
            return torch.zeros(1, 3), None

    class FakeEnv:
        def __init__(self, **kwargs):
            pass

        def close(self):
            pass

    def fake_fly(case, act, **kw):
        privileged = mode in ('full', 'blank-map')
        assert all(kw[k] == privileged for k in ('gps_goal', 'goal_velocity', 'goal_history'))
        assert kw['live_goal'] == (mode == 'stella-goal')
        act(np.zeros((224, 224, 3), np.uint8), np.ones(19 if privileged else 13, np.float32),
            np.ones((3, 96, 96), np.uint8))
        return dict(trace=[{}])

    monkeypatch.setattr(ablation, 'Full60Env', FakeEnv)
    monkeypatch.setattr(ablation, 'fly', fake_fly)
    episode = ablation.flight(FakeModel(), dict(scenario='baseline'), mode, None, 448)
    assert len(episode['trace'][0]['policy_observation']['state']) == 19


def test_openvins_requires_independent_validation_and_live_provider(monkeypatch, tmp_path):
    from drone_nav import openvins_goal_qualification as q
    from drone_nav.simulator_input_ablation import check_openvins

    with pytest.raises(ValueError, match='recorded states are diagnostic'):
        check_openvins(None)
    monkeypatch.setattr(q, 'score_validation', lambda _: {})
    monkeypatch.setattr(q, 'assess', lambda _: dict(passed=False, passed_routes=0))
    with pytest.raises(ValueError, match='0/4'):
        check_openvins(tmp_path)
    monkeypatch.setattr(q, 'assess', lambda _: dict(passed=True, passed_routes=4))
    with pytest.raises(ValueError, match='no live'):
        check_openvins(tmp_path)


def test_recorded_batch_uses_shared_rgb_maps_and_separate_histories():
    from drone_nav.openvins_action_diagnostic import predict_pair
    import torch

    class SmallPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
        def initial_state(self,n):
            return torch.zeros(n,3)
        def encode(self,x):
            return x.float()
        def encode_map(self,x):
            return x.float()
        def forward_encoded(self,v,state,m,hidden):
            acc = hidden + v + m + state[:,:3]
            return acc, acc

    visual = np.ones((18,3), np.uint8)
    state = np.ones((18,2,19), np.float32)
    state[:,1] *= 2
    actions = predict_pair(SmallPolicy(), visual, visual, state)
    np.testing.assert_array_equal(actions[-1], [[54]*3,[72]*3])
