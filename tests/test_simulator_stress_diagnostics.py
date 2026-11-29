import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from drone_nav.simulator_stress_diagnostics import (
    APPEARANCE_SEEDS, CameraAppearance, appearance_flights, stop_reasons, supervisor_flight,
)


def test_each_supervisor_gate_uses_before_action_and_projected_state():
    bounds = (-2, 2, -2, 2)
    assert not stop_reasons((0, 0, 1), (0, 0, 0), (0, 0), bounds, np.inf)
    assert stop_reasons((1.7, 0, 1), (.5, 0, 0), (0, 0), bounds, np.inf) == ['geofence']
    assert stop_reasons((1.7, 0, 1), (0, 0, 0), (.5, 0), bounds, np.inf) == ['geofence']
    assert stop_reasons((0, 0, 1.30), (0, 0, .4), (0, 0), bounds, .18) == [
        'altitude', 'local_obstacle',
    ]


def test_appearance_uses_fresh_controls_and_preserves_launch_and_timestamps(monkeypatch):
    calls = []
    actors = []

    class Env:
        Image = Image
        scene = object()
        raw = np.zeros(20)
        goal = np.ones(3)

        def reset_case(self, case):
            self.slam_frame = np.full((448, 448, 3), 120, dtype=np.uint8)
            return dict(timestamp=0., frame_timestamp=0., frame=self.slam_frame[::2, ::2])

        def close(self):
            calls.append('closed')

    def fake_fly(case, act, *, env, **kwargs):
        obs = env.reset_case(case)
        assert obs['timestamp'] == obs['frame_timestamp'] == 0
        assert obs['frame'].shape == (224, 224, 3)
        np.testing.assert_array_equal(obs['frame'], env.slam_frame[::2, ::2])
        actors.append(act)
        return {'status': 'success'}

    monkeypatch.setitem(sys.modules, 'drone_nav.real_slam_evaluation', SimpleNamespace(fly=fake_fly))
    monkeypatch.setitem(sys.modules, 'drone_nav.novel_scene_suite',
                        SimpleNamespace(geometry_sha256=lambda scene: 'geometry'))
    report = appearance_flights({}, act_factory=object, env_factory=Env,
                                slam_factory=None, guard=lambda: None)
    rows = report['rows']
    assert [row['appearance_seed'] for row in rows] == [None, *APPEARANCE_SEEDS]
    assert len({row['launch']['rgb_sha256'] for row in rows}) == 4
    assert len(set(actors)) == len(calls) == 4
    assert CameraAppearance.sample(APPEARANCE_SEEDS[0]) == CameraAppearance.sample(APPEARANCE_SEEDS[0])


def test_supervisor_abort_does_not_step_or_emit_a_policy_outcome(monkeypatch):
    raw = np.zeros(20)
    raw[2] = 1.
    events = []
    body = SimpleNamespace(DRONE_IDS=[2])
    env = SimpleNamespace(raw=raw, scene=SimpleNamespace(bounds=(-2, 2, -2, 2)),
                          steps=4, obstacle_ids=[9], aviary=body, client=0,
                          p=SimpleNamespace(getClosestPoints=lambda *a, **kw: [(None,) * 8 + (.15,)]),
                          close=lambda: events.append('closed'))

    def fake_fly(case, act, **kwargs):
        act(None, None, None)
        events.append('stepped')
        return {'status': 'success'}

    monkeypatch.setitem(sys.modules, 'drone_nav.real_slam_evaluation', SimpleNamespace(fly=fake_fly))
    monkeypatch.setitem(sys.modules, 'drone_nav.velocity_control',
                        SimpleNamespace(physical_velocity_action=lambda action: action,
                                        heading_to_world=lambda xy, yaw: xy))
    report = supervisor_flight({}, lambda *args: np.zeros(3), env_factory=lambda: env,
                               slam_factory=None, guard=lambda: None)
    assert report['flight'] is None
    assert report['intervention']['reasons'] == ['local_obstacle']
    assert report['intervention']['step'] == 4
    assert events == ['closed']
