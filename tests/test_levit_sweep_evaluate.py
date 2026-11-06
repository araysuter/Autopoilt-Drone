import json
import numpy as np
import pytest
from drone_nav import levit_sweep_evaluate as ev


def completed(suite='all', score=100):
    return [{**case, 'complete': True, 'score': score, 'status': 'success',
             'disturbance_applied': case['suite'] == 'recovery'} for case in ev.registered_plan(suite)]


def test_registration_and_weighting():
    nav, recovery = ev.registered_plan('nav'), ev.registered_plan('recovery')
    assert len(nav) == 20 and [r['seed'] for r in nav] == list(range(1300000,1300020))
    assert len(recovery) == 60 and len({r['seed'] for r in recovery}) == 60
    assert {r['family'] for r in nav} == {r['family'] for r in recovery}
    rows = completed()
    for row in rows:
        row['score'] = 100 if row['suite'] == 'nav' else 10
    summary = ev.summarize(rows)
    assert summary['complete'] and summary['composite_score'] == 73
    assert ev.summarize(rows[:-1])['composite_score'] is None
    assert ev.summarize(completed('nav'), 'nav')['composite_score'] is None
    rows[-1]['complete'] = False
    assert ev.summarize(rows)['recovery_score'] is None
    with pytest.raises(ValueError):
        ev.summarize(completed()+completed()[:1])


def test_scoring_collision_precedence():
    assert ev.score_outcome({'collision': True, 'success': True}) == ('collision',0)
    assert ev.score_outcome({'out_of_bounds': True, 'success': True}) == ('exit',10)
    assert ev.score_outcome({'success': True}) == ('success',100)
    assert ev.score_outcome({'out_of_bounds': True}) == ('exit',10)
    assert ev.score_outcome({}) == ('timeout',5)


def test_preflight_requires_full_successful_registered_suite(monkeypatch):
    monkeypatch.setattr(ev, 'evaluator_identity', lambda: {'source':'fixed'})
    value = {'version': ev.VERSION, 'mode': 'expert', 'source_hashes': {'source':'fixed'},
             'flights': completed('recovery')}
    ev.validate_preflight(value)
    value['flights'][0]['disturbance_applied'] = False
    with pytest.raises(ValueError, match='infeasible'):
        ev.validate_preflight(value)
    value['flights'][0]['disturbance_applied'] = True
    value['flights'][0]['status'] = 'timeout'
    with pytest.raises(ValueError, match='infeasible'):
        ev.validate_preflight(value)


class FakeEnv:
    def reset(self, **kwargs):
        self.i = 0
        self.raw = np.zeros(20)
        return self.observation()
    def observation(self):
        return {'timestamp': self.i/20, 'frame_timestamp': self.i/20,
                'previous_action': np.zeros(4)}
    def step(self, action):
        self.i += 1
        return self.observation(), 0, self.i == 42, False, {'success': self.i == 42}


def test_rollout_disturbance_preserves_predictor_state_and_timestamps(monkeypatch):
    env = FakeEnv()
    seen, disturbances = [], []
    def perturb(env, kind):
        disturbances.append((env.i, kind))
        return env.observation()
    monkeypatch.setattr(ev, 'perturb', perturb)
    def predict(obs):
        seen.append(obs['timestamp'])
        return np.zeros(4)
    row = ev.rollout(env, ev.registered_plan('recovery')[0], predict, deadline=1, clock=lambda:0)
    assert row['score'] == 100 and row['complete'] and row['disturbance_applied']
    assert disturbances == [(40,'low-altitude')]
    assert seen == [i/20 for i in range(42)]
    row = ev.rollout(env, ev.registered_plan('nav')[0], predict, deadline=0, clock=lambda:0)
    assert row['complete'] is False and row['score'] is None


def test_real_disturbance_refreshes_raw_camera_without_advancing_time():
    pytest.importorskip('pybullet')
    from drone_nav.attitude_sim import AttitudeEnv
    from drone_nav.attitude_contract import normalized_action
    with AttitudeEnv(initial_position_jitter=0, initial_yaw_jitter=0) as env:
        env.reset(seed=1600000, family=ev.DIVERSE_FAMILIES[0])
        hover = normalized_action([0,0,0,env.hover_fraction])
        for _ in range(40):
            env.step(hover)
        previous, integral = env.previous_action.copy(), env.integral_attitude.copy()
        obs = ev.perturb(env, 'low-altitude')
        assert obs['timestamp'] == obs['frame_timestamp'] == 2
        assert env.raw[2] == pytest.approx(.65)
        assert env.raw[12] == pytest.approx(-.15)
        np.testing.assert_array_equal(previous, env.previous_action)
        np.testing.assert_array_equal(integral, env.integral_attitude)
        np.testing.assert_allclose(obs['state'][-1], .65)
        assert obs['episode_start'] is False
