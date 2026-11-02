"""Bounded evaluator contract tests without torchvision or checkpoint downloads."""
import json
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from drone_nav.planner_evaluate import (MODEL_CONTRACT, evaluate_rollouts,
    family_for_seed, main, summarize, validate_checkpoint)


class Tracker:
    def set_plan(self, offsets, state):
        assert offsets.shape == (3, 3) and state.shape == (13,)

    def action(self, state, dt):
        assert dt == 1 / 80
        return np.zeros(4, dtype=np.float32)


class Env:
    def __init__(self, family, max_steps):
        self.family, self.max_steps, self.steps = family, max_steps, 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def obs(self):
        state = np.zeros(13, dtype=np.float32)
        state[0], state[-1] = 2, 1
        return {'frame': np.arange(224 * 224 * 3, dtype=np.uint8).reshape(224, 224, 3),
                'state': state, 'timestamp': self.steps / 80,
                'frame_timestamp': self.steps // 8 / 10, 'planner_due': self.steps % 8 == 0}

    def reset(self, seed):
        self.seed = seed
        return self.obs()

    def step(self, action):
        self.steps += 1
        return self.obs(), 0., False, self.steps == self.max_steps, {
            'success': False, 'collision': False, 'out_of_bounds': False,
            'altitude_violation': False, 'distance': 2., 'steps': self.steps,
            'simulation_time': self.steps / 80}


def predict(frame, state):
    assert frame.shape == (224, 224, 3) and state.shape == (13,)
    return np.zeros((3, 3), dtype=np.float32)


def run(**kwargs):
    defaults = dict(env_factory=Env, tracker_factory=Tracker,
                    expert=lambda env: np.zeros((3, 3)), start_seed=20000,
                    episodes=6, max_steps=17)
    defaults.update(kwargs)
    return evaluate_rollouts(predict, **defaults)


def test_mixed_seeds_all_families_and_separate_modes():
    result = run(modes=('normal', 'blank', 'shuffle'))
    assert result['status'] == 'complete'
    assert result['completed_episodes'] == 18
    assert set(result['summary_by_family']) == {'grove', 'yard', 'slalom'}
    for family in result['summary_by_family'].values():
        assert all(mode['completed_episodes'] == 2 for mode in family.values())
    assert all(row['planner_inferences'] == 3 for row in result['episodes'])
    assert all(row['steps'] == 17 for row in result['episodes'])
    json.dumps(result, allow_nan=False)


def test_student_receives_only_camera_and_state_and_ablation_deterministic():
    seen = []
    def student(frame, state):
        seen.append(frame.copy())
        frame.fill(0)  # Mutating a predictor input cannot alter the simulator observation.
        state.fill(0)
        return np.zeros((3, 3))
    result = evaluate_rollouts(student, env_factory=Env, tracker_factory=Tracker,
        expert=lambda env: pytest.fail('Student must never call privileged teacher'),
        episodes=1, max_steps=1, modes=('normal', 'blank', 'shuffle'))
    original = Env('grove', 1).obs()['frame']
    np.testing.assert_array_equal(seen[0], original)
    assert not seen[1].any()
    assert not np.array_equal(seen[2], original)
    expected = original.reshape(-1, 3)[np.random.default_rng(20000 + 87191).permutation(224 * 224)]
    np.testing.assert_array_equal(seen[2].reshape(-1, 3), expected)
    assert result['summary']['normal']['completed_episodes'] == 1


def test_wall_budget_partial_does_not_report_completed_failure():
    # Budget expires after episode start and before the first controller update.
    ticks = iter((0., 0., 0., 2., 2., 2.))
    result = run(max_seconds=1, clock=lambda: next(ticks))
    assert result['status'] == 'partial'
    assert result['stop_reason'] == 'wall_time_budget'
    assert result['completed_episodes'] == 0
    assert result['episodes'][0]['complete'] is False
    assert result['episodes'][0]['steps'] == 0
    assert result['summary']['normal']['success'] is None
    assert result['summary']['normal']['partial_episodes'] == 1
    assert result['summary_by_family']['grove']['normal']['started_episodes'] == 0


def test_budget_expired_before_first_episode_retains_empty_family_summary():
    ticks = iter((0., 2., 2.))
    result = run(max_seconds=1, clock=lambda: next(ticks))
    assert result['episodes'] == []
    assert result['status'] == 'partial'
    assert result['summary']['normal']['success'] is None


def test_teacher_labelled_separately_and_never_invokes_student():
    with patch('drone_nav.planner_evaluate.np.random.default_rng', wraps=np.random.default_rng):
        result = run(teacher=True, episodes=1)
    assert result['evaluation_kind'] == 'simulator_teacher_preview'
    assert result['modes'] == ['teacher']


def test_checkpoint_rejects_missing_or_mismatched_metadata_and_seed_overlap():
    expected = {'camera_hz': 10, 'tracker_hz': 80, 'physics_hz': 240, 'image_size': 224}
    saved = {'model_contract': MODEL_CONTRACT, 'environment_metadata': expected.copy(),
             'train_scene_seeds': [0, 1], 'validation_scene_seeds': [10000]}
    assert validate_checkpoint(saved, expected, [20000])['overlap'] == []
    for seed in (0, 10000):
        with pytest.raises(ValueError, match='overlap'):
            validate_checkpoint(saved, expected, [seed])
    with pytest.raises(ValueError, match='environment metadata mismatch'):
        validate_checkpoint(saved, {**expected, 'camera_hz': 20}, [20000])
    with pytest.raises(ValueError, match='environment_metadata'):
        validate_checkpoint({**saved, 'environment_metadata': None}, expected, [20000])
    with pytest.raises(ValueError, match='declare'):
        validate_checkpoint({**saved, 'validation_scene_seeds': None}, expected, [20000])
    with pytest.raises(ValueError, match='model contract'):
        validate_checkpoint({**saved, 'model_contract': 'old'}, expected, [20000])


def test_output_never_overwrites(tmp_path):
    output = tmp_path / 'existing.json'
    output.write_text('preserve')
    with pytest.raises(SystemExit):
        main(['--teacher', '--output', str(output)])
    assert output.read_text() == 'preserve'


def test_observed_cadence_and_camera_alignment_are_checked():
    class StaleCamera(Env):
        def obs(self):
            observation = super().obs()
            observation['frame_timestamp'] -= .1
            return observation
    with pytest.raises(ValueError, match='fresh aligned'):
        run(env_factory=StaleCamera, episodes=1)
    class WrongPhysics(Env):
        dt, substeps = 1 / 120, 3
    with pytest.raises(ValueError, match='physics settings'):
        run(env_factory=WrongPhysics, episodes=1)
    class WrongTracker(Env):
        def obs(self):
            observation = super().obs()
            observation['timestamp'] = self.steps / 79
            return observation
    with pytest.raises(ValueError, match='tracker cadence'):
        run(env_factory=WrongTracker, episodes=1)


def test_real_physics_cadence_bounded():
    pytest.importorskip('pybullet')
    pytest.importorskip('gym_pybullet_drones')
    from drone_nav.planner_sim import PlannerEnv, WaypointTracker, expert_waypoints
    result = evaluate_rollouts(predict, env_factory=PlannerEnv, tracker_factory=WaypointTracker,
        expert=expert_waypoints, environment='grove', start_seed=20000, episodes=1, max_steps=9)
    assert result['status'] == 'complete'
    row = result['episodes'][0]
    assert row['planner_inferences'] == 2
    assert row['steps'] == 9
    assert row['simulation_time'] == pytest.approx(9 / 80)


def test_optional_video_spectator_does_not_step_or_mutate_simulator(tmp_path):
    pytest.importorskip('pybullet')
    pytest.importorskip('gym_pybullet_drones')
    from drone_nav.planner_sim import PlannerEnv
    from drone_nav.planner_evaluate import EvaluationVideo
    frames = []
    def writer(*args, **kwargs):
        frame = yield
        while True:
            frames.append(frame.copy())
            frame = yield
    with patch.dict(sys.modules, {'imageio_ffmpeg': SimpleNamespace(write_frames=writer)}):
        video = EvaluationVideo(tmp_path / 'actual.mp4', teacher=True)
        with PlannerEnv(family='grove', max_steps=9) as env:
            observation = env.reset(20000)
            raw = env.raw.copy()
            original_frame = observation['frame'].copy()
            video(env, observation, np.zeros(4), None)
            assert env.steps == env._ticks == 0
            np.testing.assert_array_equal(raw, env.raw)
            np.testing.assert_array_equal(original_frame, observation['frame'])
        metadata = video.close()
    assert frames[0].shape == (720, 1280, 3)
    assert metadata['kind'] == 'simulator_teacher_preview'
    assert metadata['frames'] == 1
