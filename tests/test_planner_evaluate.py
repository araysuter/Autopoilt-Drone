"""Bounded evaluator contract tests without torchvision or checkpoint downloads."""
import json
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from drone_nav.planner_evaluate import (MODEL_CONTRACT, evaluate_rollouts,
    checkpoint_suite, evaluation_families, family_for_seed, main, summarize, validate_checkpoint)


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


def test_heldout_guard_includes_ancestral_splits_and_retired_tests():
    expected = {'scene_suite': 'diverse20-v1'}
    saved = {'model_contract': MODEL_CONTRACT, 'environment_metadata': expected,
             'train_scene_seeds': [400000], 'validation_scene_seeds': [500000],
             'initialization': {'reserved_train_scene_seeds': [100000, 400000],
                                'reserved_validation_scene_seeds': [200000, 500000],
                                'retired_test_scene_seeds': [300007],
                                'reserved_test_scene_seeds': list(range(600000, 600120))},
             'manifest': {'lineage': [{'retired_test_seeds': [300008]}]}}
    for contaminated in (100000, 200000, 300007, 300008, 400000, 500000):
        with pytest.raises(ValueError, match='overlap'):
            validate_checkpoint(saved, expected, [contaminated])
    fresh = list(range(600000, 600120)) + list(range(600200, 600280))
    report = validate_checkpoint(saved, expected, fresh)
    assert report['evaluation_scene_seeds'] == fresh
    assert report['training_scene_count'] == report['validation_scene_count'] == 2
    assert report['retired_test_scene_count'] == 2
    assert report['excluded_scene_seeds'] == [100000, 200000, 300007, 300008, 400000, 500000]
    assert any(row['path'].endswith('reserved_train_scene_seeds') for row in report['reservation_sources'])


@pytest.mark.parametrize('invalid', [None, '100000', [100000.5], [True], [-1]])
def test_heldout_guard_rejects_malformed_inherited_reservations(invalid):
    saved = {'model_contract': MODEL_CONTRACT, 'environment_metadata': {},
             'train_scene_seeds': [400000], 'validation_scene_seeds': [500000],
             'initialization': {'reserved_train_scene_seeds': invalid}}
    with pytest.raises(ValueError, match='seed reservations'):
        validate_checkpoint(saved, {}, [600000])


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


@pytest.mark.parametrize('suite,environment,start_seed,scene_perturbation', [
    ('outdoor-v1', 'grove', 20000, None), ('diverse20-v1', 'mixed', 300000, None),
    ('diverse20-v1', 'mixed', 600200, 'corrective-geometry-v1')])
def test_real_physics_cadence_bounded(suite, environment, start_seed, scene_perturbation):
    pytest.importorskip('pybullet')
    pytest.importorskip('gym_pybullet_drones')
    from drone_nav.planner_sim import PlannerEnv, WaypointTracker, expert_waypoints
    result = evaluate_rollouts(predict, env_factory=PlannerEnv, tracker_factory=WaypointTracker,
        expert=expert_waypoints, environment=environment, start_seed=start_seed,
        suite=suite, episodes=1, max_steps=9, scene_perturbation=scene_perturbation)
    assert result['status'] == 'complete'
    row = result['episodes'][0]
    assert row['planner_inferences'] == 2
    assert row['steps'] == 9
    assert row['simulation_time'] == pytest.approx(9 / 80)
    assert row['family'] == family_for_seed(environment, start_seed, suite)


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


def test_diverse_suite_reports_all_twenty_families_and_keeps_seed_schedule():
    from drone_nav.scene_suite import scene_families, scene_family
    class DiverseEnv(Env):
        def __init__(self, *, suite, **kwargs):
            assert suite == 'diverse20-v1'
            super().__init__(**kwargs)
    result = run(suite='diverse20-v1', env_factory=DiverseEnv,
                 start_seed=300000, episodes=40, max_steps=1)
    families = tuple(scene_families('diverse20-v1'))
    assert len(families) == 20
    assert result['scene_suite'] == 'diverse20-v1'
    assert set(result['summary_by_family']) == set(families)
    assert result['status'] == 'complete'
    assert result['family_coverage']['normal'] == {
        'expected_families': 20, 'completed_families': 20,
        'missing_families': [], 'all_families_evaluated': True}
    assert all(row['normal']['completed_episodes'] == 2 for row in result['summary_by_family'].values())
    assert [(row['seed'], row['family']) for row in result['episodes']] == [
        (seed, scene_family('diverse20-v1', 'mixed', seed)) for seed in range(300000, 300040)]


def test_perturbed_evaluation_passes_recipe_to_environment_and_labels_each_episode():
    from drone_nav.scene_suite import scene_perturbation_settings
    received = []
    class PerturbedEnv(Env):
        def __init__(self, *, suite, scene_perturbation, **kwargs):
            received.append((suite, scene_perturbation))
            super().__init__(**kwargs)
    result = run(suite='diverse20-v1', env_factory=PerturbedEnv,
                 scene_perturbation='corrective-geometry-v1',
                 start_seed=600200, episodes=2, max_steps=1)
    assert received == [('diverse20-v1', 'corrective-geometry-v1')] * 2
    assert result['evaluation_profile'] == 'corrective-geometry-v1'
    assert result['scene_perturbation_settings'] == scene_perturbation_settings('corrective-geometry-v1')
    assert all(row['scene_perturbation'] == row['evaluation_profile'] == 'corrective-geometry-v1'
               for row in result['episodes'])
    assert 'environment_metadata' not in result  # Added by CLI using unchanged base contract.
    with pytest.raises(ValueError, match='requires diverse20'):
        run(scene_perturbation='corrective-geometry-v1')
    with pytest.raises(ValueError, match='Unknown scene perturbation'):
        run(suite='diverse20-v1', scene_perturbation='unknown')


def test_suite_coverage_reports_missing_families_in_bounded_smoke():
    class DiverseEnv(Env):
        def __init__(self, *, suite, **kwargs):
            super().__init__(**kwargs)
    result = run(suite='diverse20-v1', env_factory=DiverseEnv,
                 start_seed=300000, episodes=1, max_steps=1)
    assert result['status'] == 'complete'  # The requested single episode completed.
    assert result['completed_episodes'] == 1
    assert result['family_coverage']['normal']['completed_families'] == 1
    assert len(result['family_coverage']['normal']['missing_families']) == 19
    assert result['family_coverage']['normal']['all_families_evaluated'] is False
    assert len(result['summary_by_family']) == 20


def test_checkpoint_suite_derived_and_explicit_mismatch_rejected():
    legacy = {'environment_metadata': {'scene_version': 'outdoor-v1'}}
    diverse = {'environment_metadata': {'scene_version': 'diverse20-v1', 'scene_suite': 'diverse20-v1'}}
    assert checkpoint_suite(legacy) == 'outdoor-v1'
    assert checkpoint_suite(diverse) == 'diverse20-v1'
    with pytest.raises(ValueError, match='differs from checkpoint'):
        checkpoint_suite(diverse, 'outdoor-v1')
    with pytest.raises(ValueError, match='differs from checkpoint'):
        checkpoint_suite(legacy, 'diverse20-v1')
    assert len(evaluation_families('outdoor-v1', 'mixed')) == 3
    assert len(evaluation_families('diverse20-v1', 'mixed')) == 20


@pytest.mark.parametrize('suite,start_seed,episodes,family_count,scene_perturbation', [
    ('outdoor-v1', 20000, 6, 3, None), ('diverse20-v1', 300000, 40, 20, None),
    ('diverse20-v1', 300000, 40, 20, 'corrective-geometry-v1')])
def test_cli_derives_suite_defaults_without_torchvision(tmp_path, suite, start_seed, episodes, family_count, scene_perturbation):
    import torch
    from drone_nav.planner_sim import planner_settings
    settings = planner_settings(suite)
    saved = {'model_contract': MODEL_CONTRACT, 'environment_metadata': settings,
             'train_scene_seeds': [100000], 'validation_scene_seeds': [200000],
             'config': {'fine_tune_blocks': 3}}
    checkpoint = tmp_path / 'best.pt'
    output = tmp_path / 'evaluation.json'
    torch.save(saved, checkpoint)
    received = []
    class FakePlanner:
        def __init__(self, **kwargs):
            assert kwargs == {'pretrained': False, 'fine_tune_blocks': 3}
        def to(self, device):
            assert device == 'cpu'
            return self
        def eval(self):
            return self
        def __call__(self, frame, state):
            return torch.zeros((1, 3, 3))
    class DiverseEnv(Env):
        def __init__(self, *, suite='outdoor-v1', scene_perturbation=None, **kwargs):
            received.append((suite, kwargs['family'], scene_perturbation))
            super().__init__(**kwargs)
    fake_module = SimpleNamespace(MobileNetWaypointPlanner=FakePlanner,
                                  load_planner_state=lambda model, saved: None)
    with patch.dict(sys.modules, {'drone_nav.planner_model': fake_module}), \
         patch('drone_nav.planner_sim.PlannerEnv', DiverseEnv), \
         patch('drone_nav.planner_sim.WaypointTracker', Tracker):
        extra = ['--scene-perturbation', scene_perturbation] if scene_perturbation else []
        assert main(['--checkpoint', str(checkpoint), '--output', str(output),
                     '--device', 'cpu', '--max-steps', '1', *extra]) == 0
    result = json.loads(output.read_text())
    assert result['start_seed'] == start_seed and result['episodes_per_mode'] == episodes
    assert result['environment_metadata'] == settings
    assert result['scene_perturbation'] == scene_perturbation
    assert result['evaluation_profile'] == (scene_perturbation or f'{suite}-base')
    assert result['scene_suite'] == suite
    assert len(received) == episodes and all(actual == suite and recipe == scene_perturbation
                                            for actual, _, recipe in received)
    assert len({family for _, family, _ in received}) == family_count
    assert result['family_coverage']['normal']['all_families_evaluated'] is True
