"""Temporal evaluation invariants with injected simulator and student sessions."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from drone_nav.temporal_evaluate import (MODEL_CONTRACT, PREVIOUSLY_OBSERVED_TEST_SEEDS,
    TEMPORAL_METADATA, evaluate_temporal_rollouts, main, validate_checkpoint)


class Tracker:
    def set_plan(self, offsets, state):
        assert offsets.shape == (3, 3) and state.shape == (13,)

    def action(self, state, dt):
        assert dt == 1 / 80
        return np.zeros(4, dtype=np.float32)


class Env:
    dt, substeps = 1 / 240, 3

    def __init__(self, family, max_steps, suite=None, scene_perturbation=None):
        self.family, self.max_steps, self.steps = family, max_steps, 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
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


class Session:
    def __init__(self):
        self.history = []
        self.context_lengths = []
        self.inputs = []
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.history.clear()

    def predict(self, frame, state):
        assert frame.shape == (224, 224, 3) and frame.dtype == np.uint8
        assert state.shape == (13,)
        self.history.append((frame.copy(), state.copy()))
        self.context_lengths.append(len(self.history))
        self.inputs.append((frame.copy(), state.copy()))
        return np.zeros((3, 3), dtype=np.float32)


def run(session=None, **kwargs):
    defaults = dict(env_factory=Env, tracker_factory=Tracker, episodes=2, max_steps=17)
    defaults.update(kwargs)
    return evaluate_temporal_rollouts(session or Session(), **defaults)


def checkpoint():
    metadata = {**TEMPORAL_METADATA, 'encoder_sha256': 'a' * 64,
                'parent_checkpoint_sha256': 'b' * 64, 'parent_loaded': True}
    return {'model_contract': MODEL_CONTRACT, 'model_metadata': metadata,
            'environment_metadata': {'camera_hz': 10, 'tracker_hz': 80},
            'train_scene_seeds': [400000], 'validation_scene_seeds': [500000],
            'reserved_test_scene_seeds': list(range(700000, 700200)),
            'development_scene_seeds': list(range(650000, 650040)),
            'initialization': {'parent_identity': {'reserved_train_scene_seeds': [100000],
                'reserved_validation_scene_seeds': [200000], 'retired_test_scene_seeds': [300007]}}}


def test_episode_and_ablation_boundaries_cannot_leak_memory():
    session = Session()
    result = run(session, modes=('normal', 'blank', 'shuffle', 'memory_reset'))
    assert result['status'] == 'complete'
    assert result['completed_episodes'] == 8
    # Three observations per flight. Every normal/vision-ablation flight starts
    # with empty history; memory_reset retains only the current observation.
    assert session.context_lengths == [1, 2, 3] * 6 + [1, 1, 1] * 2
    assert not session.history
    assert session.resets == 8 + 6 + 1
    assert result['memory']['resets'] == session.resets
    assert all(row['planner_inferences'] == 3 for row in result['episodes'])
    assert [row['mode'] for row in result['episodes']] == [mode for mode in
        ('normal', 'blank', 'shuffle', 'memory_reset') for _ in range(2)]
    assert all(not frame.any() for frame, _ in session.inputs[6:12])
    original = session.inputs[0][0]
    expected = original.reshape(-1, 3)[np.random.default_rng(650000 + 87191).permutation(224 * 224)]
    np.testing.assert_array_equal(session.inputs[12][0].reshape(-1, 3), expected)
    # A current-observation ablation still receives the actual normal camera.
    np.testing.assert_array_equal(session.inputs[-1][0], original)
    json.dumps(result, allow_nan=False)


def test_explicit_reset_every_frame_option():
    session = Session()
    result = run(session, reset_memory_each_frame=True)
    assert session.context_lengths == [1] * 6
    assert all(row['memory_reset_each_frame'] for row in result['episodes'])


def test_partial_budget_is_shared_between_modes_and_missing_is_not_failure():
    class Clock:
        now = 0.
        def __call__(self):
            return self.now
    clock = Clock()
    class SlowEnv(Env):
        def step(self, action):
            clock.now += 1.
            return super().step(action)
    session = Session()
    result = run(session, env_factory=SlowEnv, clock=clock,
                 max_steps=2, max_seconds=3, modes=('normal', 'blank'))
    assert result['status'] == 'partial'
    assert result['stop_reason'] == 'wall_time_budget'
    assert result['completed_episodes'] == 1
    assert result['summary']['normal']['completed_episodes'] == 1
    assert result['summary']['normal']['partial_episodes'] == 1
    assert result['summary']['blank']['started_episodes'] == 0
    assert result['summary']['blank']['success'] is None
    assert not result['family_coverage']['blank']['all_families_evaluated']
    assert not session.history


def test_budget_can_expire_during_setup_without_starting_a_scene():
    session = Session()
    result = run(session, max_seconds=1, started_at=0, clock=lambda: 2.)
    assert result['episodes'] == []
    assert result['status'] == 'partial'
    assert result['summary']['normal']['success'] is None
    assert all(family['normal']['success'] is None for family in result['summary_by_family'].values())


def test_all_twenty_families_aggregate_across_single_episode_calls():
    result = run(episodes=40, max_steps=1, modes=('normal', 'memory_reset'))
    assert len(result['summary_by_family']) == 20
    for family in result['summary_by_family'].values():
        assert family['normal']['completed_episodes'] == 2
        assert family['memory_reset']['completed_episodes'] == 2
    assert all(row['all_families_evaluated'] for row in result['family_coverage'].values())


def test_exception_clears_history_and_preserves_physics_checks():
    class StaleEnv(Env):
        def obs(self):
            obs = super().obs()
            obs['frame_timestamp'] -= .1
            return obs
    session = Session()
    with pytest.raises(ValueError, match='fresh aligned'):
        run(session, env_factory=StaleEnv)
    assert not session.history
    assert session.resets == 2


def test_strict_new_contract_metadata_and_parent_hash():
    saved = checkpoint()
    expected = saved['environment_metadata']
    result = validate_checkpoint(saved, expected, [700000], evaluation_role='held_out',
                                 expected_model_metadata=saved['model_metadata'])
    assert result['unseen_test_claim']
    assert result['scene_counts']['training'] == 2
    assert result['scene_counts']['validation'] == 2
    for changes, match in (({'model_contract': 'old'}, 'model contract'),
                            ({'model_metadata': None}, 'model_metadata'),
                            ({'environment_metadata': {}}, 'environment metadata')):
        with pytest.raises(ValueError, match=match):
            validate_checkpoint({**saved, **changes}, expected, [700000])
    for changes, match in (({'context_length': 8}, 'temporal metadata'),
                            ({'encoder_sha256': None}, 'encoder_sha256'),
                            ({'parent_checkpoint_sha256': 'z' * 64}, 'parent_checkpoint_sha256'),
                            ({'parent_loaded': False}, 'loaded frozen parent')):
        with pytest.raises(ValueError, match=match):
            validate_checkpoint({**saved, 'model_metadata': {**saved['model_metadata'], **changes}},
                                expected, [700000])
    with pytest.raises(ValueError, match='restored model metadata'):
        validate_checkpoint(saved, expected, [700000], expected_model_metadata={})


def test_reservations_are_recursive_and_prior_observed_tests_are_development():
    saved = checkpoint()
    expected = saved['environment_metadata']
    for seed in (100000, 200000, 300007, 400000, 500000):
        with pytest.raises(ValueError, match='overlap'):
            validate_checkpoint(saved, expected, [seed])
    for seed in (*PREVIOUSLY_OBSERVED_TEST_SEEDS, 650000):
        with pytest.raises(ValueError, match='overlap'):
            validate_checkpoint(saved, expected, [seed], evaluation_role='held_out')
    report = validate_checkpoint(saved, expected, [600000, 650000])
    assert report['evaluation_role'] == 'development'
    assert report['unseen_test_claim'] is False
    assert report['development_overlap'] == [600000, 650000]
    saved['identity'] = {'sources': [{'test_selection_scene_seeds': [700000]}]}
    with pytest.raises(ValueError, match='test_selection'):
        validate_checkpoint(saved, expected, [700000], evaluation_role='held_out')
    report = validate_checkpoint(saved, expected, [700000])
    assert report['test_selection_overlap'] == [700000]
    with pytest.raises(ValueError, match='reserved_test'):
        validate_checkpoint(saved, expected, [800000], evaluation_role='held_out')


@pytest.mark.parametrize('invalid', [None, '100000', [100000.5], [True], [-1]])
def test_malformed_nested_reservations_are_rejected(invalid):
    saved = checkpoint()
    saved['initialization']['parent_identity']['reserved_train_scene_seeds'] = invalid
    with pytest.raises(ValueError, match='seed reservations'):
        validate_checkpoint(saved, saved['environment_metadata'], [700000])


def test_output_is_never_overwritten_and_cpu_requires_bounded_explicit_smoke(tmp_path):
    output = tmp_path / 'existing.json'
    output.write_text('preserve')
    args = ['--checkpoint', str(tmp_path / 'missing.pt'), '--output', str(output), '--start-seed', '650000']
    with pytest.raises(SystemExit):
        main(args)
    assert output.read_text() == 'preserve'
    with pytest.raises(SystemExit):
        main(['--checkpoint', str(tmp_path / 'missing.pt'), '--output', str(tmp_path / 'new.json'),
              '--start-seed', '650000', '--device', 'cpu'])


@pytest.mark.parametrize('mutate_checkpoint', [False, True])
def test_main_records_provenance_and_refuses_changed_checkpoint(tmp_path, monkeypatch, mutate_checkpoint):
    path = tmp_path / 'frozen.pt'
    path.write_bytes(b'frozen selected checkpoint')
    output = tmp_path / 'report.json'
    saved = checkpoint()
    saved['environment_metadata']['scene_suite'] = 'diverse20-v1'
    class Model:
        def parameter_metadata(self):
            return saved['model_metadata'].copy()
        def to(self, _):
            return self
        def eval(self):
            return self
        def requires_grad_(self, _):
            return self
    class TensorResult:
        def cpu(self):
            return self
        def numpy(self):
            return np.zeros((3, 3), dtype=np.float32)
    class ModelSession:
        def __init__(self, model):
            pass
        def reset(self):
            pass
        def predict(self, frame, state):
            if mutate_checkpoint:
                path.write_bytes(b'changed during evaluation')
            return TensorResult()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        set_num_threads=lambda _: None, manual_seed=lambda _: None,
        use_deterministic_algorithms=lambda _: None,
        load=lambda *args, **kwargs: saved, from_numpy=lambda value: value))
    monkeypatch.setitem(sys.modules, 'drone_nav.temporal_model', SimpleNamespace(
        TemporalWaypointPlanner=Model, TemporalPlannerSession=ModelSession,
        load_temporal_state=lambda *args: None))
    monkeypatch.setitem(sys.modules, 'drone_nav.planner_sim', SimpleNamespace(
        PlannerEnv=Env, WaypointTracker=Tracker, planner_settings=lambda _: saved['environment_metadata']))
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK', raising=False)
    args = ['--checkpoint', str(path), '--output', str(output), '--start-seed', '650000',
            '--episodes', '1', '--max-steps', '1', '--max-seconds', '30',
            '--device', 'cpu', '--allow-cpu-smoke']
    if mutate_checkpoint:
        with pytest.raises(RuntimeError, match='Checkpoint changed'):
            main(args)
        assert not output.exists()
    else:
        assert main(args) == 0
        result = json.loads(output.read_text())
        assert result['checkpoint_unchanged']
        assert result['checkpoint_sha256'] == result['checkpoint_sha256_after']
        assert len(result['source_sha256']['temporal_model.py']) == 64
        assert result['evaluation_role'] == 'development'
        assert not result['unseen_test_claim']
