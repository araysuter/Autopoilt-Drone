"""Causal command alignment, split boundaries and bounded recovery evaluation."""
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from drone_nav import recovery_evaluate as evaluation


class Tracker:
    def __init__(self):
        self.steps = 0
    def set_plan(self, offsets, state):
        assert offsets.shape == (3, 3) and state.shape == (13,)
    def action(self, state, dt):
        assert dt == 1 / 80
        self.steps += 1
        return np.array([.2 * self.steps, -.1 * self.steps, .05 * self.steps, .3 * self.steps], dtype=np.float32)


class Env:
    dt, substeps = 1 / 240, 3
    instances = []
    def __init__(self, family, max_steps, suite=None, scene_perturbation=None):
        self.family, self.max_steps, self.steps = family, max_steps, 0
        self.actions = []
        self.instances.append(self)
    def __enter__(self):
        return self
    def __exit__(self, *_):
        pass
    def obs(self):
        state = np.zeros(13, dtype=np.float32)
        state[0], state[-1] = 2 - self.steps / 1000, 1
        return {'frame': np.full((224, 224, 3), self.steps % 256, dtype=np.uint8), 'state': state,
                'timestamp': self.steps / 80, 'frame_timestamp': self.steps // 8 / 10,
                'planner_due': self.steps % 8 == 0}
    def reset(self, seed):
        self.seed = seed
        return self.obs()
    def step(self, action):
        self.actions.append(action.copy())
        self.steps += 1
        return self.obs(), 0., False, self.steps == self.max_steps, {
            'success': False, 'collision': False, 'out_of_bounds': False,
            'altitude_violation': False, 'distance': 2., 'steps': self.steps,
            'simulation_time': self.steps / 80}


class Session:
    def __init__(self):
        self.history = []
        self.inputs = []
        self.context_lengths = []
        self.limit = 128
        self.resets = 0
    def reset(self):
        self.resets += 1
        self.history.clear()
    def set_context_limit(self, limit):
        self.limit = limit
    def predict(self, frame, state, action9):
        assert frame.dtype == np.uint8 and frame.shape == (224, 224, 3)
        assert state.shape == (13,) and action9.dtype == np.float32 and action9.shape == (9,)
        self.inputs.append((frame.copy(), state.copy(), action9.copy()))
        self.history.append(1)
        self.history = self.history[-self.limit:]
        self.context_lengths.append(len(self.history))
        return np.zeros((3, 3), dtype=np.float32)


@pytest.fixture(autouse=True)
def clear_environments():
    Env.instances.clear()


def run(session=None, **kwargs):
    options = dict(env_factory=Env, tracker_factory=Tracker, episodes=2, max_steps=17)
    options.update(kwargs)
    return evaluation.evaluate_recovery_rollouts(session or Session(), **options)


def test_action9_uses_only_preceding_eight_actual_clipped_commands_and_resets():
    session = Session()
    result = run(session)
    assert result['status'] == 'complete'
    assert result['completed_episodes'] == 2
    assert session.context_lengths == [1, 2, 3] * 2
    assert session.resets == 3 and not session.history
    for episode, env in enumerate(Env.instances):
        _, _, first = session.inputs[episode * 3]
        np.testing.assert_array_equal(first, np.zeros(9, dtype=np.float32))
        for observation in (1, 2):
            frame, state, action9 = session.inputs[episode * 3 + observation]
            preceding = np.stack(env.actions[(observation - 1) * 8:observation * 8])
            expected = np.r_[preceding.mean(axis=0), preceding[-1], np.float32(1)].astype(np.float32)
            np.testing.assert_array_equal(action9, expected)
            assert frame[0, 0, 0] == observation * 8
            assert state[0] == pytest.approx(2 - observation * .008)
        assert max(action[0] for action in env.actions) <= np.float32(.65)
        assert max(action[3] for action in env.actions) <= 1
    assert all(row['executed_command_steps'] == 17 for row in result['episodes'])
    assert result['summary']['normal']['timeout'] == 1
    assert result['commands']['alignment'] == 'observation_i_uses_only_executed_interval_i_minus_1'
    json.dumps(result, allow_nan=False)


def test_short_context_and_action_zero_are_explicit_inference_interventions():
    session = Session()
    result = run(session, episodes=1, max_steps=145, modes=('normal', 'short_context16', 'action_zero'))
    assert result['completed_episodes'] == 3
    assert session.context_lengths[:19] == list(range(1, 20))
    assert session.context_lengths[19:38] == list(range(1, 17)) + [16] * 3
    assert session.context_lengths[38:] == list(range(1, 20))
    assert all(not action.any() for _, _, action in session.inputs[38:])
    assert session.inputs[20][2][8] == 1  # Short context retains actual command conditioning.
    assert not result['mode_semantics']['normal']['inference_ablation']
    short = result['mode_semantics']['short_context16']
    assert short['trained_context_length'] == 128 and short['inference_context_limit'] == 16
    assert short['interpretation'] == 'inference_dependency_probe_not_separately_trained_model'
    assert all(row['inference_ablation'] == (row['mode'] != 'normal') for row in result['episodes'])
    assert session.resets == 4 and not session.history


def test_budget_partial_report_can_resume_completed_flights_and_restart_partial_one():
    class Clock:
        now = 0.
        def __call__(self):
            return self.now
    clock = Clock()
    class SlowEnv(Env):
        def step(self, action):
            clock.now += 1
            return super().step(action)
    progress = []
    first = run(env_factory=SlowEnv, clock=clock, max_steps=2, max_seconds=3,
                modes=('normal', 'action_zero'), progress_callback=lambda report: progress.append(deepcopy(report)))
    assert first['status'] == 'partial'
    assert first['completed_episodes'] == 1
    assert first['summary']['normal']['partial_episodes'] == 1
    assert first['summary']['action_zero']['success'] is None
    assert len(progress) == 2
    previous_instances = len(Env.instances)
    session = Session()
    resumed = run(session, previous_report=first, max_steps=2, modes=('normal', 'action_zero'))
    assert resumed['status'] == 'complete'
    assert resumed['completed_episodes'] == 4
    assert resumed['resume'] == {'completed_episodes_reused': 1, 'partial_episodes_restarted': 1}
    assert len(Env.instances) - previous_instances == 3
    assert Env.instances[previous_instances].seed == 650041
    assert session.context_lengths == [1] * 3
    assert not session.history


def test_expired_setup_and_observation_or_physics_errors_clear_memory():
    session = Session()
    result = run(session, max_seconds=1, started_at=0, clock=lambda: 2.)
    assert result['status'] == 'partial' and result['episodes'] == []
    assert result['summary']['normal']['success'] is None
    assert not Env.instances
    class StaleEnv(Env):
        def obs(self):
            value = super().obs()
            value['frame_timestamp'] -= .1
            return value
    with pytest.raises(ValueError, match='fresh aligned'):
        run(session, env_factory=StaleEnv)
    assert not session.history
    class WrongPhysics(Env):
        dt = 1 / 100
    with pytest.raises(ValueError, match='physics settings'):
        run(session, env_factory=WrongPhysics)
    assert not session.history
    class WrongCadence(Env):
        def obs(self):
            value = super().obs()
            value['planner_due'] = self.steps % 7 == 0
            value['frame_timestamp'] = value['timestamp']
            return value
    with pytest.raises(ValueError, match='10 Hz'):
        run(session, env_factory=WrongCadence)


def test_twenty_family_coverage_and_bounded_report():
    result = run(episodes=40, max_steps=1)
    assert len(result['summary_by_family']) == 20
    assert all(item['normal']['completed_episodes'] == 2 for item in result['summary_by_family'].values())
    assert result['family_coverage']['normal']['all_families_evaluated']
    assert len(json.dumps(result)) < 100_000


def checkpoint():
    pytest.importorskip('torch')
    from drone_nav.action_temporal_model import contract_metadata, model_contract
    settings = {'scene_suite': 'diverse20-v1', 'planner_hz': 10, 'tracker_hz': 80}
    return {'model_contract': model_contract(128), 'checkpoint_type': 'recovery-training', 'resumable': True,
            'model_metadata': {**contract_metadata(128), 'parent_loaded': True,
                               'encoder_sha256': 'b' * 64, 'parent_checkpoint_sha256': 'c' * 64},
            'environment_metadata': settings, 'contract_hash': evaluation.canonical_sha256(settings),
            'update_evidence': {'frozen_unchanged': True, 'frozen_sha256': 'd' * 64},
            'train_scene_seeds': [400000], 'validation_scene_seeds': [500000],
            'reserved_test_scene_seeds': list(range(700000, 700200)),
            'development_scene_seeds': list(range(650000, 650080)),
            'test_selection_scene_seeds': list(range(700000, 700120)),
            'identity': {'schema': 'action-recovery-training-v1', 'model_contract': model_contract(128),
                         'context_length': 128, 'environment_metadata': settings,
                         'contract_hash': evaluation.canonical_sha256(settings),
                         'source': {'git_revision': 'a' * 40,
                                    'source_sha256': {name: 'e' * 64 for name in evaluation.INFERENCE_SOURCE_FILES}}}}


def retention_checkpoint():
    saved = checkpoint()
    saved['identity'].update(schema=evaluation.TRAINER_RETENTION,
        train_source_weights={'anchor': .25, 'retention': .25, 'dagger': .5},
        validation_source_weights={'anchor': .5, 'dagger': .5},
        anchor_supervision='frozen_parent_prediction', retention_supervision='frozen_parent_prediction',
        dagger_supervision='verified_new_teacher_valid_endpoints', epoch_samples=25)
    saved['identity']['source']['source_sha256']['retention_features.py'] = 'e' * 64
    return saved


def appearance_checkpoint():
    from drone_nav.appearance_sampling import ORIGIN_WEIGHTS, origin_quotas
    saved = retention_checkpoint()
    saved['identity'].update(schema=evaluation.TRAINER_APPEARANCE, appearance={
        'origin_weights': dict(ORIGIN_WEIGHTS), 'origin_sample_quotas': origin_quotas(25),
        'epoch_budget': 'old_anchor_plus_old_dagger_only',
        'validation_selection': 'unchanged_old_anchor_and_old_dagger_balanced',
        'new_appearance_validation': 'reported_separately_not_used_for_checkpoint_selection',
        'compatibility_report_sha256': 'f' * 64,
        'resolved_cache_refs': [{'path': '/new/train.json', 'sha256': 'f' * 64},
                                {'path': '/new/validation.json', 'sha256': 'f' * 64}]})
    saved['identity']['source']['source_sha256'].update(
        {'appearance_features.py': 'e' * 64, 'appearance_sampling.py': 'e' * 64})
    return saved


@pytest.fixture
def retained_references(tmp_path, monkeypatch):
    # Reuse the cache module's tiny real-array fixtures. Only raw RGB validation
    # and the separately tested teacher-quality gate are isolated here; the real
    # retention validator verifies actor bytes, source masks and view semantics.
    from test_retention_features import make_retention_source, make_view
    from test_recovery_features import anchor, ENVIRONMENT, ENCODER
    from drone_nav import recovery_training
    monkeypatch.setattr('drone_nav.dagger_data.validate_dagger_manifest',
                        lambda path, **kwargs: json.loads(Path(path).read_text()))
    raw, train, parent, quality = make_retention_source(tmp_path / 'train')
    _, val, _, _ = make_retention_source(tmp_path / 'val', split='validation', base_seed=900000)
    anchor_train = anchor(tmp_path / 'anchor-train', parent)
    anchor_val = anchor(tmp_path / 'anchor-val', parent, split='validation', seed=200000)
    view = make_view(train, raw, parent, tmp_path / 'retention.json')
    ledger = tmp_path / 'ledger.json'
    ledger.write_text(json.dumps({'development_scene_seeds': [650040], 'test_selection_scene_seeds': [700000],
                                  'reserved_test_scene_seeds': [700120]}))
    ref = lambda path: {'path': str(path), 'sha256': evaluation.checkpoint_sha256(path)}
    saved = retention_checkpoint()
    saved['model_metadata'].update(parent_checkpoint_sha256=ref(parent)['sha256'], encoder_sha256=ENCODER)
    saved['environment_metadata'] = ENVIRONMENT
    saved['contract_hash'] = evaluation.canonical_sha256(ENVIRONMENT)
    saved['identity'].update(environment_metadata=ENVIRONMENT, contract_hash=saved['contract_hash'])
    saved['train_scene_seeds'] = [100000, 800000, 800001, 800002]
    saved['validation_scene_seeds'] = [200000, 900000, 900001, 900002]
    saved['identity']['references'] = {'parent': ref(parent), 'teacher_quality': ref(quality),
        'evaluation_ledger': ref(ledger), 'train_caches': [ref(anchor_train), ref(train)],
        'validation_caches': [ref(anchor_val), ref(val)], 'retention_views': [ref(view)]}
    teacher = {'quality_report_sha256': ref(quality)['sha256']}
    saved['identity']['teacher'] = teacher
    monkeypatch.setattr(recovery_training, 'verify_teacher_quality', lambda *args: teacher)
    return saved, view, train, val


@pytest.fixture
def appearance_references(tmp_path, monkeypatch, request):
    import test_recovery_features
    from test_appearance_features import material_source, build
    from drone_nav import appearance_features
    from drone_nav.planner_sim import planner_settings
    # Tiny real-array old/new caches share the full environment contract. Only
    # the raw simulator/actor fixture validator is isolated, as in cache tests.
    monkeypatch.setattr(test_recovery_features, 'ENVIRONMENT', planner_settings('diverse20-v1'))
    saved, view, train, val = request.getfixturevalue('retained_references')
    monkeypatch.setattr(appearance_features, '_load_material_manifest',
                        lambda path, **kwargs: json.loads(Path(path).read_text()))
    sidecars = []
    for split, seed, appearance_seed in (('train', 840000, 2100000), ('validation', 940000, 3100000)):
        raw, parent, quality = material_source(tmp_path / ('material-' + split),
            split=split, seed=seed, appearance_seed=appearance_seed)
        sidecars.append(build(raw, parent, quality, tmp_path / ('material-cache-' + split)))
        saved['train_scene_seeds' if split == 'train' else 'validation_scene_seeds'].append(seed)
    refs = saved['identity']['references']
    refs.update(appearance_train_caches=[{'path': str(sidecars[0]), 'sha256': evaluation.checkpoint_sha256(sidecars[0])}],
                appearance_validation_caches=[{'path': str(sidecars[1]), 'sha256': evaluation.checkpoint_sha256(sidecars[1])}])
    tr, va, proof = appearance_features.validate_appearance_cache_splits(
        [item['path'] for item in refs['train_caches'] + refs['appearance_train_caches']],
        [item['path'] for item in refs['validation_caches'] + refs['appearance_validation_caches']])
    template = appearance_checkpoint()
    saved['identity'].update(schema=evaluation.TRAINER_APPEARANCE, appearance=template['identity']['appearance'])
    saved['identity']['source']['source_sha256'].update(template['identity']['source']['source_sha256'])
    saved['identity']['appearance'].update(
        compatibility_report_sha256=__import__('hashlib').sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest(),
        resolved_cache_refs=[tr[-1]['resolved_cache_ref'], va[-1]['resolved_cache_ref']])
    return saved, sidecars, view


def test_v3_accepts_new_origins_without_changing_inference_or_old_validation():
    saved = appearance_checkpoint()
    assert saved['model_contract'] == retention_checkpoint()['model_contract']
    assert evaluation.validate_checkpoint(saved, saved['environment_metadata'], [650040])['evaluation_role'] == 'development'
    for change in (
        {'origin_weights': {'legacy_anchor': .25, 'retention': .25, 'old_dagger': .5, 'new_dagger': 0}},
        {'epoch_budget': 'all_new_endpoints'}, {'validation_selection': 'new_appearance_loss'},
        {'new_appearance_validation': 'used_for_best_checkpoint'},
        {'origin_sample_quotas': {'legacy_anchor': 6, 'retention': 6, 'old_dagger': 7, 'new_dagger': 6}},
        {'compatibility_report_sha256': 'bad'},
    ):
        changed = deepcopy(saved)
        changed['identity']['appearance'].update(change)
        with pytest.raises(ValueError, match='Appearance origins'):
            evaluation.validate_checkpoint(changed, changed['environment_metadata'], [650040])


def test_v3_verifies_real_rgb_sidecars_parity_retention_and_old_epoch_budget(appearance_references):
    saved, sidecars, view = appearance_references
    before = {path: path.read_bytes() for path in [*sidecars, view]}
    assert evaluation.verify_references(saved) == saved['identity']['references']
    assert saved['identity']['epoch_samples'] == 25  # New RGB does not add optimizer updates.
    assert all(path.read_bytes() == value for path, value in before.items())


@pytest.mark.parametrize('mutation', ['compatibility', 'resolved', 'missing_sidecar', 'raw_cache',
                                    'parity', 'split_seed', 'inflated_epoch', 'v2_new_origins'])
def test_v3_rejects_relabeling_unbound_rgb_or_changed_training_semantics(appearance_references, mutation):
    saved, sidecars, _ = appearance_references
    refs, appearance = saved['identity']['references'], saved['identity']['appearance']
    if mutation == 'compatibility':
        appearance['compatibility_report_sha256'] = '0' * 64
    elif mutation == 'resolved':
        appearance['resolved_cache_refs'][0]['sha256'] = '0' * 64
    elif mutation == 'missing_sidecar':
        refs['appearance_train_caches'] = []
    elif mutation == 'raw_cache':
        header = json.loads(sidecars[0].read_text())
        refs['appearance_train_caches'] = [header['base_cache_ref']]
    elif mutation == 'parity':
        header = json.loads(sidecars[0].read_text())
        parity = Path(header['parity_report_ref']['path'])
        value = json.loads(parity.read_text()); value['accepted'] = False
        parity.write_text(json.dumps(value))
        header['parity_report_ref']['sha256'] = evaluation.checkpoint_sha256(parity)
        sidecars[0].write_text(json.dumps(header))
        refs['appearance_train_caches'][0]['sha256'] = evaluation.checkpoint_sha256(sidecars[0])
    elif mutation == 'split_seed':
        saved['train_scene_seeds'].remove(840000)
    elif mutation == 'inflated_epoch':
        from drone_nav.appearance_sampling import origin_quotas
        saved['identity']['epoch_samples'] += 5
        appearance['origin_sample_quotas'] = origin_quotas(saved['identity']['epoch_samples'])
    else:
        saved['identity']['schema'] = evaluation.TRAINER_RETENTION
    with pytest.raises(ValueError):
        evaluation.verify_references(saved)


def test_v3_source_checks_preserve_old_actor_bytes_and_bind_new_cache_sampler():
    saved = appearance_checkpoint()
    current = deepcopy(saved['identity']['source'])
    current['git_revision'] = 'f' * 40
    current['source_sha256']['recovery_evaluate.py'] = 'f' * 64
    evaluation.validate_training_source(saved, current)  # New reporter, unchanged actor/cache contract.
    for field in ('action_temporal_model.py', 'retention_features.py', 'appearance_features.py', 'appearance_sampling.py'):
        changed = deepcopy(current)
        changed['source_sha256'][field] = 'f' * 64
        with pytest.raises(ValueError, match='source differs'):
            evaluation.validate_training_source(saved, changed)


def test_current_policy_dispatch_requires_exact_hash_bound_schema(tmp_path):
    from drone_nav.current_policy_features import CURRENT_SCHEMA
    assert evaluation.CURRENT_POLICY_CACHE_SCHEMA == CURRENT_SCHEMA
    assert {'current_policy_features.py', 'current_policy_collection.py'} <= set(evaluation.SOURCE_FILES)
    path = tmp_path / 'current-policy-cache.json'
    reference = lambda: {'path': str(path), 'sha256': evaluation.checkpoint_sha256(path)}
    path.write_text(json.dumps({'schema_version': evaluation.CURRENT_POLICY_CACHE_SCHEMA + '-unknown'}))
    assert not evaluation.uses_current_policy_sidecars({'appearance_train_caches': [reference()]})
    path.write_text(json.dumps({'schema_version': evaluation.CURRENT_POLICY_CACHE_SCHEMA}))
    refs = {'appearance_train_caches': [reference()]}
    assert evaluation.uses_current_policy_sidecars(refs)
    path.write_text(json.dumps({'schema_version': 'planner-material-feature-cache-v1'}))
    with pytest.raises(ValueError, match='hash differs'):
        evaluation.uses_current_policy_sidecars(refs)
    for malformed in ({'path': 'relative.json', 'sha256': 'e' * 64},
                      {'path': str(path), 'sha256': 'e' * 64, 'schema_version': evaluation.CURRENT_POLICY_CACHE_SCHEMA}):
        with pytest.raises(ValueError, match='Malformed'):
            evaluation.uses_current_policy_sidecars({'appearance_train_caches': [malformed]})


def test_current_policy_source_requires_both_adapter_and_collector(tmp_path):
    saved = appearance_checkpoint()
    sidecar = tmp_path / 'sidecar.json'
    sidecar.write_text(json.dumps({'schema_version': evaluation.CURRENT_POLICY_CACHE_SCHEMA}))
    saved['identity']['references'] = {'appearance_train_caches': [
        {'path': str(sidecar), 'sha256': evaluation.checkpoint_sha256(sidecar)}]}
    names = ('current_policy_features.py', 'current_policy_collection.py')
    saved['identity']['source']['source_sha256'].update({name: 'e' * 64 for name in names})
    current = deepcopy(saved['identity']['source'])
    evaluation.validate_training_source(saved, current)
    for name in names:
        for remove in (False, True):
            changed = deepcopy(current)
            if remove:
                changed['source_sha256'].pop(name)
            else:
                changed['source_sha256'][name] = 'f' * 64
            with pytest.raises(ValueError, match='source differs'):
                evaluation.validate_training_source(saved, changed)


def test_current_policy_reader_dispatches_adapter_and_binds_its_complete_proof(appearance_references, monkeypatch):
    # Isolate the adapter boundary here; its raw current-actor/real-RGB audits
    # have their own tests. All surrounding old cache/retention checks stay real.
    import sys
    from types import SimpleNamespace
    from drone_nav.appearance_features import validate_appearance_cache_splits
    saved, sidecars, _ = appearance_references
    refs = saved['identity']['references']
    train_paths = [item['path'] for item in refs['train_caches'] + refs['appearance_train_caches']]
    val_paths = [item['path'] for item in refs['validation_caches'] + refs['appearance_validation_caches']]
    train, validation, proof = validate_appearance_cache_splits(train_paths, val_paths)
    header = json.loads(sidecars[0].read_text())
    header['schema_version'] = evaluation.CURRENT_POLICY_CACHE_SCHEMA
    sidecars[0].write_text(json.dumps(header))
    new_ref = {'path': str(sidecars[0]), 'sha256': evaluation.checkpoint_sha256(sidecars[0])}
    refs['appearance_train_caches'][0] = new_ref
    train[-1]['appearance_compatibility']['sidecar_ref'] = new_ref
    proof['current_policy_adapter_sha256'] = 'a' * 64
    saved['identity']['appearance']['compatibility_report_sha256'] = __import__('hashlib').sha256(
        json.dumps(proof, sort_keys=True).encode()).hexdigest()
    saved['identity']['source']['source_sha256'].update(
        {'current_policy_features.py': 'e' * 64, 'current_policy_collection.py': 'e' * 64})
    monkeypatch.setattr(evaluation, 'source_identity', lambda: deepcopy(saved['identity']['source']))
    calls = []
    def adapter(actual_train, actual_val, *, check_hashes):
        assert actual_train == train_paths and actual_val == val_paths and check_hashes is True
        calls.append(True)
        return train, validation, proof
    monkeypatch.setitem(sys.modules, 'drone_nav.current_policy_features',
                        SimpleNamespace(validate_appearance_cache_splits=adapter))
    assert evaluation.verify_references(saved) == refs
    assert calls == [True]
    proof['current_policy_adapter_sha256'] = 'b' * 64
    with pytest.raises(ValueError, match='compatibility report'):
        evaluation.verify_references(saved)


def test_current_policy_reader_validates_real_mixed_sidecars_and_rejects_actor_relabeling(
        appearance_references, tmp_path, monkeypatch):
    from test_current_policy_features import current_source, build_current
    from drone_nav import current_policy_features as current
    saved, _, _ = appearance_references
    monkeypatch.setattr(current, '_load_current', lambda path, **kwargs: json.loads(Path(path).read_text()))
    refs = saved['identity']['references']
    new_sidecars = []
    for split, seed, appearance_seed in (('train', 850000, 4100000), ('validation', 950000, 5100000)):
        raw, parent, quality = current_source(tmp_path / ('current-' + split),
            split=split, seed=seed, appearance_seed=appearance_seed)
        path = build_current(raw, parent, quality, tmp_path / ('current-cache-' + split))
        reference = {'path': str(path), 'sha256': evaluation.checkpoint_sha256(path)}
        refs['appearance_train_caches' if split == 'train' else 'appearance_validation_caches'].append(reference)
        saved['train_scene_seeds' if split == 'train' else 'validation_scene_seeds'].append(seed)
        new_sidecars.append(path)
    train, validation, proof = current.validate_appearance_cache_splits(
        [item['path'] for item in refs['train_caches'] + refs['appearance_train_caches']],
        [item['path'] for item in refs['validation_caches'] + refs['appearance_validation_caches']])
    saved['identity']['appearance'].update(
        compatibility_report_sha256=__import__('hashlib').sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest(),
        resolved_cache_refs=[m['resolved_cache_ref'] for m in train[len(refs['train_caches']):]
                             + validation[len(refs['validation_caches']):]])
    saved['identity']['source'] = evaluation.source_identity()
    assert evaluation.verify_references(saved) == refs
    assert saved['identity']['epoch_samples'] == 25
    header = json.loads(new_sidecars[0].read_text())
    header['behavior_checkpoint_sha256'] = saved['model_metadata']['parent_checkpoint_sha256']
    new_sidecars[0].write_text(json.dumps(header))
    refs['appearance_train_caches'][-1]['sha256'] = evaluation.checkpoint_sha256(new_sidecars[0])
    with pytest.raises(ValueError, match='behavior_checkpoint_sha256|behavior checkpoint'):
        evaluation.verify_references(saved)


def test_both_training_schemas_validate_without_changing_the_model_contract():
    old, new = checkpoint(), retention_checkpoint()
    assert old['model_contract'] == new['model_contract']
    assert evaluation.validate_checkpoint(old, old['environment_metadata'], [650040])['evaluation_role'] == 'development'
    assert evaluation.validate_checkpoint(new, new['environment_metadata'], [650040])['evaluation_role'] == 'development'
    for changes in (
        {'train_source_weights': {'anchor': .5, 'retention': 0., 'dagger': .5}},
        {'validation_source_weights': {'anchor': .25, 'retention': .25, 'dagger': .5}},
        {'retention_supervision': 'raw_teacher_labels'},
        {'source_weights': {'anchor': .5, 'dagger': .5}},
    ):
        changed = deepcopy(new)
        changed['identity'].update(changes)
        with pytest.raises(ValueError, match='weights or supervision'):
            evaluation.validate_checkpoint(changed, changed['environment_metadata'], [650040])


def test_v2_references_verify_real_retention_masks_and_unchanged_base_epoch(retained_references):
    saved, view, train, _ = retained_references
    checked = evaluation.verify_references(saved)
    assert checked == saved['identity']['references']
    descriptor = json.loads(view.read_text())
    assert descriptor['included_count'] == descriptor['n'] == 18
    assert descriptor['source_teacher_endpoint_count'] == 17
    assert descriptor['teacher_invalid_parent_target_rows'] == 1
    assert np.load(descriptor['episodes'][0]['source_endpoint_mask_ref']['path'])[1] == 0
    assert saved['identity']['epoch_samples'] == 25  # No extra retention optimizer budget.


@pytest.mark.parametrize('mutation', ['view_mask', 'teacher_mask_flag', 'wrong_actor', 'missing_view',
                                    'duplicate_view', 'inflated_epoch', 'v1_extra_view', 'validation_group'])
def test_v2_reference_tampering_and_cross_objective_overlap_remain_strict(retained_references, mutation):
    saved, view, _, val = retained_references
    if mutation in ('view_mask', 'teacher_mask_flag', 'wrong_actor'):
        descriptor = json.loads(view.read_text())
        if mutation == 'view_mask':
            descriptor['episodes'][0]['retention_mask']['sha256'] = '0' * 64
        elif mutation == 'teacher_mask_flag':
            descriptor['source_DAgger_masks_unchanged'] = False
        else:
            descriptor['behavior_checkpoint_sha256'] = 'f' * 64
        view.write_text(json.dumps(descriptor))
        # Even a changed descriptor with a matching outer file hash must fail
        # the real selection/actor/mask provenance validator.
        saved['identity']['references']['retention_views'][0]['sha256'] = evaluation.checkpoint_sha256(view)
    elif mutation == 'missing_view':
        saved['identity']['references']['retention_views'] = []
    elif mutation == 'duplicate_view':
        saved['identity']['references']['retention_views'] *= 2
    elif mutation == 'inflated_epoch':
        saved['identity']['epoch_samples'] += 18
    elif mutation == 'v1_extra_view':
        saved['identity']['schema'] = evaluation.TRAINER_V1
    else:
        changed = json.loads(val.read_text())
        selected = json.loads(view.read_text())['episodes'][0]
        changed['episodes'][0]['scene_group_id'] = selected['scene_group_id']
        val.write_text(json.dumps(changed))
        saved['identity']['references']['validation_caches'][1]['sha256'] = evaluation.checkpoint_sha256(val)
    with pytest.raises(ValueError):
        evaluation.verify_references(saved)


def test_v2_retention_validation_source_is_bound_to_training_source():
    saved = retention_checkpoint()
    current = deepcopy(saved['identity']['source'])
    evaluation.validate_training_source(saved, current)
    current['source_sha256']['retention_features.py'] = 'f' * 64
    with pytest.raises(ValueError, match='source differs'):
        evaluation.validate_training_source(saved, current)


def test_strict_model_metadata_training_identity_and_frozen_evidence():
    saved = checkpoint()
    settings = saved['environment_metadata']
    assert not evaluation.validate_checkpoint(saved, settings, [650040])['unseen_test_claim']
    valid = evaluation.validate_checkpoint(saved, settings, [700120], evaluation_role='held_out', selected_candidate=True)
    assert valid['unseen_test_claim'] and valid['evaluation_scene_seeds'] == [700120]
    for changes, message in [
        ({'model_contract': 'legacy'}, 'model contract'),
        ({'checkpoint_type': 'evaluation-only-weight-edit'}, 'unedited'),
        ({'identity': []}, 'unedited'),
        ({'environment_metadata': {}}, 'environment metadata'),
        ({'contract_hash': 'f' * 64}, 'environment metadata'),
        ({'model_metadata': {}}, 'model metadata'),
        ({'model_metadata': dict(saved['model_metadata'], parent_loaded=False)}, 'parent/encoder'),
        ({'update_evidence': {'frozen_unchanged': False}}, 'frozen-parent'),
        ({'identity': dict(saved['identity'], context_length=64)}, 'training identity'),
    ]:
        with pytest.raises(ValueError, match=message):
            evaluation.validate_checkpoint(dict(saved, **changes), settings, [650040])
    with pytest.raises(ValueError, match='restored model'):
        evaluation.validate_checkpoint(saved, settings, [650040], expected_model_metadata={})
    with pytest.raises(ValueError, match='explicitly selected'):
        evaluation.validate_checkpoint(saved, settings, [700120], evaluation_role='held_out')


def test_recursive_seed_lineage_consumed_tests_and_fresh_reservations():
    saved = checkpoint()
    saved['identity']['lineage'] = {'parent': {'reserved_train_scene_seeds': [100000],
        'reserved_validation_scene_seeds': [200000], 'retired_test_scene_seeds': [300007]}}
    settings = saved['environment_metadata']
    for seed in (100000, 200000, 300007, 400000, 500000):
        with pytest.raises(ValueError, match='overlap'):
            evaluation.validate_checkpoint(saved, settings, [seed])
    for seed in (600000, 600200, 650040, 700000, 700119):
        with pytest.raises(ValueError, match='overlap'):
            evaluation.validate_checkpoint(saved, settings, [seed], evaluation_role='held_out', selected_candidate=True)
    with pytest.raises(ValueError, match='reserved_test'):
        evaluation.validate_checkpoint(saved, settings, [800000], evaluation_role='held_out', selected_candidate=True)
    report = evaluation.validate_checkpoint(saved, settings, [700119])
    assert report['test_selection_overlap'] == [700119] and not report['unseen_test_claim']
    assert len(report['reservation_sha256']) == 64
    saved['identity']['lineage']['parent']['reserved_train_scene_seeds'] = [True]
    with pytest.raises(ValueError, match='seed reservations'):
        evaluation.validate_checkpoint(saved, settings, [650040])


def test_training_inference_source_hashes_must_match_but_reporter_may_be_new():
    saved = checkpoint()
    current = deepcopy(saved['identity']['source'])
    current['source_sha256']['recovery_evaluate.py'] = 'f' * 64
    evaluation.validate_training_source(saved, current)
    current['source_sha256']['action_temporal_model.py'] = 'f' * 64
    with pytest.raises(ValueError, match='source differs'):
        evaluation.validate_training_source(saved, current)


def test_immutable_teacher_parent_cache_and_ledger_references(tmp_path, monkeypatch):
    from drone_nav import recovery_training
    saved = checkpoint()
    values = {'parent': b'original parent', 'teacher_quality': b'{"schema":"quality","gate":{"accepted":true}}',
              'evaluation_ledger': json.dumps({'development_scene_seeds': [650040], 'test_selection_scene_seeds': [700000],
                                               'reserved_test_scene_seeds': [700120]}).encode(),
              'train': b'{}', 'validation': b'{}'}
    refs = {}
    for name, data in values.items():
        path = tmp_path / (name + '.json')
        path.write_bytes(data)
        refs[name] = {'path': str(path), 'sha256': evaluation.checkpoint_sha256(path)}
    references = {key: refs[key] for key in ('parent', 'teacher_quality', 'evaluation_ledger')}
    references.update(train_caches=[refs['train']], validation_caches=[refs['validation']])
    saved['model_metadata']['parent_checkpoint_sha256'] = refs['parent']['sha256']
    for key, split, seed in (('train', 'train', 400000), ('validation', 'validation', 500000)):
        manifest = {'split': split, 'source_name': 'dagger', 'status': 'complete',
                    'parent_checkpoint_sha256': refs['parent']['sha256'],
                    'encoder_sha256': saved['model_metadata']['encoder_sha256'],
                    'source_environment_metadata': saved['environment_metadata'],
                    'source_contract_hash': saved['contract_hash'], 'episodes': [{'seed': seed}]}
        Path(refs[key]['path']).write_text(json.dumps(manifest))
        refs[key]['sha256'] = evaluation.checkpoint_sha256(Path(refs[key]['path']))
    saved['identity']['references'] = references
    teacher = {'quality_report_sha256': refs['teacher_quality']['sha256']}
    saved['identity']['teacher'] = teacher
    checked_arguments = []
    monkeypatch.setattr(recovery_training, 'verify_teacher_quality',
                        lambda report, manifests, sha: checked_arguments.append((report, manifests, sha)) or teacher)
    assert evaluation.verify_references(saved) == references
    assert checked_arguments[0][2] == refs['teacher_quality']['sha256']
    assert {manifest['split'] for manifest in checked_arguments[0][1]} == {'train', 'validation'}
    Path(refs['teacher_quality']['path']).write_text('{}')
    with pytest.raises(ValueError, match='file hash differs'):
        evaluation.verify_references(saved)


def test_resume_identity_and_episode_validation():
    identity = {'checkpoint_sha256': 'a' * 64, 'source': {'commit': 'x'}, 'modes': ['normal']}
    evaluation.validate_resume({'schema': evaluation.SCHEMA, 'status': 'partial', 'identity': identity}, identity)
    for changed in ({'checkpoint_sha256': 'b' * 64}, {'source': {'commit': 'y'}}, {'modes': ['action_zero']}):
        with pytest.raises(ValueError, match='identity differs'):
            evaluation.validate_resume({'schema': evaluation.SCHEMA, 'status': 'partial', 'identity': {**identity, **changed}}, identity)
    first = run(episodes=1, max_steps=1)
    first['status'] = 'partial'
    for change in ({'seed': 1}, {'mode': 'action_zero'}, {'family': '/secret'}, {'suite': 'other'}):
        malformed = deepcopy(first)
        malformed['episodes'][0].update(change)
        with pytest.raises(ValueError, match='Resume episode identity'):
            run(previous_report=malformed, episodes=1, max_steps=1)
    duplicate = deepcopy(first)
    duplicate['episodes'] *= 2
    with pytest.raises(ValueError, match='Resume episode identity'):
        run(previous_report=duplicate, episodes=1, max_steps=1)


def test_cli_refuses_overwrite_cpu_fallback_and_unselected_heldout_before_loading(tmp_path, monkeypatch):
    existing = tmp_path / 'existing.json'
    existing.write_text('preserve')
    base = ['--checkpoint', str(tmp_path / 'missing.pt')]
    with pytest.raises(SystemExit):
        evaluation.main(base + ['--output', str(existing)])
    assert existing.read_text() == 'preserve'
    with pytest.raises(SystemExit):
        evaluation.main(base + ['--output', str(tmp_path / 'new.json'), '--device', 'cpu'])
    with pytest.raises(SystemExit):
        evaluation.main(base + ['--output', str(tmp_path / 'new.json'), '--evaluation-role', 'held_out'])
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    with pytest.raises(SystemExit):
        evaluation.main(base + ['--output', str(tmp_path / 'new.json')])


@pytest.mark.parametrize('mutation', [None, 'checkpoint', 'source'])
def test_main_compact_proof_and_changed_checkpoint_or_source_rejected(tmp_path, monkeypatch, mutation):
    torch = pytest.importorskip('torch')
    from drone_nav import action_temporal_model, temporal_training
    saved = checkpoint()
    saved['identity']['huge_ancestry'] = 'must not be copied' * 200_000
    saved['identity']['teacher'] = {'quality_report_sha256': 'f' * 64}
    path, parent, output = tmp_path / 'model.pt', tmp_path / 'parent.pt', tmp_path / 'report.json'
    path.write_bytes(b'checkpoint')
    parent.write_bytes(b'parent')
    references = {'parent': {'path': str(parent), 'sha256': saved['model_metadata']['parent_checkpoint_sha256']}}
    fixed_source = deepcopy(saved['identity']['source'])
    weight = torch.tensor([1.])
    real_equal = torch.equal
    class Model:
        model_contract = saved['model_contract']
        parent = SimpleNamespace(state_dict=lambda: {'weight': weight}, parameters=lambda: [])
        def __init__(self, context_length):
            assert context_length == 128
        def parameter_metadata(self):
            return deepcopy(saved['model_metadata'])
        def to(self, value):
            assert value == 'mps'
            return self
        def eval(self):
            return self
    class Result:
        def cpu(self):
            return self
        def numpy(self):
            return np.zeros((3, 3), dtype=np.float32)
    class ModelSession:
        def __init__(self, model):
            self.features, self.states, self.actions = deque(), deque(), deque()
        def reset(self):
            self.features.clear(); self.states.clear(); self.actions.clear()
        def predict(self, frame, state, action9):
            if mutation == 'checkpoint':
                path.write_bytes(b'changed checkpoint')
            for history in (self.features, self.states, self.actions):
                history.append(1)
            return Result()
    source_calls = []
    def current_source():
        source_calls.append(1)
        if mutation == 'source' and len(source_calls) > 1:
            return {**fixed_source, 'git_revision': 'b' * 40}
        return deepcopy(fixed_source)
    monkeypatch.setattr(evaluation, 'source_identity', current_source)
    monkeypatch.setattr(evaluation, 'verify_references', lambda _: references)
    monkeypatch.setattr(temporal_training, 'tensor_fingerprint', lambda model, trainable: ('a' if trainable else 'd') * 64)
    monkeypatch.setattr(action_temporal_model, 'ActionTemporalWaypointPlanner', Model)
    monkeypatch.setattr(action_temporal_model, 'ActionTemporalPlannerSession', ModelSession)
    monkeypatch.setattr(action_temporal_model, 'load_action_temporal_state', lambda *args: None)
    monkeypatch.setitem(sys.modules, 'drone_nav.planner_sim', SimpleNamespace(
        PlannerEnv=Env, WaypointTracker=Tracker, planner_settings=lambda _: saved['environment_metadata']))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        backends=SimpleNamespace(mps=SimpleNamespace(is_built=lambda: True, is_available=lambda: True)),
        set_num_threads=lambda _: None, manual_seed=lambda _: None, use_deterministic_algorithms=lambda _: None,
        load=lambda source, **kwargs: saved if Path(source) == path else {'model_contract': action_temporal_model.PARENT_MODEL_CONTRACT, 'model': {'weight': weight}},
        from_numpy=lambda value: value, equal=real_equal))
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK', raising=False)
    args = ['--checkpoint', str(path), '--output', str(output), '--episodes', '1', '--max-steps', '17', '--max-seconds', '30', '--source-commit', 'a' * 40]
    if mutation:
        with pytest.raises(RuntimeError, match='changed during evaluation'):
            evaluation.main(args)
        report = json.loads(output.read_text())
        assert report['status'] == 'failed' and report['verification_status'] == 'failed'
        assert report.get('checkpoint_unchanged') is not True
    else:
        assert evaluation.main(args) == 0
        report = json.loads(output.read_text())
        assert report['status'] == 'complete' and report['verification_status'] == 'verified'
        assert report['source_unchanged'] and report['checkpoint_unchanged'] and report['frozen_parent_unchanged']
        assert len(output.read_bytes()) < 100_000
        assert 'huge_ancestry' not in output.read_text()
        assert report['evaluation_role'] == 'development' and not report['unseen_test_claim']
