"""New actor/lineage identity around the unchanged 15-array flight writer."""
from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from drone_nav import current_policy_collection as data

# Reuse explicit CPU doubles from the existing producer tests; no simulator flights.
spec = importlib.util.spec_from_file_location('material_test_fixtures', Path(__file__).with_name('test_material_collection.py'))
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)


def collect_tiny_current(tmp_path, name='train', *, split='train', **kwargs):
    actor, reservations = tmp_path / 'actor.pt', tmp_path / 'reservations.json'
    if not actor.exists(): actor.write_bytes(b'test-only-current128-actor')
    if not reservations.exists(): reservations.write_text('[100000,840000,940000,960016,970000]')
    blocked = json.loads(reservations.read_text())
    return data.collect_current_policy_dataset(tmp_path / name, data.pilot_plan(split, blocked), actor,
        expected_parent_sha256=data.base.file_hash(actor), split=split, reservations_path=reservations,
        _test_mode=True, _actor_factory=fixtures.TinyMaterialActor, _env_factory=fixtures.TinyMaterialEnv,
        _teacher_factory=fixtures.TinyMaterialTeacher, **kwargs)


def test_new_balanced_groups_appearances_and_prior_blocks_are_disjoint():
    from drone_nav.material_collection import pilot_plan as old_plan
    plans = [data.pilot_plan(split, []) for split in ('train', 'validation')]
    previous = [old_plan(split, []) for split in ('train', 'validation')]
    new = [e for p in plans for e in p['episodes']]
    old = [e for p in previous for e in p['episodes']]
    assert len(new) == 60 and len({e['seed'] for e in new}) == 60
    assert {e['seed'] for e in new}.isdisjoint(e['seed'] for e in old)
    assert {e['appearance_seed'] for e in new}.isdisjoint(e['appearance_seed'] for e in old)
    assert not ({e['seed'] for e in new} & data.PROTECTED_EVALUATION_SEEDS)
    for plan, count in zip(plans, (2, 1)):
        assert Counter(e['family'] for e in plan['episodes']) == dict.fromkeys(data.DIVERSE_FAMILIES, count)
        assert sum(e['scene_perturbation'] is not None for e in plan['episodes']) == len(plan['episodes']) // 2
        assert all(e['mode'] == 'student' for e in plan['episodes'])
    for split, seed in [('train', 850001), ('validation', 950001)]:
        with pytest.raises(ValueError, match='overlap'): data.pilot_plan(split, [seed])
    assert data.checkpoint_scene_seeds({'optimizer': {0: {'step': 1}}, 'ancestry': [
        {'train_scene_seeds': [850005]}, {'episodes': [{'family': 'side_switch', 'seed': 950003}]}]}) == {850005, 950003}


def test_causal_executed_history_invalid_labels_and_behavior_encoder_separation(tmp_path):
    fixtures.TinyMaterialActor.seen_actions = []
    path = collect_tiny_current(tmp_path, max_new_episodes=1)
    value = data.validate_current_policy_manifest(path, require_complete=False)
    assert value['status'] == 'collecting' and not value['production_eligible']
    assert value['material_dataset_contract'] == data.DATASET_CONTRACT
    assert value['behavior_checkpoint_sha256'] == value['parent_checkpoint_sha256']
    assert value['encoder_parent_checkpoint_sha256'] == data.ENCODER_PARENT_SHA256
    episode = value['episodes'][0]
    arrays = {key: np.load(path.parent / episode[key]) for key in data.base.ARRAY_SPECS}
    assert len(arrays) == 15 and episode['n'] == 3
    assert not arrays['expert_valid'].all()
    np.testing.assert_array_equal(arrays['endpoint_masks'], arrays['expert_valid'])
    np.testing.assert_array_equal(fixtures.TinyMaterialActor.seen_actions[0], np.zeros(9, np.float32))
    np.testing.assert_array_equal(fixtures.TinyMaterialActor.seen_actions[1],
        data.base.previous_interval_action9(arrays['executed_commands'], arrays['action_counts'], 1))
    assert set(episode['material_source_hashes']) == set(data.MATERIAL_FILES)


def test_full_real_writer_validator_and_resume_do_not_recollect_completed_rows(tmp_path):
    path = collect_tiny_current(tmp_path, max_new_episodes=1)
    before = json.loads(path.read_text())['episodes'][0]['hashes']
    collect_tiny_current(tmp_path, resume=True)
    value = data.validate_current_policy_manifest(path)
    assert len(value['episodes']) == 40 and value['episodes'][0]['hashes'] == before
    assert all(not e['outcome']['success'] for e in value['episodes'])  # failures preserved
    with pytest.raises(FileExistsError): collect_tiny_current(tmp_path)
    snapshot = path.parent / 'source-snapshot' / 'current_policy_collection.py'
    snapshot.write_text(snapshot.read_text() + '\n# tampered\n')
    with pytest.raises(ValueError, match='snapshot'): data.validate_current_policy_manifest(path)


def test_production_rejects_wrong_actor_and_injected_factory_before_gpu(tmp_path):
    with pytest.raises(ValueError, match='epoch6'):
        data.collect_current_policy_dataset(tmp_path/'out', {}, tmp_path/'missing.pt',
            expected_parent_sha256=data.ENCODER_PARENT_SHA256, split='train', reservations_path=tmp_path/'r.json')
    with pytest.raises(ValueError, match='test-only'):
        data.collect_current_policy_dataset(tmp_path/'out', {}, tmp_path/'missing.pt',
            expected_parent_sha256=data.PARENT_SHA256, split='train', reservations_path=tmp_path/'r.json',
            _actor_factory=fixtures.TinyMaterialActor)


def test_proof_rejects_context_epoch_parent_or_unverified_refs():
    proof = {'checkpoint_sha256': data.PARENT_SHA256, 'epoch': 6, 'completed_epochs': 6,
        'model_contract': data.ACTOR_CONTRACT, 'frozen_parent_sha256': data.ENCODER_PARENT_SHA256,
        'frozen_parent_tensors_bitwise_equal': True, 'training_reference_hashes_verified': True,
        'source': {'source_sha256': {'recovery_teacher.py': 'a'*64}}}
    data.validate_actor_proof(proof)
    for key, wrong in [('epoch', 1), ('completed_epochs', 1), ('model_contract', 'context16'),
                       ('checkpoint_sha256', 'b'*64), ('frozen_parent_sha256', 'c'*64),
                       ('frozen_parent_tensors_bitwise_equal', False), ('training_reference_hashes_verified', False)]:
        with pytest.raises(ValueError): data.validate_actor_proof({**proof, key: wrong})
