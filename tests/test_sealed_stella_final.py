import json
from types import SimpleNamespace

import pytest

from drone_nav import sealed_stella_final as suite


def test_freeze_publishes_commitments_without_generating_geometry(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, 'exclusions', lambda *_: ('a'*64, [], {1}, {}))
    monkeypatch.setattr(suite, 'generate_suite_scene', lambda *_: pytest.fail('sealed geometry requested'))
    args = SimpleNamespace(root=tmp_path/'reserved', catalog='mock', exclude_seeds=[])
    suite.freeze(args)
    receipt = json.loads((args.root/'registration.json').read_text())
    assert receipt['flights'] == 60 and receipt['layouts'] == 20
    assert receipt['selection_eligible'] is False and receipt['training_eligible'] is False
    assert 'cases' not in receipt and 'seed' not in receipt
    assert (args.root/'salt.bin').stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        suite.freeze(args)


def test_mock_seed_commitment_and_exclusion(monkeypatch):
    monkeypatch.setattr(suite, 'DIVERSE_FAMILIES', ['mock'])
    initial = suite.descriptors(b'synthetic', set())
    blocked = {initial[0]['seed']}
    other = suite.descriptors(b'synthetic', blocked)
    assert other == suite.descriptors(b'synthetic', blocked)
    assert other[0]['seed'] not in blocked
    assert suite.SEED_BASE <= other[0]['seed'] < 2*suite.SEED_BASE


def test_footprint_ignores_order_and_tiny_roundoff():
    bounds = [0, 20, -7, 7]
    boxes = [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert suite.footprints(bounds, boxes) == suite.footprints(bounds, [boxes[1], [1.e-9, 1, 2, 3]])


def test_unfinished_or_ineligible_selection_cannot_unlock(tmp_path):
    (tmp_path/'physical-selection-final.json').write_text(json.dumps(dict(epoch=5, eligible=False)))
    with pytest.raises(ValueError, match='eligible'):
        suite.selected_checkpoint(SimpleNamespace(run=tmp_path))


def test_final_retries_same_checkpoint_and_refuses_new_candidate(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(suite, 'exclusions', lambda *_: ('a'*64, [], set(), {}))
    monkeypatch.setattr(suite, 'DIVERSE_FAMILIES', ['dummy'])
    args = SimpleNamespace(root=tmp_path/'reserved', run=tmp_path, catalog='mock', exclude_seeds=[])
    suite.freeze(args)
    checkpoint = tmp_path/'weights'
    checkpoint.write_bytes(b'synthetic')
    monkeypatch.setattr(suite, 'selected_checkpoint', lambda _: (checkpoint, 5, 'selection'))
    cases = [dict(episode_id=str(i), scenario=scenario) for i, scenario in enumerate(suite.SCENARIOS)]
    def synthetic_plan(*_):
        assert (args.root/'checkpoint-claim.json').exists()
        return cases
    monkeypatch.setattr(suite, 'final_cases', synthetic_plan)
    identity = dict(camera=dict(width=448), mapper_config={}, stella={})
    monkeypatch.setitem(sys.modules, 'drone_nav.real_slam_async_flights', SimpleNamespace(
        load_policy=lambda *_: (object(), identity), simulator_inputs=lambda *_: ([], None)))
    monkeypatch.setitem(sys.modules, 'drone_nav.velocity_training', SimpleNamespace(strict_mps=lambda: None))
    visited = []
    def fake_flight(_, case, **kwargs):
        visited.append(case['episode_id'])
        if visited == ['0','1']:
            raise RuntimeError('synthetic interruption')
        return dict(case, status='timeout')
    monkeypatch.setitem(sys.modules, 'drone_nav.real_slam_evaluation', SimpleNamespace(
        policy_flight=fake_flight, _check_completed_row=lambda *_: None))
    with pytest.raises(RuntimeError, match='interruption'):
        suite.evaluate(args)
    suite.evaluate(args)
    assert visited == ['0','1','1','2']
    result = json.loads((args.root/'final-results.json').read_text())
    assert result['complete'] and not result['selection_eligible']
    checkpoint.write_bytes(b'other')
    with pytest.raises(ValueError, match='another selection'):
        suite.evaluate(args)
