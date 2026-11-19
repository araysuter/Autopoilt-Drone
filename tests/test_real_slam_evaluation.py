import json
from concurrent.futures.process import BrokenProcessPool

import pytest

from drone_nav import real_slam_evaluation as evaluation
from drone_nav.real_slam_model import MODEL_CONTRACTS, MAP_PREPROCESSING


def identity():
    return {
        'model_contract': MODEL_CONTRACTS[96], 'map_size': 96, 'map_preprocessing': MAP_PREPROCESSING[96],
        'split': 'development', 'epoch': 5,
        'checkpoint_sha256': 'c' * 64, 'teacher_used': False, 'simulator_only': True,
        'registration': evaluation.REGISTRATION, 'suite': 'full', 'registered_plan': [],
        'route_ids': [], 'mapper_config': {}, 'mapper_realtime_target_fps': 20,
        'engine_identity': {'bridge_sha256': 'a' * 64, 'vocabulary_sha256': 'b' * 64},
        'slam_size': 448, 'outcome_points': evaluation.OUTCOME_POINTS, 'complete': False,
    }


def completed_row(case):
    return {**case, 'status': 'success', 'trace': [
        dict(step=0, timestamp=0., tracking_status='initializing', action=[0., 0., 0.],
             post_action_privileged_diagnostic=dict(timestamp=.05, world_position=[19., 0., 1.],
                                                    success=True, collision=False))
    ]}


def test_resume_preserves_prior_artifact_and_rejects_wrong_case(tmp_path):
    plan = evaluation.evaluation_plan('full')
    result = dict(identity(), registered_plan=plan)
    path = tmp_path / 'interrupted.json'
    case = plan[1]
    row = completed_row(case)
    path.write_text(json.dumps(dict(result, flights=[row])))
    original = path.read_bytes()

    rows, receipt = evaluation._resume_flights(path, result, plan)
    assert rows == {case['episode_id']: row}
    assert receipt['completed_cases'] == 1 and len(receipt['sha256']) == 64
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match='identity differs'):
        evaluation._resume_flights(path, dict(result, slam_size=640), plan)
    path.write_text(json.dumps(dict(result, flights=[row, row])))
    with pytest.raises(ValueError, match='duplicated'):
        evaluation._resume_flights(path, result, plan)
    row['trace'][0]['action'] = [0., 0., 2.]
    path.write_text(json.dumps(dict(result, flights=[row])))
    with pytest.raises(ValueError, match='control trace'):
        evaluation._resume_flights(path, result, plan)


@pytest.mark.parametrize('failure', [BrokenProcessPool('terminated'), RuntimeError('MPS backend out of memory')])
def test_worker_fallback_retains_published_cases(monkeypatch, failure):
    cases = evaluation.evaluation_plan('full')[:3]
    saved = {}
    fallback = []

    def fail_after_first(*_):
        yield completed_row(cases[1])
        raise failure

    monkeypatch.setattr(evaluation, '_parallel_flights', fail_after_first)
    monkeypatch.setattr(evaluation, 'policy_flight', lambda _, case, **kw: completed_row(case))
    completed = evaluation._scheduled_flights(None, cases, saved, 2, None, 448, None, fallback.append)
    row = next(completed)
    saved[row['episode_id']] = row
    assert [item['episode_id'] for item in completed] == [cases[i]['episode_id'] for i in (0, 2)]
    assert len(fallback) == 1


def test_data_errors_never_trigger_serial_fallback(monkeypatch):
    cases = evaluation.evaluation_plan('full')[:2]

    def invalid_data(*_):
        raise RuntimeError('unexpected Stella response')

    monkeypatch.setattr(evaluation, '_parallel_flights', invalid_data)
    callbacks = []
    with pytest.raises(RuntimeError, match='unexpected Stella response'):
        list(evaluation._scheduled_flights(None, cases, {}, 2, None, 448, None, callbacks.append))
    assert callbacks == []


def test_worker_limit_defaults_to_serial(monkeypatch):
    monkeypatch.delenv('DRONE_FULL60_WORKERS', raising=False)
    assert evaluation.full60_worker_count() == 1
    monkeypatch.setenv('DRONE_FULL60_WORKERS', '4')
    assert evaluation.full60_worker_count() == 4
    monkeypatch.setenv('DRONE_FULL60_WORKERS', '5')
    with pytest.raises(ValueError, match='DRONE_FULL60_WORKERS'):
        evaluation.full60_worker_count()
