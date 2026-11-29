import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from drone_nav import physical_selection as physical
from drone_nav.recovery96_evaluation import OUTCOME_POINTS, SCENARIOS, evaluation_plan


def suite(*, baseline_completion=False, extra_completion=False, extra_collision=False, terminal_distance=3.):
    routes = [dict(seed=case['seed'], family=case['family'], split='development', goal=(0., 0.))
              for case in evaluation_plan('monitor')]
    plan = evaluation_plan('full')
    flights = []
    for case in plan:
        status = 'timeout'
        if baseline_completion and case == plan[0] or extra_completion and case == plan[6]:
            status = 'success'
        if extra_collision and case == plan[3]:
            status = 'collision'
        position = [0., 0., 1.] if status == 'success' else [terminal_distance, 0., 1.]
        flights.append(dict(case, status=status, trace=[dict(post_action_privileged_diagnostic=dict(world_position=position))]))
    indices = {scenario: sum(OUTCOME_POINTS[row['status']] for row in flights if row['scenario'] == scenario) / 20
               for scenario in SCENARIOS}
    score = sum(weight * indices[scenario] for weight, scenario in zip((.7, .15, .15), SCENARIOS))
    return dict(complete=True, suite='full', registration=physical.FULL60_REGISTRATION, split='development',
                teacher_used=False, simulator_only=True, registered_plan=plan, outcome_points=OUTCOME_POINTS,
                epoch=5, checkpoint_sha256='a' * 64, flights=flights, score_percent=100 * score), routes


def test_prefers_full_course_completion_and_requires_joint_physical_improvement():
    reference = physical.metrics(*suite())
    candidate = physical.metrics(*suite(baseline_completion=True, terminal_distance=2.))
    collision = physical.metrics(*suite(baseline_completion=True, extra_collision=True, terminal_distance=2.))
    no_completion = physical.metrics(*suite(terminal_distance=1.))
    assert candidate['baseline_median_terminal_distance_m'] == 2.
    assert candidate['selection_key'] > collision['selection_key'] > no_completion['selection_key']
    assert physical.improvement(candidate, reference)['eligible']
    assert not physical.improvement(collision, reference)['eligible']
    assert not physical.improvement(no_completion, reference)['eligible']
    assert not physical.improvement(dict(candidate, historical_score_percent=2.90), reference)['eligible']


def test_physical_metrics_reject_incomplete_registered_evidence():
    raw, routes = suite()
    with pytest.raises(ValueError, match='complete'):
        physical.metrics(dict(raw, complete=False), routes)


def test_epoch_zero_reference_matches_report_receipt_and_each_trace(tmp_path, monkeypatch):
    from drone_nav import dense_warmstart_preflight as probe

    raw, routes = suite()
    plan = raw['registered_plan']
    for route, case in zip(routes, evaluation_plan('monitor'), strict=True):
        route['id'] = case['layout_id']
    monkeypatch.setattr(probe, 'reviewed_geometry', lambda _route: None)
    identity = dict(parent_sha256='a' * 64, catalog_sha256='b' * 64, mapper_config={}, stella={}, camera={},
                    manifests={'train': 'c' * 64})
    receipt = dict(schema='joint-warmstart-simulator-preflight-v1', epoch=0, optimizer_steps=0,
                   registration=physical.FULL60_REGISTRATION, split='development', simulator_only=True,
                   teacher_used=False, parent_sha256=identity['parent_sha256'], catalog_sha256=identity['catalog_sha256'],
                   mapper_config={}, engine_identity={}, camera={}, train_manifest_sha256=identity['manifests']['train'],
                   model=dict(model_contract=physical.BASELINE_MODEL))
    physical.atomic_json(tmp_path / 'receipt.json', receipt)
    receipt_sha = physical.file_hash(tmp_path / 'receipt.json')
    exits = iter([7, 6, 0])
    exit_budgets = dict(zip(SCENARIOS, exits, strict=True))
    route_ids = {(route['seed'], route['family']): route['id'] for route in routes}
    for case in plan:
        scenario = case['scenario']
        exit_budget = exit_budgets[scenario]
        exit_budgets[scenario] -= 1
        status = 'exit' if exit_budget > 0 else 'collision'
        trace = [dict(step=0, timestamp=0., tracking_status='lost', action=[0., 0., 0.],
                      post_action_privileged_diagnostic=dict(timestamp=.05, world_position=[3., 0., 1.],
                                                             success=False, collision=status == 'collision'))]
        physical.atomic_json(tmp_path / (case['episode_id'] + '.json'), dict(
            case, epoch=0, status=status, trace=trace, receipt_sha256=receipt_sha,
            route_id=route_ids[case['seed'], case['family']]))
    probe.complete_report(tmp_path, routes, receipt_sha)
    identity['publication_baseline'] = physical.reference_identity(tmp_path)
    baseline = physical.reference_metrics(tmp_path, routes, identity)
    assert baseline['historical_score_percent'] == pytest.approx(2.90)
    assert baseline['counts']['exit'] == 13
    first = tmp_path / (plan[0]['episode_id'] + '.json')
    first.write_text(first.read_text() + '\n')
    with pytest.raises(ValueError, match='differs from its report'):
        physical.reference_metrics(tmp_path, routes, identity)


@pytest.mark.parametrize(('has_eligible', 'expected_epoch'), [(True, 10), (False, 5)])
def test_freeze_requires_all_slots_and_prefers_earliest_equal_eligible_rank(tmp_path, monkeypatch,
                                                                         has_eligible, expected_epoch):
    from drone_nav import real_slam_async_flights as worker

    run = tmp_path / 'combined'
    jobs = run / 'evaluation-jobs'
    jobs.mkdir(parents=True)
    identity = dict(publication_baseline={'report_sha256': 'r' * 64},
                    parent_weight_transfer='fresh map encoder')
    physical.atomic_json(run / 'identity.json', identity)
    candidate = physical.metrics(*suite(baseline_completion=True, terminal_distance=2.))
    unsafe_winner = physical.metrics(*suite(baseline_completion=True, extra_completion=True, extra_collision=True,
                                           terminal_distance=2.))
    assert unsafe_winner['selection_key'] > candidate['selection_key']
    reference = physical.metrics(*suite())
    monkeypatch.setattr(physical, 'reference_metrics', lambda *_: reference)
    def evidence(epoch):
        path = run / f'selection-{epoch:03d}.json'
        return dict(state='complete', evaluation_sha256='e' * 64, selection_sha256=physical.file_hash(path))
    monkeypatch.setattr(worker, 'verify_completion', lambda _, epoch: evidence(epoch))

    for epoch in range(5, 151, 5):
        metrics = candidate if epoch > 5 and has_eligible else unsafe_winner
        physical.atomic_json(run / f'selection-{epoch:03d}.json', dict(metrics, epoch=epoch))
        status = evidence(epoch) if epoch < 150 else dict(evidence(epoch), state='running')
        physical.atomic_json(jobs / f'status-{epoch:03d}.json', status)
    with pytest.raises(ValueError, match='150'):
        physical.finalize(run, 150, tmp_path, identity, [])
    physical.atomic_json(jobs / 'status-150.json', evidence(150))
    final = physical.finalize(run, 150, tmp_path, identity, [])
    assert final['epoch'] == expected_epoch and final['eligible'] is has_eligible and final['split'] == 'development'
    assert final['selection_rule'] == physical.FINAL_RULE
    assert final['initialization'] == 'fresh map encoder'
    assert physical.finalize(run, 150, tmp_path, identity, []) == final


def test_private_publication_requires_exact_frozen_and_separate_reserved_evidence(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'publish-private-model.py'
    spec = importlib.util.spec_from_file_location('private_model', path)
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    evaluation = dict(selection_policy=physical.SCHEMA)
    args = SimpleNamespace(checkpoint=tmp_path / 'epoch-005.pt', evaluation=tmp_path / 'evaluation-005.json',
                           reserved_results=tmp_path / 'reserved.json')
    args.evaluation.write_text(json.dumps(evaluation))
    identity = tmp_path / 'identity.json'
    selection = tmp_path / 'selection-005.json'
    freeze = tmp_path / 'physical-selection-final.json'
    reference = {'report_sha256': 'c' * 64}
    identity.write_text(json.dumps(dict(publication_baseline=reference)))
    candidate = dict(historical_score_percent=10.)
    selection.write_text(json.dumps(candidate))
    frozen = dict(schema=physical.FINAL_SCHEMA, split='development', complete=True, eligible=True,
                  epoch=5, checkpoint_sha256='b' * 64, total_epochs=150, evaluation_sha256=physical.file_hash(args.evaluation),
                  selection_sha256=physical.file_hash(selection), identity_sha256=physical.file_hash(identity),
                  reference=reference, candidate=candidate, criteria={'gate': True})
    freeze.write_text(json.dumps(frozen))
    jobs = tmp_path / 'evaluation-jobs'
    jobs.mkdir()
    job = jobs / 'epoch-005.json'
    job.write_text('{}')
    evidence = {key: frozen[key] for key in ('epoch', 'checkpoint_sha256', 'evaluation_sha256', 'selection_sha256')}
    (jobs / 'status-005.json').write_text(json.dumps(dict(evidence, state='complete', stage='complete',
                                                         job_sha256=physical.file_hash(job))))
    reserved = dict(schema='stella-final20-new-layouts-v1', split='reserved_test', complete=True, selection_eligible=False,
                    simulator_only=True, teacher_used=False, supervisor_used=False, epoch=5,
                    checkpoint_sha256='b' * 64, selection_sha256=physical.file_hash(freeze),
                    flights=[dict(episode_id=str(i), layout_id=str(i // 3), split='reserved_test') for i in range(60)],
                    registered_flights=60, registered_layouts=20)
    args.reserved_results.write_text(json.dumps(reserved))
    publisher.validate_physical_gate(args, evaluation, 'b' * 64, 5)
    args.reserved_results.write_text(json.dumps(dict(reserved, complete=False)))
    with pytest.raises(ValueError, match='Reserved evidence'):
        publisher.validate_physical_gate(args, evaluation, 'b' * 64, 5)
    freeze.write_text(json.dumps(dict(frozen, eligible=False)))
    with pytest.raises(ValueError, match='eligible frozen'):
        publisher.validate_physical_gate(args, evaluation, 'b' * 64, 5)


@pytest.mark.parametrize('marker', ['publication_baseline', 'dense19-fresh-map-full-finetune-v1'])
def test_copied_improved_checkpoint_still_requires_gate(tmp_path, marker):
    import torch

    path = Path(__file__).resolve().parents[1] / 'scripts' / 'publish-private-model.py'
    spec = importlib.util.spec_from_file_location('private_model', path)
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    checkpoint = tmp_path / 'epoch-005.pt'
    payload = {'publication_baseline': {}} if marker == 'publication_baseline' else {'optimization_recipe': marker}
    torch.save({'identity': payload}, checkpoint)
    args = SimpleNamespace(checkpoint=checkpoint)
    with pytest.raises(ValueError, match='frozen development selection'):
        publisher.validate_physical_gate(args, {}, physical.file_hash(checkpoint), 5)
