"""Physical checkpoint ranking for the opt-in simulator development arm."""
from __future__ import annotations

from collections import Counter
from math import dist, isclose, isfinite
from pathlib import Path
from statistics import median
import json

from .attitude_collection import atomic_json, file_hash
from .repair_evaluation_metrics import FULL60_REGISTRATION, selection_metrics
from .recovery96_evaluation import OUTCOME_POINTS, SCENARIOS, evaluation_plan

SCHEMA = 'stella-physical-selection-v1'
FINAL_SCHEMA = 'stella-physical-selection-final-v1'
FINAL_RULE = 'highest physical rank among eligible candidates, or highest physical rank if none eligible'
MIN_REFERENCE_PERCENT = 2.90
PHYSICAL_KEY_FIELDS = (
    'baseline_completions', 'negative_baseline_collisions', 'negative_baseline_exits',
    'negative_baseline_median_terminal_distance_m', 'total_completions', 'negative_total_collisions',
    'negative_median_terminal_distance_m',
)
BASELINE_MODEL = 'stella-rgb224-map3x96-gru512-sim-gps-goal-history-orb400-v1'


def metrics(result, routes):
    overall = selection_metrics(result)
    goals = {(row['seed'], row['family']): (*row['goal'], 1.) for row in routes if row['split'] == 'development'}
    cases = evaluation_plan('full')
    if set(goals) != {(case['seed'], case['family']) for case in cases}:
        raise ValueError('Terminal distances require all twenty matching development goals')
    distances = {scenario: [] for scenario in SCENARIOS}
    for flight in result['flights']:
        position = flight['trace'][-1]['post_action_privileged_diagnostic']['world_position']
        distance = dist(position, goals[flight['seed'], flight['family']])
        if not isfinite(distance):
            raise ValueError('Terminal distance is not finite')
        distances[flight['scenario']].append(distance)
    baseline = overall['counts_by_scenario']['baseline']
    total = overall['counts']
    baseline_distance = median(distances['baseline'])
    total_distance = median([distance for values in distances.values() for distance in values])
    return dict(overall, schema=SCHEMA, split='development',
                baseline_median_terminal_distance_m=baseline_distance, median_terminal_distance_m=total_distance,
                selection_key_fields=list(PHYSICAL_KEY_FIELDS), selection_key=[
                    baseline['success'], -baseline['collision'], -baseline['exit'], -baseline_distance,
                    total['success'], -total['collision'], -total_distance,
                ])


def read(path):
    return json.loads(Path(path).read_bytes())


def reference_identity(directory):
    directory = Path(directory).resolve(strict=True)
    return dict(path=str(directory), receipt_sha256=file_hash(directory / 'receipt.json'),
                report_sha256=file_hash(directory / 'warmstart-full60.json'))


def reference_metrics(directory, routes, identity):
    from .dense_warmstart_preflight import check_trace, summarize

    expected = identity['publication_baseline']
    if reference_identity(directory) != expected:
        raise ValueError('Registered epoch-zero receipt or report changed')
    directory = Path(directory)
    receipt = read(directory / 'receipt.json')
    report = read(directory / 'warmstart-full60.json')
    common = dict(epoch=0, optimizer_steps=0, registration=FULL60_REGISTRATION, split='development', simulator_only=True)
    receipt_fields = dict(common, schema='joint-warmstart-simulator-preflight-v1', teacher_used=False,
                          parent_sha256=identity['parent_sha256'], catalog_sha256=identity['catalog_sha256'],
                          mapper_config=identity['mapper_config'], engine_identity=identity['stella'],
                          camera=identity['camera'], train_manifest_sha256=identity['manifests']['train'])
    report_fields = dict(common, complete=True, partial=False, measured_flights=60, unique_layouts=20,
                         receipt_sha256=expected['receipt_sha256'], outcome_points=OUTCOME_POINTS)
    if (any(receipt.get(k) != v for k, v in receipt_fields.items())
            or any(report.get(k) != v for k, v in report_fields.items())
            or receipt.get('model', {}).get('model_contract') != BASELINE_MODEL
            or not isclose(report.get('score_percent', -1), MIN_REFERENCE_PERCENT, abs_tol=1e-8, rel_tol=0)):
        raise ValueError('Publication requires the complete matched 2.90 epoch-zero simulator reference')
    registered = evaluation_plan('full')
    layouts = {(route['seed'], route['family']): route['id'] for route in routes if route['split'] == 'development'}
    flights = []
    for row, case in zip(report['flights'], registered, strict=True):
        path = directory / (case['episode_id'] + '.json')
        flight = read(path)
        check_trace(flight, layouts[case['seed'], case['family']], case, expected['receipt_sha256'])
        if row != summarize(flight, path):
            raise ValueError('Epoch-zero flight evidence differs from its report')
        flights.append(flight)
    if (reference_identity(directory) != expected
            or Counter(flight['status'] for flight in flights) != report['counts']):
        raise ValueError('Epoch-zero report changed or its flight counts differ')
    full = dict(report, flights=flights, teacher_used=False, suite='full', registered_plan=registered,
                checkpoint_sha256=identity['parent_sha256'])
    return metrics(full, routes)


def improvement(candidate, reference):
    baseline = candidate['counts_by_scenario']['baseline']
    prior = reference['counts_by_scenario']['baseline']
    criteria = {
        'index_above_2_90': candidate['historical_score_percent'] > MIN_REFERENCE_PERCENT + 1e-8,
        'more_full_course_completions': baseline['success'] > prior['success'],
        'no_extra_full_course_collisions': baseline['collision'] <= prior['collision'],
        'no_extra_total_collisions': candidate['counts']['collision'] <= reference['counts']['collision'],
        'closer_full_course_median_terminal_distance': (
            candidate['baseline_median_terminal_distance_m'] < reference['baseline_median_terminal_distance_m']),
    }
    return dict(eligible=all(criteria.values()), criteria=criteria)


def finalize(run, total_epochs, baseline, identity, routes):
    """Freeze one development pick after every registered job has completed."""
    from .real_slam_async_flights import paths, verify_completion

    selected = []
    for epoch in range(5, total_epochs + 1, 5):
        _, status_path = paths(run, epoch)
        status = read(status_path)
        path = run / f'selection-{epoch:03d}.json'
        choice = read(path)
        if (status.get('state') != 'complete' or status.get('selection_sha256') != file_hash(path)
                or choice.get('schema') != SCHEMA or choice.get('epoch') != epoch):
            raise ValueError(f'Development slot {epoch} has no completed physical selection')
        selected.append(choice)
    reference = reference_metrics(baseline, routes, identity)
    ranked = [(row, improvement(row, reference)) for row in selected]
    choice, verdict = max(ranked, key=lambda selection: (
        selection[1]['eligible'], selection[0]['selection_key'], -selection[0]['epoch']))
    epoch = choice['epoch']
    status = verify_completion(run, epoch)
    receipt = dict(schema=FINAL_SCHEMA, split='development', complete=True, total_epochs=total_epochs,
                   selection_rule=FINAL_RULE,
                   epoch=epoch, checkpoint_sha256=choice['checkpoint_sha256'],
                   evaluation_sha256=status['evaluation_sha256'], selection_sha256=status['selection_sha256'],
                   identity_sha256=file_hash(run / 'identity.json'), reference=identity['publication_baseline'],
                   candidate=choice, reference_metrics=reference, initialization=identity.get('parent_weight_transfer'),
                   reference_initialization='prior warm start with inherited map encoder',
                   **verdict)
    destination = run / 'physical-selection-final.json'
    if destination.exists() and read(destination) != receipt:
        raise ValueError('Frozen development selection differs from completed evidence')
    if not destination.exists():
        atomic_json(destination, receipt)
    return receipt
