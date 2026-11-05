"""Explicit environment adapter; strict original checkpoint validation is retained.

Checkpoint training provenance is never rewritten. Final reservations belong to
the new predeclared protocol, not to the checkpoint's older reserved test block.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import time

from . import recovery_evaluate as base
from .novel_scene_suite import (SUITE, DEVELOPMENT_SEEDS, FINAL_SEEDS, make_manifest,
    validate_manifest, canonical_sha256, file_sha256, checked_seeds, qualify_static,
    suite_environment_metadata)

SCHEMA = 'novel48-evaluation-v1'
ADAPTER_FILES = ('novel_scene_suite.py', 'novel_scene_env.py', 'novel_scene_evaluate.py')


def loader_identity():
    result = base.source_identity()
    root = Path(__file__).resolve().parents[1]
    return {'legacy_source': result,
            'adapter_source_sha256': {name: file_sha256(root / 'drone_nav' / name) for name in ADAPTER_FILES},
            'cli_sha256': file_sha256(root / 'scripts' / 'evaluate-novel-scenes.py')}


def checkpoint_reservations(saved):
    categories = {name: set() for name in base.SEED_ALIASES}
    aliases = {alias: category for category, names in base.SEED_ALIASES.items() for alias in names}
    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in aliases:
                    categories[aliases[key]].update(base.seed_list(value, key))
                elif isinstance(value, (dict, list, tuple)):
                    walk(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                walk(value)
    walk(saved)
    categories['development'].update(base.HISTORICAL_DEVELOPMENT)
    categories['development'].update(range(650040, 650080))
    categories['test_selection'].update(base.CONSUMED_TEST_SEEDS)
    return categories


def validate_adapter_checkpoint(saved, manifest, current_source, *, expected_model_metadata=None):
    """Old validator checks old contract; new protocol separately checks freshness."""
    from .planner_sim import planner_settings
    from .scene_suite import DIVERSE_SUITE
    validate_manifest(manifest)
    seeds = [case['seed'] for case in manifest['cases']]
    # Deliberately retain the old role and reservation proof as its own object.
    # The old reserved700120..199 block is neither changed nor evaluated here.
    proof = base.validate_checkpoint(saved, planner_settings(DIVERSE_SUITE), seeds,
        evaluation_role='development', expected_model_metadata=expected_model_metadata)
    base.validate_training_source(saved, current_source)
    categories = checkpoint_reservations(saved)
    prior = set().union(*(values for category, values in categories.items()
                          if category not in ('reserved_test', 'development', 'test_selection')))
    consumed = categories['development'] | categories['test_selection']
    prior |= consumed if manifest['sealed'] else consumed - set(DEVELOPMENT_SEEDS)
    prior |= set(manifest['excluded_scene_seeds'])
    if manifest['sealed']:
        prior |= set(DEVELOPMENT_SEEDS)
    requested = set(seeds)
    if requested & prior:
        raise ValueError(f'Novel suite overlaps prior training/validation/consumed reservations: {sorted(requested & prior)}')
    if set(DEVELOPMENT_SEEDS + FINAL_SEEDS) & set().union(*(categories[key] for key in ('training', 'validation', 'retired_test'))):
        raise ValueError('Novel suite reserved block overlaps checkpoint ancestry')
    # Reserved final scenes from another protocol must not be silently repurposed.
    if (categories['reserved_test'] - set(FINAL_SEEDS)) & requested:
        raise ValueError('Novel suite repurposes an existing reserved test scene')
    reused_development = sorted(requested & categories['development'])
    reused_selection = sorted(requested & categories['test_selection'])
    return {'base_checkpoint_validation': proof,
            'runtime_excluded_scene_seeds': sorted(prior),
            'new_protocol_reservation': {'scene_suite': SUITE, 'evaluation_role': manifest['evaluation_role'],
                'manifest_content_sha256': canonical_sha256(manifest),
                'development_scene_seeds': list(DEVELOPMENT_SEEDS), 'reserved_test_scene_seeds': list(FINAL_SEEDS),
                'reservation_origin': 'external_predeclared_protocol_not_rewritten_checkpoint',
                'training_validation_retired_disjoint': True,
                'ancestry_and_history_disjoint': not (reused_development or reused_selection),
                'development_overlap': reused_development,
                'test_selection_overlap': reused_selection,
                'used_for_selection': manifest['evaluation_role'] == 'development'},
            'checkpoint_ancestry_sha256': canonical_sha256({key: sorted(values) for key, values in categories.items()})}


def validate_registration(path, manifest_path, manifest, source):
    registration = json.loads(Path(path).read_text())
    if registration.get('schema') != 'novel48-registration-v1':
        raise ValueError('Unknown protocol registration')
    recorded_source = registration.get('source', {})
    if (recorded_source.get('adapter_source_sha256') != source['adapter_source_sha256']
            or recorded_source.get('cli_sha256') != source['cli_sha256']
            or recorded_source.get('legacy_source', {}).get('source_sha256') != source['legacy_source']['source_sha256']):
        raise ValueError('Protocol source bytes differ from predeclaration')
    # Development never opens the sealed-final descriptor file, even for hashing.
    for role in ('development', 'held_out'):
        reference = registration.get('manifests', {}).get(role, {})
        if (not Path(reference.get('path', '')).is_absolute()
                or not base.is_sha256(reference.get('sha256'))):
            raise ValueError('Malformed registered manifest reference')
    reference = registration['manifests'][manifest['evaluation_role']]
    if Path(path).resolve().parent != Path(reference['path']).resolve().parent:
        raise ValueError('Registration must remain in its canonical registered protocol directory')
    if file_sha256(manifest_path) != reference['sha256']:
        raise ValueError('Registered selected manifest hash differs')
    if Path(reference['path']).resolve() != Path(manifest_path).resolve():
        raise ValueError('Copied manifests cannot create a new sealed protocol namespace')
    exclusion = registration.get('exclusion_reference', {})
    exclusion_path = Path(exclusion.get('path', ''))
    if (not exclusion_path.is_absolute() or not exclusion_path.is_file()
            or file_sha256(exclusion_path) != exclusion.get('sha256')
            or make_manifest(manifest['evaluation_role'], json.loads(exclusion_path.read_text())) != manifest):
        raise ValueError('Registered historical exclusion reference differs')
    return {'path': str(Path(path).resolve()), 'sha256': file_sha256(path)}


def validate_freeze_record(record, manifest, checkpoint_sha256, registration_ref, source):
    """Require a written selection decision bound to completed dev evidence."""
    validate_manifest(manifest)
    if manifest['evaluation_role'] != 'held_out':
        raise ValueError('Freeze records apply only to sealed-final evaluation')
    expected = {'schema': 'novel48-candidate-freeze-v1', 'checkpoint_sha256': checkpoint_sha256,
                'final_manifest_content_sha256': canonical_sha256(manifest),
                'registration_reference': registration_ref, 'loader_identity_sha256': canonical_sha256(source),
                'root_selection_confirmed': True, 'training_stopped': True, 'settings_frozen': True}
    if not isinstance(record, dict) or any(record.get(key) != value for key, value in expected.items()):
        raise ValueError('Final evaluation requires a matching frozen candidate and root decision')
    try:
        frozen_at = datetime.fromisoformat(record['frozen_at_utc'])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Freeze record needs a timezone-aware frozen_at_utc') from error
    if frozen_at.tzinfo is None or frozen_at > datetime.now(timezone.utc):
        raise ValueError('Invalid candidate freeze time')
    development = make_manifest('development', manifest['excluded_scene_seeds'])
    if record.get('development_manifest_content_sha256') != canonical_sha256(development):
        raise ValueError('Freeze development evidence belongs to a different protocol')
    references = record.get('development_reports')
    if not isinstance(references, list) or not references:
        raise ValueError('Freeze must reference completed development evaluation evidence')
    selected_evidence = False
    for reference in references:
        if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
            raise ValueError('Malformed development report reference')
        path = Path(reference['path'])
        if not path.is_absolute() or not path.is_file() or file_sha256(path) != reference['sha256']:
            raise ValueError('Development selection evidence hash differs')
        report = json.loads(path.read_text())
        if (report.get('schema') != SCHEMA or report.get('status') != 'complete'
                or report.get('evaluation_role') != 'development' or report.get('scene_suite') != SUITE
                or report.get('completed_episodes') != 48 or report.get('verification_status') != 'verified'
                or report.get('manifest_content_sha256') != record.get('development_manifest_content_sha256')):
            raise ValueError('Freeze evidence must be a complete verified novel48 development report')
        validate_report(report, report.get('identity'), development['cases'])
        if len(report['episodes']) != 48 or any(not row['complete'] for row in report['episodes']):
            raise ValueError('Freeze development evidence must contain all48 unique complete rows')
        try:
            completed_at = datetime.fromisoformat(report['completed_utc'])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError('Development evidence lacks completion time') from error
        if completed_at.tzinfo is None or completed_at > frozen_at:
            raise ValueError('Candidate was frozen before its development evidence completed')
        selected_evidence |= (report.get('evaluated_policy_checkpoint_sha256') == checkpoint_sha256
                              and report.get('policy') == 'learned')
    if not selected_evidence:
        raise ValueError('Freeze has no development evidence for this exact selected checkpoint')
    return canonical_sha256(record)


def register_final_open(registration_ref, manifest, checkpoint_sha256, freeze_record, source):
    """One candidate per sealed manifest; same-candidate partial resume is allowed."""
    freeze_sha = validate_freeze_record(freeze_record, manifest, checkpoint_sha256, registration_ref, source)
    marker = Path(registration_ref['path']).parent / 'held_out-opened.json'
    binding = {'schema': 'novel48-final-open-v1', 'manifest_content_sha256': canonical_sha256(manifest),
               'checkpoint_sha256': checkpoint_sha256, 'freeze_record_sha256': freeze_sha}
    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=marker.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(binding, stream, sort_keys=True, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, marker)
        except FileExistsError:
            if json.loads(marker.read_text()) != binding:
                raise ValueError('This sealed suite was already opened for another candidate/decision; retire it to development')
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {'path': str(marker.resolve()), 'sha256': file_sha256(marker), **binding}


def _row_hash(row):
    return canonical_sha256({key: value for key, value in row.items() if key != 'row_sha256'})


def validate_report(report, identity, cases):
    """Validate complete rows for merging/resume; never erase terminal failures."""
    if not isinstance(report, dict) or report.get('schema') != SCHEMA or report.get('identity') != identity:
        raise ValueError('Report checkpoint/loader/protocol/settings identity differs')
    by_id, seen = {case['case_id']: case for case in cases}, set()
    for row in report.get('episodes', []):
        case = by_id.get(row.get('case_id'))
        if (case is None or row['case_id'] in seen or row.get('row_sha256') != _row_hash(row)
                or any(row.get(key) != value for key, value in case.items())
                or row.get('mode') != 'normal' or type(row.get('complete')) is not bool
                or any(type(row.get(key)) is not bool for key in ('success', 'collision', 'out_of_bounds', 'timeout'))):
            raise ValueError('Report has duplicate/mismatched/tampered scene rows')
        seen.add(row['case_id'])
    return report


def evaluate_suite(session, manifest, *, identity, env_factory=None, tracker_factory=None,
                   context_length=128, first_index=0, count=48, max_steps=4800,
                   max_seconds=900., clock=time.monotonic, previous_report=None,
                   progress_callback=None, frozen_candidate_sha256=None):
    validate_manifest(manifest)
    if (type(first_index) is not int or type(count) is not int or count < 1
            or first_index < 0 or first_index + count > 48):
        raise ValueError('Choose a bounded contiguous subset of the48 predeclared cases')
    if manifest['sealed'] and frozen_candidate_sha256 != identity.get('checkpoint_sha256'):
        raise ValueError('Final materialization requires this exact frozen checkpoint')
    if env_factory is None:
        from .novel_scene_env import NovelSceneEnv
        env_factory = NovelSceneEnv
    if tracker_factory is None:
        from .planner_sim import WaypointTracker
        tracker_factory = WaypointTracker
    cases = manifest['cases'][first_index:first_index + count]
    if previous_report:
        validate_report(previous_report, identity, cases)
    rows = [row for row in (previous_report or {}).get('episodes', []) if row['complete']]
    completed = {row['case_id'] for row in rows}
    started = clock()
    def report():
        ordered = sorted(rows, key=lambda row: row['index'])
        done = sum(row['complete'] for row in ordered)
        label = lambda value: 'base' if value is None else str(value).lower()
        summaries = lambda key: {label(value): base._summary([row for row in ordered if row[key] == value])
                                 for value in sorted({case[key] for case in cases}, key=str)}
        return {'schema': SCHEMA, 'scene_suite': SUITE, 'evaluation_role': manifest['evaluation_role'],
                'unseen_test_claim': manifest['sealed'], 'manifest_content_sha256': canonical_sha256(manifest),
                'identity': identity, 'status': 'complete' if done == count else 'partial',
                'completed_utc': datetime.now(timezone.utc).isoformat() if done == count else None,
                'requested_episodes': count, 'completed_episodes': done, 'episodes': ordered,
                'first_index': first_index, 'count': count, 'wall_seconds': clock() - started,
                'summary': {'normal': base._summary(ordered)}, 'summary_by_family': summaries('family'),
                'summary_by_palette': summaries('palette'), 'summary_by_geometry': summaries('geometry_perturbation'),
                'summary_by_reflection': summaries('mirror_y'),
                'resume': {'completed_rows_reused': len(completed)},
                'mode_semantics': {'normal': base.mode_semantics('normal', context_length)}}
    try:
        for case in cases:
            if case['case_id'] in completed:
                continue
            remaining = max_seconds - (clock() - started)
            if remaining <= 0:
                break
            environments = []
            def factory(**kwargs):
                env = env_factory(manifest=manifest, case_index=case['index'],
                    frozen_candidate_sha256=frozen_candidate_sha256, **kwargs)
                environments.append(env)
                return env
            result = base.evaluate_recovery_rollouts(session, env_factory=factory, tracker_factory=tracker_factory,
                context_length=context_length, environment=case['family'], start_seed=case['seed'], episodes=1,
                max_steps=max_steps, modes=('normal',), max_seconds=remaining, clock=clock)
            for raw in result['episodes']:
                row = {**raw, **case, 'suite': SUITE, 'evaluation_profile': SUITE,
                       'scene_perturbation': case['geometry_perturbation'],
                       'geometry_sha256': environments[-1].geometry_sha256,
                       'appearance_sha256': canonical_sha256(environments[-1].appearance)}
                row['row_sha256'] = _row_hash(row)
                rows.append(row)
            if progress_callback:
                progress_callback(report())
            if result['status'] != 'complete':
                break
    finally:
        session.reset()
    return report()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest='command', required=True)
    prepare = actions.add_parser('prepare')
    prepare.add_argument('--exclusions', required=True, type=Path, help='Immutable historical/train/val seed-list JSON')
    prepare.add_argument('--output-dir', required=True, type=Path)
    smoke = actions.add_parser('smoke', help='CPU-only static route checks and four development renders')
    smoke.add_argument('--manifest', required=True, type=Path)
    smoke.add_argument('--output', required=True, type=Path)
    smoke.add_argument('--teacher-flights', type=int, choices=(0, 4, 48), default=4,
                       help='CPU canonical expert flights; default samples4,48 fully qualifies development')
    evaluate = actions.add_parser('evaluate')
    evaluate.add_argument('--manifest', required=True, type=Path)
    evaluate.add_argument('--registration', required=True, type=Path)
    evaluate.add_argument('--checkpoint', required=True, type=Path)
    evaluate.add_argument('--checkpoint-sha256', required=True)
    evaluate.add_argument('--policy', choices=('learned', 'frozen_parent'), default='learned')
    evaluate.add_argument('--loader-commit', required=True)
    evaluate.add_argument('--first-index', type=int, default=0)
    evaluate.add_argument('--count', type=int, default=48)
    evaluate.add_argument('--max-steps', type=int, default=4800)
    evaluate.add_argument('--max-seconds', type=float, default=900.)
    evaluate.add_argument('--freeze-record', type=Path)
    evaluate.add_argument('--output', required=True, type=Path)
    evaluate.add_argument('--resume', action='store_true')
    args = cli.parse_args(argv)
    if args.command == 'prepare':
        exclusions = checked_seeds(json.loads(args.exclusions.read_text()))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for role in ('development', 'held_out'):
            path = args.output_dir / f'{role}-manifest.json'
            if path.exists():
                raise ValueError('Manifest exists; choose a new protocol directory')
            base.atomic_report(path, make_manifest(role, exclusions))
        base.atomic_report(args.output_dir / 'registration.json', {
            'schema': 'novel48-registration-v1', 'source': loader_identity(),
            'exclusion_reference': {'path': str(args.exclusions.resolve()), 'sha256': file_sha256(args.exclusions)},
            'manifests': {role: {'path': str((args.output_dir / f'{role}-manifest.json').resolve()),
                                'sha256': file_sha256(args.output_dir / f'{role}-manifest.json')}
                          for role in ('development', 'held_out')}, 'final_geometry_opened': False})
        return
    manifest = validate_manifest(json.loads(args.manifest.read_text()))
    if args.output.exists() and not getattr(args, 'resume', False):
        raise ValueError('Choose a new output path or explicitly resume it')
    if args.command == 'smoke':
        if manifest['sealed']:
            raise ValueError('CPU smoke cannot open sealed-final scenes')
        before_source = loader_identity()
        result = qualify_static(manifest)
        from .novel_scene_env import NovelSceneEnv
        renders, expert_rows = [], []
        for index in range(48 if args.teacher_flights == 48 else 4):
            case = manifest['cases'][index]
            with NovelSceneEnv(manifest=manifest, case_index=index, max_steps=4800) as env:
                obs = env.reset(case['seed'])
                if set(obs) != {'frame', 'state', 'timestamp', 'frame_timestamp', 'planner_due'}:
                    raise ValueError('Novel simulator leaked extra student observation fields')
                import hashlib
                renders.append({'case_id': case['case_id'], 'frame_sha256': hashlib.sha256(obs['frame'].tobytes()).hexdigest(),
                    'geometry_sha256': env.geometry_sha256, 'frame_shape': list(obs['frame'].shape),
                    'state_shape': list(obs['state'].shape), 'observation_keys': sorted(obs)})
                if args.teacher_flights:
                    from .recovery_teacher import evaluate_teacher_takeover
                    expert_rows.append({**case, 'geometry_sha256': env.geometry_sha256,
                        'appearance_sha256': canonical_sha256(env.appearance),
                        'expert_preview': True, **evaluate_teacher_takeover(env)})
                    print(json.dumps({'expert_preview_completed': len(expert_rows), 'case_id': case['case_id'],
                        'success': expert_rows[-1]['success'], 'complete': expert_rows[-1]['complete']}), flush=True)
        successful = all(row['complete'] and row['success'] and not row['collision'] and not row['out_of_bounds']
                         for row in expert_rows)
        source_unchanged = loader_identity() == before_source
        result.update(source=before_source, source_unchanged=source_unchanged,
            evaluation_kind='simulator_privileged_teacher_preview', no_student_policy_inference=True,
            rendered_cases=renders, expert_flights=expert_rows,
            physical_teacher_flights_verified=len(expert_rows) == 48 and successful,
            sampled_physical_teacher_flights=len(expert_rows), final_geometry_opened=False,
            status='complete' if successful and source_unchanged else 'failed_qualification')
        base.atomic_report(args.output, result)
        print(json.dumps({'output': str(args.output), 'status': result['status'], 'static_cases': 48,
                          'renders': len(renders), 'expert_flights': len(expert_rows)}))
        if not successful or not source_unchanged:
            raise RuntimeError('Predeclared teacher/source qualification failed; preserve report and review suite')
        return
    _evaluate_main(args, manifest, cli)


def _evaluate_main(args, manifest, cli):
    import math
    if (not math.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 1200
            or type(args.max_steps) is not int or not 1 <= args.max_steps <= 4800
            or not 0 <= args.first_index < 48 or not 1 <= args.count <= 48 - args.first_index):
        raise ValueError('Require finite bounded wall/flight/scene budgets')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0').lower() not in ('0', 'false', ''):
        cli.error('Disable CPU fallback; strict Studio MPS is required')
    import torch
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        cli.error('Studio MPS is required')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    source = loader_identity()
    if source['legacy_source']['git_revision'] != args.loader_commit:
        raise ValueError('Loader commit differs from the actual isolated checkout')
    registration_ref = validate_registration(args.registration, args.manifest, manifest, source)
    checkpoint_before = file_sha256(args.checkpoint)
    if checkpoint_before != args.checkpoint_sha256:
        raise ValueError('Selected checkpoint SHA differs')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    split = validate_adapter_checkpoint(saved, manifest, source['legacy_source'])
    references = base.verify_references(saved)
    from .action_temporal_model import (ActionTemporalWaypointPlanner, ActionTemporalPlannerSession,
        context_length_from_contract, load_action_temporal_state, PARENT_MODEL_CONTRACT)
    from .temporal_training import tensor_fingerprint
    context = context_length_from_contract(saved['model_contract'])
    model = ActionTemporalWaypointPlanner(context_length=context)
    load_action_temporal_state(model, saved)
    validate_adapter_checkpoint(saved, manifest, source['legacy_source'], expected_model_metadata=model.parameter_metadata())
    original = torch.load(references['parent']['path'], map_location='cpu', weights_only=False)
    if (original.get('model_contract') != PARENT_MODEL_CONTRACT
            or set(original.get('model', {})) != set(model.parent.state_dict())
            or any(not torch.equal(value.detach().cpu(), original['model'][name].detach().cpu())
                   for name, value in model.parent.state_dict().items())):
        raise ValueError('Frozen parent tensors differ from the original checkpoint')
    del original
    frozen_before = tensor_fingerprint(model, trainable=False)
    learned_before = tensor_fingerprint(model, trainable=True)
    if frozen_before != saved['update_evidence']['frozen_sha256']:
        raise ValueError('Frozen tensors differ from training evidence')
    manifest_before = file_sha256(args.manifest)
    final_access, frozen_sha, freeze_ref = None, None, None
    if manifest['sealed']:
        if not args.freeze_record:
            raise ValueError('Sealed final requires the selected carrier checkpoint and its written freeze record')
        freeze_ref = {'path': str(args.freeze_record.resolve()), 'sha256': file_sha256(args.freeze_record)}
        final_access = register_final_open(registration_ref, manifest, checkpoint_before,
            json.loads(args.freeze_record.read_text()), source)
        frozen_sha = checkpoint_before
    elif args.freeze_record:
        raise ValueError('Development evaluation does not use a final freeze record')
    identity = {'checkpoint_sha256': checkpoint_before, 'checkpoint_reference': str(args.checkpoint.resolve()),
                'evaluated_policy_checkpoint_sha256': (checkpoint_before if args.policy == 'learned'
                                                       else saved['model_metadata']['parent_checkpoint_sha256']),
                'policy': args.policy, 'source': source,
                'manifest_content_sha256': canonical_sha256(manifest), 'manifest_file_sha256': manifest_before,
                'max_steps': args.max_steps, 'first_index': args.first_index, 'count': args.count,
                'context_length': context, 'mode': 'normal', 'final_open': final_access,
                'registration_reference': registration_ref, 'freeze_reference': freeze_ref,
                'training_references_sha256': canonical_sha256(references)}
    previous = json.loads(args.output.read_text()) if args.resume else None
    model.to('mps').eval()
    inner = ActionTemporalPlannerSession(model)
    class NumpySession:
        def reset(self):
            inner.reset()
        def set_context_limit(self, value):
            if value != context:
                raise ValueError('Only normal trained context is supported')
        def predict(self, frame, state, action9):
            if args.policy == 'frozen_parent':
                return model.parent(torch.from_numpy(frame).unsqueeze(0).to('mps'),
                                    torch.from_numpy(state).unsqueeze(0).to('mps'))[0].cpu().numpy()
            return inner.predict(torch.from_numpy(frame), torch.from_numpy(state),
                                 torch.from_numpy(action9)).cpu().numpy()
    common = {'policy': args.policy, 'evaluated_policy_checkpoint_sha256': identity['evaluated_policy_checkpoint_sha256'],
        'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': checkpoint_before,
        'model_contract': saved['model_contract'] if args.policy == 'learned' else PARENT_MODEL_CONTRACT,
        'checkpoint_source_commit': saved.get('source_commit'), 'loader_revision': args.loader_commit,
        'source_identity': source, 'training_source_identity': saved['identity']['source'],
        'base_environment_metadata': saved['environment_metadata'], 'environment_metadata': suite_environment_metadata(),
        'environment_adaptation': 'new_versioned_geometry_and_appearance;unchanged_observation_action_physics_and_tracker',
        'split_validation': split, 'training_references': references, 'device': 'mps', 'mps_fallback': False,
        'evaluation_kind': ('simulator_learned_action_temporal_policy_replay' if args.policy == 'learned'
                            else 'simulator_learned_policy_replay')}
    if args.policy == 'frozen_parent':
        common['mode_semantics'] = {'normal': {'inference_ablation': False, 'memory': 'single_current_frame',
            'context_length': 1, 'action_history_used': False, 'parent_tensors_verified_equal_original': True}}
    def progress(report):
        base.atomic_report(args.output, {**report, **common, 'status': 'partial', 'verification_status': 'pending'})
    with torch.inference_mode():
        result = evaluate_suite(NumpySession(), manifest, identity=identity, context_length=context,
            first_index=args.first_index, count=args.count, max_steps=args.max_steps, max_seconds=args.max_seconds,
            previous_report=previous, progress_callback=progress, frozen_candidate_sha256=frozen_sha)
    if (file_sha256(args.checkpoint) != checkpoint_before or loader_identity() != source
            or file_sha256(args.manifest) != manifest_before or base.verify_references(saved) != references
            or file_sha256(registration_ref['path']) != registration_ref['sha256']
            or (freeze_ref is not None and file_sha256(freeze_ref['path']) != freeze_ref['sha256'])
            or (final_access is not None and file_sha256(final_access['path']) != final_access['sha256'])
            or tensor_fingerprint(model, trainable=False) != frozen_before
            or tensor_fingerprint(model, trainable=True) != learned_before):
        raise RuntimeError('Checkpoint, source, manifest, references, or model tensors changed during evaluation')
    result.update(common, checkpoint_sha256_after=checkpoint_before, checkpoint_unchanged=True,
        source_unchanged=True, frozen_parent_unchanged=True, learned_weights_unchanged=True,
        verification_status='verified')
    base.atomic_report(args.output, result)
    print(json.dumps({'output': str(args.output), 'status': result['status'], 'summary': result['summary']}), flush=True)
