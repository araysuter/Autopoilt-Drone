"""Development-only appearance intervention on twelve predeclared novel48 cases.

All selected cases are base geometry without reflection, so the original
PlannerEnv already supplies the exact paired world with original seeded colors.
No running evaluator, generator, or renderer is patched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from . import novel_scene_evaluate as novel
from . import recovery_evaluate as base
from .novel_scene_suite import (SUITE, canonical_sha256, file_sha256, geometry_sha256,
                                validate_manifest, shifted_appearance)
from .planner_sim import PlannerEnv
from .scene_suite import DIVERSE_SUITE, scene_appearance

SCHEMA = 'novel48-original-appearance-control-v1'
INDICES = tuple(range(0, 48, 4))
PARENT_SHA256 = '4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd'


def selected_cases(manifest):
    validate_manifest(manifest)
    if manifest['evaluation_role'] != 'development' or manifest['sealed']:
        raise ValueError('Appearance controls may use only registered development scenes')
    cases = [manifest['cases'][index] for index in INDICES]
    if any(case['mirror_y'] or case['geometry_perturbation'] is not None for case in cases):
        raise ValueError('Original PlannerEnv equivalence requires base, unreflected cases')
    return cases


def source_identity():
    return {'novel_loader': novel.loader_identity(), 'diagnostic_module_sha256': file_sha256(__file__)}


def same_novel_source_bytes(left, right):
    """Adding this module can change Git revision, never existing source bytes."""
    for source in (left, right):
        if (not isinstance(source, dict) or not source.get('adapter_source_sha256')
                or not source.get('legacy_source', {}).get('source_sha256')
                or not base.is_sha256(source.get('cli_sha256'))):
            return False
    return (left.get('adapter_source_sha256') == right.get('adapter_source_sha256')
            and left.get('cli_sha256') == right.get('cli_sha256')
            and left.get('legacy_source', {}).get('source_sha256') == right.get('legacy_source', {}).get('source_sha256'))


class OriginalAppearanceEnv(PlannerEnv):
    def __init__(self, *, manifest, case_index, frozen_candidate_sha256=None, **kwargs):
        cases = {case['index']: case for case in selected_cases(manifest)}
        if case_index not in cases or frozen_candidate_sha256 is not None:
            raise ValueError('Choose one of the12 development appearance controls')
        self.case = cases[case_index]
        expected = {'family': self.case['family'], 'suite': DIVERSE_SUITE, 'scene_perturbation': None}
        for key, value in expected.items():
            if key in kwargs and kwargs[key] != value:
                raise ValueError(f'Original-appearance factory {key} differs')
            kwargs[key] = value
        super().__init__(**kwargs)

    def reset(self, seed=None, family=None):
        if seed != self.case['seed'] or (family is not None and family != self.case['family']):
            raise ValueError('Control reset differs from its predeclared paired case')
        observation = super().reset(seed, family)
        if self.appearance != scene_appearance(seed, self.case['family']):
            raise ValueError('Original seeded appearance function differs')
        self.geometry_sha256 = geometry_sha256(self.scene)
        self.initial_state13_sha256 = hashlib.sha256(observation['state'].tobytes()).hexdigest()
        self.initial_raw_state_sha256 = hashlib.sha256(self.raw.tobytes()).hexdigest()
        return observation


def reference(path):
    return {'path': str(Path(path).resolve()), 'sha256': file_sha256(path)}


def make_plan(manifest_path, registration_path):
    manifest = json.loads(Path(manifest_path).read_text())
    cases = selected_cases(manifest)
    source = source_identity()
    registration = novel.validate_registration(registration_path, manifest_path, manifest, source['novel_loader'])
    return {'schema': SCHEMA, 'phase': 'prepared_no_flights', 'evaluation_role': 'development',
            'scene_suite': SUITE, 'manifest_reference': reference(manifest_path),
            'manifest_content_sha256': canonical_sha256(manifest), 'registration_reference': registration,
            'case_indices': list(INDICES), 'case_descriptor_sha256': canonical_sha256(cases),
            'appearance_condition': 'original_scene_appearance_seed_and_family',
            'original_function': 'drone_nav.scene_suite.scene_appearance(seed,family)',
            'evaluated_policy_checkpoint_sha256': PARENT_SHA256, 'source': source,
            'new_student_flights_planned': 12, 'shifted_parent_flights_reused': 12,
            'scope': 'base_unreflected_layouts_only;simulator_palette_intervention_not_real_world_generalization',
            'execution_gate': 'completed_verified_full_benchmark_and_explicit_execute_after_root_review'}


def bind_completed_benchmark(directory, manifest, current_source):
    directory = Path(directory)
    paths = {key: directory / name for key, name in
             (('plan', 'frozen-plan.json'), ('summary', 'novel-development.json'), ('parent', 'parent-evaluation.json'))}
    values = {key: json.loads(path.read_text()) for key, path in paths.items()}
    plan, summary, parent = (values[key] for key in ('plan', 'summary', 'parent'))
    if (summary.get('schema') != 'novel48-development-comparison-v1' or summary.get('status') != 'complete'
            or summary.get('verification_status') != 'verified' or summary.get('evaluation_role') != 'development'
            or summary.get('scene_suite') != SUITE or summary.get('requested_episodes') != 48
            or any(summary.get(key) is not True for key in ('checkpoint_unchanged', 'source_unchanged', 'frozen_parent_unchanged'))):
        raise ValueError('Wait for the entire verified novel benchmark to finish')
    for key in ('candidate', 'parent', 'validation_best'):
        if key in summary and summary[key].get('completed_episodes') != 48:
            raise ValueError('Benchmark still has unfinished policy flights')
    if (plan.get('schema') != 'novel48-runtime-comparison-v1'
            or summary.get('plan_sha256') != file_sha256(paths['plan'])
            or parent.get('aggregation', {}).get('plan_sha256') != file_sha256(paths['plan'])
            or not same_novel_source_bytes(plan.get('source', {}), current_source)
            or plan.get('manifest_reference', {}).get('content_sha256') != canonical_sha256(manifest)):
        raise ValueError('Benchmark source/manifest/plan identity differs')
    novel.validate_report(parent, parent.get('identity'), manifest['cases'])
    if (parent.get('status') != 'complete' or parent.get('completed_episodes') != 48
            or len(parent.get('episodes', [])) != 48 or parent.get('policy') != 'frozen_parent'
            or parent.get('evaluation_role') != 'development' or parent.get('unseen_test_claim') is not False
            or parent.get('scene_suite') != SUITE or parent.get('manifest_content_sha256') != canonical_sha256(manifest)
            or parent.get('device') != 'mps' or parent.get('mps_fallback') is not False
            or parent.get('evaluated_policy_checkpoint_sha256') != PARENT_SHA256
            or parent.get('verification_status') != 'verified'
            or not same_novel_source_bytes(parent.get('source_identity', {}), current_source)
            or any(parent.get(key) is not True for key in
                   ('checkpoint_unchanged', 'source_unchanged', 'frozen_parent_unchanged', 'learned_weights_unchanged'))):
        raise ValueError('Shifted parent controls are incomplete or lack immutable policy/source proof')
    selected = {case['index']: case for case in selected_cases(manifest)}
    paired = {row['index']: row for row in parent['episodes'] if row['index'] in selected}
    for index, row in paired.items():
        if not row['complete'] or row['appearance_sha256'] != canonical_sha256(shifted_appearance(manifest, index)):
            raise ValueError('Shifted control does not use the registered appearance')
    if set(paired) != set(INDICES):
        raise ValueError('Missing selected shifted-parent controls')
    carrier = directory / 'checkpoints' / 'parent.pt'
    carrier_sha = plan['policies']['parent']['sha256']
    if file_sha256(carrier) != carrier_sha or parent.get('checkpoint_sha256') != carrier_sha:
        raise ValueError('Immutable parent carrier checkpoint differs from benchmark')
    return {'references': {key: reference(path) for key, path in paths.items()},
            'carrier_checkpoint': reference(carrier), 'paired_shifted_rows': paired,
            'benchmark_loader_revision': plan['source']['legacy_source']['git_revision']}


def evaluate_controls(session, manifest, *, identity, paired_shifted_rows, max_seconds=600.,
                      env_factory=OriginalAppearanceEnv, tracker_factory=None, progress_callback=None):
    cases = selected_cases(manifest)
    rows, started = [], time.monotonic()
    for case in cases:
        remaining = max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            break
        environments = []
        def factory(**kwargs):
            env = env_factory(**kwargs)
            environments.append(env)
            return env
        result = novel.evaluate_suite(session, manifest, identity=identity, env_factory=factory,
            tracker_factory=tracker_factory, first_index=case['index'], count=1, max_seconds=remaining, max_steps=4800)
        for row in result['episodes']:
            shifted = paired_shifted_rows[case['index']]
            original_sha = canonical_sha256(scene_appearance(case['seed'], case['family']))
            if (row['geometry_sha256'] != shifted['geometry_sha256'] or row['appearance_sha256'] != original_sha
                    or row['appearance_sha256'] == shifted['appearance_sha256']):
                raise ValueError('Appearance-only comparison changed layout or used the wrong palette')
            row.update(appearance_condition='original_seeded_training_palette',
                       paired_shifted_row_sha256=shifted['row_sha256'],
                       initial_state13_sha256=environments[-1].initial_state13_sha256,
                       initial_raw_state_sha256=environments[-1].initial_raw_state_sha256)
            row['row_sha256'] = novel._row_hash(row)
            rows.append(row)
        if progress_callback:
            progress_callback(rows)
        if result['status'] != 'complete':
            break
    complete = [row for row in rows if row['complete']]
    shifted = [paired_shifted_rows[row['index']] for row in complete]
    return {'schema': SCHEMA, 'evaluation_role': 'development', 'unseen_test_claim': False,
        'status': 'complete' if len(complete) == 12 else 'partial', 'identity': identity,
        'case_indices': list(INDICES), 'requested_episodes': 12, 'completed_episodes': len(complete),
        'episodes': rows, 'summary': {'original_appearance': base._summary(rows), 'shifted_appearance': base._summary(shifted)},
        'paired_success': {'both_success': sum(a['success'] and b['success'] for a, b in zip(complete, shifted)),
            'original_only_success': sum(a['success'] and not b['success'] for a, b in zip(complete, shifted)),
            'shifted_only_success': sum(b['success'] and not a['success'] for a, b in zip(complete, shifted)),
            'both_failed': sum(not a['success'] and not b['success'] for a, b in zip(complete, shifted))},
        'wall_seconds': time.monotonic() - started, 'new_student_flights': len(rows), 'shifted_student_flights_reused': len(shifted),
        'scope': 'twelve_base_unreflected_simulator_layouts;appearance_effect_not_real_world_generalization'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'evaluate'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--registration', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--benchmark-directory', type=Path)
    parser.add_argument('--loader-commit')
    parser.add_argument('--max-seconds', type=float, default=600.)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError('Choose a new immutable diagnostic output path')
    plan = make_plan(args.manifest, args.registration)
    if args.command == 'prepare':
        if args.execute:
            raise ValueError('Preparation never executes flights')
        base.atomic_report(args.output, plan)
        return
    if not args.execute or not args.benchmark_directory or not args.loader_commit:
        parser.error('Evaluation requires --execute, completed --benchmark-directory, and --loader-commit after root review')
    if not np.isfinite(args.max_seconds) or not 0 < args.max_seconds <= 900:
        raise ValueError('Diagnostic wall budget must be finite and <=900seconds')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0').lower() not in ('0', 'false', ''):
        raise ValueError('Disable MPS CPU fallback')
    source = plan['source']
    if source['novel_loader']['legacy_source']['git_revision'] != args.loader_commit:
        raise ValueError('Actual isolated loader commit differs')
    manifest = json.loads(args.manifest.read_text())
    binding = bind_completed_benchmark(args.benchmark_directory, manifest, source['novel_loader'])
    import torch
    if not torch.backends.mps.is_built() or not torch.backends.mps.is_available():
        raise ValueError('Strict Studio MPS is required; no fallback')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    saved = torch.load(binding['carrier_checkpoint']['path'], map_location='cpu', weights_only=False)
    novel.validate_adapter_checkpoint(saved, manifest, source['novel_loader']['legacy_source'])
    references = base.verify_references(saved)
    from .action_temporal_model import ActionTemporalWaypointPlanner, load_action_temporal_state, context_length_from_contract
    from .temporal_training import tensor_fingerprint
    if context_length_from_contract(saved['model_contract']) != 128:
        raise ValueError('This paired diagnostic is bound to the current128-context carrier protocol')
    model = ActionTemporalWaypointPlanner(context_length=128)
    load_action_temporal_state(model, saved)
    novel.validate_adapter_checkpoint(saved, manifest, source['novel_loader']['legacy_source'],
                                     expected_model_metadata=model.parameter_metadata())
    original = torch.load(references['parent']['path'], map_location='cpu', weights_only=False)
    if (references['parent']['sha256'] != PARENT_SHA256 or set(original.get('model', {})) != set(model.parent.state_dict())
            or any(not torch.equal(value.cpu(), original['model'][name].cpu()) for name, value in model.parent.state_dict().items())):
        raise ValueError('Frozen parent differs from the original4c007 checkpoint')
    del original
    frozen = tensor_fingerprint(model, trainable=False)
    learned = tensor_fingerprint(model, trainable=True)
    if frozen != saved['update_evidence']['frozen_sha256']:
        raise ValueError('Frozen tensors differ from training evidence')
    model.to('mps').eval()
    class ParentSession:
        def reset(self):
            pass
        def set_context_limit(self, value):
            if value != 128:
                raise ValueError('Carrier must retain its recorded normal context contract')
        def predict(self, frame, state, action9):
            return model.parent(torch.from_numpy(frame).unsqueeze(0).to('mps'),
                torch.from_numpy(state).unsqueeze(0).to('mps'))[0].cpu().numpy()
    identity = {'plan': plan, 'benchmark': {key: value for key, value in binding.items() if key != 'paired_shifted_rows'},
                'evaluated_policy_checkpoint_sha256': PARENT_SHA256,
                'policy_semantics': 'single_current_rgb_and_state13;no_memory_or_previous_action_used'}
    def progress(rows):
        base.atomic_report(args.output, {'schema': SCHEMA, 'status': 'partial', 'verification_status': 'pending',
            'identity': identity, 'episodes': rows})
        print(json.dumps({'appearance_controls_completed': sum(row['complete'] for row in rows)}), flush=True)
    with torch.inference_mode():
        result = evaluate_controls(ParentSession(), manifest, identity=identity,
            paired_shifted_rows=binding['paired_shifted_rows'], max_seconds=args.max_seconds, progress_callback=progress)
    immutable_refs = [plan['manifest_reference'], plan['registration_reference'], binding['carrier_checkpoint'],
                      *binding['references'].values()]
    if (source_identity() != source or any(file_sha256(ref['path']) != ref['sha256'] for ref in immutable_refs)
            or base.verify_references(saved) != references or tensor_fingerprint(model, trainable=False) != frozen
            or tensor_fingerprint(model, trainable=True) != learned):
        raise RuntimeError('Source, benchmark, manifest, checkpoint, references, or weights changed')
    result.update(verification_status='verified', source_unchanged=True, checkpoint_unchanged=True,
        frozen_parent_unchanged=True, learned_weights_unchanged=True, device='mps', mps_fallback=False,
        evaluated_policy_checkpoint_sha256=PARENT_SHA256)
    base.atomic_report(args.output, result)
    print(json.dumps({'status': result['status'], 'summary': result['summary'], 'paired_success': result['paired_success']}))


if __name__ == '__main__':
    main()
