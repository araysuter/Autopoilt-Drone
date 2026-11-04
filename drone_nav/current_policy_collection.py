"""Current-policy material pilot using the unchanged per-flight DAgger writer.

The public old collector deliberately rejects environment injection. This new
versioned driver calls its existing atomic episode core explicitly; no monkeypatch
or production test-mode bypass is used. The15 recorded arrays keep their contract.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import shutil
import time

from . import dagger_data as base
from .material_profile import PROFILE_VERSION, material_assignment, profile_metadata, canonical_hash
from .material_env import MaterialEnv, environment_metadata
from .scene_suite import DIVERSE_FAMILIES, DIVERSE_SUITE, CORRECTIVE_PERTURBATION

DATASET_CONTRACT = 'planner-current-policy-material-dagger-dataset-v1'
COLLECTION_VERSION = 'planner-current-policy-material-dagger-collection-v1'
PARENT_SHA256 = '0de2099d27903cac40b4b94d9b2ddf6043c4e2672ae34395da4ad36e633cd382'
ENCODER_PARENT_SHA256 = '4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd'
QUALITY_SHA256 = 'f812c7ba0d43c48966de77f1214eba7d0d342ab329056ce7cc2c52c2a010398d'
ACTOR_CONTRACT = 'mobilenetv3large224-state13-action9-context128-gru256-waypoints3-v1'
TRAIN_SEEDS, VALIDATION_SEEDS = tuple(range(850000, 850040)), tuple(range(950000, 950020))
PROTECTED_EVALUATION_SEEDS = frozenset((*range(600000, 600120), *range(600200, 600280),
    *range(650000, 650080), *range(700000, 700200), *range(960000, 960048), *range(970000, 970048), *range(840000, 840040), *range(940000, 940020), 899800, 999800))
MATERIAL_FILES = ('material_profile.py', 'material_env.py', 'current_policy_collection.py')


def material_source_identity():
    return {name: base.file_hash(Path(__file__).parent / name) for name in MATERIAL_FILES}


def checked_seeds(values):
    if not isinstance(values, (list, tuple, set)) or any(type(seed) is not int or seed < 0 for seed in values):
        raise ValueError('Reservations must be nonnegative integer scene seeds')
    return set(values)


def checkpoint_scene_seeds(saved):
    """Include ancestor containers/lists without treating optimizer integer keys as fields."""
    result = set()
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(key, str) and 'seed' in key and isinstance(item, (list, tuple)):
                    if all(type(seed) is int and seed >= 0 for seed in item):
                        result.update(item)
                if isinstance(item, (dict, list, tuple)):
                    walk(item)
            if ('family' in value or 'scene_id' in value) and type(value.get('seed')) is int:
                result.add(value['seed'])
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
    walk(saved)
    return result


def pilot_plan(split, reserved_seeds):
    if split not in ('train', 'validation'):
        raise ValueError('Choose train or validation')
    reserved = checked_seeds(reserved_seeds) | PROTECTED_EVALUATION_SEEDS
    seeds = TRAIN_SEEDS if split == 'train' else VALIDATION_SEEDS
    if reserved & set(TRAIN_SEEDS + VALIDATION_SEEDS):
        raise ValueError('Pilot seed blocks overlap audited reservations; do not silently reseed')
    appearances = random.Random(581027).sample(range(2**40, 2**41), 60)
    episodes = []
    for index, seed in enumerate(seeds):
        family_index = index // 2 if split == 'train' else index
        family = DIVERSE_FAMILIES[family_index]
        corrective = bool(index % 2)
        appearance_seed = appearances[index if split == 'train' else 40 + index]
        episodes.append({'episode_id': f'current-material-{split}-{index:03d}', 'seed': seed, 'family': family,
            'mode': 'student', 'scene_perturbation': CORRECTIVE_PERTURBATION if corrective else None,
            'reason': f'Independent episode materials and canonical labels on actual frozen epoch6 context128/action9 states in {family}; '
                      f'{"corrective" if corrective else "base"} new geometry, no evaluated-course clone.',
            'appearance_seed': appearance_seed, 'material_profile_version': PROFILE_VERSION,
            'materials_sha256': canonical_hash(material_assignment(appearance_seed))})
    return base.normalize_flight_plan({'version': base.PLAN_SCHEMA,
        'material_dataset_contract': DATASET_CONTRACT, 'behavior_checkpoint_sha256': PARENT_SHA256,
        'encoder_parent_checkpoint_sha256': ENCODER_PARENT_SHA256, 'episodes': episodes}, split, reserved_seeds=reserved)


def _validate_plan(plan, split, reserved):
    normalized = base.normalize_flight_plan(plan, split, reserved_seeds=reserved)
    expected = pilot_plan(split, reserved)
    if normalized != expected:
        raise ValueError('Material pilot differs from the predeclared balanced plan')
    return normalized


def _material_record(record, config):
    item = record['flight_plan_item']
    materials = material_assignment(item['appearance_seed'])
    expected = canonical_hash(materials)
    if (item.get('material_profile_version') != PROFILE_VERSION or item.get('materials_sha256') != expected
            or record['outcome'].get('material_profile_version') != PROFILE_VERSION
            or record['outcome'].get('materials_sha256') != expected):
        raise ValueError('Actual rendered material identity differs from the immutable flight plan')
    return {**record, 'appearance_seed': item['appearance_seed'], 'material_profile_version': PROFILE_VERSION,
            'materials_sha256': expected, 'material_assignment': materials,
            'material_source_hashes': config['material_source_hashes']}


def validate_current_policy_manifest(path, *, check_hashes=True, require_complete=True):
    path = Path(path)
    if path.is_dir():
        path /= 'manifest.json'
    value = base.validate_dagger_manifest(path, check_hashes=check_hashes, require_complete=require_complete)
    config = value['collection']
    if (config.get('version') != COLLECTION_VERSION or value.get('material_dataset_contract') != DATASET_CONTRACT
            or config.get('material_dataset_contract') != DATASET_CONTRACT
            or value.get('material_profile_version') != PROFILE_VERSION
            or config.get('material_profile_version') != PROFILE_VERSION or config.get('material_profile') != profile_metadata()
            or config.get('environment_metadata') != environment_metadata()
            or value.get('material_source_hashes') != config.get('material_source_hashes')
            or set(config.get('material_source_hashes', {})) != set(MATERIAL_FILES)):
        raise ValueError('Material profile/source/environment contract differs')
    for name, sha in {**config['source_hashes'], **config['material_source_hashes'],
                      **config['actor_validation'].get('source', {}).get('source_sha256', {})}.items():
        snapshot = path.parent / 'source-snapshot' / name
        if not snapshot.is_file() or base.file_hash(snapshot) != sha:
            raise ValueError('Immutable material/base source snapshot hash differs')
    reference = config['reservation_reference']
    reservations = json.loads((path.parent / 'reservations.json').read_text())
    if canonical_hash(reservations) != reference['content_sha256']:
        raise ValueError('Audited reservation snapshot differs')
    blocked = checked_seeds(reservations) | PROTECTED_EVALUATION_SEEDS | checked_seeds(config['ancestor_scene_seeds'])
    if sorted(blocked) != config['reserved_scene_seeds']:
        raise ValueError('Material lineage reservations differ')
    _validate_plan(config['flight_plan'], value['split'], blocked)
    if value.get('production_eligible') is not (not config['actor_settings'].get('test_only', False)):
        raise ValueError('Test-only data must never claim production eligibility')
    if (value.get('behavior_checkpoint_sha256') != value['parent_checkpoint_sha256']
            or config.get('behavior_checkpoint_sha256') != value['parent_checkpoint_sha256']
            or value.get('encoder_parent_checkpoint_sha256') != ENCODER_PARENT_SHA256
            or config.get('encoder_parent_checkpoint_sha256') != ENCODER_PARENT_SHA256):
        raise ValueError('Behavior actor and frozen encoder parent identities must remain distinct')
    if value['production_eligible']:
        validate_actor_proof(config['actor_validation'])
        if (value['parent_checkpoint_sha256'] != PARENT_SHA256
                or config['actor_settings'].get('model_contract') != ACTOR_CONTRACT
                or config['actor_settings'].get('device') != 'mps'
                or config['actor_settings'].get('mps_fallback') is not False):
            raise ValueError('Current-policy actor contract/device differs')
    for episode in value['episodes']:
        if _material_record(episode, config) != episode:
            raise ValueError('Material episode assignment/source metadata differs')
    return value


def _actor_source_identity():
    from .recovery_evaluate import source_identity
    return source_identity()


def validate_actor_proof(proof):
    if (proof.get('checkpoint_sha256') != PARENT_SHA256 or proof.get('epoch') != 6
            or proof.get('completed_epochs') != 6 or proof.get('model_contract') != ACTOR_CONTRACT
            or proof.get('frozen_parent_sha256') != ENCODER_PARENT_SHA256
            or proof.get('frozen_parent_tensors_bitwise_equal') is not True
            or proof.get('training_reference_hashes_verified') is not True
            or not isinstance(proof.get('source', {}).get('source_sha256'), dict)):
        raise ValueError('Current actor epoch/context/frozen-parent evidence differs')


def validate_actor_evidence(saved, seeds):
    """Validate source19-compatible inference bytes, lineage and original parent. No downloads."""
    from . import recovery_evaluate as evaluation
    from .planner_sim import planner_settings
    if (saved.get('model_contract') != ACTOR_CONTRACT or saved.get('epoch') != 6
            or saved.get('completed_epochs') != 6):
        raise ValueError('Current pilot requires the immutable epoch6 native128/action9 actor')
    source = evaluation.source_identity()
    evaluation.validate_training_source(saved, source)
    evaluation.validate_checkpoint(saved, planner_settings(DIVERSE_SUITE), seeds, evaluation_role='development')
    references = saved['identity']['references']
    def verify(node):
        if isinstance(node, dict):
            if set(node) == {'path', 'sha256'}:
                path = Path(node['path'])
                if not path.is_absolute() or base.file_hash(path) != node['sha256']:
                    raise ValueError('Actor immutable training reference hash differs')
            else:
                for value in node.values(): verify(value)
        elif isinstance(node, (list, tuple)):
            for value in node: verify(value)
    verify(references)
    if references['teacher_quality']['sha256'] != QUALITY_SHA256:
        raise ValueError('Actor teacher quality must be the reviewed gate002')
    parent = references['parent']
    if (parent['sha256'] != ENCODER_PARENT_SHA256
            or saved['model_metadata']['parent_checkpoint_sha256'] != ENCODER_PARENT_SHA256):
        raise ValueError('Behavior actor must retain the original frozen encoder parent')
    import torch
    original = torch.load(parent['path'], map_location='cpu', weights_only=False)['model']
    embedded = {key[len('parent.'):]: value for key, value in saved['model'].items() if key.startswith('parent.')}
    if set(embedded) != set(original) or any(not torch.equal(embedded[key].cpu(), value.cpu()) for key, value in original.items()):
        raise ValueError('Current actor frozen parent tensors differ from original')
    proof = {'checkpoint_sha256': PARENT_SHA256, 'epoch': 6, 'completed_epochs': 6,
        'model_contract': ACTOR_CONTRACT, 'frozen_parent_sha256': ENCODER_PARENT_SHA256,
        'frozen_parent_tensors_bitwise_equal': True, 'training_reference_hashes_verified': True,
        'source': source, 'training_references': references,
        'history_semantics': 'native128observations;causalprevious_executed_interval_mean4_last4_available1;reset_each_flight'}
    validate_actor_proof(proof)
    return proof


def collect_current_policy_dataset(output, flight_plan, parent_checkpoint, *, expected_parent_sha256,
        split, reservations_path, teacher_quality_report=None, expected_teacher_quality_sha256=None,
        max_new_episodes=None, max_wall_seconds=1800., resume=False, workers=1,
        _test_mode=False, _actor_factory=None, _env_factory=None, _teacher_factory=None, _max_test_steps=17):
    """One native128/action9 MPS actor,60simseconds/flight, atomic episode resume.

    Raw parent_checkpoint fields name the BEHAVIOR actor as required by the old
    writer. The encoder parent4c007 is separately recorded, never relabeled."""
    if workers != 1 or not math.isfinite(max_wall_seconds) or not 0 < max_wall_seconds <= 1800:
        raise ValueError('Material pilot requires one worker and a finite wall budget<=1800seconds')
    if any(factory is not None for factory in (_actor_factory, _env_factory, _teacher_factory)) and not _test_mode:
        raise ValueError('Injected factories are only permitted in explicitly test-only artifacts')
    if not _test_mode and expected_parent_sha256 != PARENT_SHA256:
        raise ValueError('This pilot is bound to the reviewed immutable epoch6 current-policy actor')
    import os
    if not _test_mode and os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0').lower() not in ('0', 'false', ''):
        raise ValueError('Disable silent MPS fallback')
    started = time.monotonic()
    checkpoint, reservations_path = Path(parent_checkpoint).resolve(), Path(reservations_path).resolve()
    if base.file_hash(checkpoint) != expected_parent_sha256:
        raise ValueError('Student checkpoint hash differs')
    reservations = sorted(checked_seeds(json.loads(reservations_path.read_text())))
    actor, actor_metadata, saved = ((_actor_factory(), {'device': 'test', 'test_only': True}, {}) if _test_mode
        else base._load_actor(checkpoint, expected_parent_sha256, 'mps'))
    ancestry = sorted(checkpoint_scene_seeds(saved))
    blocked = sorted(set(reservations) | set(ancestry) | PROTECTED_EVALUATION_SEEDS)
    plan = _validate_plan(flight_plan, split, blocked)
    from .recovery_teacher import RecoveryTeacher, TEACHER_CONTRACT
    source, material_source = base.source_identity(), material_source_identity()
    quality = Path(teacher_quality_report).resolve() if teacher_quality_report else None
    if not _test_mode:
        if quality is None or expected_teacher_quality_sha256 != QUALITY_SHA256:
            raise ValueError('Approved immutable canonical-teacher quality evidence is required')
        base.validate_teacher_quality_report(quality, expected_teacher_quality_sha256, TEACHER_CONTRACT, source, {'clearance': .35})
        actor_proof = validate_actor_evidence(saved, [item['seed'] for item in plan['episodes']])
    else:
        actor_proof = {'test_only': True}
    config = {'version': COLLECTION_VERSION, 'material_dataset_contract': DATASET_CONTRACT,
        'material_profile_version': PROFILE_VERSION, 'material_profile': profile_metadata(),
        'material_source_hashes': material_source, 'flight_plan': plan, 'split': split, 'suite': DIVERSE_SUITE,
        'parent_checkpoint': str(checkpoint), 'parent_checkpoint_sha256': expected_parent_sha256,
        'actor_settings': actor_metadata, 'actor_validation': actor_proof,
        'behavior_checkpoint_sha256': expected_parent_sha256, 'encoder_parent_checkpoint_sha256': ENCODER_PARENT_SHA256, 'teacher_contract': TEACHER_CONTRACT if not _test_mode else 'test-only-teacher-v1',
        'teacher_settings': {'clearance': .35}, 'command_semantics': base.COMMAND_SEMANTICS,
        'endpoint_policy': base.ENDPOINT_POLICY, 'max_steps': 4800 if not _test_mode else _max_test_steps,
        'control_noise_mps_std': 0., 'source_hashes': source, 'environment_metadata': environment_metadata(),
        'reserved_scene_seeds': blocked, 'ancestor_scene_seeds': ancestry,
        'reservation_reference': {'path': str(reservations_path), 'sha256': base.file_hash(reservations_path),
                                  'content_sha256': canonical_hash(reservations)},
        'teacher_quality_report_path': str(quality) if quality else None,
        'teacher_quality_report_sha256': expected_teacher_quality_sha256}
    config['config_hash'] = canonical_hash(config)
    output = Path(output).resolve()
    if output.exists() and not resume:
        raise FileExistsError('Choose a new material dataset or explicitly resume')
    if resume and not output.is_dir():
        raise FileNotFoundError('Cannot resume a missing material dataset')
    if output.is_relative_to(Path('/Volumes')):
        from .training import mounted_nas
        ancestor = output
        while not ancestor.exists():
            ancestor = ancestor.parent
        mounted_nas(ancestor)
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output / '.collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if json.loads((output / 'collection.json').read_text()) != config:
                raise ValueError('Material resume source/profile/checkpoint/plan identity differs')
        else:
            base.atomic_json(output / 'collection.json', config)
            base.atomic_json(output / 'flight-plan.json', plan)
            base.atomic_json(output / 'reservations.json', reservations)
            snapshots = output / 'source-snapshot'
            snapshots.mkdir()
            for name, sha in {**source, **material_source, **actor_proof.get('source', {}).get('source_sha256', {})}.items():
                shutil.copyfile(Path(__file__).parent / name, snapshots / name)
                if base.file_hash(snapshots / name) != sha:
                    raise ValueError('Source changed during snapshot')
            if quality:
                shutil.copyfile(quality, output / 'teacher-quality.json')
        records = {}
        created = (json.loads((output / 'manifest.json').read_text())['created_at_utc']
                   if (output / 'manifest.json').exists() else datetime.now(timezone.utc).isoformat())
        def publish():
            episodes = [records[item['episode_id']] for item in plan['episodes'] if item['episode_id'] in records]
            value = {'schema_version': base.SCHEMA, 'material_dataset_contract': DATASET_CONTRACT,
                'material_profile_version': PROFILE_VERSION, 'material_source_hashes': material_source,
                'production_eligible': not _test_mode, 'observation_contract': base.OBSERVATION_CONTRACT,
                'command_contract': base.COMMAND_CONTRACT, 'command_semantics': base.COMMAND_SEMANTICS,
                'endpoint_policy': base.ENDPOINT_POLICY, 'suite': DIVERSE_SUITE, 'split': split,
                'status': 'complete' if len(episodes) == len(plan['episodes']) else 'collecting',
                'parent_checkpoint_sha256': expected_parent_sha256, 'behavior_checkpoint_sha256': expected_parent_sha256,
                'encoder_parent_checkpoint_sha256': ENCODER_PARENT_SHA256, 'teacher_contract': config['teacher_contract'],
                'collection': config, 'collection_config_hash': config['config_hash'],
                'requested_episodes': len(plan['episodes']), 'episodes': episodes, 'created_at_utc': created,
                'n': sum(item['n'] for item in episodes), 'included_count': sum(item['included_count'] for item in episodes),
                'source_hashes': source, 'teacher_quality_report_path': config['teacher_quality_report_path'],
                'teacher_quality_report_sha256': config['teacher_quality_report_sha256'],
                'teacher_quality_report': 'teacher-quality.json' if quality else None}
            base.atomic_json(output / 'manifest.json', value)
        pending = []
        for item in plan['episodes']:
            previous = base._resume_episode(output, config, item)
            if previous is None:
                pending.append(item)
            else:
                finalized = _material_record(previous, config)
                if finalized != previous:
                    base.atomic_json(output / item['episode_id'] / 'episode.json', finalized)
                records[item['episode_id']] = finalized
        publish()
        if max_new_episodes is not None:
            if type(max_new_episodes) is not int or max_new_episodes < 1:
                raise ValueError('max_new_episodes must be positive')
            pending = pending[:max_new_episodes]
        for item in pending:
            if time.monotonic() - started >= max_wall_seconds:
                break
            if (material_source_identity() != material_source or base.source_identity() != source
                    or (not _test_mode and _actor_source_identity() != actor_proof['source'])):
                raise ValueError('Material/base source changed during collection')
            def factory(**options):
                return (_env_factory or MaterialEnv)(appearance_seed=item['appearance_seed'], **options)
            record = base._collect_episode(output, config, item, actor, env_factory=factory,
                teacher_factory=_teacher_factory or RecoveryTeacher)
            finalized = _material_record(record, config)
            base.atomic_json(output / item['episode_id'] / 'episode.json', finalized)
            records[item['episode_id']] = finalized
            publish()
            print(json.dumps({'episode_id': item['episode_id'], 'committed': len(records),
                              'n': record['n'], 'included_count': record['included_count'], 'outcome': record['outcome']}), flush=True)
        if (material_source_identity() != material_source or base.source_identity() != source
                or base.file_hash(checkpoint) != expected_parent_sha256
                or base.file_hash(reservations_path) != config['reservation_reference']['sha256']
                or (not _test_mode and _actor_source_identity() != actor_proof['source'])):
            raise ValueError('Immutable material collection inputs changed')
    validate_current_policy_manifest(output, check_hashes=True, require_complete=False)
    return output / 'manifest.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('prepare')
    prepare.add_argument('--reservations', type=Path, required=True)
    prepare.add_argument('--output-dir', type=Path, required=True)
    collect = sub.add_parser('collect')
    collect.add_argument('--output', type=Path, required=True)
    collect.add_argument('--flight-plan', type=Path, required=True)
    collect.add_argument('--split', choices=('train', 'validation'), required=True)
    collect.add_argument('--reservations', type=Path, required=True)
    collect.add_argument('--actor-checkpoint', dest='parent_checkpoint', type=Path, required=True)
    collect.add_argument('--actor-sha256', dest='parent_sha256', required=True)
    collect.add_argument('--teacher-quality-report', type=Path, required=True)
    collect.add_argument('--teacher-quality-sha256', required=True)
    collect.add_argument('--max-new-episodes', type=int)
    collect.add_argument('--max-wall-seconds', type=float, default=1800.)
    collect.add_argument('--resume', action='store_true')
    check = sub.add_parser('validate')
    check.add_argument('manifest', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'prepare':
        reservations = checked_seeds(json.loads(args.reservations.read_text()))
        if args.output_dir.exists():
            raise FileExistsError('Choose a new immutable material pilot plan directory')
        plans = {split: pilot_plan(split, reservations) for split in ('train', 'validation')}
        args.output_dir.mkdir(parents=True)
        for split, plan in plans.items():
            base.atomic_json(args.output_dir / f'{split}-plan.json', plan)
        base.atomic_json(args.output_dir / 'profile.json', profile_metadata())
        return
    if args.command == 'validate':
        value = validate_current_policy_manifest(args.manifest)
        print(json.dumps({'status': 'verified', 'episodes': len(value['episodes']), 'n': value['n']}))
        return
    path = collect_current_policy_dataset(args.output, json.loads(args.flight_plan.read_text()), args.parent_checkpoint,
        expected_parent_sha256=args.parent_sha256, split=args.split, reservations_path=args.reservations,
        teacher_quality_report=args.teacher_quality_report, expected_teacher_quality_sha256=args.teacher_quality_sha256,
        max_new_episodes=args.max_new_episodes, max_wall_seconds=args.max_wall_seconds, resume=args.resume)
    print(json.dumps({'manifest': str(path), 'sha256': base.file_hash(path)}))


if __name__ == '__main__':
    main()
