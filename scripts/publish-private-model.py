#!/usr/bin/env python3
"""Validate a matching route plate before opt-in private model publication on Studio."""
import argparse
from collections import Counter
import hashlib
import json
import pickletools
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def checkpoint_requires_physical_gate(path):
    """Read the string markers in a PyTorch archive without deserializing it."""
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        metadata = [info for info in archive.infolist() if info.filename.endswith('/data.pkl')]
        if not metadata:
            return False
        require(len(metadata) == 1 and metadata[0].file_size <= 32 * 1024 * 1024,
                'Unexpected checkpoint archive metadata')
        return any(isinstance(value, str) and value in ('dense19-fresh-map-full-finetune-v1', 'publication_baseline')
                   for _, value, _ in pickletools.genops(archive.read(metadata[0])))


def validate_physical_gate(args, evaluation, checkpoint_hash, epoch):
    run = args.checkpoint.resolve().parent
    identity_path = run / 'identity.json'
    identity = read_json(identity_path) if identity_path.is_file() else {}
    if (evaluation.get('selection_policy') != 'stella-physical-selection-v1'
            and 'publication_baseline' not in identity
            and identity.get('optimization_recipe') != 'dense19-fresh-map-full-finetune-v1'
            and not checkpoint_requires_physical_gate(args.checkpoint)):
        return
    freeze_path = run / 'physical-selection-final.json'
    require(freeze_path.is_file(), 'Publication requires the frozen development selection from the improved run')
    freeze = read_json(freeze_path)
    selection_path = run / f'selection-{epoch:03d}.json'
    job_root = run / 'evaluation-jobs'
    job_path = job_root / f'epoch-{epoch:03d}.json'
    status = read_json(job_root / f'status-{epoch:03d}.json')
    expected = dict(schema='stella-physical-selection-final-v1', split='development', complete=True,
                    eligible=True, epoch=epoch, checkpoint_sha256=checkpoint_hash, total_epochs=150,
                    evaluation_sha256=sha256(args.evaluation), selection_sha256=sha256(selection_path),
                    identity_sha256=sha256(identity_path), reference=identity.get('publication_baseline'))
    require(all(freeze.get(k) == v for k, v in expected.items())
            and freeze['reference'] and freeze.get('candidate') == read_json(selection_path)
            and freeze.get('criteria') and all(value is True for value in freeze['criteria'].values())
            and evaluation.get('selection_policy') == 'stella-physical-selection-v1'
            and freeze['candidate']['historical_score_percent'] > 2.90 + 1e-8,
            'Publication requires the eligible frozen selection and exact development Full60 evidence')
    status_fields = {key: freeze[key] for key in ('epoch', 'checkpoint_sha256', 'evaluation_sha256', 'selection_sha256')}
    status_fields.update(state='complete', stage='complete', job_sha256=sha256(job_path))
    require(all(status.get(k) == v for k, v in status_fields.items()),
            'Independent evaluator did not seal the exact selected development evidence')
    require(getattr(args, 'reserved_results', None) is not None,
            'Provide the separately completed --reserved-results for the frozen checkpoint')
    reserved = read_json(args.reserved_results)
    reserved_fields = dict(schema='stella-final20-new-layouts-v1', split='reserved_test', complete=True,
                           registered_layouts=20, registered_flights=60, selection_eligible=False,
                           simulator_only=True, teacher_used=False, supervisor_used=False,
                           epoch=epoch, checkpoint_sha256=checkpoint_hash, selection_sha256=sha256(freeze_path))
    flights = reserved.get('flights', [])
    require(all(reserved.get(k) == v for k, v in reserved_fields.items())
            and len(flights) == 60 and len({flight['episode_id'] for flight in flights}) == 60
            and len({flight['layout_id'] for flight in flights}) == 20
            and all(flight.get('split') == 'reserved_test' for flight in flights),
            'Reserved evidence is incomplete or differs from the frozen checkpoint')


def validate(args):
    for path in [args.checkpoint, args.summary, args.evaluation, args.route_manifest, args.card]:
        require(path.is_file() and not path.is_symlink(), 'Publication inputs must be regular files')
    summary = read_json(args.summary)
    evaluation = read_json(args.evaluation)
    manifest = read_json(args.route_manifest)
    checkpoint_hash = sha256(args.checkpoint)
    epoch = summary['epoch']
    require(type(epoch) is int and epoch >= 0, 'Invalid epoch')
    for record in [summary, evaluation, manifest]:
        require(record.get('checkpoint_sha256') == checkpoint_hash,
                'Checkpoint fingerprint differs from evaluation or plot')
        require(record.get('epoch') == epoch, 'Epoch differs from evaluation or plot')
    require(summary.get('complete') is True and summary.get('valid') is True,
            'Evaluation summary must be complete and valid')
    require(evaluation.get('complete') is True, 'Raw evaluation is incomplete')
    validate_physical_gate(args, evaluation, checkpoint_hash, epoch)
    counts = Counter(flight['status'] for flight in evaluation['flights'])
    require(summary.get('flights') == len(evaluation['flights'])
            and all(summary.get('counts', {}).get(status, 0) == count
                    for status, count in counts.items())
            and all(counts.get(status, 0) == count for status, count in summary.get('counts', {}).items()),
            'Evaluation summary outcome counts disagree with raw flights')
    require(manifest.get('evaluation_sha256') == sha256(args.evaluation),
            'Route plate does not match raw evaluation')
    require(manifest.get('evaluation_summary_sha256') == sha256(args.summary),
            'Route plate does not match summary')
    plot = args.route_manifest.parent / manifest['plot_file']
    require(plot.resolve().parent == args.route_manifest.parent.resolve(),
            'Plot must be alongside its manifest')
    require(plot.name == f'routes-epoch-{epoch:03d}.png', 'Use the canonical route PNG filename')
    require(plot.suffix.lower() == '.png' and plot.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n',
            'Route plate must be PNG')
    require(sha256(plot) == manifest.get('plot_sha256'), 'Route plate SHA256 mismatch')
    baseline = [f for f in evaluation['flights'] if f['scenario'] == 'baseline']
    ids = [f['episode_id'] for f in baseline]
    require(len(ids) == 20 and len(set(ids)) == 20, 'Expected 20 baseline scenes')
    require(sorted(manifest.get('baseline_episode_ids', [])) == sorted(ids),
            'Route plate must cover the exact 20 evaluation baseline scenes')
    teacher = manifest.get('teacher_reference', {})
    require(teacher.get('kind') == 'privileged-expert-development-reference'
            and teacher.get('same_scenes') is True and teacher.get('style') == 'dashed-faded',
            'Matching dashed/faded privileged expert reference required')
    require(manifest.get('learned_style') == 'solid', 'Learned route must be solid')
    teacher_path = args.route_manifest.parent / teacher['file']
    require(teacher_path.name == f'teacher-reference-epoch-{epoch:03d}.json',
            'Use the canonical teacher reference filename')
    require(teacher_path.resolve().parent == args.route_manifest.parent.resolve(),
            'Teacher reference must be alongside its manifest')
    require(sha256(teacher_path) == teacher.get('sha256'), 'Teacher reference SHA256 mismatch')
    reference = read_json(teacher_path)
    require(reference.get('source_commit') == manifest.get('source_commit')
            and isinstance(reference.get('source_commit'), str)
            and len(reference['source_commit']) == 40, 'Teacher/source revision mismatch')
    require(reference.get('purpose') == 'consumed-development-plot-reference-only-never-training',
            'Teacher reference must be explicitly labeled')
    require(reference.get('complete') is True, 'Teacher reference is incomplete')
    teachers = reference['flights']
    require(len(teachers) == 20 and sorted(f['episode_id'] for f in teachers) == sorted(ids),
            'Teacher reference must cover the exact 20 baseline scenes')
    by_id = {f['episode_id']: f for f in baseline}
    for flight in teachers:
        learned = by_id[flight['episode_id']]
        require(all(flight.get(k) == learned[k] for k in
                    ('seed', 'family', 'layout_id', 'scenario')), 'Teacher scene identity mismatch')
        require(flight.get('teacher_used') is True and flight.get('student_autonomous') is False,
                'Teacher path must not be labeled autonomous learned policy')
        require(flight.get('status') in ('success', 'collision', 'exit', 'timeout'),
                'Teacher flight incomplete or invalid')
    image_name = f'evaluation/routes-epoch-{epoch:03d}.png'
    card = args.card.read_text()
    require(f']({image_name})' in card, 'Model card must embed the matching relative route PNG')
    require('development' in card.lower() and 'privileged' in card.lower(),
            'Model card must disclose development suite and privileged teacher reference')
    require(args.checkpoint.name == f'epoch-{epoch:03d}.pt', 'Use the canonical epoch filename')
    files = {'README.md': args.card, args.checkpoint.name: args.checkpoint,
             f'evaluation/evaluation-{epoch:03d}.summary.json': args.summary,
             image_name: plot,
             f'evaluation/teacher-reference-epoch-{epoch:03d}.json': teacher_path,
             f'evaluation/routes-epoch-{epoch:03d}.manifest.json': args.route_manifest}
    for extra in args.extra:
        remote, local = extra.split('=', 1)
        path = PurePosixPath(remote)
        require(not path.is_absolute() and '..' not in path.parts and str(path) not in files,
                'Extra artifact path must be unique and relative')
        require(path.suffix in ('.json', '.md'), 'Extra artifacts may only be JSON/Markdown')
        files[str(path)] = Path(local)
    experiment = getattr(args, 'experiment', None)
    index_card = getattr(args, 'index_card', None)
    if experiment:
        require(re.fullmatch(r'[a-z0-9][a-z0-9-]{0,100}', experiment),
                'Experiment must be a single lowercase repository directory name')
        files = {f'experiments/{experiment}/{name}': path for name, path in files.items()}
    if index_card is not None:
        require(experiment and re.fullmatch(r'[0-9a-f]{40}', getattr(args, 'index_parent', '') or ''),
                'Updating the root index requires an experiment and the exact prior model revision')
        require(index_card.is_file() and
                f'](experiments/{experiment}/{image_name})' in index_card.read_text(),
                'Root model card must embed the matching experiment plot')
        files['README.md'] = index_card
    for path in files.values():
        require(path.is_file() and not path.is_symlink(), 'Publication inputs must be regular files')
    return checkpoint_hash, epoch, files


def publish(args, checkpoint_hash, epoch, files):
    # Hugging Face is imported only after all local checks and explicit --upload.
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import RepositoryNotFoundError
    api = HfApi()
    try:
        before = api.model_info(args.repo, files_metadata=True)
    except RepositoryNotFoundError:
        require(args.create, 'Repository absent; creation requires --create')
        api.create_repo(args.repo, repo_type='model', private=True, exist_ok=False)
        before = api.model_info(args.repo, files_metadata=True)
    require(before.private is True, 'Repository privacy unconfirmed; upload refused')
    if getattr(args, 'index_card', None) is not None:
        require(before.sha == args.index_parent, 'Root index parent changed')
    existing = {f.rfilename: f for f in before.siblings}
    checkpoint_name = next(name for name, path in files.items() if path == args.checkpoint and name.endswith('.pt'))
    expected_files = {name: {'bytes': path.stat().st_size, 'sha256': sha256(path)}
                      for name, path in files.items()}
    require(expected_files[checkpoint_name]['sha256'] == checkpoint_hash,
            'Checkpoint changed after local validation')
    operations = []
    for name, path in files.items():
        prior = existing.get(name)
        if name == checkpoint_name and prior is not None:
            lfs = prior.lfs
            prior_hash = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
            require(prior_hash == checkpoint_hash, 'Refuse replacing an existing checkpoint')
            continue
        if getattr(args, 'experiment', None) and name.startswith('experiments/') and prior is not None:
            content = path.read_bytes()
            blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
            lfs = prior.lfs
            digest = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
            require(digest == expected_files[name]['sha256'] if lfs else prior.blob_id == blob,
                    f'Refuse replacing an existing experiment artifact: {name}')
            continue
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)))
    # Recheck the complete evidence chain immediately before sending any bytes.
    validated_hash, validated_epoch, validated_files = validate(args)
    require(validated_hash == checkpoint_hash and validated_epoch == epoch
            and validated_files == files, 'Publication inputs changed after validation')
    require(all(sha256(path) == expected_files[name]['sha256'] for name, path in files.items()),
            'Publication files changed during preparation')
    require(api.model_info(args.repo).private is True,
            'Repository privacy changed during preparation; upload refused')
    commit = api.create_commit(args.repo, repo_type='model', operations=operations,
        commit_message=f'Publish epoch {epoch} with matching learned and expert route plate',
        parent_commit=before.sha, num_threads=1)
    after = api.model_info(args.repo, revision=commit.oid, files_metadata=True)
    require(after.private is True and api.model_info(args.repo).private is True,
            'Post-publication private verification failed')
    remote_files = {f.rfilename: f for f in after.siblings}
    for name, path in files.items():
        require(name in remote_files and remote_files[name].size == path.stat().st_size,
                f'Remote file size mismatch: {name}')
        require(sha256(path) == expected_files[name]['sha256'],
                f'Local file changed during publication: {name}')
        remote = remote_files[name]
        remote_lfs = remote.lfs
        if remote_lfs is not None:
            remote_digest = (remote_lfs.get('sha256') if isinstance(remote_lfs, dict)
                             else getattr(remote_lfs, 'sha256', None))
            require(remote_digest == expected_files[name]['sha256'], f'Remote hash mismatch: {name}')
        else:
            content = path.read_bytes()
            git_blob = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
            require(remote.blob_id == git_blob, f'Remote blob mismatch: {name}')
    lfs = remote_files[checkpoint_name].lfs
    remote_hash = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
    require(remote_hash == checkpoint_hash, 'Remote checkpoint hash mismatch')
    return {'repo_id': args.repo, 'private_before_upload': True, 'private_after_upload': True,
            'commit': commit.oid, 'epoch': epoch, 'checkpoint_sha256': checkpoint_hash,
            'verified_at_utc': datetime.now(timezone.utc).isoformat(),
            'files': expected_files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    for flag in ['checkpoint', 'summary', 'evaluation', 'route-manifest', 'card']:
        parser.add_argument('--' + flag, required=True, type=Path)
    parser.add_argument('--extra', action='append', default=[], metavar='REMOTE=LOCAL')
    parser.add_argument('--experiment', help='Publish a versioned checkpoint under experiments/NAME')
    parser.add_argument('--index-card', type=Path, help='Updated repository README embedding this experiment plot')
    parser.add_argument('--index-parent', help='Exact revision from which the updated index card was prepared')
    parser.add_argument('--upload', action='store_true', help='Explicitly upload from Studio')
    parser.add_argument('--create', action='store_true', help='Allow creation, private only')
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--reserved-results', type=Path, help='Separate final test evidence for a physical selection')
    args = parser.parse_args()
    checkpoint_hash, epoch, files = validate(args)
    if not args.upload:
        print(json.dumps({'validated': True, 'epoch': epoch, 'checkpoint_sha256': checkpoint_hash,
                          'files': list(files)}, indent=2))
        return
    require(args.receipt is not None, '--upload requires a local --receipt')
    receipt = publish(args, checkpoint_hash, epoch, files)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'repo_id': args.repo, 'private': True, 'commit': receipt['commit']}))


if __name__ == '__main__':
    main()
