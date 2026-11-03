#!/usr/bin/env python3
"""Validate and optionally archive/upload completed simulator demonstrations.

Default: local checksum validation and a storage estimate only. --prepare writes
streamed per-episode archives to --staging-dir. --upload explicitly uploads those
archives to the existing private bucket and publishes the completion index last.
No numpy, torch, simulator, network call, or Hugging Face import is needed locally.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import tarfile
import tempfile
import time

DEFAULT_BUCKET = 'araysuter/Autopoilt-Drone'
SUITE = 'diverse20-v1'
CONTRACT = 'mobilenetv3large224-state13-world-waypoints3-v1'
KEYS = ('frames', 'states', 'targets', 'timestamps')
COUNTS = {'train': 500, 'validation': 100}
SEEDS = {'train': 100000, 'validation': 200000}
FAMILIES = ('orchard_rows', 'staggered_poles', 'crate_yard', 'alternating_gates',
            'wide_slalom', 'offset_corridor', 'central_islands', 'paired_boulders',
            'cross_streets', 'warehouse_aisles', 'sparse_forest', 'dense_forest',
            'diagonal_posts', 'double_chicane', 'mixed_columns', 'crate_maze',
            'funnel_gates', 'side_switch', 'stepped_walls', 'mixed_orchard')
MAX_PRIVATE_BYTES = 100_000_000_000
SHAPES = {'frames': ('|u1', (224, 224, 3), 1), 'states': ('<f4', (13,), 4),
          'targets': ('<f4', (3, 3), 4), 'timestamps': ('<f8', (), 8),
          'expert_valid': ('|b1', (), 1), 'expert_status': ('|u1', (), 1)}
NAS_MIB_PER_SECOND = 8.0


def paced_blocks(stream, mib_per_second=0):
    start, total = time.monotonic(), 0
    while True:
        block = stream.read(1024 * 1024)
        if not block:
            return
        total += len(block)
        if mib_per_second:
            delay = total / (mib_per_second * 1024 * 1024) - (time.monotonic() - start)
            if delay > 0:
                time.sleep(delay)
        yield block



def encoded(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False).encode() + b'\n'


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def digest(path, mib_per_second=0):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in paced_blocks(source, mib_per_second):
            result.update(block)
    return result.hexdigest()


def signature(path):
    value = path.stat()
    return (value.st_size, value.st_mtime_ns, value.st_ino)


def safe_file(root, name):
    if not isinstance(name, str) or not name or '\\' in name:
        raise ValueError('Expected a regular relative source path')
    relative = PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or str(relative) != name:
        raise ValueError('Source path must stay inside the dataset')
    path = root.joinpath(*relative.parts)
    if any(part.is_symlink() for part in (path, *path.parents) if part == root or part.is_relative_to(root)):
        raise ValueError('Symlinked dataset files/directories are forbidden')
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError('Dataset source must be a regular file inside its root')
    return resolved


def read_object(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON metadata object')
    return value


def source_record(root, name, expected=None):
    path = safe_file(root, name)
    before = signature(path)
    actual = digest(path)
    if before != signature(path):
        raise ValueError('Dataset changed during validation')
    if expected is not None and actual != expected:
        raise ValueError('Dataset checksum mismatch: ' + name)
    return {'path': name, 'bytes': before[0], 'sha256': actual, '_source': path, '_signature': before}


def check_npy(path, key, n):
    """Read the bounded literal NPY header; never import numpy or deserialize objects."""
    with path.open('rb') as source:
        if source.read(6) != b'\x93NUMPY':
            raise ValueError('Invalid NPY magic')
        version = source.read(2)
        if version not in (b'\x01\x00', b'\x02\x00', b'\x03\x00'):
            raise ValueError('Unsupported NPY version')
        width, fmt = (2, '<H') if version[0] == 1 else (4, '<I')
        size = source.read(width)
        if len(size) != width:
            raise ValueError('Truncated NPY header')
        length = struct.unpack(fmt, size)[0]
        if not 1 <= length <= 65536:
            raise ValueError('NPY header exceeds bounded limit')
        header = ast.literal_eval(source.read(length).decode('utf-8' if version[0] == 3 else 'latin1'))
        dtype, tail, width = SHAPES[key]
        if not isinstance(header, dict):
            raise ValueError('Invalid NPY header object')
        shape = header.get('shape')
        if (header.get('descr') != dtype or header.get('fortran_order') is not False or
                not isinstance(shape, tuple) or len(shape) != len(tail) + 1 or
                shape[1:] != tail or any(type(dimension) is not int or dimension < 1 for dimension in shape) or shape[0] < n):
            raise ValueError('NPY shape/dtype differs from planner contract: ' + key)
        if source.tell() + math.prod(shape) * width != path.stat().st_size:
            raise ValueError('NPY payload size differs from header')
        return shape[0]


def manifest_location(value):
    value = Path(value).expanduser()
    if value.is_symlink():
        raise ValueError('Symlinked dataset roots/manifests are forbidden')
    path = value / 'manifest.json' if value.is_dir() else value
    if path.name != 'manifest.json' or path.parent.is_symlink():
        raise ValueError('Use a dataset directory or its manifest.json')
    root = path.parent.resolve(strict=True)
    return root, safe_file(root, 'manifest.json')


def validate_flight_plan(plan, split, families):
    if not isinstance(plan, dict) or plan.get('version') != 'planner-flight-plan-v1':
        raise ValueError('Invalid explicit flight plan version')
    items = plan.get('episodes')
    provenance = plan.get('provenance', {})
    retired = provenance.get('retired_test_seeds', [])
    if (not isinstance(items, list) or not items or not isinstance(retired, list) or
            any(type(seed) is not int for seed in retired) or len(set(retired)) != len(retired)):
        raise ValueError('Invalid explicit flight plan episodes/retired seeds')
    if retired and not re.fullmatch(r'[0-9a-f]{64}', provenance.get('retired_test_evaluation_sha256', '')):
        raise ValueError('Retired test promotion requires evaluation SHA256')
    lower, seen, promoted = {'train': 400000, 'validation': 500000}[split], set(), set()
    for item in items:
        if not isinstance(item, dict) or type(item.get('seed')) is not int or item['seed'] in seen:
            raise ValueError('Invalid or duplicate explicit flight seed')
        seed = item['seed']
        seen.add(seed)
        if (item.get('family') not in families or item.get('mode') not in ('expert', 'corrective') or
                not isinstance(item.get('reason'), str) or not item['reason'].strip() or
                item.get('scene_perturbation') not in (None, 'corrective-geometry-v1') or
                (split != 'train' and item['mode'] != 'expert')):
            raise ValueError('Invalid explicit flight family/mode/reason/perturbation')
        if 'teacher_probability' in item and (item['mode'] != 'corrective' or
                type(item['teacher_probability']) not in (int, float) or not 0 <= item['teacher_probability'] <= 1):
            raise ValueError('Invalid explicit teacher probability')
        if item.get('retired_test', False):
            if (split != 'train' or seed not in retired or not 300000 <= seed < 400000 or
                    item['mode'] != 'corrective' or item.get('scene_perturbation') is not None or
                    item['reason'] != 'retired_test_failure'):
                raise ValueError('Invalid retired test promotion')
            promoted.add(seed)
        elif not lower <= seed < lower+100000:
            raise ValueError('Explicit flight seed outside fresh split range')
    if promoted != set(retired):
        raise ValueError('Retired test provenance differs from promoted flights')
    return items


def npy_payload(stream):
    stream.seek(6)
    version = stream.read(2)
    width, fmt = (2, '<H') if version[0] == 1 else (4, '<I')
    length = struct.unpack(fmt, stream.read(width))[0]
    stream.seek(length, 1)


def validate_validity_sidecars(root, episode):
    legend, validity = episode.get('expert_status_legend'), episode.get('expert_status_validity')
    if (not isinstance(legend, dict) or not legend or not isinstance(validity, dict) or
            set(legend) != set(validity) or any(type(value) is not bool for value in validity.values()) or
            any(not key.isdigit() or not 0 <= int(key) <= 255 or not isinstance(reason, str)
                for key, reason in legend.items())):
        raise ValueError('Invalid expert status legend/validity mapping')
    counts, valid = Counter(), 0
    with safe_file(root, episode['expert_valid']).open('rb') as masks, safe_file(root, episode['expert_status']).open('rb') as codes:
        npy_payload(masks)
        npy_payload(codes)
        remaining = episode['n']
        while remaining:
            size = min(remaining, 1024*1024)
            flags, statuses = masks.read(size), codes.read(size)
            if len(flags) != size or len(statuses) != size:
                raise ValueError('Truncated expert sidecar')
            for flag, code in zip(flags, statuses):
                key = str(code)
                if flag not in (0, 1) or key not in legend or bool(flag) != validity[key]:
                    raise ValueError('Expert mask differs from status validity')
                valid += flag
                counts[legend[key]] += 1
            remaining -= size
    if (episode.get('valid_expert_samples') != valid or
            episode.get('invalid_expert_samples') != episode['n']-valid or
            episode.get('expert_status_counts') != dict(counts)):
        raise ValueError('Episode expert validity/status counts differ')
    return valid


def validate_lineage(lineage, splits, suite):
    if not isinstance(lineage, dict) or lineage.get('schema') != 'planner-dataset-lineage-v1':
        raise ValueError('Explicit collection backup requires --lineage provenance')
    parent = lineage.get('parent_dataset', {})
    prefix = parent.get('prefix', '')
    if (parent.get('bucket') != DEFAULT_BUCKET or
            not re.fullmatch(r'datasets/'+re.escape(suite)+r'/[0-9a-f]{64}', prefix) or
            parent.get('manifest_sha256') != prefix.rsplit('/', 1)[-1]):
        raise ValueError('Invalid immutable parent dataset reference')
    summaries = parent.get('splits', {})
    for name in ('train', 'validation'):
        if (name not in summaries or any(type(summaries[name].get(key)) is not int or summaries[name][key] < 1
                for key in ('episodes', 'rows'))):
            raise ValueError('Parent dataset requires original split episode/row counts')
    sha = lineage.get('parent_checkpoint_sha256', '')
    retired = lineage.get('retired_test_seeds')
    if not re.fullmatch(r'[0-9a-f]{64}', sha) or not isinstance(retired, list):
        raise ValueError('Missing parent checkpoint/retired test provenance')
    promoted = splits['train']['manifest']['collection']['flight_plan'].get('provenance', {}).get('retired_test_seeds', [])
    if retired != promoted:
        raise ValueError('Lineage retired test seeds differ from collection plan')
    for name, split in splits.items():
        expected = split['manifest'].get('corrective_parent_checkpoint_sha256')
        if expected != sha and (name == 'train' or expected is not None):
            raise ValueError('Lineage checkpoint differs from collection parent')


def inspect_split(value, split, expected_count, suite=SUITE):
    root, path = manifest_location(value)
    manifest_record = source_record(root, 'manifest.json')
    manifest = read_object(path)
    if (manifest.get('schema_version') != 'planner-dataset-v1' or manifest.get('contract') != CONTRACT or
            manifest.get('suite') != suite or manifest.get('status') != 'complete' or manifest.get('split') != split):
        raise ValueError('Expected complete diverse20-v1 ' + split + ' manifest')
    metadata = manifest.get('environment_metadata', {})
    families = metadata.get('scene_families', [])
    if (metadata.get('scene_suite') != suite or metadata.get('scene_version') != suite or
            tuple(families) != FAMILIES or
            any(not isinstance(family, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', family) for family in families) or
            metadata.get('image_size') != 224 or metadata.get('physics_hz') != 240 or
            metadata.get('tracker_hz') != 80 or metadata.get('planner_hz') != 10):
        raise ValueError('Invalid diverse20 planner environment metadata')
    if manifest.get('contract_hash') != canonical_hash(metadata):
        raise ValueError('Invalid renderer/dynamics contract hash')
    config = manifest.get('collection', {})
    config_payload = {key: item for key, item in config.items() if key != 'config_hash'}
    config_hash = canonical_hash(config_payload)
    if config.get('config_hash') != config_hash or manifest.get('collection_config_hash') != config_hash:
        raise ValueError('Collection provenance hash mismatch')
    episodes = manifest.get('episodes', [])
    flight_plan = config.get('flight_plan')
    explicit = config.get('version') == 'planner-collection-v3'
    planned = validate_flight_plan(flight_plan, split, families) if explicit else None
    if explicit and (manifest.get('expert_validity_policy') != 'mask_invalid_expert_rows_v1' or
            (split == 'train' and not re.fullmatch(r'[0-9a-f]{64}', manifest.get('corrective_parent_checkpoint_sha256') or ''))):
        raise ValueError('Missing corrective validity policy or parent checkpoint identity')
    if explicit and manifest.get('corrective_parent_checkpoint_sha256') != config.get('correction_checkpoint_sha256'):
        raise ValueError('Corrective parent checkpoint differs from collection config')
    if (len(episodes) != expected_count or manifest.get('requested_episodes') != expected_count or
            config.get('episodes') != expected_count or config.get('suite') != suite or
            config.get('split') != split or config.get('environment') != ('explicit_plan' if explicit else 'mixed') or
            manifest.get('environment') != ('explicit_plan' if explicit else 'mixed') or
            (not explicit and config.get('start_seed') != SEEDS[split]) or
            (explicit and len(planned) != expected_count) or
            config.get('environment_metadata') != metadata):
        raise ValueError('Dataset must contain the exact expected episode count and deterministic split plan')
    if (manifest.get('source_git') != config.get('source_git') or
            manifest.get('source_hashes') != config.get('source_hashes') or
            not isinstance(config.get('source_git'), str) or not re.fullmatch(r'[0-9a-f]{40}', config['source_git']) or
            not config.get('source_hashes') or any(not re.fullmatch(r'[0-9a-f]{64}', sha) for sha in config['source_hashes'].values())):
        raise ValueError('Missing or inconsistent source provenance')
    collection_record = source_record(root, 'collection.json')
    if read_object(collection_record['_source']) != config:
        raise ValueError('collection.json differs from committed manifest')
    metadata_files = [manifest_record, collection_record]
    if explicit:
        record = source_record(root, 'flight-plan.json')
        if read_object(record['_source']) != flight_plan:
            raise ValueError('flight-plan.json differs from collection provenance')
        metadata_files.append(record)
    entries = []
    seen = set()
    family_counts = Counter()
    mode_counts, outcomes = Counter(), Counter()
    total_rows, valid_rows = 0, 0
    for index, episode in enumerate(episodes):
        item = planned[index] if explicit else None
        seed = item['seed'] if explicit else SEEDS[split] + index
        family = item['family'] if explicit else families[seed % len(families)]
        scene_id = f'{family}:{seed}'
        if explicit and item.get('scene_perturbation'):
            scene_id += ':' + item['scene_perturbation']
        directory = f'{family}-{seed}'
        if (episode.get('seed') != seed or episode.get('family') != family or
                episode.get('scene_id') != scene_id or episode['scene_id'] in seen or
                episode.get('collection_config_hash') != config_hash or
                type(episode.get('n')) is not int or episode['n'] < 1):
            raise ValueError('Episode identity/count differs from deterministic plan')
        if explicit and (episode.get('flight_plan_item') != item or episode.get('collection_mode') != item['mode']):
            raise ValueError('Episode differs from exact explicit flight plan')
        seen.add(episode['scene_id'])
        family_counts[family] += 1
        total_rows += episode['n']
        mode, outcome = episode.get('collection_mode'), episode.get('outcome')
        if mode not in ('expert', 'corrective') or not isinstance(outcome, dict):
            raise ValueError('Episode must preserve collection mode and its recorded outcome')
        mode_counts[mode] += 1
        success = bool(outcome.get('success', False))
        outcomes['success'] += int(success)
        outcomes['failed_' + mode] += int(not success)
        outcomes['collision'] += int(bool(outcome.get('collision', False)))
        outcomes['out_of_bounds'] += int(bool(outcome.get('out_of_bounds', False)))
        outcomes['other_failure_or_time_limit'] += int(not success and not outcome.get('collision') and not outcome.get('out_of_bounds'))
        episode_record = source_record(root, directory + '/episode.json')
        if read_object(episode_record['_source']) != episode:
            raise ValueError('episode.json differs from committed manifest')
        records = [episode_record]
        allocated = set()
        keys = (*KEYS, 'expert_valid', 'expert_status') if explicit else KEYS
        if set(episode.get('hashes', {})) != set(keys):
            raise ValueError('Episode declares unsupported or missing array hashes')
        for key in keys:
            name = directory + '/' + key + '.npy'
            expected = episode.get('hashes', {}).get(key)
            if episode.get(key) != name or not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
                raise ValueError('Episode must identify all four exact NPY paths and hashes')
            record = source_record(root, name, expected)
            allocated.add(check_npy(record['_source'], key, episode['n']))
            records.append(record)
        if explicit:
            valid_rows += validate_validity_sidecars(root, episode)
        if len(allocated) != 1:
            raise ValueError('Episode arrays have inconsistent allocated lengths')
        entries.append({'split': split, 'directory': directory, 'scene_id': episode['scene_id'],
                        'seed': seed, 'family': family, 'n': episode['n'], 'files': records})
    if (manifest.get('n') != total_rows or (not explicit and
            (len(family_counts) != 20 or len(set(family_counts.values())) != 1))):
        raise ValueError('Manifest total rows or balanced twenty-family coverage differs')
    if manifest.get('failed_episodes', expected_count - outcomes['success']) != expected_count - outcomes['success']:
        raise ValueError('Manifest failed episode count differs from recorded outcomes')
    if explicit and (manifest.get('valid_expert_samples') != valid_rows or
            manifest.get('invalid_expert_samples') != total_rows - valid_rows):
        raise ValueError('Manifest expert validity totals differ')
    return {'root': root, 'manifest': manifest, 'metadata_files': metadata_files,
            'episodes': entries, 'summary': {'episodes': len(entries), 'rows': total_rows,
                'family_counts': dict(sorted(family_counts.items())), 'manifest_sha256': manifest_record['sha256'],
                'collection_modes': dict(mode_counts), 'outcomes': dict(outcomes),
                **({'valid_expert_samples': valid_rows, 'invalid_expert_samples': total_rows-valid_rows} if explicit else {})}}


def inspect_datasets(train_data, val_data, expected_counts=None, *, suite=SUITE, lineage=None):
    counts = COUNTS if expected_counts is None else expected_counts
    splits = {name: inspect_split(value, name, counts[name], suite=suite) for name, value in
              (('train', train_data), ('validation', val_data))}
    if splits['train']['root'] == splits['validation']['root']:
        raise ValueError('Training and validation source roots must differ')
    if splits['train']['manifest']['environment_metadata'] != splits['validation']['manifest']['environment_metadata']:
        raise ValueError('Training and validation renderer/dynamics contracts differ')
    train_seeds = {row['seed'] for row in splits['train']['episodes']}
    if train_seeds.intersection(row['seed'] for row in splits['validation']['episodes']):
        raise ValueError('Training and validation scene seeds overlap')
    records = [record for split in splits.values() for record in split['metadata_files']] + [
        record for split in splits.values() for row in split['episodes'] for record in row['files']]
    if any(split['manifest']['collection'].get('version') == 'planner-collection-v3' for split in splits.values()):
        if not all(split['manifest']['collection'].get('version') == 'planner-collection-v3' for split in splits.values()):
            raise ValueError('Do not mix legacy and explicit split formats in a new backup')
        validate_lineage(lineage, splits, suite)
    return {'suite': suite, 'lineage': lineage, 'splits': splits, 'source_bytes': sum(row['bytes'] for row in records),
            'source_files': len(records), 'episodes': sum(len(split['episodes']) for split in splits.values()),
            'identity': {name: split['summary'] for name, split in splits.items()}}


def public_record(record):
    return {key: record[key] for key in ('path', 'bytes', 'sha256')}


def atomic_json(path, value):
    fd, name = tempfile.mkstemp(prefix='.metadata-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as destination:
            destination.write(encoded(value))
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


class CheckedReader:
    def __init__(self, stream):
        self.stream, self.hash = stream, hashlib.sha256()
    def read(self, size=-1):
        data = self.stream.read(size)
        self.hash.update(data)
        return data


def write_archive(target, split, episode):
    fd, temporary = tempfile.mkstemp(prefix='.archive-', suffix='.tar.gz', dir=target.parent)
    os.close(fd)
    try:
        with Path(temporary).open('wb') as raw:
            with gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=3, mtime=0) as zipped:
                with tarfile.open(fileobj=zipped, mode='w|', format=tarfile.PAX_FORMAT) as archive:
                    for record in sorted(episode['files'], key=lambda row: row['path']):
                        source = record['_source']
                        if signature(source) != record['_signature']:
                            raise ValueError('Dataset changed before archive streaming')
                        info = tarfile.TarInfo(split + '/' + record['path'])
                        info.size, info.mode, info.mtime = record['bytes'], 0o644, 0
                        with source.open('rb') as stream:
                            checked = CheckedReader(stream)
                            archive.addfile(info, checked)
                        if checked.hash.hexdigest() != record['sha256'] or signature(source) != record['_signature']:
                            raise ValueError('Dataset changed during archive streaming')
            raw.flush()
            os.fsync(raw.fileno())
        # Target names are immutable; an interrupted temporary file never appears complete.
        os.link(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def prepare(plan, staging):
    staging = Path(staging).expanduser()
    if staging.is_symlink():
        raise ValueError('Symlinked staging directories are forbidden')
    staging = staging.resolve()
    for split in plan['splits'].values():
        if staging == split['root'] or staging.is_relative_to(split['root']) or split['root'].is_relative_to(staging):
            raise ValueError('Staging must be separate from dataset sources')
    staging.mkdir(parents=True, exist_ok=True)
    identity = {'schema': 'planner-dataset-archives-v1', 'suite': plan.get('suite', SUITE), 'splits': plan['identity']}
    if plan.get('lineage'):
        identity['lineage'] = plan['lineage']
    identity_path = staging / 'dataset-plan.json'
    if identity_path.exists():
        if identity_path.is_symlink() or read_object(identity_path) != identity:
            raise ValueError('Staging directory belongs to a different dataset')
    elif any(staging.iterdir()):
        raise ValueError('Use an empty staging directory or this dataset existing preparation')
    else:
        atomic_json(identity_path, identity)
    records = []
    for split_name, split in plan['splits'].items():
        for source in split['metadata_files']:
            name = split_name + '/' + source['path']
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() or target.parent.is_symlink():
                raise ValueError('Symlinked staging payloads are forbidden')
            if not target.exists():
                with source['_source'].open('rb') as reader, target.open('xb') as destination:
                    shutil.copyfileobj(reader, destination, 1024 * 1024)
            if digest(target) != source['sha256']:
                raise ValueError('Prepared metadata differs from source')
            records.append({'path': name, 'bytes': source['bytes'], 'sha256': source['sha256']})
        for episode in split['episodes']:
            name = f"archives/{split_name}/{episode['directory']}.tar.gz"
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() or any(parent.is_symlink() for parent in target.parents if parent.is_relative_to(staging)):
                raise ValueError('Symlinked staging archive paths are forbidden')
            receipt = target.with_suffix('.receipt.json')
            source_files = [public_record(row) for row in episode['files']]
            archive = None
            if target.exists() and receipt.exists() and not receipt.is_symlink():
                candidate = read_object(receipt)
                if (candidate.get('path') == name and candidate.get('scene_id') == episode['scene_id'] and
                        candidate.get('n') == episode['n'] and candidate.get('source_files') == source_files and
                        candidate.get('bytes') == target.stat().st_size and
                        candidate.get('sha256') == digest(target)):
                    archive = candidate
            if archive is None:
                if target.exists():
                    raise ValueError('Existing archive has no matching validated receipt; choose fresh staging')
                write_archive(target, split_name, episode)
                archive = {'path': name, 'bytes': target.stat().st_size, 'sha256': digest(target),
                           'scene_id': episode['scene_id'], 'n': episode['n'], 'source_files': source_files}
                atomic_json(receipt, archive)
            records.append(archive)
            print(json.dumps({'prepared_episode': episode['scene_id'], 'split': split_name, 'archive_bytes': archive['bytes']}), flush=True)
    provenance = {'suite': plan.get('suite', SUITE), 'model_contract': CONTRACT, 'splits': {
        name: {'source_git': split['manifest']['source_git'], 'source_hashes': split['manifest']['source_hashes'],
               'collection_config_hash': split['manifest']['collection_config_hash'],
               'manifest_sha256': split['summary']['manifest_sha256']} for name, split in plan['splits'].items()}}
    description = ("# Diverse20 simulator demonstration backup\n\n"
        "Complete training and validation splits; exact episode counts and valid-row counts are in backup-manifest.json. "
        "Complete means collection finished; it does not mean every flight succeeded. All original episodes, "
        "including failed expert flights and corrective flights, are preserved without filtering. "
        "These are privileged teacher labels in physical PyBullet simulation, not learned-policy or real-flight results.\n\n"
        "Each archives/<split>/<family>-<seed>.tar.gz contains the original four NPY files and episode.json, "
        "including every allocated unused row. Explicit collection-v3 also includes the expert_valid/expert_status arrays. Gzip is lossless. Archive members start with <split>/, so extracting "
        "all archives into one fresh directory reconstructs the original layout beside the copied split manifests. "
        "The trainer reads only each episode's n observed rows, applying expert_valid for collection-v3 labels. No checkpoint, credentials, lock file or partial episode is included.\n\n"
        "First verify each downloaded archive's SHA-256 and byte count from backup-manifest.json. Inspect tar members "
        "and extract only the listed regular relative paths into a new directory. Then verify every restored file "
        "against source_files and each split manifest before using the data or removing any source. Remote size "
        "verification alone is not an end-to-end checksum restore. Source Git revisions and source hashes are "
        "preserved in source-provenance.json and the original split manifests.\n")
    description += ('\n| Split | Episodes | Valid rows | Expert | Corrective | Successful | Failed expert | Failed corrective | Collision | Bounds | Other failure/time limit |\n'
                    '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n')
    for name, split in plan['splits'].items():
        summary = split['summary']
        modes, outcomes = summary['collection_modes'], summary['outcomes']
        values = [name, summary['episodes'], summary['rows'], modes.get('expert', 0), modes.get('corrective', 0),
                  outcomes['success'], outcomes.get('failed_expert', 0), outcomes.get('failed_corrective', 0),
                  outcomes['collision'], outcomes['out_of_bounds'], outcomes['other_failure_or_time_limit']]
        description += '| ' + ' | '.join(str(value) for value in values) + ' |\n'
    description += '\nCollision and bounds flags may overlap. Per-episode outcomes and brake/sample counts remain in the unchanged manifests and episode records.\n'
    payloads = [('source-provenance.json', encoded(provenance))]
    if plan.get('lineage'):
        lineage = plan['lineage']
        parent = lineage['parent_dataset']
        catalog = {'schema': 'planner-multi-source-catalog-v1', 'lineage': lineage,
            'sources': [{'role': 'original', **parent},
                        {'role': 'corrective', 'location': 'this_version', 'splits': plan['identity']}],
            'aggregate': {name: {key: parent['splits'][name][key]+plan['identity'][name][key]
                                for key in ('episodes', 'rows')} for name in plan['splits']},
            'training_rule': 'apply expert_valid only to sources that declare mask_invalid_expert_rows_v1; retain all observed rows in archives',
            'restore_rule': 'restore each immutable source under a separate directory; never merge manifests or overwrite the original version'}
        payloads.append(('multi-source-plan.json', encoded(catalog)))
        description += ('\nThis version adds corrective observations and the expert_valid/expert_status NPY sidecars, including invalid-label rows. '
                        'Training applies expert_valid; archives retain every observed and allocated row. Original data is referenced in '
                        'multi-source-plan.json and is never reuploaded. Restore the parent immutable prefix and this prefix into separate '
                        'directories, verify each manifest SHA-256 and every payload, then supply both source manifests to training. '
                        'The lineage records the frozen parent checkpoint and retired test seeds, which are no longer held out.\n')
    payloads.append(('README.md', description.encode()))
    for name, payload in payloads:
        target = staging / name
        if target.is_symlink():
            raise ValueError('Symlinked staging metadata is forbidden')
        if target.exists() and target.read_bytes() != payload:
            raise ValueError('Existing prepared description/provenance differs')
        if not target.exists():
            with target.open('xb') as destination:
                destination.write(payload)
        records.append({'path': name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()})
    # Read-only training can coexist; source writers cannot silently change this backup.
    for split in plan['splits'].values():
        for row in split['metadata_files']:
            if digest(row['_source']) != row['sha256']:
                raise ValueError('Dataset metadata changed during preparation')
        for episode in split['episodes']:
            if any(signature(row['_source']) != row['_signature'] for row in episode['files']):
                raise ValueError('Dataset files changed during preparation')
    manifest = {**identity, 'status': 'complete', 'archive_format': 'deterministic-tar-gzip-v1',
                'source_bytes': plan['source_bytes'], 'source_files': plan['source_files'],
                'episode_archives': plan['episodes'], 'upload_bytes': sum(row['bytes'] for row in records),
                'files': sorted(records, key=lambda row: row['path']),
                'remote_verification': 'sizes only; SHA-256 restore required before source deletion'}
    manifest_bytes = encoded(manifest)
    prefix = 'datasets/' + identity['suite'] + '/' + hashlib.sha256(manifest_bytes).hexdigest()
    index = staging / 'backup-manifest.json'
    if index.is_symlink() or index.exists() and index.read_bytes() != manifest_bytes:
        raise ValueError('Existing completion manifest differs')
    if not index.exists():
        with index.open('xb') as destination:
            destination.write(manifest_bytes)
    return prefix, manifest


def verify_episode_archive(path, record):
    """Stream a downloaded episode's exact member bytes against the backup index."""
    path = Path(path)
    if path.is_symlink() or path.stat().st_size != record['bytes'] or digest(path) != record['sha256']:
        raise ValueError('Downloaded archive checksum/size mismatch')
    split = PurePosixPath(record['path']).parts[1]
    expected = {split + '/' + row['path']: row for row in record['source_files']}
    restored = set()
    with tarfile.open(path, mode='r|gz') as archive:
        for member in archive:
            if member.name not in expected or member.name in restored or not member.isfile():
                raise ValueError('Archive contains an unexpected, duplicate or non-regular member')
            row = expected[member.name]
            if member.size != row['bytes']:
                raise ValueError('Restored member byte count differs')
            result = hashlib.sha256()
            stream = archive.extractfile(member)
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                result.update(block)
            if result.hexdigest() != row['sha256']:
                raise ValueError('Restored member checksum differs')
            restored.add(member.name)
    if restored != set(expected):
        raise ValueError('Archive is missing expected source members')
    return {'archive_sha256_verified': True, 'restored_file_checksums_verified': len(restored)}


def mounted_nas(path):
    path = Path(path).expanduser()
    if path.is_symlink():
        raise ValueError('NAS root must not be a symlink')
    path = path.resolve(strict=True)
    if not path.is_dir() or not any(os.path.ismount(parent) for parent in (path, *path.parents) if parent != Path(parent.anchor)):
        raise ValueError('NAS root must be under an existing mounted volume; refusing local fallback')
    return path


def verify_prepared(staging, prefix, manifest):
    staging = Path(staging).resolve(strict=True)
    marker = safe_file(staging, 'backup-manifest.json')
    if (prefix != 'datasets/' + manifest['suite'] + '/' + digest(marker) or read_object(marker) != manifest):
        raise ValueError('Local backup manifest differs from immutable content-hash prefix')
    for row in manifest['files']:
        source = safe_file(staging, row['path'])
        if source.stat().st_size != row['bytes'] or digest(source) != row['sha256']:
            raise ValueError('Prepared payload checksum differs before publication')
    return staging, marker


def publish_nas(staging, nas_root, prefix, manifest):
    """Publish one complete immutable dataset version on a proven NAS mount."""
    import fcntl
    staging, marker = verify_prepared(staging, prefix, manifest)
    nas = mounted_nas(nas_root)
    if manifest.get('lineage'):
        original = manifest['lineage']['parent_dataset']
        parent_marker = safe_file(nas, original['prefix']+'/backup-manifest.json')
        if digest(parent_marker, NAS_MIB_PER_SECOND) != original['manifest_sha256']:
            raise ValueError('Referenced immutable NAS parent completion manifest checksum differs')
        parent_index = read_object(parent_marker)
        if any(parent_index.get('splits', {}).get(name, {}).get(key) != original['splits'][name][key]
               for name in ('train', 'validation') for key in ('episodes', 'rows')):
            raise ValueError('Referenced immutable NAS parent split totals differ')
    parent = nas / 'datasets' / manifest['suite']
    if any(path.is_symlink() for path in (nas / 'datasets', parent)):
        raise ValueError('Symlinked NAS destination directories are forbidden')
    mounted_nas(nas)
    parent.mkdir(parents=True, exist_ok=True)
    version = prefix.rsplit('/', 1)[1]
    destination = parent / version
    rows = [*manifest['files'], {'path': 'backup-manifest.json', 'bytes': marker.stat().st_size, 'sha256': digest(marker)}]
    mounted_nas(nas)
    lock_path = parent / ('.' + version + '.publish.lock')
    if lock_path.is_symlink():
        raise ValueError('Symlinked NAS publication lock is forbidden')
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        mounted_nas(nas)
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink() or not destination.is_dir():
                raise ValueError('Immutable NAS destination is not a regular directory')
            actual_files = {str(path.relative_to(destination)) for path in destination.rglob('*') if path.is_file()}
            if actual_files != {row['path'] for row in rows}:
                raise ValueError('Immutable NAS version already exists with different contents')
            for row in rows:
                mounted_nas(nas)
                if digest(safe_file(destination, row['path']), NAS_MIB_PER_SECOND) != row['sha256']:
                    raise ValueError('Immutable NAS version checksum differs; refusing overwrite')
            return {'status': 'already_verified', 'path': str(destination), 'version': version}
        if shutil.disk_usage(parent).free < sum(row['bytes'] for row in rows):
            raise ValueError('Insufficient free space for immutable NAS dataset version')
        mounted_nas(nas)
        partial = parent / ('.' + version + '.partial')
        if partial.is_symlink():
            raise ValueError('Symlinked partial NAS version is forbidden')
        partial.mkdir(exist_ok=True)
        allowed = {row['path'] for row in rows} | {row['path']+'.copying' for row in rows}
        if any(path.is_symlink() or (path.is_file() and str(path.relative_to(partial)) not in allowed)
               for path in partial.rglob('*')):
            raise ValueError('Partial NAS version contains unexpected or symlinked payloads')
        # The completion marker is the last copied file, before directory publication.
        for row in rows:
            mounted_nas(nas)
            source = safe_file(staging, row['path'])
            target = partial / row['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != row['bytes'] or digest(safe_file(partial, row['path']), NAS_MIB_PER_SECOND) != row['sha256']:
                    raise ValueError('Existing partial NAS payload differs; refusing overwrite')
                continue
            copying = target.with_name(target.name + '.copying')
            if copying.is_symlink():
                raise ValueError('Symlinked NAS temporary payload is forbidden')
            with source.open('rb') as reader, copying.open('wb') as writer:
                for block in paced_blocks(reader, NAS_MIB_PER_SECOND):
                    writer.write(block)
                writer.flush()
                os.fsync(writer.fileno())
            mounted_nas(nas)
            if copying.stat().st_size != row['bytes'] or digest(copying, NAS_MIB_PER_SECOND) != row['sha256']:
                raise ValueError('NAS restored payload checksum verification failed')
            copying.rename(target)
        mounted_nas(nas)
        if destination.exists():
            raise ValueError('Immutable NAS version appeared concurrently; refusing overwrite')
        partial.rename(destination)
        return {'status': 'complete_checksums_verified', 'path': str(destination), 'version': version,
                'payload_files': len(manifest['files']), 'source_retained': True}


def upload(api, bucket, prefix, manifest, staging, *, max_private_bytes=MAX_PRIVATE_BYTES, other_private_bytes=0, batch_size=16):
    if not 0 < max_private_bytes <= MAX_PRIVATE_BYTES or other_private_bytes < 0:
        raise ValueError('Private storage budget must stay within 100 GB; other usage must be nonnegative')
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError('Upload batches must contain between one and thirty-two files')
    if api.bucket_info(bucket_id=bucket).private is not True:
        raise ValueError('Refusing upload: destination bucket is not private')
    all_remote = list(api.list_bucket_tree(bucket_id=bucket, recursive=True))
    if manifest.get('lineage'):
        parent_marker = manifest['lineage']['parent_dataset']['prefix'] + '/backup-manifest.json'
        if not any(row.path == parent_marker and getattr(row, 'size', 0) > 0 for row in all_remote):
            raise ValueError('Referenced immutable parent completion manifest is missing from private bucket')
    existing = {row.path: row for row in all_remote if row.path.startswith(prefix + '/')}
    expected = {prefix + '/' + row['path']: row for row in manifest['files']}
    marker_name = prefix + '/backup-manifest.json'
    marker_path = Path(staging) / 'backup-manifest.json'
    marker_size = marker_path.stat().st_size
    if set(existing) - set(expected) - {marker_name}:
        raise ValueError('Immutable dataset prefix contains unexpected objects')
    for name, row in existing.items():
        wanted = marker_size if name == marker_name else expected[name]['bytes']
        if getattr(row, 'size', None) != wanted:
            raise ValueError('Immutable dataset prefix contains a conflicting object size')
    if marker_name in existing:
        if not set(expected).issubset(existing):
            raise ValueError('Remote completion marker exists without every expected payload')
        return {'status': 'already_complete_sizes_verified', 'prefix': prefix}
    staging, marker_path = verify_prepared(staging, prefix, manifest)
    sizes = [getattr(row, 'size', None) for row in all_remote]
    if any(type(size) is not int or size < 0 for size in sizes):
        raise ValueError('Cannot estimate private bucket usage from returned object sizes')
    current_bytes = sum(sizes)
    missing_bytes = sum(row['bytes'] for name, row in expected.items() if name not in existing) + marker_size
    projected = current_bytes + missing_bytes + other_private_bytes
    if projected > max_private_bytes:
        raise ValueError('Projected private storage exceeds the configured allowance estimate')
    print(json.dumps({'bucket_current_bytes': current_bytes, 'new_upload_bytes': missing_bytes,
                      'other_private_bytes': other_private_bytes, 'projected_private_bytes': projected,
                      'max_private_bytes': max_private_bytes,
                      'estimate_scope': 'visible bucket objects plus explicitly supplied other account storage'}), flush=True)
    uploaded = 0
    missing = []
    for name, row in expected.items():
        if name in existing:
            print(json.dumps({'resumed_existing': row['path'], 'bytes': row['bytes']}), flush=True)
            continue
        missing.append((name, row))
    for offset in range(0, len(missing), batch_size):
        group = missing[offset:offset + batch_size]
        sources = [(safe_file(staging, row['path']), name) for name, row in group]
        before = {name: signature(source) for source, name in sources}
        api.batch_bucket_files(bucket_id=bucket, add=sources)
        # Each object remains independently resumable, while requests are bounded
        # to one batch and one paginated prefix listing per group of 16 payloads.
        returned = {item.path: item for item in api.list_bucket_tree(bucket_id=bucket, prefix=prefix + '/', recursive=True)}
        for (name, row), (source, _) in zip(group, sources):
            if (name not in returned or getattr(returned[name], 'size', None) != row['bytes'] or
                    before[name] != signature(source)):
                raise ValueError('Remote payload verification failed; completion manifest was not uploaded')
            uploaded += 1
            print(json.dumps({'uploaded': row['path'], 'bytes': row['bytes']}), flush=True)
    remote = {row.path: row for row in api.list_bucket_tree(bucket_id=bucket, prefix=prefix + '/', recursive=True)}
    if set(remote) != set(expected) or any(getattr(remote[name], 'size', None) != row['bytes'] for name, row in expected.items()):
        raise ValueError('Final remote size verification failed; completion manifest was not uploaded')
    # Last write: an index is complete only after all payload objects were verified.
    api.batch_bucket_files(bucket_id=bucket, add=[(marker_path, marker_name)])
    markers = {row.path: row for row in api.list_bucket_tree(bucket_id=bucket, prefix=marker_name, recursive=True)}
    if marker_name not in markers or getattr(markers[marker_name], 'size', None) != marker_size:
        raise ValueError('Remote completion manifest size verification failed')
    return {'status': 'complete_sizes_verified', 'prefix': prefix, 'uploaded_files': uploaded,
            'resumed_files': len(existing), 'payload_bytes': manifest['upload_bytes'],
            'restore_sha256_still_required': True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--val-data', type=Path, required=True)
    parser.add_argument('--staging-dir', type=Path)
    parser.add_argument('--suite', default=SUITE)
    parser.add_argument('--train-episodes', type=int, default=COUNTS['train'])
    parser.add_argument('--val-episodes', type=int, default=COUNTS['validation'])
    parser.add_argument('--lineage', type=Path, help='Exact immutable parent/checkpoint/retired-seed JSON provenance')
    parser.add_argument('--nas-mib-per-second', type=float, default=8, help='Bound each NAS copy/read pass (default 8 MiB/s)')
    parser.add_argument('--prepare', action='store_true', help='Create/reuse verified local episode archives')
    parser.add_argument('--upload', action='store_true', help='Explicitly upload prepared archives to existing private bucket')
    parser.add_argument('--bucket', default=DEFAULT_BUCKET)
    parser.add_argument('--nas-root', type=Path, help='Also publish an immutable version under an already mounted NAS root')
    parser.add_argument('--max-private-bytes', type=int, default=MAX_PRIVATE_BYTES)
    parser.add_argument('--other-private-bytes', type=int, default=0,
                        help='Known private account usage outside this bucket, included in allowance estimate')
    args = parser.parse_args(argv)
    global NAS_MIB_PER_SECOND
    if not math.isfinite(args.nas_mib_per_second) or not 0 < args.nas_mib_per_second <= 64:
        parser.error('--nas-mib-per-second must be greater than zero and at most 64')
    NAS_MIB_PER_SECOND = args.nas_mib_per_second
    if not re.fullmatch(r'[a-z][a-z0-9-]*', args.suite) or min(args.train_episodes, args.val_episodes) < 1:
        parser.error('Invalid suite or episode counts')
    if args.staging_dir is not None:
        args.staging_dir = args.staging_dir.expanduser().resolve()
    if args.lineage and args.bucket != DEFAULT_BUCKET:
        parser.error('Lineage publication must use the existing private parent bucket')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', args.bucket):
        parser.error('--bucket must be namespace/name')
    if (args.prepare or args.upload or args.nas_root) and args.staging_dir is None:
        parser.error('--staging-dir is required for --prepare, --upload or --nas-root')
    if not 0 < args.max_private_bytes <= MAX_PRIVATE_BYTES or args.other_private_bytes < 0:
        parser.error('Storage estimate must be nonnegative and allowance at most 100 GB')
    try:
        plan = inspect_datasets(args.train_data, args.val_data,
            expected_counts={'train': args.train_episodes, 'validation': args.val_episodes},
            suite=args.suite, lineage=read_object(args.lineage) if args.lineage else None)
        result = {'action': 'validate_only', 'suite': args.suite, 'bucket': args.bucket,
                  'episodes': plan['episodes'], 'source_files': plan['source_files'],
                  'source_bytes': plan['source_bytes'], 'splits': plan['identity'],
                  'archive_memory': 'streaming fixed-size buffers, no dataset-sized allocation',
                  'source_retained': True}
        if args.prepare or args.upload or args.nas_root:
            prefix, manifest = prepare(plan, args.staging_dir)
            result.update(action='prepared', prefix=prefix, staging_dir=str(args.staging_dir),
                          prepared_payload_bytes=manifest['upload_bytes'],
                          backup_manifest_bytes=(args.staging_dir / 'backup-manifest.json').stat().st_size)
            if args.nas_root:
                result['nas'] = publish_nas(args.staging_dir, args.nas_root, prefix, manifest)
            if args.upload:
                try:
                    from huggingface_hub import HfApi
                except ImportError:
                    raise ValueError('Install requirements-backup.txt and authenticate locally with hf auth login') from None
                result['upload'] = upload(HfApi(), args.bucket, prefix, manifest, args.staging_dir,
                    max_private_bytes=args.max_private_bytes, other_private_bytes=args.other_private_bytes)
        print(json.dumps(result, indent=2), flush=True)
        return 0
    except Exception as error:
        # Do not print SDK exceptions or authenticated URLs/credentials.
        if isinstance(error, ValueError):
            parser.error(str(error))
        parser.exit(1, 'Dataset backup failed. Check local sources, available disk space, cached authentication and bucket access; credentials are not printed.\n')


if __name__ == '__main__':
    raise SystemExit(main())
