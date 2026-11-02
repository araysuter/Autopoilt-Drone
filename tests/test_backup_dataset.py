"""Dataset backup tests use only stdlib sources and a fake private bucket."""
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

spec = importlib.util.spec_from_file_location('backup_dataset', Path(__file__).parents[1] / 'scripts/backup-dataset-hf.py')
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(backup.encoded(value))


def npy(path, key, allocated=2):
    dtype, tail, width = backup.SHAPES[key]
    shape = (allocated, *tail)
    raw = repr({'descr': dtype, 'fortran_order': False, 'shape': shape}).encode('latin1')
    header = raw + b' ' * ((64 - (10 + len(raw) + 1) % 64) % 64) + b'\n'
    path.write_bytes(b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header + b'\x00' * (backup.math.prod(shape) * width))


def make_split(root, split, count=20):
    root.mkdir()
    metadata = {'scene_suite': backup.SUITE, 'scene_version': backup.SUITE,
                'scene_families': list(backup.FAMILIES), 'image_size': 224,
                'physics_hz': 240, 'tracker_hz': 80, 'planner_hz': 10}
    config = {'episodes': count, 'suite': backup.SUITE, 'split': split, 'environment': 'mixed',
              'start_seed': backup.SEEDS[split], 'environment_metadata': metadata,
              'source_git': 'a' * 40, 'source_hashes': {'planner_data.py': 'b' * 64}}
    config['config_hash'] = backup.canonical_hash(config)
    episodes = []
    for seed in range(backup.SEEDS[split], backup.SEEDS[split] + count):
        family = backup.FAMILIES[seed % len(backup.FAMILIES)]
        directory = root / f'{family}-{seed}'
        directory.mkdir()
        episode = {'seed': seed, 'family': family, 'scene_id': f'{family}:{seed}', 'n': 1,
                   'collection_mode': 'expert', 'collection_config_hash': config['config_hash'],
                   'outcome': {'success': True}, 'hashes': {}}
        for key in backup.KEYS:
            npy(directory / (key + '.npy'), key)
            episode[key] = directory.name + '/' + key + '.npy'
            episode['hashes'][key] = backup.digest(directory / (key + '.npy'))
        write_json(directory / 'episode.json', episode)
        episodes.append(episode)
    manifest = {'schema_version': 'planner-dataset-v1', 'contract': backup.CONTRACT,
                'suite': backup.SUITE, 'split': split, 'status': 'complete', 'environment': 'mixed',
                'contract_hash': backup.canonical_hash(metadata), 'environment_metadata': metadata,
                'source_git': config['source_git'], 'source_hashes': config['source_hashes'],
                'collection_config_hash': config['config_hash'], 'collection': config,
                'requested_episodes': count, 'episodes': episodes, 'n': count}
    write_json(root / 'manifest.json', manifest)
    write_json(root / 'collection.json', config)
    return root


@pytest.fixture
def pair(tmp_path):
    return make_split(tmp_path / 'train', 'train'), make_split(tmp_path / 'validation', 'validation')


def inspect(pair):
    return backup.inspect_datasets(*pair, expected_counts={'train': 20, 'validation': 20})


class Bucket:
    def __init__(self, private=True):
        self.private, self.files, self.writes = private, {}, []
    def bucket_info(self, **kwargs):
        return SimpleNamespace(private=self.private)
    def list_bucket_tree(self, *, bucket_id, recursive=True, prefix=''):
        return iter(SimpleNamespace(path=path, size=len(payload)) for path, payload in self.files.items() if path.startswith(prefix))
    def batch_bucket_files(self, *, bucket_id, add):
        for source, name in add:
            assert name not in self.files, 'Immutable files must not be overwritten'
            self.files[name] = Path(source).read_bytes()
            self.writes.append(name)


def test_default_requires_exact_500_training_and_100_validation(pair):
    with pytest.raises(ValueError, match='exact expected episode count'):
        backup.inspect_datasets(*pair)
    plan = inspect(pair)
    assert plan['episodes'] == 40 and plan['source_files'] == 204
    assert plan['source_bytes'] > 12_000_000
    assert plan['identity']['train']['rows'] == 20


def test_archives_restore_all_original_bytes_including_unused_rows(pair, tmp_path):
    plan = inspect(pair)
    (pair[0] / '.env').write_text('unrelated secret must not be backed up')
    first = plan['splits']['train']['episodes'][0]
    (pair[0] / first['directory'] / 'unrelated.pt').write_text('not selected')
    staging = tmp_path / 'staging'
    prefix, manifest = backup.prepare(plan, staging)
    assert prefix == 'datasets/diverse20-v1/' + backup.digest(staging / 'backup-manifest.json')
    archives = [row for row in manifest['files'] if row['path'].endswith('.tar.gz')]
    assert len(archives) == 40
    assert manifest['source_files'] == 204
    assert len(manifest['files']) == 46  # Forty episodes, four source manifests, two descriptions.
    assert manifest['upload_bytes'] < manifest['source_bytes'] // 10
    verified = backup.verify_episode_archive(staging / archives[0]['path'], archives[0])
    assert verified['restored_file_checksums_verified'] == 5
    assert verified['archive_sha256_verified']
    assert not any('.env' in row['path'] or row['path'].endswith('.pt') for row in manifest['files'])
    before = backup.digest(staging / archives[0]['path'])
    with patch.object(backup, 'write_archive', side_effect=AssertionError('Existing validated archives must be reused')):
        prefix2, manifest2 = backup.prepare(plan, staging)
    assert prefix2 == prefix and manifest2 == manifest
    assert backup.digest(staging / archives[0]['path']) == before


def test_source_hash_mismatch_and_incomplete_collection_rejected(pair):
    manifest = json.loads((pair[0] / 'manifest.json').read_text())
    source = pair[0] / manifest['episodes'][0]['frames']
    with source.open('r+b') as stream:
        stream.seek(-1, 2)
        stream.write(b'x')
    with pytest.raises(ValueError, match='checksum mismatch'):
        inspect(pair)
    manifest['status'] = 'collecting'
    write_json(pair[0] / 'manifest.json', manifest)
    with pytest.raises(ValueError, match='complete diverse20'):
        inspect(pair)


def test_symlink_and_unsafe_episode_paths_rejected(pair):
    path = pair[0] / 'manifest.json'
    manifest = json.loads(path.read_text())
    first = manifest['episodes'][0]
    source = pair[0] / first['frames']
    original = source.with_suffix('.original')
    source.rename(original)
    source.symlink_to(original)
    with pytest.raises(ValueError, match='Symlinked'):
        inspect(pair)
    source.unlink()
    original.rename(source)
    first['frames'] = '../outside.npy'
    write_json(path, manifest)
    write_json(source.parent / 'episode.json', first)
    with pytest.raises(ValueError, match='exact NPY paths'):
        inspect(pair)


def test_npy_header_is_bounded_and_rejects_wrong_contract(tmp_path):
    path = tmp_path / 'states.npy'
    npy(path, 'states')
    assert backup.check_npy(path, 'states', 1) == 2
    with pytest.raises(ValueError, match='shape/dtype'):
        backup.check_npy(path, 'frames', 1)
    path.write_bytes(b'\x93NUMPY\x02\x00' + struct.pack('<I', 65537))
    with pytest.raises(ValueError, match='bounded limit'):
        backup.check_npy(path, 'states', 1)


def test_changed_source_is_not_archived_from_stale_plan(pair, tmp_path):
    plan = inspect(pair)
    source = plan['splits']['train']['episodes'][0]['files'][1]['_source']
    with source.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='changed before archive'):
        backup.prepare(plan, tmp_path / 'staging')


def test_upload_is_private_resumable_and_manifest_is_last(pair, tmp_path):
    prefix, manifest = backup.prepare(inspect(pair), tmp_path / 'staging')
    api = Bucket(private=False)
    with pytest.raises(ValueError, match='not private'):
        backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, tmp_path / 'staging')
    assert not api.writes
    api.private = True
    first = manifest['files'][0]
    existing = prefix + '/' + first['path']
    api.files[existing] = (tmp_path / 'staging' / first['path']).read_bytes()
    result = backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, tmp_path / 'staging')
    assert result['resumed_files'] == 1
    assert existing not in api.writes
    assert api.writes[-1] == prefix + '/backup-manifest.json'
    assert len(api.writes) == len(manifest['files'])
    assert backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, tmp_path / 'staging')['status'] == 'already_complete_sizes_verified'
    assert len(api.writes) == len(manifest['files'])
    archive = next(row for row in manifest['files'] if row['path'].endswith('.tar.gz'))
    restored = tmp_path / 'downloaded.tar.gz'
    restored.write_bytes(api.files[prefix + '/' + archive['path']])
    assert backup.verify_episode_archive(restored, archive)['restored_file_checksums_verified'] == 5


def test_conflicting_objects_budget_and_upload_failure_never_publish_marker(pair, tmp_path):
    staging = tmp_path / 'staging'
    prefix, manifest = backup.prepare(inspect(pair), staging)
    api = Bucket()
    first = manifest['files'][0]
    api.files[prefix + '/' + first['path']] = b'conflicting size'
    with pytest.raises(ValueError, match='conflicting object size'):
        backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging)
    assert not api.writes
    api.files.clear()
    with pytest.raises(ValueError, match='allowance estimate'):
        backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging, max_private_bytes=10)
    assert not api.writes
    original = api.batch_bucket_files
    def fail_after_two(**kwargs):
        if len(api.writes) >= 2:
            raise RuntimeError('interrupted network')
        original(**kwargs)
    with patch.object(api, 'batch_bucket_files', fail_after_two):
        with pytest.raises(RuntimeError):
            backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging, batch_size=2)
    assert prefix + '/backup-manifest.json' not in api.files
    result = backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging)
    assert result['resumed_files'] == 2
    assert api.writes[-1] == prefix + '/backup-manifest.json'


def test_nas_requires_real_mount_and_publishes_immutable_verified_version(pair, tmp_path):
    with pytest.raises(ValueError, match='mounted volume'):
        backup.mounted_nas(tmp_path)
    prefix, manifest = backup.prepare(inspect(pair), tmp_path / 'staging')
    nas = tmp_path / 'nas'
    nas.mkdir()
    with patch.object(backup, 'mounted_nas', lambda path: Path(path).resolve(strict=True)):
        result = backup.publish_nas(tmp_path / 'staging', nas, prefix, manifest)
        destination = Path(result['path'])
        assert destination == nas / prefix
        assert result['status'] == 'complete_checksums_verified'
        assert backup.digest(destination / 'backup-manifest.json') == prefix.rsplit('/', 1)[1]
        assert backup.publish_nas(tmp_path / 'staging', nas, prefix, manifest)['status'] == 'already_verified'
        first = manifest['files'][0]
        (destination / first['path']).write_bytes(b'corrupt')
        with pytest.raises(ValueError, match='checksum differs'):
            backup.publish_nas(tmp_path / 'staging', nas, prefix, manifest)


def test_failed_expert_and_corrective_outcomes_are_preserved_and_reported(pair, tmp_path):
    root = pair[0]
    manifest = json.loads((root / 'manifest.json').read_text())
    for row, mode in zip(manifest['episodes'][:2], ('expert', 'corrective')):
        row.update(collection_mode=mode, outcome={'success': False, 'collision': False, 'out_of_bounds': False},
                   teacher_brake_samples=1)
        write_json(root / row['frames'].split('/')[0] / 'episode.json', row)
    manifest['failed_episodes'] = 2
    write_json(root / 'manifest.json', manifest)
    plan = inspect(pair)
    summary = plan['identity']['train']
    assert summary['episodes'] == 20 and summary['outcomes']['success'] == 18
    assert summary['outcomes']['failed_expert'] == summary['outcomes']['failed_corrective'] == 1
    staging = tmp_path / 'staging'
    _, result = backup.prepare(plan, staging)
    assert result['episode_archives'] == 40
    assert 'All original episodes' in (staging / 'README.md').read_text()
    assert 'Failed expert' in (staging / 'README.md').read_text()
    assert json.loads((staging / 'train/manifest.json').read_text()) == manifest


def test_validation_and_preparation_work_without_any_site_packages(pair, tmp_path):
    program = '''import importlib.util, pathlib, sys
spec = importlib.util.spec_from_file_location('backup', sys.argv[1])
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)
plan = backup.inspect_datasets(sys.argv[2], sys.argv[3], expected_counts={'train':20,'validation':20})
backup.prepare(plan, pathlib.Path(sys.argv[4]))
assert not {'numpy', 'torch', 'huggingface_hub'}.intersection(sys.modules)
'''
    subprocess.run([sys.executable, '-S', '-c', program, str(Path(backup.__file__).resolve()),
                    str(pair[0]), str(pair[1]), str(tmp_path / 'stdlib-staging')],
                   check=True, capture_output=True, text=True)
