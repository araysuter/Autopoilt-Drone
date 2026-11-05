"""New-schema backups preserve command/context data and publish markers last."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('backup_dagger', Path(__file__).parents[1]/'scripts/backup-dagger-dataset.py')
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(backup.base.encoded(value))


def make_source(root, split, *, actor=b'actor-one', mode='student', parent=None, quality_accepted=True, success=False):
    root.mkdir()
    checkpoint = root.parent/('actor-'+backup.base.hashlib.sha256(actor).hexdigest()[:8]+'.pt')
    checkpoint.write_bytes(actor)
    teacher_contract = 'canonical-recovery-test-v1'
    source_hashes = {key: chr(97+i)*64 for i, key in enumerate(('recovery_teacher.py', 'planner_sim.py', 'scenes.py', 'scene_suite.py', 'outdoor_env.py'))}
    quality = {'schema': 'recovery-teacher-quality-v1', 'status': 'complete', 'gate': {'accepted': quality_accepted},
               'teacher_settings': {'clearance': .35},
               'teacher_contract': teacher_contract, 'teacher_source_sha256': source_hashes['recovery_teacher.py'],
               'simulator_source_hashes': {key: value for key, value in source_hashes.items() if key != 'recovery_teacher.py'}}
    write_json(root/'teacher-quality.json', quality)
    seed = 800001 if split == 'train' else 900001
    identity = root.name+'-episode'
    item = {'episode_id': identity, 'seed': seed, 'family': 'orchard_rows', 'scene_perturbation': None,
            'mode': mode, 'reason': 'explicit fixture selection'}
    if parent is not None:
        original = json.loads((parent/'manifest.json').read_text())['episodes'][0]
        item['recovery_parent'] = {'manifest_path': str(parent/'manifest.json'),
            'manifest_sha256': backup.base.digest(parent/'manifest.json'), 'episode_id': original['episode_id'],
            'episode_json_sha256': backup.base.digest(parent/original['episode_id']/'episode.json'),
            'teacher_start_row': 1, 'selection_kind': 'failure', 'selection_evidence': {
                'selected_takeover_row': 1, 'selected_teacher_valid': True,
                'source_expert_valid_sha256': original['hashes']['expert_valid'], 'event_row': 2}}
    plan = {'version': 'planner-dagger-flight-plan-v1', 'episodes': [item]}
    config = {'version': 'planner-dagger-collection-v1', 'flight_plan': plan, 'split': split, 'suite': 'diverse20-v1',
              'parent_checkpoint': str(checkpoint), 'parent_checkpoint_sha256': backup.base.digest(checkpoint),
              'teacher_contract': teacher_contract, 'source_hashes': source_hashes,
              'teacher_settings': {'clearance': .35}, 'command_semantics': backup.COMMAND_SEMANTICS,
              'endpoint_policy': backup.ENDPOINT_POLICY,
              'teacher_quality_report_path': str(root/'teacher-quality.json'),
              'teacher_quality_report_sha256': backup.base.digest(root/'teacher-quality.json'),
              'actor_settings': {'device': 'mps', 'mps_fallback': False}, 'reserved_scene_seeds': [700000],
              'max_steps': 32, 'control_noise_mps_std': 0.}
    config['config_hash'] = backup.base.canonical_hash(config)
    n, allocated = 3, 4
    arrays = {key: np.zeros((allocated, *tail), dtype=dtype) for key, (dtype, tail) in backup.ARRAY_SPECS.items()}
    for row in range(n):
        arrays['frames'][row] = row+1
        arrays['states'][row, 0] = 10-row*.1
        arrays['timestamps'][row] = row/10
        arrays['targets'][row, :, 0] = .2
        arrays['behavior_waypoints'][row] = arrays['targets'][row]
        arrays['expert_valid'][row] = row != n-1
        arrays['expert_status'][row] = int(row == n-1)
        arrays['endpoint_masks'][row] = arrays['expert_valid'][row] and (mode != 'expert_recovery' or row >= 1)
        arrays['behavior_actor'][row] = int(mode == 'expert' or (mode == 'expert_recovery' and row >= 1))
        arrays['previous_action_available'][row] = row > 0
        count = 8 if row < n-1 else 3
        arrays['action_counts'][row] = count
        arrays['tracker_commands'][row, :count] = .01
        arrays['executed_commands'][row, :count] = .01
        starts = row/10+np.arange(count)/80
        arrays['action_start_timestamps'][row, :count] = starts
        arrays['action_end_timestamps'][row, :count] = starts+1/80
    arrays['action_end_timestamps'][n-1, 2] = arrays['action_start_timestamps'][n-1, 2]+1/240
    excluded_failure_rows = int(arrays['endpoint_masks'].sum()) if mode == 'expert_recovery' and not success else 0
    if mode == 'expert_recovery' and not success:
        arrays['endpoint_masks'][:] = False
    episode = {'episode_id': identity, 'seed': seed, 'family': 'orchard_rows', 'scene_perturbation': None,
               'scene_id': f'orchard_rows:{seed}', 'scene_group_id': f'orchard_rows:{seed}', 'mode': mode,
               'teacher_start_row': 1 if mode == 'expert_recovery' else None,
               'n': n, 'allocated_rows': allocated, 'included_count': int(arrays['endpoint_masks'].sum()),
               'expert_status_legend': {'0': 'safe_canonical', '1': 'unsafe_origin'},
               'expert_status_validity': {'0': True, '1': False},
               'expert_status_counts': {'safe_canonical': 2, 'unsafe_origin': 1},
               'behavior_actor_legend': {'0': 'student', '1': 'teacher'},
               'outcome': {'success': success, 'simulation_time': float(arrays['action_end_timestamps'][n-1, 2])},
               'stall_rows': [], 'flight_plan_item': item, 'collection_config_hash': config['config_hash'], 'hashes': {}}
    if parent is not None:
        episode['excluded_teacher_failure_rows'] = excluded_failure_rows
        episode['endpoint_exclusion_reason'] = 'failed_expert_recovery_pending_review' if not success else None
        episode['recovery_parent'] = {**item['recovery_parent'], 'replay_verified': True,
            'max_state_abs_error': 0., 'max_frame_abs_error': 0, 'max_timestamp_abs_error': 0.,
            'max_tracker_command_abs_error': 0., 'max_executed_command_abs_error': 0., 'max_command_timestamp_abs_error': 0.}
    directory = root/identity
    directory.mkdir()
    for key, values in arrays.items():
        path = directory/(key+'.npy')
        np.save(path, values, allow_pickle=False)
        episode[key] = str(path.relative_to(root))
        episode['hashes'][key] = backup.base.digest(path)
    write_json(directory/'episode.json', episode)
    manifest = {'schema_version': backup.SCHEMA, 'observation_contract': backup.OBSERVATION_CONTRACT,
                'command_semantics': backup.COMMAND_SEMANTICS,
                'endpoint_policy': backup.ENDPOINT_POLICY,
                'command_contract': backup.COMMAND_CONTRACT, 'suite': 'diverse20-v1', 'split': split,
                'status': 'complete', 'parent_checkpoint_sha256': config['parent_checkpoint_sha256'],
                'teacher_contract': teacher_contract, 'source_hashes': source_hashes,
                'teacher_quality_report': 'teacher-quality.json', 'teacher_quality_report_path': config['teacher_quality_report_path'],
                'teacher_quality_report_sha256': config['teacher_quality_report_sha256'],
                'collection': config, 'collection_config_hash': config['config_hash'],
                'requested_episodes': 1, 'n': n, 'included_count': episode['included_count'], 'episodes': [episode]}
    write_json(root/'collection.json', config)
    write_json(root/'flight-plan.json', plan)
    write_json(root/'manifest.json', manifest)
    return root


@pytest.fixture
def pair(tmp_path):
    return make_source(tmp_path/'train', 'train'), make_source(tmp_path/'validation', 'validation', mode='expert')


def change_array(root, key, mutate):
    path = root/'manifest.json'
    manifest = json.loads(path.read_text())
    episode = manifest['episodes'][0]
    values = np.load(root/episode[key], allow_pickle=False)
    mutate(values)
    np.save(root/episode[key], values, allow_pickle=False)
    episode['hashes'][key] = backup.base.digest(root/episode[key])
    write_json(root/episode['episode_id']/'episode.json', episode)
    write_json(path, manifest)


class Bucket:
    def __init__(self, private=True):
        self.private, self.files, self.writes = private, {}, []
    def bucket_info(self, **kwargs):
        return SimpleNamespace(private=self.private)
    def list_bucket_tree(self, *, bucket_id, recursive=True, prefix=''):
        return iter(SimpleNamespace(path=name, size=len(value)) for name, value in self.files.items() if name.startswith(prefix))
    def batch_bucket_files(self, *, bucket_id, add):
        for source, name in add:
            assert name not in self.files
            self.files[name] = Path(source).read_bytes()
            self.writes.append(name)
    def download_bucket_files(self, *, bucket_id, files, raise_on_missing_files=True):
        for name, path in files:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.files[name])


def test_all_fifteen_arrays_allocated_rows_failures_and_metadata_archived(pair, tmp_path):
    plan = backup.inspect_datasets(*pair)
    assert plan['source_files'] == 40
    assert plan['episodes'] == 2
    assert all(value['summary']['failed_episodes'] == 1 for value in plan['splits'].values())
    (pair[0]/'.env').write_text('never select unrelated files')
    prefix, manifest = backup.prepare(plan, tmp_path/'stage')
    assert prefix == 'datasets/planner-dagger-v1/'+backup.base.digest(tmp_path/'stage'/'backup-manifest.json')
    archives = [row for row in manifest['files'] if row['path'].endswith('.tar.gz')]
    assert len(archives) == 2 and len(archives[0]['source_files']) == 16
    assert backup.base.verify_episode_archive(tmp_path/'stage'/archives[0]['path'], archives[0])['restored_file_checksums_verified'] == 16
    assert not any('.env' in row['path'] for row in manifest['files'])
    assert backup.prepare(plan, tmp_path/'stage') == (prefix, manifest)


@pytest.mark.parametrize(('key', 'mutate', 'message'), [
    ('action_start_timestamps', lambda a: a.__setitem__((1, 0), 0.), 'Commands must begin'),
    ('action_end_timestamps', lambda a: a.__setitem__((0, 0), .01), 'physics ticks'),
    ('action_counts', lambda a: a.__setitem__(0, 7), 'terminal planner interval'),
    ('previous_action_available', lambda a: a.__setitem__(0, True), 'not causal'),
    ('endpoint_masks', lambda a: a.__setitem__(2, True), 'Endpoint masks'),
    ('executed_commands', lambda a: a.__setitem__((0, 0, 0), .66), 'clip contract'),
    ('tracker_commands', lambda a: a.__setitem__((2, 7, 0), .01), 'Unused action slots'),
    ('states', lambda a: a.__setitem__((0, 1), np.nan), 'Nonfinite'),
    ('frames', lambda a: a.__setitem__((3, 0, 0, 0), 1), 'Unused allocated rows'),
])
def test_rehashed_corrupt_causal_masks_or_numeric_contracts_rejected(pair, key, mutate, message):
    change_array(pair[0], key, mutate)
    with pytest.raises((ValueError, AssertionError), match=message):
        backup.inspect_datasets(*pair)


def test_source_sha_mismatch_incomplete_and_quality_gate_rejected(pair):
    path = pair[0]/'manifest.json'
    manifest = json.loads(path.read_text())
    source = pair[0]/manifest['episodes'][0]['frames']
    with source.open('r+b') as stream:
        stream.seek(-1, 2)
        stream.write(b'X')
    with pytest.raises(ValueError, match='checksum mismatch'):
        backup.inspect_datasets(*pair)
    manifest['status'] = 'collecting'
    write_json(path, manifest)
    with pytest.raises(ValueError, match='Only completed'):
        backup.inspect_datasets(*pair)
    manifest['status'] = 'complete'
    manifest['teacher_quality_report_sha256'] = '0'*64
    manifest['collection']['teacher_quality_report_sha256'] = '0'*64
    manifest['collection'].pop('config_hash')
    manifest['collection']['config_hash'] = backup.base.canonical_hash(manifest['collection'])
    manifest['collection_config_hash'] = manifest['collection']['config_hash']
    write_json(path, manifest)
    with pytest.raises(ValueError, match='checksum mismatch'):
        backup.inspect_datasets(*pair)


def test_multiple_behavioral_actors_allowed_and_recovery_parent_required(tmp_path):
    parent = make_source(tmp_path/'student', 'train')
    other_actor = make_source(tmp_path/'other-actor', 'train', actor=b'actor-two')
    recovery = make_source(tmp_path/'recovery', 'train', mode='expert_recovery', parent=parent)
    validation = make_source(tmp_path/'val', 'validation', mode='expert')
    with pytest.raises(ValueError, match='full failed/stalled student parent'):
        backup.inspect_datasets([recovery], validation)
    plan = backup.inspect_datasets([parent, other_actor, recovery], validation)
    assert plan['episodes'] == 4
    recovered = [s for s in plan['splits'].values() if s['root'] == recovery][0]
    assert recovered['summary']['context_only_rows'] == 1
    _, manifest = backup.prepare(plan, tmp_path/'stage')
    assert len([r for r in manifest['files'] if r['path'].endswith('.tar.gz')]) == 4
    change_array(recovery, 'executed_commands', lambda a: a.__setitem__((0, 0, 0), .02))
    with pytest.raises(ValueError, match='Recovery prefix differs'):
        backup.inspect_datasets([parent, other_actor, recovery], validation)


def test_upload_restores_all_payloads_before_marker_and_is_private_immutable(pair, tmp_path):
    staging = tmp_path/'stage'
    prefix, manifest = backup.prepare(backup.inspect_datasets(*pair), staging)
    api = Bucket(private=False)
    with pytest.raises(ValueError, match='not private'):
        backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging)
    assert not api.writes
    api.private = True
    result = backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging)
    assert result['restored_payloads_verified'] == len(manifest['files'])
    assert api.writes[-1] == prefix+'/backup-manifest.json'
    writes = list(api.writes)
    backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging)
    assert api.writes == writes


def test_same_size_corruption_and_budget_never_publish_completion(pair, tmp_path):
    staging = tmp_path/'stage'
    prefix, manifest = backup.prepare(backup.inspect_datasets(*pair), staging)
    api = Bucket()
    with pytest.raises(ValueError, match='allowance'):
        backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging, max_private_bytes=1)
    assert not api.writes
    original = api.download_bucket_files
    def corrupt(**kwargs):
        original(**kwargs)
        path = Path(kwargs['files'][0][1])
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1])+data[1:])
    with patch.object(api, 'download_bucket_files', corrupt):
        with pytest.raises(ValueError, match='SHA256 differs'):
            backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging)
    assert prefix+'/backup-manifest.json' not in api.files
    result = backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, staging)
    assert result['restored_payloads_verified'] == len(manifest['files'])
    assert api.writes[-1] == prefix+'/backup-manifest.json'


def test_real_mount_requirement_and_immutable_nas_copy(pair, tmp_path):
    with pytest.raises(ValueError, match='mounted volume'):
        backup.base.mounted_nas(tmp_path)
    stage = tmp_path/'stage'
    prefix, manifest = backup.prepare(backup.inspect_datasets(*pair), stage)
    nas = tmp_path/'nas'
    nas.mkdir()
    with patch.object(backup.base, 'mounted_nas', lambda value: Path(value).resolve(strict=True)):
        result = backup.base.publish_nas(stage, nas, prefix, manifest)
        assert result['status'] == 'complete_checksums_verified'
        assert backup.base.publish_nas(stage, nas, prefix, manifest)['status'] == 'already_verified'
        target = nas/prefix/manifest['files'][0]['path']
        target.write_bytes(b'corrupted')
        with pytest.raises(ValueError, match='checksum differs'):
            backup.base.publish_nas(stage, nas, prefix, manifest)


def test_round_budget_never_writes_completion(pair, tmp_path):
    stage = tmp_path/'stage'
    with pytest.raises(ValueError, match='budget'):
        backup.prepare(backup.inspect_datasets(*pair), stage, max_round_bytes=100)
    assert not (stage/'backup-manifest.json').exists()


def test_backup_contract_matches_collector_constants():
    from drone_nav import dagger_data
    assert backup.SCHEMA == dagger_data.SCHEMA
    assert backup.COMMAND_CONTRACT == dagger_data.COMMAND_CONTRACT
    assert backup.COMMAND_SEMANTICS == dagger_data.COMMAND_SEMANTICS
    assert backup.ENDPOINT_POLICY == dagger_data.ENDPOINT_POLICY
    assert {key: (np.dtype(dtype), tail) for key, (dtype, tail) in backup.ARRAY_SPECS.items()} == {
        key: (np.dtype(dtype), tail) for key, (dtype, tail) in dagger_data.ARRAY_SPECS.items()}


def test_rejected_teacher_gate_and_changed_recovery_actor_cannot_archive(tmp_path):
    bad = make_source(tmp_path/'bad-gate', 'train', quality_accepted=False)
    val = make_source(tmp_path/'val', 'validation', mode='expert')
    with pytest.raises(ValueError, match='quality gate was not accepted'):
        backup.inspect_datasets(bad, val)
    parent = make_source(tmp_path/'student', 'train')
    recovery = make_source(tmp_path/'wrong-actor', 'train', mode='expert_recovery', parent=parent, actor=b'wrong-actor')
    with pytest.raises(ValueError, match='checkpoint differs'):
        backup.inspect_datasets([parent, recovery], val)


def test_plan_staleness_and_rehashed_npy_trailing_bytes_rejected(pair, tmp_path):
    plan = backup.inspect_datasets(*pair)
    row = next(iter(plan['splits'].values()))['episodes'][0]['files'][0]
    with row['_source'].open('ab') as stream:
        stream.write(b'changed-after-validation')
    with pytest.raises(ValueError, match='changed before archive'):
        backup.prepare(plan, tmp_path/'stage')
    path = pair[0]/'manifest.json'
    manifest = json.loads(path.read_text())
    ep = manifest['episodes'][0]
    ep['hashes']['frames'] = backup.base.digest(pair[0]/ep['frames'])
    write_json(pair[0]/ep['episode_id']/'episode.json', ep)
    write_json(path, manifest)
    with pytest.raises(ValueError, match='trailing payload'):
        backup.inspect_datasets(*pair)

