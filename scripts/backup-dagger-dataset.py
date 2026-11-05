#!/usr/bin/env python3
"""Validate and explicitly archive the new DAgger command/context contract.

Default is read-only validation. Preparation runs on the data-owning Studio and
streams every allocated source byte into lossless episode archives. Publication
requires explicit flags, a completed dataset, a real NAS mount/private bucket,
and a content-addressed completion manifest published last.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
import shutil
import tempfile

_spec = importlib.util.spec_from_file_location('_dataset_backup_primitives', Path(__file__).with_name('backup-dataset-hf.py'))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

SCHEMA = 'planner-dagger-dataset-v1'
ARCHIVE_SUITE = 'planner-dagger-v1'
OBSERVATION_CONTRACT = 'mobilenetv3large224-state13-world-waypoints3-v1'
COMMAND_CONTRACT = 'world-velocity-yaw-80hz-v1'
ENDPOINT_POLICY = 'valid-currentpose-labels-with-failed-recovery-quarantine-v1'
COMMAND_SEMANTICS = {
    'axes': ['world_vx', 'world_vy', 'world_vz', 'yaw_rate'],
    'units': ['m/s', 'm/s', 'm/s', 'rad/s'], 'hz': 80,
    'tracker_commands': 'scene_blind_tracker_velocity_yaw_setpoints_before_control_noise',
    'executed_commands': 'post_noise_clipped_velocity_yaw_setpoints_passed_to_PlannerEnv.step',
    'physical_meaning': 'requested_setpoints_not_measured_velocity_or_motor_power',
    'measured_velocity': 'states_columns_3_to_5_world_mps',
    'observation_alignment': 'row_i_commands_are_after_observation_i_inputs_use_interval_i_minus_1_only',
    'first_observation_previous_action': 'all_zero_with_availability_false',
}
DEFAULT_BUCKET = base.DEFAULT_BUCKET
MAX_ROUND_BYTES = 100_000_000_000
ARRAY_SPECS = {
    'frames': ('uint8', (224, 224, 3)), 'states': ('float32', (13,)),
    'targets': ('float32', (3, 3)), 'timestamps': ('float64', ()),
    'behavior_waypoints': ('float32', (3, 3)), 'behavior_actor': ('uint8', ()),
    'expert_valid': ('bool', ()), 'expert_status': ('uint8', ()),
    'endpoint_masks': ('bool', ()), 'tracker_commands': ('float32', (8, 4)),
    'executed_commands': ('float32', (8, 4)),
    'action_start_timestamps': ('float64', (8,)), 'action_end_timestamps': ('float64', (8,)),
    'action_counts': ('uint8', ()), 'previous_action_available': ('bool', ()),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(value, name):
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value), 'Invalid SHA256: '+name)
    return value


def metadata_record(root, name):
    return base.source_record(root, name)


def public(row):
    return {key: value for key, value in row.items() if not key.startswith('_')}


def check_hash_fields(value, path='metadata'):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.endswith('_sha256') and item is not None:
                sha256(item, path+'.'+key)
            check_hash_fields(item, path+'.'+key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            check_hash_fields(item, path+f'[{index}]')


def validate_arrays(root, episode):
    import numpy as np
    n, allocated = episode.get('n'), episode.get('allocated_rows')
    require(type(n) is int and type(allocated) is int and 1 <= n <= allocated, 'Invalid observed/allocation row counts')
    identity = episode.get('episode_id')
    require(isinstance(identity, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,180}', identity), 'Invalid unique episode ID')
    require(set(episode.get('hashes', {})) == set(ARRAY_SPECS), 'DAgger hashes must cover exactly the new array contract')
    arrays, records = {}, []
    for key, (dtype, tail) in ARRAY_SPECS.items():
        name = identity+'/'+key+'.npy'
        require(episode.get(key) == name, 'DAgger array must use exact episode-relative NPY paths')
        row = base.source_record(root, name, sha256(episode['hashes'][key], key))
        values = np.load(row['_source'], mmap_mode='r', allow_pickle=False)
        require(values.dtype == np.dtype(dtype) and values.shape == (allocated, *tail), 'Invalid DAgger shape/dtype: '+key)
        require(values.flags.c_contiguous and values.offset+values.nbytes == row['bytes'], 'Invalid NPY layout or trailing payload: '+key)
        if key != 'frames':
            require(bool(np.isfinite(values).all()), 'Nonfinite DAgger values: '+key)
        require(not bool(np.any(values[n:])), 'Unused allocated rows must be zero: '+key)
        arrays[key] = values[:n]
        records.append(row)
    np.testing.assert_allclose(arrays['timestamps'], np.arange(n)/10., atol=1e-9, rtol=0,
                               err_msg='DAgger observations must retain original 10 Hz chronology')
    for key in ('targets', 'behavior_waypoints'):
        require(not bool((np.abs(arrays[key]) > np.array([2., 2., .5])+1e-6).any()), 'Waypoint contract range exceeded: '+key)
    actor = arrays['behavior_actor']
    require(bool(np.isin(actor, [0, 1]).all()), 'Unknown behavior actor code')
    mode = episode.get('mode')
    require(mode in ('student', 'expert', 'expert_recovery'), 'Unknown DAgger episode mode')
    start = episode.get('teacher_start_row')
    if mode == 'expert_recovery':
        require(type(start) is int and 1 <= start < n, 'Recovery teacher suffix must follow a nonempty student prefix')
        require(not bool(actor[:start].any()) and bool((actor[start:] == 1).all()), 'Recovery actor prefix/suffix differs')
    else:
        require(start is None, 'Only recovery episodes have a teacher suffix boundary')
        require(bool((actor == (1 if mode == 'expert' else 0)).all()), 'Behavior actor differs from episode mode')
    teacher = actor == 1
    require(np.array_equal(arrays['behavior_waypoints'][teacher], arrays['targets'][teacher]), 'Teacher behavior differs from stored teacher waypoints')
    legend, validity = episode.get('expert_status_legend', {}), episode.get('expert_status_validity', {})
    require(bool(legend) and set(legend) == set(validity) and all(type(v) is bool for v in validity.values())
            and all(isinstance(k, str) and k.isdigit() and 0 <= int(k) <= 255 and isinstance(v, str) and v for k, v in legend.items()), 'Invalid expert status legend/validity')
    codes = arrays['expert_status']
    require(all(str(int(code)) in legend for code in np.unique(codes)), 'Unknown expert status code')
    expected_valid = np.array([validity[str(int(code))] for code in codes], dtype=bool)
    require(np.array_equal(arrays['expert_valid'], expected_valid), 'Expert status validity differs from bool sidecar')
    statuses = Counter(legend[str(int(code))] for code in codes)
    require(dict(statuses) == episode.get('expert_status_counts'), 'Expert status counts differ')
    expected_endpoint = expected_valid.copy()
    excluded_failure_rows = 0
    if mode == 'expert_recovery':
        expected_endpoint[:start] = False
        if not episode.get('outcome', {}).get('success', False):
            excluded_failure_rows = int(expected_endpoint.sum())
            expected_endpoint[:] = False
        require(episode.get('excluded_teacher_failure_rows') == excluded_failure_rows, 'Failed recovery excluded suffix count differs')
        reason = 'failed_expert_recovery_pending_review' if not episode.get('outcome', {}).get('success', False) else None
        require(episode.get('endpoint_exclusion_reason') == reason, 'Failed recovery endpoint exclusion reason differs')
    require(np.array_equal(arrays['endpoint_masks'], expected_endpoint), 'Endpoint masks differ from valid teacher suffix/context policy')
    require(episode.get('included_count') == int(expected_endpoint.sum()), 'Episode endpoint target count differs')
    require(episode.get('behavior_actor_legend') == {'0': 'student', '1': 'teacher'}, 'Behavior actor legend differs')
    counts = arrays['action_counts']
    require(bool((counts[:-1] == 8).all()) and 1 <= int(counts[-1]) <= 8, 'Only the terminal planner interval may contain fewer than eight commands')
    expected_previous = np.r_[False, np.ones(n-1, dtype=bool)]
    require(np.array_equal(arrays['previous_action_available'], expected_previous), 'Previous-action availability is not causal')
    slots = np.arange(8)[None, :] < counts[:, None]
    starts, ends = arrays['action_start_timestamps'], arrays['action_end_timestamps']
    nominal_starts = arrays['timestamps'][:, None] + np.arange(8)[None, :]/80.
    np.testing.assert_allclose(starts[slots], nominal_starts[slots], atol=2e-9, rtol=0,
                               err_msg='Commands must begin after their own observation at 80 Hz')
    ticks = (ends-starts)[slots]*240.
    require(bool((np.abs(ticks-np.rint(ticks)) < 1e-6).all()), 'Command durations must use whole 240 Hz physics ticks')
    require(bool((np.abs(ticks[:-1]-3.) < 1e-6).all()) and 0 < ticks[-1] <= 3.+1e-6,
            'Only final terminal command may end before three physics ticks')
    for key in ('tracker_commands', 'executed_commands', 'action_start_timestamps', 'action_end_timestamps'):
        require(not bool(np.any(arrays[key][~slots])), 'Unused action slots must remain zero: '+key)
    require(not bool((np.abs(arrays['executed_commands'][slots]) > np.array([.65, .65, .5, 1.])+1e-6).any()), 'Executed command exceeds environment clip contract')
    if 'simulation_time' in episode.get('outcome', {}):
        require(abs(float(ends[-1, int(counts[-1])-1])-episode['outcome']['simulation_time']) < 2e-9, 'Recorded actions do not reach the terminal simulation timestamp')
    best = np.minimum.accumulate(np.linalg.norm(arrays['states'][:, :3], axis=1))
    require(episode.get('stall_rows') == [i for i in range(20, n) if best[i-20]-best[i] < .05], 'Recorded stall diagnostics differ from observations')
    return arrays, records, {'rows': n, 'endpoint_targets': int(expected_endpoint.sum()),
                             'context_only_rows': int(start or 0), 'invalid_targets': int((~expected_valid).sum()),
                             'excluded_teacher_failure_rows': excluded_failure_rows,
                             'commands': int(counts.sum()), 'status_counts': dict(statuses)}


def validate_recovery(root, episode, arrays, cache, source_manifest):
    import numpy as np
    if episode['mode'] != 'expert_recovery':
        require(episode.get('recovery_parent') is None, 'Nonrecovery episode cannot declare a recovery parent')
        return
    parent = episode.get('recovery_parent', {})
    require(parent.get('replay_verified') is True and parent.get('teacher_start_row') == episode['teacher_start_row'], 'Recovery replay/boundary provenance missing')
    path = Path(parent.get('manifest_path', '')).expanduser()
    require(path.is_absolute() and path.name == 'manifest.json' and path.is_file() and not path.is_symlink(), 'Recovery requires an existing immutable parent manifest')
    expected = sha256(parent.get('manifest_sha256'), 'recovery parent manifest')
    key = str(path), expected
    if key not in cache:
        require(base.digest(path) == expected, 'Recovery parent manifest hash differs')
        cache[key] = json.loads(path.read_text())
    manifest = cache[key]
    require(manifest.get('schema_version') == SCHEMA and manifest.get('split') == 'train' and manifest.get('status') == 'complete', 'Recovery parent must be completed DAgger train data')
    require(manifest.get('parent_checkpoint_sha256') == source_manifest['parent_checkpoint_sha256'], 'Recovery behavioral checkpoint differs from its student parent')
    require(manifest.get('teacher_contract') == source_manifest['teacher_contract'], 'Recovery teacher differs from its student parent')
    require(manifest.get('teacher_quality_report_sha256') == source_manifest['teacher_quality_report_sha256']
            and manifest.get('source_hashes', {}).get('recovery_teacher.py') == source_manifest['source_hashes']['recovery_teacher.py'], 'Recovery accepted teacher identity differs from parent')
    matches = [e for e in manifest['episodes'] if e['episode_id'] == parent.get('episode_id')]
    require(len(matches) == 1 and matches[0]['mode'] == 'student', 'Recovery parent must identify one pure student episode')
    original = matches[0]
    require(original['scene_group_id'] == episode['scene_group_id'] and original['scene_id'] == episode['scene_id'], 'Recovery scene differs from its student parent')
    start = episode['teacher_start_row']
    require(start < original['n'], 'Recovery boundary exceeds parent observations')
    parent_json = base.safe_file(path.parent, original['episode_id']+'/episode.json')
    require(base.digest(parent_json) == sha256(parent.get('episode_json_sha256'), 'recovery parent episode'), 'Recovery parent episode hash differs')
    require(json.loads(parent_json.read_text()) == original, 'Parent episode JSON differs from parent manifest')
    for field, maximum in ((field, 0.) for field in ('max_state_abs_error', 'max_frame_abs_error', 'max_timestamp_abs_error',
                            'max_tracker_command_abs_error', 'max_executed_command_abs_error', 'max_command_timestamp_abs_error')):
        measured = parent.get(field)
        require(type(measured) in (int, float) and np.isfinite(measured) and 0 <= measured <= maximum, 'Recovery replay error threshold exceeded: '+field)
    observation_keys = ('frames', 'states', 'timestamps')
    behavior_keys = ('behavior_waypoints', 'behavior_actor', 'tracker_commands', 'executed_commands',
                     'action_start_timestamps', 'action_end_timestamps', 'action_counts', 'previous_action_available')
    parent_states = None
    for name in (*observation_keys, *behavior_keys):
        file_key = (str(path.parent/original[name]), original['hashes'][name])
        if file_key not in cache:
            cache[file_key] = base.source_record(path.parent, original[name], original['hashes'][name])
        before = np.load(cache[file_key]['_source'], mmap_mode='r', allow_pickle=False)[:original['n']]
        limit = start+1 if name in observation_keys else start
        if name == 'states':
            parent_states = before
        require(np.array_equal(arrays[name][:limit], before[:limit]), 'Recovery prefix differs from parent: '+name)
    distance = np.linalg.norm(parent_states[:, :3], axis=1)
    best = np.minimum.accumulate(distance)
    stalled = bool((best[:-20]-best[20:] < .05).any()) if len(best) > 20 else False
    selection = parent.get('selection_kind')
    require(selection in ('failure', 'stall'), 'Recovery selection kind missing')
    if selection == 'failure':
        require(not original.get('outcome', {}).get('success', False), 'Failure recovery points to successful parent')
    else:
        require(stalled and bool(original.get('stall_rows')), 'Stall recovery lacks measured stalled observations')
    valid_record = base.source_record(path.parent, original['expert_valid'], original['hashes']['expert_valid'])
    parent_valid = np.load(valid_record['_source'], mmap_mode='r', allow_pickle=False)[:original['n']]
    invalid = np.flatnonzero(~parent_valid)
    events = [original['n']-1]
    if len(invalid):
        events.append(int(invalid[0]))
    if original.get('stall_rows'):
        events.append(original['stall_rows'][0])
    event = min(events)
    require(bool(parent_valid[start]) and start < event, 'Recovery must begin at a teacher-valid observation before earliest unsafe/stall/terminal onset')
    evidence = parent.get('selection_evidence', {})
    require(evidence.get('selected_takeover_row') == start and evidence.get('selected_teacher_valid') is True
            and evidence.get('source_expert_valid_sha256') == original['hashes']['expert_valid']
            and evidence.get('event_row') == event, 'Recovery safe-prefix selection evidence differs')


def inspect_split(value, split, recovery_cache):
    root, path = base.manifest_location(value)
    manifest_record = metadata_record(root, 'manifest.json')
    manifest = json.loads(path.read_text())
    base.encoded(manifest)  # Reject nonfinite JSON provenance too.
    require(manifest.get('schema_version') == SCHEMA and manifest.get('status') == 'complete' and manifest.get('split') == split, 'Only completed new-schema DAgger splits may be archived')
    require(manifest.get('observation_contract') == OBSERVATION_CONTRACT and manifest.get('command_contract') == COMMAND_CONTRACT, 'Unknown DAgger observation/command contract')
    require(manifest.get('suite') == 'diverse20-v1', 'Unknown DAgger scene suite')
    require(isinstance(manifest.get('teacher_contract'), (dict, str)) and bool(manifest['teacher_contract']), 'Missing teacher contract')
    require(isinstance(manifest.get('source_hashes'), dict) and bool(manifest['source_hashes']), 'Missing source code hashes')
    for name, value in manifest['source_hashes'].items():
        sha256(value, 'source '+name)
    for name in ('recovery_teacher.py', 'planner_sim.py', 'scenes.py', 'scene_suite.py', 'outdoor_env.py'):
        sha256(manifest['source_hashes'].get(name), 'required source '+name)
    sha256(manifest.get('parent_checkpoint_sha256'), 'parent checkpoint')
    check_hash_fields(manifest)
    collection = manifest.get('collection', {})
    config_hash = base.canonical_hash({k: v for k, v in collection.items() if k != 'config_hash'})
    require(manifest.get('collection_config_hash') == config_hash and collection.get('config_hash') == config_hash, 'Collection config hash differs')
    require(collection.get('split') == split and collection.get('suite') == manifest['suite'], 'Collection split/suite differs')
    require(collection.get('command_semantics') == COMMAND_SEMANTICS and manifest.get('command_semantics') == COMMAND_SEMANTICS, 'Command setpoint semantics differ')
    require(collection.get('endpoint_policy') == ENDPOINT_POLICY and manifest.get('endpoint_policy') == ENDPOINT_POLICY, 'Failed-recovery quarantine endpoint policy differs')
    for key in ('parent_checkpoint_sha256', 'teacher_contract', 'source_hashes'):
        require(collection.get(key) == manifest[key], 'Collection provenance differs: '+key)
    actor = collection.get('actor_settings', {})
    require(actor.get('device') == 'mps' and actor.get('mps_fallback') is False and not actor.get('test_only', False), 'Only real MPS actor collections may be archived')
    quality_sha = sha256(manifest.get('teacher_quality_report_sha256'), 'accepted teacher quality report')
    for key in ('teacher_quality_report_sha256', 'teacher_quality_report_path'):
        require(collection.get(key) == manifest.get(key), 'Teacher quality report collection provenance differs')
    require(manifest.get('teacher_quality_report') == 'teacher-quality.json', 'Portable teacher quality report is required')
    quality_record = base.source_record(root, 'teacher-quality.json', quality_sha)
    quality = json.loads(quality_record['_source'].read_text())
    require((quality.get('schema_version') or quality.get('schema')) == 'recovery-teacher-quality-v1' and quality.get('status') == 'complete' and quality.get('gate', {}).get('accepted') is True, 'Teacher quality gate was not accepted')
    require(quality.get('teacher_contract') == manifest['teacher_contract'] and quality.get('teacher_source_sha256') == manifest['source_hashes'].get('recovery_teacher.py'), 'Accepted teacher quality identity differs')
    require(quality.get('teacher_settings') == collection.get('teacher_settings'), 'Accepted teacher settings differ from collection')
    simulator_hashes = quality.get('simulator_source_hashes', {})
    require(all(simulator_hashes.get(k) == manifest['source_hashes'].get(k) and k in simulator_hashes for k in ('planner_sim.py', 'scenes.py', 'scene_suite.py', 'outdoor_env.py')), 'Teacher quality simulator source hashes differ')
    prior_quality = None
    if quality.get('gate_profile') == 'bounded-safe-prefix-recovery-plus-unsafe-rejection-v1':
        gate = quality['gate']
        require(all(gate.get(k) == v for k, v in {'positive_required_cases': 51, 'positive_successful_cases': 51,
                    'negative_required_cases': 2, 'negative_passed_cases': 2}.items())
                and len(quality.get('cases', [])) == 51 and len(quality.get('negative_cases', [])) == 2, 'Bounded teacher gate positive/negative counts differ')
        prior = quality.get('prior_report', {})
        require(prior.get('gate_accepted') is False and prior.get('preserved_unchanged') is True, 'Rejected earlier teacher gate was not preserved')
        prior_path = Path(prior.get('path', ''))
        prior_quality = base.source_record(prior_path.parent, prior_path.name, sha256(prior.get('sha256'), 'prior rejected teacher quality report'))
        prior_quality['path'] = 'provenance/teacher-quality-prior-rejected-'+prior_quality['sha256'][:16]+'.json'
    checkpoint_path = Path(collection.get('parent_checkpoint', ''))
    checkpoint_key = ('checkpoint', str(checkpoint_path), manifest['parent_checkpoint_sha256'])
    if checkpoint_key not in recovery_cache:
        require(checkpoint_path.is_file() and not checkpoint_path.is_symlink() and base.digest(checkpoint_path) == manifest['parent_checkpoint_sha256'], 'Behavioral checkpoint SHA256 differs')
        recovery_cache[checkpoint_key] = True
    plan = collection.get('flight_plan', {})
    require(plan.get('version') == 'planner-dagger-flight-plan-v1' and isinstance(plan.get('episodes'), list), 'Invalid immutable DAgger flight plan')
    planned = {item.get('episode_id'): item for item in plan['episodes']}
    require(len(planned) == len(plan['episodes']), 'Duplicate planned episode ID')
    metadata = [manifest_record, quality_record]
    for name, expected in (('collection.json', collection), ('flight-plan.json', plan)):
        require(json.loads(base.safe_file(root, name).read_text()) == expected, 'Collection/plan sidecar differs: '+name)
        metadata.append(metadata_record(root, name))
    records = manifest.get('episodes', [])
    require(bool(records) and isinstance(records, list), 'Completed DAgger split has no episodes')
    require(manifest.get('requested_episodes', len(records)) == len(records), 'Completed episode count differs from requested count')
    episodes, totals, statuses = [], Counter(), Counter()
    seen, groups, reserved = set(), set(), set(collection.get('reserved_scene_seeds', []))
    for episode in records:
        identity = episode.get('episode_id')
        require(identity not in seen, 'Duplicate episode ID')
        seen.add(identity)
        require(episode.get('collection_config_hash') == config_hash, 'Episode collection config differs')
        item = planned.get(identity)
        require(item is not None and episode.get('flight_plan_item') == item, 'Episode differs from immutable flight plan')
        family, seed = episode.get('family'), episode.get('seed')
        require(family in base.FAMILIES and type(seed) is int, 'Invalid scene family/seed')
        group = f'{family}:{seed}'
        perturbation = item.get('scene_perturbation')
        expected_scene = group+(f':{perturbation}' if perturbation else '')
        require(episode.get('scene_group_id') == group and episode.get('scene_id') == expected_scene, 'Invalid scene/group identity')
        require(all(episode.get(k) == item.get(k) for k in ('seed', 'family', 'mode', 'scene_perturbation')), 'Episode mode/scene differs from flight plan')
        require((800000 <= seed < 900000) if split == 'train' else (900000 <= seed < 1000000), 'Seed outside reserved fresh DAgger split namespace')
        require(split != 'train' or seed not in reserved, 'Reserved held-out seed leaked into training')
        groups.add(group)
        arrays, files, summary = validate_arrays(root, episode)
        require(type(collection.get('max_steps')) is int and collection['max_steps'] > 0
                and episode['allocated_rows'] == (collection['max_steps']+7)//8, 'Episode allocation differs from collection time/step budget')
        episode_path = base.safe_file(root, identity+'/episode.json')
        require(json.loads(episode_path.read_text()) == episode, 'Episode completion record differs from split manifest')
        files.append(metadata_record(root, identity+'/episode.json'))
        validate_recovery(root, episode, arrays, recovery_cache, manifest)
        totals.update({k: v for k, v in summary.items() if k != 'status_counts'})
        totals['episodes'] += 1
        totals['failed_episodes'] += int(not episode.get('outcome', {}).get('success', False))
        statuses.update(summary['status_counts'])
        episodes.append({'episode_id': identity, 'directory': identity, 'scene_id': episode['scene_id'],
                         'scene_group_id': group, 'n': episode['n'], 'mode': episode['mode'], 'files': files})
    require(manifest.get('n') == totals['rows'], 'Manifest observed row count differs')
    require(manifest.get('included_count') == totals['endpoint_targets'], 'Manifest endpoint target count differs')
    require(seen == set(planned), 'Completed split lacks planned episodes')
    for row in (*metadata, *(r for episode in episodes for r in episode['files'])):
        require(base.signature(row['_source']) == row['_signature'], 'Source changed during DAgger validation')
    return {'root': root, 'manifest': manifest, 'metadata_files': metadata, 'episodes': episodes,
            'groups': groups, 'prior_quality': prior_quality,
            'summary': {'manifest_sha256': manifest_record['sha256'], **dict(totals), 'status_counts': dict(statuses)}}


def inspect_datasets(train, validation, provenance_indexes=()):
    cache, splits, split_groups, teacher_identities = {}, {}, {'train': set(), 'validation': set()}, set()
    for name, values in (('train', train), ('validation', validation)):
        values = [values] if isinstance(values, (str, Path)) else list(values)
        require(bool(values), 'Both train and validation need at least one source')
        for value in values:
            source = inspect_split(value, name, cache)
            source_id = source['summary']['manifest_sha256'][:16]
            key = name+'/'+source_id
            require(key not in splits, 'Duplicate immutable dataset source')
            source['source_id'], source['dataset_split'] = source_id, name
            splits[key] = source
            split_groups[name].update(source['groups'])
            manifest = source['manifest']
            teacher_identities.add((base.canonical_hash(manifest['teacher_contract']),
                                    manifest['source_hashes'].get('recovery_teacher.py'), manifest.get('teacher_quality_report_sha256')))
    require(not split_groups['train'] & split_groups['validation'], 'Scene groups cross train/validation boundary')
    require(len(teacher_identities) == 1, 'Teacher contract/source/quality gate differs across aggregated sources')
    train_hashes = {s['summary']['manifest_sha256'] for s in splits.values() if s['dataset_split'] == 'train'}
    for source in splits.values():
        for episode in source['manifest']['episodes']:
            if episode['mode'] == 'expert_recovery':
                require(episode['recovery_parent']['manifest_sha256'] in train_hashes, 'Select the full failed/stalled student parent dataset for archival too')
    artifacts = {}
    for split in splits.values():
        row = split['prior_quality']
        if row:
            artifacts[row['path']] = row
    for index in provenance_indexes:
        index = Path(index).expanduser().resolve(strict=True)
        index_record = base.source_record(index.parent, index.name)
        index_record['path'] = 'provenance/'+index.name
        require(index_record['path'] not in artifacts, 'Duplicate provenance artifact path')
        artifacts[index_record['path']] = index_record
        entries = json.loads(index.read_text()).get('files')
        require(isinstance(entries, list) and entries, 'Provenance index must list selected immutable files')
        for entry in entries:
            role = entry.get('role')
            require(isinstance(role, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', role), 'Invalid explicit provenance role')
            source = Path(entry['path']).expanduser()
            require(source.is_absolute(), 'Provenance source must be an explicit absolute path')
            row = base.source_record(source.parent, source.name, sha256(entry.get('sha256'), 'selected provenance '+role))
            require(row['bytes'] == entry.get('bytes'), 'Selected provenance byte count differs')
            row['path'] = 'provenance/'+role+source.suffix
            require(row['path'] not in artifacts, 'Duplicate provenance artifact role')
            artifacts[row['path']] = row
    source_files = [row for split in splits.values() for row in split['metadata_files']]
    source_files += [row for split in splits.values() for episode in split['episodes'] for row in episode['files']]
    source_files += list(artifacts.values())
    return {'schema': SCHEMA, 'suite': ARCHIVE_SUITE, 'splits': splits,
            'artifacts': list(artifacts.values()),
            'identity': {name: split['summary'] for name, split in splits.items()},
            'source_bytes': sum(row['bytes'] for row in source_files), 'source_files': len(source_files),
            'episodes': sum(len(split['episodes']) for split in splits.values())}


def prepare(plan, staging, max_round_bytes=MAX_ROUND_BYTES):
    require(type(max_round_bytes) is int and 0 < max_round_bytes <= MAX_ROUND_BYTES, 'Round archive budget must be at most 100 GB')
    staging = Path(staging).expanduser()
    require(not staging.is_symlink(), 'Symlinked staging root forbidden')
    staging = staging.resolve()
    for split in plan['splits'].values():
        require(not (staging == split['root'] or staging.is_relative_to(split['root']) or split['root'].is_relative_to(staging)), 'Staging must be separate from source datasets')
    staging.mkdir(parents=True, exist_ok=True)
    identity = {'schema': 'planner-dagger-archives-v1', 'suite': ARCHIVE_SUITE, 'splits': plan['identity'],
                'provenance_files': [public(row) for row in plan['artifacts']]}
    identity_path = staging/'dataset-plan.json'
    if identity_path.exists():
        require(not identity_path.is_symlink() and base.read_object(identity_path) == identity, 'Staging belongs to another dataset version')
    else:
        require(not any(staging.iterdir()), 'Use an empty staging directory')
        base.atomic_json(identity_path, identity)
    payloads = []
    byte_count = 0
    for row in plan['artifacts']:
        target = staging/row['path']
        target.parent.mkdir(parents=True, exist_ok=True)
        require(not target.is_symlink() and not target.parent.is_symlink(), 'Symlinked provenance staging forbidden')
        if not target.exists():
            with row['_source'].open('rb') as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer, 1024*1024)
        require(base.digest(target) == row['sha256'] == base.digest(row['_source']), 'Provenance artifact changed during preparation')
        payloads.append(public(row))
        byte_count += row['bytes']
    for split_name, split in plan['splits'].items():
        for row in split['metadata_files']:
            target = staging/split_name/row['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.is_symlink() and not target.parent.is_symlink(), 'Symlinked metadata staging forbidden')
            if not target.exists():
                with row['_source'].open('rb') as reader, target.open('xb') as writer:
                    shutil.copyfileobj(reader, writer, 1024*1024)
            require(base.digest(target) == row['sha256'] == base.digest(row['_source']), 'Source metadata changed during preparation')
            payloads.append({'path': split_name+'/'+row['path'], 'bytes': row['bytes'], 'sha256': row['sha256']})
            byte_count += row['bytes']
        for episode in split['episodes']:
            name = f"archives/{split_name}/{episode['episode_id']}.tar.gz"
            target = staging/name
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.is_symlink() and not any(p.is_symlink() for p in target.parents if p.is_relative_to(staging)), 'Symlinked archive staging forbidden')
            receipt = target.with_suffix('.receipt.json')
            members = [{**public(row), 'path': split['source_id']+'/'+row['path']} for row in episode['files']]
            record = None
            if target.exists() and receipt.exists() and not receipt.is_symlink():
                candidate = base.read_object(receipt)
                if (all(candidate.get(k) == v for k, v in {'path': name, 'episode_id': episode['episode_id'],
                    'scene_id': episode['scene_id'], 'scene_group_id': episode['scene_group_id'], 'n': episode['n'], 'mode': episode['mode']}.items())
                    and candidate.get('source_files') == members and candidate.get('sha256') == base.digest(target) and candidate.get('bytes') == target.stat().st_size):
                    record = candidate
            if record is None:
                require(not target.exists(), 'Existing episode archive lacks a matching immutable receipt')
                base.write_archive(target, split_name, episode)
                record = {'path': name, 'bytes': target.stat().st_size, 'sha256': base.digest(target),
                          'episode_id': episode['episode_id'], 'scene_id': episode['scene_id'],
                          'scene_group_id': episode['scene_group_id'], 'n': episode['n'], 'mode': episode['mode'], 'source_files': members}
                base.atomic_json(receipt, record)
            base.verify_episode_archive(target, record)
            payloads.append(record)
            byte_count += record['bytes']
            require(byte_count <= max_round_bytes, 'Prepared round exceeds 100 GB archive budget; completion marker not written')
            print(json.dumps({'prepared_episode': episode['episode_id'], 'split': split_name, 'archive_bytes': record['bytes']}), flush=True)
    provenance = {'schema': 'planner-dagger-source-provenance-v1', 'dataset_schema': SCHEMA,
                  'observation_contract': OBSERVATION_CONTRACT, 'command_contract': COMMAND_CONTRACT,
                  'command_semantics': COMMAND_SEMANTICS,
                  'endpoint_policy': ENDPOINT_POLICY,
                  'backup_implementation_hashes': {Path(__file__).name: base.digest(Path(__file__)),
                                                   'backup-dataset-hf.py': base.digest(Path(base.__file__))},
                  'sources': {name: {key: split['manifest'].get(key) for key in
                    ('source_git', 'source_hashes', 'teacher_contract', 'teacher_quality_report', 'teacher_quality_report_sha256', 'parent_checkpoint_sha256', 'collection_config_hash', 'collection')}
                    | {'manifest_sha256': split['summary']['manifest_sha256']} for name, split in plan['splits'].items()},
                  'storage_policy': 'Every declared array, allocated row, invalid target, failed flight, recovery context, and episode completion record is preserved; no sample filtering.'}
    provenance_path = staging/'source-provenance.json'
    if provenance_path.exists():
        require(not provenance_path.is_symlink() and provenance_path.read_bytes() == base.encoded(provenance), 'Prepared provenance differs')
    else:
        provenance_path.write_bytes(base.encoded(provenance))
    payloads.append({'path': provenance_path.name, 'bytes': provenance_path.stat().st_size, 'sha256': base.digest(provenance_path)})
    byte_count += provenance_path.stat().st_size
    for split in plan['splits'].values():
        for row in split['metadata_files']:
            require(base.signature(row['_source']) == row['_signature'] and base.digest(row['_source']) == row['sha256'], 'Source metadata changed before completion')
        for episode in split['episodes']:
            require(all(base.signature(row['_source']) == row['_signature'] for row in episode['files']), 'Source arrays changed before completion')
    manifest = {**identity, 'status': 'complete', 'dataset_schema': SCHEMA,
                'archive_format': 'deterministic-tar-gzip-v1', 'files': sorted(payloads, key=lambda row: row['path']),
                'source_bytes': plan['source_bytes'], 'source_files': plan['source_files'], 'episode_archives': plan['episodes'],
                'upload_bytes': byte_count, 'max_round_bytes': max_round_bytes,
                'remote_verification': 'Source/archives validated by SHA256; HF restore verifies every payload and archive member before completion.'}
    payload = base.encoded(manifest)
    require(byte_count+len(payload) <= max_round_bytes, 'Prepared round exceeds 100 GB archive budget; completion marker not written')
    marker = staging/'backup-manifest.json'
    if marker.exists():
        require(not marker.is_symlink() and marker.read_bytes() == payload, 'Immutable completion manifest differs')
    else:
        marker.write_bytes(payload)
    prefix = 'datasets/'+ARCHIVE_SUITE+'/'+base.digest(marker)
    return prefix, manifest


def upload(api, bucket, prefix, manifest, staging, *, max_private_bytes=MAX_ROUND_BYTES, batch_size=8):
    require(bucket == DEFAULT_BUCKET, 'DAgger publication must use the existing private project bucket')
    require(type(batch_size) is int and 1 <= batch_size <= 16, 'Use bounded upload batches of one to sixteen objects')
    require(0 < max_private_bytes <= MAX_ROUND_BYTES, 'Private storage allowance must be at most 100 GB')
    require(api.bucket_info(bucket_id=bucket).private is True, 'Refusing upload: bucket is not private')
    staging, marker = base.verify_prepared(staging, prefix, manifest)
    all_remote = list(api.list_bucket_tree(bucket_id=bucket, recursive=True))
    require(all(type(getattr(row, 'size', None)) is int and row.size >= 0 for row in all_remote), 'Cannot estimate private storage usage')
    existing = {row.path: row for row in all_remote if row.path.startswith(prefix+'/')}
    rows = [*manifest['files'], {'path': 'backup-manifest.json', 'bytes': marker.stat().st_size, 'sha256': base.digest(marker)}]
    expected = {prefix+'/'+row['path']: row for row in rows}
    require(set(existing).issubset(expected), 'Immutable bucket prefix contains unexpected objects')
    require(all(existing[name].size == expected[name]['bytes'] for name in existing), 'Immutable bucket object size differs')
    projected = sum(row.size for row in all_remote)+sum(row['bytes'] for name, row in expected.items() if name not in existing)
    require(projected <= max_private_bytes, 'Projected visible private bucket storage exceeds 100 GB allowance')
    marker_name = prefix+'/backup-manifest.json'
    require(marker_name not in existing or set(existing) == set(expected), 'Completion marker exists without every payload')
    verified = uploaded = 0
    with tempfile.TemporaryDirectory(prefix='.dagger-restore-', dir=staging) as temporary:
        restore = Path(temporary)
        for offset in range(0, len(manifest['files']), batch_size):
            group = manifest['files'][offset:offset+batch_size]
            missing = [row for row in group if prefix+'/'+row['path'] not in existing]
            if missing:
                api.batch_bucket_files(bucket_id=bucket, add=[(base.safe_file(staging, row['path']), prefix+'/'+row['path']) for row in missing])
                uploaded += len(missing)
            requests = [(prefix+'/'+row['path'], restore/f'{index}.payload') for index, row in enumerate(group)]
            api.download_bucket_files(bucket_id=bucket, files=requests, raise_on_missing_files=True)
            for row, (_, target) in zip(group, requests):
                require(target.stat().st_size == row['bytes'] and base.digest(target) == row['sha256'], 'Restored bucket payload SHA256 differs; completion marker withheld')
                if row['path'].endswith('.tar.gz'):
                    base.verify_episode_archive(target, row)
                target.unlink()
                verified += 1
        require(api.bucket_info(bucket_id=bucket).private is True, 'Bucket privacy changed; completion marker withheld')
        if marker_name not in existing:
            api.batch_bucket_files(bucket_id=bucket, add=[(marker, marker_name)])
        restored_marker = restore/'backup-manifest.json'
        api.download_bucket_files(bucket_id=bucket, files=[(marker_name, restored_marker)], raise_on_missing_files=True)
        require(base.digest(restored_marker) == base.digest(marker), 'Restored completion marker SHA256 differs')
    require(api.bucket_info(bucket_id=bucket).private is True, 'Bucket privacy changed after upload')
    return {'status': 'complete_all_payload_and_member_sha256_restore_verified', 'prefix': prefix,
            'uploaded_files': uploaded, 'restored_payloads_verified': verified,
            'bucket_private_before_after': True, 'visible_projected_private_bytes': projected}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-data', required=True, type=Path, action='append', help='Repeat for each immutable actor/student/recovery train source')
    parser.add_argument('--val-data', required=True, type=Path, action='append', help='Repeat for each immutable validation source')
    parser.add_argument('--staging-dir', type=Path)
    parser.add_argument('--provenance-index', action='append', type=Path, default=[], help='Explicit hash/size-indexed teacher runner and launch-log files to preserve')
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--publish-nas', action='store_true')
    parser.add_argument('--nas-root', type=Path)
    parser.add_argument('--upload', action='store_true')
    parser.add_argument('--bucket', default=DEFAULT_BUCKET)
    parser.add_argument('--max-round-bytes', type=int, default=MAX_ROUND_BYTES)
    parser.add_argument('--max-private-bytes', type=int, default=MAX_ROUND_BYTES)
    args = parser.parse_args(argv)
    if (args.prepare or args.publish_nas or args.upload) and args.staging_dir is None:
        parser.error('Explicit preparation/publication requires --staging-dir on Studio')
    if args.publish_nas and args.nas_root is None:
        parser.error('--publish-nas requires an existing --nas-root on a real mounted volume')
    try:
        plan = inspect_datasets(args.train_data, args.val_data, args.provenance_index)
        result = {'action': 'validate_only', 'schema': SCHEMA, 'splits': plan['identity'],
                  'source_files': plan['source_files'], 'source_bytes': plan['source_bytes']}
        if args.prepare or args.publish_nas or args.upload:
            prefix, manifest = prepare(plan, args.staging_dir, args.max_round_bytes)
            result.update(action='prepared', prefix=prefix, archive_bytes=manifest['upload_bytes'])
            if args.publish_nas:
                result['nas'] = base.publish_nas(args.staging_dir, args.nas_root, prefix, manifest)
            if args.upload:
                from huggingface_hub import HfApi
                result['bucket'] = upload(HfApi(), args.bucket, prefix, manifest, args.staging_dir,
                                          max_private_bytes=args.max_private_bytes)
        print(json.dumps(result, sort_keys=True), flush=True)
        return 0
    except Exception:
        parser.exit(1, 'DAgger validation/backup failed. No credentials printed; check completed source contracts, hashes, cached authentication, privacy, mount and storage allowance.\n')


if __name__ == '__main__':
    raise SystemExit(main())
