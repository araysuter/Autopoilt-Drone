"""Private read-only targeted learner view with independent training/eval progress."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path: sys.path.insert(0,str(PROJECT))
_SPEC = importlib.util.spec_from_file_location('_targeted_sweep_view', Path(__file__).with_name('recovery96-sweep-dashboard.py'))
_OLD = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_OLD)
read, finite, validate_host = _OLD.read, _OLD.finite, _OLD.validate_host
_CACHE = {}
_COMPARISON_CACHE = {}
_CAMPAIGN_ARMS = ('control', 'jitter', 'recovery', 'combined')
_CAMPAIGN_STATUS_SCHEMA = 'goalhold-training-campaign-v1'
_CAMPAIGN_TRAINER = 'catalog-stella-four-arm-expert-replay-tbptt-v1'
_CAMPAIGN_IDENTITY_KEYS = ('arm', 'trainer_contract', 'dataset_contract', 'model_contract', 'parent_sha256')
_ASYNC_JOB_SCHEMA = 'stella-repair-full60-job-v1'
_ASYNC_STATUS_SCHEMA = 'stella-repair-flight-status-v1'
_ASYNC_WORKER_SCHEMA = 'stella-repair-async-worker-v1'
_STELLA_REGISTRATION = 'stella-full60-recovery96-task-v1'
_SEEN_ROUTE_IDS = ('base_train-1840000-train-00-baseline', 'base_train-1840001-train-01-baseline')
_SEEN_OUTCOMES = ('success', 'collision', 'exit', 'timeout')


def _verified(request, identity):
    """Hash small receipts every refresh; cache large results until any file changes."""
    from drone_nav.recovery96_async_evaluation import verified_result, json_hash, request_paths
    value=read(request);epoch=value.get('epoch')
    if type(epoch) is not int or epoch%5 or epoch<5:raise ValueError('Unregistered evaluation epoch')
    _,receipt,result=request_paths(request.parent,epoch)
    if value.get('result')!=str(result.resolve()):raise ValueError('Evaluation path escaped current run')
    if (value.get('identity_sha256')!=json_hash(identity) or value.get('source_sha256')!=identity.get('source_sha256')
            or value.get('manifests')!=identity.get('manifests') or value.get('dataset_source_hashes')!=identity.get('dataset_source_hashes')):
        raise ValueError('Evaluation does not match current learner identity')
    fingerprint=(json_hash(value),json_hash(read(receipt)),result.stat().st_mtime_ns,result.stat().st_size,json_hash(identity))
    cached=_CACHE.get(str(request))
    if cached is None or cached[0]!=fingerprint:
        cached=(fingerprint,verified_result(request));_CACHE[str(request)]=cached
    return cached[1]


def _parent(root,identity):
    from drone_nav.levit_training import digest
    from drone_nav.recovery96_evaluation import summary
    from drone_nav.recovery96_targeted_training import PARENT_SHA256
    selected=read(root/'best-flight.json')
    # Parent registration is immutable launch evidence; it remains separate from new epochs.
    candidate=read(root/'parent-reference.json')
    if not candidate and selected.get('origin')=='preserved-selected-parent':candidate=selected
    path=candidate.get('evaluation_path')
    if not isinstance(path,str):return None
    try:
        if digest(Path(path))!=identity.get('parent_evaluation_sha256'):return None
        raw=read(Path(path));measured=summary(raw)
        if (not measured['selectable'] or raw.get('checkpoint_sha256')!=PARENT_SHA256
                or raw.get('epoch')!=5 or raw.get('source_hashes')!=identity.get('dataset_source_hashes')
                or raw.get('evaluation_source_sha256')!=identity.get('source_sha256',{}).get('recovery96_evaluation.py')):return None
        return dict(epoch=0,source_epoch=5,index=measured['score_percent'],checkpoint_sha256=PARENT_SHA256,
                    navigation_goals=round(measured['scenario_success_rates']['baseline']*20),
                    recovery_goals=measured['counts']['success']-round(measured['scenario_success_rates']['baseline']*20))
    except (OSError,ValueError,KeyError,TypeError):return None


def snapshot(root):
    from drone_nav.recovery96_async_evaluation import json_hash
    root=Path(root).resolve();status_path=root/'status.json';identity=read(root/'identity.json');raw_status=read(status_path)
    status=_OLD.public_status(raw_status)
    status['validation_cohort']=_OLD.public_text(raw_status.get('validation_cohort'))
    evaluations=[]
    for request in sorted(root.glob('evaluation-*.request.json')):
        value=read(request);epoch=value.get('epoch')
        if type(epoch) is not int or epoch<5 or epoch%5 or request.name!=f'evaluation-{epoch:03d}.request.json':continue
        receipt=read(root/f'evaluation-{epoch:03d}.receipt.json')
        state=receipt.get('state') if receipt.get('state') in ('queued','running','complete','failed','aborted','aborted-budget') else 'unverified'
        row=dict(epoch=epoch,state=state,index=None,navigation_goals=None,recovery_goals=None,
                 flights=0,error=_OLD.public_text(receipt.get('error')),checkpoint_sha256=value.get('checkpoint_sha256'))
        if state=='running':
            partial=read(root/f'evaluation-{epoch:03d}.json');flights=partial.get('flights',[])
            if isinstance(flights,list):row['flights']=min(60,len(flights))
        if state=='complete':
            try:
                measured=_verified(request,identity)
                row.update(index=measured['score_percent'],flights=60,navigation_goals=round(measured['scenario_success_rates']['baseline']*20),
                    recovery_goals=measured['counts']['success']-round(measured['scenario_success_rates']['baseline']*20),counts=measured['counts'])
            except (OSError,ValueError,KeyError,TypeError):row.update(state='unverified',error='Completed receipt or result did not verify')
        evaluations.append(row)
    epochs=[]
    for path in sorted(root.glob('epoch-*.json')):
        receipt=read(path);epoch=receipt.get('epoch');metrics=receipt.get('metrics',{})
        if (type(epoch) is not int or path.name!=f'epoch-{epoch:03d}.json' or receipt.get('nas_verified') is not True
                or receipt.get('identity_sha256')!=json_hash(identity)):continue
        row={'epoch':epoch}
        for key in ('train','base_validation','hard_validation','finish_validation','wall_validation'):
            row[key]=finite(metrics.get(key,{}).get('mse'))
        epochs.append(row)
    parent=_parent(root,identity);selected=read(root/'best-flight.json');selected_view=None
    if parent and selected.get('checkpoint_sha256')==parent['checkpoint_sha256']:
        selected_view=_OLD.checkpoint_identity(selected);selected_view['index']=parent['index']
    else:
        match=next((row for row in evaluations if row['state']=='complete' and row['epoch']==selected.get('epoch')
                    and row['checkpoint_sha256']==selected.get('checkpoint_sha256')),None)
        if match:selected_view=_OLD.checkpoint_identity(selected);selected_view['index']=match['index']
    active=next((row for row in evaluations if row['state']=='running'),None)
    complete=[row['epoch'] for row in evaluations if row['state']=='complete']
    return dict(status=status,training_epoch=raw_status.get('epoch',raw_status.get('last_complete_epoch',0)),
        last_complete_training_epoch=raw_status.get('last_complete_epoch',0),
        evaluating_epoch=active['epoch'] if active else None,evaluation_flights=active['flights'] if active else 0,
        last_complete_evaluation_epoch=max(complete,default=None),pending_evaluations=sum(row['state'] in ('queued','running') for row in evaluations),
        epochs=epochs,evaluations=evaluations,parent=parent,selected_best_flight=selected_view,
        best_validation=_OLD.checkpoint_identity(read(root/'best-validation.json')),latest=_OLD.checkpoint_identity(read(root/'latest.json')),
        age_seconds=max(0,time.time()-status_path.stat().st_mtime) if status_path.exists() else None)


def _valid_comparison_flights(value, flights, plan, points):
    """Parallel partials can contain an ordered subsequence of registered cases."""
    workers = value.get('evaluation_workers')
    if 'evaluation_workers' in value and (type(workers) is not int or not 1 <= workers <= 4):
        return False
    parallel_partial = value.get('complete') is not True and type(workers) is int and 2 <= workers <= 4
    if not parallel_partial:
        return all(all(f.get(k) == v for k, v in plan[i].items())
                   and f.get('status') in points for i, f in enumerate(flights))
    cursor = 0
    for flight in flights:
        if not isinstance(flight, dict) or flight.get('status') not in points:
            return False
        while cursor < len(plan) and not all(flight.get(k) == v for k, v in plan[cursor].items()):
            cursor += 1
        if cursor == len(plan):
            return False
        cursor += 1
    return True


def _comparison_evaluations(run, map_size, *, epochs=50, campaign_identity=None):
    scenarios = ('baseline', 'near-goal-overshoot', 'cross-track-late-correction')
    points = {'success': 1., 'exit': .1, 'timeout': .05, 'collision': 0.}
    rows = []
    identity_keys = tuple(campaign_identity.items()) if campaign_identity else ()
    for epoch in range(5, epochs + 1, 5):
        paths = sorted(run.glob(f'evaluation-{epoch:03d}*.json'))
        receipt = read(run / f'epoch-{epoch:03d}.json')
        receipt_hash = tuple(receipt.get(key) for key in ('epoch', 'map_size', 'checkpoint_sha256', *_CAMPAIGN_IDENTITY_KEYS))
        row = {'epoch': epoch, 'state': 'pending', 'flights': None, 'index': None}
        for path in paths:
            try:
                stat = path.stat()
                fingerprint = (stat.st_mtime_ns, stat.st_size, receipt_hash, map_size, identity_keys)
                cached = _COMPARISON_CACHE.get(str(path))
                if cached is not None and cached[0] == fingerprint:
                    candidate = cached[1].copy()
                else:
                    value = read(path)
                    flights, plan = value.get('flights'), value.get('registered_plan')
                    candidate = {'epoch': epoch, 'state': 'unverified', 'flights': None, 'index': None}
                    valid = (value.get('registration') == _STELLA_REGISTRATION
                        and value.get('epoch') == epoch and value.get('suite') == 'full'
                        and value.get('map_size') == map_size and value.get('teacher_used') is False
                        and receipt.get('map_size') == map_size
                        and (campaign_identity is None or (
                            all(receipt.get(key) == expected for key, expected in identity_keys)
                            and value.get('model_contract') == campaign_identity['model_contract']
                            and receipt.get('epoch') == epoch
                            and value.get('simulator_only') is True
                            and value.get('split') == 'development'
                            and type(value.get('complete')) is bool))
                        and value.get('checkpoint_sha256') == receipt.get('checkpoint_sha256')
                        and _OLD._sha(receipt.get('checkpoint_sha256'))
                        and isinstance(flights, list) and isinstance(plan, list) and len(plan) == 60
                        and len(flights) <= 60
                        and _valid_comparison_flights(value, flights, plan, points)
                        and {scenario: sum(x.get('scenario') == scenario for x in plan) for scenario in scenarios}
                            == dict.fromkeys(scenarios, 20))
                    if valid:
                        candidate.update(state='in progress' if not value.get('complete') else 'unverified', flights=len(flights))
                        if value.get('complete') is True and len(flights) == 60:
                            indices = {scenario: sum(points[f['status']] for f in flights if f['scenario'] == scenario) / 20 for scenario in scenarios}
                            score = 100 * (.7 * indices[scenarios[0]] + .15 * indices[scenarios[1]] + .15 * indices[scenarios[2]])
                            if campaign_identity:
                                from drone_nav.repair_evaluation_metrics import selection_metrics
                                try:
                                    metrics = selection_metrics(value)
                                except (KeyError, TypeError, ValueError):
                                    metrics = None
                                if metrics:
                                    counts = metrics['counts']
                                    baseline = metrics['counts_by_scenario']['baseline']
                                    candidate.update(
                                        state='complete', index=metrics['historical_score_percent'],
                                        baseline_goals=baseline['success'], baseline_unsafe=baseline['collision'] + baseline['exit'],
                                        recovery_goals=counts['success'] - baseline['success'],
                                        collisions=counts['collision'], exits=counts['exit'], timeouts=counts['timeout'],
                                    )
                            elif finite(value.get('score_percent')) is not None and abs(value['score_percent'] - score) < 1e-6:
                                candidate.update(state='complete', index=score)
                    # Bound memory and retain only compact rows, never flight traces.
                    if len(_COMPARISON_CACHE) >= 256 and str(path) not in _COMPARISON_CACHE:
                        _COMPARISON_CACHE.pop(next(iter(_COMPARISON_CACHE), None), None)
                    _COMPARISON_CACHE[str(path)] = (fingerprint, candidate.copy())
                if candidate['state'] == 'complete':
                    row = candidate
                    break
                if candidate['state'] == 'in progress':
                    if row['state'] != 'in progress' or candidate['flights'] > row['flights']:
                        row = candidate
                elif row['state'] == 'pending':
                    row = candidate
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue
        rows.append(row)
    return rows


def comparison_snapshot(root):
    """Read the serial Stella experiment without mutating its run files."""
    root = Path(root)
    queue = read(root / 'training-queue.json')
    arms = []
    for name, map_size in (('train-map96-50', 96), ('train-map224-50', 224)):
        run = root / name
        status = read(run / 'status.json')
        rows = _comparison_evaluations(run, map_size)
        public = _OLD.public_status(status)
        for k in ('flights_done', 'flights_total'):
            if type(status.get(k)) is int and status[k] >= 0: public[k] = status[k]
        queue_arm = next((a for a in queue.get('arms', []) if isinstance(a, dict) and Path(str(a.get('directory', ''))).name == name), {})
        arms.append({'name': name, 'status': public, 'queue_state': _OLD.public_text(queue_arm.get('state')), 'evaluations': rows})
    public_queue = {k: _OLD.public_text(queue.get(k)) for k in ('dataset_state', 'training_state', 'error') if isinstance(queue.get(k), str)}
    if isinstance(queue.get('publication'), dict):
        public_queue['publication_state'] = _OLD.public_text(queue['publication'].get('state'))
    return {'queue': public_queue, 'arms': arms, 'reference_percent': 60.25}


def goalhold_snapshot(root):
    """Read isolated v2 collection and learner progress without crossing roots."""
    root = Path(root)
    result = comparison_snapshot(root)
    result['reference_percent'] = None
    for arm in result['arms']:
        identity = read(root / arm['name'] / 'identity.json')
        if identity.get('dataset_contract') != 'catalog-stella-goalhold-velocity-v2':
            for row in arm['evaluations']:
                if row['state'] != 'pending':
                    row.update(state='unverified', flights=None, index=None)
    pipeline = read(root / 'pipeline-status.json')
    result['pipeline'] = {k: _OLD.public_text(pipeline.get(k)) for k in
                          ('state', 'stage', 'phase', 'split', 'error') if isinstance(pipeline.get(k), str)}
    result['pipeline_splits'] = {}
    splits = pipeline.get('splits')
    if isinstance(splits, dict):
        for split in ('train', 'validation', 'development'):
            entry = splits.get(split)
            if isinstance(entry, dict):
                result['pipeline_splits'][split] = {k: entry[k] for k in
                    ('capture_recorded', 'capture_total', 'replay_recorded', 'replay_total', 'physical_failures')
                    if type(entry.get(k)) is int and entry[k] >= 0}
                if isinstance(entry.get('physical_failures'), list):
                    result['pipeline_splits'][split]['physical_failures'] = len(entry['physical_failures'])
    result['collection'] = []
    for split, expected in (('train', 203), ('validation', 140), ('development', 20)):
        path = root / 'collection' / split / 'manifest.json'
        manifest = read(path)
        episodes, failures = manifest.get('episodes'), manifest.get('failures')
        result['collection'].append(dict(split=split, expected=expected,
            state=_OLD.public_text(manifest.get('status')),
            completed=len(episodes) if isinstance(episodes, list) else None,
            failures=len(failures) if isinstance(failures, list) else None))
    return result


@lru_cache(maxsize=128)
def _seen_start_progress(path, _file_version, expected):
    result = read(path)
    flights = result.get('flights')
    if (any(result.get(key) != value for key, value in expected)
            or result.get('route_ids') != list(_SEEN_ROUTE_IDS)
            or result.get('teacher_used') is not False or result.get('simulator_only') is not True
            or type(result.get('complete')) is not bool or not isinstance(flights, dict)
            or not set(flights).issubset(_SEEN_ROUTE_IDS)):
        return ('unverified', None)
    for route_id, flight in flights.items():
        if not isinstance(flight, dict):
            return ('unverified', None)
        trace = flight.get('trace')
        if (flight.get('route_id') != route_id or flight.get('launch') != 'exact'
                or flight.get('split') != 'train' or flight.get('status') not in _SEEN_OUTCOMES
                or not isinstance(trace, list) or not trace or flight.get('controls') != len(trace)):
            return ('unverified', None)
    if not result['complete']:
        return ('partial', len(flights))
    if len(flights) != len(_SEEN_ROUTE_IDS):
        return ('unverified', None)
    return ('complete', sum(flight['status'] == 'success' for flight in flights.values()))


def _campaign_seen_starts(run, epoch, identity, trust):
    path = run / f'train-flights-{epoch:03d}.json'
    try:
        stat = path.stat()
    except OSError:
        return dict(state='pending', goals=None, flights=None)
    receipt = read(run / f'epoch-{epoch:03d}.json')
    manifests = identity.get('manifests')
    manifest_sha = manifests.get('train') if isinstance(manifests, dict) else None
    catalog_sha = identity.get('catalog_sha256')
    checkpoint_sha = receipt.get('checkpoint_sha256')
    if (receipt.get('epoch') != epoch or receipt.get('map_size') != identity['map_size']
            or any(receipt.get(key) != expected for key, expected in trust.items())
            or not all(_OLD._sha(value) for value in (manifest_sha, catalog_sha, checkpoint_sha))):
        return dict(state='unverified', goals=None, flights=None)
    expected = dict(schema='repair4-train-monitor-v1', split='train', launch='exact', epoch=epoch,
                    map_size=identity['map_size'], checkpoint_sha256=checkpoint_sha,
                    catalog_sha256=catalog_sha, manifest_sha256=manifest_sha)
    state, count = _seen_start_progress(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size), tuple(expected.items()))
    return dict(state=state, goals=count if state == 'complete' else None,
                flights=len(_SEEN_ROUTE_IDS) if state == 'complete' else count)


def _read_hashed_json(path):
    try:
        contents = path.read_bytes()
        value = json.loads(contents)
    except (OSError, ValueError):
        return {}, None
    return (value, sha256(contents).hexdigest()) if isinstance(value, dict) else ({}, None)


def _background_score(run, row, identity_sha, trust, map_size):
    epoch = row['epoch']
    directory = run / 'evaluation-jobs'
    request_path = directory / f'epoch-{epoch:03d}.json'
    request, job_sha = _read_hashed_json(request_path)
    if not request:
        return dict(state='unverified' if request_path.exists() else 'pending')
    receipt, receipt_sha = _read_hashed_json(run / f'epoch-{epoch:03d}.json')
    checkpoint_sha = receipt.get('checkpoint_sha256')
    if (not identity_sha or not receipt_sha or not _OLD._sha(checkpoint_sha)
            or any(receipt.get(key) != value for key, value in trust.items())
            or receipt.get('epoch') != epoch or receipt.get('map_size') != map_size):
        return dict(state='unverified')
    expected = dict(epoch=epoch, arm=trust['arm'], checkpoint_sha256=checkpoint_sha)
    request_identity = dict(expected, schema=_ASYNC_JOB_SCHEMA, registration=_STELLA_REGISTRATION,
                            run_root=str(run.resolve()), path=str(run.resolve() / f'epoch-{epoch:03d}.pt'),
                            identity_sha256=identity_sha, receipt_sha256=receipt_sha)
    if any(request.get(key) != value for key, value in request_identity.items()):
        return dict(state='unverified')
    status_path = directory / f'status-{epoch:03d}.json'
    status = read(status_path)
    if not status:
        return dict(state='unverified' if status_path.exists() else 'queued')
    status_identity = dict(expected, schema=_ASYNC_STATUS_SCHEMA, job_sha256=job_sha)
    if any(status.get(key) != value for key, value in status_identity.items()):
        return dict(state='unverified')
    state = status.get('state')
    if state not in ('running', 'complete', 'failed', 'interrupted'):
        return dict(state='unverified')
    if state == 'complete' and (status.get('stage') != 'complete'
            or row['state'] != 'complete' or row['seen_starts']['state'] != 'complete'):
        return dict(state='unverified')
    progress = dict(state=state)
    stage = status.get('stage')
    if stage in ('full60', 'training_starts', 'complete'):
        progress['stage'] = stage
    attempt = status.get('attempt')
    if type(attempt) is int and attempt > 0:
        progress['attempt'] = attempt
    heartbeat = finite(status.get('updated_unix'))
    if state == 'running' and heartbeat is not None:
        progress['age_seconds'] = max(0, time.time() - heartbeat)
    if state in ('failed', 'interrupted') and isinstance(status.get('error'), str):
        progress['error'] = _OLD.public_text(status['error'])
    return progress


def _background_worker(record, scheduler, *, arms=_CAMPAIGN_ARMS, epochs=50):
    state = record.get('state')
    scheduler_state = _OLD.public_text(scheduler.get('evaluation_state'))
    if (scheduler_state in ('deferred', 'failed', 'interrupted')
            or state not in ('waiting', 'running', 'failed', 'interrupted', 'complete')):
        state = scheduler_state
    worker = dict(state=state)
    completed, total = record.get('completed'), record.get('total')
    if type(completed) is int and type(total) is int and 0 <= completed <= total <= len(arms) * (epochs // 5):
        worker.update(completed=completed, total=total)
    arm, epoch = record.get('arm'), record.get('epoch')
    if arm in arms and type(epoch) is int and 5 <= epoch <= epochs and epoch % 5 == 0:
        worker.update(arm=arm, epoch=epoch)
    heartbeat = finite(record.get('updated_unix'))
    if state in ('waiting', 'running') and heartbeat is not None:
        worker['age_seconds'] = max(0, time.time() - heartbeat)
    return worker


def _unified_campaign_identity(config):
    if (not _OLD._sha(config.get('index_sha256')) or not _OLD._sha(config.get('parent_sha256'))
            or not isinstance(config.get('inputs'), dict)):
        return {}
    from drone_nav import dense_stella, simulator_goal_history, simulator_goal_velocity, simulator_gps

    size = config.get('map_size', 96)
    epochs = config.get('epochs', 50)
    if type(size) is not int or size not in (96, 224) or type(epochs) is not int or epochs not in (50, 150):
        return {}
    if config.get('dense_stella'):
        if size != 96 or not config.get('goal_velocity'):
            return {}
        if config.get('goal_history'):
            contracts = (dense_stella.HISTORY_TRAINER_CONTRACT, dense_stella.HISTORY_DATA_CONTRACT,
                         dense_stella.HISTORY_MODEL_CONTRACT)
        else:
            contracts = (dense_stella.TRAINER_CONTRACT, dense_stella.DATA_CONTRACT, dense_stella.MODEL_CONTRACT)
    elif config.get('goal_history'):
        if not config.get('goal_velocity'):
            return {}
        contracts = ('stella-sim-gps-goal-history-v7', simulator_goal_history.DATA_CONTRACT,
                     simulator_goal_history.MODEL_CONTRACTS[size])
    elif config.get('goal_velocity'):
        contracts = ('stella-sim-gps-signed-velocity-v6', simulator_goal_velocity.DATA_CONTRACT,
                     simulator_goal_velocity.MODEL_CONTRACTS[size])
    else:
        contracts = ('stella-sim-gps-expert-replay-v5', simulator_gps.DATA_CONTRACT, simulator_gps.MODEL_CONTRACTS[size])
    return dict(zip(_CAMPAIGN_IDENTITY_KEYS, ('combined', *contracts, config['parent_sha256']), strict=True))


def _file_revision(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=4)
def _verified_warm_start(directory, catalog, train_manifest, parent_sha, model_contract, _revisions):
    """Open each trace once per artifact revision and cache only the compact result."""
    from drone_nav.dense_stella import DENSE_CONFIG
    from drone_nav.recovery96_evaluation import OUTCOME_POINTS, SCENARIOS, evaluation_plan

    receipt, receipt_sha = _read_hashed_json(directory / 'receipt.json')
    report = read(directory / 'warmstart-full60.json')
    expected = dict(stage='warm start', epoch=0, optimizer_steps=0,
                    registration=_STELLA_REGISTRATION, split='development', simulator_only=True)
    receipt_expected = dict(expected, schema='joint-warmstart-simulator-preflight-v1', partial=True,
                            teacher_used=False, device='mps', parent_sha256=parent_sha,
                            mapper_config=DENSE_CONFIG)
    report_expected = dict(expected, partial=False, complete=True, measured_flights=60, unique_layouts=20,
                           receipt_sha256=receipt_sha, outcome_points=OUTCOME_POINTS)
    if (not receipt_sha or any(receipt.get(key) != value for key, value in receipt_expected.items())
            or any(report.get(key) != value for key, value in report_expected.items())
            or receipt['model']['model_contract'] != model_contract):
        return None
    source = PROJECT / 'drone_nav' / 'dense_warmstart_preflight.py'
    routes, catalog_sha = _read_hashed_json(catalog)
    manifest, manifest_sha = _read_hashed_json(train_manifest)
    if (receipt['source_sha256'][source.name] != sha256(source.read_bytes()).hexdigest()
            or receipt['catalog_sha256'] != catalog_sha
            or receipt['train_manifest_sha256'] != manifest_sha
            or receipt['engine_identity'] != manifest.get('stella') or receipt['camera'] != manifest.get('camera')):
        return None
    layouts = {(route['seed'], route['family']): route['id'] for route in routes['routes']
               if route['split'] == 'development'}
    plan = evaluation_plan('full')
    if len(layouts) != 20 or len(set(layouts.values())) != 20:
        return None
    rows = report['flights']
    if len(rows) != len(plan):
        return None
    for row, case in zip(rows, plan, strict=True):
        flight, trace_sha = _read_hashed_json(directory / f"{case['episode_id']}.json")
        route_id = layouts[case['seed'], case['family']]
        status = flight.get('status')
        trace = flight.get('trace')
        if (not trace_sha or not isinstance(trace, list) or not trace or status not in OUTCOME_POINTS
                or any(flight.get(key) != value for key, value in case.items())
                or flight.get('epoch') != 0 or flight.get('receipt_sha256') != receipt_sha
                or flight.get('route_id') != route_id):
            return None
        stop = trace[-1]['post_action_privileged_diagnostic']
        if row != dict(route_id=route_id, episode_id=case['episode_id'], scenario=case['scenario'],
                       status=status, duration_s=stop['timestamp'], controls=len(trace), sha256=trace_sha):
            return None
    counts = dict(Counter(row['status'] for row in rows))
    indices = {scenario: sum(OUTCOME_POINTS[row['status']] for row in rows
                             if row['scenario'] == scenario) / 20 for scenario in SCENARIOS}
    baseline, overshoot, cross_track = SCENARIOS
    score = .7 * indices[baseline] + .15 * indices[overshoot] + .15 * indices[cross_track]
    if (report.get('counts') != counts or report.get('scenario_indices') != indices
            or report.get('score') != score or report.get('score_percent') != 100 * score):
        return None
    return dict(state='complete', flights=60, total=60, index=100 * score,
                baseline_goals=sum(row['scenario'] == baseline and row['status'] == 'success' for row in rows),
                goals=counts.get('success', 0))


def _warm_start_progress(directory, launch, model_contract):
    from drone_nav.recovery96_evaluation import evaluation_plan

    flights = [directory / f"{case['episode_id']}.json" for case in evaluation_plan('full')]
    report = directory / 'warmstart-full60.json'
    if not report.is_file():
        return dict(state='pending', flights=sum(path.is_file() for path in flights), total=60)
    try:
        catalog = Path(launch['inputs']['catalog'])
        manifest = Path(launch['inputs']['data']) / 'train' / 'manifest.json'
        revisions = tuple(_file_revision(path) for path in
                          (report, directory / 'receipt.json', catalog, manifest, *flights))
        verified = _verified_warm_start(directory, catalog, manifest, launch['parent_sha256'], model_contract, revisions)
        if verified is not None:
            return verified
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError):
        pass
    return dict(state='unverified', total=60)


def campaign_snapshot(root):
    root = Path(root)
    scheduler = read(root / 'status.json')
    if scheduler.get('schema') != _CAMPAIGN_STATUS_SCHEMA:
        scheduler = {}
    launch = read(root / 'launch.json') if not scheduler else {}
    unified_identity = _unified_campaign_identity(launch)
    arm_names = ('combined',) if unified_identity else _CAMPAIGN_ARMS
    worker = read(root / 'async-flights.json')
    if worker.get('schema') != _ASYNC_WORKER_SCHEMA:
        worker = {}
    async_scoring = bool(unified_identity or worker) or scheduler.get('async_evaluations') is True
    registered_arms = scheduler.get('arms')
    if not isinstance(registered_arms, dict):
        registered_arms = {}
    epochs = scheduler.get('epochs')
    if type(epochs) is not int or not 5 <= epochs <= 50:
        epochs = 50
    if unified_identity:
        epochs = launch.get('stop_after_epoch', launch.get('epochs', 50))
    updated = finite(scheduler.get('updated_unix'))
    arms = []
    for name in arm_names:
        directory = root / 'runs' / name
        identity, identity_sha = _read_hashed_json(directory / 'identity.json')
        trust = {key: identity.get(key) for key in _CAMPAIGN_IDENTITY_KEYS}
        map_size = identity.get('map_size')
        identity_matches = (
            trust['arm'] == name and trust['trainer_contract'] == _CAMPAIGN_TRAINER
            and _OLD._sha(trust['parent_sha256']) and map_size in (96, 224)
            and all(isinstance(value, str) and value for value in trust.values())
        )
        registration = registered_arms.get(name)
        queue_state = _OLD.public_text(registration.get('status')) if isinstance(registration, dict) else None
        status = read(directory / 'status.json')
        if unified_identity:
            identity_matches = (trust == unified_identity and map_size == launch.get('map_size', 96)
                                and identity.get('total_epochs') == launch.get('epochs', 50)
                                and identity.get('gps_index_sha256') == launch['index_sha256'])
            queue_state = _OLD.public_text(status.get('stage'))
            updated = finite(status.get('updated'))
        public_status = _OLD.public_status(status)
        for key in ('frames', 'samples_per_second'):
            value = finite(status.get(key))
            if value is not None and value >= 0:
                public_status[key] = value
        if identity_matches:
            evaluations = _comparison_evaluations(directory, map_size, epochs=epochs, campaign_identity=trust)
        else:
            evaluations = [dict(epoch=epoch, state='pending', flights=None, index=None)
                           for epoch in range(5, epochs + 1, 5)]
        for row in evaluations:
            row['seen_starts'] = (_campaign_seen_starts(directory, row['epoch'], identity, trust)
                                  if identity_matches else dict(state='pending', goals=None, flights=None))
            if async_scoring:
                row['scoring'] = (_background_score(directory, row, identity_sha, trust, map_size)
                                  if identity_matches else dict(state='pending'))
            if launch.get('fresh_map_encoder') and row.get('scoring', {}).get('state') == 'complete':
                receipt, digest = _read_hashed_json(directory / f"selection-{row['epoch']:03d}.json")
                sealed = read(directory / 'evaluation-jobs' / f"status-{row['epoch']:03d}.json")
                distance = finite(receipt.get('baseline_median_terminal_distance_m'))
                if (digest and sealed.get('selection_sha256') == digest
                        and receipt.get('schema') == 'stella-physical-selection-v1'
                        and distance is not None and distance >= 0):
                    row['baseline_terminal_m'] = distance
        arms.append(dict(name=name, queue_state=queue_state, status=public_status, evaluations=evaluations))
    concurrency = scheduler.get('concurrency')
    if unified_identity:
        concurrency = 1
    result = dict(state=_OLD.public_text(scheduler.get('state')), epochs=epochs,
                  concurrency=concurrency if type(concurrency) is int and 1 <= concurrency <= 4 else None,
                  age_seconds=max(0, time.time() - updated) if updated is not None else None, arms=arms)
    if unified_identity and launch.get('dense_stella'):
        bank = Path(launch['inputs'].get('dense_maps', root / 'dense-maps'))
        progress = read(bank / 'progress.json')
        completed, total = progress.get('completed'), progress.get('total')
        preparation = dict(index_present=(bank / 'index.json').is_file(),
                           originals_index_present=(bank / 'originals-index.json').is_file())
        if type(completed) is int and type(total) is int and 0 <= completed <= total:
            preparation.update(completed=completed, total=total)
        result['map_preparation'] = preparation
        if launch.get('goal_history'):
            reference = Path(launch.get('inputs', {}).get('publication_baseline', root / 'warmstart-preflight'))
            result['reference_before_encoder_reset'] = launch.get('fresh_map_encoder') is True
            result['warm_start'] = _warm_start_progress(reference, launch,
                                                        unified_identity['model_contract'])
    if async_scoring:
        result['training_state'] = (arms[0]['queue_state'] if unified_identity
                                    else _OLD.public_text(scheduler.get('training_state')))
        result['worker'] = (_background_worker(worker, scheduler, arms=arm_names, epochs=epochs)
                            if unified_identity else _background_worker(worker, scheduler))
    return result


CAMPAIGN_SECTION = '''<section>
<h2>Stella recovery training campaign</h2>
<p id="campaign-status">Connecting…</p>
<p id="campaign-maps" hidden></p>
<p id="campaign-warm-start" hidden></p>
<p id="campaign-worker" hidden></p>
<div class="cards" id="campaign-arms"></div>
<h3>Full60 learned-policy simulator flights</h3>
<p class="muted">Every five epochs. Full60 uses development routes. Seen starts use two fixed training routes. Unsafe outcomes are collisions and exits.</p>
<div class="scroll"><table>
<thead><tr id="campaign-columns"></tr></thead>
<tbody id="campaign-results"></tbody>
</table></div></section><hr>'''


CAMPAIGN_SCRIPT = '''
const campaignArmNames = {control: 'Control', jitter: 'Jitter', recovery: 'Recovery', combined: 'Combined'};
const scoringPhaseNames = {full60: 'Full60', training_starts: 'seen starts'};

function campaignProgress(arm, epochs) {
    const status = arm.status;
    const parts = [arm.queue_state?.replaceAll('_', ' ') || 'Waiting for training'];
    if (status.stage && status.stage !== arm.queue_state) parts.push(status.stage.replaceAll('_', ' '));
    if (Number.isInteger(status.epoch)) parts.push('Epoch ' + status.epoch + '/' + epochs);
    if (Number.isInteger(status.last_complete_epoch)) parts.push('Saved ' + status.last_complete_epoch + '/' + epochs);
    if (number(status.samples_per_second)) parts.push(status.samples_per_second.toFixed(1) + ' samples/s');
    return parts.join(' · ');
}

function campaignEvaluationCell(result) {
    const cell = document.createElement('td');
    if (result.state !== 'complete') {
        const state = result.state === 'in progress' ? 'partial' : result.state;
        cell.textContent = (result.scoring ? 'Full60 · ' : '') + state +
            (result.flights === null ? '' : ' · ' + result.flights + '/60 flights');
    } else {
        const score = document.createElement('strong');
        score.textContent = result.index.toFixed(2) + '% index';
        const holds = document.createElement('div');
        holds.textContent = result.baseline_goals + '/20 baseline holds · ' + result.recovery_goals + '/40 recovery holds';
        const safety = document.createElement('div');
        safety.className = 'muted';
        safety.textContent = result.baseline_unsafe + ' baseline unsafe · ' + result.collisions +
            ' collisions · ' + result.exits + ' exits · ' + result.timeouts + ' timeouts';
        if (Number.isFinite(result.baseline_terminal_m)) {
            const distance = document.createElement('div');
            distance.textContent = result.baseline_terminal_m.toFixed(2) + ' m median full-course terminal error';
            cell.append(holds, safety, distance, score);
        } else cell.append(score, holds, safety);
    }
    const seen = document.createElement('div');
    const monitor = result.seen_starts;
    seen.className = 'muted';
    seen.textContent = 'Seen starts · ' + (monitor.state === 'complete'
        ? monitor.goals + '/2 holds'
        : monitor.state === 'partial' ? monitor.flights + '/2 flights recorded' : monitor.state);
    cell.append(seen);
    if (result.scoring) {
        const job = result.scoring;
        const line = document.createElement('div');
        const parts = ['Scoring ' + job.state];
        if (job.state === 'running' && scoringPhaseNames[job.stage]) parts.push(scoringPhaseNames[job.stage]);
        if (job.attempt > 1) parts.push('attempt ' + job.attempt);
        if (job.state === 'running' && job.age_seconds >= 45) parts.push('last update ' + Math.round(job.age_seconds) + 's ago');
        line.textContent = parts.join(' · ');
        if (job.error) line.title = job.error;
        cell.append(line);
    }
    return cell;
}

function campaignWorkerProgress(data) {
    const detail = el('campaign-worker');
    const worker = data.worker;
    detail.hidden = !worker;
    if (!worker) return;
    const parts = ['Checkpoint scoring ' + (worker.state || 'waiting for worker')];
    if (worker.state === 'deferred') parts.push('Waiting for memory pressure to ease');
    if (Number.isInteger(worker.completed)) parts.push(worker.completed + '/' + worker.total + ' checkpoints scored');
    if (worker.state === 'running' && worker.arm) {
        const arm = data.arms.find(candidate => candidate.name === worker.arm);
        const active = arm?.evaluations.find(row => row.epoch === worker.epoch);
        parts.push(campaignArmNames[worker.arm] + ' epoch ' + worker.epoch);
        if (active?.scoring?.stage === 'training_starts') {
            parts.push((active.seen_starts.flights ?? 0) + '/2 seen starts');
        } else if (active) {
            parts.push((active.flights ?? 0) + '/60 Full60 flights');
        }
    }
    if (number(worker.age_seconds)) parts.push('worker updated ' + Math.round(worker.age_seconds) + 's ago');
    detail.textContent = parts.join(' · ');
}

async function refreshCampaign() {
    try {
        const response = await fetch('/api/campaign', {cache: 'no-store'});
        if (!response.ok) throw Error(response.status);
        const data = await response.json();
        const progress = [data.worker ? 'Training ' + (data.training_state?.replaceAll('_', ' ') || 'waiting')
            : data.state || 'Waiting for scheduler'];
        if (data.concurrency !== null) progress.push((data.worker ? 'Learner concurrency ' : 'Concurrency ') + data.concurrency);
        if (data.age_seconds !== null) progress.push('Updated ' + Math.round(data.age_seconds) + 's ago');
        el('campaign-status').textContent = progress.join(' · ');
        const maps = data.map_preparation;
        const mapDetails = el('campaign-maps');
        mapDetails.hidden = !maps;
        if (maps) {
            const parts = ['Dense Stella maps'];
            if (Number.isInteger(maps.completed)) parts.push(maps.completed + '/' + maps.total + ' recordings');
            if (maps.index_present) parts.push('final index saved');
            else if (maps.originals_index_present) parts.push('original routes indexed · final index pending');
            else parts.push('waiting for final index');
            mapDetails.textContent = parts.join(' · ');
        }
        const warmStart = data.warm_start;
        const warmStartDetails = el('campaign-warm-start');
        warmStartDetails.hidden = !warmStart;
        if (warmStart) {
            const parts = [data.reference_before_encoder_reset ? 'Transferred parent before map encoder reset' : 'Epoch 0 warm start'];
            if (warmStart.state === 'complete') {
                parts.push(warmStart.index.toFixed(2) + '% Full60 index',
                    warmStart.baseline_goals + '/20 baseline holds', warmStart.goals + '/60 total holds');
            } else if (warmStart.state === 'pending') {
                parts.push(warmStart.flights + '/60 simulator flights recorded');
            } else parts.push('Full60 result unverified');
            warmStartDetails.textContent = parts.join(' · ');
        }
        campaignWorkerProgress(data);
        const cards = data.arms.map(arm => {
            const card = document.createElement('div');
            card.className = 'card';
            const title = document.createElement('strong');
            title.textContent = campaignArmNames[arm.name];
            const detail = document.createElement('p');
            detail.textContent = campaignProgress(arm, data.epochs);
            card.append(title, detail);
            return card;
        });
        const evaluations = data.arms[0].evaluations.map((evaluation, index) => {
            const row = document.createElement('tr');
            const epoch = document.createElement('th');
            epoch.scope = 'row';
            epoch.textContent = evaluation.epoch;
            row.append(epoch, ...data.arms.map(arm => campaignEvaluationCell(arm.evaluations[index])));
            return row;
        });
        const columns = ['Epoch', ...data.arms.map(arm => campaignArmNames[arm.name])].map(label => {
            const column = document.createElement('th');
            column.scope = 'col';
            column.textContent = label;
            return column;
        });
        el('campaign-columns').replaceChildren(...columns);
        el('campaign-arms').replaceChildren(...cards);
        el('campaign-results').replaceChildren(...evaluations);
    } catch (error) {
        el('campaign-status').textContent = 'Campaign status unavailable. Retrying…';
    }
}
refreshCampaign();
setInterval(refreshCampaign, 5000);
'''


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone targeted recovery</title><style>'''+_OLD._STYLE+'''
.cards{display:flex;gap:20px;flex-wrap:wrap}.card{padding:16px;background:#1b202a;border-radius:8px;flex:1;min-width:240px}.scroll{overflow:auto}
</style><h1>Drone / targeted recovery</h1><p class="muted">Simulator only · unchanged recovery-v2 policy · finish and wall repair demonstrations · strict Studio MPS</p>
<section><h2>Stella map-size comparison</h2><p class="muted">Simulator-only learned-policy Full60 · reference 60.25% (historical sensor profile) · missing evaluations are unscored.</p><p id="comparison-queue">Connecting…</p><div class="cards" id="comparison-arms"></div><div class="scroll"><table><thead><tr><th>Epoch</th><th>96 map index</th><th>224 map index</th></tr></thead><tbody id="comparison-results"></tbody></table></div></section><hr><h2>Previous targeted recovery run</h2><p id="status">Connecting…</p><div class="cards"><div class="card"><strong>Training</strong><p id="training">Waiting…</p></div><div class="card"><strong>Background flight evaluation</strong><p id="evaluation">Waiting…</p></div></div>
<p class="muted">One independent evaluator runs every five epochs while training continues. Shared GPU resources can reduce training speed. The queue is bounded at two snapshots.</p>
<p>Best measured flight checkpoint: <code id="best">Waiting…</code></p><p>Best shared validation checkpoint: <code id="bestval">Waiting…</code></p><p>Latest training checkpoint: <code id="latest">Waiting…</code></p>
<h2>Expert-command error · logarithmic scale</h2><p class="muted">Blue: training · orange: original validation (80 flights) · purple: difficult-route validation (20 flights). Each training flight appears once per epoch; validation stays separate.</p><svg id="loss" viewBox="0 0 1000 280" aria-label="Training and shared validation command error"></svg>
<h2>New repair validation · logarithmic scale</h2><p class="muted">Blue: finish-repair validation (20 flights) · orange: wall-repair validation (20 flights). Full histories stream from local storage without clipping flights.</p><svg id="repairs" viewBox="0 0 1000 280" aria-label="Finish and wall repair validation error"></svg>
<h2>Complete measured flight index</h2><p class="muted">Blue: new complete full60 evaluations · orange: selected epoch-five parent reference at x=0. Partial, failed and pending evaluations have no score.</p><p class="muted">100 means all flights reached and held the goal; the index weights full-route flights 70%, overshoot 15%, and cross-track 15%, with success 100, exit 10, timeout 5, and collision 0.</p><svg id="flight" viewBox="0 0 1000 280" aria-label="Completed flight scores and separate parent reference"></svg>
<div class="scroll"><table><thead><tr><th>Checkpoint</th><th>State</th><th>Flights</th><th>Index</th><th>Navigation</th><th>Recovery</th><th>Collisions</th><th>Exits</th><th>Timeouts</th></tr></thead><tbody id="results"></tbody></table></div>
<script>const el=id=>'''+_OLD._PLOT+'''
function checkpointLabel(value,fallback,kind='latest',parent=false){if(!value||!Number.isInteger(value.epoch))return fallback;let label=(parent?'Parent epoch ':'Epoch ')+value.epoch;if(kind==='flight'&&number(value.index))label+=' · Index '+value.index.toFixed(2);if(kind==='validation'&&number(value.mse))label+=' · Error '+value.mse.toFixed(5);return label}
function cohortLabel(value){return {base:'original validation (80 flights)',hard:'difficult-route validation (20 flights)',finish:'finish-repair validation (20 flights)',wall:'wall-repair validation (20 flights)',train:'training',validation:'validation'}[value]||value||'Current phase'}
async function refreshComparison(){try{const r=await fetch('/api/comparison',{cache:'no-store'});if(!r.ok)throw Error(r.status);const d=await r.json();el('comparison-queue').textContent='Queue: '+(d.queue.training_state||'waiting for queue status')+(d.queue.dataset_state?' · dataset '+d.queue.dataset_state:'')+(d.queue.publication_state?' · archive '+d.queue.publication_state:'')+(d.queue.error?' · '+d.queue.error:'');el('comparison-arms').replaceChildren();for(const arm of d.arms){const card=document.createElement('div');card.className='card';const title=document.createElement('strong');title.textContent=arm.name;const p=document.createElement('p'),s=arm.status;p.textContent=(arm.queue_state||'awaiting queue')+(s.stage?' · '+s.stage:'')+(Number.isInteger(s.epoch)?' · epoch '+s.epoch+'/50':'')+(Number.isInteger(s.last_complete_epoch)?' · saved '+s.last_complete_epoch:'')+(Number.isInteger(s.flights_done)&&Number.isInteger(s.flights_total)?' · '+s.flights_done+'/'+s.flights_total+' flights':'');card.append(title,p);el('comparison-arms').append(card)}el('comparison-results').replaceChildren();for(let i=0;i<10;i++){const tr=document.createElement('tr');for(const text of ['Epoch '+d.arms[0].evaluations[i].epoch,...d.arms.map(a=>{const x=a.evaluations[i];return number(x.index)?x.index.toFixed(2)+'%':x.state+(x.flights===null?'':' · '+x.flights+'/60')})]){const td=document.createElement('td');td.textContent=text;tr.appendChild(td)}el('comparison-results').appendChild(tr)}}catch(error){el('comparison-queue').textContent='Comparison unavailable; retrying…'}}refreshComparison();setInterval(refreshComparison,3000);
async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(r.status);const d=await r.json(),s=d.status;el('status').textContent=(s.run_id||'Targeted run')+' · '+(s.stage||'Starting')+(s.reason?' · '+s.reason:'')+(d.age_seconds===null?'':' · updated '+Math.round(d.age_seconds)+' seconds ago');el('training').textContent='Epoch '+d.training_epoch+' / '+(s.epochs||50)+' · last saved '+d.last_complete_training_epoch+(s.episodes_total?' · '+cohortLabel(s.validation_cohort||s.stage)+': '+(s.episodes_done||0)+'/'+s.episodes_total+' flights':'');el('evaluation').textContent=(d.evaluating_epoch===null?'No evaluator active':'Evaluating epoch '+d.evaluating_epoch+' · '+d.evaluation_flights+'/60 flights')+' · latest complete '+(d.last_complete_evaluation_epoch??'none')+' · '+d.pending_evaluations+' outstanding';el('best').textContent=checkpointLabel(d.selected_best_flight,'No verified selection','flight',Boolean(d.parent&&d.selected_best_flight&&d.parent.checkpoint_sha256===d.selected_best_flight.checkpoint_sha256));el('bestval').textContent=checkpointLabel(d.best_validation,'No saved validation checkpoint','validation');el('latest').textContent=checkpointLabel(d.latest,'No saved checkpoint');plot('loss',d.epochs,['train','base_validation','hard_validation'],true);plot('repairs',d.epochs,['finish_validation','wall_validation'],true);const points=d.evaluations.filter(v=>v.state==='complete').map(v=>({epoch:v.epoch,score:v.index}));if(d.parent)points.unshift({epoch:0,parent_score:d.parent.index,label:'Selected parent epoch 5'});plot('flight',points,['score','parent_score'],false,true);el('results').replaceChildren();for(const row of d.evaluations){const tr=document.createElement('tr');for(const text of['Epoch '+row.epoch,row.state+(row.error?' · '+row.error:''),row.flights+'/60',number(row.index)?row.index.toFixed(2):'—',row.navigation_goals===null?'—':row.navigation_goals+'/20',row.recovery_goals===null?'—':row.recovery_goals+'/40',...['collision','exit','timeout'].map(key=>row.counts?row.counts[key]:'—')]){const td=document.createElement('td');td.textContent=text;tr.appendChild(td)}el('results').appendChild(tr)}}catch(error){el('status').textContent='Dashboard connection unavailable; retrying…'}}refresh();setInterval(refresh,3000);</script></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--comparison-root',type=Path);parser.add_argument('--goalhold-root',type=Path);parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--campaign-root', type=Path, help='Read-only training campaign or unified simulator GPS directory')
    args=parser.parse_args();validate_host(args.host)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':
                page=HTML
                if args.comparison_root is None:
                    page=page[:page.index('<section><h2>Stella map-size comparison')] + page[page.index('<p id="status">'): ]
                    page=page[:page.index('async function refreshComparison()')] + page[page.index('async function refresh(){'): ]
                if args.goalhold_root:
                    section = HTML[HTML.index('<section><h2>Stella map-size comparison'):HTML.index('</section>')+len('</section>')]
                    section = section.replace('Stella map-size comparison', 'Stella goal-hold v2 map comparison')
                    section = section.replace('Simulator-only learned-policy Full60 · reference 60.25% (historical sensor profile) · missing evaluations are unscored.', 'Simulator-only learned-policy Full60 · v2 training data · partial evaluations are unscored. The historical 60.25% figure uses a different sensor profile and is not a direct comparison.')
                    section = section.replace('comparison-', 'goalhold-').replace('<p id="goalhold-queue">', '<p id="goalhold-collection">Connecting…</p><p id="goalhold-queue">')
                    anchor = '<section><h2>Stella map-size comparison' if '<section><h2>Stella map-size comparison' in page else '<p id="status">'
                    page = page.replace(anchor, section + anchor, 1)
                    start, end = HTML.index('async function refreshComparison()'), HTML.index('async function refresh(){')
                    js = HTML[start:end].replace('refreshComparison', 'refreshGoalhold').replace('/api/comparison', '/api/goalhold').replace('comparison-', 'goalhold-')
                    js = js.replace("const d=await r.json();", "const d=await r.json();el('goalhold-collection').textContent='Pipeline: '+(d.pipeline.stage||d.pipeline.state||'waiting')+' · '+d.collection.map(x=>{const p=d.pipeline_splits[x.split]||{};return x.split+': capture '+(p.capture_recorded??'—')+'/'+(p.capture_total??x.expected)+', replay '+(p.replay_recorded??x.completed??'—')+'/'+(p.replay_total??x.expected)+(p.physical_failures?' · failures '+p.physical_failures:'')}).join(' · ');")
                    page = page.replace('async function refresh(){', js + 'async function refresh(){', 1)
                if args.campaign_root:
                    anchor = '<section>' if '<section>' in page else '<p id="status">'
                    page = page.replace(anchor, CAMPAIGN_SECTION + anchor, 1)
                    page = page.replace('</script>', CAMPAIGN_SCRIPT + '</script>', 1)
                body=page.encode();kind='text/html; charset=utf-8'
            elif self.path == '/api/campaign' and args.campaign_root:
                body = json.dumps(campaign_snapshot(args.campaign_root), allow_nan=False).encode()
                kind = 'application/json'
            elif self.path=='/api/goalhold' and args.goalhold_root:body=json.dumps(goalhold_snapshot(args.goalhold_root),allow_nan=False).encode();kind='application/json'
            elif self.path=='/api/comparison' and args.comparison_root:body=json.dumps(comparison_snapshot(args.comparison_root),allow_nan=False).encode();kind='application/json'
            elif self.path=='/api/status':body=json.dumps(snapshot(args.root),allow_nan=False).encode();kind='application/json'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()


if __name__=='__main__':main()
