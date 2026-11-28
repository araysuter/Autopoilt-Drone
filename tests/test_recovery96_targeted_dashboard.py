import importlib.util
import json
from pathlib import Path
import pytest
from drone_nav import recovery96_async_evaluation as queue
from drone_nav import recovery96_evaluation as evaluation
from drone_nav.levit_training import atomic_json,digest

SPEC=importlib.util.spec_from_file_location('targeted_dashboard',Path(__file__).resolve().parents[1]/'scripts'/'recovery96-targeted-dashboard.py')
DASH=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(DASH)


def write(root,name,value):atomic_json(root/name,value)


def fixture(root):
    identity=dict(source_sha256={'recovery96_evaluation.py':'e'*64},dataset_source_hashes={'source':'f'*64},manifests={'base_train':'a'*64})
    write(root,'identity.json',identity)
    write(root,'status.json',dict(epoch=14,last_complete_epoch=13,epochs=50,stage='train',run_id='targeted',evaluation_state={'active_epoch':10}))
    write(root,'epoch-013.json',dict(epoch=13,nas_verified=True,identity_sha256=queue.json_hash(identity),metrics={'train':{'mse':.1},'base_validation':{'mse':.2}}))
    request_path,receipt,result=queue.request_paths(root,10)
    value=dict(queue_contract=queue.QUEUE_CONTRACT,epoch=10,checkpoint_sha256='b'*64,identity_sha256=queue.json_hash(identity),source_sha256=identity['source_sha256'],dataset_source_hashes=identity['dataset_source_hashes'],manifests=identity['manifests'],result=str(result.resolve()))
    write(root,request_path.name,value)
    write(root,receipt.name,dict(state='running',epoch=10,request_sha256=digest(request_path),checkpoint_sha256='b'*64))
    write(root,result.name,dict(flights=[{'status':'success'}]*17))
    return identity,request_path,receipt,result,value


def test_training_and_background_evaluation_epoch_are_independent_no_partial_score(tmp_path):
    fixture(tmp_path);data=DASH.snapshot(tmp_path)
    assert data['training_epoch']==14 and data['last_complete_training_epoch']==13
    assert data['evaluating_epoch']==10 and data['evaluation_flights']==17 and data['pending_evaluations']==1
    assert data['last_complete_evaluation_epoch'] is None and data['evaluations'][0]['index'] is None
    assert data['epochs']==[dict(epoch=13,train=.1,base_validation=.2,hard_validation=None,finish_validation=None,wall_validation=None)]


def test_only_complete_hash_verified_request_result_and_matching_identity_score(tmp_path):
    identity,request,receipt,result,value=fixture(tmp_path)
    raw=dict(contract=evaluation.MODEL_CONTRACT,registration=evaluation.REGISTRATION,purpose=evaluation.PURPOSE,
        split='development',suite='full',sensor_profile='low-drift',role='child',registered_plan=evaluation.evaluation_plan(),
        source_hashes=identity['dataset_source_hashes'],evaluation_source_sha256=identity['source_sha256']['recovery96_evaluation.py'],
        epoch=10,checkpoint_sha256=value['checkpoint_sha256'],complete=True,flights=[{**case,'status':'success'} for case in evaluation.evaluation_plan()])
    write(tmp_path,result.name,raw);state=json.loads(receipt.read_text());state.update(state='complete',nas_verified=True,result_sha256=digest(result));write(tmp_path,receipt.name,state)
    data=DASH.snapshot(tmp_path)
    assert data['evaluations'][0]['index']==pytest.approx(100.) and data['last_complete_evaluation_epoch']==10
    raw['flights'].pop();write(tmp_path,result.name,raw)
    data=DASH.snapshot(tmp_path)
    assert data['evaluations'][0]['state']=='unverified' and data['evaluations'][0]['index'] is None


def test_snapshot_redacts_runtime_paths_and_has_no_mutating_endpoint(tmp_path):
    fixture(tmp_path);write(tmp_path,'status.json',dict(stage='stopped',reason='Failure in /Users/private/checkpoint'))
    serialized=json.dumps(DASH.snapshot(tmp_path));assert '/Users/' not in serialized and '/Volumes/' not in serialized
    for host in ('127.0.0.1','::1','100.110.197.4'):DASH.validate_host(host)
    for host in ('0.0.0.0','8.8.8.8'):
        with pytest.raises(ValueError):DASH.validate_host(host)
    assert 'Background flight evaluation' in DASH.HTML and 'Partial, failed and pending evaluations have no score.' in DASH.HTML
    assert '<script src=' not in DASH.HTML


def test_comparison_retries_choose_furthest_valid_prefix_or_complete(tmp_path):
    arm=tmp_path/'train-map96-50';arm.mkdir()
    sha='a'*64
    write(arm,'epoch-005.json',{'map_size':96,'checkpoint_sha256':sha})
    plan=[{'scenario':scenario,'id':i} for scenario in
          ('baseline','near-goal-overshoot','cross-track-late-correction') for i in range(20)]
    base={'registration':'stella-full60-recovery96-task-v1','epoch':5,'suite':'full',
          'map_size':96,'teacher_used':False,'checkpoint_sha256':sha,'registered_plan':plan,
          'complete':False}
    def result(n, **extra):
        return {**base,'flights':[{**case,'status':'success'} for case in plan[:n]],**extra}
    write(arm,'evaluation-005.json',result(4))
    write(arm,'evaluation-005-retry-001.json',result(6))
    write(arm,'evaluation-005-retry-002.json',result(8,teacher_used=True))
    row=DASH.comparison_snapshot(tmp_path)['arms'][0]['evaluations'][0]
    assert row['state']=='in progress' and row['flights']==6 and row['index'] is None
    write(arm,'evaluation-005-retry-003.json',result(60,complete=True,score_percent=100.))
    row=DASH.comparison_snapshot(tmp_path)['arms'][0]['evaluations'][0]
    assert row['state']=='complete' and row['flights']==60 and row['index']==pytest.approx(100.)
    write(arm,'evaluation-005-retry-003.json',result(60,complete=True,score_percent=99.))
    row=DASH.comparison_snapshot(tmp_path)['arms'][0]['evaluations'][0]
    assert row['state']=='in progress' and row['flights']==6 and row['index'] is None


def test_parallel_partial_allows_only_ordered_unique_registered_subsequence(tmp_path):
    arm=tmp_path/'train-map96-50';arm.mkdir();sha='b'*64
    write(arm,'epoch-005.json',{'map_size':96,'checkpoint_sha256':sha})
    plan=[{'scenario':s,'id':i} for s in
          ('baseline','near-goal-overshoot','cross-track-late-correction') for i in range(20)]
    base={'registration':'stella-full60-recovery96-task-v1','epoch':5,'suite':'full',
          'map_size':96,'teacher_used':False,'checkpoint_sha256':sha,'registered_plan':plan,
          'complete':False,'evaluation_workers':3}
    def result(indices, **kw):
        return {**base,'flights':[{**plan[i],'status':'success'} for i in indices],**kw}
    def row(): return DASH.comparison_snapshot(tmp_path)['arms'][0]['evaluations'][0]
    write(arm,'evaluation-005.json',result([0,2])); assert row()['flights']==2 and row()['index'] is None
    write(arm,'evaluation-005.json',result([0,2],evaluation_workers=1)); assert row()['state']=='unverified'
    write(arm,'evaluation-005.json',result([0,1],evaluation_workers=1)); assert row()['flights']==2 and row()['index'] is None
    write(arm,'evaluation-005.json',result(list(range(60)),evaluation_workers=1,complete=True,score_percent=100)); assert row()['index']==pytest.approx(100)
    write(arm,'evaluation-005.json',result([0,2],evaluation_workers=5)); assert row()['state']=='unverified'
    write(arm,'evaluation-005.json',result([2,0])); assert row()['state']=='unverified'
    write(arm,'evaluation-005.json',result([0,0])); assert row()['state']=='unverified'
    write(arm,'evaluation-005.json',result([0,2],complete=True,score_percent=100)); assert row()['index'] is None
    write(arm,'evaluation-005.json',result(list(range(60)),complete=True,score_percent=100)); assert row()['index']==pytest.approx(100)


def test_goalhold_view_tracks_isolated_collection_and_requires_v2_identity(tmp_path):
    arm=tmp_path/'train-map96-50';arm.mkdir();sha='c'*64
    collection=tmp_path/'collection'/'train';collection.mkdir(parents=True)
    write(collection,'manifest.json',{'status':'collecting','episodes':[{},{}],'failures':[{}]})
    write(tmp_path,'pipeline-status.json',{'stage':'replay','split':'train','splits':{'train':{'capture_recorded':5,'capture_total':203,'replay_recorded':2,'replay_total':203,'physical_failures':['case']}}})
    write(arm,'epoch-005.json',{'map_size':96,'checkpoint_sha256':sha})
    plan=[{'scenario':s,'id':i} for s in ('baseline','near-goal-overshoot','cross-track-late-correction') for i in range(20)]
    raw={'registration':'stella-full60-recovery96-task-v1','epoch':5,'suite':'full',
         'map_size':96,'teacher_used':False,'checkpoint_sha256':sha,'registered_plan':plan,
         'complete':True,'score_percent':100.,'flights':[{**p,'status':'success'} for p in plan]}
    write(arm,'evaluation-005.json',raw)
    result=DASH.goalhold_snapshot(tmp_path)
    assert result['pipeline']['stage']=='replay' and result['collection'][0]['completed']==2
    assert result['pipeline_splits']['train']['capture_recorded']==5 and result['pipeline_splits']['train']['replay_recorded']==2 and result['pipeline_splits']['train']['physical_failures']==1
    assert result['collection'][0]['failures']==1 and result['collection'][1]['completed'] is None
    assert result['arms'][0]['evaluations'][0]['index'] is None and result['reference_percent'] is None
    write(arm,'identity.json',{'dataset_contract':'catalog-stella-goalhold-velocity-v2'})
    result=DASH.goalhold_snapshot(tmp_path)
    assert result['arms'][0]['evaluations'][0]['index']==pytest.approx(100.)


def test_campaign_dashboard_reports_only_verified_flights_from_each_arm(tmp_path):
    jitter = tmp_path / 'runs' / 'jitter'
    jitter.mkdir(parents=True)
    identity = dict(arm='jitter', trainer_contract='catalog-stella-four-arm-expert-replay-tbptt-v1',
                    map_size=96, model_contract='map96', parent_sha256='a' * 64,
                    dataset_contract='catalog-stella-goalhold-velocity-v2')
    plan = evaluation.evaluation_plan('full')
    result = dict(registration='stella-full60-recovery96-task-v1', suite='full', split='development',
                  map_size=96, model_contract='map96', teacher_used=False, simulator_only=True,
                  epoch=5, checkpoint_sha256='b' * 64, registered_plan=plan,
                  outcome_points=evaluation.OUTCOME_POINTS, complete=False,
                  evaluation_workers=2)
    flights = [{**case, 'status': 'success'} for case in plan]
    first_baseline = next(i for i, case in enumerate(plan) if case['scenario'] == 'baseline')
    first_recovery = next(i for i, case in enumerate(plan) if case['scenario'] != 'baseline')
    flights[first_baseline]['status'] = 'collision'
    flights[first_recovery]['status'] = 'exit'
    recovery_weight = .15
    score = 100 * (.7 * 19 / 20 + recovery_weight * 19.1 / 20 + recovery_weight)

    write(tmp_path, 'status.json', dict(schema='goalhold-training-campaign-v1', concurrency=2, epochs=50,
        state='running', arms={'jitter': dict(status='running', log='/private/jitter.log', output='/private/path')}))
    write(jitter, 'status.json', dict(stage='evaluating', epoch=5, last_complete_epoch=5, samples_per_second=77))
    write(jitter, 'identity.json', identity)
    write(jitter, 'epoch-005.json', dict(identity, epoch=5, checkpoint_sha256='b' * 64))
    write(jitter, 'evaluation-005.json', dict(result, flights=flights[:8]))

    snapshot = DASH.campaign_snapshot(tmp_path)
    arm = snapshot['arms'][1]
    assert [entry['name'] for entry in snapshot['arms']] == ['control', 'jitter', 'recovery', 'combined']
    assert snapshot['concurrency'] == 2 and snapshot['epochs'] == 50
    assert arm['queue_state'] == 'running' and arm['status']['samples_per_second'] == 77
    assert arm['evaluations'][0] == dict(epoch=5, state='in progress', flights=8, index=None,
                                        seen_starts=dict(state='pending', goals=None, flights=None))
    assert arm['evaluations'][-1]['epoch'] == 50
    assert '/private/' not in json.dumps(snapshot)
    assert snapshot['arms'][0]['evaluations'][0]['state'] == 'pending'

    write(jitter, 'evaluation-005-retry-001.json', dict(result, flights=flights, complete=True, score_percent=score))
    row = DASH.campaign_snapshot(tmp_path)['arms'][1]['evaluations'][0]
    assert row['state'] == 'complete' and row['index'] == pytest.approx(score)
    assert (row['baseline_goals'], row['baseline_unsafe'], row['recovery_goals']) == (19, 1, 39)
    assert (row['collisions'], row['exits'], row['timeouts']) == (1, 1, 0)

    write(jitter, 'epoch-005.json', dict(identity, arm='control', epoch=5, checkpoint_sha256='b' * 64))
    assert DASH.campaign_snapshot(tmp_path)['arms'][1]['evaluations'][0]['index'] is None


def test_seen_start_monitor_checks_checkpoint_catalog_and_training_manifest(tmp_path):
    run = tmp_path / 'runs' / 'control'
    run.mkdir(parents=True)
    trust = dict(arm='control', trainer_contract='catalog-stella-four-arm-expert-replay-tbptt-v1',
                 model_contract='map96', parent_sha256='a' * 64,
                 dataset_contract='catalog-stella-goalhold-velocity-v2')
    write(run, 'identity.json', dict(trust, map_size=96, catalog_sha256='c' * 64, manifests={'train': 'd' * 64}))
    receipt = dict(trust, epoch=5, map_size=96, checkpoint_sha256='b' * 64)
    write(run, 'epoch-005.json', receipt)
    routes = ['base_train-1840000-train-00-baseline', 'base_train-1840001-train-01-baseline']
    monitor = dict(schema='repair4-train-monitor-v1', split='train', launch='exact', map_size=96, epoch=5,
                   checkpoint_sha256='b' * 64, catalog_sha256='c' * 64, manifest_sha256='d' * 64,
                   simulator_only=True, teacher_used=False, route_ids=routes)
    flights = {route: dict(route_id=route, launch='exact', split='train', status='timeout',
                           controls=1, trace=[{'private': '/tmp/train-trace'}]) for route in routes}

    def row():
        return DASH.campaign_snapshot(tmp_path)['arms'][0]['evaluations'][0]

    write(run, 'train-flights-005.json', dict(monitor, flights={routes[0]: flights[routes[0]]}, complete=False))
    assert row()['seen_starts'] == dict(state='partial', goals=None, flights=1)
    write(run, 'train-flights-005.json', dict(monitor, flights=flights, complete=True))
    assert row()['seen_starts'] == dict(state='complete', goals=0, flights=2)
    flights[routes[1]]['status'] = 'success'
    write(run, 'train-flights-005.json', dict(monitor, flights=flights, complete=True))
    completed = row()
    assert completed['seen_starts'] == dict(state='complete', goals=1, flights=2)
    assert completed['index'] is None
    assert '/tmp/train-trace' not in json.dumps(completed)

    write(run, 'train-flights-005.json', dict(monitor, flights=flights, complete=True, manifest_sha256='1' * 64))
    assert row()['seen_starts']['state'] == 'unverified'
    write(run, 'train-flights-005.json', dict(monitor, flights=flights, complete=True))
    write(run, 'epoch-005.json', dict(receipt, checkpoint_sha256='2' * 64))
    assert row()['seen_starts'] == dict(state='unverified', goals=None, flights=None)


def test_unified_campaign_reports_epoch_150_and_requires_matching_launch_identity(tmp_path):
    from drone_nav import dense_stella

    run = tmp_path / 'runs' / 'combined'
    jobs = run / 'evaluation-jobs'
    jobs.mkdir(parents=True)
    launch = dict(epochs=150, map_size=96, parent_sha256='a' * 64, index_sha256='d' * 64,
                  dense_stella=True, goal_velocity=True, goal_history=True, inputs={'data': '/private/data'})
    write(tmp_path, 'launch.json', launch)
    bank = tmp_path / 'dense-maps'
    bank.mkdir()
    write(bank, 'progress.json', dict(completed=363, total=363, last_route='private-route'))
    (bank / 'originals-index.json').touch()
    snapshot = DASH.campaign_snapshot(tmp_path)
    assert snapshot['epochs'] == 150
    assert [arm['name'] for arm in snapshot['arms']] == ['combined']
    assert [row['epoch'] for row in snapshot['arms'][0]['evaluations']] == list(range(5, 151, 5))
    assert '/private/' not in json.dumps(snapshot)
    assert snapshot['map_preparation'] == dict(index_present=False, originals_index_present=True,
                                                completed=363, total=363)

    trust = dict(arm='combined', trainer_contract=dense_stella.HISTORY_TRAINER_CONTRACT,
                 dataset_contract=dense_stella.HISTORY_DATA_CONTRACT, model_contract=dense_stella.HISTORY_MODEL_CONTRACT,
                 parent_sha256=launch['parent_sha256'])
    identity = dict(trust, map_size=96, total_epochs=150, gps_index_sha256=launch['index_sha256'])
    checkpoint = dict(epoch=150, arm='combined', checkpoint_sha256='b' * 64)
    write(run, 'identity.json', identity)
    write(run, 'epoch-150.json', {**trust, **checkpoint, 'map_size': 96})
    write(run, 'status.json', dict(stage='weights_complete', last_complete_epoch=150, epochs=150))
    write(tmp_path, 'async-flights.json', dict(schema='stella-repair-async-worker-v1', state='running',
        arm='combined', epoch=150, completed=29, total=30))
    write(jobs, 'epoch-150.json', dict(checkpoint, schema='stella-repair-full60-job-v1',
        registration='stella-full60-recovery96-task-v1', identity_sha256=digest(run / 'identity.json'),
        receipt_sha256=digest(run / 'epoch-150.json'), run_root=str(run), path=str(run / 'epoch-150.pt')))
    write(jobs, 'status-150.json', dict(checkpoint, schema='stella-repair-flight-status-v1',
        job_sha256=digest(jobs / 'epoch-150.json'), state='running', stage='full60'))
    (bank / 'index.json').touch()

    snapshot = DASH.campaign_snapshot(tmp_path)
    assert snapshot['map_preparation']['index_present'] is True
    assert snapshot['training_state'] == 'weights_complete'
    assert snapshot['arms'][0]['status']['last_complete_epoch'] == 150
    assert snapshot['worker'] == dict(state='running', arm='combined', epoch=150, completed=29, total=30)
    assert snapshot['arms'][0]['evaluations'][-1]['scoring'] == dict(state='running', stage='full60')
    plan = evaluation.evaluation_plan('full')
    write(run, 'evaluation-150.json', dict(epoch=150, checkpoint_sha256=checkpoint['checkpoint_sha256'],
        registration='stella-full60-recovery96-task-v1', suite='full', split='development', map_size=96,
        model_contract=trust['model_contract'], teacher_used=False, simulator_only=True, complete=True,
        registered_plan=plan, outcome_points=evaluation.OUTCOME_POINTS, score_percent=100.,
        flights=[dict(case, status='success') for case in plan]))
    assert DASH.campaign_snapshot(tmp_path)['arms'][0]['evaluations'][-1]['index'] == 100.
    write(tmp_path, 'launch.json', dict(launch, index_sha256='e' * 64))
    assert DASH.campaign_snapshot(tmp_path)['arms'][0]['evaluations'][-1]['scoring'] == dict(state='pending')


def test_unified_campaign_verifies_and_caches_epoch_zero_result(tmp_path, monkeypatch):
    from drone_nav import dense_warmstart_preflight as probe

    catalog = tmp_path / 'catalog.json'
    data = tmp_path / 'data'
    (data / 'train').mkdir(parents=True)
    manifest = data / 'train' / 'manifest.json'
    write(manifest.parent, manifest.name, dict(camera={}, stella={}))
    write(tmp_path, 'launch.json', dict(epochs=150, parent_sha256=probe.PARENT_SHA256, index_sha256='d' * 64,
        dense_stella=True, goal_velocity=True, goal_history=True, inputs={'data': str(data), 'catalog': str(catalog)}))
    plan = evaluation.evaluation_plan('full')
    routes = [dict(seed=c['seed'], family=c['family'], id=c['layout_id'], split='development')
              for c in plan if c['scenario'] == 'baseline']
    write(tmp_path, catalog.name, dict(routes=routes))
    monkeypatch.setattr(probe, 'reviewed_geometry', lambda _: None)
    out = tmp_path / 'warmstart-preflight'
    out.mkdir()
    write(out, 'receipt.json', dict(schema='joint-warmstart-simulator-preflight-v1', stage='warm start', epoch=0,
        optimizer_steps=0, registration=probe.REGISTRATION, split='development', simulator_only=True,
        teacher_used=False, device='mps', parent_sha256=probe.PARENT_SHA256, partial=True,
        mapper_config=probe.dense_stella.DENSE_CONFIG, model={'model_contract': probe.dense_stella.HISTORY_MODEL_CONTRACT},
        catalog_sha256=digest(catalog), train_manifest_sha256=digest(manifest), engine_identity={}, camera={},
        source_sha256={'dense_warmstart_preflight.py': digest(Path(probe.__file__))}))
    receipt_sha = digest(out / 'receipt.json')
    for route_id, case in probe.select_cases(routes, 20, None, probe.SCENARIOS):
        trace = [dict(step=0, timestamp=0., tracking_status='lost', action=[0., 0., 0.],
                      post_action_privileged_diagnostic=dict(timestamp=.05, world_position=[0., 0., 0.],
                                                             success=True, collision=False))]
        write(out, case['episode_id'] + '.json', dict(case, route_id=route_id, epoch=0, trace=trace,
                                                     status='success', receipt_sha256=receipt_sha))
    def snapshot():
        return DASH.campaign_snapshot(tmp_path)['warm_start']

    assert snapshot() == dict(state='pending', flights=60, total=60)
    probe.complete_report(out, routes, receipt_sha)
    assert snapshot() == dict(state='complete', flights=60, total=60, index=100., baseline_goals=20, goals=60)
    hits = DASH._verified_warm_start.cache_info().hits
    assert snapshot()['index'] == 100.
    assert DASH._verified_warm_start.cache_info().hits == hits + 1
    trace_path = out / (plan[0]['episode_id'] + '.json')
    trace_path.write_text(trace_path.read_text() + '\n')
    assert snapshot() == dict(state='unverified', total=60)
    report = out / 'warmstart-full60.json'
    tampered = json.loads(report.read_text())
    write(out, report.name, dict(tampered, receipt_sha256='f' * 64))
    assert snapshot() == dict(state='unverified', total=60)


def test_background_score_tracks_queue_worker_and_learner_independently(tmp_path):
    run = tmp_path / 'runs' / 'control'
    jobs = run / 'evaluation-jobs'
    jobs.mkdir(parents=True)
    trust = dict(arm='control', trainer_contract='catalog-stella-four-arm-expert-replay-tbptt-v1',
                 model_contract='map96', parent_sha256='a' * 64,
                 dataset_contract='catalog-stella-goalhold-velocity-v2')
    checkpoint = dict(epoch=5, arm='control', checkpoint_sha256='b' * 64)
    write(run, 'identity.json', dict(trust, map_size=96))
    write(run, 'epoch-005.json', dict(trust, epoch=5, checkpoint_sha256=checkpoint['checkpoint_sha256'], map_size=96))
    write(run, 'status.json', dict(stage='train', epoch=7, last_complete_epoch=6))
    write(tmp_path, 'status.json', dict(schema='goalhold-training-campaign-v1', epochs=50, concurrency=1,
        async_evaluations=True, state='running', evaluation_state='running', training_state='running',
        arms={'control': {'status': 'running'}}))
    write(tmp_path, 'async-flights.json', dict(schema='stella-repair-async-worker-v1',
        state='running', arm='control', epoch=5, completed=0, total=40))

    def score():
        return DASH.campaign_snapshot(tmp_path)['arms'][0]['evaluations'][0]['scoring']

    assert score() == {'state': 'pending'}
    write(jobs, 'epoch-005.json', dict(checkpoint, schema='stella-repair-full60-job-v1',
        registration='stella-full60-recovery96-task-v1', identity_sha256=digest(run / 'identity.json'),
        receipt_sha256=digest(run / 'epoch-005.json'), run_root=str(run), path=str(run / 'epoch-005.pt')))
    assert score() == {'state': 'queued'}
    report = dict(checkpoint, schema='stella-repair-flight-status-v1',
                  job_sha256=digest(jobs / 'epoch-005.json'), attempt=2)
    write(jobs, 'status-005.json', dict(report, state='running', stage='full60'))
    snapshot = DASH.campaign_snapshot(tmp_path)
    assert snapshot['training_state'] == 'running'
    assert snapshot['arms'][0]['status']['epoch'] == 7
    assert snapshot['worker'] == dict(state='running', arm='control', epoch=5, completed=0, total=40)
    assert score() == dict(state='running', stage='full60', attempt=2)

    write(jobs, 'status-005.json', dict(report, state='failed', stage='full60', error='file /private/path missing'))
    assert score() == dict(state='failed', stage='full60', attempt=2, error='Details are available in local logs.')
    write(jobs, 'status-005.json', dict(report, state='complete', stage='complete'))
    assert score() == {'state': 'unverified'}
    row = dict(epoch=5, state='complete', seen_starts=dict(state='complete'))
    assert DASH._background_score(run, row, digest(run / 'identity.json'), trust, 96)['state'] == 'complete'

    write(jobs, 'status-005.json', dict(report, state='running', stage='full60', job_sha256='d' * 64))
    assert score() == {'state': 'unverified'}

    write(tmp_path, 'status.json', dict(schema='goalhold-training-campaign-v1', epochs=50, concurrency=1,
        async_evaluations=True, state='running', evaluation_state='deferred', training_state='running'))
    deferred = DASH.campaign_snapshot(tmp_path)
    assert deferred['worker']['state'] == 'deferred'
    assert deferred['training_state'] == 'running'
