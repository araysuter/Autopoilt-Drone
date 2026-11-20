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
