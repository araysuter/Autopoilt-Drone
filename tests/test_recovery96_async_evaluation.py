import json
import time
from pathlib import Path
import pytest
from drone_nav import recovery96_async_evaluation as queue
from drone_nav.levit_training import atomic_json, digest


def identity():return dict(source_sha256={'recovery96_evaluation.py':'eval'},manifests={'base_train':'data'},dataset_source_hashes={'core':'source'})


def setup_request(tmp_path,monkeypatch,epoch=5):
    monkeypatch.setattr(queue,'mirror_file',lambda path,nas:digest(path))
    checkpoint=tmp_path/f'epoch-{epoch:03d}.pt';checkpoint.write_bytes(b'immutable')
    return queue.enqueue(tmp_path,checkpoint,epoch,identity(),deadline_unix=time.time()+100,nas=tmp_path/'nas')


def test_request_pins_snapshot_source_data_and_rejects_changed_reenqueue(tmp_path,monkeypatch):
    request=setup_request(tmp_path,monkeypatch);value=json.loads(request.read_text())
    assert value['checkpoint_sha256']==digest(tmp_path/'epoch-005.pt')
    assert value['identity_sha256']==queue.json_hash(identity()) and value['manifests']==identity()['manifests']
    with pytest.raises(ValueError):queue.enqueue(tmp_path,tmp_path/'epoch-005.pt',6,identity(),deadline_unix=time.time()+100,nas=tmp_path)
    with pytest.raises(ValueError):queue.enqueue(tmp_path,tmp_path/'epoch-005.pt',5,{**identity(),'manifests':{}},deadline_unix=value['deadline_unix'],nas=tmp_path/'nas')


class Process:
    def __init__(self):self.code=None;self.terminated=False
    def poll(self):return self.code
    def terminate(self):self.terminated=True;self.code=-15
    def wait(self,timeout):return self.code


def test_one_worker_and_bounded_backlog_training_can_poll_without_waiting(tmp_path,monkeypatch):
    setup_request(tmp_path,monkeypatch,5);setup_request(tmp_path,monkeypatch,10)
    launches=[];process=Process()
    def launch(*args,**kwargs):launches.append(args);return process
    runner=queue.EvaluatorQueue(tmp_path,deadline_unix=time.time()+100,launch=launch)
    assert runner.poll()['pending']==2
    for _ in range(10):assert runner.poll()['active_epoch']==5
    assert len(launches)==1
    runner.abort_pending('test bounded shutdown')
    assert process.terminated and runner.snapshot()['pending']==0
    for _,receipt in runner.inventory():assert receipt['state']=='aborted'


def test_worker_crash_is_terminal_never_success_or_silent_retry(tmp_path,monkeypatch):
    request=setup_request(tmp_path,monkeypatch);process=Process()
    runner=queue.EvaluatorQueue(tmp_path,deadline_unix=time.time()+100,launch=lambda *a,**k:process)
    runner.poll();process.code=-9
    with pytest.raises(RuntimeError,match='failed'):runner.poll()
    _,receipt,_=queue.request_paths(tmp_path,5)
    value=json.loads(receipt.read_text())
    assert value['state']=='failed' and 'without terminal receipt' in value['error']
    with pytest.raises(ValueError,match='not complete'):queue.verified_result(request)


def test_orphan_worker_requires_review_and_preserves_receipt(tmp_path,monkeypatch):
    setup_request(tmp_path,monkeypatch);_,receipt,_=queue.request_paths(tmp_path,5)
    value=json.loads(receipt.read_text());value.update(state='running',pid=1234);atomic_json(receipt,value)
    runner=queue.EvaluatorQueue(tmp_path,deadline_unix=time.time()+100)
    with pytest.raises(RuntimeError,match='Orphaned'):runner.poll()
    assert json.loads(receipt.read_text())['state']=='running'


def test_completed_receipt_cannot_promote_partial_result(tmp_path,monkeypatch):
    request=setup_request(tmp_path,monkeypatch);_,receipt,result=queue.request_paths(tmp_path,5)
    result.write_text('{}');value=json.loads(receipt.read_text());value.update(state='complete',nas_verified=True,result_sha256=digest(result));atomic_json(receipt,value)
    with pytest.raises(ValueError,match='registration differs'):queue.verified_result(request)


def test_complete_full60_verified_source_and_receipt_are_required_for_selection(tmp_path,monkeypatch):
    from drone_nav import recovery96_evaluation as evaluation
    request=setup_request(tmp_path,monkeypatch);value=json.loads(request.read_text())
    _,receipt,result=queue.request_paths(tmp_path,5)
    payload=dict(contract=evaluation.MODEL_CONTRACT,registration=evaluation.REGISTRATION,purpose=evaluation.PURPOSE,
        split='development',suite='full',sensor_profile='low-drift',role='child',registered_plan=evaluation.evaluation_plan(),
        source_hashes=value['dataset_source_hashes'],evaluation_source_sha256=value['source_sha256']['recovery96_evaluation.py'],
        epoch=5,checkpoint_sha256=value['checkpoint_sha256'],complete=True,
        flights=[{**case,'status':'success'} for case in evaluation.evaluation_plan()])
    atomic_json(result,payload);state=json.loads(receipt.read_text());state.update(state='complete',nas_verified=True,result_sha256=digest(result));atomic_json(receipt,state)
    summary=queue.verified_result(request)
    assert summary['selectable'] and summary['flights']==60 and summary['score']==pytest.approx(1.)
    payload['flights'].pop();atomic_json(result,payload)
    with pytest.raises(ValueError,match='hash differs'):queue.verified_result(request)
    state['result_sha256']=digest(result);atomic_json(receipt,state)
    with pytest.raises(ValueError,match='False complete'):queue.verified_result(request)


def test_restarted_trainer_cleanup_cannot_relabel_or_kill_foreign_worker(tmp_path,monkeypatch):
    setup_request(tmp_path,monkeypatch);_,receipt,_=queue.request_paths(tmp_path,5)
    value=json.loads(receipt.read_text());value.update(state='running',pid=1234);atomic_json(receipt,value)
    runner=queue.EvaluatorQueue(tmp_path,deadline_unix=time.time()+100)
    with pytest.raises(RuntimeError,match='preserved unchanged'):runner.abort_pending('trainer stopped')
    assert json.loads(receipt.read_text())==value


def test_stale_lock_cleanup_requires_proven_missing_pid_and_records_action(tmp_path,monkeypatch):
    setup_request(tmp_path,monkeypatch);lock=tmp_path/'evaluation-worker.lock';lock.write_text('1234')
    def absent(pid,signal):raise ProcessLookupError()
    monkeypatch.setattr(queue.os,'kill',absent)
    process=Process();runner=queue.EvaluatorQueue(tmp_path,deadline_unix=time.time()+100,launch=lambda *a,**k:process)
    runner.poll()
    assert not lock.exists() and len(list(tmp_path.glob('evaluation-stale-lock-*.json')))==1
    runner.abort_pending('test shutdown')


def test_live_foreign_lock_and_excess_backlog_are_refused(tmp_path,monkeypatch):
    setup_request(tmp_path,monkeypatch);lock=tmp_path/'evaluation-worker.lock';lock.write_text('1234')
    monkeypatch.setattr(queue.os,'kill',lambda *args:None)
    runner=queue.EvaluatorQueue(tmp_path,deadline_unix=time.time()+100)
    with pytest.raises(RuntimeError,match='Live foreign'):runner.poll()
    assert lock.read_text()=='1234'
    lock.unlink();setup_request(tmp_path,monkeypatch,10);setup_request(tmp_path,monkeypatch,15)
    with pytest.raises(RuntimeError,match='backlog exceeds'):runner.poll()
