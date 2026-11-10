"""Durable bounded flight evaluation for immutable targeted-training snapshots.

The subprocess owns its MPS model and RNG. It never writes a learner checkpoint.
A queued or partial evaluation is never eligible for model selection.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from .levit_training import atomic_json, digest
from .velocity_training import mirror_file, verified_nas_path

QUEUE_CONTRACT = 'recovery96-immutable-full60-background-v1'
TERMINAL = ('complete', 'failed', 'aborted-budget', 'aborted')


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def request_paths(output, epoch):
    root = Path(output)
    stem = f'evaluation-{epoch:03d}'
    return root/(stem+'.request.json'), root/(stem+'.receipt.json'), root/(stem+'.json')


def enqueue(output, checkpoint, epoch, identity, *, deadline_unix, nas):
    if type(epoch) is not int or epoch < 1 or epoch % 5:
        raise ValueError('Registered every-five-epoch snapshot required')
    if not math.isfinite(deadline_unix) or deadline_unix <= time.time():
        raise ValueError('Evaluation requires remaining overall budget')
    checkpoint = Path(checkpoint).resolve()
    checksum = digest(checkpoint)
    request, receipt, result = request_paths(output, epoch)
    value = dict(queue_contract=QUEUE_CONTRACT, epoch=epoch, checkpoint=str(checkpoint),
                 checkpoint_sha256=checksum, identity_sha256=json_hash(identity),
                 source_sha256=identity['source_sha256'], manifests=identity['manifests'],
                 dataset_source_hashes=identity['dataset_source_hashes'],
                 evaluation_suite='full60', sensor_profile='low-drift',
                 deadline_unix=deadline_unix, nas=str(nas), result=str(result.resolve()))
    if request.exists():
        if json.loads(request.read_text()) != value:
            raise ValueError('Immutable evaluation request differs')
        return request
    if receipt.exists() or result.exists():
        raise ValueError('Preserve existing evaluation artifacts')
    atomic_json(request, value)
    mirror_file(request, nas)
    atomic_json(receipt, dict(state='queued', request_sha256=digest(request), epoch=epoch,
                              checkpoint_sha256=checksum, queued_unix=time.time()))
    return request


def verified_result(request):
    from .recovery96_evaluation import summary
    request = Path(request); value = json.loads(request.read_text())
    _, receipt_path, _ = request_paths(request.parent, value['epoch'])
    receipt = json.loads(receipt_path.read_text())
    if (value.get('queue_contract') != QUEUE_CONTRACT or receipt.get('state') != 'complete'
            or receipt.get('nas_verified') is not True or receipt.get('checkpoint_sha256') != value['checkpoint_sha256']
            or receipt.get('request_sha256') != digest(request)):
        raise ValueError('Evaluation is not complete and registered')
    result_path = Path(value['result'])
    if receipt.get('result_sha256') != digest(result_path):
        raise ValueError('Completed result hash differs')
    result = json.loads(result_path.read_text())
    if (result.get('checkpoint_sha256') != value['checkpoint_sha256']
            or result.get('epoch') != value['epoch'] or result.get('suite') != 'full'
            or result.get('sensor_profile') != 'low-drift' or result.get('role') != 'child'
            or result.get('source_hashes') != value['dataset_source_hashes']
            or result.get('evaluation_source_sha256') != value['source_sha256']['recovery96_evaluation.py']):
        raise ValueError('Flight result source/checkpoint/registration differs')
    result_summary = summary(result)
    if not result_summary['selectable']:
        raise ValueError('Partial or invalid full60 result cannot be selected')
    return result_summary


def worker(request):
    request = Path(request).resolve(); value = json.loads(request.read_text())
    _, receipt, _ = request_paths(request.parent, value['epoch'])
    if value.get('queue_contract') != QUEUE_CONTRACT:
        raise ValueError('Unknown evaluation queue contract')
    original = json.loads(receipt.read_text())
    if original.get('state') != 'queued' or original.get('request_sha256') != digest(request):
        raise ValueError('Worker requires registered queued request')
    # One shared run lock also protects against duplicate manually started workers.
    lock = request.parent/'evaluation-worker.lock'
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(descriptor, str(os.getpid()).encode()); os.close(descriptor)
    state = dict(original, state='running', pid=os.getpid(), started_unix=time.time())
    atomic_json(receipt, state)
    try:
        remaining = value['deadline_unix']-time.time()
        if remaining <= 0:
            raise TimeoutError('Overall training/evaluation budget expired')
        import torch
        from .velocity_training import strict_mps
        from .recovery96_evaluation import evaluate
        from .recovery96_targeted_training import source_identity
        strict_mps(); torch.mps.set_per_process_memory_fraction(.15); torch.set_num_threads(2)
        if source_identity() != value['source_sha256']:
            raise ValueError('Pinned evaluator source changed')
        checkpoint = Path(value['checkpoint'])
        if digest(checkpoint) != value['checkpoint_sha256']:
            raise ValueError('Immutable evaluation checkpoint changed')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if json_hash(saved.get('identity')) != value['identity_sha256'] or saved.get('epoch') != value['epoch']:
            raise ValueError('Checkpoint identity differs from request')
        del saved
        evaluate(value['result'], checkpoint, min(1800., remaining), suite='full', sensor_profile='low-drift')
        if digest(checkpoint) != value['checkpoint_sha256'] or source_identity() != value['source_sha256']:
            raise ValueError('Checkpoint/source changed during evaluation')
        # Completeness is checked before publishing a terminal successful receipt.
        from .recovery96_evaluation import summary
        result = json.loads(Path(value['result']).read_text())
        if not summary(result)['selectable']:
            raise RuntimeError('Full60 evaluation ended partial or invalid')
        nas = verified_nas_path(Path(value['nas']))
        result_sha = mirror_file(Path(value['result']), nas)
        state.update(state='complete', result_sha256=result_sha, finished_unix=time.time(), nas_verified=True)
        # Publish the complete local receipt only after its identical NAS version
        # is durable. Readers cannot select an in-between successful result.
        staging = receipt.parent/'.evaluation-receipts'/receipt.name
        staging.parent.mkdir(exist_ok=True)
        atomic_json(staging, state); mirror_file(staging, nas)
        atomic_json(receipt, state)
        verified_result(request)
    except BaseException as error:
        state.update(state='aborted-budget' if isinstance(error, TimeoutError) else 'failed',
                     error=f'{type(error).__name__}: {error}', finished_unix=time.time())
        atomic_json(receipt, state)
        # Preserve partial output and failure receipts on NAS when storage is healthy.
        try:
            if Path(value['result']).exists(): mirror_file(Path(value['result']), Path(value['nas']))
            mirror_file(receipt, Path(value['nas']))
        except Exception as backup_error:
            state['backup_error'] = str(backup_error); atomic_json(receipt, state)
        raise
    finally:
        lock.unlink(missing_ok=True)


class EvaluatorQueue:
    """One worker, at most two outstanding snapshots, explicit terminal failures."""
    def __init__(self, output, *, deadline_unix, max_pending=2, launch=subprocess.Popen):
        if type(max_pending) is not int or not 1 <= max_pending <= 2:
            raise ValueError('Evaluation backlog must be bounded at one or two')
        self.output = Path(output); self.deadline_unix = deadline_unix
        self.max_pending = max_pending; self.launch = launch
        self.process = None; self.active = None; self.log = None

    def inventory(self):
        rows = []
        for request in sorted(self.output.glob('evaluation-*.request.json')):
            value = json.loads(request.read_text())
            _, receipt, _ = request_paths(self.output, value['epoch'])
            state = json.loads(receipt.read_text())
            if (value.get('queue_contract') != QUEUE_CONTRACT or state.get('request_sha256') != digest(request)
                    or state.get('epoch') != value['epoch'] or state.get('checkpoint_sha256') != value.get('checkpoint_sha256')
                    or state.get('state') not in ('queued','running',*TERMINAL)):
                raise RuntimeError('Evaluation queue request/receipt contract or hash differs')
            rows.append((request, state))
        return rows

    def snapshot(self):
        rows = self.inventory()
        return dict(pending=sum(state['state'] not in TERMINAL for _, state in rows),
                    complete_epochs=[state['epoch'] for _, state in rows if state['state'] == 'complete'],
                    active_epoch=None if self.active is None else json.loads(self.active.read_text())['epoch'])

    def poll(self):
        if self.process is not None:
            code = self.process.poll()
            if code is not None:
                request = self.active; self.process = None; self.active = None
                if self.log: self.log.close(); self.log = None
                value = json.loads(request.read_text()); _, receipt, _ = request_paths(self.output, value['epoch'])
                state = json.loads(receipt.read_text())
                if code != 0 or state.get('state') != 'complete':
                    if state.get('state') not in TERMINAL:
                        state.update(state='failed', error=f'Worker exited {code} without terminal receipt', finished_unix=time.time())
                        atomic_json(receipt, state)
                    (self.output/'evaluation-worker.lock').unlink(missing_ok=True)
                    if Path(value['result']).exists(): mirror_file(Path(value['result']), Path(value['nas']))
                    mirror_file(receipt, Path(value['nas']))
                    raise RuntimeError(f'Background evaluation failed at epoch {value["epoch"]}: {state.get("error", code)}')
        rows = self.inventory()
        for request, state in rows:
            if state.get('state') in ('failed', 'aborted-budget', 'aborted'):
                raise RuntimeError(f'Background evaluation requires review: {request.name}: {state.get("error")}')
            if state.get('state') == 'running' and request != self.active:
                raise RuntimeError('Orphaned evaluation worker; inspect PID and preserve receipt before restart')
        if sum(state['state'] not in TERMINAL for _,state in rows) > self.max_pending:
            raise RuntimeError('Evaluation backlog exceeds registered bound')
        if self.process is None:
            lock=self.output/'evaluation-worker.lock'
            if lock.exists():
                try:pid=int(lock.read_text());os.kill(pid,0)
                except ProcessLookupError:
                    # A complete worker may die after publishing its durable
                    # receipt but before unlinking its lock. Record that cleanup.
                    atomic_json(self.output/f'evaluation-stale-lock-{time.time_ns()}.json',
                                dict(pid=pid,process_missing=True,removed_unix=time.time()))
                    lock.unlink()
                except (ValueError,PermissionError):
                    raise RuntimeError('Unverifiable evaluator lock preserved; inspect before restart')
                else:raise RuntimeError('Live foreign evaluator lock preserved; inspect PID before restart')
            queued = [request for request, state in rows if state['state'] == 'queued']
            if queued:
                if time.time() >= self.deadline_unix:
                    self.abort_pending('Overall training/evaluation budget expired', budget=True)
                    raise TimeoutError('Evaluation queue could not drain within overall budget')
                self.active = queued[0]
                self.log = self.active.with_suffix('.log').open('a')
                environment = os.environ.copy(); environment['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
                self.process = self.launch([sys.executable, '-m', 'drone_nav.recovery96_async_evaluation', '--request', str(self.active)],
                    stdout=self.log, stderr=subprocess.STDOUT, env=environment)
        return dict(pending=sum(state['state'] not in TERMINAL for _, state in rows),
                    complete_epochs=[state['epoch'] for _, state in rows if state['state'] == 'complete'],
                    active_epoch=None if self.active is None else json.loads(self.active.read_text())['epoch'])

    def abort_pending(self, reason, *, budget=False):
        # A restarted trainer does not own a pre-existing worker. Never relabel or
        # terminate that PID: it may still be writing its result and receipt.
        for request, state in self.inventory():
            if state['state'] == 'running' and request != self.active:
                raise RuntimeError('Foreign/orphaned evaluator preserved unchanged; inspect PID before explicit recovery')
        if self.process is not None:
            self.process.terminate()
            try: self.process.wait(timeout=10)
            except subprocess.TimeoutExpired: self.process.kill(); self.process.wait(timeout=10)
            self.process = None; self.active = None
            if self.log: self.log.close(); self.log = None
            (self.output/'evaluation-worker.lock').unlink(missing_ok=True)
        for request, state in self.inventory():
            if state['state'] not in TERMINAL:
                value = json.loads(request.read_text()); _, receipt, _ = request_paths(self.output, value['epoch'])
                state.update(state='aborted-budget' if budget else 'aborted', error=reason, finished_unix=time.time())
                atomic_json(receipt, state)
                if Path(value['result']).exists(): mirror_file(Path(value['result']), Path(value['nas']))
                mirror_file(receipt, Path(value['nas']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    worker(parser.parse_args().request)
