"""Adopt an active five-epoch block and continue only the map-enabled arm.

Training stays in its original immutable checkout, preserving exact resume
identity. This separately pinned scheduler owns the remaining visible-only queue.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from drone_nav.attitude_collection import atomic_json,file_hash
from drone_nav.velocity_training import mirror_file,verified_nas_path
spec=importlib.util.spec_from_file_location('continuation',Path(__file__).with_name('slam-continue.py'))
continuation=importlib.util.module_from_spec(spec);spec.loader.exec_module(continuation)
TRAINING_SOURCE='40466e32895cc67ee0c3a804a7209ad553be5127'


def process_state(pid):
    r=subprocess.run(['ps','-p',str(pid),'-o','stat='],capture_output=True,text=True)
    return r.stdout.strip() if r.returncode==0 else ''


def retire_suspended_scheduler(pid):
    command=subprocess.check_output(['ps','-p',str(pid),'-o','command='],text=True)
    if ('scripts/slam-continue.py' not in command or '--worker' not in command
            or not process_state(pid).startswith('T')):
        raise RuntimeError('Old scheduling process identity or suspended state changed')
    os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
    deadline=time.monotonic()+15
    while True:
        state=process_state(pid)
        if not state or state.startswith('Z'):return
        if time.monotonic()>=deadline:raise TimeoutError('Old scheduler did not exit')
        time.sleep(.2)


def verify_epoch(output,nas,epoch):
    cp=output/f'epoch-{epoch:03d}.pt';r=json.loads(cp.with_suffix('.json').read_text())
    if (r['epoch']!=epoch or not r['nas_verified'] or r['new_swapouts']!=0
            or r.get('map_mode')!='visible'
            or not all(math.isfinite(r['metrics'][s]['mse']) for s in ('train','validation'))
            or file_hash(cp)!=r['checkpoint_sha256'] or file_hash(nas/cp.name)!=r['checkpoint_sha256']):
        raise ValueError('Visible checkpoint/NAS/metric verification failed')
    return cp


def run(a):
    source=Path(__file__).resolve().parents[1]
    for path,sha in ((source,a.source_commit),(a.training_source,TRAINING_SOURCE)):
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()!=sha:
            raise RuntimeError('Source pin mismatch')
        if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=path,text=True).strip():
            raise RuntimeError('Tracked source must be clean')
    root=a.output;nas=verified_nas_path(a.nas)
    state=json.loads((root/'campaign.json').read_text())
    if state.get('source_commit')!=TRAINING_SOURCE or state.get('phase')!='train-visible-30':
        raise RuntimeError('Only the registered active first continuation block may be adopted')
    request=json.loads((root/'map-only-request.json').read_text())
    if (request['keep_active_child_pid']!=a.adopt_child_pid or request['suspended_scheduler_pid']!=a.old_scheduler_pid
            or request['selected_arms']!=['visible']):raise RuntimeError('Handoff identity differs')
    original_deadline=float(state['deadline_unix']);monotonic_deadline=time.monotonic()+max(0,original_deadline-time.time())
    state.update(selected_arms=['visible'],orchestrator_source_commit=a.source_commit,
        training_source_commit=TRAINING_SOURCE,reason='Map-enabled training only; map-disabled comparison is frozen at epoch25.')
    def save(phase):state.update(phase=phase,updated=time.time());atomic_json(root/'campaign.json',state)
    def child(label,module,argv,limit):
        if time.monotonic()+limit>monotonic_deadline:raise TimeoutError('Insufficient remaining campaign budget')
        save(label);env=os.environ.copy();env['PYTORCH_ENABLE_MPS_FALLBACK']='0'
        env['PYTHONPATH']='.:/Users/generator/ai/drone-levit-001/.runtime/model-deps'
        command=[str(a.training_source/'.venv/bin/python'),'-m',module,*map(str,argv)]
        atomic_json(root/(label+'.command.json'),dict(argv=command,training_source_commit=TRAINING_SOURCE,
            orchestrator_source_commit=a.source_commit,maximum_seconds=limit))
        with (root/(label+'.log')).open('w') as log:
            p=subprocess.Popen(command,cwd=a.training_source,env=env,stdout=log,stderr=subprocess.STDOUT)
            state['child_pid']=p.pid;save(label)
            try:code=p.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                raise TimeoutError(label+' exceeded its wall budget')
            finally:state.pop('child_pid',None)
        if code:raise RuntimeError(label+' failed with '+str(code))
    output=root/'arms/visible'
    def evaluate(epoch):
        cp=verify_epoch(output,nas/'arms/visible',epoch);dest=root/'evaluations'/f'visible-{epoch:03d}.json'
        child(f'eval-visible-{epoch}','drone_nav.slam_experiment',['evaluate','--checkpoint',cp,
            '--output',dest,'--map-mode','visible','--wall-seconds',1200],1250)
        result=json.loads(dest.read_text())
        if result['checkpoint_sha256']!=file_hash(cp):raise ValueError('Evaluation checkpoint mismatch')
        state['evaluations'].append(dict(arm='visible',epoch=epoch,checkpoint_sha256=result['checkpoint_sha256'],**continuation.summary(result)))
        mirror_file(dest,nas/'evaluations');save(f'reviewed-visible-{epoch}')
    save('train-visible-30')
    try:
        adoption_deadline=min(monotonic_deadline,time.monotonic()+1200)
        while True:
            status=json.loads((output/'status.json').read_text())
            ps=process_state(a.adopt_child_pid)
            if not ps or ps.startswith('Z'):
                if status.get('stage')!='complete' or status.get('epoch')!=30:
                    raise RuntimeError('Adopted training did not complete epoch30')
                break
            if time.monotonic()>=adoption_deadline:raise TimeoutError('Adopted training block exceeded handoff budget')
            time.sleep(3)
        for epoch in range(26,31):verify_epoch(output,nas/'arms/visible',epoch)
        if not json.loads((output/'preflight.json').read_text())['passed']:
            raise RuntimeError('Adopted block resume preflight did not pass')
        # Old scheduler was suspended, not its learner. Terminate it before any
        # queued control-arm work can start; leave the completed child untouched.
        retire_suspended_scheduler(a.old_scheduler_pid)
        state['adopted_first_block']=dict(epochs=[26,30],child_pid=a.adopt_child_pid,uninterrupted=True)
        state.pop('child_pid',None);evaluate(30)
        receipt=json.loads((root.parent/'launch-receipt.json').read_text());oldargv=receipt['argv']
        def value(flag):return oldargv[oldargv.index(flag)+1]
        original=Path(value('--parent'))
        parent=original/'arms/visible/epoch-025.pt';parent_hash=file_hash(parent)
        for target in range(35,76,5):
            argv=['--data',original/'dataset','--output',output,'--nas',nas/'arms/visible','--map-mode','visible',
                '--initial-backbone',value('--initial-backbone'),'--initial-backbone-sha256',value('--initial-backbone-sha256'),
                '--epochs',target,'--wall-seconds',10800,'--extension-parent',parent,'--extension-parent-sha256',parent_hash,
                '--resume',output/f'epoch-{target-5:03d}.pt']
            child(f'train-visible-{target}','drone_nav.slam_training',argv,1800)
            proof=json.loads((output/'preflight.json').read_text())
            if not proof['passed']:raise RuntimeError('Resume proof did not pass')
            for epoch in range(target-4,target+1):verify_epoch(output,nas/'arms/visible',epoch)
            evaluate(target)
        state['final_map_ablation_skipped_by_request']=True;save('complete-review-required')
    except Exception as exc:
        state['reason']=f'{type(exc).__name__}: {exc}';save('stopped-review-required');raise
    finally:
        state.pop('child_pid',None);atomic_json(root/'campaign.json',state);mirror_file(root/'campaign.json',nas)


def main():
    p=argparse.ArgumentParser()
    for name in ('output','nas','training-source'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-commit',required=True);p.add_argument('--adopt-child-pid',type=int,required=True)
    p.add_argument('--old-scheduler-pid',type=int,required=True);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.worker:run(a);return
    remaining=json.loads((a.output/'campaign.json').read_text())['deadline_unix']-time.time()
    if not 0<remaining<=14400:raise ValueError('Existing four-hour deadline required')
    worker=subprocess.Popen([sys.executable,__file__,*sys.argv[1:],'--worker'],start_new_session=True)
    try:code=worker.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(worker.pid,signal.SIGTERM)
        try:worker.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        # The inherited learner is outside this new process group; only signal
        # that exact registered task if it is still alive at the global deadline.
        cmd=subprocess.run(['ps','-p',str(a.adopt_child_pid),'-o','command='],capture_output=True,text=True).stdout
        if 'drone_nav.slam_training' in cmd and '--map-mode visible' in cmd and str(a.output) in cmd:
            os.kill(a.adopt_child_pid,signal.SIGTERM)
        state=json.loads((a.output/'campaign.json').read_text())
        state.update(phase='stopped-review-required',reason='Original four-hour deadline reached',updated=time.time())
        atomic_json(a.output/'campaign.json',state);raise SystemExit(124)
    raise SystemExit(code)
if __name__=='__main__':main()
