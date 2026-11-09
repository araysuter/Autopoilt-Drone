"""Bounded map-visible versus map-zero Studio experiment; no automatic expansion."""
import argparse
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from drone_nav.attitude_collection import atomic_json,file_hash
from drone_nav.velocity_training import mirror_file,verified_nas_path
from drone_nav.slam_experiment import plan,REGISTRATION


def summary(result):
    expected=plan('development')
    if (result.get('registered_plan')!=expected or result.get('registration')!=REGISTRATION
            or not result.get('complete') or len(result.get('flights',[]))!=16):
        raise ValueError('Incomplete or mismatched development coverage')
    groups={}
    for mode in ('baseline','lateral-velocity'):
        rows=[r for r in result['flights'] if r['disturbance']==mode]
        if len(rows)!=8 or any(any(r.get(k)!=v for k,v in case.items()) for r,case in zip(rows,[c for c in expected if c['disturbance']==mode])):
            raise ValueError('Evaluation layout identities differ')
        if any(r['status'] not in ('success','collision','exit','timeout') for r in rows):raise ValueError('Invalid trial')
        if mode!='baseline' and any(r['status']=='success' and not r['disturbance_applied'] for r in rows):raise ValueError('Missing recovery disturbance')
        groups[mode]={s:sum(r['status']==s for r in rows) for s in ('success','collision','exit','timeout')}
    def points(o):return (100*o['success']+10*o['exit']+5*o['timeout'])/8
    return dict(navigation=groups['baseline'],recovery=groups['lateral-velocity'],
        score=.7*points(groups['baseline'])+.3*points(groups['lateral-velocity']))


def run(args):
    source=Path(__file__).resolve().parents[1]
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()!=args.source_commit:
        raise RuntimeError('Source pin mismatch')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=source,text=True).strip():
        raise RuntimeError('Tracked source must be clean')
    root=args.output.resolve();nas=verified_nas_path(args.nas)
    if root.exists():raise RuntimeError('Preserve existing experiment; new root required')
    root.mkdir(parents=True)
    if '[Excluded]' not in subprocess.check_output(['tmutil','isexcluded',str(root)],text=True):raise RuntimeError('Bulk run is not Time Machine excluded')
    if file_hash(args.initial_backbone)!=args.initial_backbone_sha256:raise RuntimeError('Backbone identity differs')
    start=time.monotonic();deadline=start+args.hours*3600
    state=dict(phase='preparing',registration=REGISTRATION,source_commit=args.source_commit,
        started=time.time(),deadline_unix=time.time()+args.hours*3600,epoch_target=25,evaluations=[],
        active_arm=None,simulator_only=True,limits='Sensor surrogate, not real visual SLAM; repeated development layouts, no fresh-test claim')
    def save(phase):state.update(phase=phase,updated=time.time());atomic_json(root/'campaign.json',state)
    def child(label,module,argv,limit):
        if time.monotonic()+limit>deadline:raise TimeoutError('Insufficient declared wall budget for '+label)
        save(label)
        env=os.environ.copy();env['PYTORCH_ENABLE_MPS_FALLBACK']='0'
        command=[sys.executable,'-m',module,*map(str,argv)]
        atomic_json(root/(label+'.command.json'),dict(argv=command,source_commit=args.source_commit,maximum_seconds=limit))
        with (root/(label+'.log')).open('w') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=source)
            state['child_pid']=process.pid;save(label)
            try:code=process.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                raise TimeoutError(label+' exceeded wall budget')
            finally:state.pop('child_pid',None)
        if code:raise RuntimeError(label+' failed with '+str(code))
    def archive(directory,dest):
        receipt=[]
        for path in sorted(directory.rglob('*')):
            if path.is_file():
                relative=path.relative_to(directory);sha=mirror_file(path,dest/relative.parent)
                receipt.append(dict(path=str(relative),sha256=sha,bytes=path.stat().st_size))
        return receipt
    save('preparing')
    try:
        for split in ('train','validation'):
            child('collect-'+split,'drone_nav.slam_experiment',['collect','--output',root/'dataset'/split,'--split',split,'--wall-seconds',1800],1850)
        receipts=archive(root/'dataset',nas/'dataset')
        atomic_json(root/'dataset-nas.json',dict(files=receipts,verified=True));mirror_file(root/'dataset-nas.json',nas)
        fingerprints={}
        for target in (5,10,15,20,25):
            for mode in ('visible','zero'):
                state['active_arm']=mode
                output=root/'arms'/mode
                argv=['--data',root/'dataset','--output',output,'--nas',nas/'arms'/mode,'--map-mode',mode,
                    '--initial-backbone',args.initial_backbone,'--initial-backbone-sha256',args.initial_backbone_sha256,
                    '--epochs',target,'--wall-seconds',10800]
                if target>5:argv+=['--resume',output/f'epoch-{target-5:03d}.pt']
                child(f'train-{mode}-{target}','drone_nav.slam_training',argv,1800)
                proof=json.loads((output/'preflight.json').read_text())
                if not proof['passed']:raise RuntimeError('Missing finite/resume preflight')
                fingerprints[mode]=proof['identity']['initialized_model_sha256']
                if len(set(fingerprints.values()))!=1:raise RuntimeError('Paired initial weights differ')
                for epoch in range(target-4,target+1):
                    cp=output/f'epoch-{epoch:03d}.pt';receipt=json.loads(cp.with_suffix('.json').read_text())
                    expected=receipt['checkpoint_sha256']
                    if not receipt['nas_verified'] or receipt['new_swapouts']!=0 or file_hash(cp)!=expected or file_hash(nas/'arms'/mode/cp.name)!=expected:
                        raise RuntimeError('Epoch identity/NAS/swap guard failed')
                evaluation=root/'evaluations'/f'{mode}-{target:03d}.json'
                checkpoint=output/f'epoch-{target:03d}.pt'
                child(f'eval-{mode}-{target}','drone_nav.slam_experiment',['evaluate','--checkpoint',checkpoint,'--output',evaluation,'--map-mode',mode,'--wall-seconds',1200],1250)
                result=json.loads(evaluation.read_text())
                if result['checkpoint_sha256']!=file_hash(checkpoint):raise RuntimeError('Evaluated checkpoint mismatch')
                row=dict(arm=mode,epoch=target,checkpoint_sha256=result['checkpoint_sha256'],**summary(result))
                state['evaluations'].append(row);mirror_file(evaluation,nas/'evaluations');save('reviewed-'+mode+'-'+str(target))
        # Map-only counterfactual for the visible policy, distinct from the zero-trained control.
        checkpoint=root/'arms/visible/epoch-025.pt';evaluation=root/'evaluations/visible-025-zero-map-ablation.json'
        child('map-ablation','drone_nav.slam_experiment',['evaluate','--checkpoint',checkpoint,'--output',evaluation,
              '--map-mode','zero','--ablation','--wall-seconds',1200],1250)
        state['map_ablation']=summary(json.loads(evaluation.read_text()));mirror_file(evaluation,nas/'evaluations')
        save('complete-review-required')
    except Exception as exc:
        state['reason']=f'{type(exc).__name__}: {exc}';save('stopped-review-required');raise
    finally:
        state.pop('child_pid',None);atomic_json(root/'campaign.json',state)
        # Immutable final receipt; intermediate campaign state remains local and live.
        mirror_file(root/'campaign.json',nas)


def main():
    p=argparse.ArgumentParser()
    for name in ('output','nas','initial-backbone'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--initial-backbone-sha256',required=True);p.add_argument('--source-commit',required=True)
    p.add_argument('--hours',type=float,default=4.)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 1<=a.hours<=4:raise ValueError('One to four hour maximum')
    if a.worker:
        run(a);return
    # Independent process-group watchdog also bounds filesystem/NAS stalls.
    worker=subprocess.Popen([sys.executable,__file__,*sys.argv[1:],'--worker'],start_new_session=True)
    try:
        code=worker.wait(timeout=a.hours*3600)
    except subprocess.TimeoutExpired:
        os.killpg(worker.pid,signal.SIGTERM)
        try:worker.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        path=a.output/'campaign.json'
        try:state=json.loads(path.read_text())
        except (OSError,ValueError):state={}
        state.update(phase='stopped-review-required',reason='Four-hour process-group watchdog expired',updated=time.time())
        atomic_json(path,state)
        raise SystemExit(124)
    raise SystemExit(code)
if __name__=='__main__':main()
