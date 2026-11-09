"""Explicit epoch25-to75 paired continuation with exact learning-state migration."""
import argparse
import copy
import math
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


def verify_parent(root,nas,expected_campaign_hash):
    if file_hash(root/'campaign.json')!=expected_campaign_hash:
        raise ValueError('Parent campaign identity differs')
    previous=json.loads((root/'campaign.json').read_text())
    if (previous.get('phase')!='complete-review-required' or previous.get('epoch_target')!=25
            or previous.get('registration')!=REGISTRATION
            or previous.get('source_commit')!='b32c82574e149b20c9329abb93a8bdcc0e35da9c'):
        raise ValueError('Require the completed registered 25-epoch paired experiment')
    expected=[(mode,epoch) for epoch in (5,10,15,20,25) for mode in ('visible','zero')]
    if [(r['arm'],r['epoch']) for r in previous['evaluations']]!=expected:
        raise ValueError('Missing parent evaluation coverage')
    for row in previous['evaluations']:
        path=root/'evaluations'/f"{row['arm']}-{row['epoch']:03d}.json"
        result=json.loads(path.read_text());measured=summary(result)
        if (any(row[k]!=v for k,v in measured.items())
                or result['checkpoint_sha256']!=row['checkpoint_sha256']
                or file_hash(path)!=file_hash(nas/'evaluations'/path.name)):
            raise ValueError('Parent raw flight results or NAS copy differ')
    parents={}
    for mode in ('visible','zero'):
        path=root/'arms'/mode/'epoch-025.pt'
        receipt=json.loads(path.with_suffix('.json').read_text())
        sha=receipt['checkpoint_sha256']
        evaluated=next(r['checkpoint_sha256'] for r in previous['evaluations'] if r['arm']==mode and r['epoch']==25)
        if (not receipt['nas_verified'] or receipt['new_swapouts']!=0
                or sha!=evaluated
                or file_hash(path)!=sha or file_hash(nas/'arms'/mode/path.name)!=sha
                or not all(math.isfinite(receipt['metrics'][s]['mse']) for s in ('train','validation'))):
            raise ValueError('Parent checkpoint/NAS/metric guard failed')
        parents[mode]=dict(checkpoint=path,sha256=sha)
    return previous,parents


def run(args):
    source=Path(__file__).resolve().parents[1]
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()!=args.source_commit:
        raise RuntimeError('Source pin mismatch')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=source,text=True).strip():
        raise RuntimeError('Tracked source must be clean')
    root=args.output.resolve();nas=verified_nas_path(args.nas)
    previous,parents=verify_parent(args.parent,verified_nas_path(args.parent_nas),args.parent_campaign_sha256)
    if root.exists():raise RuntimeError('Preserve existing experiment; new root required')
    root.mkdir(parents=True)
    if '[Excluded]' not in subprocess.check_output(['tmutil','isexcluded',str(root)],text=True):raise RuntimeError('Bulk run is not Time Machine excluded')
    if file_hash(args.initial_backbone)!=args.initial_backbone_sha256:raise RuntimeError('Backbone identity differs')
    start=time.monotonic();deadline=start+args.hours*3600
    state=dict(phase='preparing',registration=REGISTRATION,source_commit=args.source_commit,
        started=time.time(),deadline_unix=time.time()+args.hours*3600,epoch_target=75,evaluations=copy.deepcopy(previous['evaluations']),
        additional_epochs=50,parent_campaign_sha256=args.parent_campaign_sha256,parent_map_ablation=previous.get('map_ablation'),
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
    save('preparing')
    try:
        # Preserve small historical receipts for the dashboard; bulk data stays in place.
        for mode in ('visible','zero'):
            for receipt in (args.parent/'arms'/mode).glob('epoch-*.json'):
                target=root/'history/arms'/mode/receipt.name;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(receipt.read_bytes())
        atomic_json(root/'parent-lineage.json',dict(campaign_sha256=args.parent_campaign_sha256,
            parent_source=previous['source_commit'],checkpoints={k:v['sha256'] for k,v in parents.items()},
            reused_dataset_manifests={s:file_hash(args.parent/'dataset'/s/'manifest.json') for s in ('train','validation')}))
        mirror_file(root/'parent-lineage.json',nas)
        fingerprints={}
        for target in range(30,76,5):
            for mode in ('visible','zero'):
                state['active_arm']=mode
                output=root/'arms'/mode
                argv=['--data',args.parent/'dataset','--output',output,'--nas',nas/'arms'/mode,'--map-mode',mode,
                    '--initial-backbone',args.initial_backbone,'--initial-backbone-sha256',args.initial_backbone_sha256,
                    '--epochs',target,'--wall-seconds',10800,
                    '--extension-parent',parents[mode]['checkpoint'],'--extension-parent-sha256',parents[mode]['sha256']]
                if target>30:argv+=['--resume',output/f'epoch-{target-5:03d}.pt']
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
        checkpoint=root/'arms/visible/epoch-075.pt';evaluation=root/'evaluations/visible-075-zero-map-ablation.json'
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
    for name in ('output','nas','initial-backbone','parent','parent-nas'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--parent-campaign-sha256',required=True)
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
