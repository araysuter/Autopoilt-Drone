"""Evidence-gated pilot review and exact-source continuation under original cap."""
import argparse
import importlib.util
import json
import math
import os
import re
import shlex
from pathlib import Path
import signal
import subprocess
import sys
import time

SPEC=importlib.util.spec_from_file_location('review_coord',Path(__file__).with_name('recovery96-accuracy-sweep.py'))
COORD=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(COORD)
ARMS=COORD.ARMS
CONTRACT='recovery96-evidence-reviewed-pilot5-to50-original-deadline-v1'
CRITERIA=dict(strictly_improve_parent_index=True,baseline_success_minimum=6,
    recovery_success_required=40,baseline_collision_maximum=9,
    tie_break=['higher_index','fewer_baseline_collisions','registered_arm_order'])

# Positive inventory: generic filename matches also classify unrelated metrics
# collectors and read-only training dashboards as GPU jobs.
MODEL_SCRIPTS=frozenset((
    'benchmark-batches.py','benchmark-planner.py','slam96-benchmark.py',
    'cache-appearance-features.py','cache-current-policy-features.py',
    'cache-recovery-features.py','cache-temporal-features.py',
    'collect-dagger-round.py','evaluate-novel-scenes.py','edit-temporal-weights.py',
    'prepare-corrective-round.py','smoke-corrective-training.py','train-full-finetune.py',
    'levit-sweep-coordinator.py','recovery96-accuracy-sweep.py',
    'recovery96-hardcases-prepare.py','recovery96-prepare.py',
    'slam-continue.py','slam-map-only.py','slam-paired.py',
    'slam96-prepare.py','slam96-run.py','velocity-overnight.py',
))

# Run verification in a cold interpreter rooted in the immutable pilot checkout.
# No watcher checkout modules can contaminate the learner's original identity.
VERIFY='''import importlib.util,json,sys
from pathlib import Path
source=Path(sys.argv[1]);root=Path(sys.argv[3]);sys.path.insert(0,str(source))
spec=importlib.util.spec_from_file_location('pilot_coordinator',source/'scripts/recovery96-accuracy-sweep.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);c.clean_pin(sys.argv[2])
state=c.read(root/'campaign.json')
if state.get('stage')!='awaiting-review': raise ValueError('Pilots are not awaiting review')
config=state['configuration']
if config.get('source_commit')!=sys.argv[2] or config.get('arms')!=list(c.ARMS) or config.get('pilot_epochs')!=5: raise ValueError('Pilot registration differs')
sources,data_sources=c.expected_sources();results=[];paired=None
parent_path=root/'parent-evaluation.json';parent=c.read(parent_path)
parent_summary=c.verify_evaluation(parent_path,c.PARENT_SHA256,parent['epoch'],sources,data_sources,parent=True)
for arm in c.ARMS:
 directory=root/'arms'/arm
 if sorted(p.name for p in directory.glob('epoch-*.pt'))!=[f'epoch-{e:03d}.pt' for e in range(1,6)]: raise ValueError('Every arm must be exactly epoch5')
 result=c.verify_completed_arm(directory,Path(config['nas'])/'arms'/arm,arm,sys.argv[2],sources,data_sources)
 raw=c.read(directory/'evaluation-005.json');flights=raw['flights']
 baseline=[row for row in flights if row['scenario']=='baseline'];recovery=[row for row in flights if row['scenario']!='baseline']
 if len(baseline)!=20 or len(recovery)!=40: raise ValueError('Expected20baseline40recovery flights')
 result['baseline_success']=sum(r['status']=='success' for r in baseline)
 result['baseline_collisions']=sum(r['status']=='collision' for r in baseline)
 result['recovery_success']=sum(r['status']=='success' for r in recovery)
 result['recovery_by_scenario']={kind:sum(r['status']=='success' for r in recovery if r['scenario']==kind) for kind in ('near-goal-overshoot','cross-track-late-correction')}
 status=c.read(directory/'status.json')
 if status.get('stage')!='complete' or status.get('last_complete_epoch')!=5: raise ValueError('Arm finalstatus incomplete')
 wall=max(status.get('cumulative_wall_seconds',0.),result.get('cumulative_wall_seconds',0.))
 if not isinstance(wall,(int,float)) or not __import__('math').isfinite(wall) or wall<0: raise ValueError('Invalid arm cumulative wall watermark')
 result['arm_elapsed']=wall
 identity=c.read(directory/'identity.json')
 shared={key:identity.get(key) for key in ('manifests','initialization','seed','recipe','validation','batch_size','microbatch_size','chunk_size','total_epochs','evaluation_every','evaluation_suite','sensor_profile','data_student_sha256')}
 shared['validation_exposure']=identity.get('exposure',{}).get('validation')
 if any(value is None for value in shared.values()): raise ValueError('Missing paired identity fields')
 if paired is None: paired=shared
 elif paired!=shared: raise ValueError('Pilot arms do not share exact validation/data/fork/recipe identity')
 result['paired_identity']=shared
 result['identity_sha256']=c.digest(directory/'identity.json')
 result['receipt_sha256']=c.digest(directory/'epoch-005.json')
 result['evaluation_sha256']=c.digest(directory/'evaluation-005.json')
 results.append(result)
print(json.dumps(dict(configuration=config,parent=parent_summary,parent_evaluation_sha256=c.digest(parent_path),arms=results),allow_nan=False))
'''
MIRROR='''import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from drone_nav.velocity_training import verified_nas_path,mirror_file
print(json.dumps({'sha256':mirror_file(Path(sys.argv[2]),verified_nas_path(Path(sys.argv[3])))}))
'''
FINAL='''import importlib.util,json,sys,math
from pathlib import Path
source=Path(sys.argv[1]);root=Path(sys.argv[3]);arm=sys.argv[4];sys.path.insert(0,str(source))
spec=importlib.util.spec_from_file_location('pilot_coordinator',source/'scripts/recovery96-accuracy-sweep.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);c.clean_pin(sys.argv[2]);sources,data_sources=c.expected_sources()
selection=c.read(root/'selection.json');config=selection['evidence']['configuration'];directory=root/'arms'/arm;nas=Path(config['nas'])/'arms'/arm
if c.digest(directory/'identity.json')!=selection['selected']['identity_sha256']: raise ValueError('Exact original continuation identity changed')
receipt=c.read(directory/'epoch-050.json');checksum=c.digest(directory/'epoch-050.pt')
if receipt.get('epoch')!=50 or receipt.get('arm')!=arm or receipt.get('checkpoint_sha256')!=checksum or receipt.get('nas_verified') is not True or receipt.get('new_swapouts')!=0: raise ValueError('Final checkpoint receipt differs')
metrics=receipt.get('metrics',{})
if not c.finite_metrics(metrics): raise ValueError('Nonfinite final metrics')
for split in ('train','validation'):
 mse=metrics.get(split,{}).get('mse')
 if isinstance(mse,bool) or not isinstance(mse,(int,float)) or not math.isfinite(mse) or mse<0: raise ValueError('Final unweighted metric missing')
for name in ('epoch-050.pt','epoch-050.json','evaluation-050.json'):
 c.plain_path(nas/name)
 if c.digest(directory/name)!=c.digest(nas/name): raise ValueError('Final NAS hash differs')
latest=c.read(directory/'latest.json');status=c.read(directory/'status.json')
if latest.get('epoch')!=50 or latest.get('checkpoint_sha256')!=checksum or status.get('stage')!='complete' or status.get('last_complete_epoch')!=50: raise ValueError('Final progress pointers incomplete')
result=c.verify_evaluation(directory/'evaluation-050.json',checksum,50,sources,data_sources)
measured=[]
for epoch in range(5,51,5):
 checkpoint=directory/f'epoch-{epoch:03d}.pt';raw=directory/f'evaluation-{epoch:03d}.json';sha=c.digest(checkpoint)
 c.plain_path(nas/checkpoint.name);c.plain_path(nas/raw.name)
 if c.digest(nas/checkpoint.name)!=sha or c.digest(nas/raw.name)!=c.digest(raw): raise ValueError('Measured best-flight candidate NAS differs')
 summary=c.verify_evaluation(raw,sha,epoch,sources,data_sources)
 measured.append(dict(epoch=epoch,checkpoint_sha256=sha,score=summary['score'],collisions=summary['counts']['collision'],evaluation=summary))
best=max(measured,key=lambda row:(row['score'],-row['collisions'],-row['epoch']))
pointer=c.read(directory/'best-flight.json')
if any(pointer.get(key)!=best[key] for key in ('epoch','checkpoint_sha256','score','collisions')): raise ValueError('Best-flight pointer differs from actual measured index ranking')
print(json.dumps(dict(arm=arm,latest_checkpoint=dict(epoch=50,checkpoint_sha256=checksum,evaluation=result,metrics=metrics),
 best_flight_checkpoint=best,measured_checkpoints=measured,nas_verified=True,new_swapouts=0),allow_nan=False))
'''


def finite_number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def verify_paired(rows):
    shared=None
    for row in rows:
        current=row.get('paired_identity')
        if not isinstance(current,dict) or not current or any(value is None for value in current.values()):
            raise ValueError('Missing paired validation/fork identity')
        if shared is None: shared=current
        elif shared!=current: raise ValueError('Common validation/data/fork recipe differs across pilots')
    return shared


def select_candidate(evidence):
    parent=evidence.get('parent',{}).get('score')
    if not finite_number(parent) or not 0<=parent<=1: raise ValueError('Finite measured parent index required')
    rows=evidence.get('arms',[])
    if len(rows)!=4 or [row.get('arm') for row in rows]!=list(ARMS): raise ValueError('All four registered arm proofs required')
    verify_paired(rows)
    eligible=[];review=[]
    for index,row in enumerate(rows):
        evaluation=row.get('evaluation',{})
        if (row.get('epoch')!=5 or row.get('nas_verified') is not True or row.get('new_swapouts')!=0
            or any(evaluation.get(key) is not True for key in ('complete','valid','selectable'))
            or evaluation.get('expected_flights')!=60 or evaluation.get('flights')!=60):
            raise ValueError('Every registered pilot must have complete verified epoch5 full60 evidence')
        score=evaluation.get('score')
        baseline=row.get('baseline_success');recovery=row.get('recovery_success');collisions=row.get('baseline_collisions')
        if not finite_number(score) or not 0<=score<=1: raise ValueError('Finite measured pilot index required')
        for value,maximum in ((baseline,20),(recovery,40),(collisions,20)):
            if type(value) is not int or not 0<=value<=maximum: raise ValueError('Invalid measured outcome counts')
        kinds=row.get('recovery_by_scenario',{})
        passes=(score>parent and baseline>=6 and recovery==40 and collisions<=9
            and kinds=={'near-goal-overshoot':20,'cross-track-late-correction':20})
        review.append(dict(arm=row['arm'],eligible=passes,score=score,parent_score=parent,
            baseline_success=baseline,recovery_success=recovery,baseline_collisions=collisions))
        if passes: eligible.append((score,-collisions,-index,row))
    return (max(eligible,key=lambda value:value[:3])[3] if eligible else None),review


def validate_deadline(campaign,requested,now=None):
    now=time.time() if now is None else now
    start=campaign.get('started');deadline=campaign.get('deadline_unix')
    cap=campaign.get('configuration',{}).get('wall_seconds')
    if (not all(finite_number(value) for value in (start,deadline,requested,cap))
        or not 0<cap<=28800 or not 0<deadline-start<=28800.001
        or abs(deadline-requested)>.001 or deadline>start+cap+.001 or requested<=now):
        raise ValueError('Original pilot deadline must remain active and cannot exceed eight hours')
    return requested-now


def continuation_budget(arm_elapsed,seconds_left):
    if not finite_number(arm_elapsed) or arm_elapsed<0 or not finite_number(seconds_left) or seconds_left<=0:
        raise ValueError('No bounded continuation budget remains')
    return min(28800.,arm_elapsed+seconds_left)


def pilot_env(args):
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join([str(args.pilot_source),*[str(path) for path in getattr(args,'dependency_path',[])]])
    env['PYTORCH_ENABLE_MPS_FALLBACK']='0'
    return env


def pilot_call(args,code,extra):
    remaining=args.deadline_unix-time.time()
    if remaining<=0: raise TimeoutError('Original campaign deadline expired')
    completed=subprocess.run([sys.executable,'-c',code,str(args.pilot_source),*map(str,extra)],
        cwd=args.pilot_source,env=pilot_env(args),check=True,capture_output=True,text=True,timeout=min(180.,remaining))
    return json.loads(completed.stdout)


def verify_pilot_pin(args):
    if len(args.pilot_commit)!=40 or any(char not in '0123456789abcdef' for char in args.pilot_commit): raise ValueError('Exact pilot pin required')
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.pilot_source,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain','--untracked-files=normal'],cwd=args.pilot_source,text=True).strip()
    if head!=args.pilot_commit or dirty: raise ValueError('Original pilot source pin must remain clean and unchanged')


def model_job(command):
    """Detect invoked project modules/scripts, not strings in arbitrary code.

    Arbitrary inline Python GPU code is outside this positive inventory.
    """
    try: args=shlex.split(command)
    except ValueError: return False
    if not args or not re.fullmatch(r'python(?:\d+(?:\.\d+)*)?',Path(args[0]).name.lower()):
        return False
    def module_job(name):
        return name.startswith('drone_nav.') and any(
            token in name.rsplit('.',1)[-1] for token in ('training','evaluation','collection','hardcases'))
    index=1
    while index<len(args):
        argument=args[index]
        if argument in ('-c','-'): return False
        if argument=='-m': return index+1<len(args) and module_job(args[index+1])
        if argument in ('-W','-X'): index+=2;continue
        if argument=='--': index+=1;break
        if argument.startswith('-'): index+=1;continue
        break
    if index<len(args):
        script=Path(args[index])
        return script.name in MODEL_SCRIPTS or (
            script.suffix=='.py' and script.parent.name=='drone_nav'
            and module_job('drone_nav.'+script.stem))
    return False


def no_external_model_job():
    inventory=subprocess.check_output(['ps','-axo','pid=,command='],text=True)
    for line in inventory.splitlines():
        pieces=line.strip().split(None,1)
        if len(pieces)!=2 or not pieces[0].isdigit(): continue
        pid=int(pieces[0])
        if pid in (os.getpid(),os.getppid()): continue
        if model_job(pieces[1]):
            raise RuntimeError(f'Another known Drone model workflow remains active (PID{pid}); refusing GPU competition')


def no_known_learner(args):
    no_external_model_job()
    locks=list((args.root/'arms').glob('*/run.lock'))
    if locks: raise RuntimeError('Known learner lock remains; stop rather than compete or retry')
    campaign=COORD.read(args.root/'campaign.json')
    for value in campaign.get('arms',{}).values():
        pid=value.get('pid')
        if type(pid) is int and COORD.alive(pid): raise RuntimeError('Known learner PID remains alive')


def run(args):
    state_path=args.root/'continuation-state.json'
    state=COORD.read(state_path);child=None;pilot_lock=args.root/'launch.lock';owns_pilot_lock=False
    def save(stage,**values):
        state.update(stage=stage,updated=time.time(),**values);COORD.atomic(state_path,state)
    def audit():
        if time.time()>=args.deadline_unix: raise TimeoutError('Original campaign deadline expired')
        COORD.clean_pin(args.source_commit);verify_pilot_pin(args)
        validate_deadline(COORD.read(args.root/'campaign.json'),args.deadline_unix)
    def update_campaign(stage,**values):
        campaign=COORD.read(args.root/'campaign.json');campaign.update(stage=stage,updated=time.time(),**values)
        COORD.atomic(args.root/'campaign.json',campaign)
    try:
        while True:
            audit();campaign=COORD.read(args.root/'campaign.json');stage=campaign.get('stage')
            if stage=='awaiting-review' and not pilot_lock.exists(): break
            if stage in ('stopped','failed','wall-budget-exhausted','review-rejected','continuation','awaiting-final-review'):
                raise RuntimeError('Pilot campaign cannot be automatically retried from '+str(stage))
            save('waiting-for-pilots',pilot_stage=stage,active_arm=campaign.get('active_arm'))
            time.sleep(min(5.,args.deadline_unix-time.time()))
        no_known_learner(args);COORD.claim_lock(pilot_lock);owns_pilot_lock=True
        audit();no_known_learner(args);save('reviewing')
        evidence=pilot_call(args,VERIFY,[args.pilot_commit,args.root])
        config=evidence['configuration']
        if Path(config['nas']).resolve()!=args.nas.resolve() or config.get('source_commit')!=args.pilot_commit:
            raise ValueError('Pilot source/NAS registration differs')
        selected,review=select_candidate(evidence)
        selection=dict(contract=CONTRACT,criteria=CRITERIA,review=review,evidence=evidence,
            selected=selected,selected_arm=selected['arm'] if selected else None,
            decision='continue_selected_to50' if selected else 'no_candidate_passed_registered_review',
            source_commit=args.source_commit,pilot_source_commit=args.pilot_commit,deadline_unix=args.deadline_unix,
            dependency_paths=[str(path) for path in args.dependency_path],reviewed=time.time())
        path=args.root/'selection.json'
        if path.exists(): raise RuntimeError('Preserve existing reviewed selection; no automatic rerun')
        COORD.atomic(path,selection);pilot_call(args,MIRROR,[path,args.nas])
        if selected is None:
            update_campaign('review-rejected',selected_arm=None,active_arm=None,selection_path=str(path))
            save('rejected',selected_arm=None,reason='No pilot passed every registered accuracy criterion');return
        arm=selected['arm'];directory=args.root/'arms'/arm
        audit();no_known_learner(args)
        if COORD.digest(directory/'epoch-005.pt')!=selected['checkpoint_sha256']: raise ValueError('Selected checkpoint changed after review')
        remaining=args.deadline_unix-time.time();budget=continuation_budget(selected['arm_elapsed'],remaining)
        command=[sys.executable,'-u','-m','drone_nav.recovery96_sweep_training','--data',config['data'],
            '--hard-data',config['hard_data'],'--parent',config['parent'],'--parent-sha256',config['parent_sha256'],
            '--arm',arm,'--output',str(directory),'--nas',str(args.nas/'arms'/arm),
            '--epochs','50','--resume',str(directory/'epoch-005.pt'),'--wall-seconds',str(budget)]
        update_campaign('continuation',selected_arm=arm,active_arm=arm,selection_path=str(path))
        logs=args.root/'logs';logs.mkdir(exist_ok=True);COORD.plain_path(logs)
        with (logs/f'reviewed-continuation-{time.time_ns()}.log').open('x') as log:
            child=subprocess.Popen(command,cwd=args.pilot_source,env=pilot_env(args),stdout=log,stderr=subprocess.STDOUT)
            save('continuation',selected_arm=arm,learner_pid=child.pid,argv=command,wall_seconds=budget)
            while child.poll() is None:
                audit();status=COORD.read(directory/'status.json')
                update_campaign('continuation',active_arm=arm,selected_arm=arm,
                    continuation_progress={key:status[key] for key in ('stage','epoch','last_complete_epoch','epochs','episodes_done','episodes_total','evaluation_progress','reason') if key in status})
                save('continuation',learner_status=status)
                try: child.wait(timeout=min(5.,max(.01,args.deadline_unix-time.time())))
                except subprocess.TimeoutExpired: pass
            if child.returncode!=0: raise RuntimeError('Selected continuation failed; no automatic rerun')
        child=None;audit();result=pilot_call(args,FINAL,[args.pilot_commit,args.root,arm])
        result_path=args.root/'continuation-result.json'
        if result_path.exists(): raise RuntimeError('Preserve existing final continuation receipt')
        COORD.atomic(result_path,result);pilot_call(args,MIRROR,[result_path,args.nas])
        update_campaign('awaiting-final-review',active_arm=None,selected_arm=arm,continuation_result=str(result_path))
        save('complete',selected_arm=arm,completed_epochs=50,result=result)
    except Exception as error:
        save('stopped',error=f'{type(error).__name__}: {error}')
        if owns_pilot_lock: update_campaign('stopped',continuation_error=state['error'])
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: child.kill();child.wait()
        if owns_pilot_lock: COORD.release_lock(pilot_lock)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','pilot-source','nas'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--pilot-commit',required=True);parser.add_argument('--source-commit',required=True)
    parser.add_argument('--dependency-path',type=Path,action='append',default=[])
    parser.add_argument('--deadline-unix',type=float,required=True);parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    for name in ('root','pilot_source','nas'): setattr(args,name,COORD.plain_path(getattr(args,name)))
    for path in args.dependency_path:
        if not path.is_absolute() or not path.is_dir() or path.resolve()==COORD.SOURCE.resolve():
            raise ValueError('Dependencies must be explicit existing absolute directories outside the watcher checkout')
        COORD.plain_path(path)
    COORD.clean_pin(args.source_commit);verify_pilot_pin(args)
    subprocess.check_call(['git','ls-files','--error-unmatch','scripts/recovery96-reviewed-continuation.py'],cwd=COORD.SOURCE,stdout=subprocess.DEVNULL)
    validate_deadline(COORD.read(args.root/'campaign.json'),args.deadline_unix)
    lock=args.root/'reviewed-continuation.lock';state_path=args.root/'continuation-state.json'
    if args.worker:
        if not lock.exists() or not COORD.alive(COORD.lock_pid(lock)): raise RuntimeError('Worker requires live outer watcher ownership')
        run(args);return
    if state_path.exists(): raise RuntimeError('Watcher already has state; preserve it and stop rather than automatically retry')
    COORD.claim_lock(lock);worker=None
    try:
        COORD.atomic(state_path,dict(contract=CONTRACT,stage='waiting-for-pilots',started=time.time(),
            source_commit=args.source_commit,pilot_source_commit=args.pilot_commit,deadline_unix=args.deadline_unix,
            dependency_paths=[str(path) for path in args.dependency_path]))
        original=list(sys.argv[1:] if argv is None else argv)
        worker=subprocess.Popen([sys.executable,__file__,*original,'--worker'],start_new_session=True)
        try: code=worker.wait(timeout=max(.001,args.deadline_unix-time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid,signal.SIGTERM)
            try: worker.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(worker.pid,signal.SIGKILL);worker.wait()
            state=COORD.read(state_path);state.update(stage='stopped',error='Original campaign deadline watchdog expired',updated=time.time());COORD.atomic(state_path,state)
            campaign=COORD.read(args.root/'campaign.json');campaign.update(stage='stopped',continuation_error=state['error'],updated=time.time());COORD.atomic(args.root/'campaign.json',campaign)
            raise SystemExit(124)
        raise SystemExit(code)
    finally:
        if worker is not None and worker.poll() is None:
            os.killpg(worker.pid,signal.SIGTERM)
            try: worker.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        COORD.release_lock(lock)

if __name__=='__main__': main()
