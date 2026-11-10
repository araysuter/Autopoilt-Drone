"""Bounded serial four-arm accuracy pilot; stop for review after five epochs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOURCE))
ARMS=('control','gentle_lr','turn_finish_balance','hardcase_data')
PARENT_SHA256='34f8347c43a7df6c9de9b7f13f61d13b56a0396afac78810c4c8e53c256c902a'
MODEL_CONTRACT='recovery224-map3x96-gru512-localstate13-bodyxyyaw20hz-v2'
TRAINER_CONTRACT='recovery96-accuracy-stateful-forks-b2micro1-cos50-v1'
CAMPAIGN_CONTRACT='recovery96-four-accuracy-arms-pilot5-review-v1'


def read(path):
    value=json.loads(Path(path).read_text())
    if not isinstance(value,dict): raise ValueError('Expected JSON object: '+str(path))
    return value


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): value.update(block)
    return value.hexdigest()


def plain_path(path,recursive=False):
    path=Path(path).absolute()
    for parent in (path,*path.parents):
        if parent.is_symlink(): raise ValueError('Symlink paths are not accepted: '+str(parent))
    if recursive and path.exists():
        for child in path.rglob('*'):
            if child.is_symlink(): raise ValueError('Run tree contains a symlink')
    return path


def atomic(path,value):
    path=plain_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix='.'+path.name+'-',delete=False) as stream:
            temporary=Path(stream.name);json.dump(value,stream,allow_nan=False,sort_keys=True,indent=2);stream.write('\n')
            stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)


def alive(pid):
    if type(pid) is not int or pid<1: raise ValueError('Invalid process identity')
    try: os.kill(pid,0)
    except ProcessLookupError: return False
    except PermissionError: return True
    return True


def lock_pid(path):
    value=json.loads(Path(path).read_text())
    pid=value.get('pid') if isinstance(value,dict) else value
    if type(pid) is not int or pid<1: raise ValueError('Unrecognized existing lock; preserve for review')
    return pid


def claim_lock(path):
    path=plain_path(path)
    for _ in range(3):
        try:
            descriptor=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:
            try:
                if alive(lock_pid(path)): raise RuntimeError('An existing sweep owner is still alive')
                path.unlink()
            except FileNotFoundError: pass
            continue
        with os.fdopen(descriptor,'w') as stream: json.dump({'pid':os.getpid()},stream)
        return
    raise RuntimeError('Could not acquire exclusive launch ownership')


def release_lock(path):
    try:
        if lock_pid(path)==os.getpid(): Path(path).unlink()
    except FileNotFoundError: pass


def clean_pin(commit):
    if len(commit)!=40 or any(char not in '0123456789abcdef' for char in commit): raise ValueError('Exact source commit required')
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()!=commit: raise ValueError('Source pin differs')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=normal'],cwd=SOURCE,text=True).strip(): raise ValueError('Pinned source must be clean')
    subprocess.check_call(['git','ls-files','--error-unmatch','scripts/recovery96-accuracy-sweep.py',
        'drone_nav/recovery96_sweep_training.py','drone_nav/recovery96_hardcases.py'],cwd=SOURCE,stdout=subprocess.DEVNULL)


def evaluation_summary(result):
    from drone_nav.recovery96_evaluation import summary
    return summary(result)


def expected_sources():
    from drone_nav.recovery96_sweep_training import source_identity
    from drone_nav.recovery96_collection import source_identity as dataset_source_identity
    return source_identity(),dataset_source_identity()


def verify_evaluation(path,checksum,epoch,sources,dataset_sources,*,parent=False):
    result=read(plain_path(path))
    if (result.get('contract')!=MODEL_CONTRACT or result.get('epoch')!=epoch
        or result.get('checkpoint_sha256')!=checksum or result.get('suite')!='full'
        or result.get('sensor_profile')!='low-drift' or result.get('complete') is not True
        or result.get('source_hashes')!=dataset_sources
        or result.get('evaluation_source_sha256')!=sources['recovery96_evaluation.py']):
        raise ValueError('Full60 evaluation source/checkpoint/task identity differs')
    if parent:
        role=result.get('role');source_epoch=result.get('source_checkpoint_epoch')
        if role=='child':
            if epoch!=10 or source_epoch not in (None,10): raise ValueError('Parent child-checkpoint epoch differs')
        elif role=='parent-initialization':
            if epoch!=0 or source_epoch!=10: raise ValueError('Parent initialization source epoch differs')
        else: raise ValueError('Parent comparison role differs')
    elif result.get('role')!='child': raise ValueError('Pilot evaluation role differs')
    summary=evaluation_summary(result)
    if (summary.get('expected_flights')!=60 or summary.get('flights')!=60
        or summary.get('complete') is not True or summary.get('valid') is not True
        or summary.get('selectable') is not True): raise ValueError('Full60 evaluation is incomplete or invalid')
    score=summary.get('score')
    if not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1: raise ValueError('Invalid measured flight index')
    return summary


def finite_metrics(value):
    if isinstance(value,bool) or value is None or isinstance(value,str): return True
    if isinstance(value,(int,float)): return math.isfinite(value)
    if isinstance(value,list): return all(finite_metrics(item) for item in value)
    if isinstance(value,dict): return all(finite_metrics(item) for item in value.values())
    return False


def verify_completed_arm(root,nas,arm,commit,sources,dataset_sources):
    plain_path(root,recursive=True);plain_path(nas)
    identity=read(root/'identity.json')
    if (identity.get('source_commit')!=commit or identity.get('source_sha256')!=sources
        or identity.get('dataset_source_hashes')!=dataset_sources or identity.get('parent_checkpoint_sha256')!=PARENT_SHA256
        or identity.get('trainer_contract')!=TRAINER_CONTRACT or identity.get('model_contract')!=MODEL_CONTRACT
        or identity.get('arm_spec',{}).get('arm')!=arm or identity.get('evaluation_every')!=5
        or identity.get('batch_size')!=2 or identity.get('microbatch_size')!=1 or identity.get('chunk_size')!=128):
        raise ValueError('Pilot arm identity differs')
    path=root/'epoch-005.pt';receipt=read(root/'epoch-005.json');checksum=digest(path)
    if (receipt.get('epoch')!=5 or receipt.get('arm')!=arm or receipt.get('checkpoint_sha256')!=checksum
        or receipt.get('nas_verified') is not True or receipt.get('new_swapouts')!=0): raise ValueError('Pilot checkpoint receipt differs')
    plain_path(nas/'epoch-005.pt');plain_path(nas/'epoch-005.json')
    if digest(nas/'epoch-005.pt')!=checksum or digest(nas/'epoch-005.json')!=digest(root/'epoch-005.json'):
        raise ValueError('Pilot NAS checkpoint/receipt hash differs')
    metrics=receipt.get('metrics',{})
    if not isinstance(metrics,dict) or not finite_metrics(metrics): raise ValueError('Pilot metric contains NaN/Inf or invalid values')
    for split in ('train','validation'):
        values=metrics.get(split,{})
        mse=values.get('mse') if isinstance(values,dict) else None
        if isinstance(mse,bool) or not isinstance(mse,(int,float)) or not math.isfinite(mse) or mse<0:
            raise ValueError('Pilot requires finite unweighted train/validation MSE')
    latest=read(root/'latest.json')
    if latest.get('epoch')!=5 or latest.get('checkpoint_sha256')!=checksum: raise ValueError('Pilot latest pointer differs')
    summary=verify_evaluation(root/'evaluation-005.json',checksum,5,sources,dataset_sources)
    plain_path(nas/'evaluation-005.json')
    if digest(nas/'evaluation-005.json')!=digest(root/'evaluation-005.json'): raise ValueError('NAS full60 evaluation differs')
    status=read(root/'status.json') if (root/'status.json').exists() else {}
    final_status_matches=status.get('stage')=='complete' and status.get('last_complete_epoch')==5
    return dict(arm=arm,epoch=5,checkpoint_sha256=checksum,checkpoint=str(path),nas_verified=True,
        new_swapouts=0,evaluation=summary,metrics=metrics,cumulative_wall_seconds=receipt.get('cumulative_wall_seconds'),
        completion_evidence='complete status and verified artifacts' if final_status_matches else 'verified checkpoint and full60 artifacts; final status missing or stale',
        learner_final_stage=status.get('stage'),
        training_flights=receipt.get('training_flights'),validation_flights=receipt.get('validation_flights'))


def configuration(args):
    return dict(contract=CAMPAIGN_CONTRACT,source_commit=args.source_commit,parent_sha256=args.parent_sha256,
        data=str(args.data),hard_data=str(args.hard_data),parent=str(args.parent),nas=str(args.nas),
        arms=list(ARMS),pilot_epochs=5,wall_seconds=args.wall_seconds,automatic_continuation=False)


def run(args):
    clean_pin(args.source_commit)
    from drone_nav.velocity_training import verified_nas_path
    args.nas=verified_nas_path(args.nas)
    config=configuration(args);campaign_path=args.output/'campaign.json'
    old=read(campaign_path) if campaign_path.exists() else None
    if old and old.get('configuration')!=config: raise ValueError('Existing campaign configuration differs')
    arms_root=args.output/'arms';plain_path(arms_root,recursive=True)
    if old is None and arms_root.exists() and any(arms_root.iterdir()): raise ValueError('Preserve existing unregistered arm outputs')
    sources,dataset_sources=expected_sources()
    parent_path=args.output/'parent-evaluation.json'
    parent_record=read(parent_path)
    parent_epoch=parent_record.get('epoch')
    if parent_epoch not in (0,10): raise ValueError('Parent comparison must identify initialization0 or sourceepoch10')
    parent=verify_evaluation(parent_path,PARENT_SHA256,parent_epoch,sources,dataset_sources,parent=True)
    parent_hash=digest(parent_path)
    prior=old.get('cumulative_wall_seconds',0.) if old else 0.
    if not isinstance(prior,(int,float)) or not math.isfinite(prior) or prior<0: raise ValueError('Invalid cumulative sweep budget')
    started=time.monotonic();now=time.time()
    state=old or dict(configuration=config,started=now,deadline_unix=now+args.wall_seconds,arms={arm:{'stage':'pending'} for arm in ARMS})
    deadline=state.get('deadline_unix')
    if not isinstance(deadline,(int,float)) or not math.isfinite(deadline): raise ValueError('Missing original campaign wall deadline')
    if state.get('error'): state.setdefault('previous_errors',[]).append(state.pop('error'))
    results={}
    def elapsed(): return prior+time.monotonic()-started
    def remaining(): return min(args.wall_seconds-elapsed(),deadline-time.time())
    def save(stage=None):
        if stage: state['stage']=stage
        state.update(updated=time.time(),cumulative_wall_seconds=elapsed(),parent_evaluation_sha256=parent_hash)
        atomic(campaign_path,state)
    def audit():
        if remaining()<=0: raise TimeoutError('Sweep cumulative wall budget exhausted')
        clean_pin(args.source_commit)
        if expected_sources()!=(sources,dataset_sources) or digest(parent_path)!=parent_hash: raise RuntimeError('Pinned sweep source/parent comparison changed')
    child=None
    try:
        args.output.mkdir(parents=True,exist_ok=True);arms_root.mkdir(exist_ok=True)
        for arm in ARMS:
            audit();directory=arms_root/arm;nas=args.nas/'arms'/arm
            plain_path(directory,recursive=True);plain_path(nas)
            if (directory/'run.lock').exists():
                if alive(lock_pid(directory/'run.lock')): raise RuntimeError('Arm process remains alive; refusing duplicate launch')
                (directory/'run.lock').unlink()
            if (directory/'epoch-005.pt').exists():
                results[arm]=verify_completed_arm(directory,nas,arm,args.source_commit,sources,dataset_sources)
                state['arms'][arm]=dict(stage='complete',checkpoint_sha256=results[arm]['checkpoint_sha256'],score=results[arm]['evaluation']['score'])
                save('checking-completed-arms');continue
            resume=None
            if directory.exists() and any(directory.iterdir()):
                candidates=sorted(directory.glob('epoch-*.pt'))
                if not candidates: raise RuntimeError('Unfinished arm has no exact-resume checkpoint; preserve for review')
                resume=candidates[-1];receipt=read(resume.with_suffix('.json'))
                if digest(resume)!=receipt.get('checkpoint_sha256'): raise ValueError('Partial checkpoint hash differs')
            arm_status=read(directory/'status.json') if (directory/'status.json').exists() else {}
            arm_elapsed=arm_status.get('cumulative_wall_seconds',0.)
            if not isinstance(arm_elapsed,(int,float)) or not math.isfinite(arm_elapsed) or arm_elapsed<0: raise ValueError('Invalid arm wall watermark')
            command=[sys.executable,'-u','-m','drone_nav.recovery96_sweep_training','--data',str(args.data),
                '--hard-data',str(args.hard_data),'--parent',str(args.parent),'--parent-sha256',args.parent_sha256,
                '--arm',arm,'--output',str(directory),'--nas',str(nas),'--epochs','5',
                '--wall-seconds',str(min(28800.,arm_elapsed+remaining()))]
            if resume: command+=['--resume',str(resume)]
            env=os.environ.copy();env['PYTORCH_ENABLE_MPS_FALLBACK']='0'
            logs=args.output/'logs';logs.mkdir(exist_ok=True);plain_path(logs)
            with (logs/f'{arm}-{time.time_ns()}.log').open('x') as log:
                child=subprocess.Popen(command,cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT)
                state.update(active_arm=arm);state['arms'][arm]=dict(stage='running',pid=child.pid)
                save('training')
                while child.poll() is None:
                    if remaining()<=0: raise TimeoutError('Sweep cumulative wall budget exhausted')
                    status_path=directory/'status.json'
                    if status_path.exists():
                        status=read(status_path)
                        state['arms'][arm].update(progress={key:status[key] for key in ('stage','epoch','last_complete_epoch','episodes_done','episodes_total','evaluation_progress') if key in status})
                        save('evaluation' if status.get('stage')=='evaluation' else 'training')
                    try: child.wait(timeout=min(5.,max(.01,remaining())))
                    except subprocess.TimeoutExpired: pass
                if child.returncode!=0: raise RuntimeError(f'Accuracy arm {arm} exited{child.returncode}; preserve artifacts for review')
            child=None
            results[arm]=verify_completed_arm(directory,nas,arm,args.source_commit,sources,dataset_sources)
            state['arms'][arm]=dict(stage='complete',checkpoint_sha256=results[arm]['checkpoint_sha256'],score=results[arm]['evaluation']['score'])
            save('arm-complete')
        audit()
        comparison=dict(contract=CAMPAIGN_CONTRACT,source_commit=args.source_commit,parent_sha256=PARENT_SHA256,
            original_checkpoint=dict(source_epoch=10,checkpoint_sha256=PARENT_SHA256,evaluation=parent,evaluation_sha256=parent_hash),
            arms=[results[arm] for arm in ARMS],automatic_selection=False,automatic_continuation=False,
            decision='Review all four measured full60 pilots before selecting any50epoch continuation')
        comparison_path=args.output/'comparison.json'
        if comparison_path.exists():
            if read(comparison_path)!=comparison: raise ValueError('Preserve existing comparison artifact')
        else: atomic(comparison_path,comparison)
        state['active_arm']=None;save('awaiting-review')
    except Exception as error:
        state.update(error=f'{type(error).__name__}: {error}')
        active=state.get('active_arm')
        if active in ARMS: state['arms'][active].update(stage='stopped',error=state['error'])
        save('stopped');raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: child.kill();child.wait()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','hard-data','parent','output','nas'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--parent-sha256',required=True);parser.add_argument('--source-commit',required=True)
    parser.add_argument('--wall-seconds',type=float,default=28800.)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if not math.isfinite(args.wall_seconds) or not 1<=args.wall_seconds<=28800: raise ValueError('Bounded<=8hour sweep required')
    for name in ('data','hard_data','parent','output','nas'): setattr(args,name,plain_path(getattr(args,name)))
    if args.parent_sha256!=PARENT_SHA256 or digest(args.parent)!=PARENT_SHA256: raise ValueError('Registered epoch10 parent hash differs')
    clean_pin(args.source_commit);args.output.mkdir(parents=True,exist_ok=True)
    lock=args.output/'launch.lock'
    if args.worker:
        if not lock.exists() or not alive(lock_pid(lock)): raise RuntimeError('Worker requires live outer launch ownership')
        run(args);return
    claim_lock(lock);worker=None
    try:
        old=read(args.output/'campaign.json') if (args.output/'campaign.json').exists() else {}
        spent=old.get('cumulative_wall_seconds',0.)
        if not isinstance(spent,(int,float)) or not math.isfinite(spent) or not 0<=spent<args.wall_seconds: raise ValueError('Cumulative sweep wall cap exhausted')
        if old and old.get('deadline_unix',0)<=time.time(): raise ValueError('Original sweep deadline expired; review required')
        original=list(sys.argv[1:] if argv is None else argv)
        worker=subprocess.Popen([sys.executable,__file__,*original,'--worker'],cwd=SOURCE,start_new_session=True)
        try: code=worker.wait(timeout=min(args.wall_seconds-spent,old.get('deadline_unix',time.time()+args.wall_seconds)-time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(worker.pid,signal.SIGTERM)
            try: worker.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(worker.pid,signal.SIGKILL);worker.wait()
            state=read(args.output/'campaign.json') if (args.output/'campaign.json').exists() else {}
            state.update(stage='stopped',error='Outer process-group wall watchdog expired',cumulative_wall_seconds=args.wall_seconds,updated=time.time())
            atomic(args.output/'campaign.json',state);raise SystemExit(124)
        raise SystemExit(code)
    finally:
        if worker is not None and worker.poll() is None:
            os.killpg(worker.pid,signal.SIGTERM)
            try: worker.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        release_lock(lock)

if __name__=='__main__': main()
