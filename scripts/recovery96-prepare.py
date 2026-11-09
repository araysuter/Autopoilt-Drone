"""Bounded sequential strict-MPS DAgger collection and verified NAS archive."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from drone_nav.attitude_collection import atomic_json
from drone_nav.velocity_training import verified_nas_path,mirror_file


def run(args):
    from drone_nav.recovery96_collection import validate_manifest,source_identity,CACHE_BYTES_PER_FRAME
    source=Path(__file__).resolve().parents[1]
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()!=args.source_commit:
        raise ValueError('Source pin differs')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=source,text=True).strip():
        raise ValueError('Tracked source must be clean')
    if args.output.exists():raise ValueError('Preserve previous preparation')
    nas=verified_nas_path(args.nas);args.output.mkdir(parents=True)
    state=dict(phase='collecting',source_commit=args.source_commit,started=time.time(),
        parent_sha256=args.student_sha256,simulator_only=True,training_started=False,
        deadline_unix=time.time()+args.wall_seconds)
    def save():state['updated']=time.time();atomic_json(args.output/'status.json',state)
    def remaining():return state['deadline_unix']-time.time()
    save();worker=None
    try:
        for split in ('train','validation'):
            state.update(phase='collecting',split=split);save()
            if remaining()<300:raise TimeoutError('Insufficient preparation budget')
            argv=[sys.executable,'-u','-m','drone_nav.recovery96_collection','--split',split,
                '--output',str(args.output/'dataset'/split),'--wall-seconds',str(min(7200,remaining()-240)),
                '--student-checkpoint',str(args.student_checkpoint),'--student-sha256',args.student_sha256]
            env=os.environ.copy();env['PYTORCH_ENABLE_MPS_FALLBACK']='0'
            with (args.output/(split+'.log')).open('w') as log:
                worker=subprocess.Popen(argv,cwd=source,stdout=log,stderr=subprocess.STDOUT,env=env)
                state['collector_pid']=worker.pid;save()
                while worker.poll() is None:
                    if remaining()<240:raise TimeoutError('Collection budget exhausted')
                    manifest=args.output/'dataset'/split/'manifest.json'
                    if manifest.exists():
                        value=json.loads(manifest.read_text())
                        state.update(episodes_done=len(value['episodes']),episodes_total=len(value['registered_plan']),
                            frames=value.get('total_frames',0))
                    save();time.sleep(3)
                if worker.returncode:raise RuntimeError(f'{split} collector failed; preserved logs and attempts')
            worker=None
        manifests={split:validate_manifest(args.output/'dataset'/split/'manifest.json',split=split,
            expected_source_hashes=source_identity(),expected_student_sha256=args.student_sha256)
            for split in ('train','validation')}
        frames=sum(m['total_frames'] for m in manifests.values())
        if frames*CACHE_BYTES_PER_FRAME>20*2**30:raise RuntimeError('Combined uint8 RAM cache exceeds20GiB')
        state.update(phase='archiving-nas',frames=frames,cache_bytes=frames*CACHE_BYTES_PER_FRAME);save()
        inventory=[]
        for path in sorted((args.output/'dataset').rglob('*')):
            if path.is_file():
                if remaining()<5:raise TimeoutError('NAS archive budget exhausted')
                relative=path.relative_to(args.output)
                sha=mirror_file(path,nas/relative.parent)
                inventory.append(dict(path=str(relative),bytes=path.stat().st_size,sha256=sha))
                if len(inventory)%25==0:state['files_verified']=len(inventory);save()
        atomic_json(args.output/'nas-receipt.json',dict(verified=True,files=inventory,
            total_bytes=sum(x['bytes'] for x in inventory),source_commit=args.source_commit))
        mirror_file(args.output/'nas-receipt.json',nas)
        state.update(phase='ready-for-training',nas_verified=True,files_verified=len(inventory),
            dataset_frames={k:v['total_frames'] for k,v in manifests.items()});save()
        mirror_file(args.output/'status.json',nas)
    except Exception as exc:
        state.update(phase='failed',error=f'{type(exc).__name__}: {exc}');save();raise
    finally:
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:worker.wait(timeout=10)
            except subprocess.TimeoutExpired:worker.kill();worker.wait()


def main():
    p=argparse.ArgumentParser()
    for name in ('output','nas','student-checkpoint'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source-commit',required=True);p.add_argument('--student-sha256',required=True)
    p.add_argument('--wall-seconds',type=int,default=7200)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not 600<=a.wall_seconds<=7200:raise ValueError('Bounded preparation required')
    if a.worker:run(a);return
    worker=subprocess.Popen([sys.executable,__file__,*sys.argv[1:],'--worker'],start_new_session=True)
    try:code=worker.wait(timeout=a.wall_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(worker.pid,signal.SIGTERM)
        try:worker.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        path=a.output/'status.json';state=json.loads(path.read_text()) if path.exists() else {}
        state.update(phase='stopped',error='Preparation watchdog expired',updated=time.time());atomic_json(path,state)
        raise SystemExit(124)
    raise SystemExit(code)


if __name__=='__main__':main()
