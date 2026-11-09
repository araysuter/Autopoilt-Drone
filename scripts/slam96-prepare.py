"""Bounded CPU collection and verified NAS archive; no automatic training."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_nav.attitude_collection import atomic_json, file_hash
from drone_nav.velocity_training import mirror_file, verified_nas_path


def collection_budget(total):
    return min(3600,total-300)


def archive_dataset(root,nas,state,save):
    state['phase']='archiving-nas';save()
    try:
        inventory=[]
        for path in sorted((root/'dataset').rglob('*')):
            if path.is_file():
                relative=path.relative_to(root)
                digest=mirror_file(path,nas/relative.parent)
                inventory.append(dict(path=str(relative),bytes=path.stat().st_size,sha256=digest))
        atomic_json(root/'nas-receipt.json',dict(files=inventory,verified=True,total_bytes=sum(x['bytes'] for x in inventory)))
        mirror_file(root/'nas-receipt.json',nas)
        state.update(phase='ready-for-training-review',nas_verified=True,files=len(inventory),
                     bytes=sum(x['bytes'] for x in inventory));save();mirror_file(root/'status.json',nas)
    except Exception as exc:
        state.update(phase='failed-nas-archive',nas_verified=False,error=f'{type(exc).__name__}: {exc}')
        save();raise


def run(a):
    from drone_nav.slam96_collection import validate_manifest
    source=Path(__file__).resolve().parents[1]
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()!=a.source_commit:
        raise ValueError('Source pin differs')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=source,text=True).strip():
        raise ValueError('Tracked source must be clean')
    root=a.output;nas=verified_nas_path(a.nas)
    if root.exists():raise ValueError('Preserve existing preparation')
    root.mkdir(parents=True)
    state=dict(source_commit=a.source_commit,started=time.time(),phase='collecting',
               simulator_only=True,training_started=False,deadline_unix=time.time()+a.wall_seconds)
    def save():
        state['updated']=time.time();atomic_json(root/'status.json',state)
    save();workers=[]
    try:
        for split in ('train','validation'):
            argv=[sys.executable,'-m','drone_nav.slam96_collection','--split',split,
                  '--output',str(root/'dataset'/split),'--wall-seconds',str(collection_budget(a.wall_seconds))]
            log=(root/(split+'.log')).open('w')
            p=subprocess.Popen(argv,cwd=source,stdout=log,stderr=subprocess.STDOUT)
            workers.append((split,p,log));state[split+'_pid']=p.pid
        save()
        while any(p.poll() is None for _,p,_ in workers):
            if time.time()>state['deadline_unix']-240:raise TimeoutError('Collection budget exhausted')
            if any(p.poll() not in (None,0) for _,p,_ in workers):raise RuntimeError('Collector failed; inspect preserved logs')
            time.sleep(3)
        if any(p.returncode!=0 for _,p,_ in workers):raise RuntimeError('Collector failed')
        for split in ('train','validation'):
            validate_manifest(root/'dataset'/split/'manifest.json')
        state['phase']='verified-local';save()
    except Exception as exc:
        state.update(phase='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        for _,p,log in workers:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            log.close()
        save()
    archive_dataset(root,nas,state,save)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True);p.add_argument('--nas',type=Path,required=True)
    p.add_argument('--source-commit',required=True);p.add_argument('--wall-seconds',type=int,default=3600)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);a=p.parse_args()
    if not 600<=a.wall_seconds<=7200:raise ValueError('Bounded preparation required')
    if a.worker:run(a);return
    worker=subprocess.Popen([sys.executable,__file__,*sys.argv[1:],'--worker'],start_new_session=True)
    try:code=worker.wait(timeout=a.wall_seconds)
    except subprocess.TimeoutExpired:
        os.killpg(worker.pid,signal.SIGTERM)
        try:worker.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
        path=a.output/'status.json'
        state=json.loads(path.read_text()) if path.exists() else {}
        state.update(phase='stopped',error='Preparation watchdog expired',updated=time.time())
        atomic_json(path,state);raise SystemExit(124)
    raise SystemExit(code)


if __name__=='__main__':main()
