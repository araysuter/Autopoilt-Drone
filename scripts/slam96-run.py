"""Independent process-group watchdog for the authorized 50-epoch Studio run."""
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


def main():
    p=argparse.ArgumentParser();p.add_argument('--receipt',type=Path,required=True)
    p.add_argument('--source-commit',required=True);p.add_argument('--seconds',type=int,default=28800)
    args,command=p.parse_known_args()
    if command[:1]==['--']:command=command[1:]
    if not 1<=args.seconds<=28800 or not command:raise ValueError('Bounded command required')
    source=Path(__file__).resolve().parents[1]
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()!=args.source_commit:
        raise ValueError('Source pin differs')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=source,text=True).strip():
        raise ValueError('Pinned source has tracked changes')
    if args.receipt.exists():raise ValueError('Preserve watchdog receipt')
    started=time.time();deadline=time.monotonic()+args.seconds
    env=os.environ.copy();env['PYTORCH_ENABLE_MPS_FALLBACK']='0'
    child=subprocess.Popen(command,cwd=source,env=env,start_new_session=True)
    state=dict(started=started,deadline_unix=started+args.seconds,pid=child.pid,
               source_commit=args.source_commit,argv=command,stage='running')
    def save():state['updated']=time.time();atomic_json(args.receipt,state)
    save()
    while child.poll() is None and time.monotonic()<deadline:
        try:child.wait(timeout=min(15,max(.01,deadline-time.monotonic())))
        except subprocess.TimeoutExpired:save()
    if child.poll() is None:
        os.killpg(child.pid,signal.SIGINT)
        try:child.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        state.update(stage='wall-budget-exhausted',exit_code=124)
        if '--output' in command:
            path=Path(command[command.index('--output')+1])/'status.json'
            status=json.loads(path.read_text()) if path.exists() else {}
            status.update(stage='stopped',reason='Eight-hour outer watchdog reached',updated=time.time())
            atomic_json(path,status)
        save();raise SystemExit(124)
    state.update(stage='complete' if child.returncode==0 else 'failed',exit_code=child.returncode)
    save();raise SystemExit(child.returncode)


if __name__=='__main__':main()
