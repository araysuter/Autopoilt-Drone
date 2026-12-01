"""Evaluate immutable simulator checkpoints on a second machine and return matched receipts."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from camera_curriculum_gate import file_digest, gate_is_open

# The remote process reports only immutable cycle filenames. Byte identities are checked
# before evaluation and again on the trainer when the curriculum decision is consumed.
LIST = """
import json, re, sys
from pathlib import Path
run = Path(sys.argv[1])
config = run/'config.json'
if not config.exists():
    print('null')
else:
    info = json.loads(config.read_text())
    names = [p.name for p in run.glob('cycle-*.pt') if re.fullmatch(r'cycle-[0-9]+[.]pt',p.name) and p.is_file() and not p.is_symlink()]
    print(json.dumps(dict(experiment_id=info['experiment_id'], contract=info['contract'],
                          depth_interval=info['depth_interval'], snapshots=names, final=(run/'final.json').is_file(),
                          source_sha256=info['source_sha256'],depth_weights_sha256=info['depth_weights_sha256'],
                          runtime=info['runtime'])))
"""
DIGEST = """
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as source:
    for b in iter(lambda:source.read(1024*1024),b''):
        h.update(b)
print(h.hexdigest())
"""
PULL = """
import shutil,sys
with open(sys.argv[1],'rb') as source:
    shutil.copyfileobj(source,sys.stdout.buffer)
"""
PUBLISH = """
import json,os,sys,tempfile
from pathlib import Path
run=Path(sys.argv[1]); payload=sys.stdin.buffer.read(); result=json.loads(payload)
cfg=json.loads((run/'config.json').read_text())
if result['experiment_id'] != cfg['experiment_id'] or result['contract'] != cfg['contract']:
    raise ValueError('Remote run identity changed')
folder=run/'camera-evaluations'; folder.mkdir(exist_ok=True)
def write(p):
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as out:
        out.write(payload); tmp=out.name
    os.replace(tmp,p)
path=folder/('cycle-%04d'%result['cycle']+'-'+result['checkpoint_sha256'][:16]+'.json')
if path.exists() and path.read_bytes()!=payload: raise ValueError('Conflicting evaluation receipt')
write(path)
if result['all_held'] and not (run/'curriculum-gate.json').exists(): write(run/'curriculum-gate.json')
"""

def remote(cfg, code, *args, **kwargs):
    cmd = ['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=15',
           '-o','ServerAliveCountMax=3','-o','StrictHostKeyChecking=yes']
    if cfg.known_hosts:
        cmd += ['-o','UserKnownHostsFile='+str(cfg.known_hosts)]
    cmd += [cfg.host,shlex.join(['python3','-c',code,*map(str,args)])]
    return subprocess.run(cmd,check=True,**kwargs)


def pick_cycle(names, finished):
    cycles = sorted(int(name[6:-3]) for name in names if re.fullmatch(r'cycle-[0-9]+\.pt',name))
    if not cycles:
        return None
    if not finished:
        return cycles[0]
    return cycles[-1] if cycles[-1] > max(finished) else None


def check_runtime(cfg, state):
    from drone_nav import visual_slam
    from drone_nav.dense_stella import DENSE_CONFIG

    folder = Path(__file__).resolve().parent
    expected = state['source_sha256']
    for name in ('camera_ppo_observer.py','camera_depth_fusion.py','camera_map_prior.py','range_control.py'):
        if file_digest(folder/name) != expected[name]:
            raise ValueError(f'Trainer and evaluator {name} differ')
    for name in ('model.safetensors','config.json','preprocessor_config.json'):
        if file_digest(cfg.depth_weights/name) != state['depth_weights_sha256'][name]:
            raise ValueError(f'Trainer and evaluator depth {name} differ')
    runtime = state['runtime']
    if (runtime['vocabulary_sha256'] != file_digest(cfg.vocabulary)
            or runtime['bridge_client_sha256'] != file_digest(visual_slam.__file__)
            or runtime['mapper_config'] != DENSE_CONFIG
            or runtime['stella_source_revision'] != visual_slam.STELLA_REVISION):
        raise ValueError('Stella source, mapper profile or vocabulary differs from trainer')


def process(cfg, state, finished):
    from camera_curriculum_gate import CONTRACT
    if state['contract'] != CONTRACT:
        raise ValueError('Training run is not the camera depth plus Stella contract')
    cycle = pick_cycle(state['snapshots'],finished)
    if cycle is None:
        return False
    check_runtime(cfg,state)
    directory = cfg.output/state['experiment_id']
    directory.mkdir(parents=True,exist_ok=True)
    file = f'cycle-{cycle:04d}.pt'
    remote_path = cfg.run/file
    digest = remote(cfg,DIGEST,remote_path,capture_output=True).stdout.decode().strip()
    if not re.fullmatch('[a-f0-9]{64}',digest):
        raise ValueError('Invalid trainer checkpoint digest')
    checkpoint = directory/file
    if not checkpoint.exists():
        temp = checkpoint.with_suffix('.part')
        with temp.open('wb') as stream:
            remote(cfg,PULL,remote_path,stdout=stream)
        if file_digest(temp) != digest:
            raise OSError('Incomplete checkpoint transfer')
        temp.replace(checkpoint)
    if file_digest(checkpoint) != digest:
        raise ValueError('Immutable checkpoint does not match previous copy')
    out = directory/(checkpoint.stem+'-'+digest[:16])
    summary_path = out/'summary.json'
    if not summary_path.exists():
        cmd = [sys.executable,str(Path(__file__).with_name('camera_ppo_evaluate.py')),
               '--checkpoint',str(checkpoint),'--output',str(out),'--run-id',state['experiment_id'],
               '--workers',str(cfg.workers),'--device',cfg.device,'--depth-interval',str(state['depth_interval']),
               '--depth-weights',str(cfg.depth_weights),'--bridge',str(cfg.bridge),'--vocabulary',str(cfg.vocabulary)]
        print(f'Evaluating cycle {cycle} ({digest[:12]})',flush=True)
        subprocess.run(cmd,check=True)
    report = json.loads(summary_path.read_text())
    if (report['checkpoint_sha256'] != digest or report['cycle'] != cycle or report['complete'] is not True
            or report['experiment_id'] != state['experiment_id']
            or report['all_held'] != gate_is_open(summary_path,state['experiment_id'],directory)):
        raise ValueError('Evaluation receipt or replay identity mismatch')
    remote(cfg,PUBLISH,cfg.run,input=summary_path.read_bytes())
    finished.add(cycle)
    mark = directory/'published-cycles.json'
    temp = mark.with_suffix('.tmp')
    temp.write_text(json.dumps(sorted(finished)))
    temp.replace(mark)
    print(f'Published cycle {cycle} {report["outcomes"]}',flush=True)
    return True


def watch(cfg):
    cfg.output.mkdir(parents=True,exist_ok=True)
    with (cfg.output/'watch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last_activity = time.monotonic()
        run_id, finished = None,set()
        while time.monotonic()-last_activity < cfg.idle_hours*3600:
            try:
                state=json.loads(remote(cfg,LIST,cfg.run,capture_output=True).stdout)
                if state:
                    if not re.fullmatch('[0-9a-f]{64}',state['experiment_id']):
                        raise ValueError('Expected hash-based experiment identity')
                    if run_id is None:
                        run_id=state['experiment_id']
                        mark=cfg.output/run_id/'published-cycles.json'
                        finished=set(json.loads(mark.read_text())) if mark.is_file() else set()
                    if run_id != state['experiment_id']:
                        raise ValueError('The observed run directory was reused for another experiment')
                    if process(cfg,state,finished):
                        last_activity = time.monotonic()
                        continue
                    if state['final'] and finished:
                        return
            except subprocess.CalledProcessError as exc:
                if exc.cmd[0]!='ssh':
                    raise
                print(f'Transient SSH read/transfer failed, retrying ({exc.returncode})',flush=True)
            time.sleep(cfg.poll_seconds)
        raise TimeoutError('No new checkpoint appeared inside the configured idle budget')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',required=True)
    p.add_argument('--run',type=Path,required=True,help='Absolute trainer directory')
    p.add_argument('--known-hosts',type=Path)
    for name in ('output','depth-weights','bridge','vocabulary'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--device',default='cuda',choices=['mps','cuda','cpu'])
    p.add_argument('--idle-hours',type=float,default=12)
    p.add_argument('--poll-seconds',type=int,default=30)
    cfg=p.parse_args()
    if not cfg.run.is_absolute() or cfg.poll_seconds<=0 or cfg.idle_hours<=0 or cfg.host.startswith('-'):
        p.error('Expected absolute run path, host and positive time budgets')
    watch(cfg)


if __name__=='__main__':
    main()
