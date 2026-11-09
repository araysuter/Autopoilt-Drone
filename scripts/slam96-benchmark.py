"""Isolated, synchronized MPS batch throughput probe on real recorded flights."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from drone_nav.slam96_model import SlamVelocityPolicy
from drone_nav.slam96_training import train_batch,critical_mask,optimizer_for
from drone_nav.velocity_training import strict_mps,load_initial_backbone
from drone_nav.levit_training import atomic_json,swapouts


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--initial-backbone',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-size',type=int,required=True)
    p.add_argument('--memory-fraction',type=float,default=.35);a=p.parse_args()
    if a.output.exists():raise ValueError('Preserve benchmark')
    strict_mps();torch.set_num_threads(4);torch.manual_seed(42)
    if not .1<=a.memory_fraction<=.35:raise ValueError('Conservative memory cap required')
    torch.mps.set_per_process_memory_fraction(a.memory_fraction)
    initial=swapouts();started=time.monotonic();samples=[];stop=threading.Event()
    report=dict(batch_size=a.batch_size,chunk_size=128,precision='float32',device='mps',passed=False,memory_fraction=a.memory_fraction)
    def guard():
        if swapouts()>initial:raise RuntimeError('New swap during benchmark')
        if time.monotonic()-started>180:raise TimeoutError('Benchmark budget expired')
    def monitor():
        while not stop.wait(.25):
            text=subprocess.run(['ioreg','-r','-c','AGXAccelerator','-l'],capture_output=True,text=True).stdout
            match=re.search(r'"Device Utilization %"=(\d+)',text)
            if match:samples.append(int(match.group(1)))
    try:
        manifest=json.loads((a.data/'manifest.json').read_text());episodes=[]
        for row in manifest['episodes'][:a.batch_size]:
            with np.load(a.data/row['directory']/'arrays.npz',allow_pickle=False) as z:
                e={k:torch.from_numpy(z[src][:512].copy()) for k,src in
                   [('images','frames'),('state','state'),('maps','maps'),('actions','actions')]}
            e['critical']=critical_mask(e['actions'],row['disturbance']!='baseline');episodes.append(e)
        model=SlamVelocityPolicy();load_initial_backbone(model,torch.load(a.initial_backbone,map_location='cpu',weights_only=False))
        model.to('mps');optimizer=optimizer_for(model)
        warm=[{k:v[:128] for k,v in e.items()} for e in episodes]
        train_batch(model,optimizer,warm,chunk_size=128,critical_probability=.2,training=True,guard=guard)
        torch.mps.synchronize();thread=threading.Thread(target=monitor,daemon=True);thread.start();begin=time.monotonic()
        result=train_batch(model,optimizer,episodes,chunk_size=128,critical_probability=.2,training=True,guard=guard)
        torch.mps.synchronize();seconds=time.monotonic()-begin;stop.set();thread.join(timeout=2);guard()
        report.update(passed=bool(np.isfinite(result['squared']).all()),frames=result['frames'],seconds=seconds,
            samples_per_second=result['frames']/seconds,gpu_utilization_mean=float(np.mean(samples)) if samples else None,
            gpu_utilization_max=max(samples) if samples else None,driver_bytes=torch.mps.driver_allocated_memory(),
            allocated_bytes=torch.mps.current_allocated_memory(),new_swapouts=swapouts()-initial)
    except Exception as exc:
        stop.set();report.update(error=f'{type(exc).__name__}: {exc}',new_swapouts=swapouts()-initial)
    atomic_json(a.output,report);print(json.dumps(report),flush=True)
    if not report['passed']:raise SystemExit(2)


if __name__=='__main__':main()
