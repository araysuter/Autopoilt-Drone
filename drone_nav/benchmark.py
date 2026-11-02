"""Isolated Studio MPS throughput matrix. Never edits/resumes a production run."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch
from torch import nn

from .model import NavigationPolicy, load_policy_state
from .training import load_dataset

KEYS = ('frames', 'state', 'actions')


def digest(path):
    result = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            result.update(chunk)
    return result.hexdigest()


def gather(data, ids, pipeline, cached=None):
    """Same rows/order/dtypes for every pipeline; no production code mutation."""
    if pipeline == 'numpy':
        return [torch.from_numpy(data[key][ids]).to('mps') for key in KEYS]
    index = torch.from_numpy(ids)
    if pipeline == 'mps-cache':
        index = index.to('mps')
    return [torch.index_select(cached[key], 0, index).to('mps') for key in KEYS]


def context(precision):
    if precision == 'fp32':
        return nullcontext()
    dtype = torch.float16 if precision == 'amp-fp16' else torch.bfloat16
    return torch.autocast(device_type='mps', dtype=dtype)


def memory():
    return {key: int(getattr(torch.mps, method)()) for key, method in
            (('allocated_bytes', 'current_allocated_memory'),
             ('driver_bytes', 'driver_allocated_memory')) if hasattr(torch.mps, method)}


def update(model, optimizer, batch, precision, checks, scaler):
    optimizer.zero_grad(set_to_none=True)
    frames, state, target = batch
    with context(precision):
        prediction = model(frames, state)
        loss = nn.functional.mse_loss(prediction, target.float())
    # Both variants check loss before backward. Original trainer makes two
    # host scalar reads; one-read preserves that safety check and metric value.
    if checks == 'strict':
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite loss before backward')
    else:
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError('nonfinite loss before backward')
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        optimizer.step()
    return loss.item() if checks == 'strict' else value


def run_variant(data, evaluation, initial, batch_size, pipeline, checks,
                precision, steps, warmup, seed, deadline, max_cache_bytes):
    setup_started = time.monotonic()
    model = NavigationPolicy().to('mps')
    load_policy_state(model, initial)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    cached = None
    if pipeline != 'numpy':
        estimated = sum(data[key].nbytes for key in KEYS)
        if pipeline == 'mps-cache' and estimated > max_cache_bytes:
            raise ValueError(f'MPS cache requires {estimated} bytes, above configured limit')
        cached = {key: torch.from_numpy(data[key]).to('mps' if pipeline == 'mps-cache' else 'cpu') for key in KEYS}
    scaler = torch.amp.GradScaler('mps') if precision == 'amp-fp16' else None
    observed_dtypes = set()
    handle = model.encoder[0].register_forward_hook(lambda module, args, output: observed_dtypes.add(str(output.dtype)))
    rng = np.random.default_rng(seed)
    # Sampling with replacement makes the work bounded and supports batch>subset.
    orders = [rng.integers(0, len(data['frames']), size=batch_size, dtype=np.int64)
              for _ in range(max(steps, warmup))]
    try:
        for index in range(warmup):
            if time.monotonic() >= deadline:
                raise TimeoutError('shared benchmark budget exhausted during warmup')
            update(model, optimizer, gather(data, orders[index], pipeline, cached), precision, checks, scaler)
        torch.mps.synchronize()
        # Reset weights/optimizer after warmup; kernels stay warm, numerical
        # comparisons begin at identical weights and sample order.
        load_policy_state(model, initial)
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
        scaler = torch.amp.GradScaler('mps') if precision == 'amp-fp16' else None
        updates = {'count':0}
        def count_update(*unused):
            updates['count'] += 1
        optimizer.register_step_post_hook(count_update)
        torch.mps.synchronize()
        setup_seconds = time.monotonic()-setup_started
        sampled_peak = memory()
        losses=[]
        model.train()
        started = time.monotonic()
        for index in range(steps):
            if time.monotonic() >= deadline:
                raise TimeoutError('shared benchmark budget exhausted')
            losses.append(update(model, optimizer, gather(data, orders[index], pipeline, cached), precision, checks, scaler))
            if index % 4 == 0:
                sampled_peak = {key:max(sampled_peak.get(key,0),value) for key,value in memory().items()}
        torch.mps.synchronize()  # Include completed GPU work, not just dispatch time.
        elapsed = time.monotonic()-started
        model.eval()
        with torch.inference_mode(), context(precision):
            probe = [torch.from_numpy(evaluation[key][:64]).to('mps') for key in KEYS]
            predicted = model(probe[0],probe[1]).float()
            eval_loss = nn.functional.mse_loss(predicted,probe[2].float()).item()
            predictions = predicted.cpu().numpy()
        if not np.isfinite(predictions).all() or not math.isfinite(eval_loss):
            raise FloatingPointError('nonfinite evaluation')
        state = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise FloatingPointError('nonfinite checkpoint parameters')
        return {'status':'complete','samples_per_second':batch_size*steps/elapsed,
                'measured_seconds':elapsed,'setup_warmup_seconds':setup_seconds,
                'steps':steps,'optimizer_updates':updates['count'],'samples':batch_size*steps,'first_loss':losses[0],
                'last_loss':losses[-1], 'eval_mse':eval_loss,
                'conv_output_dtypes':sorted(observed_dtypes),
                'sampled_peak_memory':sampled_peak,'end_memory':memory(),
                'grad_scaler_final_scale':scaler.get_scale() if scaler else None}, predictions, state
    finally:
        handle.remove()
        del optimizer, model, cached, scaler
        gc.collect()
        torch.mps.empty_cache()


def comparison(predicted, state, reference):
    ref_pred,ref_state = reference
    max_weights=max((state[key]-ref_state[key]).abs().max().item() for key in state)
    return {'prediction_max_abs':float(np.max(np.abs(predicted-ref_pred))),
            'prediction_rms':float(np.sqrt(np.mean((predicted-ref_pred)**2))),
            'weight_max_abs':max_weights,
            'fp32_equivalent':bool(np.allclose(predicted,ref_pred,rtol=1e-4,atol=1e-5)
                and all(torch.allclose(state[key],ref_state[key],rtol=1e-4,atol=1e-5) for key in state))}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--eval-dataset',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--confirm-studio-idle',action='store_true')
    parser.add_argument('--batch-sizes',type=int,nargs='+',default=[32,64,128,256])
    parser.add_argument('--max-samples',type=int,default=4096)
    parser.add_argument('--steps',type=int,default=20)
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--max-seconds',type=float,default=600)
    parser.add_argument('--max-cache-gib',type=float,default=1.)
    parser.add_argument('--include-amp',action='store_true')
    parser.add_argument('--seed',type=int,default=17)
    args=parser.parse_args(argv)
    if not args.confirm_studio_idle:
        parser.error('Wait for current experiment to finish; --confirm-studio-idle is required')
    if args.output.exists(): parser.error('Refusing to overwrite a benchmark report')
    if min(*args.batch_sizes,args.max_samples,args.steps,args.warmup,args.max_seconds,args.max_cache_gib)<=0:
        parser.error('All limits must be positive')
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        parser.error('Batch sizes must be unique')
    if max(args.batch_sizes)>512 or args.max_samples>8192 or args.max_seconds>900:
        parser.error('Bounded matrix: batch<=512, max-samples<=8192, wall budget<=900s')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')=='1':
        parser.error('Unset MPS CPU fallback; unsupported variants must report failure')
    if not torch.backends.mps.is_available(): parser.error('Actual Studio MPS required; no device fallback')
    started=time.monotonic(); deadline=started+args.max_seconds
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    data=load_dataset(args.dataset); evaluation=load_dataset(args.eval_dataset)
    if np.intersect1d(data['scene_seeds'],evaluation['scene_seeds']).size:
        parser.error('Benchmark train/evaluation scenes overlap')
    data={key:np.ascontiguousarray(value[:args.max_samples]) for key,value in data.items()}
    initial=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    try:
        chip=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    except (OSError,subprocess.SubprocessError): chip='unknown'
    report={'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),
            'config':vars(args),'torch_version':torch.__version__,'python':platform.python_version(),
            'macos':platform.mac_ver(),'chip':chip,'torch_config':torch.__config__.show(),
            'source_hashes':{str(path):digest(path) for path in [Path(__file__),Path(__file__).with_name('model.py'),Path(__file__).with_name('training.py')]},
            'input_hashes':{str(path):digest(path) for path in [args.dataset,args.eval_dataset,args.checkpoint]},
            'mps_autocast_reported_available':torch.amp.autocast_mode.is_autocast_available('mps'),
            'train_samples':len(data['frames']),'eval_probe_samples':min(64,len(evaluation['frames'])),
            'variants':[], 'limits':'Isolated replay microbenchmark, no production weights written. Backend utilization does not identify M5 Neural Accelerator dispatch.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        report['elapsed_seconds']=time.monotonic()-started
        temporary=args.output.with_name('.'+args.output.name+'.tmp')
        temporary.write_text(json.dumps(report,indent=2,default=str)+'\n'); temporary.replace(args.output)
    references={}
    precisions=['fp32']+(['amp-bf16','amp-fp16'] if args.include_amp else [])
    try:
        for precision in precisions:
            for batch in args.batch_sizes:
                for pipeline in ('numpy','host-tensor','mps-cache'):
                    for checks in ('strict','one-read'):
                        if time.monotonic()>=deadline: raise TimeoutError('Shared benchmark budget exhausted')
                        entry={'precision':precision,'batch_size':batch,'pipeline':pipeline,'loss_reads':checks}
                        report['variants'].append(entry);save()
                        try:
                            result,predicted,state=run_variant(data,evaluation,initial,batch,pipeline,checks,precision,
                                args.steps,args.warmup,args.seed,deadline,args.max_cache_gib*1024**3)
                            entry.update(result)
                            if precision=='fp32' and pipeline=='numpy' and checks=='strict':
                                references[batch]=(predicted,state)
                                entry['reference']=True
                            elif batch in references:
                                entry['comparison_to_same_batch_fp32']=comparison(predicted,state,references[batch])
                            if precision!='fp32':
                                entry['precision_claim']='Approximate AMP candidate, not exact equivalence; requires full held-out navigation evaluation before adoption'
                        except TimeoutError: raise
                        except Exception as exc:
                            entry.update(status='unsupported_or_failed',error=f'{type(exc).__name__}: {exc}')
                            gc.collect()
                            torch.mps.empty_cache()
                        save(); print(json.dumps(entry,default=str),flush=True)
        report['complete_variants']=sum(item.get('status')=='complete' for item in report['variants'])
        report['failed_variants']=sum(item.get('status')=='unsupported_or_failed' for item in report['variants'])
        report['valid_fp32_reference_batches']=sorted(references)
        report['status']='complete' if references else 'no_valid_fp32_reference'
    except TimeoutError as exc:
        report.update(status='budget_exhausted',error=str(exc))
        if report['variants'] and 'status' not in report['variants'][-1]:
            report['variants'][-1]['status']='budget_exhausted'
    finally: save()
    return 0 if report['status']=='complete' else 2


if __name__=='__main__':
    raise SystemExit(main())
