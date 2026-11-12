"""Stateful epoch-five fork with additive qualified finish/wall repair examples.

Strict Studio MPS, full-history chunked learning, immutable per-epoch NAS copies,
and one independent bounded background full60 worker. Development is never data.
"""
from __future__ import annotations
import argparse
import importlib
import json
import math
from pathlib import Path
import os
import signal
import subprocess
import time
import numpy as np
import torch
from . import recovery96_training as base, recovery96_sweep_training as sweep
from .recovery96_model import MODEL_CONTRACT, RecoveryPolicy
from .recovery96_collection import PARENT_SHA256 as DATA_STUDENT_SHA256, SOURCE_FILES as DATA_SOURCE_FILES
from .levit_training import atomic_json, digest, swapouts
from .velocity_training import capture_checkpoint, strict_mps, verified_nas_path, mirror_file
from .recovery96_async_evaluation import EvaluatorQueue, enqueue, verified_result, json_hash

TRAINER_CONTRACT = 'recovery96-policy-repair-stateful-best5-async20-v1'
PARENT_SHA256 = 'b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac'
PARENT_SCORE = .6025
SOURCE_FILES = tuple(sorted(set(sweep.SOURCE_FILES + DATA_SOURCE_FILES + ('recovery96_targeted_training.py',
    'recovery96_async_evaluation.py', 'recovery96_stoprepair.py', 'recovery96_wallrepair.py', 'recovery96_policy_data.py', 'recovery96_policy_repair.py'))))
REPAIR_MODULES = {'finish': 'recovery96_stoprepair', 'wall': 'recovery96_wallrepair'}


def source_identity():
    return {name: digest(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def validate_concurrency_qualification(path, sources):
    value = json.loads(Path(path).read_text())
    if (value.get('passed') is not True or value.get('device') != 'mps'
            or value.get('parent_checkpoint_sha256') != PARENT_SHA256
            or value.get('source_sha256') != sources or value.get('new_swapouts') != 0
            or value.get('independent_evaluator_process') is not True):
        raise ValueError('Matched real MPS concurrency qualification required before long training')
    for key in ('serial_training_updates', 'concurrent_training_updates', 'concurrent_evaluation_flights'):
        if type(value.get(key)) is not int or value[key] < 1:
            raise ValueError('Concurrency qualification missing actual training/evaluation work')
    for key in ('serial_frames_per_second', 'concurrent_frames_per_second', 'peak_driver_allocated_bytes'):
        if not isinstance(value.get(key),(int,float)) or not math.isfinite(value[key]) or value[key] <= 0:
            raise ValueError('Concurrency qualification missing measured speed/memory')
    return value


def fork_parent(saved, model, optimizer, *, mps=True):
    identity = saved.get('identity', {})
    if (saved.get('epoch') != 5 or identity.get('trainer_contract') != sweep.TRAINER_CONTRACT
            or identity.get('arm_spec') != sweep.arm_spec('turn_finish_balance')
            or saved.get('schedule') != sweep.schedule(5)
            or saved.get('parameter_order') != sweep.parameter_order(model)):
        raise ValueError('Registered best turn/finish pilot epoch-five learning state required')
    rates = sweep.validate_learning_state(saved, model, identity=identity)
    sweep.apply_state(saved, model, optimizer, mps=mps)
    return dict(kind='exact-stateful-best5-fork-new-data-recipe', parent_epoch=5,
                parent_lrs=rates, optimizer_transferred=True, rng_transferred=True,
                parameter_order=sweep.parameter_order(model))


def regression_review(summaries):
    """Stop after two adjacent full60 blocks fall more than ten index points."""
    rows = []; streak = 0; previous = None
    for value in sorted(summaries, key=lambda item:item['epoch']):
        if not value.get('selectable') or value.get('flights') != 60:
            raise ValueError('Regression review only accepts verified complete full60 results')
        epoch = value['epoch']
        if type(epoch) is not int or epoch < 5 or epoch % 5:
            raise ValueError('Regression review requires registered five-epoch blocks')
        navigation = round(value['scenario_success_rates']['baseline']*20)
        low = PARENT_SCORE-value['score'] > .10+1e-12 and navigation <= 5
        streak = (streak+1 if previous is not None and epoch == previous+5 else 1) if low else 0
        rows.append(dict(epoch=epoch,score_normalized=value['score'],index_points=value['score']*100,
                         navigation_goals=navigation,strong_regression=low,consecutive_blocks=streak))
        previous = epoch
    return dict(parent_score_normalized=PARENT_SCORE,parent_index_points=PARENT_SCORE*100,
                threshold_normalized=PARENT_SCORE-.10,threshold_index_points=(PARENT_SCORE-.10)*100,
                criterion='two consecutive complete five-epoch evaluations strictly >10 index points below parent and navigation <=5/20',
                evaluations=rows,stop=any(row['consecutive_blocks']>=2 for row in rows))


def lr_factor(epoch):
    if type(epoch) is not int or not 1 <= epoch <= 20:
        raise ValueError('Targeted epochs must be 1..20')
    return 1. if epoch <= 5 else .1+.9*(1+math.cos(math.pi*(epoch-5)/15))/2


def set_epoch_lr(optimizer, identity, epoch):
    rates = identity['initialization']['parent_lrs']; scale = identity['lr_scale']*lr_factor(epoch)
    if len(rates) != len(optimizer.param_groups): raise ValueError('Optimizer LR group count differs')
    for group, rate in zip(optimizer.param_groups, rates): group['lr'] = rate*scale


def schedule(epoch):
    return dict(kind='best5-lr-scale-flat5-cosine-point1-at20', total_epochs=20, last_epoch=epoch)


def checkpoint(model, optimizer, identity, epoch, wall, *, mps=True):
    saved = capture_checkpoint(model, optimizer, identity, epoch, wall, mps=mps)
    saved['schedule'] = schedule(epoch); saved['parameter_order'] = sweep.parameter_order(model)
    return saved


def restore_checkpoint(saved, model, optimizer, identity, *, mps=True):
    rates = sweep.validate_learning_state(saved, model, identity=identity)
    epoch = saved.get('epoch'); wall = saved.get('cumulative_wall_seconds')
    if (type(epoch) is not int or not 1 <= epoch <= 20 or saved.get('schedule') != schedule(epoch)
            or saved.get('parameter_order') != sweep.parameter_order(model)
            or not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall < 0):
        raise ValueError('Targeted checkpoint schedule/counters/order differ')
    expected = [rate*identity['lr_scale']*lr_factor(epoch) for rate in identity['initialization']['parent_lrs']]
    if rates != expected: raise ValueError('Targeted checkpoint learning rates differ')
    sweep.apply_state(saved, model, optimizer, mps=mps)


def repair_records(path, split, seen, module, guard=lambda: None):
    """Qualify exact registered episodes and every provenance payload before learning."""
    path = Path(path); value = json.loads(path.read_text()); root = path.parent.resolve()
    if (value.get('schema') != module.SCHEMA or value.get('contract') != MODEL_CONTRACT
            or value.get('split') != split or split not in ('train', 'validation')
            or value.get('status') != 'complete' or value.get('eligible_for_training') is not True
            or value.get('registered_plan') != module.flight_plan(split)
            or value.get('source_hashes') != module.source_identity()
            or value.get('simulator_only') is not True or value.get('policy_inference') is not False
            or value.get('device') != 'cpu_physics_only' or value.get('injected_dependencies')):
        raise ValueError('Qualified immutable scripted-repair manifest contract differs')
    sidecar = json.loads(path.with_name('manifest.sha256.json').read_text())
    if sidecar.get('sha256') != digest(path): raise ValueError('Repair manifest hash sidecar differs')
    for name, checksum in value['source_hashes'].items():
        if Path(name).name != name or digest(root/'source-snapshot'/name) != checksum:
            raise ValueError('Repair collector source snapshot differs')
    rows = value['episodes']; plan = module.flight_plan(split)
    if len(rows) != len(plan) or len(rows) != 20: raise ValueError('All twenty registered repair families required')
    records = []; seeds = set()
    for row, item in zip(rows, plan):
        guard(); seed = row['seed']
        if any(row.get(key) != expected for key, expected in item.items()) or type(seed) is not int or seed in seen or seed in seeds:
            raise ValueError('Repair scene identity/order/overlap differs')
        frames = module.check_episode(root, row, require_eligible=True)
        source = (root/row['directory']/'arrays.npz').resolve()
        if not source.is_relative_to(root): raise ValueError('Repair payload escaped corpus')
        records.append(dict(path=source, frames=frames, seed=seed, sha256=row['files']['arrays.npz']['sha256'],
                            family=row['family'], scenario=row['scenario'], episode_id=row['episode_id']))
        seeds.add(seed)
    if value.get('qualified_flights') != 20 or value.get('total_frames') != sum(row['frames'] for row in records):
        raise ValueError('Qualified repair manifest totals differ')
    seen.update(seeds)
    return records


def dataset_records(data, hard_data, finish_data, wall_data, guard=lambda: None):
    from . import recovery96_hardcases as hard
    roots = dict(base=Path(data), hard=Path(hard_data), finish=Path(finish_data), wall=Path(wall_data))
    seen = set(); cohorts = {}; manifests = {}
    for kind in ('base', 'hard', 'finish', 'wall'):
        splits = ('validation',) if kind == 'hard' else ('train', 'validation')
        for split in splits:
            path = roots[kind]/split/'manifest.json'; manifests[kind+'_'+split] = digest(path)
            if kind in REPAIR_MODULES:
                module = importlib.import_module('.'+REPAIR_MODULES[kind], __package__)
                records = repair_records(path, split, seen, module, guard)
            else:
                loader = base.manifest_records if kind == 'base' else hard.manifest_records
                options = {'expected_student_sha256': DATA_STUDENT_SHA256} if kind == 'base' else {}
                records = loader(path, split, seen, guard, **options)
                value = json.loads(path.read_text())
                if value.get('injected_dependencies'): raise ValueError('Injected production corpus is forbidden')
                lookup = {row['directory']: row for row in value['episodes']}
                for row in records:
                    registered = lookup[row['path'].parent.name]
                    row.update(family=registered['family'], scenario=registered['scenario'], episode_id=registered['episode_id'])
            for row in records: row['corpus'] = kind
            cohorts[kind+'_'+split] = records
    for key, expected in (('base_train',(160,47373)), ('base_validation',(80,23616)), ('hard_validation',(20,16404)),
                          ('finish_train',(20,17175)), ('finish_validation',(20,17157))):
        if (len(cohorts[key]),sum(row['frames'] for row in cohorts[key])) != expected:
            raise ValueError('Registered corpus counts differ: '+key)
    return cohorts, manifests, roots


def load_episode(record, guard=lambda: None):
    guard()
    if digest(record['path']) != record['sha256']: raise ValueError('Episode payload changed before full-history read')
    with np.load(record['path'], allow_pickle=False) as archive: raw = {key: archive[key].copy() for key in archive.files}
    if record['corpus']=='policy':
        from .recovery96_policy_repair import validate
        validate(raw,record['takeover_step'])
    elif record['corpus'] in REPAIR_MODULES:
        importlib.import_module('.'+REPAIR_MODULES[record['corpus']], __package__).validate_arrays(raw)
    elif record['corpus'] == 'hard':
        from .recovery96_hardcases import validate_episode_arrays
        validate_episode_arrays(raw)
    else:
        from .recovery96_collection import validate_episode_arrays
        validate_episode_arrays(raw)
    if len(raw['actions']) != record['frames']: raise ValueError('Full-history frame count changed')
    row = {out: torch.from_numpy(raw[key]) for out, key in [('images','frames'),('state','state'),('maps','maps'),
            ('actions','actions'),('recovery','recovery'),('goal_capture','goal_capture')]}
    row['ordinary'] = ~row['recovery']; row.update({key:record[key] for key in ('corpus','scenario','family','episode_id')})
    row['sweep_weight'] = sweep.turn_finish_weights(row)
    return row


def resume_preflight(model, optimizer, episodes, path, identity, *, guard=lambda: None, device='mps'):
    from .slam_training import assert_tree_close
    mps = device == 'mps'; mode = model.training
    original = capture_checkpoint(model, optimizer, identity, 0, 0., mps=mps)
    probe = [{key:value[:min(16,len(row['actions']))] if isinstance(value,torch.Tensor) else value for key,value in row.items()} for row in episodes]
    path = Path(path)
    if path.exists(): raise ValueError('Preserve previous preflight artifact')
    def update():
        return base.train_batch(model, optimizer, probe, chunk_size=128, training=True, device=device,
                                guard=guard, microbatch_size=1, loss_weight_key='sweep_weight')
    try:
        set_epoch_lr(optimizer, identity, 1); model.train(); update()
        changed = [name for name,value in model.state_dict().items() if not torch.equal(original['model'][name],value.detach().cpu())]
        for prefix in ('backbone.','visual.','telemetry.','map_encoder.','memory.','control.'):
            if not any(name.startswith(prefix) for name in changed): raise RuntimeError('Preflight failed to update '+prefix)
        torch.save(checkpoint(model,optimizer,identity,1,0.,mps=mps),path)
        expected_metrics=update(); expected=checkpoint(model,optimizer,identity,1,0.,mps=mps)
        restore_checkpoint(torch.load(path,map_location='cpu',weights_only=False),model,optimizer,identity,mps=mps)
        observed_metrics=update(); observed=checkpoint(model,optimizer,identity,1,0.,mps=mps)
        for key in ('model','optimizer','torch_rng','mps_rng','python_rng','numpy_rng'): assert_tree_close(expected[key],observed[key])
        for key in expected_metrics: np.testing.assert_allclose(expected_metrics[key],observed_metrics[key],rtol=1e-5,atol=1e-6)
        return dict(passed=True, all_components_updated=True, file_roundtrip=True, batch_size=2,microbatch_size=1,chunk_size=128)
    finally:
        sweep.apply_state(original,model,optimizer,mps=mps); model.train(mode); path.unlink(missing_ok=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','hard-data','finish-data','wall-data','parent','output','nas'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--policy-data',type=Path,required=True)
    parser.add_argument('--parent-sha256', required=True); parser.add_argument('--parent-evaluation',type=Path,required=True); parser.add_argument('--concurrency-qualification',type=Path,required=True); parser.add_argument('--resume',type=Path)
    parser.add_argument('--epochs',type=int,default=20); parser.add_argument('--wall-seconds',type=float,default=28800.)
    parser.add_argument('--lr-scale',type=float,choices=(1.,.25),default=.25)
    parser.add_argument('--seed',type=int,default=20261110)
    parser.add_argument('--max-pending-evaluations',type=int,choices=(1,2),default=2)
    args=parser.parse_args(argv)
    if args.parent_sha256 != PARENT_SHA256 or digest(args.parent) != PARENT_SHA256: raise ValueError('Exact selected best5 parent SHA required')
    if not 1 <= args.epochs <= 20 or not math.isfinite(args.wall_seconds) or not 1 <= args.wall_seconds <= 28800: raise ValueError('Bounded twenty epoch/eight hour cap required')
    strict_mps(); torch.mps.set_per_process_memory_fraction(.35); torch.set_num_threads(4)
    args.nas=verified_nas_path(args.nas); args.output=args.output.resolve()
    if args.output.is_relative_to(Path('/Volumes')): raise ValueError('Active work must remain local')
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.resume and any(args.output.iterdir()): raise ValueError('Fresh targeted run requires empty output')
    prior=json.loads((args.output/'status.json').read_text()) if args.resume and (args.output/'status.json').exists() else {}
    started=time.monotonic(); before=swapouts(); cumulative=base.wall_watermark(prior.get('cumulative_wall_seconds',0.))
    deadline=time.time()+args.wall_seconds-cumulative; epoch_done=0; identity_sha=None; queue=None; last_status=0.; review_evaluations=None
    def elapsed(): return cumulative+time.monotonic()-started
    def guard():
        if elapsed() >= args.wall_seconds: raise TimeoutError('Overall targeted training/evaluation wall cap reached')
        if swapouts() > before: raise RuntimeError('New swapouts during targeted run')
        if queue is not None: queue.poll()
        if review_evaluations is not None: review_evaluations()
    def status(**values):
        nonlocal last_status
        now=time.monotonic()
        if values.get('stage') in ('train','validation') and now-last_status<5: return
        last_status=now
        atomic_json(args.output/'status.json',dict(trainer_contract=TRAINER_CONTRACT,model_contract=MODEL_CONTRACT,
            simulator_only=True,device='mps',run_id=args.output.name,epochs=args.epochs,
            identity_sha256=identity_sha,last_complete_epoch=epoch_done,cumulative_wall_seconds=elapsed(),
            evaluation_state=queue.snapshot() if queue is not None else None,**values))
    lock=args.output/'run.lock'; descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    def terminate(signum,frame):raise KeyboardInterrupt('SIGTERM requested graceful targeted-run shutdown')
    old_term=signal.signal(signal.SIGTERM,terminate)
    try:
        status(stage='preparing')
        cohorts,manifest_hashes,roots=dataset_records(args.data,args.hard_data,args.finish_data,args.wall_data,guard)
        from .recovery96_policy_data import records as policy_records
        seen={r['seed'] for rows in cohorts.values() for r in rows}
        cohorts['policy_train']=policy_records(args.policy_data/'manifest.json',seen,guard)
        manifest_hashes['policy_train']=digest(args.policy_data/'manifest.json')
        train_records=sum((cohorts[name+'_train'] for name in ('base','finish','wall')),[])+cohorts['policy_train']
        ram=base.cache_plan({'train':train_records},20.)
        ram['estimated_bytes']+=sum(row['frames'] for row in train_records)*4
        if ram['estimated_bytes']>20*2**30: raise RuntimeError('Training cache exceeds twenty GiB')
        ram.update(validation_storage='stream full flight one at a time, no temporal reset inside flight',
                   cohorts={name:dict(flights=len(rows),frames=sum(row['frames'] for row in rows)) for name,rows in cohorts.items()})
        atomic_json(args.output/'ram-plan.json',ram)
        cache=[load_episode(row,guard) for row in train_records]
        # Four exposures share the same immutable CPU tensors: ~12% of training frames.
        policy_cache=[row for row in cache if row['corpus']=='policy']
        training_cache=cache+policy_cache*3
        sources=source_identity()
        validate_concurrency_qualification(args.concurrency_qualification,sources)
        from .recovery96_evaluation import summary as flight_summary
        from .recovery96_collection import source_identity as dataset_sources
        parent_result=json.loads(args.parent_evaluation.read_text()); parent_summary=flight_summary(parent_result)
        if (not parent_summary['selectable'] or parent_result.get('checkpoint_sha256')!=PARENT_SHA256
                or parent_result.get('epoch')!=5 or parent_result.get('suite')!='full'
                or parent_result.get('sensor_profile')!='low-drift'
                or parent_result.get('source_hashes')!=dataset_sources()
                or parent_result.get('evaluation_source_sha256')!=sources['recovery96_evaluation.py']
                or abs(parent_summary['score']-PARENT_SCORE)>1e-12):
            raise ValueError('Matched complete selected-parent full60 baseline required')
        identity=dict(trainer_contract=TRAINER_CONTRACT,model_contract=MODEL_CONTRACT,map_mode='visible',
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=sources,
            dataset_source_hashes=dataset_sources(),manifests=manifest_hashes,parent_checkpoint_sha256=PARENT_SHA256,
            parent_evaluation_sha256=digest(args.parent_evaluation),concurrency_qualification_sha256=digest(args.concurrency_qualification),
            data_student_sha256=DATA_STUDENT_SHA256,lr_scale=args.lr_scale,seed=args.seed,batch_size=2,microbatch_size=1,chunk_size=128,
            total_epochs=20,evaluation_every=5,evaluation_suite='full60',sensor_profile='low-drift',
            exposure={name:[dict(episode_id=row['episode_id'],sha256=row['sha256'],frames=row['frames'],corpus=row['corpus'],seed=row['seed']) for row in rows] for name,rows in cohorts.items()},
            recipe=dict(all_weights_trainable=True,batchnorm_running_statistics='frozen',optimizer='AdamW',clip_norm=1.,
                train_order='original 200 flights once plus each of 3 actual-policy repairs four times; full-history length-bucket shuffled B2',
                train_weight='preserved turn_finish weights; policy repair 4x replay; original successful corpus retained',
                validation='separate unweighted base80,hard20,finish20,wall20; streamed complete flights',
                schedule='selected parent LR times explicit scale flat5 then cosine to point1 at20',
                regression_stop='two consecutive complete5epoch blocks score<parent-.10 normalized and navigation<=5/20',
                async_evaluation=dict(max_workers=1,max_pending=args.max_pending_evaluations,overall_budget_includes_final_drain=True)))
        model=RecoveryPolicy().to('mps');optimizer=base.optimizer_for(model)
        parent=torch.load(args.parent,map_location='cpu',weights_only=False)
        identity['initialization']=fork_parent(parent,model,optimizer);del parent
        identity_sha=json_hash(identity)
        if not all(p.requires_grad for p in model.parameters()): raise RuntimeError('Every policy parameter must train')
        if args.resume:
            latest=sorted(args.output.glob('epoch-*.pt'))
            if not latest or args.resume.resolve()!=latest[-1].resolve(): raise ValueError('Resume requires latest complete local checkpoint')
            receipt=json.loads(args.resume.with_suffix('.json').read_text())
            if digest(args.resume)!=receipt['checkpoint_sha256'] or not receipt['nas_verified']: raise ValueError('Resume receipt/hash differs')
            saved=torch.load(args.resume,map_location='cpu',weights_only=False);restore_checkpoint(saved,model,optimizer,identity)
            epoch_done=saved['epoch'];cumulative=base.wall_watermark(cumulative,saved['cumulative_wall_seconds'],receipt['cumulative_wall_seconds']);del saved
            deadline=time.time()+args.wall_seconds-elapsed()
            if epoch_done>=args.epochs: raise ValueError('Resume must extend latest epoch')
        atomic_json(args.output/'identity.json',identity);mirror_file(args.output/'identity.json',args.nas)
        queue=EvaluatorQueue(args.output,deadline_unix=deadline,max_pending=args.max_pending_evaluations)
        queue.poll()
        def audit():
            guard()
            if source_identity()!=sources: raise RuntimeError('Pinned targeted source changed')
            for key,checksum in manifest_hashes.items():
                kind,split=key.rsplit('_',1)
                if digest(args.policy_data/'manifest.json' if kind=='policy' else roots[kind]/split/'manifest.json')!=checksum: raise RuntimeError('Immutable corpus manifest changed')
        evaluated={}
        def collect_results():
            for request,state in queue.inventory():
                if state['state']!='complete' or str(request) in evaluated: continue
                result=verified_result(request); evaluated[str(request)]=result;value=json.loads(request.read_text())
                candidate=dict(epoch=result['epoch'],checkpoint_sha256=result['checkpoint_sha256'],path=value['checkpoint'],
                    score=result['score'],collisions=result['counts']['collision'],evaluation_path=value['result'],summary=result)
                best=args.output/'best-flight.json';old=json.loads(best.read_text()) if best.exists() else None
                if old is None or candidate['score']>old['score']: atomic_json(best,candidate)
                review=regression_review(list(evaluated.values()))
                review_path=args.output/f'review-evaluation-{result["epoch"]:03d}.json'
                if not review_path.exists():atomic_json(review_path,review);mirror_file(review_path,args.nas)
                if review['stop']:raise RuntimeError('Two consecutive complete full60 evaluations show strong regression; review required before further learning')
        review_evaluations=collect_results
        parent_reference=dict(epoch=5,checkpoint_sha256=PARENT_SHA256,path=str(args.parent),score=PARENT_SCORE,
            collisions=parent_summary['counts']['collision'],summary=parent_summary,
            evaluation_path=str(args.parent_evaluation),origin='preserved-selected-parent')
        reference_path=args.output/'parent-reference.json'
        if not reference_path.exists():atomic_json(reference_path,parent_reference)
        mirror_file(reference_path,args.nas)
        best=args.output/'best-flight.json'
        if not best.exists(): atomic_json(best,parent_reference)
        preflight=resume_preflight(model,optimizer,[cache[0],policy_cache[0]],args.output/'resume-preflight.pt',identity,guard=guard)
        preflight_path=args.output/f'preflight-{epoch_done:03d}-{time.time_ns()}.json';atomic_json(preflight_path,preflight);mirror_file(preflight_path,args.nas)
        for epoch in range(epoch_done+1,args.epochs+1):
            audit();collect_results();set_epoch_lr(optimizer,identity,epoch);metrics={};model.train()
            order=base.length_bucket_order(training_cache,2,args.seed+epoch);totals=base.empty_totals();split_started=time.monotonic()
            for offset in range(0,len(order),2):
                value=base.train_batch(model,optimizer,order[offset:offset+2],chunk_size=128,training=True,microbatch_size=1,loss_weight_key='sweep_weight',guard=guard)
                for key in totals:totals[key]+=value[key]
                status(stage='train',epoch=epoch,episodes_done=min(offset+2,len(order)),episodes_total=len(order),frames=totals['frames'],samples_per_second=totals['frames']/max(time.monotonic()-split_started,1e-9))
            metrics['train']=base.summarize(totals);model.eval()
            for kind in ('base','hard','finish','wall'):
                totals=base.empty_totals();rows=cohorts[kind+'_validation']
                for index,record in enumerate(rows):
                    episode=load_episode(record,guard)
                    value=base.train_batch(model,None,[episode],chunk_size=128,training=False,microbatch_size=1,guard=guard)
                    del episode
                    for key in totals:totals[key]+=value[key]
                    status(stage='validation',epoch=epoch,validation_cohort=kind,episodes_done=index+1,episodes_total=len(rows))
                metrics[kind+'_validation']=base.summarize(totals)
            audit();destination=args.output/f'epoch-{epoch:03d}.pt'
            if destination.exists():raise RuntimeError('Preserve completed epoch artifact')
            temporary=destination.with_suffix('.tmp');torch.save(checkpoint(model,optimizer,identity,epoch,elapsed()),temporary);temporary.replace(destination)
            checksum=mirror_file(destination,args.nas)
            receipt=dict(epoch=epoch,metrics=metrics,checkpoint_sha256=checksum,nas_verified=True,cumulative_wall_seconds=elapsed(),
                         new_swapouts=swapouts()-before,learning_rates=[group['lr'] for group in optimizer.param_groups],identity_sha256=identity_sha)
            atomic_json(destination.with_suffix('.json'),receipt);mirror_file(destination.with_suffix('.json'),args.nas)
            epoch_done=epoch;latest=dict(epoch=epoch,checkpoint_sha256=checksum,path=str(destination));atomic_json(args.output/'latest.json',latest)
            val=metrics['base_validation']['mse'];bestval=args.output/'best-validation.json'
            if not bestval.exists() or val<json.loads(bestval.read_text())['mse']:atomic_json(bestval,dict(**latest,mse=val,cohort='base80_shared'))
            print(json.dumps(receipt,allow_nan=False),flush=True)
            if epoch%5==0:
                while queue.poll()['pending']>=args.max_pending_evaluations:
                    guard();collect_results();status(stage='evaluation-backlog-guard',epoch=epoch);time.sleep(2)
                enqueue(args.output,destination,epoch,identity,deadline_unix=deadline,nas=args.nas);queue.poll()
            collect_results();status(stage='epoch-complete',epoch=epoch,latest_checkpoint=latest)
        while queue.poll()['pending']:
            guard();collect_results();status(stage='draining-evaluations',epoch=epoch_done);time.sleep(2)
        collect_results();status(stage='complete')
    except BaseException as error:
        if queue is not None:
            try:queue.abort_pending(f'Trainer stopped: {type(error).__name__}: {error}',budget=isinstance(error,TimeoutError))
            except Exception as cleanup_error:
                atomic_json(args.output/'evaluation-cleanup-error.json',dict(error=str(cleanup_error),original_error=str(error)))
        status(stage='stopped',reason=f'{type(error).__name__}: {error}');raise
    finally:
        lock.unlink(missing_ok=True);signal.signal(signal.SIGTERM,old_term)


if __name__=='__main__': main()
