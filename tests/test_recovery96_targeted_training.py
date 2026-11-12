import copy
import random
import numpy as np
import pytest
import torch
from drone_nav import recovery96_targeted_training as target
from drone_nav import recovery96_sweep_training as sweep
from drone_nav import recovery96_training as base
from drone_nav.velocity_training import capture_checkpoint
from test_recovery96_sweep_training import TinyPolicy, episode, initialized


def best_parent():
    model,optimizer,_ = initialized()
    identity = dict(trainer_contract=sweep.TRAINER_CONTRACT,arm_spec=sweep.arm_spec('turn_finish_balance'))
    return model, optimizer, sweep.checkpoint(model,optimizer,identity,5,4.,mps=False)


def identity():
    return dict(lr_scale=.25,initialization=dict(parent_lrs=[1e-5,3e-4]))


def test_exact_best5_stateful_fork_and_parent_rejection():
    model,optimizer,saved=best_parent(); fresh=TinyPolicy(); opt=base.optimizer_for(fresh)
    receipt=target.fork_parent(saved,fresh,opt,mps=False)
    assert receipt['parent_epoch']==5 and receipt['optimizer_transferred'] and receipt['rng_transferred']
    from drone_nav.slam_training import assert_tree_close
    observed=capture_checkpoint(fresh,opt,saved['identity'],5,4.,mps=False)
    for key in ('model','optimizer','torch_rng','python_rng','numpy_rng'):assert_tree_close(saved[key],observed[key])
    for mutate in ('epoch','arm','schedule','moment'):
        bad=copy.deepcopy(saved)
        if mutate=='epoch':bad['epoch']=10
        if mutate=='arm':bad['identity']['arm_spec']=sweep.arm_spec('control')
        if mutate=='schedule':bad['schedule']['last_epoch']=4
        if mutate=='moment':bad['optimizer']['state'][0]['exp_avg'].fill_(float('nan'))
        with pytest.raises(ValueError):target.fork_parent(bad,fresh,opt,mps=False)


def test_new_recipe_schedule_exact_resume_and_source_data_identity():
    model,opt,_=initialized(); ident=identity();target.set_epoch_lr(opt,ident,5)
    saved=target.checkpoint(model,opt,ident,5,2.,mps=False)
    new=TinyPolicy();newopt=base.optimizer_for(new)
    target.restore_checkpoint(saved,new,newopt,ident,mps=False)
    assert [group['lr'] for group in newopt.param_groups]==[2.5e-6,7.5e-5]
    assert target.lr_factor(20)==pytest.approx(.1)
    with pytest.raises(ValueError):target.restore_checkpoint(saved,new,newopt,{**ident,'manifests':{'new':'different'}},mps=False)
    bad=copy.deepcopy(saved);bad['optimizer']['param_groups'][0]['lr']*=2
    with pytest.raises(ValueError):target.restore_checkpoint(bad,new,newopt,ident,mps=False)


def test_file_resume_preflight_preserves_entry_state_and_updates_all_components(tmp_path):
    model,opt,_=initialized();ident=identity();rows=[episode(),episode(3)]
    for row in rows:row['sweep_weight']=sweep.turn_finish_weights(row)
    before=capture_checkpoint(model,opt,ident,0,0.,mps=False)
    assert target.resume_preflight(model,opt,rows,tmp_path/'probe.pt',ident,device='cpu')['passed']
    after=capture_checkpoint(model,opt,ident,0,0.,mps=False)
    from drone_nav.slam_training import assert_tree_close
    for key in ('model','optimizer','torch_rng','python_rng','numpy_rng'):assert_tree_close(before[key],after[key])


def test_training_full_history_once_no_scenario_oversampling():
    rows=[{**episode(2+i%2),'scenario':'base' if i<160 else 'repair','episode_id':str(i)} for i in range(200)]
    ordered=base.length_bucket_order(rows,2,20261110)
    assert len(ordered)==200 and len({row['episode_id'] for row in ordered})==200
    assert sum(len(row['actions']) for row in ordered)==sum(len(row['actions']) for row in rows)


def test_concurrency_qualification_requires_measured_actual_work_and_exact_source(tmp_path):
    import json
    value=dict(passed=True,device='mps',parent_checkpoint_sha256=target.PARENT_SHA256,
        source_sha256={'source':'hash'},new_swapouts=0,independent_evaluator_process=True,
        serial_training_updates=2,concurrent_training_updates=2,concurrent_evaluation_flights=1,
        serial_frames_per_second=100.,concurrent_frames_per_second=60.,peak_driver_allocated_bytes=1000)
    path=tmp_path/'concurrency.json';path.write_text(json.dumps(value))
    assert target.validate_concurrency_qualification(path,{'source':'hash'})==value
    with pytest.raises(ValueError):target.validate_concurrency_qualification(path,{'source':'changed'})
    for key,bad_value in [('new_swapouts',1),('concurrent_training_updates',0),('independent_evaluator_process',False),('concurrent_frames_per_second',float('nan'))]:
        path.write_text(json.dumps({**value,key:bad_value}))
        with pytest.raises(ValueError):target.validate_concurrency_qualification(path,{'source':'hash'})


def repair_manifest(tmp_path):
    import json
    from types import SimpleNamespace
    from drone_nav.levit_training import digest
    plan=[dict(episode_id=f'train-{index}',directory=f'train-{index}',seed=1920000+index,family=str(index),scenario='repair') for index in range(20)]
    snapshot=tmp_path/'source-snapshot';snapshot.mkdir();(snapshot/'collector.py').write_text('pinned collector')
    sources={'collector.py':digest(snapshot/'collector.py')}
    rows=[{**item,'files':{'arrays.npz':{'sha256':str(index)}},'n':2} for index,item in enumerate(plan)]
    value=dict(schema='repair-v1',contract=target.MODEL_CONTRACT,split='train',status='complete',eligible_for_training=True,
        registered_plan=plan,source_hashes=sources,simulator_only=True,policy_inference=False,device='cpu_physics_only',
        episodes=rows,qualified_flights=20,total_frames=40)
    path=tmp_path/'manifest.json';path.write_text(json.dumps(value))
    (tmp_path/'manifest.sha256.json').write_text(json.dumps({'sha256':digest(path)}))
    module=SimpleNamespace(SCHEMA='repair-v1',flight_plan=lambda split:plan,source_identity=lambda:sources,
                           check_episode=lambda root,row,require_eligible:row['n'])
    return path,module,value


def test_repair_ingress_rejects_overlap_partial_and_changed_collector_snapshot(tmp_path):
    import json
    from drone_nav.levit_training import digest
    path,module,value=repair_manifest(tmp_path);seen=set()
    assert len(target.repair_records(path,'train',seen,module))==20 and len(seen)==20
    with pytest.raises(ValueError,match='overlap'):target.repair_records(path,'train',seen,module)
    with pytest.raises(ValueError):target.repair_records(path,'development',set(),module)
    value['eligible_for_training']=False;path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='manifest contract'):target.repair_records(path,'train',set(),module)
    value['eligible_for_training']=True;path.write_text(json.dumps(value))
    (tmp_path/'manifest.sha256.json').write_text(json.dumps({'sha256':digest(path)}))
    (tmp_path/'source-snapshot'/'collector.py').write_text('changed')
    with pytest.raises(ValueError,match='snapshot'):target.repair_records(path,'train',set(),module)


def test_regression_guard_uses_normalized_units_two_adjacent_complete_blocks():
    def result(epoch,score=.4855,nav=5):
        return dict(epoch=epoch,selectable=True,flights=60,score=score,scenario_success_rates={'baseline':nav/20})
    assert not target.regression_review([result(5)])['stop']
    review=target.regression_review([result(5),result(10)])
    assert review['stop'] and review['parent_index_points']==pytest.approx(60.25)
    assert review['threshold_index_points']==pytest.approx(50.25)
    assert not target.regression_review([result(5),result(15)])['stop']
    assert not target.regression_review([result(5),result(10,nav=6)])['stop']
    assert not target.regression_review([result(5,.5025),result(10,.5025)])['stop']
    with pytest.raises(ValueError):target.regression_review([{**result(5),'selectable':False}])
