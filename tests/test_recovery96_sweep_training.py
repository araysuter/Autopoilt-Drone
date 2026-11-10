import copy
import random
import numpy as np
import pytest
import torch
from torch import nn
from drone_nav import recovery96_sweep_training as sweep
from drone_nav import recovery96_training as base
from drone_nav.recovery96_model import MODEL_CONTRACT
from drone_nav.velocity_training import capture_checkpoint


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=nn.Linear(3,4);self.visual=nn.Linear(4,4)
        self.telemetry=nn.Linear(13,4);self.map_encoder=nn.Linear(3,4)
        self.memory=nn.GRUCell(12,4);self.control=nn.Linear(4,3)
    def metadata(self): return {'model_contract':MODEL_CONTRACT}
    def initial_state(self,batch): return self.control.weight.new_zeros(batch,4)
    def sequence(self,images,state,maps,hidden=None):
        batch,steps=images.shape[:2]
        hidden=self.initial_state(batch) if hidden is None else hidden
        pixels=images.float().mean((2,3))/255.
        outputs=[]
        for i in range(steps):
            visual=self.visual(self.backbone(pixels[:,i]))
            telemetry=self.telemetry(state[:,i])
            mapped=self.map_encoder(maps[:,i].mean((-1,-2)))
            hidden=self.memory(torch.cat((visual,telemetry,mapped),-1),hidden)
            outputs.append(torch.tanh(self.control(hidden)))
        return torch.stack(outputs,1),hidden


def episode(length=4):
    return dict(images=torch.randint(0,256,(length,4,4,3),dtype=torch.uint8),state=torch.randn(length,13),
        maps=torch.randint(0,2,(length,3,6,6),dtype=torch.uint8),actions=torch.randn(length,3)*.2,
        ordinary=torch.ones(length,dtype=torch.bool),recovery=torch.zeros(length,dtype=torch.bool),goal_capture=torch.zeros(length,dtype=torch.bool))


def initialized():
    torch.manual_seed(7);np.random.seed(7);random.seed(7)
    model=TinyPolicy();optimizer=base.optimizer_for(model)
    base.train_batch(model,optimizer,[episode(),episode(3)],training=True,device='cpu',microbatch_size=1)
    saved=capture_checkpoint(model,optimizer,{'trainer_contract':base.TRAINER_CONTRACT},10,1.,mps=False)
    return model,optimizer,saved


def identity(arm='control'):
    return {'arm_spec':sweep.arm_spec(arm),'initialization':{'parent_lrs':[1e-5,1e-4]}}


def test_stateful_fork_transfers_identical_weights_moments_and_rng():
    _,_,saved=initialized();first=TinyPolicy();second=TinyPolicy()
    first_optimizer=base.optimizer_for(first);second_optimizer=base.optimizer_for(second)
    receipt=sweep.fork_parent(saved,first,first_optimizer,mps=False)
    first_draw=(torch.rand(3),np.random.rand(3),random.random())
    sweep.fork_parent(saved,second,second_optimizer,mps=False)
    second_draw=(torch.rand(3),np.random.rand(3),random.random())
    for name,value in first.state_dict().items(): torch.testing.assert_close(value,second.state_dict()[name],rtol=0,atol=0)
    for group in first_optimizer.state_dict()['state']:
        for key,value in first_optimizer.state_dict()['state'][group].items():
            torch.testing.assert_close(value,second_optimizer.state_dict()['state'][group][key],rtol=0,atol=0)
    torch.testing.assert_close(first_draw[0],second_draw[0]);np.testing.assert_array_equal(first_draw[1],second_draw[1]);assert first_draw[2]==second_draw[2]
    assert receipt['optimizer_transferred'] and receipt['rng_transferred'] and receipt['parent_epoch']==10


def test_fork_rejects_parent_contract_order_and_invalid_moments_before_loading():
    model,_,saved=initialized()
    for mutate in ('epoch','order','moment','contract'):
        bad=copy.deepcopy(saved)
        if mutate=='epoch': bad['epoch']=5
        if mutate=='order': bad['optimizer']['param_groups'][1]['params'].reverse()
        if mutate=='moment': bad['optimizer']['state'][0]['exp_avg'].fill_(float('nan'))
        if mutate=='contract': bad['metadata']['model_contract']='map96-old'
        with pytest.raises(ValueError): sweep.validate_learning_state(bad,model,parent=True)


def test_loss_weight_thresholds_use_only_observed_horizontal_goal_and_targets():
    state=torch.zeros(9,13);state[:,:2]=torch.tensor([.4,0.]);state[:,2]=99.
    actions=torch.zeros(9,3)
    actions[0,1]=.151;actions[1,2]=-.251
    actions[2,0]=.051;actions[3,0]=.051;state[3,0]=.22
    actions[4,0]=.051;state[4,0]=.6
    actions[5,0]=.051;state[5,0]=.601
    actions[6,0]=.051;state[6,0]=.219
    actions[7,1]=.15;state[7,0]=1.
    actions[8,2]=.25
    torch.testing.assert_close(sweep.turn_finish_weights({'state':state,'actions':actions}),torch.tensor([2.,2.,2.,2.,2.,1.,1.,1.,1.]))


def test_schedule_flat_pilot_then_monotonic_decay_and_scaled_parent_rates():
    assert [sweep.lr_factor(epoch) for epoch in range(1,6)]==[1.]*5
    assert sweep.lr_factor(6)<1. and sweep.lr_factor(50)==pytest.approx(.1)
    assert all(sweep.lr_factor(epoch)>=sweep.lr_factor(epoch+1) for epoch in range(1,50))
    model=TinyPolicy();optimizer=base.optimizer_for(model)
    sweep.set_epoch_lr(optimizer,[2e-5,2e-4],'gentle_lr',5)
    assert [group['lr'] for group in optimizer.param_groups]==[5e-6,5e-5]


def flights():
    result=[]
    for family in range(20):
        for layout in range(2):
            for scenario in ('baseline','near-goal-overshoot','cross-track-late-correction','dagger'):
                result.append(dict(family=str(family),scenario=scenario,episode_id=f'{family}-{layout}-{scenario}',marker='base'))
    hard=[dict(family=str(family),scenario='full-route-hardcase',episode_id=f'hard-{family}',marker='hard') for family in range(20)]
    return result,hard


def test_hardcase_replaces_exactly_one_baseline_per_family_without_oversampling():
    original,hard=flights();result=sweep.select_training(original,hard,'hardcase_data')
    assert len(result)==160 and sum(row['marker']=='hard' for row in result)==20
    for family in map(str,range(20)):
        family_rows=[row for row in result if row['family']==family]
        assert len(family_rows)==8 and sum(row['scenario']=='baseline' for row in family_rows)==2
        assert sum(row['marker']=='hard' for row in family_rows)==1
    assert sweep.select_training(original,hard,'control')==original
    assert all(row['scenario']=='full-route-hardcase' for row in hard)
    with pytest.raises(ValueError): sweep.select_training(original,hard[:-1],'hardcase_data')


def test_exact_within_arm_resume_and_identity_schedule_rejection(tmp_path):
    model,optimizer,_=initialized();ident=identity()
    sweep.set_epoch_lr(optimizer,ident['initialization']['parent_lrs'],'control',5)
    saved=sweep.checkpoint(model,optimizer,ident,5,2.,mps=False)
    path=tmp_path/'epoch5.pt';torch.save(saved,path)
    restored=TinyPolicy();restored_optimizer=base.optimizer_for(restored)
    sweep.restore_checkpoint(torch.load(path,weights_only=False),restored,restored_optimizer,ident,mps=False)
    for key,value in model.state_dict().items(): torch.testing.assert_close(restored.state_dict()[key],value,rtol=0,atol=0)
    with pytest.raises(ValueError): sweep.restore_checkpoint(saved,restored,restored_optimizer,identity('gentle_lr'),mps=False)
    broken=copy.deepcopy(saved);broken['schedule']['last_epoch']=4
    with pytest.raises(ValueError): sweep.restore_checkpoint(broken,restored,restored_optimizer,ident,mps=False)
    broken=copy.deepcopy(saved);broken['optimizer']['param_groups'][0]['lr']*=2
    with pytest.raises(ValueError): sweep.restore_checkpoint(broken,restored,restored_optimizer,ident,mps=False)


def test_actual_microbatch_resume_preflight_restores_entry_learning_state(tmp_path):
    model,optimizer,_=initialized();ident=identity('turn_finish_balance')
    # The preflight checkpoint must follow the branch LR schedule as real runs do.
    sweep.set_epoch_lr(optimizer,ident['initialization']['parent_lrs'],'turn_finish_balance',1)
    rows=[episode(),episode(3)]
    for row in rows: row['sweep_weight']=sweep.turn_finish_weights(row)
    before=capture_checkpoint(model,optimizer,ident,0,0.,mps=False)
    result=sweep.resume_preflight(model,optimizer,rows,tmp_path/'probe.pt',ident,device='cpu')
    assert result['passed'] and result['microbatch_size']==1 and result['file_roundtrip']
    after=capture_checkpoint(model,optimizer,ident,0,0.,mps=False)
    from drone_nav.slam_training import assert_tree_close
    for key in ('model','optimizer','torch_rng','python_rng','numpy_rng'): assert_tree_close(before[key],after[key])
