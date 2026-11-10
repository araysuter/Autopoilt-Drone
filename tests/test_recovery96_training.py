import copy
import random
import numpy as np
import pytest
import torch
from torch import nn
from drone_nav import recovery96_training as training
from drone_nav.recovery96_model import MODEL_CONTRACT


class CarryProbe(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.tensor(.25));self.incoming=[]
    def initial_state(self,n):return self.weight.new_zeros(n,1)
    def sequence(self,images,states,maps,hidden=None):
        self.incoming.append(hidden.detach().clone())
        out=[]
        for index in range(images.shape[1]):
            hidden=hidden+states[:,index,:1]
            out.append((hidden*self.weight).expand(-1,3))
        return torch.stack(out,1),hidden
    def metadata(self):return dict(model_contract=MODEL_CONTRACT)


def episode(n,scale=1):
    return dict(images=torch.zeros(n,224,224,3,dtype=torch.uint8),
        state=torch.ones(n,13)*scale,maps=torch.zeros(n,3,96,96,dtype=torch.uint8),
        actions=torch.zeros(n,3),ordinary=torch.arange(n)%2==0,recovery=torch.arange(n)%2==1,
        goal_capture=torch.arange(n)==n-1,scenario='baseline')


def test_balanced_scenario_sampling_preserves_order_inside_each_flight():
    a=episode(2);b=episode(3);c=episode(4);c['scenario']='overshoot'
    order=training.balanced_order([a,b,c],7)
    assert len(order)==4
    assert sum(e['scenario']=='baseline' for e in order)==2
    assert sum(e['scenario']=='overshoot' for e in order)==2
    assert all(any(e is candidate for candidate in [a,b,c]) for e in order)
    assert [id(e) for e in order]==[id(e) for e in training.balanced_order([a,b,c],7)]
    for e in order:assert torch.equal(e['state'],torch.ones(len(e['actions']),13))


def test_padding_mask_hidden_carry_and_flight_isolation():
    episodes=[episode(5),episode(2,3)]
    model=CarryProbe()
    result=training.train_batch(model,None,episodes,chunk_size=2,training=False,device='cpu')
    assert result['frames']==7 and result['updates']==0
    assert [x.tolist() for x in model.incoming]==[[[0.],[0.]],[[2.],[6.]],[[4.],[6.]]]
    expected=(np.arange(1,6)*.25)**2
    # Second flight has predictions .75,1.5; padded outputs add no loss.
    np.testing.assert_allclose(result['squared'],np.repeat(expected.sum()+.75**2+1.5**2,3))
    single=CarryProbe()
    a=training.train_batch(single,None,[episodes[0]],chunk_size=2,training=False,device='cpu')
    b=training.train_batch(single,None,[episodes[1]],chunk_size=2,training=False,device='cpu')
    np.testing.assert_allclose(result['squared'],a['squared']+b['squared'])
    assert episodes[0]['maps'].dtype==torch.uint8


def test_unweighted_objective_independent_of_diagnostic_group_counts():
    e=episode(4);model=CarryProbe()
    opt=torch.optim.SGD(model.parameters(),lr=0.)
    result=training.train_batch(model,opt,[e],chunk_size=4,training=True,device='cpu')
    e['ordinary']=torch.ones(4,dtype=torch.bool);e['recovery']=torch.zeros(4,dtype=torch.bool)
    second=training.train_batch(model,opt,[e],chunk_size=4,training=True,device='cpu')
    np.testing.assert_array_equal(result['squared'],second['squared'])
    assert result['recovery_frames']==2 and second['recovery_frames']==0
    metrics=training.summarize(result)
    assert metrics['mse']==pytest.approx((.25**2+.5**2+.75**2+1)/4)
    assert metrics['goal_capture_frames']==1
    assert metrics['ordinary_mse_per_action']==pytest.approx([(.25**2+.75**2)/2]*3)


def test_cache_budget_rejects_before_allocating_large_raw_data():
    records={'train':[dict(frames=100)],'validation':[dict(frames=50)]}
    value=training.cache_plan(records,1.)
    assert value['frames']==150 and value['estimated_bytes']>150*150000
    with pytest.raises(RuntimeError):training.cache_plan(records,.0001)


def test_resume_replays_next_update_and_schedule_exactly():
    random.seed(7);np.random.seed(7);torch.manual_seed(7)
    model=CarryProbe();opt=torch.optim.AdamW(model.parameters(),lr=.003)
    identity=dict(contract='test');episodes=[episode(4)]
    training.train_batch(model,opt,episodes,chunk_size=2,training=True,device='cpu')
    saved=training.checkpoint(model,opt,identity,2,4.,mps=False)
    training.train_batch(model,opt,episodes,chunk_size=2,training=True,device='cpu')
    expected=copy.deepcopy(model.state_dict());expectedopt=copy.deepcopy(opt.state_dict())
    training.restore_checkpoint(saved,model,opt,identity,mps=False)
    training.train_batch(model,opt,episodes,chunk_size=2,training=True,device='cpu')
    for name,value in expected.items():torch.testing.assert_close(model.state_dict()[name],value,rtol=0,atol=0)
    for key,value in expectedopt['state'][0].items():torch.testing.assert_close(opt.state_dict()['state'][0][key],value,rtol=0,atol=0)
    with pytest.raises(ValueError):training.restore_checkpoint(saved,model,opt,{},mps=False)
    assert training.lr_factor(1)==.5 and training.lr_factor(2)==1.
    assert training.lr_factor(50)==pytest.approx(.1)
    assert all(training.lr_factor(i)>=training.lr_factor(i+1) for i in range(2,50))


def test_actual_map96_file_roundtrip_preflight_preserves_initial_learning_state(tmp_path):
    from drone_nav.recovery96_model import RecoveryPolicy
    from tests.test_slam_model import TinyBackbone
    from drone_nav.slam_training import assert_tree_close
    torch.set_num_threads(2);torch.manual_seed(70)
    model=RecoveryPolicy(backbone=TinyBackbone())
    optimizer=training.optimizer_for(model)
    e=episode(3);e['images']=torch.randint(256,e['images'].shape,dtype=torch.uint8)
    e['maps'][:,1,30:40,40:50]=1;e['actions'][:,0]=.7
    identity=dict(model_contract=MODEL_CONTRACT,test=True)
    before=training.capture_checkpoint(model,optimizer,identity,0,0.,mps=False)
    proof=tmp_path/'roundtrip.pt'
    result=training.resume_preflight(model,optimizer,[e],proof,identity,
        device='cpu',chunk_size=2)
    after=training.capture_checkpoint(model,optimizer,identity,0,0.,mps=False)
    assert result['passed'] and result['file_roundtrip'] and not proof.exists()
    for key in ('model','optimizer','torch_rng','python_rng','numpy_rng'):
        assert_tree_close(before[key],after[key])


def test_length_buckets_preserve_flights_chronology_and_neighbor_pairing():
    episodes=[dict(actions=torch.zeros(n,3),state=torch.arange(n)) for n in [800,100,820,110,120,810,130]]
    original={id(e):e['state'].clone() for e in episodes}
    for seed in (None,3,11):
        ordered=training.length_bucket_order(episodes,2,seed)
        assert sorted(map(id,ordered))==sorted(map(id,episodes))
        assert [id(e) for e in ordered]==[id(e) for e in training.length_bucket_order(episodes,2,seed)]
        for index in range(0,6,2):
            pair=ordered[index:index+2]
            assert abs(len(pair[0]['actions'])-len(pair[1]['actions']))<=10
        for e in ordered:torch.testing.assert_close(e['state'],original[id(e)],rtol=0,atol=0)
    assert [len(e['actions']) for e in training.length_bucket_order(episodes,2)]==[100,110,120,130,800,810,820]


def test_resume_wall_watermark_never_resets_prior_runtime_budget():
    assert training.wall_watermark(120.,90.,100.)==120.
    assert training.wall_watermark()==0.
    for value in (-1.,float('nan'),float('inf'),'12'):
        with pytest.raises(ValueError):training.wall_watermark(0.,value)


def test_resume_cannot_skip_required_full_flight_evaluation(tmp_path):
    import json
    from tests.test_recovery96_evaluation import result
    identity=dict(evaluation_every=5,dataset_source_hashes={'sensor':'a'},
                  source_sha256={'recovery96_evaluation.py':'b'})
    training.require_resume_evaluation(tmp_path,4,'a'*64,identity)
    with pytest.raises(RuntimeError,match='missing'):
        training.require_resume_evaluation(tmp_path,5,'a'*64,identity)
    value=result();value.update(source_hashes={'sensor':'a'},evaluation_source_sha256='b')
    path=tmp_path/'evaluation-005.json';path.write_text(json.dumps(value))
    training.require_resume_evaluation(tmp_path,5,'a'*64,identity)
    value['complete']=False;path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match='incomplete'):
        training.require_resume_evaluation(tmp_path,5,'a'*64,identity)
    value=result();value.update(source_hashes={'sensor':'a'},evaluation_source_sha256='b',checkpoint_sha256='c'*64)
    path.write_text(json.dumps(value))
    with pytest.raises(RuntimeError,match='invalid'):
        training.require_resume_evaluation(tmp_path,5,'a'*64,identity)


@pytest.mark.parametrize('weighted',[False,True])
def test_actual_microbatch_matches_logical_batch_with_unequal_flights_and_padding(weighted):
    from drone_nav.recovery96_model import RecoveryPolicy
    from tests.test_slam_model import TinyBackbone
    torch.set_num_threads(2);torch.manual_seed(91)
    full=RecoveryPolicy(backbone=TinyBackbone());micro=copy.deepcopy(full)
    episodes=[episode(5),episode(4)]
    for e in episodes:
        e['images']=torch.randint(256,e['images'].shape,dtype=torch.uint8)
        e['state']=torch.randn_like(e['state'])
        e['actions']=torch.rand_like(e['actions'])-.5
        e['maps']=torch.randint(2,e['maps'].shape,dtype=torch.uint8)
        if weighted:e['sweep_weight']=torch.arange(1,len(e['actions'])+1,dtype=torch.float32)
    loss_key='sweep_weight' if weighted else None
    class CaptureSGD(torch.optim.SGD):
        def __init__(self,parameters):
            super().__init__(parameters,lr=.002);self.gradients=[]
        def step(self,closure=None):
            self.gradients.append([p.grad.detach().clone() for group in self.param_groups for p in group['params']])
            return super().step(closure)
    opt_full=CaptureSGD(full.parameters())
    opt_micro=CaptureSGD(micro.parameters())
    a=training.train_batch(full,opt_full,episodes,chunk_size=3,training=True,device='cpu',loss_weight_key=loss_key)
    b=training.train_batch(micro,opt_micro,episodes,chunk_size=3,training=True,device='cpu',microbatch_size=1,loss_weight_key=loss_key)
    assert a['updates']==b['updates']==2 and a['frames']==b['frames']==9
    for full_step,micro_step in zip(opt_full.gradients,opt_micro.gradients):
        for full_grad,micro_grad in zip(full_step,micro_step):
            torch.testing.assert_close(full_grad,micro_grad,rtol=2e-5,atol=1e-7)
    for key in a:np.testing.assert_allclose(a[key],b[key],rtol=1e-5,atol=1e-6)
    for name,value in full.state_dict().items():
        torch.testing.assert_close(value,micro.state_dict()[name],rtol=1e-5,atol=1e-6)
    # Validation is also independent of how flight parts are grouped.
    a=training.train_batch(full,None,episodes,chunk_size=3,training=False,device='cpu')
    b=training.train_batch(full,None,episodes,chunk_size=3,training=False,device='cpu',microbatch_size=1)
    for key in a:np.testing.assert_allclose(a[key],b[key],rtol=1e-5,atol=1e-6)


def test_microbatch_adamw_resume_replays_next_update_and_rng():
    model=CarryProbe();optimizer=torch.optim.AdamW(model.parameters(),lr=.003)
    episodes=[episode(5),episode(3,2)]
    identity=dict(memory_mode='flight_microbatch1',effective_batch=2,chunk_size=2)
    training.train_batch(model,optimizer,episodes,chunk_size=2,training=True,device='cpu',microbatch_size=1)
    saved=training.checkpoint(model,optimizer,identity,2,4.,mps=False)
    expected_metrics=training.train_batch(model,optimizer,episodes,chunk_size=2,training=True,device='cpu',microbatch_size=1)
    expected=training.checkpoint(model,optimizer,identity,2,4.,mps=False)
    training.restore_checkpoint(saved,model,optimizer,identity,mps=False)
    observed_metrics=training.train_batch(model,optimizer,episodes,chunk_size=2,training=True,device='cpu',microbatch_size=1)
    observed=training.checkpoint(model,optimizer,identity,2,4.,mps=False)
    from drone_nav.slam_training import assert_tree_close
    for key in ('model','optimizer','torch_rng','numpy_rng','python_rng'):
        assert_tree_close(expected[key],observed[key])
    for key in expected_metrics:np.testing.assert_array_equal(expected_metrics[key],observed_metrics[key])


def test_microbatch_requires_frozen_bn_and_positive_size():
    for size in (0,-1,1.5,True):
        with pytest.raises(ValueError):
            training.train_batch(CarryProbe(),None,[episode(2)],training=False,device='cpu',microbatch_size=size)
    model=CarryProbe();model.bn=nn.BatchNorm1d(1)
    with pytest.raises(ValueError,match='frozen BatchNorm'):
        training.train_batch(model,None,[episode(2)],training=False,device='cpu',microbatch_size=1)


def test_weighted_loss_uses_shared_valid_weight_sum_and_keeps_reports_unweighted():
    model=CarryProbe();model.weight.data.fill_(.01)
    episodes=[episode(3),episode(2,2)]
    episodes[0]['loss_weight']=torch.tensor([1.,2.,4.])
    episodes[1]['loss_weight']=torch.tensor([3.,1.])
    class CaptureSGD(torch.optim.SGD):
        def step(self,closure=None):
            self.gradient=self.param_groups[0]['params'][0].grad.clone()
            return super().step(closure)
    optimizer=CaptureSGD(model.parameters(),lr=0.)
    result=training.train_batch(model,optimizer,episodes,chunk_size=3,training=True,device='cpu',
        microbatch_size=1,loss_weight_key='loss_weight')
    assert optimizer.gradient.item()==pytest.approx(.02*73/11,rel=1e-6)
    np.testing.assert_allclose(result['squared'],np.repeat(.01**2*34,3),rtol=1e-6)
    assert result['frames']==5 and result['updates']==1


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),0.,-1.])
def test_rejects_nonfinite_or_nonpositive_frame_weights_before_updating(bad):
    e=episode(3);e['loss_weight']=torch.ones(3);e['loss_weight'][1]=bad
    model=CarryProbe();before=model.weight.detach().clone()
    optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    with pytest.raises(ValueError,match='positive finite'):
        training.train_batch(model,optimizer,[e],training=True,device='cpu',microbatch_size=1,loss_weight_key='loss_weight')
    torch.testing.assert_close(model.weight,before,rtol=0,atol=0)


@pytest.mark.parametrize('value',[None,torch.ones(3,1),torch.ones(3,dtype=torch.int64)])
def test_rejects_missing_or_malformed_weight_vectors(value):
    e=episode(3)
    if value is not None:e['loss_weight']=value
    with pytest.raises(ValueError,match='positive finite'):
        training.train_batch(CarryProbe(),None,[e],training=False,device='cpu',loss_weight_key='loss_weight')
