import copy
import random
import numpy as np
import pytest
import torch
from torch import nn
from drone_nav import slam96_training as training
from drone_nav.slam96_model import MODEL_CONTRACT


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
        actions=torch.zeros(n,3),critical=torch.arange(n)%2==0)


def test_critical_definition_and_global_equal_group_mass():
    actions=torch.tensor([[.8,0.,0.],[.8,.3,0.],[.3,0.,0.],[.8,0.,-.3]])
    assert training.critical_mask(actions).tolist()==[False,True,True,True]
    assert training.critical_mask(torch.tensor([[.8,0.,0.]]).repeat(100,1),True).sum()==81
    episodes=[episode(4),episode(2)]
    p=training.critical_probability(episodes)
    mask=torch.cat([e['critical'] for e in episodes]);weights=training.balance_weights(mask,p)
    assert weights.mean()==1
    assert weights[mask].sum()==weights[~mask].sum()
    for bad in [0,1,float('nan')]:
        with pytest.raises(ValueError):training.balance_weights(mask,bad)
    with pytest.raises(ValueError):training.critical_probability([dict(actions=actions,critical=torch.ones(4,dtype=torch.bool))])


def test_padding_mask_hidden_carry_and_flight_isolation():
    episodes=[episode(5),episode(2,3)]
    model=CarryProbe()
    result=training.train_batch(model,None,episodes,chunk_size=2,critical_probability=.5,training=False,device='cpu')
    assert result['frames']==7 and result['updates']==0
    assert [x.tolist() for x in model.incoming]==[[[0.],[0.]],[[2.],[6.]],[[4.],[6.]]]
    expected=(np.arange(1,6)*.25)**2
    # Second flight has predictions .75,1.5; padded outputs add no loss.
    np.testing.assert_allclose(result['squared'],np.repeat(expected.sum()+.75**2+1.5**2,3))
    single=CarryProbe()
    a=training.train_batch(single,None,[episodes[0]],chunk_size=2,critical_probability=.5,training=False,device='cpu')
    b=training.train_batch(single,None,[episodes[1]],chunk_size=2,critical_probability=.5,training=False,device='cpu')
    np.testing.assert_allclose(result['squared'],a['squared']+b['squared'])
    assert episodes[0]['maps'].dtype==torch.uint8


def test_training_balanced_objective_and_validation_unweighted():
    e=episode(4);e['critical']=torch.tensor([True,False,False,False]);p=.25
    model=CarryProbe()
    unweighted=training.train_batch(model,None,[e],chunk_size=4,critical_probability=p,training=False,device='cpu')
    opt=torch.optim.SGD(model.parameters(),lr=0.)
    weighted=training.train_batch(model,opt,[e],chunk_size=4,critical_probability=p,training=True,device='cpu')
    np.testing.assert_allclose(unweighted['squared'],weighted['squared'])
    expected=(.25**2*2+(.5**2+.75**2+1.)*(.5/.75))*3
    assert weighted['weighted_sum']==pytest.approx(expected)
    assert unweighted['weighted_sum']==pytest.approx(unweighted['squared'].sum())


def test_resume_replays_next_update_and_schedule_exactly():
    random.seed(7);np.random.seed(7);torch.manual_seed(7)
    model=CarryProbe();opt=torch.optim.AdamW(model.parameters(),lr=.003)
    identity=dict(contract='test');episodes=[episode(4)]
    training.train_batch(model,opt,episodes,chunk_size=2,critical_probability=.5,training=True,device='cpu')
    saved=training.checkpoint(model,opt,identity,2,4.,mps=False)
    training.train_batch(model,opt,episodes,chunk_size=2,critical_probability=.5,training=True,device='cpu')
    expected=copy.deepcopy(model.state_dict());expectedopt=copy.deepcopy(opt.state_dict())
    training.restore_checkpoint(saved,model,opt,identity,mps=False)
    training.train_batch(model,opt,episodes,chunk_size=2,critical_probability=.5,training=True,device='cpu')
    for name,value in expected.items():torch.testing.assert_close(model.state_dict()[name],value,rtol=0,atol=0)
    for key,value in expectedopt['state'][0].items():torch.testing.assert_close(opt.state_dict()['state'][0][key],value,rtol=0,atol=0)
    with pytest.raises(ValueError):training.restore_checkpoint(saved,model,opt,{},mps=False)
    assert training.lr_factor(1)==.5 and training.lr_factor(2)==1.
    assert training.lr_factor(50)==pytest.approx(.1)
    assert all(training.lr_factor(i)>=training.lr_factor(i+1) for i in range(2,50))


def test_actual_map96_file_roundtrip_preflight_preserves_initial_learning_state(tmp_path):
    from drone_nav.slam96_model import SlamVelocityPolicy
    from tests.test_slam_model import TinyBackbone
    from drone_nav.slam_training import assert_tree_close
    torch.set_num_threads(2);torch.manual_seed(70)
    model=SlamVelocityPolicy(backbone=TinyBackbone())
    optimizer=training.optimizer_for(model)
    e=episode(3);e['images']=torch.randint(256,e['images'].shape,dtype=torch.uint8)
    e['maps'][:,1,30:40,40:50]=1;e['actions'][:,0]=.7
    identity=dict(model_contract=MODEL_CONTRACT,test=True)
    before=training.capture_checkpoint(model,optimizer,identity,0,0.,mps=False)
    proof=tmp_path/'roundtrip.pt'
    result=training.resume_preflight(model,optimizer,[e],proof,identity,
        critical_probability=.5,device='cpu',chunk_size=2)
    after=training.capture_checkpoint(model,optimizer,identity,0,0.,mps=False)
    assert result['passed'] and result['file_roundtrip'] and not proof.exists()
    for key in ('model','optimizer','torch_rng','python_rng','numpy_rng'):
        assert_tree_close(before[key],after[key])
