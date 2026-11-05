import torch
from torch import nn
from drone_nav.levit_control_model import LevitControlPolicy

class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3,512,1)
        self.norm = nn.BatchNorm2d(512)
    def forward_features(self,x):
        return self.norm(self.projection(torch.nn.functional.avg_pool2d(x,56)))

def model():
    torch.manual_seed(7)
    return LevitControlPolicy(hover_fraction=.27,backbone=TinyBackbone())

def inputs():
    return torch.randint(0,256,(2,3,224,224,3),dtype=torch.uint8),torch.randn(2,3,13),torch.zeros(2,3,4)

def test_sequence_matches_streaming_and_episode_reset():
    m=model().eval();rgb,state,action=inputs()
    all_outputs,final=m.sequence(rgb,state,action)
    hidden=m.initial_state(2);outputs=[]
    for i in range(3):
        out,hidden=m(rgb[:,i],state[:,i],action[:,i],hidden);outputs.append(out)
    torch.testing.assert_close(all_outputs,torch.stack(outputs,1))
    torch.testing.assert_close(final,hidden)
    reset=torch.zeros(2,3,dtype=torch.bool);reset[:,2]=True
    out,hidden=m.sequence(rgb,state,action,reset=reset)
    fresh,h=m(rgb[:,2],state[:,2],action[:,2],m.initial_state(2))
    torch.testing.assert_close(out[:,2],fresh);torch.testing.assert_close(hidden,h)

def test_padding_does_not_change_memory_and_baseline_is_hover():
    m=model();rgb,state,action=inputs()
    valid=torch.tensor([[True,False,False],[True,False,False]])
    out,h=m.sequence(rgb,state,action,valid=valid)
    first,expected=m(rgb[:,0],state[:,0],action[:,0],m.initial_state(2))
    torch.testing.assert_close(h,expected)
    assert torch.count_nonzero(out[:,1:])==0
    physical=m.physical_commands(first)
    assert physical[:,:3].abs().max()<.01
    assert (physical[:,3]-.27).abs().max()<.01

def test_unfrozen_vision_memory_head_gradients_and_fixed_batch_statistics():
    m=model();m.configure_backbone(trainable=True)
    rgb,state,action=inputs()
    before=m.backbone.norm.running_mean.clone()
    out,_=m.sequence(rgb,state,action)
    out.square().mean().backward()
    for parameter in [m.backbone.projection.weight,m.memory.weight_hh,m.control[-1].weight]:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum()>0
    torch.testing.assert_close(before,m.backbone.norm.running_mean,rtol=0,atol=0)
