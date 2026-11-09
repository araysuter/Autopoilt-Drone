import inspect

import pytest
import torch
from torch import nn

from drone_nav.velocity_model import VelocityPolicy, MODEL_CONTRACT


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3,512,1)
        self.norm = nn.BatchNorm2d(512)

    def forward_features(self,images):
        return self.norm(self.projection(torch.nn.functional.avg_pool2d(images,56)))


def model():
    torch.manual_seed(4)
    return VelocityPolicy(backbone=TinyBackbone())


def inputs(steps=3):
    return torch.randint(0,256,(1,steps,224,224,3),dtype=torch.uint8),torch.randn(1,steps,13)


def test_contract_shape_bounds_no_action_history():
    policy = model().eval()
    images,states = inputs()
    actions,hidden = policy.sequence(images,states)
    assert actions.shape == (1,3,3) and hidden.shape == (1,512)
    assert actions.abs().max() <= 1
    assert policy.telemetry[0].in_features == 13
    assert 'previous' not in str(inspect.signature(policy.forward))
    metadata = policy.metadata()
    assert metadata['model_contract'] == MODEL_CONTRACT
    assert metadata['previous_action_dim'] == 0
    torch.testing.assert_close(policy.physical_commands(torch.ones(1,3)),torch.tensor([[.55,.55,.8]]))
    with pytest.raises(ValueError,match='uint8'):
        policy(images[:,0].float(),states[:,0],policy.initial_state(1))


def test_streaming_and_split_sequence_carry_without_internal_reset():
    policy = model().eval()
    images,states = inputs(4)
    full,expected = policy.sequence(images,states)
    prefix,hidden = policy.sequence(images[:,:2],states[:,:2])
    suffix,actual = policy.sequence(images[:,2:],states[:,2:],hidden=hidden.detach())
    torch.testing.assert_close(torch.cat((prefix,suffix),dim=1),full)
    torch.testing.assert_close(actual,expected)
    fresh,_ = policy.sequence(images[:,2:],states[:,2:])
    assert not torch.equal(fresh,suffix)


def test_all_visual_memory_and_head_parameters_get_finite_gradient():
    policy = model().train()
    images,states = inputs()
    before = policy.backbone.norm.running_mean.clone()
    prediction,_ = policy.sequence(images,states)
    prediction.square().mean().backward()
    for name,parameter in policy.named_parameters():
        assert parameter.requires_grad, name
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(),name
    for parameter in (policy.backbone.projection.weight,policy.memory.weight_hh,policy.control[-1].weight):
        assert parameter.grad.abs().sum() > 0
    torch.testing.assert_close(before,policy.backbone.norm.running_mean,rtol=0,atol=0)
