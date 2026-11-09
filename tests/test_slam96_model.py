import pytest
import torch
from torch import nn
from drone_nav.slam96_model import SlamVelocityPolicy, MODEL_CONTRACT
from drone_nav.slam_model import MODEL_CONTRACT as LEGACY_CONTRACT


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection=nn.Conv2d(3,512,1)
    def forward_features(self,images):
        return self.projection(torch.nn.functional.avg_pool2d(images,56))


def test_map96_streaming_sequence_gradients_and_metadata():
    torch.manual_seed(19)
    model=SlamVelocityPolicy(backbone=TinyBackbone()).eval()
    images=torch.randint(0,256,(1,2,224,224,3),dtype=torch.uint8)
    states=torch.randn(1,2,13);maps=torch.rand(1,2,3,96,96)
    actions,hidden=model.sequence(images,states,maps)
    assert actions.shape==(1,2,3) and hidden.shape==(1,512)
    assert torch.isfinite(actions).all() and actions.abs().max()<=1
    first,h=model(images[:,0],states[:,0],maps[:,0],model.initial_state(1))
    second,h=model(images[:,1],states[:,1],maps[:,1],h)
    torch.testing.assert_close(torch.stack([first,second],1),actions)
    torch.testing.assert_close(h,hidden)
    actions.square().mean().backward()
    for parameter in (model.map_encoder[0].weight,model.map_encoder[7].weight,model.memory.weight_hh):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum()>0
    meta=model.metadata()
    assert meta['model_contract']==MODEL_CONTRACT!=LEGACY_CONTRACT
    assert meta['map_shape']==[3,96,96] and meta['map_spatial_grid']==[64,12,12]
    assert meta['parameters']==sum(p.numel() for p in model.parameters())
    assert model.memory.hidden_size==512 and model.memory.input_size==640
    with pytest.raises(ValueError,match='96,96'): model.encode_map(torch.zeros(1,3,32,32))
    with pytest.raises(ValueError,match='96,96'): model.sequence(images,states,torch.zeros(1,2,3,32,32))


def test_map_encoder_retains_distant_obstacle_spatial_position():
    torch.manual_seed(19)
    model=SlamVelocityPolicy(backbone=TinyBackbone()).eval()
    left=torch.zeros(1,3,96,96);left[:,0,8:12,8:12]=1
    right=left.flip(-1)
    assert not torch.allclose(model.encode_map(left),model.encode_map(right),rtol=1e-5,atol=1e-7)
