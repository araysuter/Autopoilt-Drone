import copy
import torch
from torch import nn
from drone_nav.levit_control_model import LevitControlPolicy
from drone_nav.levit_training import chunk, pooled

class TokenBackbone(nn.Module):
    def __init__(self):
        super().__init__(); self.proj=nn.Linear(3,512)
    def forward_features(self,x):
        return self.proj(torch.nn.functional.avg_pool2d(x,56).flatten(2).transpose(1,2))

def test_cached_spatial_features_keep_projection_trainable_and_resume():
    torch.manual_seed(9)
    m=LevitControlPolicy(hover_fraction=4/9,backbone=TokenBackbone())
    images=torch.randint(256,(8,224,224,3),dtype=torch.uint8)
    with torch.no_grad(): features=pooled(m,images)
    torch.testing.assert_close(m.visual(features),m.encode(images))
    data={'features':features,'state':torch.randn(8,13),'previous_actions':torch.zeros(8,4)}
    optimizer=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=3e-4)
    def update():
        optimizer.zero_grad();pred,_=chunk(m,data,m.initial_state(1));pred.square().mean().backward()
        assert m.visual[0].weight.grad.abs().sum()>0
        assert m.memory.weight_hh.grad.abs().sum()>0
        assert all(p.grad is None for p in m.backbone.parameters())
        optimizer.step()
    update(); saved=copy.deepcopy((m.state_dict(),optimizer.state_dict()))
    update();expected=copy.deepcopy(m.state_dict())
    m.load_state_dict(saved[0]);optimizer.load_state_dict(saved[1]);update()
    for k,v in expected.items():torch.testing.assert_close(v,m.state_dict()[k],rtol=0,atol=0)
