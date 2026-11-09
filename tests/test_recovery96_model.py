import pytest
import torch
from torch import nn
from drone_nav.recovery96_model import RecoveryPolicy, load_map96_warmstart, MODEL_CONTRACT
from drone_nav.slam96_model import SlamVelocityPolicy, MODEL_CONTRACT as PARENT

class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__();self.projection=nn.Conv2d(3,512,1)
    def forward_features(self,images):
        return self.projection(torch.nn.functional.avg_pool2d(images,56))


def test_exact_parent_weights_only_new_contract():
    parent=SlamVelocityPolicy(backbone=TinyBackbone())
    child=RecoveryPolicy(backbone=TinyBackbone())
    checkpoint=dict(model=parent.state_dict(),metadata=parent.metadata(),epoch=5,optimizer={'never':'restore'},torch_rng='never restore')
    receipt=load_map96_warmstart(child,checkpoint)
    assert receipt['parent_epoch']==5 and not receipt['optimizer_restored'] and not receipt['rng_restored']
    assert child.metadata()['model_contract']==MODEL_CONTRACT!=PARENT
    for key,value in parent.state_dict().items(): torch.testing.assert_close(child.state_dict()[key],value,rtol=0,atol=0)
    images=torch.zeros(1,224,224,3,dtype=torch.uint8);states=torch.zeros(1,13);maps=torch.zeros(1,3,96,96)
    parent.eval();child.eval()
    with torch.no_grad():
        pa,ph=parent(images,states,maps,parent.initial_state(1));ca,ch=child(images,states,maps,child.initial_state(1))
    torch.testing.assert_close(pa,ca);torch.testing.assert_close(ph,ch)


def test_warmstart_rejects_contract_shape_and_nan_before_mutation():
    child=RecoveryPolicy(backbone=TinyBackbone())
    values={key:value.clone() for key,value in child.state_dict().items()}
    with pytest.raises(ValueError): load_map96_warmstart(child,{'model':values,'metadata':{'model_contract':MODEL_CONTRACT}})
    broken=dict(values);broken['control.2.bias']=torch.full((3,),float('nan'))
    with pytest.raises(ValueError): load_map96_warmstart(child,{'model':broken,'metadata':{'model_contract':PARENT}})
    for key,value in values.items(): torch.testing.assert_close(child.state_dict()[key],value,rtol=0,atol=0)
    broken=dict(values);broken['control.2.bias']=torch.zeros(2)
    with pytest.raises(ValueError): load_map96_warmstart(child,{'model':broken,'metadata':{'model_contract':PARENT}})
