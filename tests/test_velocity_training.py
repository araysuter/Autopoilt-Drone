import json
import random

import numpy as np
import pytest
import torch
from torch import nn

from drone_nav import velocity_training as training
from drone_nav.velocity_model import VelocityPolicy, MODEL_CONTRACT
from test_velocity_model import TinyBackbone


def test_initialization_copies_only_original_backbone_and_rejects_trained_parent():
    original = VelocityPolicy(backbone=TinyBackbone())
    fresh = VelocityPolicy(backbone=TinyBackbone())
    before = {k:v.clone() for k,v in fresh.state_dict().items() if not k.startswith('backbone.')}
    checkpoint = dict(model=original.state_dict(),metadata={'model_contract':training.OLD_MODEL_CONTRACT},trained=False)
    training.load_initial_backbone(fresh,checkpoint)
    for name,value in fresh.state_dict().items():
        torch.testing.assert_close(value,original.state_dict()[name] if name.startswith('backbone.') else before[name])
    with pytest.raises(ValueError,match='untrained'):
        training.load_initial_backbone(fresh,{**checkpoint,'epoch':76})
    with pytest.raises(ValueError,match='contract'):
        training.load_initial_backbone(fresh,{**checkpoint,'metadata':{'model_contract':MODEL_CONTRACT}})


def test_budget_and_strict_mps_never_fall_back(monkeypatch):
    training.validate_budget(5,3600)
    for epochs,seconds in [(6,3600),(0,3600),(5,3601),(5,float('nan'))]:
        with pytest.raises(ValueError):
            training.validate_budget(epochs,seconds)
    monkeypatch.setattr(torch.backends.mps,'is_available',lambda:False)
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK','0')
    with pytest.raises(RuntimeError,match='Strict MPS'):
        training.strict_mps()


def test_missing_nas_mount_never_creates_destination(tmp_path,monkeypatch):
    source = tmp_path/'checkpoint.pt';source.write_bytes(b'checkpoint')
    nas = tmp_path/'missing-nas'/'pilot'
    def missing():
        raise RuntimeError('Actual SMB NAS mount required')
    monkeypatch.setattr(training,'mount_check',missing)
    with pytest.raises(RuntimeError,match='mount'):
        training.mirror_file(source,nas)
    assert not nas.exists()


def test_raw_dataset_rejects_old_action_inputs_and_physical_unscaled_targets(tmp_path):
    path = tmp_path/'arrays.npz'
    data = dict(frames=np.zeros((1,224,224,3),dtype=np.uint8),state=np.zeros((1,13),dtype=np.float32),
                actions=np.zeros((1,3),dtype=np.float32))
    np.savez(path,**data)
    assert training.load_episode(path)['actions'].shape == (1,3)
    np.savez(path,**data,previous_actions=np.zeros((1,4),dtype=np.float32))
    with pytest.raises(ValueError,match='previous action'):
        training.load_episode(path)
    data['actions'][0,0] = 2
    np.savez(path,**data)
    with pytest.raises(ValueError,match='normalized'):
        training.load_episode(path)


class CarryProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(.1))
        self.starts = []

    def initial_state(self,batch):
        return torch.zeros(batch,512)

    def sequence(self,images,states,*,hidden):
        self.starts.append((hidden.clone(),hidden.requires_grad))
        outputs = []
        for _ in range(images.shape[1]):
            hidden = hidden+self.weight
            outputs.append(hidden[:,:3])
        return torch.stack(outputs,1),hidden


def test_chunk_memory_carries_detached_and_zeroes_only_per_flight():
    model = CarryProbe()
    optimizer = torch.optim.SGD(model.parameters(),lr=.001)
    data = dict(images=torch.zeros(5,224,224,3,dtype=torch.uint8),state=torch.zeros(5,13),actions=torch.zeros(5,3))
    errors,n,steps = training.run_episode(model,optimizer,data,training=True,guard=lambda:None,device='cpu',chunk_size=2)
    assert n == 5 and steps == 3 and np.isfinite(errors).all()
    assert model.starts[0][0].count_nonzero() == 0
    assert model.starts[1][0].count_nonzero() > 0
    assert all(not requires_grad for _,requires_grad in model.starts)
    training.run_episode(model,optimizer,data,training=False,guard=lambda:None,device='cpu',chunk_size=2)
    assert model.starts[3][0].count_nonzero() == 0


def test_cpu_checkpoint_save_load_next_update_and_rng_continuation(tmp_path):
    torch.manual_seed(2);np.random.seed(2);random.seed(2)
    model = VelocityPolicy(backbone=TinyBackbone())
    optimizer = training.optimizer_for(model)
    identity = {'model_contract':MODEL_CONTRACT,'source':'test'}
    images = torch.randint(0,256,(2,224,224,3),dtype=torch.uint8)
    data = dict(images=images,state=torch.randn(2,13),actions=torch.randn(2,3).tanh())
    def update():
        return training.run_episode(model,optimizer,data,training=True,guard=lambda:None,device='cpu')
    update()
    saved = training.capture_checkpoint(model,optimizer,identity,1,10.,mps=False)
    path = tmp_path/'epoch-001.pt';torch.save(saved,path)
    expected_loss = update()[0]
    expected = training.cpu_tree(model.state_dict())
    expected_random = (random.random(),np.random.random(),torch.rand(1))
    training.restore_checkpoint(torch.load(path,weights_only=False),model,optimizer,identity,mps=False)
    np.testing.assert_allclose(update()[0],expected_loss,rtol=0,atol=0)
    for name,value in model.state_dict().items():
        torch.testing.assert_close(value,expected[name],rtol=0,atol=0)
    assert random.random() == expected_random[0]
    assert np.random.random() == expected_random[1]
    torch.testing.assert_close(torch.rand(1),expected_random[2],rtol=0,atol=0)
    with pytest.raises(ValueError,match='identity'):
        training.restore_checkpoint(saved,model,optimizer,{'other':'identity'},mps=False)


def test_train_validation_require_same_current_teacher_sources(tmp_path,monkeypatch):
    from drone_nav import velocity_collection
    pinned={'velocity_control.py':'current','attitude_sim.py':'parent'}
    monkeypatch.setattr(velocity_collection,'source_identity',lambda:pinned)
    for split in ('train','validation'):
        (tmp_path/split).mkdir()
        (tmp_path/split/'manifest.json').write_text(json.dumps({'source_hashes':pinned}))
    assert training.validate_dataset_sources(tmp_path)==pinned
    validation=tmp_path/'validation'/'manifest.json'
    validation.write_text(json.dumps({'source_hashes':{'velocity_control.py':'old'}}))
    with pytest.raises(ValueError,match='Train/validation'):
        training.validate_dataset_sources(tmp_path)
    (tmp_path/'train'/'manifest.json').write_text(validation.read_text())
    with pytest.raises(ValueError,match='pinned current'):
        training.validate_dataset_sources(tmp_path)
