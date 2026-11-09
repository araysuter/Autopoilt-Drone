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


def test_continuation_budget_is_explicit_and_bounded():
    training.validate_budget(100,36000,run_kind='continuation')
    for epochs,seconds in [(101,36000),(0,1),(100,36001),(100,float('inf'))]:
        with pytest.raises(ValueError):
            training.validate_budget(epochs,seconds,run_kind='continuation')
    with pytest.raises(ValueError):
        training.validate_budget(100,36000)
    with pytest.raises(ValueError,match='Unknown'):
        training.validate_budget(5,3600,run_kind='implicit')


def test_policy_fork_loads_all_velocity_weights_but_keeps_optimizer_fresh():
    torch.manual_seed(4)
    parent=VelocityPolicy(backbone=TinyBackbone())
    old_optimizer=training.optimizer_for(parent)
    data=dict(images=torch.randint(0,256,(2,224,224,3),dtype=torch.uint8),
              state=torch.randn(2,13),actions=torch.randn(2,3).tanh())
    training.run_episode(parent,old_optimizer,data,training=True,guard=lambda:None,device='cpu')
    saved=training.capture_checkpoint(parent,old_optimizer,{'source':'old-pilot'},5,591.,mps=False)
    child=VelocityPolicy(backbone=TinyBackbone())
    initialization=training.load_initial_policy(child,saved)
    new_optimizer=training.optimizer_for(child)
    for name,value in parent.state_dict().items():
        torch.testing.assert_close(value,child.state_dict()[name],rtol=0,atol=0)
    assert old_optimizer.state_dict()['state'] and not new_optimizer.state_dict()['state']
    assert initialization['parent_epoch']==5
    assert initialization['parent_identity']==saved['identity']
    assert initialization['optimizer']=='fresh_adamw'
    assert initialization['parent_cumulative_wall_seconds']==591.
    for replacement in ({'trained':False},{'epoch':0},{'identity':None},
                        {'metadata':{'model_contract':training.OLD_MODEL_CONTRACT}}):
        with pytest.raises(ValueError):
            training.load_initial_policy(child,{**saved,**replacement})
    invalid=training.cpu_tree(saved)
    invalid['model']['control.2.bias'][0]=float('nan')
    with pytest.raises(ValueError,match='finite'):
        training.load_initial_policy(child,invalid)


def test_auxiliary_mix_is_whole_flights_bounded_deterministic_and_validation_unchanged():
    base=[dict(path=f'base-{i}',frames=100,seed=i) for i in range(32)]
    auxiliary=[dict(path=f'aux-{i}',frames=300,seed=i,auxiliary=True) for i in range(12)]
    before=random.getstate()
    first=training.epoch_records(base,auxiliary,training=True,seed=45,epoch=2)
    assert random.getstate()==before
    assert first==training.epoch_records(base,auxiliary,training=True,seed=45,epoch=2)
    assert first!=training.epoch_records(base,auxiliary,training=True,seed=45,epoch=3)
    assert {row['path'] for row in first if not row.get('auxiliary')}=={row['path'] for row in base}
    frames=sum(row['frames'] for row in first)
    auxiliary_frames=sum(row['frames'] for row in first if row.get('auxiliary'))
    assert 0<auxiliary_frames/frames<=.25
    assert all(row in base+auxiliary for row in first)
    assert training.epoch_records(base,auxiliary,training=False,seed=45,epoch=2)==base
    with pytest.raises(ValueError,match='whole auxiliary'):
        training.epoch_records(base,[dict(frames=2000)],training=True,seed=1,epoch=1)


def test_expanded_train_manifest_keeps_reserved_layouts_out(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    manifest=dict(split='train',contract=MODEL_CONTRACT,source_hashes={'teacher':'current'},episodes=[])
    for index in range(128):
        directory=f'flight-{index}'
        folder=tmp_path/directory;folder.mkdir();(folder/'arrays.npz').write_bytes(str(index).encode())
        manifest['episodes'].append(dict(directory=directory,n=1,seed=1740000+index//4,
            layout_id=f'layout-{index//4}',eligible_for_training=True,
            files={'arrays.npz':{'sha256':training.digest(folder/'arrays.npz')}}))
    path=tmp_path/'manifest.json';path.write_text('{}')
    pinned={'teacher':'current'}
    def validate(candidate,**kwargs):
        assert kwargs==dict(require_complete=True,expected_source_hashes=pinned)
        return manifest
    monkeypatch.setitem(sys.modules,'drone_nav.velocity_curriculum',SimpleNamespace(
        validate_manifest=validate,source_identity=lambda:pinned))
    seen={1700000,1710000}
    records,identity=training.expanded_records(path,pinned,seen)
    assert len(records)==128 and identity['layouts']==32 and all(row['expanded'] for row in records)
    assert len(seen)==34
    with pytest.raises(ValueError,match='overlaps'):
        training.expanded_records(path,pinned,{1740000})
    with pytest.raises(ValueError,match='source differs'):
        training.expanded_records(path,{'teacher':'other'},set())
    manifest['split']='validation'
    with pytest.raises(ValueError,match='train-only'):
        training.expanded_records(path,pinned,set())


def test_auxiliary_loader_uses_qualified_subset_and_pins_parent_sources(tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    source={'teacher':'current',**{name:training.digest(training.Path(training.__file__).with_name(name))
        for name in ('velocity_dagger.py','velocity_model.py')}}
    eligible=[]
    for index in range(2):
        directory=tmp_path/f'eligible-{index}';directory.mkdir()
        arrays=directory/'arrays.npz';arrays.write_bytes(str(index).encode())
        eligible.append(dict(directory=directory.name,n=20,seed=1700000+index,eligible_for_training=True,
            files={'arrays.npz':{'sha256':training.digest(arrays)}}))
    manifest=dict(split='train',contract=MODEL_CONTRACT,source_hashes=source,
        checkpoint_sha256='a'*64,episodes=eligible+[dict(eligible_for_training=False)]*30)
    path=tmp_path/'manifest.json';path.write_text(json.dumps(manifest))
    def validated(candidate,**kwargs):
        assert kwargs==dict(min_eligible=16,expected_source_hashes=source)
        return eligible
    monkeypatch.setitem(sys.modules,'drone_nav.velocity_dagger',SimpleNamespace(
        validated_eligible_records=validated,source_identity=lambda:source))
    rows,identities=training.dagger_records([path],{'teacher':'current'},{1700000,1700001},{1710000})
    assert len(rows)==2 and all(row['auxiliary'] for row in rows)
    assert identities[0]['rejected_flights']==30 and identities[0]['eligible_flights']==2
    with pytest.raises(ValueError,match='training layouts'):
        training.dagger_records([path],{'teacher':'current'},{1700000,1700001},{1700000})
    with pytest.raises(ValueError,match='duplicated'):
        training.dagger_records([path,path],{'teacher':'current'},{1700000,1700001},{1710000})
    with pytest.raises(ValueError,match='source differs'):
        training.dagger_records([path],{'teacher':'other'},{1700000,1700001},{1710000})
