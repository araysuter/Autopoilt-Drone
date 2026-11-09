import copy
import json
from pathlib import Path
import random
import numpy as np
import pytest
import torch
from torch import nn
from drone_nav import slam_training as training
from drone_nav.slam_model import SlamVelocityPolicy, MODEL_CONTRACT
from drone_nav.velocity_training import OLD_MODEL_CONTRACT
from tests.test_slam_model import TinyBackbone


def episode(n=3):
    maps=np.zeros((n,3,32,32),np.float32);maps[:,1:]=1.
    return dict(frames=np.zeros((n,224,224,3),np.uint8),state=np.zeros((n,13),np.float32),
        maps=maps,actions=np.zeros((n,3),np.float32),
        timestamps=np.arange(n,dtype=np.float64)/20,next_timestamps=(np.arange(n,dtype=np.float64)+1)/20)


def policy(seed=31):
    torch.manual_seed(seed)
    return SlamVelocityPolicy(backbone=TinyBackbone())


def test_budget_strict_mps_and_original_backbone_only(monkeypatch):
    training.validate_budget(25,10800)
    for count,seconds in [(26,10800),(0,1),(1,10801),(1,float('nan'))]:
        with pytest.raises(ValueError):training.validate_budget(count,seconds)
    monkeypatch.setattr(torch.backends.mps,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='Strict MPS'):training.strict_mps()
    original=policy();fresh=policy(45)
    before=training.model_fingerprint(fresh)
    state=copy.deepcopy(fresh.map_encoder.state_dict())
    checkpoint=dict(model=original.state_dict(),trained=False,metadata={'model_contract':OLD_MODEL_CONTRACT})
    training.load_initial_backbone(fresh,checkpoint)
    assert training.model_fingerprint(fresh)!=before
    for k,v in state.items():torch.testing.assert_close(fresh.map_encoder.state_dict()[k],v,rtol=0,atol=0)
    with pytest.raises(ValueError,match='untrained'):training.load_initial_backbone(fresh,{**checkpoint,'epoch':5})


def test_raw_map_data_requires_finite_local_contract_and_aligned_time(tmp_path):
    path=tmp_path/'arrays.npz';value=episode()
    np.savez(path,**value)
    data=training.load_episode(path)
    assert data['maps'].shape==(3,3,32,32)
    for key in ('state','maps','actions','timestamps','next_timestamps'):
        bad={k:v.copy() for k,v in value.items()};bad[key].flat[0]=np.nan
        np.savez(path,**bad)
        with pytest.raises(ValueError):training.load_episode(path)
    bad={k:v.copy() for k,v in value.items()};bad['timestamps'][1]+=.01
    np.savez(path,**bad)
    with pytest.raises(ValueError,match='causality'):training.load_episode(path)
    np.savez(path,**value,global_position=np.zeros((3,3)))
    with pytest.raises(ValueError,match='forbidden'):training.load_episode(path)
    bad={**value,'maps':np.zeros((3,3,16,16),np.float32)};np.savez(path,**bad)
    with pytest.raises(ValueError,match='maps'):training.load_episode(path)
    for changed in (.5,2.,-1.):
        bad={k:v.copy() for k,v in value.items()};bad['maps'][0,0,0,0]=changed
        np.savez(path,**bad)
        with pytest.raises(ValueError,match='binary'):training.load_episode(path)
    bad={k:v.copy() for k,v in value.items()};bad['maps'][0,0,0,0]=1.
    np.savez(path,**bad)
    with pytest.raises(ValueError,match='conflict'):training.load_episode(path)


def test_manifest_registration_sources_hashes_eligibility_and_grouped_seeds(tmp_path,monkeypatch):
    from drone_nav import slam_experiment as experiment
    root=tmp_path/'train';root.mkdir();snap=root/'source-snapshot';snap.mkdir()
    (snap/'sensor.py').write_text('source-bound sensor fixture')
    sources={'sensor.py':training.digest(snap/'sensor.py')}
    plan=[dict(episode_id=f'train-{i//2}-{i%2}',seed=1700000+i//2,
               family=f'family-{i//2}',disturbance='baseline' if i%2==0 else 'lateral-velocity') for i in range(16)]
    monkeypatch.setattr(experiment,'plan',lambda split:plan)
    monkeypatch.setattr(experiment,'source_identity',lambda:sources)
    records=[]
    for case in plan:
        p=root/case['episode_id'];p.mkdir();np.savez_compressed(p/'arrays.npz',**episode(1))
        r=dict(**case,directory=case['episode_id'],n=1,eligible_for_training=True,
            outcome=dict(success=True,collision=False,out_of_bounds=False),error=None,disturbance_applied=case['disturbance']!='baseline',
            files={'arrays.npz':{'sha256':training.digest(p/'arrays.npz')}})
        (p/'episode.json').write_text(json.dumps(r));records.append(r)
    value=dict(contract=MODEL_CONTRACT,split='train',status='complete',eligible_for_training=True,
               registered_plan=plan,source_hashes=sources,episodes=records)
    manifest=root/'manifest.json';manifest.write_text(json.dumps(value));seen=set()
    rows=training.manifest_records(manifest,'train',seen)
    assert len(rows)==16 and seen==set(range(1700000,1700008))
    with pytest.raises(ValueError,match='overlap'):training.manifest_records(manifest,'train',seen)
    with pytest.raises(ValueError,match='development'):training.manifest_records(manifest,'development',set())
    for kind in ('ineligible','missing','source','outcome','plan'):
        bad=copy.deepcopy(value)
        if kind=='ineligible':bad['episodes'][0]['eligible_for_training']=False
        elif kind=='missing':bad['episodes'].pop()
        elif kind=='source':bad['source_hashes']={}
        elif kind=='outcome':bad['episodes'][0]['outcome']['collision']=True
        else:bad['episodes'][0]['seed']=1720000
        manifest.write_text(json.dumps(bad))
        with pytest.raises(ValueError):training.manifest_records(manifest,'train',set())
    bad=copy.deepcopy(value);r=bad['episodes'][0];p=root/r['directory']
    data=episode(1);data['next_timestamps'][0]=.1;np.savez_compressed(p/'arrays.npz',**data)
    r['files']['arrays.npz']['sha256']=training.digest(p/'arrays.npz');(p/'episode.json').write_text(json.dumps(r));manifest.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match='causality'):training.manifest_records(manifest,'train',set())


class CarryProbe(nn.Module):
    def __init__(self):super().__init__();self.weight=nn.Parameter(torch.ones(()));self.incoming=[];self.maps=[]
    def initial_state(self,n):return self.weight.new_zeros(n,1)
    def sequence(self,images,states,maps,hidden=None):
        self.incoming.append(hidden.detach().clone());self.maps.append(maps.detach().clone())
        return self.weight*torch.ones(1,images.shape[1],3),hidden+images.shape[1]


def test_tbppt_memory_carries_but_zero_arm_never_sees_stored_maps(tmp_path):
    path=tmp_path/'arrays.npz';np.savez(path,**episode(5));data=training.load_episode(path)
    model=CarryProbe()
    errors,n,updates=training.run_episode(model,None,data,training=False,map_mode='zero',device='cpu',chunk_size=2)
    assert n==5 and updates==0 and [x.item() for x in model.incoming]==[0,2,4]
    assert all(torch.count_nonzero(m)==0 for m in model.maps)
    model.incoming.clear();model.maps.clear()
    training.run_episode(model,None,data,training=False,map_mode='visible',device='cpu',chunk_size=2)
    assert model.incoming[0].item()==0 and all(torch.count_nonzero(m)>0 for m in model.maps)


@pytest.mark.parametrize('mode',['visible','zero'])
def test_real_file_resume_preflight_restores_model_optimizer_and_rng(tmp_path,mode):
    torch.manual_seed(31);random.seed(31);np.random.seed(31)
    model=policy();optimizer=training.optimizer_for(model)
    data=dict(images=torch.randint(256,(4,224,224,3),dtype=torch.uint8),state=torch.randn(4,13),
              maps=torch.rand(4,3,32,32),actions=torch.rand(4,3)*.5)
    identity=dict(map_mode=mode,contract=MODEL_CONTRACT)
    before=training.capture_checkpoint(model,optimizer,identity,0,0.,mps=False)
    proof=tmp_path/'proof.pt'
    changed=training.resume_preflight(model,optimizer,data,identity,proof,map_mode=mode,
        guard=lambda:None,device='cpu')
    assert not proof.exists() and any(n.startswith('map_encoder.') for n in changed)
    after=training.capture_checkpoint(model,optimizer,identity,0,0.,mps=False)
    for key in ('model','optimizer','torch_rng','python_rng','numpy_rng'):
        training.assert_tree_close(before[key],after[key])
    with pytest.raises(ValueError,match='identity'):
        training.restore_checkpoint(before,model,optimizer,{**identity,'map_mode':'different'},mps=False)


def extension_identities():
    old=dict(trainer_contract=training.TRAINER_CONTRACT,model_contract=MODEL_CONTRACT,map_mode='visible',
        source_commit=training.PARENT_SOURCE_COMMIT,
        source_sha256={'slam_training.py':training.PARENT_TRAINER_SHA256,'slam_model.py':'model','velocity_training.py':'helper'},
        manifests={'train':'trainhash','validation':'valhash'},seed=20261109,vision_lr=1e-5,head_lr=3e-4)
    new=copy.deepcopy(old);new.update(trainer_contract=training.EXTENSION_CONTRACT,source_commit='new-reviewed-commit')
    new['source_sha256']['slam_training.py']='new-reviewed-trainer'
    new['extension']=dict(parent_sha256='a'*64,parent_identity=copy.deepcopy(old),parent_epoch=25,maximum_epoch=75)
    return old,new


def test_extension_budget_is_explicit_and_still_bounded():
    training.validate_budget(75,10800,extension=True)
    for epochs in (25,76,100):
        with pytest.raises(ValueError):training.validate_budget(epochs,10800,extension=True)
    with pytest.raises(ValueError):training.validate_budget(75,10800)


def test_budget_extension_keeps_next_update_and_optimizer_exact(tmp_path):
    model=policy();opt=training.optimizer_for(model);old,new=extension_identities()
    data=dict(images=torch.randint(256,(3,224,224,3),dtype=torch.uint8),state=torch.randn(3,13),
              maps=torch.rand(3,3,32,32),actions=torch.rand(3,3)*.5)
    training.run_episode(model,opt,data,training=True,map_mode='visible',device='cpu')
    saved=training.capture_checkpoint(model,opt,old,25,1631.,mps=False)
    path=tmp_path/'parent.pt';torch.save(saved,path)
    migrated=training.extend_checkpoint(torch.load(path,weights_only=False),new,'a'*64)
    assert migrated['model'] is not None and migrated['epoch']==25 and migrated['cumulative_wall_seconds']==1631.
    child=policy(39);child_opt=training.optimizer_for(child)
    training.restore_checkpoint(migrated,child,child_opt,new,mps=False)
    for key in ('model','optimizer','torch_rng','numpy_rng','python_rng'):
        training.assert_tree_close(saved[key],training.capture_checkpoint(child,child_opt,new,25,1631.,mps=False)[key])
    training.run_episode(model,opt,data,training=True,map_mode='visible',device='cpu')
    training.run_episode(child,child_opt,data,training=True,map_mode='visible',device='cpu')
    training.assert_tree_close(model.state_dict(),child.state_dict());training.assert_tree_close(opt.state_dict(),child_opt.state_dict())
    cp=training.capture_checkpoint(child,child_opt,new,30,2000.,mps=False)
    training.restore_checkpoint(cp,child,child_opt,new,mps=False)
    for mutation in ('data','lr','model','mode','parent_epoch','source'):
        bad=copy.deepcopy(new)
        if mutation=='data':bad['manifests']['train']='different'
        elif mutation=='lr':bad['head_lr']=.01
        elif mutation=='model':bad['source_sha256']['slam_model.py']='different'
        elif mutation=='mode':bad['map_mode']='zero'
        elif mutation=='parent_epoch':bad['extension']['parent_epoch']=24
        else:bad['extension']['parent_identity']['source_commit']='different'
        with pytest.raises(ValueError):training.extend_checkpoint(saved,bad,'a'*64)
    with pytest.raises(ValueError):training.extend_checkpoint({**saved,'epoch':24},new,'a'*64)
    with pytest.raises(ValueError):training.extend_checkpoint(saved,new,'b'*64)
