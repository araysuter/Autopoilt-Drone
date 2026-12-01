"""Recurrent update, timeout/bootstrap, sampling and frozen-camera regression checks."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/reward100k'))
import ppo_v3 as ppo
from ppo_v3_env import choose_launch, RouteProjection


class TinyPolicy(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.backbone=nn.Linear(3,6)
        self.visual=nn.Linear(6,4)
        self.map_encoder=nn.Linear(2,2)
        self.memory=nn.GRUCell(9,512)
        self.control=nn.Sequential(nn.Linear(512,3))

    def encode(self, images):
        return self.visual(self.backbone(images.float()))

    def encode_map(self, rasters):
        return self.map_encoder(rasters.float())

    def initial_state(self,n):
        return torch.zeros(n,512)

    def forward_encoded(self,f,s,m,h):
        h=self.memory(torch.cat([f,s,m],-1),h)
        return self.control(h).tanh(),h


class Pipe:
    """Truncate at step two, returning a different observation from the subsequent reset."""
    def __init__(self):
        self.t=0
        self.messages=[]

    def obs(self):
        return np.full(3,self.t+1,np.uint8),np.ones(3,np.float32),np.ones(2,np.uint8),'tracked'

    def send(self, action):
        self.t+=1
        done=self.t==2
        self.messages.append((dict(motion=1.),'timeout' if done else None,self.obs() if done else None,
                              dict(outcome='timeout') if done else None))
        if done:self.t=0
        self.messages.append(self.obs())

    def recv(self):
        return self.messages.pop(0)


def test_true_terminals_do_not_bootstrap_or_leak_from_next_flight():
    adv=ppo.advantages([0.,3.,100.],[1.,2.,0.],[False,True,False],[0.,0.,0.],11.,.9,1.)
    np.testing.assert_allclose(adv,[1.7,1.,109.9],rtol=1e-6)


def test_cutoffs_use_the_old_episode_final_value():
    adv=ppo.advantages([1.,100.],[0.,0.],[True,False],[2.,0.],5.,.9,1.)
    np.testing.assert_allclose(adv,[2.8,104.5],rtol=1e-6)


def test_role_allocation_and_fixed_sampling_are_reproducible():
    roles=ppo.stream_roles(SimpleNamespace(starts='mixed',streams=16))
    assert roles.count('full')==10 and roles.count('suffix')==roles.count('recovery')==3
    routes=[dict(id=str(i)) for i in range(12)]
    rng=np.random.default_rng(1)
    assert [choose_launch(routes,i,0,'fixed',rng,.7,8)[0]['id'] for i in range(8)]==[str(i) for i in range(8)]
    assert choose_launch(routes,1,1,'fixed',rng,.7,8)[0]['id']=='9'
    project=RouteProjection([[0.,0.],[2.,0.],[2.,4.]])
    assert project.project(np.array([2.,1.]))==(3.,0.)


def test_partial_last_rollout_updates_actor_and_preserves_visual_and_reference(tmp_path):
    torch.set_num_threads(1);torch.manual_seed(710)
    cfg=SimpleNamespace(checkpoint=tmp_path/'init.pt',device='cpu',seed=5,actor_lr=.0001,critic_lr=.0003,
                        action_prior='none',residual_scale=.1,sequence=2,sequences_per_minibatch=4,passes=2,critic_warmup_passes=2,gamma=.9995,
                        gae_lambda=.97,clip=.2,target_kl=.02,reference_kl_weight=.001,collision_cost=10.,exit_cost=10.)
    original=TinyPolicy().state_dict()
    torch.save({'model':original},cfg.checkpoint)
    with patch.object(ppo,'RealSlamPolicy',TinyPolicy):
        learner=ppo.Learner(cfg)
    pipes=[Pipe(),Pipe()]
    obs=[p.obs() for p in pipes]
    hidden=learner.model.initial_state(2); ref_hidden=hidden.clone()
    lanes,boot,report=ppo.collect(learner,cfg,5,pipes,obs,hidden,ref_hidden,['full','full'])
    assert list(map(len,lanes))==[3,2] and report['end_counts']=={'timeout':2}
    assert report['mode_transitions']=={'full':5} and report['reward_terms_sum']=={'motion':5.}
    assert hidden[1].count_nonzero()==0 and lanes[0][2].hidden.count_nonzero()==0
    stats=learner.update(lanes,boot,['full','full'])
    assert stats['fixed_rgb_substitution_before']['rms_normalized_action']>0
    assert stats['prefit_values_by_mode']['full']['transitions']==5
    assert stats['gradient_updates']>0 and stats['critic_warmup_updates']==2
    assert np.isfinite(stats['reference_kl']) and stats['clip_fraction']>=0.
    after=learner.model.state_dict()
    for k in original:
        if k.startswith(('backbone.','visual.')):assert torch.equal(after[k],original[k])
        else:assert torch.equal(learner.reference.state_dict()[k],original[k])
    assert not torch.equal(after['control.0.weight'],original['control.0.weight'])
    dest=tmp_path/'end.pt'
    learner.save(1,5,dest,'example')
    ckpt=torch.load(dest,weights_only=False)
    assert ckpt['training_steps']==5 and ckpt['contract']==ppo.CONTRACT


def test_range_initialization_is_exact_deterministic_prior_and_cannot_be_loaded_as_direct(tmp_path):
    import pytest
    from range_control import blend_residual, CONTRACT as SENSOR, RESIDUAL_CONTRACT
    cfg=SimpleNamespace(action_prior='lidar',residual_scale=.1,checkpoint=tmp_path/'init.pt',device='cpu',
                        seed=5,gamma=.9995,actor_lr=1e-5,critic_lr=3e-4,collision_cost=10.,exit_cost=10.)
    initial=TinyPolicy().state_dict()
    torch.save({'model':initial},cfg.checkpoint)
    with patch.object(ppo,'RealSlamPolicy',TinyPolicy):
        actor=ppo.Learner(cfg)
        obs=[Pipe().obs(),Pipe().obs()]
        _,_,_,_,_,_,_,_,ref,_=actor.act(obs,actor.model.initial_state(2),actor.model.initial_state(2))
        assert torch.equal(torch.zeros_like(ref),ref)
        prior=np.array([.55,-.30,.01])
        np.testing.assert_allclose(blend_residual(prior,ref[0].numpy(),.1),prior)
        corrected=blend_residual(prior,np.array([1.,-1.,.5]),.1)
        np.testing.assert_allclose(corrected,prior+np.array([.1,-.1,.05]))
        out=tmp_path/'residual.pt'
        actor.save(1,7,out,'example')
        record=torch.load(out,weights_only=False)
        assert record['contract']==ppo.LIDAR_CONTRACT and record['sensor_contract']==SENSOR
        assert record['residual_contract']==RESIDUAL_CONTRACT and record['residual_scale']==.1
        cfg.checkpoint=out
        cfg.action_prior='none'
        with pytest.raises(ValueError,match='Range residual checkpoint'):
            ppo.Learner(cfg)
