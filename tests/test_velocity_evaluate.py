import numpy as np
import pytest
from drone_nav import velocity_evaluate as evaluation


class FakeEnv:
    end_step=42
    collision=False
    def __init__(self,**kwargs): self.raw=np.zeros(16)
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def settings(self): return {'contract':evaluation.CONTRACT}
    def obs(self):
        return {'timestamp':self.steps*.05,'frame':np.zeros((224,224,3),np.uint8),'state':np.zeros(13,np.float32)}
    def reset(self,**kwargs): self.steps=0;return self.obs()
    def step(self,action):
        self.steps+=1
        done=self.steps==self.end_step
        return self.obs(),0.,done,False,{'collision':done and self.collision,
            'out_of_bounds':False,'success':done and not self.collision}

class Expert:
    def __init__(self,env): pass
    def action(self): return np.zeros(3),{'valid':True}


def setup(monkeypatch,end_step=42,collision=False):
    monkeypatch.setattr(evaluation,'DIVERSE_FAMILIES',('orchard_rows',))
    monkeypatch.setattr(evaluation,'VelocityEnv',FakeEnv)
    monkeypatch.setattr(evaluation,'VelocityExpert',Expert)
    monkeypatch.setattr(evaluation,'perturb_velocity_env',lambda env,kind:env.obs())
    monkeypatch.setattr(FakeEnv,'end_step',end_step)
    monkeypatch.setattr(FakeEnv,'collision',collision)


def test_recovery_requires_applied_disturbance_and_records_counts(tmp_path,monkeypatch):
    setup(monkeypatch)
    result=evaluation.evaluate(tmp_path/'result.json',expert=True,recovery=True)
    assert result['complete']
    assert result['outcomes']['success']==3
    assert result['disturbances_expected']==result['disturbances_applied']==result['recovered_successes']==3


def test_premature_goal_is_invalid_recovery(tmp_path,monkeypatch):
    setup(monkeypatch,end_step=2)
    result=evaluation.evaluate(tmp_path/'result.json',expert=True,recovery=True)
    assert result['complete']
    assert result['outcomes']['invalid-expert-or-disturbance']==3
    assert result['outcomes']['success']==result['recovered_successes']==result['disturbances_applied']==0


def test_collision_before_disturbance_stays_failed_trial(tmp_path,monkeypatch):
    setup(monkeypatch,end_step=2,collision=True)
    result=evaluation.evaluate(tmp_path/'result.json',expert=True,recovery=True)
    assert result['complete']
    assert result['outcomes']['collision']==3
    assert result['recovered_successes']==result['disturbances_applied']==0


def test_checkpoint_must_be_trained_and_contract_compatible():
    good={'metadata':{'model_contract':evaluation.CONTRACT},'trained':True,'epoch':1}
    evaluation.validate_checkpoint(good)
    for change in ({'trained':False},{'epoch':0},{'epoch':True},{'metadata':{'model_contract':'old'}}):
        with pytest.raises(ValueError): evaluation.validate_checkpoint({**good,**change})
