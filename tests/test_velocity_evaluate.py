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
    monkeypatch.setattr(evaluation,'perturb_velocity_env',lambda env,kind,**kwargs:env.obs())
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


def test_versioned_suites_select_explicit_disturbance_semantics(tmp_path,monkeypatch):
    setup(monkeypatch)
    seen=[]
    def perturb(env,kind,*,semantics):
        seen.append(semantics)
        return env.obs()
    monkeypatch.setattr(evaluation,'perturb_velocity_env',perturb)
    current=evaluation.evaluate(tmp_path/'new.json',expert=True,recovery=True)
    assert current['evaluation_suite']==evaluation.EVALUATION_SUITE
    assert current['disturbance_contract']==evaluation.EVALUATION_DISTURBANCE_CONTRACT
    assert seen==[evaluation.EVALUATION_DISTURBANCE_CONTRACT]*3
    seen.clear()
    old=evaluation.evaluate(tmp_path/'old.json',expert=True,recovery=True,suite=evaluation.LEGACY_EVALUATION_SUITE)
    assert old['evaluation_suite']==evaluation.LEGACY_EVALUATION_SUITE
    assert seen==[evaluation.LEGACY_DISTURBANCE_CONTRACT]*3
    with pytest.raises(ValueError,match='Unknown evaluation suite'):
        evaluation.evaluate(tmp_path/'unknown.json',expert=True,suite='unregistered')


def test_fresh_confirmation_registered_layouts_are_disjoint_and_balanced():
    from collections import Counter
    from drone_nav.velocity_collection import TRAIN_SEEDS, VALIDATION_SEEDS, DEVELOPMENT_SEEDS
    suite=evaluation.CONFIRMATION_SUITE
    nav=evaluation.evaluation_plan(suite=suite)
    recovery=evaluation.evaluation_plan(suite=suite,recovery=True)
    assert len(nav)==len(recovery)==32
    assert [row['seed'] for row in nav]==list(range(1730000,1730032))
    assert len({row['seed'] for row in nav})==32
    assert set(row['seed'] for row in nav).isdisjoint((*TRAIN_SEEDS,*VALIDATION_SEEDS,*DEVELOPMENT_SEEDS, *range(1740000,1740032)))
    assert Counter(row['family'] for row in nav)=={family:4 for family in evaluation.DIVERSE_FAMILIES[:8]}
    assert all(row['perturbation'] is None for row in nav)
    for index,(baseline,disturbed) in enumerate(zip(nav,recovery)):
        assert disturbed=={**baseline,'perturbation':evaluation.DISTURBANCES[index%3]}
    assert evaluation.evaluation_plan(suite=suite,recovery=True)==recovery
    assert len(evaluation.evaluation_plan())==8
    assert len(evaluation.evaluation_plan(recovery=True))==24
    with pytest.raises(ValueError,match='separate from training'):
        evaluation.evaluation_plan(split='training',suite=suite)


def test_confirmation_result_identifies_purpose_and_uses_physical_semantics(tmp_path,monkeypatch):
    # Retain the real registered families while substituting only physics/expert.
    monkeypatch.setattr(evaluation,'VelocityEnv',FakeEnv)
    monkeypatch.setattr(evaluation,'VelocityExpert',Expert)
    seen=[]
    def perturb(env,kind,*,semantics):
        seen.append(semantics)
        return env.obs()
    monkeypatch.setattr(evaluation,'perturb_velocity_env',perturb)
    result=evaluation.evaluate(tmp_path/'confirmation.json',expert=True,recovery=True,
                               suite=evaluation.CONFIRMATION_SUITE)
    assert result['evaluation_suite']=='velocity-confirmation-fresh-v1'
    assert result['split']==result['purpose']=='confirmation'
    assert result['expected']==result['disturbances_expected']==32
    assert result['registered_plan']==evaluation.evaluation_plan(suite=evaluation.CONFIRMATION_SUITE,recovery=True)
    assert seen==[evaluation.EVALUATION_DISTURBANCE_CONTRACT]*32
