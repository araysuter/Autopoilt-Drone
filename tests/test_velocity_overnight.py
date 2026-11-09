import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

spec=importlib.util.spec_from_file_location('overnight',Path(__file__).parents[1]/'scripts/velocity-overnight.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def results(nav=3,rec=7,train=4):
    def row(n,s):return dict(complete=True,expected=n,flights=[{}]*n,evaluation_suite=m.DEV_SUITE,
        outcomes={'success':s,'collision':n-s,'exit':0,'timeout':0,'invalid-expert-or-disturbance':0},disturbances_applied=n)
    return {'training':row(8,train),'navigation':row(8,nav),'recovery':row(24,rec)}

def test_composite_and_safe_goal_selection():
    old=m.evaluation_summary(results())
    assert old['score']==pytest.approx(.7*100*3/8+.3*100*7/24)
    changed=copy.deepcopy(old);changed['rank']=[3,7,-1,0]
    assert m.improves(changed,old)
    changed['invalid']=1
    assert not m.improves(changed,old)
    assert m.strong(m.evaluation_summary(results(7,20,6)))
    assert not m.ready_for_growth(old,old)

def test_incomplete_or_wrong_suite_cannot_rank():
    d=results();d['recovery']['complete']=False
    with pytest.raises(ValueError):m.evaluation_summary(d)
    d=results();d['recovery']['evaluation_suite']='old'
    with pytest.raises(ValueError):m.evaluation_summary(d)

def test_invalid_disturbance_withholds_score():
    d=results();d['recovery']['outcomes']['invalid-expert-or-disturbance']=1
    assert m.evaluation_summary(d)['score'] is None

def test_stage_forks_once_then_resumes_exact_latest(tmp_path):
    c=object.__new__(m.Campaign)
    c.root=tmp_path;c.nas=tmp_path/'nas';c.args=SimpleNamespace()
    parent=dict(checkpoint='parent.pt',sha256='a'*64,**m.evaluation_summary(results()))
    c.state={'best':parent,'decisions':[]};c.remaining=lambda:36000
    c.save=lambda *a:None;c.mirror=lambda *a:None
    calls=[];c.run=lambda label,module,args,maximum:calls.append(args)
    c.verify_epoch=lambda stage,epoch:(stage/f'epoch-{epoch:03d}.pt',{'epoch_seconds':120})
    count=[0]
    def evaluated(path,label):
        count[0]+=1
        return dict(checkpoint=str(path),sha256='b'*64,**m.evaluation_summary(results(5,12,6) if count[0]==1 else results(7,20,6)))
    c.evaluate=evaluated
    c.train_stage('continuation',parent)
    assert len(calls)==2 and '--resume' not in calls[0]
    assert calls[1][calls[1].index('--resume')+1]==tmp_path/'stages/continuation/epoch-005.pt'
    assert all('--initial-policy' in a and '--initial-backbone' not in a for a in calls)
    assert calls[0][calls[0].index('--initial-policy')+1]=='parent.pt'

def test_insufficient_budget_never_starts_partial_block(tmp_path):
    c=object.__new__(m.Campaign);c.root=tmp_path;c.nas=tmp_path/'nas';c.args=SimpleNamespace()
    parent=dict(checkpoint='parent.pt',sha256='a'*64,**m.evaluation_summary(results()))
    c.state={'best':parent,'decisions':[]};c.remaining=lambda:100;c.mirror=lambda *a:None
    c.run=lambda *a:pytest.fail('Should not launch')
    c.train_stage('continuation',parent)
    assert 'insufficient budget' in c.state['decisions'][0]['reason']
