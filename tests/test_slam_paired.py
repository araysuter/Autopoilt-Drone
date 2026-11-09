import copy
import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('paired',Path(__file__).parents[1]/'scripts/slam-paired.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def result():
 return dict(registered_plan=m.plan('development'),registration=m.REGISTRATION,complete=True,
  flights=[dict(**r,status='success',disturbance_applied=r['disturbance']!='baseline') for r in m.plan('development')])
def test_perfect_score_and_collision_penalty():
 r=result();assert m.summary(r)['score']==100
 r['flights'][0]['status']='collision';assert m.summary(r)['score']==pytest.approx(91.25)
def test_incomplete_and_wrong_layout_cannot_score():
 for variant in ('incomplete','wrong','invalid','no_disturbance'):
  r=result()
  if variant=='incomplete':r['complete']=False
  elif variant=='wrong':r['flights'][0]['seed']+=99
  elif variant=='invalid':r['flights'][0]['status']='invalid'
  else:r['flights'][1]['disturbance_applied']=False
  with pytest.raises(ValueError):m.summary(r)
def test_registered_splits_disjoint():
 sets=[{x['seed'] for x in m.plan(s)} for s in ('train','validation','development')]
 assert all(len(x)==8 for x in sets)
 assert sets[0].isdisjoint(sets[1]|sets[2]) and sets[1].isdisjoint(sets[2])
