import importlib.util
import json
from pathlib import Path
import pytest

def module(name,file):
 spec=importlib.util.spec_from_file_location(name,Path(__file__).parents[1]/'scripts'/file)
 value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
runner=module('continuation','slam-continue.py')
dashboard=module('continuation_dashboard','slam-dashboard.py')

def write(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))

def test_parent_requires_complete_raw_evidence_and_matching_nas(tmp_path):
 root=tmp_path/'old';nas=tmp_path/'nas';rows=[]
 for epoch in (5,10,15,20,25):
  for arm in ('visible','zero'):
   cp=root/'arms'/arm/f'epoch-{epoch:03d}.pt';cp.parent.mkdir(parents=True,exist_ok=True);cp.write_bytes(f'{arm}:{epoch}'.encode())
   sha=runner.file_hash(cp)
   result=dict(registered_plan=runner.plan('development'),registration=runner.REGISTRATION,complete=True,
    checkpoint_sha256=sha,flights=[dict(**x,status='success',disturbance_applied=x['disturbance']!='baseline') for x in runner.plan('development')])
   for path in (root,nas):write(path/'evaluations'/f'{arm}-{epoch:03d}.json',result)
   rows.append(dict(arm=arm,epoch=epoch,checkpoint_sha256=sha,**runner.summary(result)))
   if epoch==25:
    dest=nas/'arms'/arm/cp.name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(cp.read_bytes())
    write(cp.with_suffix('.json'),dict(checkpoint_sha256=sha,nas_verified=True,new_swapouts=0,metrics={'train':{'mse':.01},'validation':{'mse':.02}}))
 campaign=root/'campaign.json';write(campaign,dict(phase='complete-review-required',epoch_target=25,
  registration=runner.REGISTRATION,source_commit='b32c82574e149b20c9329abb93a8bdcc0e35da9c',evaluations=rows))
 sha=runner.file_hash(campaign)
 previous,parents=runner.verify_parent(root,nas,sha)
 assert set(parents)=={'visible','zero'} and len(previous['evaluations'])==10
 (nas/'arms/visible/epoch-025.pt').write_bytes(b'wrong')
 with pytest.raises(ValueError,match='checkpoint'):runner.verify_parent(root,nas,sha)
 with pytest.raises(ValueError,match='campaign identity'):runner.verify_parent(root,nas,'0'*64)

def test_dashboard_preserves_history_and_displays_total75(tmp_path):
 write(tmp_path/'campaign.json',dict(active_arm='visible',epoch_target=75,phase='train-visible-30',evaluations=[]))
 write(tmp_path/'arms/visible/status.json',dict(stage='train',epoch=26,episodes_done=2,episodes_total=16))
 for epoch,folder in ((25,'history/arms'),(26,'arms')):
  write(tmp_path/folder/'visible'/f'epoch-{epoch:03d}.json',dict(epoch=epoch,metrics={'train':{'mse':.01},'validation':{'mse':.02}}))
 result=dashboard.snapshot(tmp_path)
 assert '26/75' in result['progress'] and [r['epoch'] for r in result['loss']]==[25,26]
