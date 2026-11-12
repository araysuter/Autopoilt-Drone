"""Strict adapter for selected-parent full-history policy repair demonstrations."""
import json
from pathlib import Path
import numpy as np
from .attitude_collection import file_hash
from .recovery96_policy_repair import SCHEMA,PARENT_SHA,MODEL_CONTRACT,validate,observation_hash

def records(path,seen,guard=lambda:None):
    path=Path(path);root=path.parent.resolve();value=json.loads(path.read_text())
    if (value.get('schema')!=SCHEMA or value.get('model_contract')!=MODEL_CONTRACT
        or value.get('split')!='train' or value.get('checkpoint_sha256')!=PARENT_SHA
        or value.get('status')!='collected_pending_review' or value.get('simulator_only') is not True
        or value.get('injected_dependencies')):raise ValueError('Policy repair manifest contract differs')
    if json.loads(path.with_name('manifest.sha256.json').read_text())['sha256']!=file_hash(path):raise ValueError('Policy manifest hash differs')
    plan=value['registered_plan'];scouts=value['scouts'];rows=value['episodes']
    if len(plan)!=4 or len(scouts)!=4 or len(rows)!=3 or value['total_frames']!=2798:raise ValueError('Qualified pilot sizes differ')
    seeds=set()
    for i,(case,scout) in enumerate(zip(plan,scouts)):
        if case['seed']!=1940000+i or case['seed'] in seen or case['seed'] in seeds or scout['case']!=case:
            raise ValueError('Policy scene overlap or registration differs')
        seeds.add(case['seed'])
        source=root/scout['path']
        if source.parent!=root or file_hash(source)!=scout['sha256']:raise ValueError('Scout checksum/path differs')
    result=[]
    failed=[s for s in scouts if s['status'] in ('collision','exit','timeout')]
    if len(failed)!=len(rows):raise ValueError('Unaccounted failed scouts')
    for row,scout in zip(rows,failed):
        guard();case=scout['case'];folder=root/row['directory']
        if folder.parent!=root or row['directory']!=case['episode_id'] or any(row[k]!=v for k,v in case.items()):raise ValueError('Episode identity differs')
        if json.loads((folder/'episode.json').read_text())!=row:raise ValueError('Episode receipt differs')
        if set(row['files'])!={'arrays.npz','labels.json','events.json'}:raise ValueError('Unexpected payloads')
        for name,meta in row['files'].items():
            if file_hash(folder/name)!=meta['sha256']:raise ValueError('Policy payload hash differs')
        with np.load(folder/'arrays.npz',allow_pickle=False) as z:raw={k:z[k] for k in z.files}
        outcome=row['outcome'];take=outcome['takeover_step'];n=validate(raw,take)
        if (n!=row['n'] or not 0<take<n-20 or row['eligible_for_training'] is not True
            or outcome.get('success') is not True or outcome.get('prefix_observations_verified') is not True
            or outcome.get('full_history_from_launch') is not True or outcome.get('terminated') is not True
            or any(outcome.get(k) for k in ('collision','out_of_bounds','altitude_violation','truncated'))
            or outcome.get('distance',999)>=.22 or outcome.get('horizontal_speed',999)>=.08
            or outcome.get('goal_hold_steps',0)<20 or not raw['terminal'][-1]):raise ValueError('Unqualified recovered flight')
        trace=json.loads((root/scout['path']).read_text())['trace']
        for i in range(take):
            if observation_hash({k:raw[k][i] for k in ('frames','state','maps')})!=trace[i]['input_sha256'] or not np.allclose(raw['executed_actions'][i],trace[i]['action'],rtol=0,atol=1e-6):raise ValueError('Actual student prefix differs')
        labels=json.loads((folder/'labels.json').read_text())
        if len(labels)!=n or any(l['step']!=i or l.get('valid') is not True or l['status'].get('valid') is not True or abs(l['timestamp']-raw['timestamps'][i])>1e-8 for i,l in enumerate(labels)):raise ValueError('Teacher label alignment differs')
        result.append(dict(path=folder/'arrays.npz',frames=n,seed=case['seed'],sha256=row['files']['arrays.npz']['sha256'],family=row['family'],scenario=row['scenario'],episode_id=row['episode_id'],corpus='policy',takeover_step=take))
    seen.update(seeds)
    return result
