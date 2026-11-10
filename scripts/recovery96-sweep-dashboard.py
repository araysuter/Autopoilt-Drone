"""Private read-only view of hardcase preparation, serial pilots and continuation."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import time

_SPEC=importlib.util.spec_from_file_location('_recovery_dashboard',Path(__file__).with_name('recovery96-dashboard.py'))
_BASE=importlib.util.module_from_spec(_SPEC);_SPEC.loader.exec_module(_BASE)
read=_BASE.read
finite=_BASE.finite
validate_host=_BASE.validate_host
ARMS=('control','gentle_lr','turn_finish_balance','hardcase_data')
ARM_LABELS=dict(control='Control',gentle_lr='Lower learning rate',
                turn_finish_balance='Turn and finish balance',hardcase_data='Full-history failure data')
PARENT_SHA256='34f8347c43a7df6c9de9b7f13f61d13b56a0396afac78810c4c8e53c256c902a'


def public_text(value):
    if not isinstance(value,str):return None
    # Runtime exception strings can contain local source/data locations.
    if '/' in value or '\\' in value:return 'Details are available in local logs.'
    return value[:400]


def public_status(record):
    output={}
    for key in ('stage','phase','epoch','epochs','epoch_target','last_complete_epoch','device',
                'split','episodes_done','episodes_total','reason','error','run_id','cumulative_wall_seconds'):
        value=record.get(key)
        if isinstance(value,str):output[key]=public_text(value)
        elif isinstance(value,(int,float)) and not isinstance(value,bool) and finite(value) is not None:output[key]=value
    progress=record.get('evaluation_progress')
    if isinstance(progress,dict):
        output['evaluation_progress']={key:progress[key] for key in ('flights','expected_flights')
            if type(progress.get(key)) is int and 0<=progress[key]<=60}
    return output


def _sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def checkpoint_identity(record):
    if isinstance(record,str):return public_text(Path(record).name)
    if not isinstance(record,dict):return None
    output={}
    if type(record.get('epoch')) is int:output['epoch']=record['epoch']
    for key in ('checkpoint','path'):
        if isinstance(record.get(key),str):output[key]=public_text(Path(record[key]).name)
    for key in ('checkpoint_sha256','sha256'):
        if _sha(record.get(key)):output[key]=record[key]
    for key in ('mse',):
        value=finite(record.get(key))
        if value is not None:output[key]=value
    return output


def evaluation_row(record,*,receipt=None,run_identity=None,parent=False):
    """Recompute full60 outcomes; release a score only with pinned provenance."""
    if (record.get('suite')!='full' or record.get('sensor_profile')!='low-drift'
        or type(record.get('epoch')) is not int or record['epoch']<1
        or not _sha(record.get('checkpoint_sha256'))):return None
    sources=record.get('source_hashes',{})
    if (not isinstance(sources,dict) or not sources
        or any(not _sha(value) for value in sources.values())
        or not _sha(record.get('evaluation_source_sha256'))):return None
    try:
        project=str(Path(__file__).resolve().parents[1])
        if project not in sys.path:sys.path.insert(0,project)
        from drone_nav import recovery96_evaluation
        measured=recovery96_evaluation.summary(record)
    except (ValueError,KeyError,TypeError,ImportError):return None
    verified=False
    if parent:
        try:
            from drone_nav.recovery96_collection import source_identity
            from drone_nav.attitude_collection import file_hash
            verified=bool(record['epoch']==10 and record['checkpoint_sha256']==PARENT_SHA256
                and record['source_hashes']==source_identity()
                and record['evaluation_source_sha256']==file_hash(Path(recovery96_evaluation.__file__)))
        except (OSError,ValueError,ImportError):pass
    elif (isinstance(receipt,dict) and isinstance(run_identity,dict)
          and isinstance(run_identity.get('source_sha256'),dict)):
        verified=bool(receipt.get('epoch')==record['epoch']
            and receipt.get('checkpoint_sha256')==record['checkpoint_sha256']
            and receipt.get('nas_verified') is True
            and run_identity.get('model_contract')==record['contract']
            and run_identity.get('dataset_source_hashes')==record['source_hashes']
            and run_identity.get('source_sha256',{}).get('recovery96_evaluation.py')==record['evaluation_source_sha256'])
    valid=bool(verified and measured['selectable'] and measured['expected_flights']==60 and measured['flights']==60)
    flights=record['flights']
    baseline=sum(row['status']=='success' for row in flights if row['scenario']=='baseline')
    recovery=sum(row['status']=='success' for row in flights if row['scenario']!='baseline')
    return dict(epoch=record['epoch'],complete=measured['complete'],valid=valid,verified=verified,
        score=finite(measured['score_percent']) if valid else None,
        counts={key:measured['counts'][key] for key in ('success','collision','exit','timeout','invalid','wall-budget')},
        baseline_goals=baseline,recovery_goals=recovery,flights=measured['flights'],
        checkpoint_sha256=record['checkpoint_sha256'])


def _evaluations(run):
    values=[]
    identity=read(run/'identity.json')
    for path in sorted(run.glob('evaluation-*.json')):
        if path.name.endswith('.summary.json'):continue
        record=read(path)
        epoch=record.get('epoch')
        if type(epoch) is not int or path.name!=f'evaluation-{epoch:03d}.json':continue
        row=evaluation_row(record,receipt=read(run/f'epoch-{epoch:03d}.json'),run_identity=identity)
        if row is not None:values.append(row)
    return sorted(values,key=lambda row:row['epoch'])


def _arm(root,name):
    run=root/'arms'/name
    base=_BASE.snapshot(run)
    evaluations=_evaluations(run)
    pilot=next((r for r in evaluations if r['epoch']==5),None)
    completed=[row for row in evaluations if row['valid']]
    best=max(completed,key=lambda row:(row['score'],-row['epoch'])) if completed else None
    selected=read(run/'best-flight.json')
    selected_verified=next((row for row in completed if row['epoch']==selected.get('epoch')
        and row['checkpoint_sha256']==selected.get('checkpoint_sha256')),None)
    selected_identity=checkpoint_identity(selected) if selected_verified else None
    if selected_identity is not None:selected_identity['score']=selected_verified['score']/100.
    return dict(name=name,label=ARM_LABELS[name],status=public_status(read(run/'status.json')),
        epochs=base['epochs'],evaluations=evaluations,pilot=pilot,best=best,
        selected_best_flight=selected_identity,
        best_validation=checkpoint_identity(read(run/'best-validation.json')),
        latest=checkpoint_identity(read(run/'latest.json')),age_seconds=base['age_seconds'])


def snapshot(root):
    root=Path(root);campaign=read(root/'campaign.json')
    stage=public_text(campaign.get('stage')) or 'preparation'
    active=campaign.get('active_arm') if campaign.get('active_arm') in ARMS else None
    selected=campaign.get('selected_arm') if campaign.get('selected_arm') in ARMS else None
    arms=[_arm(root,name) for name in ARMS]
    active_view=next((arm for arm in arms if arm['name']==active),None)
    preparation=public_status(read(root/'preparation'/'status.json'))
    datasets=[]
    for split in ('train','validation'):
        candidates=(root/'preparation'/'dataset'/split/'manifest.json',root/'dataset'/split/'manifest.json')
        path=next((p for p in candidates if p.exists()),candidates[0])
        manifest=read(path);rows=manifest.get('episodes',[])
        if not isinstance(rows,list):rows=[]
        datasets.append(dict(split=split,target=20,completed=len(rows),
            qualified=sum(isinstance(row,dict) and row.get('eligible_for_training') is True for row in rows),
            status=public_text(manifest.get('status')) or 'pending',frames=manifest.get('total_frames')
                if type(manifest.get('total_frames')) is int else 0))
    parent=evaluation_row(read(root/'parent-evaluation.json'),parent=True)
    if parent is not None and (not parent['valid'] or parent['epoch']!=10 or parent['checkpoint_sha256']!=PARENT_SHA256):parent=None
    continuation=None
    if selected:
        arm=next(row for row in arms if row['name']==selected)
        rows=[row for row in arm['evaluations'] if row['epoch']>5]
        continuation=dict(arm=selected,label=ARM_LABELS[selected],status=arm['status'],
            evaluations=rows,best=max((r for r in rows if r['valid']),key=lambda r:r['score'],default=None))
    campaign_path=root/'campaign.json'
    age=max(0,time.time()-campaign_path.stat().st_mtime) if campaign_path.exists() else None
    return dict(campaign=dict(stage=stage,active_arm=active,selected_arm=selected,
                    updated=public_text(campaign.get('updated')),reason=public_text(campaign.get('reason'))),
        preparation=preparation,datasets=datasets,parent=parent,arms=arms,active=active_view,
        continuation=continuation,age_seconds=age)


# Reuse the existing no-dependency, locally served SVG plots and styles.
_STYLE=_BASE.HTML.split('<style>',1)[1].split('</style>',1)[0]
_PLOT=_BASE.HTML.split('const el=id=>',1)[1].split('async function refresh()',1)[0]
HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone recovery accuracy sweep</title><style>'''+_STYLE+'''
.cards{display:flex;gap:20px;flex-wrap:wrap}.card{padding:16px;background:#1b202a;border-radius:8px;flex:1;min-width:220px}.scroll{overflow:auto}.good{color:#8de0a3}
</style><h1>Drone / recovery accuracy sweep</h1>
<p class="muted">Simulator only · unchanged recovery-v2 policy and 96×96 remembered map · declared simulated low-drift VIO, not real SLAM</p>
<p id="campaign">Waiting for campaign status…</p><p id="reason" class="muted"></p>
<div class="cards"><div class="card"><strong>New full-history demonstrations</strong><p id="preparation">No preparation results yet</p></div><div class="card"><strong>Serial experiment</strong><p>Four arms run one at a time for five epochs. All use the same validation flights. The selected arm then continues toward 50 total epochs.</p></div></div>
<h2>Measured comparison</h2><p class="muted">The epoch-ten parent is measured separately. Each pilot row shows its own completed epoch-five evaluation. A pending or invalid result has no score. Higher is better.</p>
<p class="muted">The flight index awards goals 100, exits 10, timeouts 5 and collisions 0, weighted 70% navigation and 30% recovery. Every scored evaluation contains the same full 60 registered flights.</p>
<div class="scroll"><table><thead><tr><th>Checkpoint</th><th>State</th><th>Index</th><th>Navigation goals</th><th>Recovery goals</th><th>Collisions</th><th>Exits</th><th>Timeouts</th></tr></thead><tbody id="comparison"></tbody></table></div>
<h2 id="active-title">Active arm · waiting</h2><p id="status"></p><progress id="progress" max="1" value="0"></progress><p id="steps"></p>
<p>Selected flight checkpoint: <code id="best">Not selected yet</code> · Latest: <code id="latest">Not saved yet</code></p>
<h2>Expert-command error · logarithmic scale</h2><p class="muted">Active arm only: training (blue) and the common validation set (orange). This is unweighted mean squared command error; lower is better. Other arms and prior runs are not merged into this curve.</p><svg id="loss" viewBox="0 0 1000 280" role="img" aria-label="Active arm training and validation command error"></svg>
<h2>Validation error by flight phase · logarithmic scale</h2><p class="muted">Ordinary flight (blue), recovery (orange), and goal capture (purple) show unweighted validation command error within the recorded frame groups.</p><svg id="critical" viewBox="0 0 1000 280" role="img" aria-label="Active arm validation error by flight phase"></svg>
<h2>Active arm measured flight index</h2><p class="muted">Blue points are verified full evaluations of this arm. The orange parent reference stays separate. Missing epochs have no estimated score.</p><svg id="flight" viewBox="0 0 1000 280" role="img" aria-label="Active arm measured flight index and separate parent reference"></svg>
<h2>Selected continuation</h2><p id="continuation" class="muted">No continuation selected.</p>
<script>const el=id=>'''+_PLOT+'''
function displayScore(row){return row&&row.valid&&number(row.score)?row.score.toFixed(2):'—'}
function appendComparison(label,state,row){const tr=document.createElement('tr');for(const value of[label,state,displayScore(row),row?row.baseline_goals+'/20':'—',row?row.recovery_goals+'/40':'—',...['collision','exit','timeout'].map(k=>row?row.counts[k]:'—')]){const td=document.createElement('td');td.textContent=value;tr.appendChild(td)}el('comparison').appendChild(tr)}
async function refresh(){try{const response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw Error(response.status);const d=await response.json(),c=d.campaign;el('campaign').textContent=c.stage+' · '+(c.active_arm?'active: '+c.active_arm:'no arm running')+(d.age_seconds===null?'':' · campaign updated '+Math.round(d.age_seconds)+' seconds ago');el('reason').textContent=c.reason||'';el('preparation').textContent=d.datasets.map(r=>r.split+': '+r.completed+'/'+r.target+' flights, '+r.qualified+' qualified ('+r.status+')').join(' · ');el('comparison').replaceChildren();appendComparison('Parent · recovery epoch 10',d.parent?'Verified full 60':'Waiting for verified parent result',d.parent);for(const arm of d.arms){const row=arm.pilot,state=row?(row.valid?'Epoch 5 complete':!row.verified?'Provenance not verified':row.complete?'Invalid evaluation':'Evaluation pending'):(arm.status.stage||'Queued');appendComparison(arm.label,state,row)}const a=d.active,s=a?a.status:{};el('active-title').textContent=a?'Active arm · '+a.label:'Active arm · waiting';el('status').textContent=a?(s.stage||s.phase||'Starting')+' · epoch '+(s.epoch??s.last_complete_epoch??0)+' / '+(s.epoch_target||s.epochs||5)+(s.reason||s.error?' · '+(s.reason||s.error):'')+(a.age_seconds===null?'':' · status updated '+Math.round(a.age_seconds)+' seconds ago'):'Charts begin when campaign.json names an active arm.';const ep=s.evaluation_progress;el('progress').max=ep?ep.expected_flights:(s.episodes_total||1);el('progress').value=ep?ep.flights:(s.episodes_done||0);el('steps').textContent=ep?'Evaluating '+ep.flights+'/'+ep.expected_flights+' flights':s.episodes_total?(s.split||s.stage||'Current phase')+': '+(s.episodes_done||0)+'/'+s.episodes_total+' flights':'';el('best').textContent=checkpoint(a&&a.selected_best_flight,'Not selected yet');el('latest').textContent=checkpoint(a&&a.latest,'Not saved yet');plot('loss',a?a.epochs:[],['train','validation'],true);plot('critical',a?a.epochs:[],['ordinary','recovery','goal_capture'],true);const measured=a?a.evaluations.filter(r=>r.valid).map(r=>({...r,label:'Arm epoch '+r.epoch})):[];if(d.parent)measured.unshift({epoch:0,parent_score:d.parent.score,label:'Parent recovery epoch 10 · separate reference'});plot('flight',measured,['score','parent_score'],false,true);const follow=d.continuation;el('continuation').textContent=follow?follow.label+' · '+(follow.status.stage||'Selected')+' · '+(follow.best?'best measured index '+displayScore(follow.best)+' at epoch '+follow.best.epoch:'waiting for a completed evaluation after epoch 5'):'No continuation selected.'}catch(error){el('campaign').textContent='Dashboard connection unavailable; retrying…'}}refresh();setInterval(refresh,3000);</script></html>'''


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root','--run-root',dest='root',type=Path,required=True)
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args();validate_host(args.host)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':body=HTML.encode();kind='text/html; charset=utf-8'
            elif self.path=='/api/status':body=json.dumps(snapshot(args.root),allow_nan=False).encode();kind='application/json'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()

if __name__=='__main__':main()
