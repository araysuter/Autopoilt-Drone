"""Private read-only targeted learner view with independent training/eval progress."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path: sys.path.insert(0,str(PROJECT))
_SPEC = importlib.util.spec_from_file_location('_targeted_sweep_view', Path(__file__).with_name('recovery96-sweep-dashboard.py'))
_OLD = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_OLD)
read, finite, validate_host = _OLD.read, _OLD.finite, _OLD.validate_host
_CACHE = {}


def _verified(request, identity):
    """Hash small receipts every refresh; cache large results until any file changes."""
    from drone_nav.recovery96_async_evaluation import verified_result, json_hash, request_paths
    value=read(request);epoch=value.get('epoch')
    if type(epoch) is not int or epoch%5 or epoch<5:raise ValueError('Unregistered evaluation epoch')
    _,receipt,result=request_paths(request.parent,epoch)
    if value.get('result')!=str(result.resolve()):raise ValueError('Evaluation path escaped current run')
    if (value.get('identity_sha256')!=json_hash(identity) or value.get('source_sha256')!=identity.get('source_sha256')
            or value.get('manifests')!=identity.get('manifests') or value.get('dataset_source_hashes')!=identity.get('dataset_source_hashes')):
        raise ValueError('Evaluation does not match current learner identity')
    fingerprint=(json_hash(value),json_hash(read(receipt)),result.stat().st_mtime_ns,result.stat().st_size,json_hash(identity))
    cached=_CACHE.get(str(request))
    if cached is None or cached[0]!=fingerprint:
        cached=(fingerprint,verified_result(request));_CACHE[str(request)]=cached
    return cached[1]


def _parent(root,identity):
    from drone_nav.levit_training import digest
    from drone_nav.recovery96_evaluation import summary
    from drone_nav.recovery96_targeted_training import PARENT_SHA256
    selected=read(root/'best-flight.json')
    # Parent registration is immutable launch evidence; it remains separate from new epochs.
    candidate=read(root/'parent-reference.json')
    if not candidate and selected.get('origin')=='preserved-selected-parent':candidate=selected
    path=candidate.get('evaluation_path')
    if not isinstance(path,str):return None
    try:
        if digest(Path(path))!=identity.get('parent_evaluation_sha256'):return None
        raw=read(Path(path));measured=summary(raw)
        if (not measured['selectable'] or raw.get('checkpoint_sha256')!=PARENT_SHA256
                or raw.get('epoch')!=5 or raw.get('source_hashes')!=identity.get('dataset_source_hashes')
                or raw.get('evaluation_source_sha256')!=identity.get('source_sha256',{}).get('recovery96_evaluation.py')):return None
        return dict(epoch=0,source_epoch=5,index=measured['score_percent'],checkpoint_sha256=PARENT_SHA256,
                    navigation_goals=round(measured['scenario_success_rates']['baseline']*20),
                    recovery_goals=measured['counts']['success']-round(measured['scenario_success_rates']['baseline']*20))
    except (OSError,ValueError,KeyError,TypeError):return None


def snapshot(root):
    from drone_nav.recovery96_async_evaluation import json_hash
    root=Path(root).resolve();status_path=root/'status.json';identity=read(root/'identity.json');raw_status=read(status_path)
    status=_OLD.public_status(raw_status)
    status['validation_cohort']=_OLD.public_text(raw_status.get('validation_cohort'))
    evaluations=[]
    for request in sorted(root.glob('evaluation-*.request.json')):
        value=read(request);epoch=value.get('epoch')
        if type(epoch) is not int or epoch<5 or epoch%5 or request.name!=f'evaluation-{epoch:03d}.request.json':continue
        receipt=read(root/f'evaluation-{epoch:03d}.receipt.json')
        state=receipt.get('state') if receipt.get('state') in ('queued','running','complete','failed','aborted','aborted-budget') else 'unverified'
        row=dict(epoch=epoch,state=state,index=None,navigation_goals=None,recovery_goals=None,
                 flights=0,error=_OLD.public_text(receipt.get('error')),checkpoint_sha256=value.get('checkpoint_sha256'))
        if state=='running':
            partial=read(root/f'evaluation-{epoch:03d}.json');flights=partial.get('flights',[])
            if isinstance(flights,list):row['flights']=min(60,len(flights))
        if state=='complete':
            try:
                measured=_verified(request,identity)
                row.update(index=measured['score_percent'],flights=60,navigation_goals=round(measured['scenario_success_rates']['baseline']*20),
                    recovery_goals=measured['counts']['success']-round(measured['scenario_success_rates']['baseline']*20),counts=measured['counts'])
            except (OSError,ValueError,KeyError,TypeError):row.update(state='unverified',error='Completed receipt or result did not verify')
        evaluations.append(row)
    epochs=[]
    for path in sorted(root.glob('epoch-*.json')):
        receipt=read(path);epoch=receipt.get('epoch');metrics=receipt.get('metrics',{})
        if (type(epoch) is not int or path.name!=f'epoch-{epoch:03d}.json' or receipt.get('nas_verified') is not True
                or receipt.get('identity_sha256')!=json_hash(identity)):continue
        row={'epoch':epoch}
        for key in ('train','base_validation','hard_validation','finish_validation','wall_validation'):
            row[key]=finite(metrics.get(key,{}).get('mse'))
        epochs.append(row)
    parent=_parent(root,identity);selected=read(root/'best-flight.json');selected_view=None
    if parent and selected.get('checkpoint_sha256')==parent['checkpoint_sha256']:
        selected_view=_OLD.checkpoint_identity(selected);selected_view['index']=parent['index']
    else:
        match=next((row for row in evaluations if row['state']=='complete' and row['epoch']==selected.get('epoch')
                    and row['checkpoint_sha256']==selected.get('checkpoint_sha256')),None)
        if match:selected_view=_OLD.checkpoint_identity(selected);selected_view['index']=match['index']
    active=next((row for row in evaluations if row['state']=='running'),None)
    complete=[row['epoch'] for row in evaluations if row['state']=='complete']
    return dict(status=status,training_epoch=raw_status.get('epoch',raw_status.get('last_complete_epoch',0)),
        last_complete_training_epoch=raw_status.get('last_complete_epoch',0),
        evaluating_epoch=active['epoch'] if active else None,evaluation_flights=active['flights'] if active else 0,
        last_complete_evaluation_epoch=max(complete,default=None),pending_evaluations=sum(row['state'] in ('queued','running') for row in evaluations),
        epochs=epochs,evaluations=evaluations,parent=parent,selected_best_flight=selected_view,
        best_validation=_OLD.checkpoint_identity(read(root/'best-validation.json')),latest=_OLD.checkpoint_identity(read(root/'latest.json')),
        age_seconds=max(0,time.time()-status_path.stat().st_mtime) if status_path.exists() else None)


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone targeted recovery</title><style>'''+_OLD._STYLE+'''
.cards{display:flex;gap:20px;flex-wrap:wrap}.card{padding:16px;background:#1b202a;border-radius:8px;flex:1;min-width:240px}.scroll{overflow:auto}
</style><h1>Drone / targeted recovery</h1><p class="muted">Simulator only · unchanged recovery-v2 policy · finish and wall repair demonstrations · strict Studio MPS</p>
<p id="status">Connecting…</p><div class="cards"><div class="card"><strong>Training</strong><p id="training">Waiting…</p></div><div class="card"><strong>Background flight evaluation</strong><p id="evaluation">Waiting…</p></div></div>
<p class="muted">One independent evaluator runs every five epochs while training continues. Shared GPU resources can reduce training speed. The queue is bounded at two snapshots.</p>
<p>Best measured flight checkpoint: <code id="best">Waiting…</code></p><p>Best shared validation checkpoint: <code id="bestval">Waiting…</code></p><p>Latest training checkpoint: <code id="latest">Waiting…</code></p>
<h2>Expert-command error · logarithmic scale</h2><p class="muted">Blue: training · orange: original validation (80 flights) · purple: difficult-route validation (20 flights). Each training flight appears once per epoch; validation stays separate.</p><svg id="loss" viewBox="0 0 1000 280" aria-label="Training and shared validation command error"></svg>
<h2>New repair validation · logarithmic scale</h2><p class="muted">Blue: finish-repair validation (20 flights) · orange: wall-repair validation (20 flights). Full histories stream from local storage without clipping flights.</p><svg id="repairs" viewBox="0 0 1000 280" aria-label="Finish and wall repair validation error"></svg>
<h2>Complete measured flight index</h2><p class="muted">Blue: new complete full60 evaluations · orange: selected epoch-five parent reference at x=0. Partial, failed and pending evaluations have no score.</p><p class="muted">100 means all flights reached and held the goal; the index weights full-route flights 70%, overshoot 15%, and cross-track 15%, with success 100, exit 10, timeout 5, and collision 0.</p><svg id="flight" viewBox="0 0 1000 280" aria-label="Completed flight scores and separate parent reference"></svg>
<div class="scroll"><table><thead><tr><th>Checkpoint</th><th>State</th><th>Flights</th><th>Index</th><th>Navigation</th><th>Recovery</th><th>Collisions</th><th>Exits</th><th>Timeouts</th></tr></thead><tbody id="results"></tbody></table></div>
<script>const el=id=>'''+_OLD._PLOT+'''
function checkpointLabel(value,fallback,kind='latest',parent=false){if(!value||!Number.isInteger(value.epoch))return fallback;let label=(parent?'Parent epoch ':'Epoch ')+value.epoch;if(kind==='flight'&&number(value.index))label+=' · Index '+value.index.toFixed(2);if(kind==='validation'&&number(value.mse))label+=' · Error '+value.mse.toFixed(5);return label}
function cohortLabel(value){return {base:'original validation (80 flights)',hard:'difficult-route validation (20 flights)',finish:'finish-repair validation (20 flights)',wall:'wall-repair validation (20 flights)',train:'training',validation:'validation'}[value]||value||'Current phase'}
async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(r.status);const d=await r.json(),s=d.status;el('status').textContent=(s.run_id||'Targeted run')+' · '+(s.stage||'Starting')+(s.reason?' · '+s.reason:'')+(d.age_seconds===null?'':' · updated '+Math.round(d.age_seconds)+' seconds ago');el('training').textContent='Epoch '+d.training_epoch+' / '+(s.epochs||50)+' · last saved '+d.last_complete_training_epoch+(s.episodes_total?' · '+cohortLabel(s.validation_cohort||s.stage)+': '+(s.episodes_done||0)+'/'+s.episodes_total+' flights':'');el('evaluation').textContent=(d.evaluating_epoch===null?'No evaluator active':'Evaluating epoch '+d.evaluating_epoch+' · '+d.evaluation_flights+'/60 flights')+' · latest complete '+(d.last_complete_evaluation_epoch??'none')+' · '+d.pending_evaluations+' outstanding';el('best').textContent=checkpointLabel(d.selected_best_flight,'No verified selection','flight',Boolean(d.parent&&d.selected_best_flight&&d.parent.checkpoint_sha256===d.selected_best_flight.checkpoint_sha256));el('bestval').textContent=checkpointLabel(d.best_validation,'No saved validation checkpoint','validation');el('latest').textContent=checkpointLabel(d.latest,'No saved checkpoint');plot('loss',d.epochs,['train','base_validation','hard_validation'],true);plot('repairs',d.epochs,['finish_validation','wall_validation'],true);const points=d.evaluations.filter(v=>v.state==='complete').map(v=>({epoch:v.epoch,score:v.index}));if(d.parent)points.unshift({epoch:0,parent_score:d.parent.index,label:'Selected parent epoch 5'});plot('flight',points,['score','parent_score'],false,true);el('results').replaceChildren();for(const row of d.evaluations){const tr=document.createElement('tr');for(const text of['Epoch '+row.epoch,row.state+(row.error?' · '+row.error:''),row.flights+'/60',number(row.index)?row.index.toFixed(2):'—',row.navigation_goals===null?'—':row.navigation_goals+'/20',row.recovery_goals===null?'—':row.recovery_goals+'/40',...['collision','exit','timeout'].map(key=>row.counts?row.counts[key]:'—')]){const td=document.createElement('td');td.textContent=text;tr.appendChild(td)}el('results').appendChild(tr)}}catch(error){el('status').textContent='Dashboard connection unavailable; retrying…'}}refresh();setInterval(refresh,3000);</script></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args();validate_host(args.host)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':body=HTML.encode();kind='text/html; charset=utf-8'
            elif self.path=='/api/status':body=json.dumps(snapshot(args.root),allow_nan=False).encode();kind='application/json'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()


if __name__=='__main__':main()
