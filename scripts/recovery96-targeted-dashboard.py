"""Private read-only targeted learner view with independent training/eval progress."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import hashlib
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
_COMPARISON_CACHE = {}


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


def _valid_comparison_flights(value, flights, plan, points):
    """Parallel partials can contain an ordered subsequence of registered cases."""
    workers = value.get('evaluation_workers')
    if 'evaluation_workers' in value and (type(workers) is not int or not 1 <= workers <= 4):
        return False
    parallel_partial = value.get('complete') is not True and type(workers) is int and 2 <= workers <= 4
    if not parallel_partial:
        return all(all(f.get(k) == v for k, v in plan[i].items())
                   and f.get('status') in points for i, f in enumerate(flights))
    cursor = 0
    for flight in flights:
        if not isinstance(flight, dict) or flight.get('status') not in points:
            return False
        while cursor < len(plan) and not all(flight.get(k) == v for k, v in plan[cursor].items()):
            cursor += 1
        if cursor == len(plan):
            return False
        cursor += 1
    return True


def comparison_snapshot(root):
    """Read the serial Stella experiment without mutating its run files."""
    root = Path(root)
    queue = read(root / 'training-queue.json')
    arms = []
    scenarios = ('baseline', 'near-goal-overshoot', 'cross-track-late-correction')
    points = {'success': 1., 'exit': .1, 'timeout': .05, 'collision': 0.}
    for name in ('train-map96-50', 'train-map224-50'):
        run = root / name
        status = read(run / 'status.json')
        rows = []
        for epoch in range(5, 51, 5):
            paths = sorted(run.glob(f'evaluation-{epoch:03d}*.json'))
            receipt = read(run / f'epoch-{epoch:03d}.json')
            row = {'epoch': epoch, 'state': 'pending', 'flights': None, 'index': None}
            for path in paths:
                try:
                    stat = path.stat()
                    receipt_hash = hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                    fingerprint = (stat.st_mtime_ns, stat.st_size, receipt_hash)
                    cached = _COMPARISON_CACHE.get(str(path))
                    if cached is not None and cached[0] == fingerprint:
                        candidate = cached[1].copy()
                    else:
                        value = read(path)
                        flights, plan = value.get('flights'), value.get('registered_plan')
                        candidate = {'epoch': epoch, 'state': 'unverified', 'flights': None, 'index': None}
                        map_size = 96 if name == 'train-map96-50' else 224
                        valid = (value.get('registration') == 'stella-full60-recovery96-task-v1'
                            and value.get('epoch') == epoch and value.get('suite') == 'full'
                            and value.get('map_size') == map_size and value.get('teacher_used') is False
                            and receipt.get('map_size') == map_size
                            and value.get('checkpoint_sha256') == receipt.get('checkpoint_sha256')
                            and _OLD._sha(receipt.get('checkpoint_sha256'))
                            and isinstance(flights, list) and isinstance(plan, list) and len(plan) == 60
                            and len(flights) <= 60
                            and _valid_comparison_flights(value, flights, plan, points)
                            and {scenario: sum(x.get('scenario') == scenario for x in plan) for scenario in scenarios}
                                == dict.fromkeys(scenarios, 20))
                        if valid:
                            candidate.update(state='in progress' if not value.get('complete') else 'unverified', flights=len(flights))
                            if value.get('complete') is True and len(flights) == 60:
                                indices = {scenario: sum(points[f['status']] for f in flights if f['scenario'] == scenario) / 20 for scenario in scenarios}
                                score = 100 * (.7 * indices[scenarios[0]] + .15 * indices[scenarios[1]] + .15 * indices[scenarios[2]])
                                if finite(value.get('score_percent')) is not None and abs(value['score_percent'] - score) < 1e-6:
                                    candidate.update(state='complete', index=score)
                        # Bound memory and retain only compact rows, never flight traces.
                        if len(_COMPARISON_CACHE) >= 100 and str(path) not in _COMPARISON_CACHE:
                            _COMPARISON_CACHE.pop(next(iter(_COMPARISON_CACHE)))
                        _COMPARISON_CACHE[str(path)] = (fingerprint, candidate.copy())
                    if candidate['state'] == 'complete':
                        row = candidate
                        break
                    if candidate['state'] == 'in progress':
                        if row['state'] != 'in progress' or candidate['flights'] > row['flights']:
                            row = candidate
                    elif row['state'] == 'pending':
                        row = candidate
                except (OSError, ValueError, TypeError, KeyError):
                    continue
            rows.append(row)
        public = _OLD.public_status(status)
        for k in ('flights_done', 'flights_total'):
            if type(status.get(k)) is int and status[k] >= 0: public[k] = status[k]
        queue_arm = next((a for a in queue.get('arms', []) if isinstance(a, dict) and Path(str(a.get('directory', ''))).name == name), {})
        arms.append({'name': name, 'status': public, 'queue_state': _OLD.public_text(queue_arm.get('state')), 'evaluations': rows})
    public_queue = {k: _OLD.public_text(queue.get(k)) for k in ('dataset_state', 'training_state', 'error') if isinstance(queue.get(k), str)}
    if isinstance(queue.get('publication'), dict):
        public_queue['publication_state'] = _OLD.public_text(queue['publication'].get('state'))
    return {'queue': public_queue, 'arms': arms, 'reference_percent': 60.25}


def goalhold_snapshot(root):
    """Read isolated v2 collection and learner progress without crossing roots."""
    root = Path(root)
    result = comparison_snapshot(root)
    result['reference_percent'] = None
    for arm in result['arms']:
        identity = read(root / arm['name'] / 'identity.json')
        if identity.get('dataset_contract') != 'catalog-stella-goalhold-velocity-v2':
            for row in arm['evaluations']:
                if row['state'] != 'pending':
                    row.update(state='unverified', flights=None, index=None)
    pipeline = read(root / 'pipeline-status.json')
    result['pipeline'] = {k: _OLD.public_text(pipeline.get(k)) for k in
                          ('state', 'stage', 'phase', 'split', 'error') if isinstance(pipeline.get(k), str)}
    result['pipeline_splits'] = {}
    splits = pipeline.get('splits')
    if isinstance(splits, dict):
        for split in ('train', 'validation', 'development'):
            entry = splits.get(split)
            if isinstance(entry, dict):
                result['pipeline_splits'][split] = {k: entry[k] for k in
                    ('capture_recorded', 'capture_total', 'replay_recorded', 'replay_total', 'physical_failures')
                    if type(entry.get(k)) is int and entry[k] >= 0}
                if isinstance(entry.get('physical_failures'), list):
                    result['pipeline_splits'][split]['physical_failures'] = len(entry['physical_failures'])
    result['collection'] = []
    for split, expected in (('train', 203), ('validation', 140), ('development', 20)):
        path = root / 'collection' / split / 'manifest.json'
        manifest = read(path)
        episodes, failures = manifest.get('episodes'), manifest.get('failures')
        result['collection'].append(dict(split=split, expected=expected,
            state=_OLD.public_text(manifest.get('status')),
            completed=len(episodes) if isinstance(episodes, list) else None,
            failures=len(failures) if isinstance(failures, list) else None))
    return result


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone targeted recovery</title><style>'''+_OLD._STYLE+'''
.cards{display:flex;gap:20px;flex-wrap:wrap}.card{padding:16px;background:#1b202a;border-radius:8px;flex:1;min-width:240px}.scroll{overflow:auto}
</style><h1>Drone / targeted recovery</h1><p class="muted">Simulator only · unchanged recovery-v2 policy · finish and wall repair demonstrations · strict Studio MPS</p>
<section><h2>Stella map-size comparison</h2><p class="muted">Simulator-only learned-policy Full60 · reference 60.25% (historical sensor profile) · missing evaluations are unscored.</p><p id="comparison-queue">Connecting…</p><div class="cards" id="comparison-arms"></div><div class="scroll"><table><thead><tr><th>Epoch</th><th>96 map index</th><th>224 map index</th></tr></thead><tbody id="comparison-results"></tbody></table></div></section><hr><h2>Previous targeted recovery run</h2><p id="status">Connecting…</p><div class="cards"><div class="card"><strong>Training</strong><p id="training">Waiting…</p></div><div class="card"><strong>Background flight evaluation</strong><p id="evaluation">Waiting…</p></div></div>
<p class="muted">One independent evaluator runs every five epochs while training continues. Shared GPU resources can reduce training speed. The queue is bounded at two snapshots.</p>
<p>Best measured flight checkpoint: <code id="best">Waiting…</code></p><p>Best shared validation checkpoint: <code id="bestval">Waiting…</code></p><p>Latest training checkpoint: <code id="latest">Waiting…</code></p>
<h2>Expert-command error · logarithmic scale</h2><p class="muted">Blue: training · orange: original validation (80 flights) · purple: difficult-route validation (20 flights). Each training flight appears once per epoch; validation stays separate.</p><svg id="loss" viewBox="0 0 1000 280" aria-label="Training and shared validation command error"></svg>
<h2>New repair validation · logarithmic scale</h2><p class="muted">Blue: finish-repair validation (20 flights) · orange: wall-repair validation (20 flights). Full histories stream from local storage without clipping flights.</p><svg id="repairs" viewBox="0 0 1000 280" aria-label="Finish and wall repair validation error"></svg>
<h2>Complete measured flight index</h2><p class="muted">Blue: new complete full60 evaluations · orange: selected epoch-five parent reference at x=0. Partial, failed and pending evaluations have no score.</p><p class="muted">100 means all flights reached and held the goal; the index weights full-route flights 70%, overshoot 15%, and cross-track 15%, with success 100, exit 10, timeout 5, and collision 0.</p><svg id="flight" viewBox="0 0 1000 280" aria-label="Completed flight scores and separate parent reference"></svg>
<div class="scroll"><table><thead><tr><th>Checkpoint</th><th>State</th><th>Flights</th><th>Index</th><th>Navigation</th><th>Recovery</th><th>Collisions</th><th>Exits</th><th>Timeouts</th></tr></thead><tbody id="results"></tbody></table></div>
<script>const el=id=>'''+_OLD._PLOT+'''
function checkpointLabel(value,fallback,kind='latest',parent=false){if(!value||!Number.isInteger(value.epoch))return fallback;let label=(parent?'Parent epoch ':'Epoch ')+value.epoch;if(kind==='flight'&&number(value.index))label+=' · Index '+value.index.toFixed(2);if(kind==='validation'&&number(value.mse))label+=' · Error '+value.mse.toFixed(5);return label}
function cohortLabel(value){return {base:'original validation (80 flights)',hard:'difficult-route validation (20 flights)',finish:'finish-repair validation (20 flights)',wall:'wall-repair validation (20 flights)',train:'training',validation:'validation'}[value]||value||'Current phase'}
async function refreshComparison(){try{const r=await fetch('/api/comparison',{cache:'no-store'});if(!r.ok)throw Error(r.status);const d=await r.json();el('comparison-queue').textContent='Queue: '+(d.queue.training_state||'waiting for queue status')+(d.queue.dataset_state?' · dataset '+d.queue.dataset_state:'')+(d.queue.publication_state?' · archive '+d.queue.publication_state:'')+(d.queue.error?' · '+d.queue.error:'');el('comparison-arms').replaceChildren();for(const arm of d.arms){const card=document.createElement('div');card.className='card';const title=document.createElement('strong');title.textContent=arm.name;const p=document.createElement('p'),s=arm.status;p.textContent=(arm.queue_state||'awaiting queue')+(s.stage?' · '+s.stage:'')+(Number.isInteger(s.epoch)?' · epoch '+s.epoch+'/50':'')+(Number.isInteger(s.last_complete_epoch)?' · saved '+s.last_complete_epoch:'')+(Number.isInteger(s.flights_done)&&Number.isInteger(s.flights_total)?' · '+s.flights_done+'/'+s.flights_total+' flights':'');card.append(title,p);el('comparison-arms').append(card)}el('comparison-results').replaceChildren();for(let i=0;i<10;i++){const tr=document.createElement('tr');for(const text of ['Epoch '+d.arms[0].evaluations[i].epoch,...d.arms.map(a=>{const x=a.evaluations[i];return number(x.index)?x.index.toFixed(2)+'%':x.state+(x.flights===null?'':' · '+x.flights+'/60')})]){const td=document.createElement('td');td.textContent=text;tr.appendChild(td)}el('comparison-results').appendChild(tr)}}catch(error){el('comparison-queue').textContent='Comparison unavailable; retrying…'}}refreshComparison();setInterval(refreshComparison,3000);
async function refresh(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(r.status);const d=await r.json(),s=d.status;el('status').textContent=(s.run_id||'Targeted run')+' · '+(s.stage||'Starting')+(s.reason?' · '+s.reason:'')+(d.age_seconds===null?'':' · updated '+Math.round(d.age_seconds)+' seconds ago');el('training').textContent='Epoch '+d.training_epoch+' / '+(s.epochs||50)+' · last saved '+d.last_complete_training_epoch+(s.episodes_total?' · '+cohortLabel(s.validation_cohort||s.stage)+': '+(s.episodes_done||0)+'/'+s.episodes_total+' flights':'');el('evaluation').textContent=(d.evaluating_epoch===null?'No evaluator active':'Evaluating epoch '+d.evaluating_epoch+' · '+d.evaluation_flights+'/60 flights')+' · latest complete '+(d.last_complete_evaluation_epoch??'none')+' · '+d.pending_evaluations+' outstanding';el('best').textContent=checkpointLabel(d.selected_best_flight,'No verified selection','flight',Boolean(d.parent&&d.selected_best_flight&&d.parent.checkpoint_sha256===d.selected_best_flight.checkpoint_sha256));el('bestval').textContent=checkpointLabel(d.best_validation,'No saved validation checkpoint','validation');el('latest').textContent=checkpointLabel(d.latest,'No saved checkpoint');plot('loss',d.epochs,['train','base_validation','hard_validation'],true);plot('repairs',d.epochs,['finish_validation','wall_validation'],true);const points=d.evaluations.filter(v=>v.state==='complete').map(v=>({epoch:v.epoch,score:v.index}));if(d.parent)points.unshift({epoch:0,parent_score:d.parent.index,label:'Selected parent epoch 5'});plot('flight',points,['score','parent_score'],false,true);el('results').replaceChildren();for(const row of d.evaluations){const tr=document.createElement('tr');for(const text of['Epoch '+row.epoch,row.state+(row.error?' · '+row.error:''),row.flights+'/60',number(row.index)?row.index.toFixed(2):'—',row.navigation_goals===null?'—':row.navigation_goals+'/20',row.recovery_goals===null?'—':row.recovery_goals+'/40',...['collision','exit','timeout'].map(key=>row.counts?row.counts[key]:'—')]){const td=document.createElement('td');td.textContent=text;tr.appendChild(td)}el('results').appendChild(tr)}}catch(error){el('status').textContent='Dashboard connection unavailable; retrying…'}}refresh();setInterval(refresh,3000);</script></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--comparison-root',type=Path);parser.add_argument('--goalhold-root',type=Path);parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args();validate_host(args.host)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':
                page=HTML
                if args.comparison_root is None:
                    page=page[:page.index('<section><h2>Stella map-size comparison')] + page[page.index('<p id="status">'): ]
                    page=page[:page.index('async function refreshComparison()')] + page[page.index('async function refresh(){'): ]
                if args.goalhold_root:
                    section = HTML[HTML.index('<section><h2>Stella map-size comparison'):HTML.index('</section>')+len('</section>')]
                    section = section.replace('Stella map-size comparison', 'Stella goal-hold v2 map comparison')
                    section = section.replace('Simulator-only learned-policy Full60 · reference 60.25% (historical sensor profile) · missing evaluations are unscored.', 'Simulator-only learned-policy Full60 · v2 training data · partial evaluations are unscored. The historical 60.25% figure uses a different sensor profile and is not a direct comparison.')
                    section = section.replace('comparison-', 'goalhold-').replace('<p id="goalhold-queue">', '<p id="goalhold-collection">Connecting…</p><p id="goalhold-queue">')
                    anchor = '<section><h2>Stella map-size comparison' if '<section><h2>Stella map-size comparison' in page else '<p id="status">'
                    page = page.replace(anchor, section + anchor, 1)
                    start, end = HTML.index('async function refreshComparison()'), HTML.index('async function refresh(){')
                    js = HTML[start:end].replace('refreshComparison', 'refreshGoalhold').replace('/api/comparison', '/api/goalhold').replace('comparison-', 'goalhold-')
                    js = js.replace("const d=await r.json();", "const d=await r.json();el('goalhold-collection').textContent='Pipeline: '+(d.pipeline.stage||d.pipeline.state||'waiting')+' · '+d.collection.map(x=>{const p=d.pipeline_splits[x.split]||{};return x.split+': capture '+(p.capture_recorded??'—')+'/'+(p.capture_total??x.expected)+', replay '+(p.replay_recorded??x.completed??'—')+'/'+(p.replay_total??x.expected)+(p.physical_failures?' · failures '+p.physical_failures:'')}).join(' · ');")
                    page = page.replace('async function refresh(){', js + 'async function refresh(){', 1)
                body=page.encode();kind='text/html; charset=utf-8'
            elif self.path=='/api/goalhold' and args.goalhold_root:body=json.dumps(goalhold_snapshot(args.goalhold_root),allow_nan=False).encode();kind='application/json'
            elif self.path=='/api/comparison' and args.comparison_root:body=json.dumps(comparison_snapshot(args.comparison_root),allow_nan=False).encode();kind='application/json'
            elif self.path=='/api/status':body=json.dumps(snapshot(args.root),allow_nan=False).encode();kind='application/json'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()


if __name__=='__main__':main()
