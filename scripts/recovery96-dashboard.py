"""Read-only recovery-v2 preparation/training dashboard; private and self-contained."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import ipaddress
import json
import math
from pathlib import Path
import time


def read(path):
    try:
        value=json.loads(path.read_text())
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError): return {}


def finite(value):
    return float(value) if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) else None


def identity(record):
    if isinstance(record,str): return Path(record).name
    if not isinstance(record,dict): return None
    return {key:Path(str(record[key])).name if key in ('checkpoint','path') else record[key]
        for key in ('epoch','checkpoint','path','sha256','checkpoint_sha256','score','mse') if key in record}


def evaluation_row(record,parent=False):
    summary=record.get('summary',{})
    if not isinstance(summary,dict): return None
    # Never plot twenty-flight monitors, old tasks, sidecars, or stress results
    # on the sixty-flight nominal development index.
    if (record.get('contract')!='recovery224-map3x96-gru512-localstate13-bodyxyyaw20hz-v2'
            or record.get('suite',summary.get('suite'))!='full'
            or summary.get('expected_flights')!=60
            or record.get('sensor_profile',summary.get('sensor_profile'))!='low-drift'):
        return None
    epoch=record.get('epoch')
    if type(epoch) is not int: return None
    complete=record.get('complete') is True and summary.get('complete') is True
    valid=summary.get('valid') is True
    score=finite(summary.get('composite_percent')) if complete and valid else None
    counts=summary.get('counts',{})
    if not isinstance(counts,dict): counts={}
    return {'epoch':0 if parent else epoch,'label':'Original checkpoint (new task)' if parent else f'Epoch {epoch}',
        'complete':complete,'valid':valid,'score':None if parent else score,'parent_score':score if parent else None,
        'counts':{key:counts.get(key,0) for key in ('success','collision','exit','timeout')},
        'checkpoint_sha256':record.get('checkpoint_sha256'),'source_checkpoint_epoch':record.get('source_checkpoint_epoch')}


def snapshot(root):
    root=Path(root)
    run=root/'run' if (root/'run'/'status.json').exists() else root
    status_path=next((path for path in (run/'status.json',root/'preparation'/'status.json',root/'dataset'/'status.json') if path.exists()),root/'status.json')
    status=read(status_path)
    public={key:status[key] for key in ('stage','phase','epoch','epochs','epoch_target','device','split',
        'episodes_done','episodes_total','reason','error','run_id','last_complete_epoch','cumulative_wall_seconds') if key in status}
    epochs=[]
    for path in sorted(run.glob('epoch-*.json')):
        row=read(path);metrics=row.get('metrics',{})
        if type(row.get('epoch')) is not int or not isinstance(metrics,dict): continue
        output={'epoch':row['epoch']}
        for split in ('train','validation'):
            values=metrics.get(split,{})
            output[split]=finite(values.get('mse')) if isinstance(values,dict) else None
        validation=metrics.get('validation',{})
        for group in ('ordinary','recovery','goal_capture'):
            output[group]=finite(validation.get(group+'_mse')) if isinstance(validation,dict) else None
        epochs.append(output)
    epochs.sort(key=lambda row:row['epoch'])
    evaluations=[]
    parent=evaluation_row(read(run/'initial-evaluation.json'),True)
    if parent: evaluations.append(parent)
    for path in sorted(run.glob('evaluation-*.json')):
        if path.name.endswith('.summary.json'): continue
        row=evaluation_row(read(path))
        if row: evaluations.append(row)
    evaluations.sort(key=lambda row:row['epoch'])
    progress=''
    evaluation=status.get('evaluation_progress')
    if isinstance(evaluation,dict):
        progress=f"Flight evaluation: {evaluation.get('flights',0)} / {evaluation.get('expected_flights',60)} cases measured"
    elif status.get('episodes_total'):
        progress=f"{status.get('split',status.get('stage','Current phase'))}: {status.get('episodes_done',0)} / {status['episodes_total']} flights"
    datasets=[]
    for split,target in (('train',160),('validation',80)):
        manifest_path=next((path for path in (root/'preparation'/'dataset'/split/'manifest.json',root/'dataset'/split/'manifest.json') if path.exists()),root/'dataset'/split/'manifest.json')
        manifest=read(manifest_path)
        rows=manifest.get('episodes',[])
        if not isinstance(rows,list): rows=[]
        qualified=sum(isinstance(row,dict) and row.get('eligible_for_training') is True for row in rows)
        datasets.append({'split':split,'completed':len(rows),'qualified':qualified,'target':target,'status':manifest.get('status','pending')})
    if not status or public.get('stage',public.get('phase','')) in ('preparing','collecting','qualification'):
        progress=' | '.join(f"{row['split']}: {row['completed']}/{row['target']} flights, {row['qualified']} qualified ({row['status']})" for row in datasets)
        if not status: public={'stage':'dataset preparation','epochs':50}
    latest=read(run/'latest.json')
    age=max(0,time.time()-status_path.stat().st_mtime) if status_path.exists() else None
    return {'status':public,'progress':progress,'datasets':datasets,'epochs':epochs,'evaluations':evaluations,
        'selected_best_flight':identity(read(run/'best-flight.json')),
        'best_validation':identity(read(run/'best-validation.json')),
        'latest':identity(latest) or identity(status.get('latest_checkpoint')),'age_seconds':age}


HTML='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone · recovery training</title>\n<style>body{font:16px system-ui;background:#111318;color:#edf0f5;margin:4vw;max-width:1250px}h1,h2{font-weight:600}.muted{color:#a2adc0}svg{width:100%;height:280px}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #303642}.blue{color:#65aaff}.orange{color:#ff9b4a}progress{width:100%;accent-color:#65aaff}code{overflow-wrap:anywhere}</style>\n<h1>Drone / recovery training</h1><p class="muted">Current recovery run only · 96×96 remembered map · simulator only</p><p class="muted">New task: stop within 22 cm, below 8 cm/s, for one second. Lower-drift SIMULATED VIO is an explicit sensor assumption; this is not real SLAM.</p>\n<p id="status">Connecting…</p><progress id="progress" max="1" value="0"></progress><p id="steps"></p>\n<p>Selected best flight checkpoint: <code id="best">Not selected yet</code></p><p>Best validation-error checkpoint: <code id="bestval">Not selected yet</code></p><p>Latest training checkpoint: <code id="latest">Not saved yet</code></p>\n<h2>Expert-command error · logarithmic scale</h2><p class="muted">Unweighted mean squared command error compares <span class="blue">training</span> and <span class="orange">validation</span> demonstrations; lower is better.</p><svg id="loss" viewBox="0 0 1000 280" role="img" aria-label="Training and validation unweighted command error"></svg>\n<h2>Validation error by flight phase · logarithmic scale</h2><p class="muted"><span class="blue">Ordinary flight</span>, <span class="orange">recovery</span>, and <span style="color:#c69aff">goal capture</span> compare unweighted validation command errors within their recorded frame groups; lower is better.</p><svg id="critical" viewBox="0 0 1000 280" role="img" aria-label="Validation error for ordinary flight, recovery and goal capture"></svg>\n<h2>Measured flight index</h2><p class="muted">Goals earn 100 points, boundary exits 10, timeouts 5 and collisions 0; the index combines 70% navigation and 30% recovery. Scores appear only at completed evaluations every five epochs, and higher is better.</p><p class="muted"><span class="blue">New training checkpoints</span> / <span class="orange">Original checkpoint at epoch 0 on this same new task and simulated sensor profile</span>; older map96 scores are excluded and missing epochs have no estimated score.</p><svg id="flight" viewBox="0 0 1000 280" role="img" aria-label="Measured flight index at evaluated epochs"></svg>\n<h2>Evaluated checkpoints</h2><p class="muted">Counts are measured simulator outcomes; a pending evaluation has no completed score.</p><table><thead><tr><th>Checkpoint</th><th>State</th><th>Score</th><th>Goals</th><th>Collisions</th><th>Exits</th><th>Timeouts</th></tr></thead><tbody id="evaluations"></tbody></table>\n<script>\nconst el=id=>document.getElementById(id), number=x=>typeof x===\'number\'&&Number.isFinite(x), fmt=x=>number(x)?x.toFixed(5):\'—\';\nfunction plot(id,rows,keys,log=false,pointsOnly=false){const svg=el(id);svg.replaceChildren();function add(tag,attrs,text){let n=document.createElementNS(\'http://www.w3.org/2000/svg\',tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text)n.textContent=text;svg.appendChild(n);return n}const values=rows.flatMap(r=>keys.map(k=>r[k])).filter(v=>number(v)&&(!log||v>0));if(!values.length){add(\'text\',{x:40,y:130,fill:\'#a2adc0\'},id===\'flight\'?\'Waiting for a completed flight evaluation\':\'No completed measurements yet\');return}const trans=v=>log?Math.log10(v):v;let lo=Math.min(...values.map(trans)),hi=Math.max(...values.map(trans));if(log){lo=Math.floor(lo);hi=Math.ceil(hi)}else{lo=Math.min(0,lo);hi=Math.max(100,hi)}if(hi===lo)hi=lo+1;const maxEpoch=Math.max(5,...rows.map(r=>r.epoch)),X=e=>75+e*870/maxEpoch,Y=v=>235-(trans(v)-lo)/(hi-lo)*195;for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4,y=235-195*i/4;add(\'line\',{x1:75,x2:945,y1:y,y2:y,stroke:\'#303642\'});add(\'text\',{x:0,y:y+4,fill:\'#a2adc0\',\'font-size\':13},log?(10**v).toExponential(1):v.toFixed(0))}for(let e=0;e<=maxEpoch;e+=Math.max(1,Math.ceil(maxEpoch/10)))add(\'text\',{x:X(e),y:265,fill:\'#a2adc0\'},String(e));keys.forEach((key,index)=>{let path=\'\',pen=false,color=[\'#65aaff\',\'#ff9b4a\',\'#c69aff\'][index];for(const row of rows){const v=row[key];if(!number(v)||(log&&v<=0)){pen=false;continue}const x=X(row.epoch),y=Y(v);path+=(pen?\' L\':\' M\')+x+\',\'+y;pen=true;const dot=add(\'circle\',{cx:x,cy:y,r:pointsOnly?5:3,fill:color});let title=document.createElementNS(\'http://www.w3.org/2000/svg\',\'title\');title.textContent=(row.label||\'Epoch \'+row.epoch)+\': \'+fmt(v);dot.appendChild(title)}if(!pointsOnly)add(\'path\',{d:path,fill:\'none\',stroke:color,\'stroke-width\':2})})}\nfunction checkpoint(value,fallback){return value&&(typeof value!==\'object\'||Object.keys(value).length)?(typeof value===\'string\'?value:JSON.stringify(value)):fallback}\nasync function refresh(){try{const response=await fetch(\'/api/status\',{cache:\'no-store\'});if(!response.ok)throw Error(response.status);const data=await response.json(),s=data.status;el(\'status\').textContent=(s.run_id?s.run_id+\' · \':\'\')+(s.stage||s.phase||\'Starting\')+\' · epoch \'+(s.epoch??s.last_complete_epoch??0)+\' / \'+(s.epoch_target||s.epochs||50)+\' · \'+(s.device||\'device pending\')+(s.reason||s.error?\' · \'+(s.reason||s.error):\'\')+(data.age_seconds===null?\'\':\' · updated \'+Math.round(data.age_seconds)+\' seconds ago\');el(\'progress\').max=s.episodes_total||1;el(\'progress\').value=s.episodes_done||0;el(\'steps\').textContent=data.progress||\'\';el(\'best\').textContent=checkpoint(data.selected_best_flight,\'Not selected yet\');el(\'latest\').textContent=checkpoint(data.latest,\'Not saved yet\');el(\'bestval\').textContent=checkpoint(data.best_validation,\'Not selected yet\');plot(\'loss\',data.epochs,[\'train\',\'validation\'],true);plot(\'critical\',data.epochs,[\'ordinary\',\'recovery\',\'goal_capture\'],true);plot(\'flight\',data.evaluations.filter(r=>r.complete),[\'score\',\'parent_score\'],false,true);el(\'evaluations\').replaceChildren();for(const r of data.evaluations){let tr=document.createElement(\'tr\');for(const value of[r.label||\'Epoch \'+r.epoch,r.complete?(r.valid?\'Complete\':\'Invalid\'):\'Pending\',fmt(r.score??r.parent_score),...[\'success\',\'collision\',\'exit\',\'timeout\'].map(k=>r.counts[k])]){let td=document.createElement(\'td\');td.textContent=value;tr.appendChild(td)}el(\'evaluations\').appendChild(tr)}}catch(error){el(\'status\').textContent=\'Dashboard connection unavailable; retrying…\'}}refresh();setInterval(refresh,3000);\n</script></html>'


def validate_host(host):
    address=ipaddress.ip_address(host)
    if not(address.is_loopback or address in ipaddress.ip_network('100.64.0.0/10')):
        raise ValueError('Private binding required')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-root','--root',dest='root',type=Path,required=True)
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args();validate_host(args.host)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/': body=HTML.encode();kind='text/html; charset=utf-8'
            elif self.path=='/api/status': body=json.dumps(snapshot(args.root),allow_nan=False).encode();kind='application/json'
            else: self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.end_headers();self.wfile.write(body)
        def log_message(self,*args): pass
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()

if __name__=='__main__': main()
