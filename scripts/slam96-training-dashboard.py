"""Read-only current map96 training; private binding and local assets only."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
    """Only publish checkpoint identifiers, never arbitrary filesystem paths."""
    if isinstance(record,str): return Path(record).name
    if not isinstance(record,dict): return None
    return {k:Path(str(record[k])).name if k in ('checkpoint','path') else record[k]
            for k in ('epoch','checkpoint','path','sha256','checkpoint_sha256','score','composite_percent') if k in record}


def snapshot(root):
    status=read(root/'status.json')
    public={k:status[k] for k in ('stage','phase','epoch','epochs','epoch_target','device','split',
        'episodes_done','episodes_total','elapsed','reason','error','mse','run_id','last_complete_epoch',
        'cumulative_wall_seconds','frames','samples_per_second') if k in status}
    epochs=[]
    for path in root.glob('epoch*.json'):
        row=read(path);metrics=row.get('metrics',{})
        if not isinstance(row.get('epoch'),int) or not isinstance(metrics,dict): continue
        output={'epoch':row['epoch']}
        for split in ('train','validation'):
            values=metrics.get(split,{})
            if not isinstance(values,dict): values={}
            output[split]=finite(values.get('unweighted_mse',values.get('mse')))
            output[split+'_critical']=finite(values.get('critical_mse'))
        epochs.append(output)
    epochs.sort(key=lambda row:row['epoch'])
    evaluations=[]
    for path in root.glob('evaluation*.json'):
        # The trainer also writes a derived *.summary.json sidecar. Only the
        # canonical raw receipt is authoritative for measured plot points.
        if path.name.endswith('.summary.json'): continue
        row=read(path)
        if not isinstance(row.get('epoch'),int): continue
        summary=row.get('summary',{})
        if not isinstance(summary,dict): summary={}
        groups=[row.get(name,{}) for name in ('navigation','recovery')]
        counts={key:sum(int(group.get(key,0)) for group in groups if isinstance(group,dict))
                for key in ('success','collision','exit','timeout')}
        measured_counts=summary.get('counts',row.get('counts'))
        if isinstance(measured_counts,dict): counts={key:measured_counts.get(key,0) for key in counts}
        complete=row.get('complete',summary.get('complete',row.get('status') in ('complete','completed')))
        # Legacy-shaped evaluation receipts with both counted suites are complete.
        if 'complete' not in row and 'status' not in row and 'complete' not in summary:
            complete=all(isinstance(group,dict) and 'success' in group for group in groups)
        score=finite(summary.get('composite_percent',row.get('score',row.get('composite_score')))) if complete and summary.get('valid',True) else None
        evaluations.append({'epoch':row['epoch'],'complete':bool(complete),
            'score':score,'valid':bool(summary.get('valid',True)),'counts':counts,'checkpoint':identity(row.get('checkpoint')),'checkpoint_sha256':row.get('checkpoint_sha256')})
    evaluations.sort(key=lambda row:row['epoch'])
    selected=read(root/'best-flight.json')
    latest=read(root/'latest.json')
    age=max(0,time.time()-(root/'status.json').stat().st_mtime) if (root/'status.json').exists() else None
    return {'status':public,'epochs':epochs,'evaluations':evaluations,
        'selected_best_flight':identity(selected),'latest':identity(latest) or identity(status.get('latest_checkpoint')),
        'age_seconds':age}


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone · map96 training</title>
<style>body{font:16px system-ui;background:#111318;color:#edf0f5;margin:4vw;max-width:1250px}h1,h2{font-weight:600}.muted{color:#a2adc0}svg{width:100%;height:280px}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:10px;border-bottom:1px solid #303642}.blue{color:#65aaff}.orange{color:#ff9b4a}progress{width:100%;accent-color:#65aaff}code{overflow-wrap:anywhere}</style>
<h1>Drone / map96 training</h1><p class="muted">Current run only · 96×96 remembered map · 25 cm cells · 24 m across · simulator only</p>
<p id="status">Connecting…</p><progress id="progress" max="1" value="0"></progress><p id="steps"></p>
<p>Selected best flight checkpoint: <code id="best">Not selected yet</code></p><p>Latest training checkpoint: <code id="latest">Not saved yet</code></p>
<h2>Expert-command error · logarithmic scale</h2><p class="muted">Unweighted mean squared command error compares <span class="blue">training</span> and <span class="orange">validation</span> demonstrations; lower is better.</p><svg id="loss" viewBox="0 0 1000 280" role="img" aria-label="Training and validation unweighted command error"></svg>
<h2>Turn and recovery command error · logarithmic scale</h2><p class="muted">Critical-frame command error measures turning and recovery examples separately, when the trainer supplies this metric; lower is better.</p><svg id="critical" viewBox="0 0 1000 280" role="img" aria-label="Critical training and validation command error"></svg>
<h2>Measured flight score</h2><p class="muted">Goals earn 100 points, boundary exits 10, timeouts 5 and collisions 0; the index combines 70% navigation and 30% recovery. Scores appear only at completed evaluations every five epochs, and higher is better.</p><svg id="flight" viewBox="0 0 1000 280" role="img" aria-label="Measured flight score at evaluated epochs"></svg>
<h2>Evaluated checkpoints</h2><p class="muted">Counts are measured simulator outcomes; a pending evaluation has no completed score.</p><table><thead><tr><th>Epoch</th><th>State</th><th>Score</th><th>Goals</th><th>Collisions</th><th>Exits</th><th>Timeouts</th></tr></thead><tbody id="evaluations"></tbody></table>
<script>
const el=id=>document.getElementById(id), number=x=>typeof x==='number'&&Number.isFinite(x), fmt=x=>number(x)?x.toFixed(5):'—';
function plot(id,rows,keys,log=false,pointsOnly=false){const svg=el(id);svg.replaceChildren();function add(tag,attrs,text){let n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text)n.textContent=text;svg.appendChild(n);return n}const values=rows.flatMap(r=>keys.map(k=>r[k])).filter(v=>number(v)&&(!log||v>0));if(!values.length){add('text',{x:40,y:130,fill:'#a2adc0'},id==='flight'?'Waiting for a completed flight evaluation':'No completed measurements yet');return}const trans=v=>log?Math.log10(v):v;let lo=Math.min(...values.map(trans)),hi=Math.max(...values.map(trans));if(log){lo=Math.floor(lo);hi=Math.ceil(hi)}else{lo=Math.min(0,lo);hi=Math.max(100,hi)}if(hi===lo)hi=lo+1;const maxEpoch=Math.max(5,...rows.map(r=>r.epoch)),X=e=>75+(e-1)*870/Math.max(4,maxEpoch-1),Y=v=>235-(trans(v)-lo)/(hi-lo)*195;for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4,y=235-195*i/4;add('line',{x1:75,x2:945,y1:y,y2:y,stroke:'#303642'});add('text',{x:0,y:y+4,fill:'#a2adc0','font-size':13},log?(10**v).toExponential(1):v.toFixed(0))}for(let e=1;e<=maxEpoch;e+=Math.max(1,Math.ceil(maxEpoch/10)))add('text',{x:X(e),y:265,fill:'#a2adc0'},String(e));keys.forEach((key,index)=>{let path='',pen=false,color=index?'#ff9b4a':'#65aaff';for(const row of rows){const v=row[key];if(!number(v)||(log&&v<=0)){pen=false;continue}const x=X(row.epoch),y=Y(v);path+=(pen?' L':' M')+x+','+y;pen=true;const dot=add('circle',{cx:x,cy:y,r:pointsOnly?5:3,fill:color});let title=document.createElementNS('http://www.w3.org/2000/svg','title');title.textContent='Epoch '+row.epoch+': '+fmt(v);dot.appendChild(title)}if(!pointsOnly)add('path',{d:path,fill:'none',stroke:color,'stroke-width':2})})}
function checkpoint(value,fallback){return value&&(typeof value!=='object'||Object.keys(value).length)?(typeof value==='string'?value:JSON.stringify(value)):fallback}
async function refresh(){try{const response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw Error(response.status);const data=await response.json(),s=data.status;el('status').textContent=(s.run_id?s.run_id+' · ':'')+(s.stage||s.phase||'Starting')+' · epoch '+(s.epoch??s.last_complete_epoch??0)+' / '+(s.epoch_target||s.epochs||50)+' · '+(s.device||'device pending')+(s.reason||s.error?' · '+(s.reason||s.error):'')+(data.age_seconds===null?'':' · updated '+Math.round(data.age_seconds)+' seconds ago');el('progress').max=s.episodes_total||1;el('progress').value=s.episodes_done||0;el('steps').textContent=s.episodes_total?(s.split||'Current phase')+': '+(s.episodes_done||0)+' / '+s.episodes_total+' flights':'';el('best').textContent=checkpoint(data.selected_best_flight,'Not selected yet');el('latest').textContent=checkpoint(data.latest,'Not saved yet');plot('loss',data.epochs,['train','validation'],true);plot('critical',data.epochs,['train_critical','validation_critical'],true);plot('flight',data.evaluations.filter(r=>r.complete),['score'],false,true);el('evaluations').replaceChildren();for(const r of data.evaluations){let tr=document.createElement('tr');for(const value of[r.epoch,r.complete?(r.valid?'Complete':'Invalid'):'Pending',fmt(r.score),...['success','collision','exit','timeout'].map(k=>r.counts[k])]){let td=document.createElement('td');td.textContent=value;tr.appendChild(td)}el('evaluations').appendChild(tr)}}catch(error){el('status').textContent='Dashboard connection unavailable; retrying…'}}refresh();setInterval(refresh,3000);
</script></html>'''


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
