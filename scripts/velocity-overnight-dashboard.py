"""Read-only private view of the bounded overnight velocity campaign."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import time

HTML='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone overnight learning</title><style>
body{background:#11151b;color:#edf3f8;font:16px system-ui;margin:4vw;max-width:1240px}p,small{color:#b0bfce;line-height:1.5}section{padding:22px;background:#1c2530;border-radius:12px;margin:22px 0}h1{font-weight:600}h2{font-size:20px}svg{width:100%;height:260px}svg text{font:12px system-ui;fill:#bac8d5}td,th{padding:10px;border-bottom:1px solid #374552;text-align:left}table{width:100%;border-collapse:collapse}.table{overflow:auto}#phase{font-size:23px;color:#90c5ff}.legend{display:flex;gap:20px}.blue{color:#65b5ff}.orange{color:#ffad65}</style>
<h1>Drone overnight learning</h1><p>LeViT + GRU512 · velocity guidance · simulator only · ten-hour maximum</p>
<section><div id="phase">Connecting…</div><p id="progress"></p><p id="budget"></p><p id="best"></p></section>
<section><h2>Navigation and Recovery Index</h2><div id="score"></div><p>Higher is better: 70% navigation and 30% recovery, with full credit for reaching the goal and only small credit for an exit or timeout; invalid trials withhold the score.</p></section>
<section><h2>Flights reaching their destination</h2><div class="legend"><span class="blue">Navigation</span><span class="orange">Recovery</span></div><div id="success"></div><p>This shows the percentage of completed, collision-free flights on repeatedly checked development layouts; it is not an untouched final test.</p></section>
<section><h2>Expert-command error</h2><div class="legend"><span class="blue">Training</span><span class="orange">Validation</span></div><div id="loss"></div><p>Lower means closer agreement with expert movement commands, shown on a logarithmic scale. Stages change the training data; flight success decides which checkpoint we keep.</p></section>
<section><h2>Evaluated checkpoints</h2><div class="table"><table><thead><tr><th>Checkpoint</th><th>Index</th><th>Goals: nav / recovery</th><th>Crashes: nav / recovery</th><th>Exits: nav / recovery</th><th>Timeouts: nav / recovery</th><th>Invalid</th></tr></thead><tbody id="rows"></tbody></table></div><p id="decision"></p></section>
<script>
const $=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';function elem(t,a={},text){let n=document.createElementNS(NS,t);for(let[k,v]of Object.entries(a))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n}
function plot(id,rows,keys,log=false){let box=$(id);box.replaceChildren();let vals=rows.flatMap(r=>keys.map(k=>r[k])).filter(x=>Number.isFinite(x)&&(!log||x>0));if(!vals.length){box.textContent='Waiting for completed measurements';return}let lo=log?Math.floor(Math.log10(Math.min(...vals))):0,hi=log?Math.ceil(Math.log10(Math.max(...vals))):100;if(hi<=lo)hi=lo+1;let X=i=>65+i*950/Math.max(1,rows.length-1),Y=v=>220-190*((log?Math.log10(v):v)-lo)/(hi-lo),s=elem('svg',{viewBox:'0 0 1050 260'});for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4,y=220-i*190/4;s.append(elem('line',{x1:65,x2:1015,y1:y,y2:y,stroke:'#374552'}));s.append(elem('text',{x:3,y:y+4},log?(10**v).toExponential(1):v.toFixed(0)))}keys.forEach((key,j)=>{let path='',pen=false,color=j?'#ffad65':'#65b5ff';rows.forEach((r,i)=>{let v=r[key];if(!Number.isFinite(v)||(log&&v<=0)){pen=false;return}let x=X(i),y=Y(v);path+=(pen?' L':' M')+x+','+y;pen=true;let c=elem('circle',{cx:x,cy:y,r:4,fill:color});c.append(elem('title',{},r.label+': '+v.toPrecision(4)));s.append(c)});s.append(elem('path',{d:path,fill:'none',stroke:color,'stroke-width':2}))});rows.forEach((r,i)=>{if(i%Math.max(1,Math.ceil(rows.length/8))===0)s.append(elem('text',{x:X(i),y:248},i+1))});box.append(s)}
async function refresh(){try{let d=await(await fetch('/api/status',{cache:'no-store'})).json();$('phase').textContent=d.phase;$('progress').textContent=d.progress;$('budget').textContent=d.budget;$('best').textContent=d.best;plot('score',d.evaluations,['score']);plot('success',d.evaluations,['nav_percent','recovery_percent']);plot('loss',d.loss,['train','validation'],true);$('rows').replaceChildren();for(let r of d.evaluations){let tr=document.createElement('tr');for(let v of [r.label,r.score===null?'Unavailable':r.score.toFixed(1),r.goals,r.crashes,r.exits,r.timeouts,r.invalid]){let td=document.createElement('td');td.textContent=v;tr.append(td)}$('rows').append(tr)}$('decision').textContent=d.decision}catch(e){$('phase').textContent='Connection unavailable; retrying'}}refresh();setInterval(refresh,3000);
</script>'''

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def snapshot(root):
    d=read(root/'campaign.json');stage=d.get('active_stage')
    s=read(root/'stages'/stage/'status.json') if stage in ('continuation','corrective','expanded') else {}
    progress=''
    if s:progress=f"{stage}: {s.get('stage','preparing')} · epoch {s.get('epoch',0)} / {s.get('epochs',0)} · {s.get('episodes_done',0)} / {s.get('episodes_total',0)} demonstrations"
    elif 'collect' in d.get('phase',''):
        manifests=list((root/'dataset').glob('*/manifest.json'))+list(root.glob('*-data/manifest.json'))
        progress=' | '.join(p.parent.name+': '+str(len(read(p).get('episodes',[])))+' collected' for p in manifests)
    rows=[]
    for r in d.get('evaluations',[]):
        n,e=r['navigation'],r['recovery']
        rows.append(dict(label=r['label'],score=r['score'],nav_percent=100*n['success']/8,recovery_percent=100*e['success']/24,
            goals=f"{n['success']}/8 / {e['success']}/24",crashes=f"{n['collision']} / {e['collision']}",
            exits=f"{n['exit']} / {e['exit']}",timeouts=f"{n['timeout']} / {e['timeout']}",invalid=r['invalid']))
    loss=[]
    for name in ('continuation','corrective','expanded'):
        for p in sorted((root/'stages'/name).glob('epoch-*.json')):
            r=read(p);metrics=r.get('metrics',{})
            if metrics:loss.append(dict(label=name+' epoch '+str(r['epoch']),train=metrics['train']['mse'],validation=metrics['validation']['mse']))
    best=d.get('best') or {}
    remaining=max(0,d.get('deadline_unix',time.time())-time.time())/3600
    phase=d.get('phase','preparing')
    budget=f"Maximum time remaining: {remaining:.1f} hours · {len(loss)} completed training epochs"
    if phase in ('complete-review-required','stopped-review-required'):budget=f"Run ended · {len(loss)} completed training epochs"
    decision=d.get('decisions',[])
    return dict(phase=phase,progress=progress,budget=budget,
        best=('Selected checkpoint: '+best['label']+f" · {best['navigation']['success']}/8 navigation goals · {best['recovery']['success']}/24 recovery goals") if best else 'Baseline evaluation in progress',
        evaluations=rows,loss=loss,decision=decision[-1]['reason'] if decision else '',now=time.time())

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    ip=ipaddress.ip_address(a.host)
    if not(ip.is_loopback or ip in ipaddress.ip_network('100.64.0.0/10')):raise ValueError('Private binding required')
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':body=HTML.encode();kind='text/html; charset=utf-8'
            elif self.path=='/api/status':body=json.dumps(snapshot(a.root),allow_nan=False).encode();kind='application/json'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*a):pass
    ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()

if __name__=='__main__':main()
