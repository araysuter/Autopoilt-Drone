"""Read-only current LeViT full-model training dashboard; loopback/Tailscale only."""
import argparse
import ipaddress
import json
from pathlib import Path
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HTML = '''<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone · LeViT full-model training</title><style>
body{background:#111318;color:#eceff5;font:16px system-ui;margin:4vw;max-width:1200px}h1{font-weight:600}small,.muted{color:#9aa7bc}.cards{display:flex;gap:45px;flex-wrap:wrap;margin:35px 0}.value{font-size:30px;color:#ff9b4a}.bar{width:100%;accent-color:#65aaff}svg{width:100%;height:280px}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:12px;border-bottom:1px solid #303642}details{margin:30px 0}#status{color:#a8ceff}.purple{color:#bb9bff}</style>
<h1>Drone / LeViT training</h1><p class="muted">LeViT-256 · GRU512 · 20 Hz · Simulator-only</p><p id="status">Connecting…</p><div class="cards"><div>Completed epochs<div class="value" id="epoch">—</div></div><div>Current phase<div class="value" id="phase">—</div></div><div>Device<div class="value" id="device">—</div></div><div>Elapsed<div class="value" id="elapsed">—</div></div></div><progress class="bar" id="progress" max="1" value="0"></progress><p id="steps" class="muted"></p>
<h2>Control-command loss · log scale</h2><p class="muted">Mean squared error in normalized roll, pitch, yaw-rate and collective-throttle commands. <span style="color:#65aaff">Training</span> / <span style="color:#ff9b4a">Validation</span> · logarithmic y-axis; lower is better. Zero or negative values cannot be plotted.</p><svg id="plot" viewBox="0 0 1000 280" role="img" aria-label="Training and validation loss per epoch, logarithmic scale"></svg><p id="live"></p><table><thead><tr><th>Epoch</th><th>Training loss</th><th>Validation loss</th><th>NAS checkpoint</th></tr></thead><tbody id="rows"></tbody></table>
<details><summary>What is being trained?</summary><p>All 20.66 million parameters are trainable. Raw images feed the vision backbone, visual projection, telemetry layers, GRU512 memory and control head. Vision learning rate: 0.00001; other layers: 0.0003. Sequence chunks: 256 frames. Memory carries across each flight and resets between flights.</p><p>120 training demonstrations / 30 validation demonstrations. These errors compare commands with the expert; they are not navigation success rates. Learned-policy flight evaluation has not run for this run.</p><p>Maximum 100 epochs or eight hours. Checkpoints are copied to verified NAS storage once per completed epoch. New swap activity stops the run.</p></details>
<script>
const el=id=>document.getElementById(id),fmt=x=>Number.isFinite(x)?x.toFixed(6):'—';
function graph(rows){let svg=el('plot');svg.replaceChildren();function add(tag,a){let n=document.createElementNS('http://www.w3.org/2000/svg',tag);Object.entries(a).forEach(([k,v])=>n.setAttribute(k,v));svg.appendChild(n);return n}if(!rows.length){add('text',{x:30,y:120,fill:'#9aa7bc'}).textContent='Waiting for the first completed epoch';return}let values=rows.flatMap(r=>[r.metrics.train.mse,r.metrics.validation.mse]).filter(v=>Number.isFinite(v)&&v>0);if(!values.length){add('text',{x:30,y:120,fill:'#9aa7bc'}).textContent='No positive loss values to plot';return}let low=Math.floor(Math.log10(Math.min(...values))),high=Math.ceil(Math.log10(Math.max(...values)));if(high===low)high=low+1;let Y=v=>240-(Math.log10(v)-low)/(high-low)*200;for(let power=low;power<=high;power++){let v=10**power,y=Y(v);add('line',{x1:80,x2:960,y1:y,y2:y,stroke:'#303642'});add('text',{x:0,y:y+5,fill:'#9aa7bc','font-size':14}).textContent=v.toExponential(0)}['train','validation'].forEach((k,j)=>{let path='',pen=false;for(let r of rows){let v=r.metrics[k].mse;if(!Number.isFinite(v)||v<=0){pen=false;continue}let x=80+(r.epoch-1)*880/Math.max(4,rows.at(-1).epoch-1),y=Y(v);path+=(pen?' L':' M')+x+','+y;pen=true;add('circle',{cx:x,cy:y,r:3,fill:j?'#ff9b4a':'#65aaff'})}add('path',{d:path,fill:'none',stroke:j?'#ff9b4a':'#65aaff','stroke-width':3})});for(let i=1;i<=Math.max(5,rows.at(-1).epoch);i+=Math.max(1,Math.ceil(rows.at(-1).epoch/10)))add('text',{x:80+(i-1)*880/Math.max(4,rows.at(-1).epoch-1),y:270,fill:'#9aa7bc'}).textContent=i}
async function refresh(){try{let r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error(r.status);let d=await r.json(),s=d.status,rows=d.epochs;el('status').textContent=(s.reason?s.stage+': '+s.reason:s.stage)+' · Updated '+Math.round(d.age_seconds)+' seconds ago';el('epoch').textContent=rows.length+' / 100';el('phase').textContent=s.stage==='training'?'Epoch '+s.epoch:s.stage;el('device').textContent=s.device||'—';el('elapsed').textContent=Math.round(s.elapsed/60)+' min';el('progress').max=s.episodes_total||1;el('progress').value=s.episodes_done||0;el('steps').textContent=s.episodes_total?(s.split||s.stage)+' · '+s.episodes_done+' / '+s.episodes_total+' demonstrations':'';el('live').textContent=Number.isFinite(s.mse)?'Current '+s.stage+' loss: '+fmt(s.mse):'';el('rows').replaceChildren();for(let row of rows){let tr=document.createElement('tr');for(let value of [row.epoch,fmt(row.metrics.train.mse),fmt(row.metrics.validation.mse),row.nas_verified?'Verified':'Pending']){let td=document.createElement('td');td.textContent=value;tr.appendChild(td)}el('rows').appendChild(tr)}graph(rows)}catch(e){el('status').textContent='Dashboard connection unavailable; retrying…'}}refresh();setInterval(refresh,3000);
</script></html>'''


def read(path, default):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return default


def snapshot(root):
    status=read(root/'status.json',{'stage':'starting','elapsed':0})
    watchdog=read(root/'watchdog.json',{})
    if watchdog.get('exit_code',0)!=0 and status.get('stage') not in ('stopped','complete'):
        status={**status,'stage':'stopped','reason':watchdog.get('reason','Training process exited')}
    # Explicit allowlist: no paths, identities, source text or log contents in API.
    status={k:v for k,v in status.items() if k in ('stage','elapsed','device','epoch','epochs','split','episodes_done','episodes_total','mse')}
    epochs=[]
    for p in sorted(root.glob('epoch-*.json')):
        r=read(p,{})
        if 'metrics' in r:epochs.append({k:r[k] for k in ('epoch','metrics','nas_verified')})
    age=time.time()-(root/'status.json').stat().st_mtime if (root/'status.json').exists() else 0
    return {'status':status,'epochs':epochs,'age_seconds':max(0,age)}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765);args=p.parse_args()
    ip=ipaddress.ip_address(args.host)
    if not (ip.is_loopback or ip in ipaddress.ip_network('100.64.0.0/10')):raise ValueError('Private binding required')
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':body=HTML.encode();kind='text/html; charset=utf-8'
            elif self.path=='/api/status':body=json.dumps(snapshot(args.run_root),allow_nan=False).encode();kind='application/json'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()

if __name__=='__main__':main()
