"""Private read-only progress for the small velocity recovery pilot."""
import argparse, json, math, time, ipaddress
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HTML='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone recovery pilot</title><style>body{background:#11151b;color:#eef2f6;font:16px system-ui;margin:4vw;max-width:1200px}p{color:#a8b9ca;line-height:1.5}section{background:#1b222d;padding:20px;border-radius:12px;margin:20px 0}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #384352}svg{width:100%;height:280px}svg text{fill:#afbdd0;font:12px system-ui}#state{font-size:22px}</style><h1>Drone recovery pilot</h1><p>Eight training layouts · LeViT + GRU512 · learned velocity and turning · conventional altitude control · simulator only</p><section><div id="state">Connecting…</div><p id="data"></p><p id="train"></p><p id="fresh"></p></section><section><h2>Training and validation loss</h2><div id="plot"></div><p>Lower means the predicted movement agrees more closely with the expert; blue is training and orange is validation, shown on a logarithmic scale.</p></section><section><h2>Actual simulated flights</h2><table><thead><tr><th>Evaluation</th><th>Goals</th><th>Collisions</th><th>Exits</th><th>Timeouts</th><th>Coverage</th></tr></thead><tbody id="results"></tbody></table><p>Goals count only completed flights without collision or boundary exit; expert flights verify the controller, while student flights measure learned navigation.</p></section><script>
const $=x=>document.getElementById(x),ns='http://www.w3.org/2000/svg';function node(t,a={},s){let n=document.createElementNS(ns,t);for(let[k,v]of Object.entries(a))n.setAttribute(k,v);if(s!==undefined)n.textContent=s;return n}
function plot(rows){$('plot').replaceChildren();let vals=rows.flatMap(r=>[r.train,r.validation]).filter(x=>Number.isFinite(x)&&x>0);if(!vals.length){$('plot').textContent='Waiting for completed epochs';return}let lo=Math.floor(Math.log10(Math.min(...vals))),hi=Math.ceil(Math.log10(Math.max(...vals)));if(lo===hi)hi++;let xmax=Math.max(5,...rows.map(r=>r.epoch)),X=x=>65+x/xmax*800,Y=y=>230-(Math.log10(y)-lo)/(hi-lo)*210,s=node('svg',{viewBox:'0 0 920 280'});for(let k=lo;k<=hi;k++){s.append(node('line',{x1:65,x2:865,y1:Y(10**k),y2:Y(10**k),stroke:'#384352'}));s.append(node('text',{x:5,y:Y(10**k)+4},'10^'+k))}for(let k=0;k<=xmax;k++)s.append(node('text',{x:X(k),y:253},k));for(let[key,color]of [['train','#66b6ff'],['validation','#ffac68']]){let points=rows.filter(r=>Number.isFinite(r[key])&&r[key]>0);s.append(node('polyline',{points:points.map(r=>X(r.epoch)+','+Y(r[key])).join(' '),fill:'none',stroke:color,'stroke-width':2}));for(let r of points)s.append(node('circle',{cx:X(r.epoch),cy:Y(r[key]),r:4,fill:color}))}s.append(node('text',{x:450,y:275},'Epoch'));$('plot').append(s)}
async function refresh(){try{let d=await(await fetch('/api/status',{cache:'no-store'})).json();$('state').textContent=d.phase;$('data').textContent=d.datasets.map(x=>x.split+': '+x.episodes+'/32 demonstrations · '+x.status).join(' | ');$('train').textContent=d.training;$('fresh').textContent='Checked '+new Date(d.now*1000).toLocaleTimeString();plot(d.loss);$('results').replaceChildren();for(let r of d.evaluations){let tr=document.createElement('tr');for(let v of [r.name,r.success,r.collision,r.exit,r.timeout,r.coverage]){let td=document.createElement('td');td.textContent=v;tr.append(td)}$('results').append(tr)}}catch(e){$('state').textContent='Connection unavailable; retrying'}}refresh();setInterval(refresh,3000)
</script>'''

def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}

def snapshot(root):
    datasets=[]
    for split in ('train','validation'):
        d=read(root/'dataset'/split/'manifest.json');datasets.append(dict(split=split,status=d.get('status','pending'),episodes=len(d.get('episodes',[]))))
    s=read(root/'pilot'/'status.json');loss=[]
    for p in sorted((root/'pilot').glob('epoch-*.json')):
        d=read(p);m=d.get('metrics',{});loss.append(dict(epoch=d.get('epoch'),train=m.get('train',{}).get('mse'),validation=m.get('validation',{}).get('mse')))
    evaluations=[]
    for p in sorted((root/'evaluations').glob('*.json')):
        d=read(p);o=d.get('outcomes',{});evaluations.append(dict(name=p.stem,success=o.get('success',0),collision=o.get('collision',0),exit=o.get('exit',0),timeout=o.get('timeout',0),coverage=str(len(d.get('flights',[])))+'/'+str(d.get('expected','?'))+(' complete' if d.get('complete') else ' partial')))
    phase=read(root/'pipeline.json').get('phase','preparing')
    text=''
    if s:
        stage={'train':'Training','validation':'Validation','preparing':'Preparing training',
               'complete':'Training complete','stopped':'Training stopped'}.get(s.get('stage'),s.get('stage','Preparing'))
        text=stage
        if 'epoch' in s:
            text+=f" · epoch {s['epoch']} / {s.get('epochs',5)}"
        if 'episodes_done' in s:
            text+=f" · {s['episodes_done']} / {s.get('episodes_total',32)} demonstrations"
    if phase=='stopped-review-required':
        text+=' · Pipeline stopped for review; no further training or evaluation will start automatically.'
    return dict(phase=phase,datasets=datasets,training=text,loss=loss,evaluations=evaluations,now=time.time())

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    ip=ipaddress.ip_address(a.host)
    if not (ip.is_loopback or ip in ipaddress.ip_network('100.64.0.0/10')):raise ValueError('Private bind required')
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':body=HTML.encode();mime='text/html; charset=utf-8'
            elif self.path=='/api/status':body=json.dumps(snapshot(a.root),allow_nan=False).encode();mime='application/json'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer((a.host,a.port),H).serve_forever()
if __name__=='__main__':main()
