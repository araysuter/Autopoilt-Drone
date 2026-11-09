"""Read-only private sweep progress; never exposes paths or logs."""
import argparse
import ipaddress
import json
import math
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARMS = ('control', 'vision_lr', 'recovery_data', 'throttle_loss')
HTML = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone experiment sweep</title><style>
:root{color-scheme:dark}body{background:#111318;color:#edf0f5;font:16px system-ui;margin:4vw;max-width:1400px}h1{font-weight:600}p{color:#a7b7ca;line-height:1.5}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:12px;text-align:left;border-bottom:1px solid #303642}.wrap{overflow-x:auto}.panel{background:#191d25;border:1px solid #303642;border-radius:12px;padding:20px;margin:24px 0}.panel h2{font-size:20px;margin:0 0 16px}.panel p{margin-bottom:0}.chart{width:100%;display:block}.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;margin:16px 0}.swatch{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:7px}.hint{font-size:14px}.empty{color:#a7b7ca}#phase{font-size:22px}svg text{font-family:system-ui;font-size:12px;fill:#a7b7ca}@media(max-width:600px){body{margin:18px}.panel{padding:12px}td,th{padding:10px}}
</style></head><body><h1>Drone experiment sweep</h1><p>LeViT · MPS · simulator only · one change per arm · same epoch-76 parent</p><h2 id="phase" aria-live="polite">Connecting…</h2><p id="progress"></p><p id="child"></p><div class="wrap"><table><thead><tr><th>Arm</th><th>Epochs / 25</th><th>Navigation</th><th>Recovery</th><th>Composite</th><th>State</th></tr></thead><tbody id="rows"></tbody></table></div>
<div id="legend" class="legend"></div>
<section class="panel"><h2>Composite score at evaluated epochs</h2><div id="composite"></div><p>Higher is better: this combines navigation and recovery only after all required simulator flights finish and the checkpoint qualifies.</p></section>
<section class="panel"><h2>Navigation and recovery</h2><div id="flights"></div><p>Higher is better: solid lines show navigation scores and dashed lines show recovery scores, with 100 points for success, 10 for leaving bounds, 5 for timeout, and 0 for collision.</p></section>
<section class="panel"><h2>Training and validation loss</h2><div id="loss"></div><p>Lower means closer agreement with expert commands: solid lines show training error and dashed lines show error on separate validation demonstrations.</p></section>
<p class="hint">Dots mark saved results. Flight graphs show evaluated checkpoints only; lines connect those checkpoints without inventing intermediate scores. Training error alone does not establish navigation improvement. Hover or tap a dot for its exact value.</p>
<script>
const names={control:'Control',vision_lr:'Higher vision LR',recovery_data:'Recovery data',throttle_loss:'Throttle loss'};
const colors={control:'#66b6ff',vision_lr:'#d9a0ff',recovery_data:'#5ad6b1',throttle_loss:'#ffad66'};
const byId=id=>document.getElementById(id);
const fmt=x=>Number.isFinite(x)?x.toFixed(2):'N/A';
const percent=x=>Number.isFinite(x)?fmt(x)+'/100':'N/A';
for(const [key,name] of Object.entries(names)){const item=document.createElement('span');const dot=document.createElement('span');dot.className='swatch';dot.style.background=colors[key];item.append(dot,document.createTextNode(name));byId('legend').append(item)}
function svgNode(tag,attrs={},text){const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;return n}
function graph(id,series,score){
 const host=byId(id);host.replaceChildren();const points=series.flatMap(s=>s.points).filter(p=>Number.isFinite(p.y));
 if(!points.length){const p=document.createElement('p');p.className='empty';p.textContent=score?'No complete, qualified flight evaluation yet.':'Waiting for the first completed training epoch.';host.append(p);return}
 const W=940,H=280,L=64,R=20,T=14,B=46,maxX=Math.max(25,...points.map(p=>p.x));
 const maxY=score?100:Math.max(1e-8,...points.map(p=>p.y))*1.12;
 const x=v=>L+v/maxX*(W-L-R),y=v=>H-B-v/maxY*(H-T-B);
 const svg=svgNode('svg',{viewBox:`0 0 ${W} ${H}`,class:'chart',role:'img','aria-label':score?'Simulator score by evaluated epoch':'Expert imitation loss by training epoch'});
 for(let tick=0;tick<=4;tick++){const value=maxY*tick/4,py=y(value);svg.append(svgNode('line',{x1:L,y1:py,x2:W-R,y2:py,stroke:'#303642'}));svg.append(svgNode('text',{x:L-9,y:py+4,'text-anchor':'end'},score?Math.round(value):value.toPrecision(3)))}
 for(let tick=0;tick<=maxX;tick+=5)svg.append(svgNode('text',{x:x(tick),y:H-B+22,'text-anchor':'middle'},tick));
 svg.append(svgNode('text',{x:(W+L-R)/2,y:H-4,'text-anchor':'middle'},'Epochs trained after the common parent'));
 for(const s of series){const valid=s.points.filter(p=>Number.isFinite(p.y));if(!valid.length)continue;
 const line=svgNode('polyline',{points:valid.map(p=>`${x(p.x)},${y(p.y)}`).join(' '),fill:'none',stroke:colors[s.arm],'stroke-width':2,'stroke-dasharray':s.dashed?'7 5':'none'});svg.append(line);
 for(const p of valid){const dot=svgNode('circle',{cx:x(p.x),cy:y(p.y),r:s.dashed?3.5:4.5,fill:s.dashed?'#191d25':colors[s.arm],stroke:colors[s.arm],'stroke-width':2,tabindex:0});dot.append(svgNode('title',{},`${names[s.arm]} · ${s.label} · epoch ${p.x}: ${score?percent(p.y):p.y.toPrecision(6)}`));svg.append(dot)}}host.append(svg)
}
function render(d){
 byId('phase').textContent=d.phase+' · '+(names[d.active_arm]||d.active_arm||'');
 byId('progress').textContent='Elapsed '+Math.round(d.elapsed/60)+' min · remaining '+Math.max(0,Math.round(d.remaining/60))+' min · coordinator updated '+Math.round(d.age)+'s ago · '+new Date(d.observed_at*1000).toLocaleTimeString();
 byId('rows').replaceChildren();for(const a of d.arms){const row=document.createElement('tr');for(const v of [names[a.name],a.epoch,percent(a.navigation),percent(a.recovery),percent(a.composite),a.state]){const cell=document.createElement('td');cell.textContent=String(v);row.append(cell)}byId('rows').append(row)}
 byId('child').textContent=(d.child||'')+(d.child_age===null?'':' · training status updated '+Math.round(d.child_age)+'s ago');
 graph('composite',d.arms.map(a=>({arm:a.name,label:'Composite',points:a.scores.map(p=>({x:p.epoch,y:p.composite}))})),true);
 graph('flights',d.arms.flatMap(a=>[{arm:a.name,label:'Navigation',points:a.scores.map(p=>({x:p.epoch,y:p.navigation}))},{arm:a.name,label:'Recovery',dashed:true,points:a.scores.map(p=>({x:p.epoch,y:p.recovery}))}]),true);
 graph('loss',d.arms.flatMap(a=>[{arm:a.name,label:'Training MSE',points:a.loss.map(p=>({x:p.epoch,y:p.train}))},{arm:a.name,label:'Validation MSE',dashed:true,points:a.loss.map(p=>({x:p.epoch,y:p.validation}))}]),false)
}
async function update(){try{const response=await fetch('/api/status',{cache:'no-store'});if(!response.ok)throw Error(response.status);render(await response.json())}catch(e){byId('phase').textContent='Connection unavailable; retrying'}}update();setInterval(update,3000);
</script></body></html>'''


def read(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def epoch_number(value):
    value = number(value)
    return int(value) if value is not None and value >= 0 and int(value) == value else None


def score_record(value, qualified=False):
    """Only completed and qualified registered evaluations may become graph dots."""
    if value.get('complete') is not True:
        return None
    epoch = epoch_number(value.get('epoch'))
    scores = {key: number(value.get(key)) for key in ('navigation', 'recovery', 'composite')}
    if epoch is None or any(v is not None and not 0 <= v <= 100 for v in scores.values()):
        return None
    if not qualified:
        scores['recovery'] = None
        scores['composite'] = None
    if scores['navigation'] is None or scores['recovery'] is None:
        scores['composite'] = None
    if all(v is None for v in scores.values()):
        return None
    return dict(epoch=epoch, **scores)


def snapshot(root):
    state = read(root / 'sweep.json')
    arms = []
    for name in ARMS:
        directory = root / name
        loss = []
        for path in sorted(directory.glob('epoch-*.json')):
            record = read(path)
            epoch = epoch_number(record.get('epoch'))
            if epoch is None:
                continue
            metrics = record.get('metrics', {})
            loss.append(dict(epoch=epoch, train=number(metrics.get('train', {}).get('mse')),
                             validation=number(metrics.get('validation', {}).get('mse'))))
        score_paths = list((root / 'evaluations').glob(name + '-epoch*.json')) + [directory / 'latest_scores.json']
        scores = {}
        for path in score_paths:
            raw = read(path)
            if path.parent.name == 'evaluations':
                raw = dict(epoch=raw.get('checkpoint_epoch'), complete=raw.get('complete'),
                           navigation=raw.get('navigation_score'), recovery=raw.get('recovery_score'),
                           composite=raw.get('composite_score'))
            record = score_record(raw, qualified=state.get('recovery_qualified') is True)
            if record:
                scores[record['epoch']] = record
        history = [scores[k] for k in sorted(scores)]
        latest = history[-1] if history else {}
        arms.append(dict(name=name, epoch=max([r['epoch'] for r in loss], default=0),
                         **{k: latest.get(k) for k in ('navigation', 'recovery', 'composite')},
                         state=state.get('arms', {}).get(name, 'queued'), scores=history, loss=loss))
    active = state.get('active_arm')
    child_path = root / active / 'status.json' if active in ARMS else None
    child = read(child_path) if child_path else {}
    child_text = ' · '.join(str(child[k]) for k in ('stage', 'epoch', 'episodes_done', 'episodes_total', 'mse')
                            if k in child and (isinstance(child[k], (int, float)) or child[k] in ('train', 'validation', 'training', 'complete', 'stopped')))
    now = time.time()
    try:
        child_age = max(0, now - child_path.stat().st_mtime) if child_path else None
    except OSError:
        child_age = None
    return dict(phase=state.get('phase', 'preparing'), active_arm=active,
                elapsed=max(0, now - state.get('started', now)), remaining=max(0, state.get('deadline', now) - now),
                age=max(0, now - state.get('updated', now)), observed_at=now,
                arms=arms, child=child_text, child_age=child_age)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    ip = ipaddress.ip_address(args.host)
    if not (ip.is_loopback or ip in ipaddress.ip_network('100.64.0.0/10')):
        raise ValueError('Dashboard must bind to loopback or a private Tailscale address')
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/':
                body = HTML.encode(); mime = 'text/html; charset=utf-8'
            elif self.path == '/api/status':
                body = json.dumps(snapshot(args.run_root), allow_nan=False).encode(); mime = 'application/json'
            else:
                self.send_error(404); return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers(); self.wfile.write(body)
        def log_message(self, *args):
            pass
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
