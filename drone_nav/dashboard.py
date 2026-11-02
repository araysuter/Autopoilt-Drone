"""Read-only run dashboard. Serve on loopback or an explicit Tailscale address."""
from __future__ import annotations

import argparse
import ipaddress
import json
import math
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

MAX_BYTES = 2_000_000
METRIC_KEYS = ('epoch', 'train_mse', 'eval_mse', 'best_eval_mse', 'epoch_seconds',
               'samples_per_second', 'cumulative_wall_seconds')
TERMINAL = {'complete', 'failed', 'interrupted', 'timed_out'}


def safe_file(root: Path, relative: str) -> Path:
    """Accept only regular files resolving inside the configured run root."""
    root = root.resolve(strict=True)
    candidate = root / relative
    if Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('Invalid relative path')
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError('File outside run root')
    return resolved


def read_record(root: Path, relative: str, lines=False):
    try:
        path = safe_file(root, relative)
        with path.open('rb') as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            if not lines:
                return None
            # Read the most recent complete metric lines, with a fixed memory bound.
            with path.open('rb') as stream:
                stream.seek(max(0, path.stat().st_size - MAX_BYTES))
                stream.readline()
                data = stream.read(MAX_BYTES)
        text = data.decode('utf-8')
        if lines:
            result = []
            for line in text.splitlines():
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        result.append(value)
                except ValueError:
                    pass  # A writer may currently be appending its last line.
            return result[-1000:]
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def numbers(record, keys):
    result = {}
    for key in keys:
        value = record.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        try:
            if math.isfinite(value):
                result[key] = value
        except OverflowError:
            pass  # Oversized JSON integers cannot be represented by the chart.
    return result


def snapshot(root: Path, now=None):
    root = root.resolve(strict=True)
    now = time.time() if now is None else now
    runs = []
    # Training runs may be the root, its children, or experiment stage children.
    candidates = [root]
    for child in sorted(root.iterdir()):
        if child.is_dir() and not child.is_symlink():
            candidates.append(child)
            candidates.extend(p for p in sorted(child.iterdir()) if p.is_dir() and not p.is_symlink())
        if len(candidates) >= 500:
            break
    for directory in candidates[:500]:
        relative = directory.relative_to(root)
        def read(name, lines=False):
            return read_record(root, str(relative / name), lines)
        heartbeat, experiment = read('heartbeat.json') or {}, read('experiment.json') or {}
        metrics = read('metrics.jsonl', True) or []
        evaluations = {}
        for name in ('evaluation.json', 'warm-development.json', 'final-development.json'):
            result = read(name) or {}
            summary = result.get('summary')
            if isinstance(summary, dict):
                evaluations[name.removesuffix('.json')] = {
                    mode: numbers(values, ('success', 'collision', 'out_of_bounds', 'distance',
                                          'altitude_violation_steps', 'simulation_time'))
                    for mode, values in summary.items() if mode in ('normal', 'blank', 'shuffle', 'teacher')
                    and isinstance(values, dict)}
        if not (heartbeat or experiment or metrics or evaluations):
            continue
        ages = []
        for name in ('heartbeat.json', 'experiment.json', 'metrics.jsonl', 'evaluation.json'):
            try:
                ages.append(max(0, now - safe_file(root, str(relative / name)).stat().st_mtime))
            except (OSError, ValueError):
                pass
        status = experiment.get('status')
        status = status if isinstance(status, str) and status in TERMINAL else 'activity recorded; process unverified'
        phases = experiment.get('phases', [])
        runs.append({'name': str(relative) if str(relative) != '.' else root.name,
                     'status': status, 'updated_seconds_ago': min(ages) if ages else None,
                     'heartbeat': numbers(heartbeat, ('epoch', 'batch_offset', 'best_eval_mse', 'cumulative_wall_seconds')),
                     'metrics': [numbers(item, METRIC_KEYS) for item in metrics],
                     'phases': [{'name': p.get('name') if isinstance(p.get('name'), str) and p.get('name') in
                                 ('initial', 'warm', 'corrections', 'merge', 'final', 'evaluation',
                                  'warm-development', 'final-development') else 'stage',
                                 'status': p.get('status') if isinstance(p.get('status'), str) and p.get('status') in TERMINAL | {'running'} else 'unknown'}
                                for p in phases[-30:] if isinstance(p, dict)] if isinstance(phases, list) else [],
                     'evaluations': evaluations})
    return {'runs': runs, 'process_status': 'Not inspected. Recent files do not prove a process is running.'}


HTML = r'''<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Drone training</title><style>
body{background:#10151d;color:#e9eef5;font:16px system-ui;margin:32px auto;padding:0 20px;max-width:1100px}h1{font-size:30px}small,.muted{color:#9aaabd}section{background:#19222e;border:1px solid #2c3a4a;border-radius:14px;padding:22px;margin:20px 0}h2{margin:0 0 8px}canvas{width:100%;height:180px;margin-top:16px}.cards{display:flex;gap:24px;flex-wrap:wrap}.card{padding:12px 0}strong{display:block;font-size:24px;color:#78dfc5}pre{white-space:pre-wrap;color:#b4c4d7}#error{color:#ffadad}
</style><h1>Drone training <small>Mac Studio</small></h1><p class="muted">Read-only · refreshes every 10 seconds · simulator scores do not certify real-world flight.</p><p id="error"></p><main id="runs"></main>
<script>
const el=(tag,text,parent)=>{let n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(parent)parent.append(n);return n};
const fmt=v=>typeof v==='number'?Number(v.toPrecision(5)).toString():'—';
async function refresh(){try{let response=await fetch('/api/runs',{cache:'no-store'});if(!response.ok)throw Error('Dashboard unavailable');let data=await response.json();let main=document.getElementById('runs');main.replaceChildren();el('p',data.process_status,main);if(!data.runs.length)el('p','No run records found in the configured directory.',main);
for(let run of data.runs){let box=el('section',undefined,main);el('h2',run.name,box);el('p',run.status+' · last file update '+fmt(run.updated_seconds_ago)+'s ago',box);let last=run.metrics.at(-1)||run.heartbeat;let cards=el('div',undefined,box);cards.className='cards';for(let [label,key] of [['Epoch','epoch'],['Train MSE','train_mse'],['Eval MSE','eval_mse'],['Best eval MSE','best_eval_mse']]){let c=el('div',label,cards);c.className='card';el('strong',fmt(last[key]),c)}
if(run.metrics.length){el('small','Loss by epoch · teal: train · blue: evaluation',box);let canvas=el('canvas',undefined,box);canvas.width=1000;canvas.height=180;let ctx=canvas.getContext('2d');let values=run.metrics.flatMap(r=>[r.train_mse,r.eval_mse]).filter(Number.isFinite);let max=Math.max(...values,1e-9), min=Math.min(...values,0);for(let [key,color] of [['train_mse','#78dfc5'],['eval_mse','#80aeff']]){ctx.strokeStyle=color;ctx.beginPath();let first=true;run.metrics.forEach((r,i)=>{if(!Number.isFinite(r[key]))return;let x=10+i*980/Math.max(1,run.metrics.length-1),y=170-(r[key]-min)/(max-min)*160;first?ctx.moveTo(x,y):ctx.lineTo(x,y);first=false});ctx.stroke()}}
if(run.phases.length)el('p',run.phases.map(p=>p.name+': '+p.status).join(' → '),box);for(let [name,summary] of Object.entries(run.evaluations)){el('h3',name,box);for(let [mode,scores] of Object.entries(summary))el('pre',mode+'\n'+Object.entries(scores).map(([k,v])=>k+': '+fmt(v)).join('   '),box)}}document.getElementById('error').textContent=''}catch(e){document.getElementById('error').textContent='Refresh failed; displayed data may be stale.'}}
refresh();setInterval(refresh,10000);
</script></html>'''


def handler_for(root):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path not in ('/', '/api/runs'):
                self.send_error(404)
                return
            try:
                body = HTML.encode() if path == '/' else json.dumps(snapshot(root), allow_nan=False).encode()
            except OSError:
                self.send_error(503, 'Run directory unavailable')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8' if path == '/' else 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass
    return Handler


def validate_host(value):
    """Restrict this unauthenticated read-only server to IPv4 loopback/tailnet."""
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError:
        raise argparse.ArgumentTypeError('host must be a literal IPv4 loopback or Tailscale address') from None
    if not address.is_loopback and address not in ipaddress.IPv4Network('100.64.0.0/10'):
        raise argparse.ArgumentTypeError('host must be an IPv4 loopback or Tailscale address')
    return str(address)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--host', default='127.0.0.1', type=validate_host, help='Explicit bind address; use the Studio Tailscale IP for tailnet access')
    parser.add_argument('--port', default=8765, type=int)
    args = parser.parse_args(argv)
    if not args.run_root.is_dir():
        parser.error('--run-root must be an existing directory')
    with ThreadingHTTPServer((args.host, args.port), handler_for(args.run_root.resolve())) as server:
        print(f'Drone dashboard listening on http://{args.host}:{args.port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
