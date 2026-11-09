"""Private data-preparation progress with clearly separated previous results."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import importlib.util
import ipaddress
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('slam_dashboard',Path(__file__).with_name('slam-dashboard.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)


def snapshot(root,previous):
    state=old.base.read(root/'status.json');result=old.snapshot(previous)
    parts=[]
    for split,total in (('train',96),('validation',24)):
        m=old.base.read(root/'dataset'/split/'manifest.json');rows=m.get('episodes',[])
        frames=sum(r.get('n',0) for r in rows);good=sum(r.get('eligible_for_training') is True for r in rows)
        parts.append(f'{split}: {len(rows)}/{total} flights, {good} qualified, {frames:,} examples')
    result.update(phase='96×96 dataset · '+state.get('phase','preparing'),progress=' | '.join(parts),
                  budget='Dataset preparation only; no new training has started.',
                  best='24 m remembered map · 25 cm cells · unknown areas remain unknown · 8 m sensing range unchanged.',
                  decision=state.get('error') or 'Charts below show the completed 32×32-map experiment. New dataset includes RGB, causal local maps, telemetry and expert commands.')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True);p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    ip=ipaddress.ip_address(a.host)
    if not(ip.is_loopback or ip in ipaddress.ip_network('100.64.0.0/10')):raise ValueError('Private binding required')
    html=old.HTML.replace('Drone local-map experiment','Drone · larger-map dataset preparation')
    html=html.replace('25 epochs per arm','96×96 remembered map · new dataset')
    for heading in ('Navigation and recovery index','Flights reaching their destination','Expert-command error','Evaluated checkpoints'):
        html=html.replace('<h2>'+heading+'</h2>','<h2>Previous 32×32 experiment: '+heading+'</h2>')
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/':body=html.encode();kind='text/html; charset=utf-8'
            elif self.path=='/api/status':body=json.dumps(snapshot(a.root,a.previous),allow_nan=False).encode();kind='application/json'
            else:self.send_error(404);return
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
        def log_message(self,*args):pass
    ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()


if __name__=='__main__':main()
