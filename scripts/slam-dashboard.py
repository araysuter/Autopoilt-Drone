"""Read-only Tailscale/loopback dashboard for the paired simulated-mapping pilot."""
import argparse
import importlib.util
import ipaddress
import json
from pathlib import Path
import time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
spec=importlib.util.spec_from_file_location('old_dashboard',Path(__file__).with_name('velocity-overnight-dashboard.py'))
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
HTML=base.HTML.replace('Drone overnight learning','Drone local-map experiment')
HTML=HTML.replace('LeViT + GRU512 · velocity guidance · simulator only · ten-hour maximum',
 'LeViT + map CNN + GRU512 · 25 epochs per arm · simulator only · no GPS input')
HTML=HTML.replace('<h2>Navigation and Recovery Index</h2>',
 '<h2>Navigation and recovery index</h2><div class="legend"><span class="blue">Map enabled</span><span class="orange">Map disabled</span></div>')
HTML=HTML.replace('Higher is better: 70% navigation and 30% recovery, with full credit for reaching the goal and only small credit for an exit or timeout; invalid trials withhold the score.',
 'Higher is better: 70% normal navigation and 30% lateral-drift recovery. Goals earn100, exits10, timeouts5 and collisions0. This eight-plus-eight pilot differs from the older recovery suite; scores appear only after completed flight evaluations.')
HTML=HTML.replace('<span class="blue">Navigation</span><span class="orange">Recovery</span>',
 '<span class="blue">Map enabled</span><span class="orange">Map disabled</span>')
HTML=HTML.replace('This shows the percentage of completed, collision-free flights on repeatedly checked development layouts; it is not an untouched final test.',
 'Percentage of16 flights reaching the destination without a collision. These are repeatedly checked development layouts; simulated depth and noisy odometry are not a real SLAM or hardware demonstration.')
HTML=HTML.replace('Stages change the training data; flight success decides which checkpoint we keep.',
 'Both arms see identical demonstrations and start with identical weights. This graph shows the currently selected arm; flight success is the primary comparison.')
HTML=HTML.replace("plot('score',d.evaluations,['score']);plot('success',d.evaluations,['nav_percent','recovery_percent']);",
 "plot('score',d.scores,['visible','zero']);plot('success',d.success,['visible','zero']);")
HTML=HTML.replace("},i+1)","},r.epoch??i+1)")

def snapshot(root):
 d=base.read(root/'campaign.json');mode=d.get('active_arm')
 s=base.read(root/'arms'/mode/'status.json') if mode in ('visible','zero') else {}
 phase=d.get('phase','preparing');progress=''
 if phase.startswith('collect'):
  progress=' | '.join(split+': '+str(len(base.read(root/'dataset'/split/'manifest.json').get('episodes',[])))+'/16 flights collected' for split in ('train','validation'))
 elif s:progress=f"{mode} map · {s.get('stage','preparing')} · epoch {s.get('epoch',0)}/{d.get('epoch_target',25)} · {s.get('episodes_done',0)}/{s.get('episodes_total',0)} demonstrations"
 rows=[];scores={};success={}
 for r in d.get('evaluations',[]):
  n,e=r['navigation'],r['recovery'];label=r['arm']+' epoch '+str(r['epoch'])
  rows.append(dict(label=label,score=r['score'],goals=f"{n['success']}/8 / {e['success']}/8",
   crashes=f"{n['collision']} / {e['collision']}",exits=f"{n['exit']} / {e['exit']}",timeouts=f"{n['timeout']} / {e['timeout']}",invalid=0))
  scores.setdefault(r['epoch'],dict(epoch=r['epoch'],label='Epoch '+str(r['epoch'])))[r['arm']]=r['score']
  success.setdefault(r['epoch'],dict(epoch=r['epoch'],label='Epoch '+str(r['epoch'])))[r['arm']]=100*(n['success']+e['success'])/16
 loss=[]
 if mode in ('visible','zero'):
  history=list((root/'history/arms'/mode).glob('epoch-*.json'))
  current=list((root/'arms'/mode).glob('epoch-*.json'))
  for p in sorted(history+current,key=lambda p:p.name):
   r=base.read(p);m=r.get('metrics',{})
   if m:loss.append(dict(epoch=r['epoch'],label=mode+' epoch '+str(r['epoch']),train=m['train']['mse'],validation=m['validation']['mse']))
 ended=phase in ('complete-review-required','stopped-review-required')
 return dict(phase=phase,progress=progress,budget='Run ended' if ended else f"Maximum time remaining: {max(0,d.get('deadline_unix',time.time())-time.time())/3600:.1f} hours",
  best='Camera + visible local map + noisy local motion estimates. No GPS or hidden obstacle-map input.',
  evaluations=rows,scores=list(scores.values()),success=list(success.values()),loss=loss,decision=d.get('reason','Matched map-enabled and map-disabled training; evaluations every five epochs.'),now=time.time())

def render_html(root):
 d=base.read(root/'campaign.json');target=int(d.get('epoch_target',25))
 label=(f'Map enabled to epoch {target} · map-disabled baseline stops at 25'
        if d.get('selected_arms')==['visible'] else f'{target} total epochs per arm')
 return HTML.replace('25 epochs per arm',label)

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765);a=p.parse_args()
 ip=ipaddress.ip_address(a.host)
 if not(ip.is_loopback or ip in ipaddress.ip_network('100.64.0.0/10')):raise ValueError('Private binding required')
 class Handler(BaseHTTPRequestHandler):
  def do_GET(self):
   if self.path=='/':
    body=render_html(a.root).encode();kind='text/html; charset=utf-8'
   elif self.path=='/api/status':body=json.dumps(snapshot(a.root),allow_nan=False).encode();kind='application/json'
   else:self.send_error(404);return
   self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
  def log_message(self,*a):pass
 ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()
if __name__=='__main__':main()
