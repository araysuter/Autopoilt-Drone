"""Read-only private sweep progress; never exposes paths or logs."""
import argparse,ipaddress,json,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
HTML='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Drone experiment sweep</title><style>body{background:#111318;color:#edf0f5;font:16px system-ui;margin:4vw}h1{font-weight:600}p{color:#a7b7ca}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #303642}strong{color:#ff9b4a}.wrap{overflow-x:auto}</style><h1>Drone experiment sweep</h1><p>LeViT · MPS · one change per arm · same epoch-76 parent</p><h2 id="phase">Connecting…</h2><p id="progress"></p><div class="wrap"><table><thead><tr><th>Arm</th><th>Epochs / 25</th><th>Navigation</th><th>Recovery</th><th>Composite</th><th>State</th></tr></thead><tbody id="rows"></tbody></table></div><p>Each score requires complete registered flight coverage. Missing results are N/A. Lower training loss alone does not establish navigation improvement.</p><p id="child"></p><script>async function update(){try{const d=await(await fetch('/api/status',{cache:'no-store'})).json();document.getElementById('phase').textContent=d.phase+' · '+(d.active_arm||'');document.getElementById('progress').textContent='Elapsed '+Math.round(d.elapsed/60)+' min · remaining '+Math.max(0,Math.round(d.remaining/60))+' min · update '+Math.round(d.age)+'s ago';let rows=document.getElementById('rows');rows.replaceChildren();for(let a of d.arms){let tr=document.createElement('tr');for(let v of [a.name,a.epoch,a.navigation??'N/A',a.recovery??'N/A',a.composite??'N/A',a.state]){let td=document.createElement('td');td.textContent=v;tr.append(td)}rows.append(tr)}document.getElementById('child').textContent=d.child||''}catch(e){document.getElementById('phase').textContent='Connection unavailable; retrying'}}update();setInterval(update,3000)</script>'''
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def snapshot(root):
 s=read(root/'sweep.json');arms=[]
 for name in ('control','vision_lr','recovery_data','throttle_loss'):
  p=root/name;epochs=sorted(p.glob('epoch-*.json'));score=read(p/'latest_scores.json')
  arms.append(dict(name=name,epoch=len(epochs),navigation=score.get('navigation'),recovery=score.get('recovery'),composite=score.get('composite'),state=s.get('arms',{}).get(name,'queued')))
 active=s.get('active_arm');child=read(root/active/'status.json') if active in [a['name'] for a in arms] else {}
 # Only known numeric/status fields, never arbitrary exception strings.
 child=' · '.join(str(child[k]) for k in ('stage','epoch','episodes_done','episodes_total','mse') if k in child)
 now=time.time();deadline=s.get('deadline',now)
 return dict(phase=s.get('phase','preparing'),active_arm=active,elapsed=max(0,now-s.get('started',now)),remaining=max(0,deadline-now),age=max(0,now-s.get('updated',now)),arms=arms,child=child)
def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765);a=p.parse_args();ip=ipaddress.ip_address(a.host)
 assert ip.is_loopback or ip in ipaddress.ip_network('100.64.0.0/10')
 class Handler(BaseHTTPRequestHandler):
  def do_GET(self):
   if self.path=='/':body=HTML.encode();mime='text/html; charset=utf-8'
   elif self.path=='/api/status':body=json.dumps(snapshot(a.run_root),allow_nan=False).encode();mime='application/json'
   else:self.send_error(404);return
   self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
  def log_message(self,*a):pass
 ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()
if __name__=='__main__':main()
