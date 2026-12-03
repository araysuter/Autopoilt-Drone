"""Single shared, server-side simulator flight for a classroom."""
import argparse
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from drone_nav.recovery96_collection import flight_plan
from drone_nav.velocity_control import ACTION_SCALE
from experiments.learned_navigation.depth_supervision.studio_depth import StudioDepthBackend
from experiments.learned_navigation.flight import precision_environment
from experiments.learned_navigation.layouts import catalog
from experiments.learned_navigation.perception import NavigationObserver
from experiments.learned_navigation.sensors import GPSConfig
from experiments.learned_navigation.terminal_servo import TerminalNavigator
from experiments.learned_navigation_trials.route_residual import load_correction

originals = [r for r in flight_plan("development") if r["scenario"] == "baseline"]
courses = {r["episode_id"]: (r, False) for r in originals}
courses.update({r["id"]: (r, True) for r in catalog("development")})
lock = threading.Lock()
video_changed = threading.Condition(lock)
video_sequence = 0
video_jpeg = None
wake = threading.Event()
generation = 0
state = {"status": "Ready"}
selected = None

def simulate(args):
    global state, video_sequence, video_jpeg
    model = load_correction(args.weights, args.device)
    depth = StudioDepthBackend(Path(args.depth) / "checkpoint.pt")
    while True:
        wake.wait()
        with lock:
            wake.clear()
            current, key = generation, selected
        if key is None:
            continue
        try:
            route, procedural = courses[key]
            with precision_environment(procedural)(slam_size=448,max_steps=3600) as env:
                obs = env.reset_route(route) if procedural else env.reset_case(route)
                nav = TerminalNavigator(model, plan_hz=5, residual=True, device=args.device)
                geometry = dict(bounds=env.scene.bounds, start=env.raw[:2].tolist(),goal=env.goal[:2].tolist(),
                                obstacles=[[o.x-o.half_x,o.y-o.half_y,2*o.half_x,2*o.half_y] for o in env.scene.obstacles])
                trail = []
                with NavigationObserver.with_backends(env, bridge=args.bridge,vocabulary=args.vocab,depth_backend=depth,
                            gps_config=GPSConfig(),estimator_profile="launch-bias-v1") as observer:
                    while current == generation:
                        start=time.monotonic()
                        frame=observer.observe(obs)
                        action,log=nav.step(frame)
                        xy=env.raw[:2].tolist()
                        yaw=float(env.raw[9])
                        velocity=env.raw[10:13].tolist()
                        jpeg = env.slam_frame_jpeg
                        obs,_,done,cut,info=env.step(action)
                        if env.steps%2 or done or cut:
                            trail.append(xy)
                            status=("Goal held" if info["success"] else "Collision" if info["collision"] else "Course exit" if info["out_of_bounds"] else "Time limit" if cut else "Flying")
                            snap=dict(course=key,status=status,geometry=geometry,xy=xy,yaw=yaw,velocity=velocity,
                                      command=(action*ACTION_SCALE).tolist(),mode=log["executed_mode"],time=frame.timestamp,
                                      plan=bool(log["plan_due"]),trail=list(trail),video=current)
                            with lock:
                                if current==generation:state=snap
                        with video_changed:
                            if current == generation:
                                video_sequence += 1
                                video_jpeg = jpeg
                                video_changed.notify_all()
                        if done or cut:break
                        time.sleep(max(0,.05-(time.monotonic()-start)))
        except Exception:
            traceback.print_exc()
            with lock:
                if generation==current:state={"status":"Flight error — see server log","course":key}

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,body,kind):
        self.send_response(200);self.send_header("Content-Type",kind);self.send_header("Cache-Control","no-store")
        self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
    def stream_camera(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=camera")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        sequence = -1
        with lock:
            flight = generation
        try:
            while True:
                with video_changed:
                    ready = video_changed.wait_for(
                        lambda: flight != generation or (video_jpeg and sequence != video_sequence),
                        timeout=15)
                    if flight != generation or not ready:
                        return
                    sequence, jpeg = video_sequence, video_jpeg
                    ended = state.get("status") not in ("Launching", "Flying")
                header = f"--camera\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                self.wfile.write(header.encode() + jpeg + b"\r\n")
                self.wfile.flush()
                if ended:
                    self.wfile.write(b"--camera--\r\n")
                    return
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self):
        if self.path.split("?", 1)[0]=="/camera.mjpg":return self.stream_camera()
        if self.path=="/":return self.reply(Path(__file__).with_name("index.html").read_bytes(),"text/html; charset=utf-8")
        if self.path=="/geometry":return self.reply(Path(__file__).with_name("courses.json").read_bytes(),"application/json")
        if self.path=="/courses":
            return self.reply(json.dumps({k:(r.get("geometryFamily") or r["family"]).replace("_"," ").title() for k,(r,_) in courses.items()}).encode(),"application/json")
        if self.path=="/state":
            with lock: snap=state
            return self.reply(json.dumps(snap).encode(),"application/json")
        self.send_error(404)
    def do_POST(self):
        global selected,generation,state,video_jpeg
        if self.headers.get("X-Flight-Demo")!="1":return self.send_error(403)
        key=self.path.removeprefix("/fly/")
        if key not in courses and self.path!="/stop":return self.send_error(404)
        with lock:
            selected=key if key in courses else None
            generation+=1
            video_jpeg=None
            video_changed.notify_all()
            state={"status":"Launching" if selected else "Stopped","course":selected}
            wake.set()
        self.reply(b'{}',"application/json")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("weights","depth","bridge","vocab"):p.add_argument("--"+key,required=True)
    p.add_argument("--bind",default="127.0.0.1");p.add_argument("--port",type=int,default=8790)
    p.add_argument("--device",default="mps")
    args=p.parse_args()
    def worker():
        global state
        try:simulate(args)
        except Exception:
            traceback.print_exc();os._exit(1)
    threading.Thread(target=worker,daemon=True).start()
    ThreadingHTTPServer((args.bind,args.port),Handler).serve_forever()
