"""Read-only local dashboard for the PC experiment."""
import html
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        status = Path("reward-status.json")
        try:
            run = json.loads(status.read_text()) if status.exists() else {
                "stage": "Preparation", "planned_steps": 100000,
                "checkpoint_test": "Pending", "training_steps": 0,
            }
            gpu = subprocess.check_output([
                "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader"], text=True, timeout=3).strip()
        except (OSError, ValueError, subprocess.SubprocessError):
            self.send_error(503)
            return
        rows = "".join(f"<p>{html.escape(k.replace('_', ' ').title())} · {html.escape(str(v))}</p>"
                       for k, v in run.items())
        body = (f"<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=10>"
                f"<title>PC reward training</title><main style='font:18px system-ui;max-width:52rem;margin:4rem auto'>"
                f"<h1>Simulator reward training</h1>{rows}<h2>GPU</h2><p>{html.escape(gpu)}</p></main>").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8781), Dashboard).serve_forever()
