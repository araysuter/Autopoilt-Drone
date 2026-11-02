#!/usr/bin/env python3
"""Nonblocking companion for drone_nav. Python stdlib only; never loads checkpoints.
Credential: DRONE_SITES_TOKEN environment or --token-stdin (one line).
"""
import argparse
import copy
import datetime as dt
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

METRIC_KEYS = {'epoch', 'train_mse', 'eval_mse', 'best_eval_mse', 'epoch_seconds',
               'samples_per_second', 'cumulative_wall_seconds', 'device', 'cpu_threads'}
EVAL_KEYS = {'success', 'collision', 'out_of_bounds', 'altitude_violation_steps', 'simulation_time', 'distance'}

def utc(timestamp):
    return dt.datetime.fromtimestamp(timestamp, dt.timezone.utc).isoformat().replace('+00:00', 'Z')

def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default

def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False))
    temporary.replace(path)

def build_payload(args, cursor):
    root = args.run_dir
    config = read_json(root / 'config.json', {})
    metric_path = root / 'metrics.jsonl'
    offset = cursor.get('offset', 0)
    # Truncation/replacement restarts reading; epoch keys make retries idempotent.
    if metric_path.exists() and (metric_path.stat().st_size < offset or cursor.get('inode') != metric_path.stat().st_ino):
        offset = 0
    metrics = []
    inode = metric_path.stat().st_ino if metric_path.exists() else None
    if metric_path.exists():
        with metric_path.open('rb') as stream:
            stream.seek(offset)
            while len(metrics) < 100:
                line = stream.readline()
                if not line or not line.endswith(b'\n'):
                    break  # Trainer can be midway through writing a line.
                raw = json.loads(line)
                metric = {k: v for k, v in raw.items() if k in METRIC_KEYS and v is not None}
                if any(isinstance(v, float) and not math.isfinite(v) for v in metric.values()):
                    raise ValueError('Nonfinite source metric')
                metrics.append(metric)
                offset = stream.tell()
    checkpoint = None
    cp = root / 'latest.pt'
    try:
        stat = cp.stat()
        checkpoint = {'name': cp.name, 'bytes': stat.st_size, 'modified_at': utc(stat.st_mtime)}
    except FileNotFoundError:
        pass
    evaluations = []
    for path in args.evaluation:
        report = read_json(path)
        if report is None:
            continue
        for mode, value in report['summary'].items():
            if mode not in {'normal', 'blank', 'shuffle', 'teacher'}:
                continue
            evaluations.append({'mode': mode, 'episodes': report['episodes_per_mode'], **{k: value[k] for k in EVAL_KEYS}})
    # No inferred completion from a static checkpoint. Operator writes explicit status.
    status = args.status
    if args.status_file:
        supplied = read_json(args.status_file, {})
        status = supplied.get('status', status)
    status = {'complete': 'completed', 'interrupted': 'stopped'}.get(status, status)
    if status not in {'idle', 'running', 'completed', 'failed', 'stopped'}:
        raise ValueError('Invalid explicit status')
    revision = max(time.time_ns() // 1000000, cursor.get('revision', 0) + 1)
    run = {'id': args.run_id, 'label': args.label or args.run_id, 'kind': args.kind, 'role': args.role,
           'status': status, 'revision': revision, 'planned_epochs': config.get('epochs'),
           'device': config.get('device'), 'started_at': args.started_at,
           'observed_at': utc(time.time()), 'checkpoint': checkpoint, 'evaluations': evaluations}
    return {'run': run, 'metrics': metrics}, {'offset': offset, 'inode': inode, 'revision': revision}

def build_updates(args, cursor):
    """Keep warm/final counters and cursors separate; never combine their epochs."""
    if not getattr(args, 'experiment', False):
        payload, next_cursor = build_payload(args, cursor)
        return [payload], next_cursor
    root = args.run_dir
    experiment = read_json(root / 'experiment.json', {})
    config = experiment.get('config', {})
    phases = {phase['name']: phase for phase in experiment.get('phases', [])}
    current = next((phase['name'] for phase in reversed(experiment.get('phases', [])) if phase.get('status') == 'running'), None)
    status = {'complete': 'completed', 'interrupted': 'stopped'}.get(experiment.get('status'), experiment.get('status', 'idle'))
    updates, next_cursor = [], {'stages': {}}
    for stage in ('warm', 'final'):
        if not (root / stage / 'config.json').exists():
            continue
        stage_args = copy.copy(args)
        stage_args.run_dir = root / stage
        stage_args.run_id = args.run_id + '-' + stage
        stage_args.label = (args.label or args.run_id) + ' / ' + stage
        stage_args.status_file = None
        stage_status = phases.get(stage, {}).get('status', 'idle')
        stage_args.status = {'complete': 'completed', 'timed_out': 'stopped'}.get(stage_status, stage_status)
        if status in ('failed', 'stopped') and stage_args.status == 'running':
            stage_args.status = status
        stage_args.evaluation = [root / (stage + '-development.json')]
        payload, stage_cursor = build_payload(stage_args, cursor.get('stages', {}).get(stage, {}))
        heartbeat = read_json(root / stage / 'heartbeat.json', {})
        if heartbeat.get('timestamp_utc'):
            payload['run']['observed_at'] = heartbeat['timestamp_utc']
            payload['run']['completed_epochs'] = heartbeat.get('epoch', 0)
            payload['run']['elapsed_seconds'] = heartbeat.get('cumulative_wall_seconds', 0)
        payload['run']['phase'] = stage
        payload['run']['evaluation_scope'] = 'development'
        payload['run']['parent_id'] = args.run_id
        updates.append(payload)
        next_cursor['stages'][stage] = stage_cursor
    summary_args = copy.copy(args)
    summary_args.status_file = None
    summary_args.status = status
    summary_args.evaluation = [root / 'evaluation.json']
    summary, summary_cursor = build_payload(summary_args, cursor.get('summary', {}))
    summary['run']['device'] = config.get('device')
    summary['run']['phase'] = current or (experiment.get('phases', [{}])[-1].get('name') if experiment.get('phases') else 'awaiting experiment')
    summary['run']['elapsed_seconds'] = experiment.get('elapsed_seconds', 0)
    summary['run']['evaluation_scope'] = 'heldout'
    if (root / 'experiment.json').exists():
        summary['run']['observed_at'] = utc((root / 'experiment.json').stat().st_mtime)
    # Selection paths are never copied or followed. Only fixed known checkpoint locations.
    selected = str(experiment.get('selection', {}).get('selected_checkpoint', ''))
    for stage in ('warm', 'final'):
        if selected.endswith('/' + stage + '/best.pt'):
            cp = root / stage / 'best.pt'
            if cp.exists():
                stat = cp.stat()
                summary['run']['checkpoint'] = {'name': stage + '-best.pt', 'bytes': stat.st_size, 'modified_at': utc(stat.st_mtime)}
    next_cursor['summary'] = summary_cursor
    updates.append(summary)
    return updates, next_cursor

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward the service credential to another origin.

def send(url, token, payload):
    request = urllib.request.Request(url.rstrip('/') + '/api/ingest',
        data=json.dumps(payload, allow_nan=False).encode(), method='POST',
        headers={'Content-Type': 'application/json', 'OAI-Sites-Authorization': 'Bearer ' + token})
    with urllib.request.build_opener(NoRedirect).open(request, timeout=15) as response:
        result = json.load(response)
        if response.status != 200 or result.get('ok') is not True:
            raise ValueError('Upload not acknowledged')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--site', default=os.environ.get('DRONE_SITES_URL'))
    p.add_argument('--token-stdin', action='store_true')
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--experiment', action='store_true', help='Read experiment.json and separate warm/final stage runs')
    p.add_argument('--label')
    p.add_argument('--kind', choices=['smoke', 'long', 'diagnostic'], required=True)
    p.add_argument('--role', choices=['teacher', 'student'], default='student')
    p.add_argument('--status', choices=['idle', 'running', 'completed', 'failed', 'stopped'], default='idle')
    p.add_argument('--status-file', type=Path)
    p.add_argument('--started-at', help='Explicit UTC ISO timestamp; omitted if unknown')
    p.add_argument('--evaluation', action='append', type=Path, default=[])
    p.add_argument('--state-dir', type=Path, required=True, help='Private local cursor/spool directory, outside training files')
    p.add_argument('--interval', type=float, default=30)
    p.add_argument('--once', action='store_true')
    p.add_argument('--dry-run', action='store_true', help='Output safe payload without credentials or networking')
    args = p.parse_args()
    if args.interval < 5:
        p.error('Interval must be at least 5 seconds')
    token = sys.stdin.readline().rstrip('\r\n') if args.token_stdin else os.environ.get('DRONE_SITES_TOKEN')
    if not args.dry_run:
        parsed = urllib.parse.urlparse(args.site or '')
        if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.query or parsed.fragment or parsed.path not in ('', '/'):
            p.error('Site must be an HTTPS origin')
        if not token:
            p.error('Supply DRONE_SITES_TOKEN or --token-stdin')
    args.state_dir.mkdir(parents=True, exist_ok=True)
    args.state_dir.chmod(0o700)
    cursor_path = args.state_dir / 'cursor.json'
    spool_path = args.state_dir / 'pending.json'
    failures = 0
    while True:
        try:
            if args.dry_run:
                payload, _ = build_updates(args, read_json(cursor_path, {}))
                print(json.dumps(payload, allow_nan=False))
                return 0
            pending = read_json(spool_path)
            if pending is None:
                payloads, cursor = build_updates(args, read_json(cursor_path, {}))
                pending = {'payloads': payloads, 'cursor': cursor}
                atomic(spool_path, pending)
            for payload in pending.get('payloads', [pending.get('payload')]):
                send(args.site, token, payload)
            atomic(cursor_path, pending['cursor'])
            spool_path.unlink(missing_ok=True)
            failures = 0
            print('Metrics acknowledged', flush=True)
        except (OSError, ValueError, KeyError, urllib.error.URLError):
            failures += 1
            # Never log URL, response bodies, headers, or secret-bearing exceptions.
            print('Metrics upload deferred; local spool retained', file=sys.stderr, flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(min(300, args.interval * 2 ** min(failures, 4)))

if __name__ == '__main__':
    raise SystemExit(main())
