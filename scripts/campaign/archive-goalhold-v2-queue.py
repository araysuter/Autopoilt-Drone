#!/usr/bin/env python3
"""Opt-in independent archive gate for the complete v2 simulator dataset."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

COUNTS = {'train': 203, 'validation': 140, 'development': 20}
CONTRACT = 'catalog-stella-goalhold-velocity-v2'
PREFIX = 'datasets/approved363-visualslam-v2/'
REPO = 'araysuter/Drone-Approved363-VisualSLAM'


def atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def ready(root):
    for split, count in COUNTS.items():
        path = root/'collection'/split/'manifest.json'
        try:
            data = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return False
        if data.get('status') != 'complete':
            return False
        if (data.get('schema') != CONTRACT or data.get('split') != split
                or data.get('failures') or len(data.get('episodes', [])) != count):
            raise ValueError('Completed split failed archive gate: '+split)
    return True


def run(root, python, hf_site, poll_seconds=60):
    root = root.resolve(strict=True)
    tool = root/'archive-tools'
    status = root/'archive-v2-status.json'
    receipt = root/'archive-v2-receipt.json'
    with (root/'archive-v2.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if receipt.exists():
                raise ValueError('Receipt already exists; refusing a second publication')
            while not ready(root):
                atomic(status, {'state':'waiting_for_complete_splits','updated_unix':time.time()})
                time.sleep(poll_seconds)
            atomic(status, {'state':'verifying_native_runtime','updated_unix':time.time()})
            with (root/'archive-v2-worker.log').open('a') as log:
                subprocess.run([str(root/'verify-native-runtime.sh'), '--verify'], stdout=log, stderr=log, check=True)
                cmd = [str(python), str(tool/'scripts/archive-approved-slam-v2.py'),
                       '--source-root', str(root/'source'), '--catalog', str(root/'approved-routes.json'),
                       '--train', str(root/'collection/train'), '--validation', str(root/'collection/validation'),
                       '--development', str(root/'collection/development'), '--staging', str(root/'archive-v2-stage'),
                       '--native-runtime', str(root/'native-runtime-sha256.json'), '--hf-site-packages', str(hf_site),
                       '--publish-nas', '--upload']
                atomic(status, {'state':'validating_and_publishing','updated_unix':time.time()})
                partial = root/'archive-v2-receipt.json.partial'
                with partial.open('w') as output:
                    subprocess.run(cmd, cwd=root/'source', stdout=output, stderr=log, check=True)
            result = json.loads(partial.read_text())
            prefix = result.get('prefix', '')
            if (result.get('episodes') != COUNTS or not prefix.startswith(PREFIX)
                    or result.get('nas', {}).get('status') not in ('complete_checksums_verified','already_verified')
                    or result.get('hf', {}).get('status') != 'complete_restore_verified'
                    or result['hf'].get('repo') != REPO or result['hf'].get('prefix') != prefix
                    or result['nas'].get('path') != '/Volumes/ML_Checkpoints/drone-model/'+prefix):
                raise ValueError('Publication receipt identity or verification differs')
            os.replace(partial, receipt)
            digest=hashlib.sha256(receipt.read_bytes()).hexdigest()
            (root/'archive-v2-receipt.json.sha256').write_text(digest+'  '+receipt.name+'\n')
            atomic(status, {'state':'complete_restore_verified','receipt':str(receipt),'receipt_sha256':digest,'updated_unix':time.time()})
        except BaseException as exc:
            atomic(status, {'state':'failed','error':f'{type(exc).__name__}: {exc}','updated_unix':time.time()})
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--hf-site-packages', type=Path, required=True)
    parser.add_argument('--publish', action='store_true', help='Explicitly arm NAS and private HF publication')
    args=parser.parse_args()
    if not args.publish:
        parser.error('--publish is required to arm publication')
    run(args.root, args.python, args.hf_site_packages)


if __name__ == '__main__':
    main()
