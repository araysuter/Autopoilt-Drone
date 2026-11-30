"""Resume an interrupted Studio learner after a bounded number of numerical failures."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time


def retry_checkpoint(root):
    run = root / 'runs/combined'
    status = json.loads((run / 'status.json').read_bytes())
    if (status.get('stage') != 'stopped' or status.get('reason') !=
            'RuntimeError: Repeated invalid gradients exceeded the per-epoch recovery budget'):
        return None
    epoch = status['last_complete_epoch']
    receipt = json.loads((run / f'epoch-{epoch:03d}.json').read_bytes())
    latest = json.loads((run / 'latest.json').read_bytes())
    if (latest['epoch'] != epoch or latest['checkpoint_sha256'] != receipt['checkpoint_sha256']
            or not (run / f'epoch-{epoch:03d}.pt').is_file()):
        return None
    return receipt['checkpoint_sha256']


def main(root):
    ledger = root / 'numerical-retries.json'
    with (root / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            started = time.time()
            result = subprocess.run(['/bin/bash', str(root / 'run.sh'), '--start'])
            if result.returncode == 0:
                return 0
            status = root / 'runs/combined/status.json'
            if not status.exists() or status.stat().st_mtime < started:
                return result.returncode
            checkpoint = retry_checkpoint(root)
            attempts = json.loads(ledger.read_bytes()) if ledger.exists() else {}
            if checkpoint is None or attempts.get(checkpoint, 0) >= 2:
                return result.returncode
            attempts[checkpoint] = attempts.get(checkpoint, 0) + 1
            tmp = ledger.with_suffix('.tmp')
            tmp.write_text(json.dumps(attempts, indent=2) + '\n')
            tmp.replace(ledger)
            print(f'Retrying numerical failure from {checkpoint[:12]}, attempt {attempts[checkpoint]}/2', flush=True)
            time.sleep(10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    raise SystemExit(main(parser.parse_args().root.resolve(strict=True)))
