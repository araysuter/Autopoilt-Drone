"""Run a local benchmark under a wall-time and available-memory limit."""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path


def host_memory():
    output = subprocess.check_output(['/usr/bin/vm_stat'], text=True)
    page_size = int(re.search(r'page size of (\d+) bytes', output).group(1))
    counters = {name: int(value) for name, value in re.findall(r'^([^:]+):\s*(\d+)\.', output, re.M)}
    available = sum(counters[name] for name in ('Pages free', 'Pages inactive', 'Pages speculative'))
    return available * page_size, counters['Swapouts'] * page_size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=900)
    parser.add_argument('--reserve-gib', type=float, default=8)
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.args[1:] if args.args[:1] == ['--'] else args.args
    if not cmd:
        parser.error('A benchmark command is required')
    start = time.monotonic()
    min_free, initial_swap = host_memory()
    largest_swapout = 0
    reason = 'completed'
    child = subprocess.Popen(cmd, start_new_session=True)
    try:
        while child.poll() is None:
            free, swapout = host_memory()
            min_free = min(min_free, free)
            largest_swapout = max(largest_swapout, swapout - initial_swap)
            if min_free < args.reserve_gib * 2**30:
                reason = 'memory_headroom'
                break
            if largest_swapout > 256 * 2**20:
                reason = 'new_swapout'
                break
            if time.monotonic() - start > args.timeout:
                reason = 'time_limit'
                break
            time.sleep(.5)
    finally:
        if reason != 'completed' or child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                time.sleep(1)
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        code = child.wait()
        receipt = dict(reason=reason, returncode=code, wall_s=time.monotonic()-start,
                       min_free_inactive_speculative_GiB=min_free/2**30, max_new_swapout_MiB=largest_swapout/2**20)
        args.receipt.write_text(json.dumps(receipt, indent=2)+'\n')
    return 0 if reason == 'completed' and code == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
