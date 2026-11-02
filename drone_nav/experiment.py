"""Bounded, staged simulator-only imitation experiment; no remote deployment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from .training import mounted_nas, sync_checkpoint


def merge_datasets(paths: list[Path], destination: Path) -> None:
    """Merge recorded examples, preserving every causal observation/label field."""
    arrays = []
    for path in paths:
        with np.load(path, allow_pickle=False) as source:
            arrays.append({key: source[key] for key in source.files})
    if not arrays or any(set(item) != set(arrays[0]) for item in arrays):
        raise ValueError('Correction datasets have incompatible fields')
    np.savez_compressed(destination, **{
        key: np.concatenate([item[key] for item in arrays], axis=0)
        for key in arrays[0]})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--nas-root', type=Path)
    parser.add_argument('--allow-local-smoke', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'cuda', 'mps'), default='mps')
    parser.add_argument('--max-seconds', type=float, default=14400)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--train-episodes', type=int, default=64)
    parser.add_argument('--validation-episodes', type=int, default=16)
    parser.add_argument('--correction-episodes', type=int, default=64)
    parser.add_argument('--warm-epochs', type=int, default=60)
    parser.add_argument('--final-epochs', type=int, default=160)
    parser.add_argument('--selection-episodes', type=int, default=10)
    parser.add_argument('--eval-episodes', type=int, default=20)
    parser.add_argument('--eval-start-seed', type=int, default=30000)
    parser.add_argument('--max-steps', type=int, default=400)
    parser.add_argument('--environment', choices=('wall', 'grove', 'yard', 'slalom', 'mixed'), default='wall')
    args = parser.parse_args(argv)
    if min(args.max_seconds, args.train_episodes, args.validation_episodes,
           args.correction_episodes, args.warm_epochs, args.final_epochs,
           args.eval_episodes, args.selection_episodes, args.max_steps, args.batch_size) <= 0:
        parser.error('All duration, episode, epoch, step and batch-size limits must be positive')
    if args.nas_root is None and not args.allow_local_smoke:
        parser.error('--nas-root is required; only explicit --allow-local-smoke permits local storage')
    if args.allow_local_smoke and args.max_seconds > 600:
        parser.error('Local smoke experiments must be bounded to at most 600 seconds')
    if (args.train_episodes + args.validation_episodes + args.correction_episodes) * args.max_steps * 4 * 96 * 96 * 3 > 8 * 1024**3:
        parser.error('Projected raw recorded RGB exceeds the 8 GiB in-memory collection limit')
    if args.device == 'mps':
        import os, torch
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
            parser.error('Unset PYTORCH_ENABLE_MPS_FALLBACK: this experiment requires explicit MPS support')
        if not torch.backends.mps.is_available():
            parser.error('MPS unavailable; run the learner on the verified Mac Studio, no automatic fallback')
    nas_root = mounted_nas(args.nas_root) if args.nas_root else None
    run = args.run_dir.expanduser().resolve()
    if run.exists():
        parser.error(f'Refusing to overwrite existing experiment {run}')
    run.mkdir(parents=True)
    nas = None
    if nas_root:
        nas = nas_root / run.name
        if nas.exists():
            parser.error(f'Refusing to overwrite existing NAS experiment {nas}')
        nas.mkdir()
        mounted_nas(nas)
    started = time.monotonic()
    deadline = started + args.max_seconds
    evaluation_reserve = min(600., args.max_seconds * .2)
    collection_remaining = min(1200., args.max_seconds * .3)
    status = {'status': 'running', 'config': vars(args), 'phases': []}
    interrupted = False
    active = None

    def write_status():
        status['elapsed_seconds'] = time.monotonic() - started
        temporary = run / '.experiment.json.tmp'
        temporary.write_text(json.dumps(status, indent=2, default=str) + '\n')
        temporary.replace(run / 'experiment.json')

    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        if active is not None and active.poll() is None:
            active.send_signal(signal.SIGTERM)

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}

    def phase(name, command, seconds, allow_timeout=False):
        nonlocal active
        seconds = min(seconds, deadline - time.monotonic())
        if interrupted or seconds <= 0:
            raise RuntimeError(f'Experiment stopped before {name}')
        entry = {'name': name, 'command': command, 'budget_seconds': seconds, 'status': 'running'}
        status['phases'].append(entry)
        write_status()
        phase_started = time.monotonic()
        print(f'Starting {name}: budget {seconds:.1f}s', flush=True)
        timed_out = False
        with (run / f'{name}.log').open('w') as log:
            active = subprocess.Popen([sys.executable, '-m', 'drone_nav', *command], stdout=log,
                                      stderr=subprocess.STDOUT)
            while active.poll() is None:
                if interrupted or time.monotonic() - phase_started >= seconds:
                    timed_out = True
                    active.terminate()
                    try:
                        active.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        active.kill()
                        active.wait()
                    break
                time.sleep(.25)
            entry.update(returncode=active.returncode, elapsed_seconds=time.monotonic() - phase_started,
                         status='timed_out' if timed_out else ('complete' if active.returncode == 0 else 'failed'))
            active = None
        write_status()
        if interrupted or entry['returncode'] != 0 or (timed_out and not allow_timeout):
            raise RuntimeError(f'{name} did not complete; inspect {run / (name + ".log")}')
        return entry['elapsed_seconds']

    def collect(name, seed, episodes, policy=None):
        nonlocal collection_remaining
        command = ['collect', '--environment', args.environment, '--output', str(run / f'{name}.npz'), '--start-seed', str(seed),
                   '--episodes', str(episodes), '--max-steps', str(args.max_steps),
                   '--initial-position-jitter', '.2', '--initial-yaw-jitter', '.15',
                   '--action-noise', '.08', '--device', args.device]
        if policy:
            command += ['--policy', str(policy), '--teacher-probability', '.5']
        budget = min(collection_remaining, deadline - time.monotonic() - evaluation_reserve)
        command += ['--max-seconds', str(max(.1, budget - 30))]
        used = phase(name, command, budget)
        collection_remaining -= used

    def train(name, dataset, epochs, budget, initialize=None):
        command = ['train', '--dataset', str(dataset), '--eval-dataset', str(run / 'validation.npz'),
                   '--run-dir', str(run / name), '--epochs', str(epochs), '--batch-size', str(args.batch_size),
                   '--learning-rate', '.0003', '--device', args.device, '--patience', '15',
                   '--checkpoint-seconds', '60', '--max-seconds', str(max(.01, budget - 5))]
        if initialize:
            command += ['--initialize', str(initialize)]
        if nas:
            command += ['--nas-root', str(nas)]
        phase(name, command, budget, allow_timeout=True)
        checkpoint = run / name / 'best.pt'
        if not checkpoint.is_file():
            raise RuntimeError(f'{name} produced no validated best checkpoint')
        return checkpoint

    result = 1
    try:
        write_status()
        collect('initial', 0, args.train_episodes)
        collect('validation', 1000, args.validation_episodes)
        remaining = deadline - time.monotonic() - evaluation_reserve
        warm = train('warm', run / 'initial.npz', args.warm_epochs, min(3000., remaining * .35))
        phase('warm-development', ['evaluate', '--environment', args.environment, '--checkpoint', str(warm), '--start-seed', '10000',
                '--episodes', str(args.selection_episodes), '--max-steps', str(args.max_steps),
                '--device', args.device, '--initial-position-jitter', '.2', '--initial-yaw-jitter', '.15',
                '--output', str(run / 'warm-development.json')],
                min(240., max(.1, (deadline-time.monotonic()-evaluation_reserve)*.1)))
        collect('correction', 2000, args.correction_episodes, warm)
        merge_started = time.monotonic()
        merge_datasets([run / 'initial.npz', run / 'correction.npz'], run / 'combined.npz')
        status['phases'].append({'name': 'merge', 'status': 'complete',
                                 'elapsed_seconds': time.monotonic() - merge_started})
        best = train('final', run / 'combined.npz', args.final_epochs,
                     deadline - time.monotonic() - evaluation_reserve, warm)
        phase('final-development', ['evaluate', '--environment', args.environment, '--checkpoint', str(best), '--start-seed', '10000',
                '--episodes', str(args.selection_episodes), '--max-steps', str(args.max_steps),
                '--device', args.device, '--initial-position-jitter', '.2', '--initial-yaw-jitter', '.15',
                '--output', str(run / 'final-development.json')],
                min(240., max(.1, (deadline-time.monotonic())*.4)))
        def score(name):
            summary=json.loads((run / f'{name}-development.json').read_text())['summary']['normal']
            return (summary['success'], -summary['collision'], -summary['out_of_bounds'], -summary['distance'])
        selected = best if score('final') >= score('warm') else warm
        selection={'selected_checkpoint':str(selected),'warm_score':score('warm'),'final_score':score('final'),
                   'rule':'development success, fewer collisions/bounds exits, smaller final distance; final heldout untouched'}
        (run / 'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
        status['selection']=selection
        write_status()
        phase('evaluation', ['evaluate', '--environment', args.environment, '--checkpoint', str(selected), '--start-seed', str(args.eval_start_seed),
                            '--episodes', str(args.eval_episodes), '--max-steps', str(args.max_steps),
                            '--device', args.device, '--initial-position-jitter', '.2', '--initial-yaw-jitter', '.15',
                            '--output', str(run / 'evaluation.json')],
              deadline - time.monotonic())
        if not (run / 'evaluation.json').is_file():
            raise RuntimeError('Evaluation produced no result')
        status['status'] = 'complete'
        result = 0
    except Exception as exc:
        status['status'] = 'interrupted' if interrupted else 'failed'
        status['error'] = f'{type(exc).__name__}: {exc}'
        print(status['error'], file=sys.stderr, flush=True)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        write_status()
        if nas:
            try:
                for source in run.rglob('*'):
                    if source.is_file() and source.suffix in ('.json', '.jsonl', '.log'):
                        # Keep nested training metadata alongside its checkpoints.
                        destination_root = nas / source.relative_to(run).parent
                        mounted_nas(nas)
                        destination_root.mkdir(parents=True, exist_ok=True)
                        sync_checkpoint(source, destination_root, '.')
            except Exception as exc:
                status['status'] = 'failed'
                status['sync_error'] = f'{type(exc).__name__}: {exc}'
                result = 1
                write_status()
    return result


if __name__ == '__main__':
    raise SystemExit(main())
