#!/usr/bin/env python3
"""Run independent simulator-only GoalHold corrective-data experiments on Studio MPS."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import time


SOURCE = Path(__file__).resolve().parents[2]
TRAINER = 'drone_nav.real_slam_campaign_training'
EVALUATOR = 'drone_nav.real_slam_async_flights'
SCHEMA = 'goalhold-training-campaign-v1'
DATA_CONTRACT = 'catalog-stella-goalhold-velocity-v2'
CORRECTION_CONTRACT = 'catalog-stella-policy-correction-v1'
REGISTRATION = 'stella-full60-recovery96-task-v1'
EPOCHS = 50
LIVE_POLL_SECONDS = 5
PROFILE_POLL_SECONDS = 1
PRESSURE_SAMPLES = 3
ARM_DATA = {'control': (), 'jitter': ('jitter',), 'recovery': ('recovery',),
            'combined': ('jitter', 'recovery')}
SPLIT_COUNTS = {'train': 203, 'validation': 140, 'development': 20}
SHARED_TRAINING_FILES = (
    'real_slam_campaign_training.py', 'repair_evaluation_metrics.py', 'repair_train_monitor.py',
    'real_slam_train_probe.py', 'real_slam_goalhold_data.py', 'hold_collection.py', 'hold_replay.py',
    'real_slam_training.py', 'real_slam_cache.py', 'real_slam_data.py', 'real_slam_model.py', 'real_slam_evaluation.py',
    'catalog_collection.py', 'catalog_replay.py', 'visual_slam.py', 'slam96_training.py', 'slam_training.py',
    'recovery96_model.py', 'recovery96_evaluation.py', 'recovery96_async_evaluation.py',
    'recovery96_env.py', 'recovery96_collection.py', 'slam96_model.py', 'slam_model.py',
    'velocity_model.py', 'velocity_training.py', 'velocity_control.py', 'planner_sim.py', 'attitude_sim.py',
    'scene_suite.py', 'scenes.py', 'sim.py', 'levit_training.py', 'levit_control_model.py', 'attitude_collection.py',
)


class ResourcePressureError(RuntimeError):
    """Sustained host pressure requires a narrower live wave."""


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


@contextmanager
def exclusive(path):
    with path.open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield handle


def swapouts():
    stats = subprocess.check_output(['/usr/bin/vm_stat'], text=True)
    return int(re.search(r'^Swapouts:\s+(\d+)', stats, re.MULTILINE)[1])


def boot_identity():
    boot = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'kern.boottime'], text=True)
    return {'host': platform.node(), 'boot': boot.strip(), 'arch': platform.machine(),
            'python': sys.executable, 'python_version': platform.python_version(),
            'torch_version': version('torch')}


def base_identity(args):
    parent_sha = digest(args.parent)
    if parent_sha != args.parent_sha256:
        raise ValueError('Parent checkpoint SHA-256 differs')
    splits = {}
    for split, count in SPLIT_COUNTS.items():
        path = args.data / split / 'manifest.json'
        manifest = read(path)
        if (manifest.get('status') != 'complete' or manifest.get('schema') != DATA_CONTRACT
                or manifest.get('split') != split or manifest.get('failures')
                or len(manifest.get('episodes', [])) != count):
            raise ValueError(f'Expected a complete {split} GoalHold v2 split with {count} episodes')
        splits[split] = digest(path)
    sources = SHARED_TRAINING_FILES
    if args.async_evaluations:
        sources += ('real_slam_async_flights.py',)
    return {
        'paths': {name: str(getattr(args, name)) for name in
                  ('data', 'catalog', 'bridge', 'vocabulary', 'parent', 'jitter_manifest', 'recovery_manifest')},
        'parent_sha256': parent_sha, 'base_manifests_sha256': splits,
        'catalog_sha256': digest(args.catalog), 'bridge_sha256': digest(args.bridge),
        'vocabulary_sha256': digest(args.vocabulary),
        'dataset_contract': DATA_CONTRACT, 'epochs': EPOCHS, 'map_size': 96,
        'batch_size': args.batch_size, 'chunk_size': args.chunk_size, 'eval_workers': args.eval_workers,
        **({'async_evaluations': True} if args.async_evaluations else {}),
        'source_sha256': {name: digest(SOURCE / 'drone_nav' / name) for name in sources},
    }


def correction_identity(args, arm):
    result = {}
    for kind in ARM_DATA[arm]:
        path = getattr(args, kind + '_manifest')
        manifest = read(path)
        if manifest.get('status') != 'complete' or not manifest.get('episodes'):
            return None, f'Waiting for a complete, nonempty {kind} training corpus at {path}'
        if manifest.get('schema') != CORRECTION_CONTRACT or manifest.get('kind') != kind:
            raise ValueError(f'{path} is not a {kind} correction manifest for this campaign')
        result[kind] = digest(path)
    if result:
        result['collector_source'] = digest(SOURCE / 'drone_nav' / 'real_slam_corrections.py')
    return result, None


def verified_stage(output, target, *, async_evaluations=False):
    status = read(output / 'status.json')
    epoch = status.get('last_complete_epoch', 0)
    expected_stage = 'stage_complete'
    if epoch == EPOCHS:
        expected_stage = 'weights_complete' if async_evaluations else 'complete'
    if status.get('stage') != expected_stage or epoch < target:
        return None
    checkpoint = output / f'epoch-{epoch:03d}.pt'
    pointer = read(output / 'latest.json')
    receipt = read(checkpoint.with_suffix('.json'))
    sha = receipt.get('checkpoint_sha256')
    if (status.get('device') != 'mps' or status.get('simulator_only') is not True
            or not checkpoint.is_file() or not sha
            or receipt.get('epoch') != epoch or pointer.get('epoch') != epoch
            or pointer.get('checkpoint_sha256') != sha):
        raise ValueError(f'{output} claims completion without consistent MPS checkpoint receipts')
    if digest(checkpoint) != sha:
        raise ValueError(f'{output} checkpoint SHA-256 differs from the epoch receipt')
    if async_evaluations:
        for milestone in range(5, epoch + 1, 5):
            filename = f'epoch-{milestone:03d}'
            job = read(output / 'evaluation-jobs' / f'{filename}.json')
            job_receipt = output / f'{filename}.json'
            if not job or not job_receipt.is_file():
                return None
            job_checkpoint = output / f'{filename}.pt'
            if (job.get('schema') != 'stella-repair-full60-job-v1' or job.get('registration') != REGISTRATION
                    or job.get('arm') != output.name or job.get('epoch') != milestone
                    or job.get('run_root') != str(output) or job.get('path') != str(job_checkpoint)
                    or job.get('checkpoint_sha256') != read(job_receipt).get('checkpoint_sha256')
                    or job.get('receipt_sha256') != digest(job_receipt) or not job_checkpoint.is_file()):
                raise ValueError(f'{output} has inconsistent evaluation job registration for epoch {milestone}')
        return epoch
    if epoch % 5:
        return epoch
    for path in sorted(output.glob(f'evaluation-{epoch:03d}*.json')):
        result = read(path)
        rows = result.get('flights', [])
        if (result.get('complete') is True and result.get('epoch') == epoch
                and result.get('registration') == REGISTRATION and result.get('teacher_used') is False
                and result.get('checkpoint_sha256') == sha and len(rows) == 60
                and len({row['episode_id'] for row in rows}) == 60):
            return epoch
    raise ValueError(f'{output} claims completion without a verified checkpoint and final Full60 evaluation')


def verified_smoke(output, arm, steps):
    receipt = read(output / 'smoke.json')
    start, finish = receipt.get('training_started_unix'), receipt.get('training_finished_unix')
    loss = receipt.get('weighted_mse')
    frames = receipt.get('frames_by_source', {})
    if (read(output / 'status.json').get('stage') != 'smoke_complete' or receipt.get('device') != 'mps'
            or receipt.get('arm') != arm or receipt.get('completed_updates') != steps
            or set(frames) != {'original', *ARM_DATA[arm]} or not all(value > 0 for value in frames.values())
            or receipt.get('supervised_frames') != sum(frames.values())
            or not isinstance(loss, (float, int)) or not math.isfinite(loss) or loss < 0
            or not isinstance(start, (float, int)) or not isinstance(finish, (float, int))
            or not math.isfinite(start) or not math.isfinite(finish) or start >= finish):
        raise ValueError(f'{output} lacks successful synchronized MPS smoke evidence')
    return receipt


def profile_flight(path):
    receipt = read(path)
    started = receipt.get('simulation_started_unix')
    finished = receipt.get('simulation_finished_unix')
    if (receipt.get('device') != 'mps' or receipt.get('flight', {}).get('status')
            not in {'success', 'collision', 'exit', 'timeout'}
            or not isinstance(started, (int, float)) or not isinstance(finished, (int, float))
            or not math.isfinite(started) or not math.isfinite(finished) or started >= finished
            or not receipt.get('policy_forward_unix')):
        raise ValueError(f'{path} lacks a completed standalone MPS + Stella profile flight')
    return receipt


def process_stop(children):
    for process in children.values():
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 15
    for process in children.values():
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


class Campaign:
    def __init__(self, args, directory, identity, lock):
        self.args, self.directory, self.identity, self.lock = args, directory, identity, lock
        self.campaign_id = args.root.name
        self.corrections = {}
        self.evaluator = None
        self.evaluation_arms = []
        self.last_swapouts = None
        self.rising_samples = 0
        self.quiet_samples = 0
        self.environment = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTORCH_ENABLE_MPS_FALLBACK': '0',
                            'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
                            'DRONE_FULL60_WORKERS': str(args.eval_workers)}
        self.state_path = directory / 'status.json'
        self.state = read(self.state_path)
        if self.state and (self.state.get('schema') != SCHEMA or self.state.get('identity') != identity):
            raise ValueError('Campaign root is already assigned to another immutable recipe')
        if not self.state:
            runs = directory / 'runs'
            if runs.exists() and any(runs.iterdir()):
                raise ValueError(f'Unregistered arm outputs already exist in {runs}')
            arms = {}
            for arm in ARM_DATA:
                run_id = f'{self.campaign_id}-{arm}'
                if args.smoke:
                    run_id = f'{run_id}-{directory.name}'
                arms[arm] = {'id': run_id, 'status': 'queued', 'attempts': 0,
                             'output': str(directory / 'runs' / arm), 'log': str(directory / f'{arm}.log')}
            self.state = dict(schema=SCHEMA, campaign_id=self.campaign_id, simulator_only=True, device='mps',
                              mode='profile' if args.smoke else 'training', epochs=EPOCHS, arms=arms,
                              identity=identity, created_unix=time.time())
        self.state.update(pid=os.getpid(), concurrency=args.concurrency, state='checking',
                          through_epoch=args.through_epoch)
        if args.async_evaluations:
            self.state.update(async_evaluations=True, training_state='checking', evaluation_state='idle',
                              evaluation_status=str(args.root / 'async-flights.json'))
            self.state.pop('evaluator_pid', None)

    def save(self):
        self.state['updated_unix'] = time.time()
        atomic(self.state_path, self.state)

    def pending(self):
        pending = []
        for arm, entry in self.state['arms'].items():
            if arm not in self.args.arms:
                continue
            output = Path(entry['output'])
            if (output != self.directory / 'runs' / arm or output.resolve() != output
                    or (output.exists() and not entry['attempts'])):
                raise ValueError(f'Arm {arm} has an unexpected or unregistered output at {output}')
            inputs, reason = correction_identity(self.args, arm)
            if 'corrections_sha256' in entry and entry['corrections_sha256'] != inputs:
                raise ValueError(f'Inputs changed after the {arm} arm was prepared')
            entry.pop('pid', None)
            entry.pop('reason', None)
            if reason:
                entry.update(status='blocked', reason=reason)
            else:
                epoch = None if self.args.smoke else self.verify_weights(output)
                if epoch:
                    entry.update(status=self.completed_arm_status(epoch))
                else:
                    self.corrections[arm] = inputs
                    entry.update(status='queued')
                    pending.append(arm)
        return pending

    def verify_weights(self, output):
        return verified_stage(output, self.args.through_epoch, async_evaluations=self.args.async_evaluations)

    def completed_arm_status(self, epoch):
        if epoch < EPOCHS:
            return 'staged'
        return 'eval_pending' if self.args.async_evaluations else 'complete'

    def command(self, arm):
        args, entry = self.args, self.state['arms'][arm]
        output = Path(entry['output'])
        checkpoint = None
        if output.exists():
            with exclusive(output / 'run.lock'):
                candidates = sorted(p for p in output.glob('epoch-*.pt') if re.fullmatch(r'epoch-\d{3}\.pt', p.name))
                if candidates:
                    checkpoint = candidates[-1]
                elif any(p.name != 'run.lock' for p in output.iterdir()):
                    preserved = output.with_name(f'{arm}.interrupted-{time.time_ns()}')
                    output.rename(preserved)
                    entry.setdefault('preserved_attempts', []).append(str(preserved))
        cmd = [sys.executable, '-u', '-m', TRAINER, '--arm', arm, '--output', str(output),
               '--epochs', str(args.through_epoch), '--dataset-contract', DATA_CONTRACT, '--map-size', '96',
               '--batch-size', str(args.batch_size), '--chunk-size', str(args.chunk_size),
               '--loader-workers', '0', '--parent-sha256', args.parent_sha256]
        for name in ('data', 'catalog', 'bridge', 'vocabulary', 'parent'):
            cmd.extend([f'--{name}', str(getattr(args, name))])
        for kind in ARM_DATA[arm]:
            cmd.extend([f'--{kind}-manifest', str(getattr(args, kind + '_manifest'))])
        if checkpoint:
            cmd.extend(['--resume', str(checkpoint)])
        if args.smoke:
            cmd.extend(['--smoke-steps', str(args.smoke_steps)])
        if args.async_evaluations:
            cmd.append('--async-evaluations')
        return cmd

    def evaluation_command(self):
        args = self.args
        cmd = [sys.executable, '-u', '-m', EVALUATOR, '--root', str(args.root),
               '--coordinator-pid', str(os.getpid())]
        for name in ('data', 'catalog', 'bridge', 'vocabulary'):
            cmd.extend([f'--{name}', str(getattr(args, name))])
        return cmd

    def spawn(self, command, log_path, *, evaluation=False):
        env = dict(self.environment, DRONE_FULL60_WORKERS='1') if evaluation else self.environment
        with log_path.open('a') as log:
            log.write(f'\n--- Launch at {time.time()} ---\n')
            log.flush()
            return subprocess.Popen(command, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, pass_fds=(self.lock.fileno(),))

    def start_evaluator(self):
        if self.args.through_epoch < 5:
            return
        self.evaluation_arms = [
            arm for arm, entry in self.state['arms'].items()
            if ((arm in self.args.arms and entry['status'] != 'blocked')
                or entry['status'] in ('complete', 'eval_pending'))
        ]
        if not self.evaluation_arms:
            return
        path = self.directory / 'async-flights.log'
        cmd = self.evaluation_command() + [
            '--through-epoch', str(self.args.through_epoch), '--arms', *self.evaluation_arms,
        ]
        self.state.update(evaluation_arms=self.evaluation_arms, evaluation_log=str(path))
        self.state.pop('evaluation_error', None)
        try:
            self.evaluator = self.spawn(cmd, path, evaluation=True)
            self.state.update(evaluation_state='running', evaluator_pid=self.evaluator.pid)
        except OSError as exc:
            self.state.update(evaluation_state='failed', evaluation_error=str(exc))

    def observe_evaluator(self):
        if self.evaluator is None or self.evaluator.poll() is None:
            return
        child, self.evaluator = self.evaluator, None
        self.state.pop('evaluator_pid', None)
        self.state['evaluator_returncode'] = child.returncode
        try:
            report = read(Path(self.state['evaluation_status']))
            if not isinstance(report, dict):
                raise ValueError('Invalid independent evaluation status')
            total = len(self.evaluation_arms) * (self.args.through_epoch // 5)
            if (child.returncode or report.get('state') != 'complete'
                    or report.get('arms') != self.evaluation_arms or report.get('pid') != child.pid
                    or report.get('through_epoch') != self.args.through_epoch
                    or report.get('completed') != total or report.get('total') != total):
                reason = report.get('error') if report.get('pid') == child.pid else None
                reason = reason or f'No matching verified receipt, exit code {child.returncode}'
                raise ValueError(f'{reason}. See {self.state["evaluation_log"]}')
        except (OSError, ValueError) as exc:
            if child.returncode and self.rising_samples >= PRESSURE_SAMPLES - 1:
                self.defer_evaluation(f'Evaluator exited during sustained host swap activity. {exc}')
            else:
                self.state.update(evaluation_state='failed', evaluation_error=str(exc))
        else:
            self.state.update(evaluation_state='complete', verified_evaluations=total)
        self.save()

    def defer_evaluation(self, reason):
        if self.evaluator is not None:
            process_stop({'evaluator': self.evaluator})
            self.state['evaluator_returncode'] = self.evaluator.returncode
            self.evaluator = None
        self.state.pop('evaluator_pid', None)
        self.state.update(evaluation_state='deferred', evaluation_error=reason,
                          pressure_deferrals=self.state.get('pressure_deferrals', 0) + 1,
                          resource_event_unix=time.time())
        self.rising_samples = self.quiet_samples = 0

    def watch_memory_pressure(self, active_learners):
        deferred = self.state.get('evaluation_state') == 'deferred'
        if not active_learners or (active_learners == 1 and self.evaluator is None and not deferred):
            return
        try:
            current = swapouts()
        except (OSError, ValueError, IndexError, subprocess.CalledProcessError) as exc:
            self.rising_samples = self.quiet_samples = 0
            self.state['resource_sample_error'] = str(exc)
            return
        before, self.last_swapouts = self.last_swapouts, current
        self.state.pop('resource_sample_error', None)
        if before is None:
            return
        self.rising_samples = self.rising_samples + 1 if current > before else 0
        self.quiet_samples = self.quiet_samples + 1 if current == before else 0
        if self.rising_samples >= PRESSURE_SAMPLES:
            if self.evaluator is not None:
                self.defer_evaluation('Sustained host memory pressure. Learners are continuing without scoring.')
            elif active_learners > 1:
                raise ResourcePressureError(
                    f'Sustained host memory pressure with {active_learners} learners and no scorer. '
                    'Resume the campaign with fewer concurrent learners.')
        elif deferred and self.quiet_samples >= PRESSURE_SAMPLES:
            self.start_evaluator()

    def drain_evaluator(self):
        statuses = [entry['status'] for entry in self.state['arms'].values()]
        ready = all(status in ('complete', 'eval_pending') for status in statuses)
        self.state['training_state'] = 'weights_complete' if ready else 'partial'
        if self.state.get('evaluation_state') == 'deferred':
            self.start_evaluator()
        while self.evaluator is not None:
            self.observe_evaluator()
            if self.evaluator is not None:
                self.state['state'] = 'eval_pending'
                self.save()
                time.sleep(LIVE_POLL_SECONDS)
        if self.state['evaluation_state'] == 'complete' and self.args.through_epoch == EPOCHS:
            for arm in self.evaluation_arms:
                entry = self.state['arms'][arm]
                if entry['status'] == 'eval_pending':
                    entry['status'] = 'complete'
        if self.state['evaluation_state'] == 'failed':
            self.state['state'] = 'eval_failed'
            return False
        return True

    def find_profile(self, wave, host):
        expected = {arm: self.corrections[arm] for arm in wave}
        for path in sorted((self.args.root / 'profiles').glob('*/profile-receipt.json'), reverse=True):
            receipt = read(path)
            if (receipt.get('identity') != self.identity or receipt.get('studio') != host
                    or receipt.get('schema') != SCHEMA):
                continue
            for group in receipt['groups']:
                inputs = group['corrections_sha256']
                if (group['new_swapouts'] == 0 and group['concurrent_training_seconds'] > 0
                        and (not self.args.async_evaluations or group.get('profile_evaluation'))
                        and all(arm in inputs and inputs[arm] == expected[arm] for arm in wave)):
                    return str(path)
        extra = ' and one Stella evaluator' if self.args.async_evaluations else ''
        raise RuntimeError(f'Profile these {len(wave)} concurrent arms{extra} on this Studio boot: {", ".join(wave)}')

    def run_wave(self, wave):
        children, receipts = {}, {}
        arms = self.state['arms']
        started = time.monotonic()
        before = swapouts() if self.args.smoke else None
        barrier = None
        scorer, scorer_path, scorer_receipt = None, None, None
        if self.args.smoke and (len(wave) > 1 or self.args.async_evaluations):
            barrier = self.directory / ('barrier-' + '-'.join(wave))
            barrier.mkdir()
        try:
            if self.args.smoke and self.args.async_evaluations:
                scorer_path = barrier / 'profile-flight.json'
                command = self.evaluation_command() + [
                    '--profile-parent', str(self.args.parent), '--profile-parent-sha256', self.args.parent_sha256,
                    '--profile-output', str(scorer_path), '--profile-barrier-dir', str(barrier),
                ]
                scorer = self.spawn(command, barrier / 'profile-flight.log', evaluation=True)
            for arm in wave:
                entry = arms[arm]
                current, reason = correction_identity(self.args, arm)
                if current != self.corrections[arm]:
                    raise ValueError(reason or f'Correction data for {arm} changed before launch')
                command = self.command(arm)
                if barrier is not None:
                    command.extend(['--smoke-barrier-dir', str(barrier)])
                entry.update(status='starting', attempts=entry['attempts'] + 1, returncode=None,
                             corrections_sha256=current)
                self.save()
                child = self.spawn(command, Path(entry['log']))
                children[arm] = child
                entry.update(status='running', pid=child.pid)
                self.save()
            while children or scorer is not None:
                self.observe_evaluator()
                for arm, child in list(children.items()):
                    if child.poll() is None:
                        continue
                    entry = arms[arm]
                    entry.pop('pid', None)
                    entry['returncode'] = child.returncode
                    try:
                        if child.returncode:
                            raise RuntimeError(f'{arm} exited {child.returncode}; see {entry["log"]}')
                        output = Path(entry['output'])
                        entry_status = 'complete'
                        if self.args.smoke:
                            receipts[arm] = verified_smoke(output, arm, self.args.smoke_steps)
                        else:
                            epoch = self.verify_weights(output)
                            if not epoch:
                                raise RuntimeError(f'{arm} exited before completing epoch {self.args.through_epoch}')
                            entry_status = self.completed_arm_status(epoch)
                    except Exception as exc:
                        entry.update(status='failed', reason=str(exc))
                        raise
                    entry.update(status=entry_status)
                    del children[arm]
                if scorer is not None and scorer.poll() is not None:
                    if scorer.returncode:
                        raise RuntimeError(f'Profile evaluator exited {scorer.returncode}; see {scorer_path.parent / "profile-flight.log"}')
                    scorer_receipt = profile_flight(scorer_path)
                    scorer = None
                participants = [*wave, 'evaluator'] if self.args.async_evaluations else wave
                if barrier is not None and all((barrier / f'{name}.ready').is_file() for name in participants):
                    (barrier / 'release').touch()
                    barrier = None
                if before is not None and swapouts() != before:
                    raise RuntimeError('Host swapouts increased while running this wave')
                if not self.args.smoke:
                    self.watch_memory_pressure(len(children))
                active = bool(children) or scorer is not None
                if active and self.args.smoke and time.monotonic() - started > self.args.profile_timeout_seconds:
                    raise TimeoutError('Profile exceeded its per-wave time limit')
                self.save()
                if active:
                    time.sleep(PROFILE_POLL_SECONDS if self.args.smoke else LIVE_POLL_SECONDS)
        finally:
            process_stop(children)
            if scorer is not None:
                process_stop({'profile evaluator': scorer})
            for arm, child in children.items():
                arms[arm].pop('pid', None)
                if arms[arm]['status'] != 'failed':
                    arms[arm].update(status='interrupted', returncode=child.returncode)
            for entry in arms.values():
                if entry['status'] == 'starting':
                    entry.update(status='failed', reason='Trainer failed to start')
            self.save()
        if self.args.smoke:
            starts = [r['training_started_unix'] for r in receipts.values()]
            finishes = [r['training_finished_unix'] for r in receipts.values()]
            if scorer_receipt is not None:
                starts.append(scorer_receipt['simulation_started_unix'])
                finishes.append(scorer_receipt['simulation_finished_unix'])
            overlap = min(finishes) - max(starts)
            if overlap <= 0:
                raise RuntimeError(f'No synchronized training overlap for {", ".join(wave)}')
            if scorer_receipt is not None and not any(
                    max(max(starts), start) < min(min(finishes), finish)
                    for start, finish in scorer_receipt['policy_forward_unix']):
                raise RuntimeError('No synchronized MPS policy forward overlapped all learner loops')
            new_swapouts = swapouts() - before
            if new_swapouts:
                raise RuntimeError('Host swapouts increased during the profile')
            return dict(arms=list(wave), concurrent_training_seconds=overlap, new_swapouts=new_swapouts,
                        corrections_sha256={arm: arms[arm]['corrections_sha256'] for arm in wave},
                        smoke=receipts, profile_evaluation=str(scorer_path) if scorer_receipt else None)
        return None

    def run(self):
        self.save()
        try:
            pending = self.pending()
            waves = [pending[i:i + self.args.concurrency] for i in range(0, len(pending), self.args.concurrency)]
            host = boot_identity()
            profiles = {}
            if not self.args.smoke:
                for wave in waves:
                    if len(wave) > 1 or (self.args.async_evaluations and self.args.through_epoch >= 5):
                        receipt = self.find_profile(wave, host)
                        profiles.update(dict.fromkeys(wave, receipt))
            self.state.update(state='running', concurrency_profiles=profiles)
            self.state.pop('error', None)
            async_training = self.args.async_evaluations and not self.args.smoke
            if async_training:
                self.state['training_state'] = 'running'
                self.start_evaluator()
            self.save()
            groups = []
            for wave in waves:
                group = self.run_wave(wave)
                if self.args.smoke:
                    groups.append(group)
                    atomic(self.directory / 'profile-receipt.json',
                           dict(schema=SCHEMA, identity=self.identity, studio=host,
                                created_unix=time.time(), groups=groups))
            if async_training and not self.drain_evaluator():
                return 1
            selected = [self.state['arms'][arm]['status'] for arm in self.args.arms]
            if 'blocked' in selected:
                self.state['state'] = 'blocked'
                return 2
            statuses = selected if self.args.smoke else [entry['status'] for entry in self.state['arms'].values()]
            all_complete = all(status == 'complete' for status in statuses)
            if async_training:
                all_complete &= (self.state.get('verified_evaluations') == len(ARM_DATA) * (EPOCHS // 5))
            self.state['state'] = 'complete' if all_complete else 'partial'
            return 0
        except (KeyboardInterrupt, InterruptedError):
            self.state['state'] = 'interrupted'
            if self.args.async_evaluations and self.state['training_state'] in ('checking', 'running'):
                self.state['training_state'] = 'interrupted'
            raise
        except ResourcePressureError as exc:
            self.state.update(state='resource_pressure', error=str(exc))
            if self.args.async_evaluations:
                self.state['training_state'] = 'interrupted_resource_pressure'
            raise
        except Exception as exc:
            self.state.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            if self.args.async_evaluations and self.state['training_state'] in ('checking', 'running'):
                self.state['training_state'] = 'failed'
            raise
        finally:
            if self.evaluator is not None:
                process_stop({'evaluator': self.evaluator})
                self.state.update(evaluation_state='interrupted', evaluator_returncode=self.evaluator.returncode)
                self.state.pop('evaluator_pid', None)
            self.save()


def interrupt(signum, _frame):
    raise InterruptedError(f'Received signal {signum}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'data', 'catalog', 'bridge', 'vocabulary', 'parent', 'jitter-manifest', 'recovery-manifest'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--parent-sha256', required=True)
    parser.add_argument('--concurrency', type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument('--arms', nargs='+', choices=tuple(ARM_DATA), default=tuple(ARM_DATA))
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--chunk-size', type=int, default=32)
    parser.add_argument('--eval-workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--async-evaluations', action='store_true',
                        help='Run one independent MPS + Stella evaluation worker alongside learning')
    parser.add_argument('--through-epoch', type=int, choices=range(1, EPOCHS + 1), default=EPOCHS,
                        metavar='1..50', help='Stop at a verified epoch on the unchanged 50-epoch schedule')
    parser.add_argument('--smoke', action='store_true', help='Run bounded MPS profiling in a separate directory')
    parser.add_argument('--smoke-steps', type=int, default=4)
    parser.add_argument('--profile-timeout-seconds', type=int, default=900)
    args = parser.parse_args(argv)
    if sys.platform != 'darwin':
        parser.error('This campaign requires Studio MPS on macOS')
    if (not re.fullmatch(r'[0-9a-f]{64}', args.parent_sha256)
            or min(args.batch_size, args.chunk_size, args.smoke_steps, args.profile_timeout_seconds) < 1
            or len(set(args.arms)) != len(args.arms)):
        parser.error('Require a lowercase SHA-256, positive sizes and time limit, and unique arms')
    if args.smoke and args.through_epoch != EPOCHS:
        parser.error('--through-epoch controls durable training stages and cannot be combined with --smoke')
    if args.async_evaluations and args.eval_workers != 1:
        parser.error('Asynchronous evaluation uses one simulator worker')
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.root.is_relative_to(Path('/Volumes')):
        parser.error('Campaign state and active checkpoints require local Studio storage')
    args.root.mkdir(parents=True, exist_ok=True)
    previous_handler = signal.signal(signal.SIGTERM, interrupt)
    try:
        with exclusive(args.root / 'campaign.lock') as lock:
            identity = base_identity(args)
            directory = args.root
            if args.smoke:
                directory = args.root / 'profiles' / f'profile-{time.time_ns()}'
                directory.mkdir(parents=True)
            return Campaign(args, directory, identity, lock).run()
    finally:
        signal.signal(signal.SIGTERM, previous_handler)


if __name__ == '__main__':
    sys.exit(main())
