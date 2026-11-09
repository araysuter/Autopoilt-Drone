"""Serialized, bounded twelve-hour simulator-only Studio MPS experiment queue."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

PARENT_SHA = 'ddd85913bd4b46b014dc05872fd437a24425f37d97642866e9d93db6e33f1fd2'
ARMS = ('control', 'vision_lr', 'recovery_data', 'throttle_loss')
WALL_SECONDS = 43200
REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))


def finite_tree(value):
    if isinstance(value, dict):
        return all(finite_tree(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(v) for v in value)
    return not isinstance(value, (int, float)) or math.isfinite(value)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n')
    temporary.replace(path)


class Sweep:
    def __init__(self, args):
        self.args = args
        self.root = args.root.resolve()
        if self.root.is_relative_to(Path('/Volumes')):
            raise ValueError('Active sweep must be local')
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root/'.coordinator.lock').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.state_path = self.root/'sweep.json'
        now = time.time()
        self.state = read(self.state_path) if self.state_path.exists() else dict(
            schema='levit-single-factor-sweep-v1', started=now, deadline=now+WALL_SECONDS,
            arms={arm: 'queued' for arm in ARMS}, parent_epoch=76, parent_sha256=PARENT_SHA,
            simulator_only=True, device='mps', target_epochs=25)
        if self.state.get('parent_sha256') != PARENT_SHA or self.state.get('parent_epoch') != 76:
            raise ValueError('Existing sweep parent differs')
        self.deadline = time.monotonic()+max(0, self.state['deadline']-now)
        self.save(phase='verifying', active_arm=None)
        (self.root/'logs').mkdir(exist_ok=True)
        (self.root/'evaluations').mkdir(exist_ok=True)
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
        os.environ['PYTHONPATH'] = str(REPOSITORY)+os.pathsep+os.environ.get('PYTHONPATH', '')

    def remaining(self):
        return max(0., self.deadline-time.monotonic())

    def save(self, **updates):
        self.state.update(updates)
        self.state['updated'] = time.time()
        self.state['remaining_seconds'] = self.remaining()
        atomic(self.state_path, self.state)

    def child(self, label, module, flags, cap, *, training=False):
        available = min(cap, int(self.remaining())-15)
        if available < (300 if training else 5):
            raise TimeoutError('Insufficient remaining sweep budget')
        # Trainer guard saves only complete epochs and stops 60s before this cap.
        wall_flag = '--wall-seconds' if module != 'drone_nav.levit_sweep_evaluate' else '--max-wall-seconds'
        cmd = [sys.executable, '-m', module, *map(str, flags), wall_flag, str(available)]
        self.save(child=label)
        log = self.root/'logs'/(label+'.log')
        with log.open('ab') as stream:
            process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                       env=os.environ.copy(), start_new_session=True)
            self.save(child_pid=process.pid)
            deadline = time.monotonic()+available
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(min(5., max(.01, deadline-time.monotonic())))
                self.save()
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
                code = 124
            else:
                code = process.returncode
        self.save(child=None, child_pid=None, last_child=dict(label=label, returncode=code))
        return code

    def latest(self, arm):
        directory = self.root/arm
        pairs = []
        for metadata in directory.glob('epoch-*.json'):
            record = read(metadata)
            path = metadata.with_suffix('.pt')
            if not path.is_file() or digest(path) != record['checkpoint_sha256'] or not record.get('nas_verified'):
                raise ValueError('Checkpoint/epoch record verification failed')
            if not finite_tree(record.get('metrics', {})) or record.get('new_swapouts') != 0:
                raise ValueError('Epoch metrics nonfinite or new swapouts recorded')
            mirror = self.args.nas_root/arm/path.name
            if not mirror.is_file() or digest(mirror) != record['checkpoint_sha256']:
                raise ValueError('Mounted NAS checkpoint verification failed')
            pairs.append((record['epoch'], path))
        return max(pairs, default=(0, None))

    def mirror(self):
        # Never create a local substitute for a missing mount.
        from drone_nav.levit_training import mount_check
        mount_check()
        base = self.args.nas_root.resolve()
        if not base.is_relative_to(Path('/Volumes/ML_Checkpoints/drone-model').resolve()):
            raise ValueError('NAS archive must be below verified drone-model mount')
        for source in sorted(self.root.rglob('*')):
            if self.remaining() < 10:
                return False
            if source.is_symlink() or not source.is_file() or source.name.endswith(('.lock','.tmp','.partial')):
                continue
            target = base/source.relative_to(self.root)
            checksum = digest(source)
            if target.is_file() and digest(target) == checksum:
                continue
            mount_check()
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name+'.partial')
            with source.open('rb') as incoming, partial.open('wb') as outgoing:
                while True:
                    if self.remaining() < 5:
                        return False
                    block = incoming.read(8 << 20)
                    if not block:
                        break
                    outgoing.write(block)
            if digest(partial) != checksum:
                raise RuntimeError('NAS artifact mirror differs')
            partial.replace(target)
        return True

    def train(self, arm, target):
        epoch, resume = self.latest(arm)
        if epoch >= target:
            return
        self.state['arms'][arm] = 'training'
        self.save(phase='training', active_arm=arm)
        flags = ['--data', self.args.data, '--initial', self.args.initial,
                 '--output', self.root/arm, '--nas', self.args.nas_root/arm,
                 '--epochs', target, '--vision-lr', '3e-5' if arm == 'vision_lr' else '1e-5',
                 '--action-weights', 1, 1, 1, 4 if arm == 'throttle_loss' else 1]
        if resume:
            flags += ['--resume', resume]
        if arm == 'recovery_data':
            flags += ['--recovery-data', self.recovery_manifest]
        code = self.child(f'{arm}-to-{target:03d}', 'drone_nav.levit_sweep_training', flags, 3600, training=True)
        if code or self.latest(arm)[0] < target:
            self.state['arms'][arm] = 'stopped'
            self.save(phase='stopped-training', active_arm=arm)
            raise RuntimeError(f'Training queue stopped: {arm}, returncode {code}; last complete epoch preserved')
        self.state['arms'][arm] = 'complete' if target == 25 else 'waiting'
        self.save()

    def evaluation(self, checkpoint, label, *, expert=False):
        output = self.root/'evaluations'/(label+'.json')
        suite = 'recovery' if expert else ('all' if self.state.get('recovery_qualified') else 'nav')
        if output.exists():
            value = read(output)
            if not value.get('complete'):
                return value
            if not expert and value.get('checkpoint_sha256') != digest(checkpoint):
                raise ValueError('Existing evaluation checkpoint differs')
            return value
        flags = ['--output', output, '--suite', suite]
        if expert:
            flags += ['--expert']
        else:
            flags += ['--checkpoint', checkpoint, '--device', 'mps']
            if suite == 'all':
                flags += ['--recovery-preflight', self.preflight]
        code = self.child(label, 'drone_nav.levit_sweep_evaluate', flags, 1800)
        return read(output) if output.exists() else dict(complete=False, returncode=code)

    def run(self):
        if digest(self.args.initial) != PARENT_SHA:
            raise ValueError('Original epoch76 checkpoint SHA256 differs')
        from drone_nav.levit_training import mount_check
        mount_check()
        import torch
        if not torch.backends.mps.is_available():
            raise RuntimeError('Studio MPS required')
        self.recovery_manifest = self.root/'recovery-collection'/'manifest.json'
        self.preflight = self.root/'evaluations'/'expert-recovery-preflight.json'
        # Adopt a manually completed qualification only after hashes and parent
        # identity checks. The trainer additionally enforces exact resume identity.
        epoch, checkpoint = self.latest('control')
        if epoch:
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            if saved.get('identity',{}).get('initial_sha256') != PARENT_SHA:
                raise ValueError('Existing control qualification parent differs')
            del saved
        else:
            self.train('control', 1)
        self.save(phase='collecting-recovery', active_arm=None)
        if not self.recovery_manifest.exists():
            code = self.child('recovery-collection', 'drone_nav.levit_recovery_collection',
                ['--output', self.recovery_manifest.parent, '--checkpoint', self.args.initial,
                 '--checkpoint-sha256', PARENT_SHA, '--reservations', self.args.reservations], 900)
            self.state['recovery_collection_returncode'] = code
        try:
            from drone_nav.levit_recovery_collection import validate_manifest
            validate_manifest(self.recovery_manifest, require_complete=True)
            self.state['recovery_data_available'] = True
        except (OSError, ValueError, KeyError) as exc:
            self.state['recovery_data_available'] = False
            self.state['arms']['recovery_data'] = 'blocked-incomplete-recovery-data'
            self.state['recovery_data_reason'] = str(exc)
        self.save(phase='expert-recovery-preflight')
        result = self.evaluation(None, 'expert-recovery-preflight', expert=True)
        from drone_nav.levit_sweep_evaluate import validate_preflight
        try:
            validate_preflight(result)
            self.state['recovery_qualified'] = True
        except (ValueError, KeyError) as exc:
            self.state['recovery_qualified'] = False
            self.state['recovery_qualification_reason'] = str(exc)
        self.save(phase='parent-evaluation')
        parent = self.evaluation(self.args.initial, 'parent-epoch076')
        self.state['parent_scores'] = self.scores(parent)
        self.save()
        self.mirror()
        for target in (5, 10, 15, 20, 25):
            for arm in ARMS:
                if arm == 'recovery_data' and not self.state['recovery_data_available']:
                    continue
                self.train(arm, target)
                if target in (5, 15, 25):
                    self.save(phase='evaluation', active_arm=arm)
                    result = self.evaluation(self.latest(arm)[1], f'{arm}-epoch{target:03d}')
                    atomic(self.root/arm/'latest_scores.json', dict(epoch=target, **self.scores(result)))
                self.mirror()
        complete = all(self.latest(arm)[0] >= 25 for arm in ARMS)
        self.save(phase='complete' if complete else 'complete-with-blocked-arm', active_arm=None)
        self.mirror()

    @staticmethod
    def scores(value):
        return dict(navigation=value.get('navigation_score'), recovery=value.get('recovery_score'),
                    composite=value.get('composite_score'), complete=value.get('complete', False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root','data','initial','nas-root','reservations'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args(argv)
    args.nas_root = args.nas_root.resolve()
    sweep = Sweep(args)
    try:
        sweep.run()
    except TimeoutError as exc:
        sweep.save(phase='budget-exhausted', active_arm=None, reason=str(exc))
        return 2
    except Exception as exc:
        sweep.save(phase='stopped', reason=str(exc))
        raise
    finally:
        fcntl.flock(sweep.lock, fcntl.LOCK_UN)
        sweep.lock.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
