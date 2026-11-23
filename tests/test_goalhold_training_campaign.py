"""Exercise scheduler state transitions with fixture artifacts and subprocesses."""

import importlib.util
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest


script = Path(__file__).resolve().parents[1] / 'scripts/campaign/run-goalhold-training-campaign.py'
spec = importlib.util.spec_from_file_location('goalhold_training_campaign', script)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def correction(path, kind):
    queue.atomic(path, dict(kind=kind, schema=queue.CORRECTION_CONTRACT,
                            status='complete', episodes=[{'route_id': 'train-a'}]))


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, 'boot_identity', lambda: {'host': 'fixture', 'boot': 'test'})
    monkeypatch.setattr(queue, 'swapouts', lambda: 0)
    monkeypatch.setattr(queue, 'LIVE_POLL_SECONDS', .01)
    monkeypatch.setattr(queue, 'PROFILE_POLL_SECONDS', .01)
    root = tmp_path / 'campaign'
    root.mkdir()
    args = SimpleNamespace(root=root, arms=tuple(queue.ARM_DATA), smoke=False,
                           concurrency=1, through_epoch=50, batch_size=4, chunk_size=32,
                           eval_workers=1, smoke_steps=4, profile_timeout_seconds=3,
                           async_evaluations=False,
                           parent_sha256='a' * 64,
                           jitter_manifest=tmp_path / 'jitter.json', recovery_manifest=tmp_path / 'recovery.json')
    for name in ('data', 'catalog', 'bridge', 'vocabulary', 'parent'):
        setattr(args, name, tmp_path / name)
    correction(args.jitter_manifest, 'jitter')
    with queue.exclusive(root / 'campaign.lock') as lock:
        yield args, lock


def fixture_stage(output, epoch, *, full60=True):
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / f'epoch-{epoch:03d}.pt'
    checkpoint.write_bytes(b'test fixture')
    receipt = dict(epoch=epoch, checkpoint_sha256=queue.digest(checkpoint))
    queue.atomic(checkpoint.with_suffix('.json'), receipt)
    queue.atomic(output / 'latest.json', receipt)
    queue.atomic(output / 'status.json', dict(stage='complete' if epoch == 50 else 'stage_complete',
                                             simulator_only=True, device='mps', last_complete_epoch=epoch))
    if full60:
        queue.atomic(output / f'evaluation-{epoch:03d}.json',
                     dict(**receipt, registration=queue.REGISTRATION, teacher_used=False, complete=True,
                          flights=[{'episode_id': i} for i in range(60)]))


def test_missing_recovery_does_not_block_control_or_jitter(campaign, monkeypatch):
    args, lock = campaign
    scheduler = queue.Campaign(args, args.root, {}, lock)
    executed = []

    def wave(arms):
        assert len(arms) == 1
        arm = arms[0]
        executed.append(arm)
        scheduler.state['arms'][arm]['status'] = 'complete'

    monkeypatch.setattr(scheduler, 'run_wave', wave)
    assert scheduler.run() == 2
    assert executed == ['control', 'jitter']
    status = queue.read(args.root / 'status.json')
    assert status['state'] == 'blocked'
    assert status['arms']['recovery']['status'] == status['arms']['combined']['status'] == 'blocked'


def test_stage_resume_uses_same_arm_checkpoint(campaign):
    args, lock = campaign
    args.arms = ['control']
    args.through_epoch = 1
    scheduler = queue.Campaign(args, args.root, {}, lock)
    arm = scheduler.state['arms']['control']
    output = Path(arm['output'])
    fixture_stage(output, 1, full60=False)
    arm.update(attempts=1, corrections_sha256={})
    assert scheduler.pending() == []
    assert arm['status'] == 'staged'
    scheduler.save()

    args.through_epoch = 50
    resumed = queue.Campaign(args, args.root, {}, lock)
    assert resumed.pending() == ['control']
    command = resumed.command('control')
    assert command[command.index('--epochs') + 1] == '50'
    assert command[command.index('--resume') + 1] == str(output / 'epoch-001.pt')
    assert '--recovery-manifest' not in command and '--jitter-manifest' not in command


def test_final_completion_requires_matching_full60(campaign):
    args, _lock = campaign
    output = args.root / 'run'
    fixture_stage(output, 50, full60=False)
    with pytest.raises(ValueError, match='final Full60'):
        queue.verified_stage(output, 50)
    fixture_stage(output, 50)
    assert queue.verified_stage(output, 50) == 50
    (output / 'epoch-050.pt').write_bytes(b'damaged checkpoint')
    with pytest.raises(ValueError, match='SHA-256 differs'):
        queue.verified_stage(output, 50)


def test_parallel_requires_exact_profile_and_propagates_worker_failure(campaign, monkeypatch):
    args, lock = campaign
    args.arms, args.concurrency = ['control', 'jitter'], 2
    scheduler = queue.Campaign(args, args.root, {'model': 'fixture'}, lock)
    with pytest.raises(RuntimeError, match='Profile these 2'):
        scheduler.run()
    profile = args.root / 'profiles' / 'fixture'
    profile.mkdir(parents=True)
    queue.atomic(profile / 'profile-receipt.json',
                 dict(schema=queue.SCHEMA, studio=queue.boot_identity(), identity=scheduler.identity,
                      groups=[dict(new_swapouts=0, concurrent_training_seconds=1,
                                   corrections_sha256=dict(control={}, jitter=queue.correction_identity(args, 'jitter')[0]))]))
    commands = {
        'control': [sys.executable, '-c', 'import sys; sys.exit(9)'],
        'jitter': [sys.executable, '-c', 'import time; time.sleep(120)'],
    }
    monkeypatch.setattr(scheduler, 'command', commands.__getitem__)
    with pytest.raises(RuntimeError, match='control exited 9'):
        scheduler.run()
    status = queue.read(args.root / 'status.json')
    assert status['state'] == 'failed'
    assert status['arms']['control']['status'] == 'failed'
    assert status['arms']['jitter']['status'] == 'interrupted'
    assert status['arms']['jitter']['returncode'] == -signal.SIGTERM


@pytest.mark.parametrize('with_evaluator', [False, True])
def test_profile_releases_both_workers_and_binds_exact_correction_manifest(campaign, monkeypatch, with_evaluator):
    args, lock = campaign
    args.arms, args.concurrency, args.smoke = ['control', 'jitter'], 2, True
    args.async_evaluations = with_evaluator
    profile = args.root / 'profiles' / 'fixture'
    profile.mkdir(parents=True)
    worker = profile / 'fixture-worker.py'
    worker.write_text("""
import json
from pathlib import Path
import sys
import time

arm, output_path, _, barrier_path = sys.argv[1:]
output, barrier = Path(output_path), Path(barrier_path)
output.mkdir(parents=True)
if arm == 'jitter':
    time.sleep(.15)
(barrier / (arm + '.ready')).touch()
while not (barrier / 'release').exists():
    time.sleep(.01)
started = time.time()
(barrier / (arm + '.entered')).touch()
while not all((barrier / (name + '.entered')).exists() for name in ('control', 'jitter')):
    time.sleep(.01)
if (barrier / 'evaluator.ready').exists():
    while not (barrier / 'forward-finished').exists():
        time.sleep(.01)
frames = {'original': 512} if arm == 'control' else {'original': 384, 'jitter': 128}
receipt = dict(arm=arm, device='mps', completed_updates=4, supervised_frames=512, weighted_mse=.2,
               frames_by_source=frames,
               training_started_unix=started, training_finished_unix=time.time())
(output / 'smoke.json').write_text(json.dumps(receipt))
(output / 'status.json').write_text(json.dumps({'stage': 'smoke_complete'}))
""")
    scheduler = queue.Campaign(args, profile, {'model': 'fixture'}, lock)
    monkeypatch.setattr(scheduler, 'command', lambda arm: [
        sys.executable, str(worker), arm, str(profile / 'runs' / arm)
    ])
    scorer = profile / 'fixture-scorer.py'
    scorer.write_text("""
import argparse
import json
from pathlib import Path
import time

p = argparse.ArgumentParser()
p.add_argument('--profile-parent')
p.add_argument('--profile-parent-sha256')
p.add_argument('--profile-output', type=Path)
p.add_argument('--profile-barrier-dir', type=Path)
args = p.parse_args()
barrier = args.profile_barrier_dir
(barrier / 'evaluator.ready').touch()
while not (barrier / 'release').exists():
    time.sleep(.01)
started = time.time()
while not all((barrier / (name + '.entered')).exists() for name in ('control', 'jitter')):
    time.sleep(.01)
fw_start = time.time()
time.sleep(.02)
fw_stop = time.time()
(barrier / 'forward-finished').touch()
receipt = dict(device='mps', flight={'status': 'timeout'}, policy_forward_unix=[[fw_start, fw_stop]],
               simulation_started_unix=started, simulation_finished_unix=time.time())
args.profile_output.write_text(json.dumps(receipt))
""")
    monkeypatch.setattr(scheduler, 'evaluation_command', lambda: [sys.executable, str(scorer)])
    assert scheduler.run() == 0
    receipt = queue.read(profile / 'profile-receipt.json')
    assert receipt['groups'][0]['concurrent_training_seconds'] > 0
    assert receipt['groups'][0]['new_swapouts'] == 0
    assert bool(receipt['groups'][0]['profile_evaluation']) == with_evaluator

    args.smoke = False
    production = queue.Campaign(args, args.root, scheduler.identity, lock)
    assert production.pending() == ['control', 'jitter']
    assert production.find_profile(args.arms, queue.boot_identity()) == str(profile / 'profile-receipt.json')
    queue.atomic(args.jitter_manifest, dict(kind='jitter', schema=queue.CORRECTION_CONTRACT,
                                           status='complete', episodes=[{'route_id': 'train-other'}]))
    production.pending()
    with pytest.raises(RuntimeError, match='Profile these 2'):
        production.find_profile(args.arms, queue.boot_identity())


def test_collector_revision_only_changes_treatment_identity(campaign, tmp_path, monkeypatch):
    args, _lock = campaign
    source = tmp_path / 'source'
    modules = source / 'drone_nav'
    modules.mkdir(parents=True)
    monkeypatch.setattr(queue, 'SOURCE', source)
    for name in queue.SHARED_TRAINING_FILES:
        (modules / name).write_text('shared fixture source')
    for path in (args.catalog, args.bridge, args.vocabulary, args.parent):
        path.write_bytes(b'fixture')
    args.parent_sha256 = queue.digest(args.parent)
    for split, count in queue.SPLIT_COUNTS.items():
        (args.data / split).mkdir(parents=True)
        queue.atomic(args.data / split / 'manifest.json', dict(schema=queue.DATA_CONTRACT, split=split,
                     status='complete', episodes=[{}] * count))
    before = queue.base_identity(args)
    assert queue.correction_identity(args, 'control') == ({}, None)

    collector = modules / 'real_slam_corrections.py'
    collector.write_text('original collector source')
    old = queue.correction_identity(args, 'jitter')[0]
    collector.write_text('qualified replacement collector source')
    (modules / 'repair_finalist_audit.py').write_text('unrelated finalist script')
    new = queue.correction_identity(args, 'jitter')[0]
    assert old['collector_source'] != new['collector_source']
    assert old['jitter'] == new['jitter']
    assert queue.base_identity(args) == before


def test_async_weights_require_all_job_registrations_but_no_flight_results(campaign):
    args, _lock = campaign
    output = args.root / 'runs' / 'control'
    fixture_stage(output, 50, full60=False)
    status = queue.read(output / 'status.json')
    queue.atomic(output / 'status.json', dict(status, stage='weights_complete'))
    assert queue.verified_stage(output, 50, async_evaluations=True) is None
    jobs = output / 'evaluation-jobs'
    jobs.mkdir()
    for epoch in range(5, 51, 5):
        path = output / f'epoch-{epoch:03d}.pt'
        path.write_bytes(f'epoch {epoch}'.encode())
        receipt = dict(epoch=epoch, checkpoint_sha256=queue.digest(path))
        queue.atomic(path.with_suffix('.json'), receipt)
        queue.atomic(jobs / f'epoch-{epoch:03d}.json',
                     dict(**receipt, schema='stella-repair-full60-job-v1', registration=queue.REGISTRATION,
                          arm='control', run_root=str(output), path=str(path),
                          receipt_sha256=queue.digest(path.with_suffix('.json'))))
    queue.atomic(output / 'latest.json', receipt)
    assert queue.verified_stage(output, 50, async_evaluations=True) == 50


@pytest.mark.parametrize('evaluator_exit', [0, 9])
def test_async_evaluator_never_serializes_waves_or_cancels_learners(campaign, monkeypatch, evaluator_exit):
    args, lock = campaign
    args.async_evaluations = True
    args.concurrency = 2
    correction(args.recovery_manifest, 'recovery')
    scheduler = queue.Campaign(args, args.root, {}, lock)
    monkeypatch.setattr(scheduler, 'find_profile', lambda wave, host: 'matching fixture profile')
    worker = args.root / 'evaluator.py'
    worker.write_text("""
import argparse
import json
import os
from pathlib import Path
import time

p = argparse.ArgumentParser()
p.add_argument('root', type=Path)
p.add_argument('exit_code', type=int)
p.add_argument('--through-epoch', type=int)
p.add_argument('--arms', nargs='+')
args = p.parse_args()
if args.exit_code:
    raise SystemExit(args.exit_code)
while not all((args.root / 'runs' / arm / 'fixture-trained').exists() for arm in args.arms):
    time.sleep(.01)
time.sleep(.20)
total = len(args.arms) * (args.through_epoch // 5)
report = dict(state='complete', pid=os.getpid(), arms=args.arms,
              through_epoch=args.through_epoch, total=total, completed=total)
(args.root / 'async-flights.json').write_text(json.dumps(report))
""")
    monkeypatch.setattr(scheduler, 'evaluation_command',
                        lambda: [sys.executable, str(worker), str(args.root), str(evaluator_exit)])
    learner = args.root / 'learner.py'
    learner.write_text("""
from pathlib import Path
import sys
import time

root = Path(sys.argv[1])
root.mkdir(parents=True)
time.sleep(.10)
(root / 'fixture-trained').touch()
""")
    monkeypatch.setattr(scheduler, 'command',
                        lambda arm: [sys.executable, str(learner), str(args.root / 'runs' / arm)])
    monkeypatch.setattr(scheduler, 'verify_weights',
                        lambda output: 50 if (output / 'fixture-trained').is_file() else None)
    assert scheduler.run() == (1 if evaluator_exit else 0)
    result = queue.read(args.root / 'status.json')
    assert result['training_state'] == 'weights_complete'
    assert all((args.root / 'runs' / arm / 'fixture-trained').exists() for arm in queue.ARM_DATA)
    if evaluator_exit:
        assert result['state'] == 'eval_failed'
        assert result['evaluation_state'] == 'failed'
        assert all(arm['status'] == 'eval_pending' for arm in result['arms'].values())
    else:
        assert result['state'] == 'complete'
        assert result['evaluation_state'] == 'complete'
        assert result['verified_evaluations'] == 40


def test_live_swap_pressure_defers_only_evaluator_then_restarts_it(campaign, monkeypatch):
    args, lock = campaign
    args.async_evaluations = True
    scheduler = queue.Campaign(args, args.root, {}, lock)
    worker = SimpleNamespace(pid=123, returncode=-signal.SIGTERM)
    scheduler.evaluator = worker
    samples = iter([100, 101, 101, 102, 103, 104, 104, 104, 104])
    monkeypatch.setattr(queue, 'swapouts', lambda: next(samples))
    stopped, restarted = [], []
    monkeypatch.setattr(queue, 'process_stop', lambda children: stopped.append(children))
    monkeypatch.setattr(scheduler, 'start_evaluator', lambda: restarted.append(True))

    for _ in range(5):
        scheduler.watch_memory_pressure(4)
    assert not stopped
    scheduler.watch_memory_pressure(4)
    assert stopped == [{'evaluator': worker}]
    assert scheduler.state['evaluation_state'] == 'deferred'
    assert scheduler.evaluator is None
    for _ in range(3):
        scheduler.watch_memory_pressure(4)
    assert restarted == [True]


def test_sustained_pressure_without_evaluator_requests_narrower_wave(campaign, monkeypatch):
    args, lock = campaign
    scheduler = queue.Campaign(args, args.root, {}, lock)
    samples = iter([100, 101, 102, 103])
    monkeypatch.setattr(queue, 'swapouts', lambda: next(samples))
    for _ in range(3):
        scheduler.watch_memory_pressure(4)
    with pytest.raises(queue.ResourcePressureError, match='memory pressure'):
        scheduler.watch_memory_pressure(4)
