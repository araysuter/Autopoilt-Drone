import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def launcher():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'campaign' / 'simulator-gps-run.py'
    spec = importlib.util.spec_from_file_location('simulator_gps_run', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train_command(launcher, root):
    keys = ('data', 'catalog', 'bridge', 'vocabulary', 'parent', 'gps_dataset',
            'jitter_manifest', 'recovery_manifest')
    paths = {key: root / key for key in keys}
    train, _ = launcher.commands({'parent_sha256': 'parent'}, paths, root)
    return train


@pytest.mark.parametrize('has_stale_pointer', (False, True))
def test_resume_checkpoint_published_before_latest(launcher, tmp_path, has_stale_pointer):
    run = tmp_path / 'runs' / 'combined'
    run.mkdir(parents=True)
    (run / 'status.json').write_text('{"stage":"validation"}')
    epoch = 1
    if has_stale_pointer:
        previous = run / 'epoch-001.pt'
        previous.touch()
        (run / 'latest.json').write_text(json.dumps({'path': str(previous)}))
        epoch = 2
    checkpoint = run / f'epoch-{epoch:03d}.pt'
    checkpoint.touch()
    checkpoint.with_suffix('.pending.json').touch()

    command = train_command(launcher, tmp_path)

    assert command[command.index('--resume') + 1] == str(checkpoint)
    assert '--restart-before-first-epoch' not in command


def test_resume_pre_epoch_restart_ignores_unpublished_temp_checkpoint(launcher, tmp_path):
    run = tmp_path / 'runs' / 'combined'
    run.mkdir(parents=True)
    (run / 'status.json').write_text('{"stage":"validation"}')
    (run / 'epoch-001.tmp').touch()
    (run / 'epoch-001.pending.json').touch()

    command = train_command(launcher, tmp_path)

    assert '--restart-before-first-epoch' in command
    assert '--resume' not in command


def test_completed_resume_reconciles_missing_job_without_retraining(launcher, tmp_path, monkeypatch):
    import sys

    run = tmp_path / 'runs' / 'combined'
    run.mkdir(parents=True)
    (run / 'status.json').write_text('{"stage":"weights_complete","last_complete_epoch":150}')
    (run / 'identity.json').write_text('{"total_epochs":150}')
    checkpoint = run / 'epoch-150.pt'
    checkpoint.write_bytes(b'completed weights')
    checkpoint.with_suffix('.json').write_text('{}')
    job = run / 'recovered-job'
    args = {'parent_sha256': 'test', 'epochs': 150}
    keys = ('data', 'catalog', 'bridge', 'vocabulary', 'parent', 'gps_dataset', 'jitter_manifest', 'recovery_manifest')
    paths = {key: tmp_path / key for key in keys}
    real_commands = launcher.commands

    def fixture_processes(config, paths, root):
        trainer, worker = real_commands(config, paths, root)
        assert trainer[trainer.index('--resume') + 1] == str(checkpoint)
        assert worker[worker.index('--through-epoch') + 1] == '150'
        repair = 'from pathlib import Path; import sys; Path(sys.argv[1]).touch(exist_ok=True)'
        consume = ('from pathlib import Path\nimport sys, time\n'
                   'for _ in range(100):\n if Path(sys.argv[1]).exists(): break\n time.sleep(.02)\n'
                   'else: raise SystemExit(1)')
        return ([sys.executable, '-c', repair, str(job)], [sys.executable, '-c', consume, str(job)])

    monkeypatch.setattr(launcher, 'commands', fixture_processes)
    for _ in range(2):
        launcher.run_training(args, paths, tmp_path, None)
        assert job.exists() and checkpoint.read_bytes() == b'completed weights'
    with pytest.raises(ValueError, match='different horizon'):
        launcher.run_training(dict(args, epochs=50), paths, tmp_path, None)
    checkpoint.unlink()
    with pytest.raises(ValueError, match='missing terminal'):
        launcher.run_training(args, paths, tmp_path, None)


def test_failed_worker_interrupts_ongoing_learner(launcher, tmp_path, monkeypatch):
    import sys

    learner = [sys.executable, '-c', 'import time; time.sleep(30); raise SystemExit(99)']
    worker = [sys.executable, '-c', 'raise SystemExit(9)']
    monkeypatch.setattr(launcher, 'commands', lambda *unused: (learner, worker))
    with pytest.raises(RuntimeError, match='Flight evaluation failed'):
        launcher.run_training({}, {}, tmp_path, None)
