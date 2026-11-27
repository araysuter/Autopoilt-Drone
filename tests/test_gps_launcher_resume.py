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
