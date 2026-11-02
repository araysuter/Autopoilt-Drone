"""Experiment orchestration checks; subprocesses never train or simulate."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from drone_nav import experiment


def option(command, name):
    return command[command.index(name) + 1]


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('batch_size', [64, 256])
@pytest.mark.parametrize('environment', ['wall', 'mixed'])
def test_selects_better_warm_checkpoint_and_keeps_seed_sets_separate(tmp_path, monkeypatch, device, batch_size, environment):
    commands = []
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK', raising=False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)

    class CompletedChild:
        returncode = 0

        def __init__(self, command, **kwargs):
            commands.append(command)
            kind = command[3]
            if kind == 'collect':
                seed = int(option(command, '--start-seed'))
                np.savez_compressed(option(command, '--output'),
                    frames=np.zeros((1, 4, 96, 96, 3), dtype=np.uint8),
                    state=np.zeros((1, 13), dtype=np.float32),
                    actions=np.zeros((1, 4), dtype=np.float32), scene_seeds=np.array([seed]),
                    timestamps=np.zeros(1), frame_times=np.zeros((1, 4)), episode_steps=np.zeros(1))
            elif kind == 'train':
                folder = Path(option(command, '--run-dir'))
                folder.mkdir()
                (folder / 'best.pt').write_bytes(b'mocked checkpoint; never loaded')
            elif kind == 'evaluate':
                output = Path(option(command, '--output'))
                success = 0. if output.name == 'final-development.json' else 1.
                output.write_text(json.dumps({'summary': {'normal': {
                    'success': success, 'collision': 1. - success,
                    'out_of_bounds': 0., 'distance': 4. * (1. - success)}}}))
            else:
                raise AssertionError(f'Unexpected subprocess {command}')

        def poll(self):
            return self.returncode

    monkeypatch.setattr(experiment.subprocess, 'Popen', CompletedChild)
    run = tmp_path / 'run'
    assert experiment.main(['--run-dir', str(run), '--allow-local-smoke',
                            '--max-seconds', '180', '--device', device,
                            '--batch-size', str(batch_size), '--environment', environment]) == 0
    selection = json.loads((run / 'selection.json').read_text())
    assert selection['selected_checkpoint'] == str(run / 'warm' / 'best.pt')
    assert json.loads((run / 'experiment.json').read_text())['status'] == 'complete'
    assert all(option(command, '--device') == device for command in commands)
    collections = [command for command in commands if command[3] == 'collect']
    assert [int(option(command, '--start-seed')) for command in collections] == [0, 1000, 2000]
    assert option(collections[-1], '--policy') == str(run / 'warm' / 'best.pt')
    assert option(collections[-1], '--teacher-probability') == '.5'
    evaluations = [command for command in commands if command[3] == 'evaluate']
    assert all(option(command, '--environment') == environment for command in collections + evaluations)
    assert [int(option(command, '--start-seed')) for command in evaluations] == [10000, 10000, 30000]
    assert option(evaluations[-1], '--checkpoint') == selection['selected_checkpoint']
    training = [command for command in commands if command[3] == 'train']
    assert all(option(command, '--eval-dataset') == str(run / 'validation.npz') for command in training)
    assert len(training) == 2
    assert all(option(command, '--batch-size') == str(batch_size) for command in training)
    assert option(training[-1], '--initialize') == str(run / 'warm' / 'best.pt')
    with np.load(run / 'combined.npz') as combined, np.load(run / 'validation.npz') as validation:
        assert set(combined['scene_seeds']) == {0, 2000}
        assert set(combined['scene_seeds']).isdisjoint(validation['scene_seeds'])


def test_requires_nas_before_starting_experiment(tmp_path, capsys):
    with pytest.raises(SystemExit, match='2'):
        experiment.main(['--run-dir', str(tmp_path / 'run')])
    assert '--nas-root is required' in capsys.readouterr().err
    assert not (tmp_path / 'run').exists()


def test_rejects_memory_budget_before_starting_experiment(tmp_path, capsys):
    with pytest.raises(SystemExit, match='2'):
        experiment.main(['--run-dir', str(tmp_path / 'run'), '--allow-local-smoke',
                         '--max-seconds', '180', '--train-episodes', '1000'])
    assert '8 GiB' in capsys.readouterr().err
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('fallback, available, error', [
    ('0', False, 'MPS unavailable'),
    ('1', True, 'Unset PYTORCH_ENABLE_MPS_FALLBACK'),
])
def test_mps_never_automatically_falls_back(tmp_path, monkeypatch, capsys, fallback, available, error):
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK', fallback)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: available)
    def forbidden_subprocess(*args, **kwargs):
        raise AssertionError('A rejected MPS setup must not launch any subprocess')
    monkeypatch.setattr(experiment.subprocess, 'Popen', forbidden_subprocess)
    with pytest.raises(SystemExit, match='2'):
        experiment.main(['--run-dir', str(tmp_path / 'run'), '--allow-local-smoke',
                         '--max-seconds', '180'])
    assert error in capsys.readouterr().err
    assert not (tmp_path / 'run').exists()


@pytest.mark.parametrize('batch_size', ['0', '-1'])
def test_rejects_nonpositive_batch_size_before_creating_run(tmp_path, capsys, batch_size):
    run = tmp_path / 'run'
    with pytest.raises(SystemExit, match='2'):
        experiment.main(['--run-dir', str(run), '--allow-local-smoke',
                         '--max-seconds', '180', '--batch-size', batch_size])
    assert 'batch-size limits must be positive' in capsys.readouterr().err
    assert not run.exists()
