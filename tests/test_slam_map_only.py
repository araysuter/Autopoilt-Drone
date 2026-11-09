import importlib.util
import json
from pathlib import Path
import signal

import pytest


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / 'scripts' / filename)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


runner = module('map_only', 'slam-map-only.py')
dashboard = module('map_dashboard', 'slam-dashboard.py')


def test_checkpoint_gate_rejects_swap_nonfinite_and_nas_corruption(tmp_path):
    output, nas = tmp_path / 'output', tmp_path / 'nas'
    output.mkdir(); nas.mkdir()
    cp = output / 'epoch-030.pt'
    cp.write_bytes(b'complete-checkpoint')
    (nas / cp.name).write_bytes(cp.read_bytes())
    receipt = dict(epoch=30, map_mode='visible', nas_verified=True, new_swapouts=0,
                   checkpoint_sha256=runner.file_hash(cp),
                   metrics={'train': {'mse': .01}, 'validation': {'mse': .02}})
    def save(): cp.with_suffix('.json').write_text(json.dumps(receipt))
    save()
    assert runner.verify_epoch(output, nas, 30) == cp
    receipt['new_swapouts'] = 1; save()
    with pytest.raises(ValueError): runner.verify_epoch(output, nas, 30)
    receipt['new_swapouts'] = 0
    receipt['metrics']['validation']['mse'] = float('nan'); save()
    with pytest.raises(ValueError): runner.verify_epoch(output, nas, 30)
    receipt['metrics']['validation']['mse'] = .02; save()
    (nas / cp.name).write_bytes(b'corrupt')
    with pytest.raises(ValueError): runner.verify_epoch(output, nas, 30)


def test_retirement_only_signals_the_registered_suspended_scheduler(monkeypatch):
    signals = []
    states = iter(['Ts', ''])
    monkeypatch.setattr(runner, 'process_state', lambda pid: next(states))
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *a, **k: 'python scripts/slam-continue.py --worker')
    monkeypatch.setattr(runner.os, 'kill', lambda pid, sig: signals.append((pid, sig)))
    runner.retire_suspended_scheduler(12)
    assert signals == [(12, signal.SIGTERM), (12, signal.SIGCONT)]


@pytest.mark.parametrize('command,state', [('python other_job.py --worker', 'T'),
                                          ('python scripts/slam-continue.py --worker', 'S')])
def test_retirement_rejects_unrelated_or_running_scheduler(monkeypatch, command, state):
    monkeypatch.setattr(runner, 'process_state', lambda pid: state)
    monkeypatch.setattr(runner.subprocess, 'check_output', lambda *a, **k: command)
    monkeypatch.setattr(runner.os, 'kill', lambda *a: pytest.fail('Must not signal this process'))
    with pytest.raises(RuntimeError): runner.retire_suspended_scheduler(12)


def test_map_only_dashboard_labels_frozen_control(tmp_path):
    (tmp_path / 'campaign.json').write_text(json.dumps(dict(epoch_target=75, selected_arms=['visible'])))
    html = dashboard.render_html(tmp_path)
    assert 'Map enabled to epoch 75' in html
    assert 'map-disabled baseline stops at 25' in html
    assert '75 total epochs per arm' not in html
