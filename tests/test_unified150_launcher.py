"""Manual 150-epoch launch must finish the verified map bank before using MPS."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


@pytest.fixture
def launcher():
    source = Path(__file__).resolve().parents[1] / 'scripts/campaign/simulator-gps-run.py'
    spec = importlib.util.spec_from_file_location('unified_launch', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def recipe():
    return dict(epochs=150, map_size=96, parent_sha256='p', dense_stella=True,
                goal_history=True, goal_velocity=True, cap_correction_replay=True)


def test_unified_learner_and_worker_share_map_and_horizon(launcher, tmp_path, monkeypatch):
    inputs = {key: tmp_path/key for key in ('data', 'catalog', 'bridge', 'vocabulary', 'parent',
                                             'gps_dataset', 'jitter_manifest', 'recovery_manifest')}
    cfg = recipe()
    launcher.validate_recipe(cfg)
    learner, worker = launcher.commands(cfg, inputs, tmp_path)
    for args in (learner, worker):
        assert args[args.index('--dense-maps')+1] == str(tmp_path/'dense-maps')
    assert learner[learner.index('--total-epochs')+1] == learner[learner.index('--epochs')+1] == '150'
    assert worker[worker.index('--through-epoch')+1] == '150'
    assert {'--cap-correction-replay','--goal-velocity','--goal-history'}.issubset(learner)
    from drone_nav import real_slam_campaign_training as trainer
    parsed = []
    monkeypatch.setattr(trainer, 'run', parsed.append)
    trainer.main(learner[learner.index('drone_nav.mps_campaign_learner') + 1:])
    assert parsed[0].goal_history and parsed[0].goal_velocity
    assert parsed[0].dense_maps == tmp_path / 'dense-maps'
    assert parsed[0].epochs == parsed[0].total_epochs == 150
    for change in [dict(epochs=151), dict(goal_velocity=False), dict(map_size=224), dict(goal_history=1)]:
        with pytest.raises(ValueError):
            launcher.validate_recipe(dict(cfg, **change))


@pytest.mark.parametrize('mode,events', [('--check', ['inspect']), ('--prepare-maps', ['build','verify']),
                                         ('--start', ['build','verify','train'])])
def test_gpu_only_opens_after_explicit_start_and_complete_replay(launcher, tmp_path, monkeypatch, mode, events):
    import drone_nav
    calls = []
    fake = types.SimpleNamespace(check_inputs=lambda *_: calls.append('inspect'), build=lambda *_, workers: calls.append('build'),
                                 check=lambda *_: calls.append('verify'))
    config = tmp_path/'launch.json'
    config.write_text(json.dumps(dict(recipe(),inputs={})))
    monkeypatch.setattr(drone_nav, 'dense_stella_data', fake, raising=False)
    monkeypatch.setattr(launcher, 'check', lambda *_: None)
    monkeypatch.setattr(launcher, 'run_training', lambda *_: calls.append('train'))
    monkeypatch.setattr(sys, 'argv', ['check', str(config), mode])
    launcher.main()
    assert calls == events
    assert not (tmp_path/'runs').exists()


def test_failed_replay_cannot_start_training(launcher, tmp_path, monkeypatch):
    import drone_nav
    config = tmp_path/'launch.json'
    config.write_text(json.dumps(dict(recipe(),inputs={})))
    def fail(*_, workers):
        raise ValueError('bad input')
    monkeypatch.setattr(drone_nav, 'dense_stella_data', types.SimpleNamespace(build=fail), raising=False)
    monkeypatch.setattr(launcher, 'check', lambda *_: None)
    monkeypatch.setattr(launcher, 'run_training', lambda *_: pytest.fail('unverified maps'))
    monkeypatch.setattr(sys, 'argv', ['start', str(config), '--start'])
    with pytest.raises(ValueError, match='bad input'):
        launcher.main()


def test_shortened_training_keeps_optimizer_schedule_and_bounds_evaluations(launcher, tmp_path):
    inputs = {key: tmp_path/key for key in ('data', 'catalog', 'bridge', 'vocabulary',
                                           'parent', 'gps_dataset', 'jitter_manifest', 'recovery_manifest')}
    config = dict(recipe(), stop_after_epoch=94)
    launcher.validate_recipe(config)
    learner, worker = launcher.commands(config, inputs, tmp_path)
    assert learner[learner.index('--epochs') + 1] == '94'
    assert learner[learner.index('--total-epochs') + 1] == '150'
    assert 'drone_nav.staged_campaign_flights' in worker
    assert worker[worker.index('--stop-after-epoch') + 1] == '94'
    with pytest.raises(ValueError):
        launcher.validate_recipe(dict(config, stop_after_epoch=151))
