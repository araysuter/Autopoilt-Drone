import importlib.util
from pathlib import Path

import pytest
import torch

from drone_nav.improved_campaign_recipe import initialize_policy
from drone_nav.real_slam_model import RealSlamPolicy, RecoveryPolicy
from drone_nav.slam96_training import checkpoint, optimizer_for, restore_checkpoint
from tests.test_slam_model import TinyBackbone


def test_fresh_map_only_and_exact_restore():
    torch.manual_seed(20)
    parent = RecoveryPolicy(backbone=TinyBackbone())
    saved = dict(metadata=parent.metadata(), model=parent.state_dict(), trained=True, epoch=5)
    torch.manual_seed(27)
    model = RealSlamPolicy(map_size=96, goal_velocity=True, goal_history=True,
                           dense_maps=True, backbone=TinyBackbone())
    fresh = model.map_encoder[0].weight.detach().clone()
    initialize_policy(model, saved, fresh_map_encoder=True)
    assert torch.equal(model.map_encoder[0].weight, fresh)
    assert not torch.equal(fresh, parent.map_encoder[0].weight)
    for key, tensor in saved['model'].items():
        if not key.startswith('map_encoder.') and key != 'state_scale':
            assert torch.equal(model.state_dict()[key], tensor)
    assert model.velocity_projection.weight.count_nonzero() == model.history_projection.weight.count_nonzero() == 0
    assert all(p.requires_grad for p in model.parameters())
    identity = dict(total_epochs=150, optimization_recipe='dense19-fresh-map-full-finetune-v1')
    opt = optimizer_for(model)
    snapshot = checkpoint(model, opt, identity, 55, 1, mps=False)
    with torch.no_grad():
        model.map_encoder[0].weight.fill_(100)
    restore_checkpoint(snapshot, model, opt, identity, mps=False)
    assert torch.equal(model.map_encoder[0].weight, fresh)
    with pytest.raises(ValueError, match='identity'):
        restore_checkpoint(snapshot, model, opt, dict(identity, optimization_recipe='different'), mps=False)


def test_manual_start_references_archives_and_binds_flags(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'scripts/campaign/simulator-gps-run.py'
    spec = importlib.util.spec_from_file_location('improved_launcher', path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    paths = {k: tmp_path / k for k in ('data', 'catalog', 'bridge', 'vocabulary', 'parent',
             'gps_dataset', 'jitter_manifest', 'recovery_manifest', 'dense_maps',
             'publication_baseline', 'improved_corrections')}
    config = dict(epochs=150, parent_sha256='a'*64, improved_corrections_sha256='b'*64,
                  dense_stella=True, goal_history=True, goal_velocity=True, fresh_map_encoder=True,
                  cap_correction_replay=True)
    launcher.validate_recipe(config)
    train, worker = launcher.commands(config, paths, tmp_path)
    assert '--fresh-map-encoder' in train
    assert train[train.index('--improved-corrections') + 1] == str(paths['improved_corrections'])
    assert train[train.index('--improved-corrections-sha256') + 1] == config['improved_corrections_sha256']
    assert worker[worker.index('--through-epoch') + 1] == '150'
    for cmd in (train, worker):
        assert cmd[cmd.index('--dense-maps') + 1] == str(paths['dense_maps'])
        assert cmd[cmd.index('--publication-baseline') + 1] == str(paths['publication_baseline'])
