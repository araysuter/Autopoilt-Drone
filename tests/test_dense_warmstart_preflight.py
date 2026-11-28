import json
from types import SimpleNamespace

import pytest
import torch

from drone_nav import dense_warmstart_preflight as probe
from drone_nav import real_slam_model
from tests.test_slam_model import TinyBackbone


def test_epoch_zero_partial_resume_full60_and_wrong_parent(tmp_path, monkeypatch):
    plan = probe.evaluation_plan('full')
    routes = [dict(seed=c['seed'], family=c['family'], id=c['layout_id'], split='development') for c in plan
              if c['scenario'] == 'baseline']
    monkeypatch.setattr(probe, 'load_catalog', lambda _: ('catalog', routes))
    monkeypatch.setattr(probe, 'reviewed_geometry', lambda _: None)
    monkeypatch.setattr(probe, 'strict_mps', lambda: None)
    parent = real_slam_model.RecoveryPolicy(backbone=TinyBackbone())
    parent_path = tmp_path / 'parent.pt'
    torch.save(dict(metadata=parent.metadata(), model=parent.state_dict(), trained=True, epoch=5), parent_path)
    monkeypatch.setattr(probe, 'PARENT_SHA256', probe.file_hash(parent_path))
    paths = {key: str(tmp_path / key) for key in ('data', 'bridge', 'catalog', 'vocabulary')}
    paths['parent'] = str(parent_path)
    for key in ('bridge', 'vocabulary'):
        (tmp_path / key).write_text(key)
    engines = {key + '_sha256': probe.file_hash(tmp_path / key) for key in ('bridge', 'vocabulary')}
    manifest = tmp_path / 'data' / 'train' / 'manifest.json'
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(dict(catalog_sha256='catalog', camera=probe.camera_metadata(448), stella=engines,
                                        mapper_config=probe.LOSS_RECOVERY_CONFIG)))
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(dict(inputs=paths, parent_sha256=probe.PARENT_SHA256, dense_stella=True,
                                      goal_history=True, goal_velocity=True)))
    monkeypatch.setattr(probe, 'RealSlamPolicy', lambda **kw: real_slam_model.RealSlamPolicy(backbone=TinyBackbone(), **kw))
    monkeypatch.setattr(real_slam_model.RealSlamPolicy, 'to', lambda self, dev: self if dev == 'mps' else None)
    flown = []
    def schedule(model, pending, rows, workers, factory, width, guard, fallback):
        assert torch.is_inference_mode_enabled() and not model.training
        assert model.goal_history and model.dense_maps and model.state_dim == 19
        assert width == 448 and factory.keywords['mapper_config'] == probe.dense_stella.DENSE_CONFIG
        for case in pending:
            flown.append(case['episode_id'])
            success = case['scenario'] == 'baseline'
            trace = [dict(step=0, timestamp=0., tracking_status='lost', action=[0., 0., 0.],
                          post_action_privileged_diagnostic=dict(timestamp=.05, world_position=[0., 0., 0.],
                                                                 success=success, collision=not success))]
            yield dict(case, trace=trace, status='success' if success else 'collision')
    monkeypatch.setattr(probe, '_scheduled_flights', schedule)
    args = SimpleNamespace(config=config, max_routes=3, route_id=None, scenario=None, output=tmp_path / 'preflight')
    report = probe.run(args)
    assert len(flown) == 9 and report['unique_layouts'] == 3 and 'score' not in report
    assert not (args.output/'warmstart-full60.json').exists()
    args.max_routes = 20
    probe.run(args)
    assert len(flown) == len(set(flown)) == 60
    full = json.loads((args.output / 'warmstart-full60.json').read_bytes())
    assert full['score_percent'] == 70 and full['counts'] == dict(success=20, collision=40)
    assert not list(args.output.glob('*.pt'))
    args.route_id = [routes[0]['id']]
    args.scenario = ['baseline']
    assert probe.run(args)['measured_flights'] == 1 and len(flown) == 60
    parent_path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='digest'):
        probe.run(args)
