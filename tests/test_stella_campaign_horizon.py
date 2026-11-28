from types import SimpleNamespace

import pytest
import torch

from drone_nav import real_slam_async_flights as worker
from drone_nav import slam96_training as training
from drone_nav.levit_training import atomic_json, digest
from drone_nav.real_slam_campaign_training import publish_evaluation_job, reconcile_evaluation_jobs
from tests import test_real_slam_async_flights as async_fixtures


def test_cosine_and_resume_after_epoch_fifty():
    class Probe(torch.nn.Linear):
        def metadata(self):
            return {'model_contract': 'schedule-probe'}

    model = Probe(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    identity = {'total_epochs': 150}
    for horizon in (50, 150):
        assert training.lr_factor(1, horizon) == .5
        assert training.lr_factor(2, horizon) == 1
        assert training.lr_factor(horizon, horizon) == pytest.approx(.1)
    assert training.lr_factor(50, 150) > training.lr_factor(50)
    training.set_epoch_lr(optimizer, 75, 150)
    saved = training.checkpoint(model, optimizer, identity, 75, 6.5, mps=False)
    assert saved['schedule'] == dict(kind='two_epoch_warmup_cosine', total_epochs=150, last_epoch=75)
    training.set_epoch_lr(optimizer, 150, 150)
    training.restore_checkpoint(saved, model, optimizer, identity, mps=False)
    assert optimizer.param_groups[0]['lr'] == pytest.approx(3e-5 * training.lr_factor(75, 150))
    with pytest.raises(ValueError, match='schedule'):
        training.restore_checkpoint(dict(saved, schedule=dict(saved['schedule'], total_epochs=50)),
                                    model, optimizer, identity, mps=False)


def test_thirty_immutable_jobs_end_at_epoch_150(tmp_path):
    run = (tmp_path / 'runs' / 'combined').resolve()
    run.mkdir(parents=True)
    base = dict(arm='combined', map_size=96, model_contract='model', trainer_contract='trainer',
                dataset_contract='data', parent_sha256='a' * 64)
    identity = dict(base, manifests={'train': 'train'}, catalog_sha256='catalog', camera={}, stella={},
                    mapper_config={}, evaluation_job_schema=worker.JOB_SCHEMA,
                    evaluation_execution='asynchronous_checkpoint_jobs', evaluation_every=5, total_epochs=150)
    atomic_json(run / 'identity.json', identity)
    args = SimpleNamespace(root=tmp_path.resolve(), arms=['combined'], through_epoch=150, coordinator_pid=None,
                           **{name: tmp_path / name for name in ('catalog', 'bridge', 'vocabulary', 'data')})
    for epoch in range(5, 151, 5):
        path = run / f'epoch-{epoch:03d}.pt'
        path.write_bytes(str(epoch).encode())
        latest = dict(base, epoch=epoch, checkpoint_sha256=digest(path), path=str(path))
        atomic_json(path.with_suffix('.json'), latest)
        publish_evaluation_job(run, latest, identity, args, None)
    fixture = async_fixtures.AsyncEvaluationTests()
    fixture.calls = []
    worker.run_queue(args, runner=fixture.simulator)
    assert fixture.calls == [('combined', epoch) for epoch in range(5, 151, 5)]
    assert worker.verify_completion(run, 150)['state'] == 'complete'
    lost_job, _ = worker.paths(run, 150)
    original_bytes = lost_job.read_bytes()
    lost_job.unlink()
    reconcile_evaluation_jobs(run, 150, base, identity, args, None)
    assert lost_job.read_bytes() == original_bytes
    worker.run_queue(args, runner=fixture.simulator)
    assert len(fixture.calls) == 30
    for epoch, horizon in ((55, 50), (155, 150), (149, 150)):
        assert not worker.evaluation_slot(epoch, horizon)


def test_full60_evaluator_seals_epoch_150_with_fixture_flights(tmp_path, monkeypatch):
    from drone_nav import real_slam_evaluation as evaluation
    from tests.test_real_slam_evaluation import completed_row

    class Model(torch.nn.Module):
        map_size = 96

        def metadata(self):
            return {'model_contract': 'probe', 'map_preprocessing': 'probe'}

    plan = evaluation.evaluation_plan('full')
    routes = [dict(split='development', id=case['episode_id'], seed=case['seed'], family=case['family'])
              for case in plan if case['scenario'] == 'baseline']
    monkeypatch.setattr(evaluation, 'reviewed_geometry', lambda route: None)
    monkeypatch.setattr(torch.mps, 'get_rng_state', lambda: None)
    monkeypatch.setattr(torch.mps, 'set_rng_state', lambda state: None)
    monkeypatch.setattr(evaluation, '_scheduled_flights',
                        lambda model, pending, *args: (completed_row(case) for case in pending))
    result = evaluation.evaluate(Model(), routes, tmp_path / 'full60.json', 'f' * 64, 150,
                                 slam_factory=None, slam_size=448, mapper_config={}, guard=lambda: None)
    assert result['complete'] and result['epoch'] == 150 and len(result['registered_plan']) == 60
