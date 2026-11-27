"""Check equal ablation budgets, causal GRU state, and strict trained-parent transfer."""
from collections import Counter
import math

import pytest
import torch

from drone_nav.real_slam_campaign_training import ARM_SOURCES, epoch_plan, run_epoch, verify_parent


class AccumulatingPolicy(torch.nn.Module):
    """Known action depends on all previous observations in this flight."""
    map_size = 96

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(()))

    def metadata(self):
        return {'model_contract': 'synthetic-unit-test'}

    def initial_state(self, count):
        return self.offset.new_zeros(count, 1)

    def sequence(self, images, state, maps, hidden):
        trajectory = hidden[:, None] + state.cumsum(dim=1)
        return (trajectory + self.offset).expand(-1, -1, 3), trajectory[:, -1]


class OracleCache:
    def get(self, record):
        n = record['n']
        inc = torch.arange(1, n + 1, dtype=torch.float32)[:, None]
        actions = inc.cumsum(dim=0).expand(-1, 3).clone()
        # These are actor controls, never expert targets. Exposing them to the loss
        # or omitting the corresponding observed history makes this oracle fail.
        actions[:record['takeover_step']] = -32768.
        return dict(state=inc, images=torch.zeros(n, 1), maps=torch.zeros(n, 1), actions=actions)


@pytest.mark.parametrize('arm', ARM_SOURCES)
@pytest.mark.parametrize('size,chunk', [(1, 3), (2, 7), (4, 4)])
def test_balanced_actual_prefix_training_exact_frames_and_steps(arm, size, chunk):
    def rows(source, lengths):
        return [dict(path=f'{source}-{i}', n=n, source=source, scenario='baseline',
                     takeover_step=(min(7, n-1) if source == 'recovery' else 0)) for i, n in enumerate(lengths)]
    sources = dict(original=rows('original', [11, 25, 29, 3, 5]), jitter=rows('jitter', [2, 8]),
                   recovery=rows('recovery', [17, 8]))
    lanes, quotas = epoch_plan(sources, arm, 41, size)
    model = AccumulatingPolicy()
    # Nonzero LR means any incorrect label also changes future predictions.
    metrics = run_epoch(model, torch.optim.SGD(model.parameters(), lr=.01), OracleCache(),
                        lanes, chunk, .5, guard=lambda: None, progress=lambda *args: None, device='cpu')
    assert metrics['optimizer_steps'] == math.ceil(73 / (size * chunk))
    assert metrics['frames'] == 73
    assert metrics['frames_by_source'] == quotas
    assert all(quotas[s] == 18 for s in ARM_SOURCES[arm])
    assert metrics['weighted_mse'] == 0 and metrics['mse'] == 0
    assert model.offset.item() == 0


def test_bounded_smoke_exercises_both_additional_sources():
    sources = {kind: [dict(n=500, takeover_step=20 if kind == 'recovery' else 0, source=kind)]
               for kind in ('jitter', 'recovery', 'original')}
    lanes, quotas = epoch_plan(sources, 'combined', 11, 3, smoke_frames=48)
    measured = Counter()
    for lane in lanes:
        for span in lane:
            measured[span.record['source']] += span.stop - span.start
            assert span.start >= span.record['takeover_step']
    assert quotas == dict(original=24, jitter=12, recovery=12) == measured


def test_parent_fork_accepts_only_matching_trained_real_slam_weights():
    model = AccumulatingPolicy()
    manifests = {'train': 'exact'}
    metadata = model.metadata()
    provenance = dict(manifests=manifests, catalog_sha256='c', camera={}, stella={}, mapper_config={}, map_size=96)
    saved = dict(identity=provenance, trained=True, epoch=45, metadata=metadata, model=dict(offset=torch.tensor(1.)))
    verify_parent(model, saved, manifests, 'c', {}, {}, {})
    assert model.offset.item() == 1
    for invalid in [dict(trained=False), dict(epoch=0), dict(metadata={}), dict(model=dict(offset=torch.tensor(float('nan')))),
                    dict(identity=dict(provenance, manifests={'train': 'different'}))]:
        with pytest.raises(ValueError):
            verify_parent(model, dict(saved, **invalid), manifests, 'c', {}, {}, {})


def test_async_job_is_immutable_and_requires_a_published_receipt(tmp_path):
    import json
    from types import SimpleNamespace
    from drone_nav.levit_training import atomic_json, digest
    from drone_nav.real_slam_campaign_training import JOB_SCHEMA, publish_evaluation_job

    base = dict(arm='control', map_size=96, model_contract='model', trainer_contract='trainer',
                dataset_contract='data', parent_sha256='p')
    identity = dict(base, evaluation_job_schema=JOB_SCHEMA, manifests=dict(train='train'), catalog_sha256='catalog',
                    camera={}, stella={}, mapper_config={})
    atomic_json(tmp_path / 'identity.json', identity)
    checkpoint = tmp_path / 'epoch-005.pt'
    checkpoint.write_bytes(b'published weights')
    latest = dict(base, epoch=5, path=str(checkpoint), checkpoint_sha256=digest(checkpoint))
    args = SimpleNamespace(**{key: tmp_path / key for key in ('catalog', 'bridge', 'data', 'vocabulary')})
    def publish():
        return publish_evaluation_job(tmp_path, latest, identity, args, None)

    with pytest.raises(FileNotFoundError):
        publish()
    atomic_json(checkpoint.with_suffix('.json'), latest)
    path = publish()
    original = path.stat()
    assert publish().stat().st_ino == original.st_ino
    job = json.loads(path.read_text())
    assert job['identity_sha256'] == digest(tmp_path / 'identity.json')
    assert job['receipt_sha256'] == digest(checkpoint.with_suffix('.json'))
    assert job['schema'] == JOB_SCHEMA and job['path'] == str(checkpoint)
    # A different execution environment cannot silently mutate an existing queued job.
    args.bridge = tmp_path / 'another-bridge'
    with pytest.raises(ValueError, match='Conflicting immutable'):
        publish()
    assert json.loads(path.read_text()) == job
    assert list(path.parent.iterdir()) == [path]


def test_sync_predecessor_is_compatible_only_for_identical_sync_recipe():
    from drone_nav.real_slam_campaign_training import compatible_run_identity, SYNC_TRAINER_SHA256

    name = 'real_slam_campaign_training.py'
    old = dict(seed=1, source_sha256={name: SYNC_TRAINER_SHA256, 'model': 'same'})
    current = dict(seed=1, source_sha256={name: 'new', 'model': 'same'})
    assert compatible_run_identity(old, current) is old
    for change in [dict(seed=2), dict(evaluation_execution='asynchronous_checkpoint_jobs'),
                   dict(source_sha256={name: 'new', 'model': 'changed'})]:
        with pytest.raises(ValueError):
            compatible_run_identity(old, dict(current, **change))


@pytest.mark.parametrize('async_run,epochs', [(True, 50), (False, 5)])
def test_trainer_keeps_advancing_after_registered_checkpoint(tmp_path, monkeypatch, async_run, epochs):
    """Drive the public CLI with a synthetic learner. Every epoch must reach the next optimizer call."""
    import json
    from unittest.mock import Mock
    from drone_nav import catalog_collection, real_slam_campaign_training as trainer, repair_train_monitor

    files = {}
    for key in ('catalog', 'parent', 'bridge', 'vocabulary'):
        files[key] = tmp_path / key
        files[key].write_bytes(key.encode())
    data = tmp_path / 'data'
    (data / 'train').mkdir(parents=True)
    (data / 'train' / 'manifest.json').write_text('{"camera":{"width":448}}')
    output = tmp_path / 'control'
    sources = dict(train=[dict(n=32)], validation=[])
    monkeypatch.setattr(trainer, 'strict_mps', lambda: None)
    monkeypatch.setattr(trainer, 'swapouts', lambda: 0)
    monkeypatch.setattr(torch.mps, 'set_per_process_memory_fraction', lambda f: None)
    monkeypatch.setattr(torch.mps, 'synchronize', lambda: None)
    monkeypatch.setattr(trainer, 'prepare', lambda *args: (sources, {'train': 'train'}, .5, {}))
    counts = dict(train=203, validation=140, development=20)
    monkeypatch.setattr(catalog_collection, 'load_catalog', lambda _: ('catalog', [
        dict(split=split) for split, count in counts.items() for _ in range(count)]))
    monkeypatch.setattr(trainer, 'EpisodeCache', Mock())
    monkeypatch.setattr(trainer, 'RealSlamPolicy', Mock())
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: dict(epoch=45))
    monkeypatch.setattr(trainer, 'verify_parent', lambda *args: None)
    monkeypatch.setattr(trainer, 'optimizer_for', Mock())
    monkeypatch.setattr(trainer, 'set_epoch_lr', lambda *args: None)
    # The worker is independently packaged and its digest is an input to this fixture.
    real_digest = trainer.digest
    monkeypatch.setattr(trainer, 'digest', lambda p: 'worker' if p.name == 'real_slam_async_flights.py' else real_digest(p))
    updates = []
    def update(*args, **kwargs):
        updates.append(len(updates) + 1)
        if async_run and len(updates) >= 6:
            boundary = ((len(updates) - 1) // 5) * 5
            assert (output / 'evaluation-jobs' / f'epoch-{boundary:03d}.json').is_file()
        return dict(frames_by_source={'original': 32})

    monkeypatch.setattr(trainer, 'run_epoch', update)
    monkeypatch.setattr(trainer, 'validate', lambda *args: dict(mse=.1))
    monkeypatch.setattr(trainer, 'checkpoint', lambda m, o, i, epoch, wall: dict(epoch=epoch))
    full60 = Mock()
    probes = Mock()
    monkeypatch.setattr(trainer, 'evaluate_epoch', full60)
    monkeypatch.setattr(repair_train_monitor, 'evaluate_training_starts', probes)
    argv = [item for k, path in files.items() for item in ('--' + k, str(path))]
    argv.extend(['--data',str(data), '--output',str(output), '--parent-sha256',real_digest(files['parent']),
                 '--arm','control', '--epochs',str(epochs)])
    if async_run:
        argv.append('--async-evaluations')
    trainer.main(argv)
    assert len(updates) == epochs
    state = json.loads((output / 'status.json').read_bytes())
    assert state['last_complete_epoch'] == epochs
    if async_run:
        assert sorted(p.name for p in (output / 'evaluation-jobs').glob('*.json')) == [
            f'epoch-{e:03d}.json' for e in range(5, epochs + 1, 5)]
        assert state['stage'] == 'weights_complete'
        from drone_nav.real_slam_async_flights import registered_job
        for epoch in range(5, epochs + 1, 5):
            job, registered_identity = registered_job(output.resolve(), epoch)
            assert job['epoch'] == epoch and registered_identity['arm'] == 'control'
        full60.assert_not_called()
        probes.assert_not_called()
    else:
        assert state['stage'] == 'stage_complete' and not (output / 'evaluation-jobs').exists()
        full60.assert_called_once()
        probes.assert_called_once()


def test_out_of_order_worker_keeps_earliest_epoch_among_joint_best(tmp_path):
    import json
    from drone_nav.real_slam_campaign_training import publish_best_flight

    strong, weak = [3, -4, 9, -12], [2, 0, 40, 0]
    for epoch, key in [(40, strong), (5, weak), (20, strong), (35, strong), (10, weak)]:
        publish_best_flight(tmp_path, dict(epoch=epoch, selection_key=key))
    assert json.loads((tmp_path / 'best-flight.json').read_bytes()) == dict(epoch=20, selection_key=strong)


def test_resume_recovers_older_missing_job_and_rejects_corrupt_weights(tmp_path):
    from types import SimpleNamespace
    from drone_nav.levit_training import atomic_json, digest
    from drone_nav.real_slam_campaign_training import JOB_SCHEMA, reconcile_evaluation_jobs

    base = dict(arm='control', model_contract='m', map_size=96, dataset_contract='d',
                trainer_contract='t', parent_sha256='p')
    identity = dict(base, evaluation_job_schema=JOB_SCHEMA, camera={}, stella={}, mapper_config={},
                    catalog_sha256='x', manifests={'train': 't'})
    atomic_json(tmp_path / 'identity.json', identity)
    for epoch in (5, 10):
        ckpt = tmp_path / f'epoch-{epoch:03d}.pt'
        ckpt.write_bytes(bytes([epoch]))
        atomic_json(ckpt.with_suffix('.json'), dict(base, epoch=epoch, checkpoint_sha256=digest(ckpt)))
    args = SimpleNamespace(**{k: tmp_path / k for k in ('data','catalog','bridge','vocabulary')})
    def reconcile():
        reconcile_evaluation_jobs(tmp_path, 12, base, identity, args, None)
    reconcile()
    first = tmp_path / 'evaluation-jobs' / 'epoch-005.json'
    highest = first.with_name('epoch-010.json')
    old_inode = highest.stat().st_ino
    first.unlink()
    reconcile()
    assert first.exists() and highest.stat().st_ino == old_inode
    first.unlink()
    (tmp_path / 'epoch-005.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed checkpoint'):
        reconcile()
    assert not first.exists()


def test_capped_replay_reassigns_duplicate_controls_to_distinct_originals():
    sources = dict(original=[dict(n=31, route_id='o1'), dict(n=33, route_id='o2')],
                   jitter=[dict(n=5, takeover_step=0, route_id='j')],
                   recovery=[dict(n=9, takeover_step=3, route_id='r')])
    lanes, quotas = epoch_plan(sources, 'combined', 42, 3, cap_correction_replay=True)
    assert quotas == dict(original=53, jitter=5, recovery=6)
    frames = [(s.record['route_id'], i) for lane in lanes for s in lane for i in range(s.start, s.stop)]
    assert len(frames) == len(set(frames)) == 64
    assert {i for rid, i in frames if rid == 'r'} == set(range(3, 9))
    assert {i for rid, i in frames if rid == 'j'} == set(range(5))
    assert epoch_plan(sources, 'combined', 42, 3)[1] == dict(original=32, jitter=16, recovery=16)
