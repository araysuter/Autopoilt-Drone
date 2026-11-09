"""Queue semantics without launching training or touching mounted storage."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

spec = importlib.util.spec_from_file_location('sweep_coordinator', Path(__file__).parents[1]/'scripts'/'levit-sweep-coordinator.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def sweep(tmp_path):
    instance = module.Sweep(SimpleNamespace(root=tmp_path/'sweep', nas_root=tmp_path/'nas',
        data=tmp_path/'data', initial=tmp_path/'parent.pt', reservations=tmp_path/'reservations.json'))
    yield instance
    instance.lock.close()


def test_no_child_when_wall_exhausted(sweep):
    sweep.deadline = 0
    with pytest.raises(TimeoutError):
        sweep.child('unused', 'unused', [], 3600, training=True)


def test_verified_completed_epoch_skips_training(sweep, monkeypatch):
    monkeypatch.setattr(sweep, 'latest', lambda arm: (5, Path('epoch-005.pt')))
    monkeypatch.setattr(sweep, 'child', lambda *a, **k: pytest.fail('Unexpected child'))
    sweep.train('control', 5)


def test_training_nonzero_stops_queue(sweep, monkeypatch):
    monkeypatch.setattr(sweep, 'latest', lambda arm: (0, None))
    monkeypatch.setattr(sweep, 'child', lambda *a, **k: 7)
    with pytest.raises(RuntimeError, match='queue stopped'):
        sweep.train('control', 1)
    assert sweep.state['arms']['control'] == 'stopped'


def test_resume_deadline_and_scores_preserved(sweep):
    started, deadline = sweep.state['started'], sweep.state['deadline']
    sweep.lock.close()
    again = module.Sweep(sweep.args)
    try:
        assert again.state['started'] == started
        assert again.state['deadline'] == deadline
        assert module.Sweep.scores({'navigation_score': 20, 'composite_score': None}) == {
            'navigation': 20, 'recovery': None, 'composite': None, 'complete': False}
    finally:
        again.lock.close()
