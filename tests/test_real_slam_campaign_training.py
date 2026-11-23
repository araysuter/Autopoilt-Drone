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
