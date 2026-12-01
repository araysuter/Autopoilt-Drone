"""Regression coverage for a finite gradient with an overflowing FP32 norm."""
import math

import pytest
import torch

from drone_nav.mps_campaign_learner import clip_grad_norm


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires Apple GPU')
@pytest.mark.parametrize('value', [3., 3e30, float('nan'), float('inf')])
def test_mps_clipping_preserves_finite_direction_and_rejects_invalid_gradients(value):
    parameter = torch.nn.Parameter(torch.zeros(2, device='mps'))
    parameter.grad = torch.tensor([value, -value], device='mps')
    if not math.isfinite(value):
        with pytest.raises(FloatingPointError):
            clip_grad_norm([parameter], 1., error_if_nonfinite=True)
        return
    norm = clip_grad_norm([parameter], 1., error_if_nonfinite=True)
    assert norm.item() == pytest.approx(math.sqrt(2) * value)
    torch.testing.assert_close(parameter.grad.cpu(), torch.tensor([1., -1.]) / math.sqrt(2))


def test_missing_gradient_still_rejected():
    from drone_nav.mps_campaign_learner import check_gradient_presence
    model = torch.nn.Linear(2, 1)
    with pytest.raises(RuntimeError, match='without gradients'):
        check_gradient_presence(model)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires Apple GPU')
@pytest.mark.parametrize('persistent', [False, True])
def test_skip_preserves_adam_state_and_bounds_recovery(monkeypatch, persistent):
    from drone_nav import mps_campaign_learner as learner
    model = torch.nn.Linear(1, 1, bias=False, device='mps')
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    progress_counts = []

    def batches(model, optimizer, *, progress):
        for index, value in enumerate([1., float('nan'), float('nan') if persistent else 1.,
                                       float('nan') if persistent else 1.], 1):
            p = model.weight
            p.grad = torch.full_like(p, value)
            before = p.detach().clone()
            state = {k: v.clone() for k, v in optimizer.state[p].items()}
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if not math.isfinite(value):
                assert torch.equal(before, p)
                assert all(torch.equal(v, optimizer.state[p][k]) for k, v in state.items())
            progress({'updates': index}, 4)
        return {'optimizer_steps': index}

    monkeypatch.setattr(learner, '_run_epoch', batches)
    def run():
        return learner.resilient_epoch(model, optimizer, progress=lambda t, _: progress_counts.append(t['updates']))
    if persistent:
        with pytest.raises(RuntimeError, match='recovery budget'):
            run()
    else:
        assert run() == {'optimizer_steps': 3, 'skipped_invalid_batches': 1}
        assert progress_counts == [1, 1, 2, 3]


def test_visual_gradient_bound_preserves_invalid_values():
    from drone_nav.mps_campaign_learner import bound_visual_gradient
    x = torch.tensor([-3., .2, 4., float('inf'), float('nan')])
    torch.testing.assert_close(bound_visual_gradient(x),
                               torch.tensor([-1., .2, 1., float('inf'), float('nan')]), equal_nan=True)
