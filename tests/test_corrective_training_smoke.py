"""Pure checks for the bounded actual-data MPS acceptance harness."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from drone_nav.planner_data import PlannerDataset
from drone_nav.mixed_data import ValidExpertDataset
from drone_nav.data_selection import SelectedPlannerDataset
from test_planner_training import setup

spec = importlib.util.spec_from_file_location('corrective_mps_smoke', Path(__file__).resolve().parents[1] / 'scripts/smoke-corrective-training.py')
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def test_actual_sample_provenance_composes_validity_and_selection_indices(setup):
    dataset = PlannerDataset(setup[0])
    episode = dataset.manifest['episodes'][0]
    np.save(dataset.path.parent / 'valid.npy', np.array([False, True, False, True]))
    episode['expert_valid'] = 'valid.npy'
    view = SelectedPlannerDataset(ValidExpertDataset(dataset))
    arrays, audit = smoke.sample_rows(view, 2)
    assert [row['row'] for row in audit['rows']] == [1, 3]
    assert audit['manifest_sha256'] == smoke.digest(dataset.path)
    np.testing.assert_array_equal(arrays[1], dataset.batch([1, 3])[1])


def test_trainability_gate_rejects_any_extra_block():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(*(nn.Linear(2, 2) for _ in range(5)))
            self.head = nn.Linear(2, 2)
    model = Model()
    model.backbone[:2].requires_grad_(False)
    assert len(smoke.assert_trainability(model)) == 8
    model.backbone[1].requires_grad_(True)
    with pytest.raises(AssertionError, match='exactly the last three'):
        smoke.assert_trainability(model)


def test_resume_comparison_checks_optimizer_counters_and_tensor_values():
    state = {'state': {0: {'step': torch.tensor(2.), 'exp_avg': torch.tensor([1., 2.])}}, 'groups': [1, 2]}
    copied = smoke.cpu_tree(state)
    smoke.assert_equal_tree(copied, state)
    state['state'][0]['step'].add_(1)
    with pytest.raises(AssertionError, match='step differs'):
        smoke.assert_equal_tree(copied, state)
    assert copied['state'][0]['step'].item() == 2


def learning_model():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2), nn.Linear(2, 2))
            self.head = nn.Linear(2, 1)
            self.backbone[0].requires_grad_(False)
        def forward(self, values):
            return self.head(self.backbone(values))
    torch.manual_seed(42)
    model = Model()
    model.backbone[1].eval()
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=.01)
    baseline = smoke.cpu_tree(model.state_dict())
    return model, optimizer, baseline


def update_twice(model, optimizer):
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(torch.tensor([[1., 2.], [2., 1.]])) - 3).square().mean()
        loss.backward()
        optimizer.step()


def test_learning_gate_proves_updates_and_preserves_frozen_weights_and_bn_buffers():
    model, optimizer, baseline = learning_model()
    update_twice(model, optimizer)
    result = smoke.assert_learning_updates(model, optimizer, baseline)
    assert result['changed_head_tensors'] and result['changed_backbone_tensors']
    assert result['unchanged_frozen_parameter_tensors'] == 2
    assert result['unchanged_buffer_tensors'] == 3
    assert result['adam_parameter_states'] == 6 and result['adam_steps'] == 2
    assert result['adam_moments_finite'] is True


def test_learning_gate_rejects_noop_optimizer_even_when_resume_matches():
    model, optimizer, baseline = learning_model()
    # An exact replay of this unchanged state would otherwise falsely pass.
    smoke.assert_equal_tree(baseline, model.state_dict())
    with pytest.raises(AssertionError, match='No trainable head tensor changed'):
        smoke.assert_learning_updates(model, optimizer, baseline)


@pytest.mark.parametrize('damage,match', [
    ('head_noop', 'No trainable head tensor'),
    ('backbone_noop', 'No unfrozen backbone tensor'),
    ('frozen_weight', 'Frozen parameter changed'),
    ('bn_mean', 'Model buffer changed'),
    ('bn_counter', 'Model buffer changed'),
    ('empty_adam', 'Adam state must exist'),
    ('wrong_step', 'Adam step must equal 2'),
    ('nan_first_moment', 'Adam exp_avg must be finite'),
    ('inf_second_moment', 'Adam exp_avg_sq must be finite'),
])
def test_learning_gate_rejects_update_or_optimizer_regressions(damage, match):
    model, optimizer, baseline = learning_model()
    update_twice(model, optimizer)
    with torch.no_grad():
        if damage in ('head_noop', 'backbone_noop'):
            prefix = 'head.' if damage == 'head_noop' else 'backbone.'
            for name, parameter in model.named_parameters():
                if name.startswith(prefix): parameter.copy_(baseline[name])
        elif damage == 'frozen_weight':
            model.backbone[0].weight.add_(1)
        elif damage == 'bn_mean':
            model.backbone[1].running_mean.add_(1)
        elif damage == 'bn_counter':
            model.backbone[1].num_batches_tracked.add_(1)
        elif damage == 'empty_adam':
            optimizer.state.clear()
        else:
            state = next(iter(optimizer.state.values()))
            if damage == 'wrong_step': state['step'].fill_(1)
            if damage == 'nan_first_moment': state['exp_avg'].fill_(float('nan'))
            if damage == 'inf_second_moment': state['exp_avg_sq'].fill_(float('inf'))
    with pytest.raises(AssertionError, match=match):
        smoke.assert_learning_updates(model, optimizer, baseline)
