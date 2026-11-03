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
