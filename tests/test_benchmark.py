"""Benchmark guard/comparison tests only; no actual local GPU/CPU training."""
import numpy as np
import pytest
import torch
from drone_nav.benchmark import main, comparison


def base(tmp_path):
    return ['--dataset','train.npz','--eval-dataset','eval.npz','--checkpoint','model.pt',
            '--output',str(tmp_path/'report.json')]


def test_idle_confirmation_required(tmp_path):
    with pytest.raises(SystemExit): main(base(tmp_path))
    assert not (tmp_path/'report.json').exists()


def test_fallback_rejected_before_training(tmp_path,monkeypatch):
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK','1')
    with pytest.raises(SystemExit): main(base(tmp_path)+['--confirm-studio-idle'])


def test_unavailable_mps_never_falls_back(tmp_path,monkeypatch):
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK',raising=False)
    monkeypatch.setattr(torch.backends.mps,'is_available',lambda:False)
    with pytest.raises(SystemExit): main(base(tmp_path)+['--confirm-studio-idle'])


def test_comparison_requires_weights_and_predictions_agree():
    predictions=np.zeros((2,4),dtype=np.float32)
    state={'weight':torch.ones(2)}
    assert comparison(predictions,state,(predictions,state))['fp32_equivalent']
    mismatch={'weight':torch.ones(2)+.1}
    assert not comparison(predictions,mismatch,(predictions,state))['fp32_equivalent']
