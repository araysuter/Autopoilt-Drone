"""Explicit BF16 context selection and unsupported precision must never fall back."""
from contextlib import contextmanager

import pytest
import torch

from drone_nav.planner_precision import precision_context, validate_precision


def test_bf16_context_uses_requested_device_dtype_and_fp32_uses_no_autocast(monkeypatch):
    calls = []
    @contextmanager
    def autocast(**kwargs):
        calls.append(kwargs)
        yield
    monkeypatch.setattr(torch, "autocast", autocast)
    with precision_context("fp32", "mps"):
        pass
    assert not calls
    with precision_context("bf16", "mps"):
        pass
    assert calls == [{"device_type": "mps", "dtype": torch.bfloat16}]


def test_unavailable_autocast_or_unrecognized_precision_fails_closed(monkeypatch):
    monkeypatch.setattr(torch.amp.autocast_mode, "is_autocast_available", lambda device: False)
    validate_precision("fp32", "mps")
    with pytest.raises(ValueError, match="refusing a precision fallback"):
        validate_precision("bf16", "mps")
    with pytest.raises(ValueError, match="Unsupported planner precision"):
        validate_precision("fp16", "mps")
    with pytest.raises(ValueError, match="Unsupported planner precision"):
        precision_context("fp16", "mps")
