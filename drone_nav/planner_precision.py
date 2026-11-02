"""Explicit planner autocast policy; model parameters and MSE inputs stay FP32."""
from contextlib import nullcontext

import torch


def validate_precision(precision: str, device_type: str) -> None:
    if precision not in ("fp32", "bf16"):
        raise ValueError(f"Unsupported planner precision: {precision}")
    if precision == "bf16" and not torch.amp.autocast_mode.is_autocast_available(device_type):
        raise ValueError(f"BF16 autocast is unavailable for {device_type}; refusing a precision fallback")


def precision_context(precision: str, device_type: str):
    # BF16 has FP32's exponent range; no FP16 scaler or half-precision parameters
    # are introduced. Backward and optimizer updates run outside this context.
    if precision == "bf16":
        return torch.autocast(device_type=device_type, dtype=torch.bfloat16)
    if precision == "fp32":
        return nullcontext()
    raise ValueError(f"Unsupported planner precision: {precision}")
