"""Learner entry point providing a checked fallback for an overflowing MPS L2 norm."""
import math
from unittest.mock import patch

import torch

from . import real_slam_campaign_training as campaign


_native_clip = torch.nn.utils.clip_grad_norm_


@torch.no_grad()
def clip_grad_norm(parameters, max_norm, norm_type=2., error_if_nonfinite=False, foreach=None):
    params = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    try:
        return _native_clip(params, max_norm, norm_type, error_if_nonfinite, foreach)
    except RuntimeError as error:
        if (not error_if_nonfinite or norm_type != 2 or 'is non-finite' not in str(error)
                or not all(p.device.type == 'mps' for p in params)):
            raise

    # PyTorch checks the norm before modifying any gradients. Recompute only the
    # failed reduction in double precision, one tensor at a time to bound RAM.
    gradients = [p.grad for p in params if p.grad is not None]
    norm = math.hypot(*(torch.linalg.vector_norm(
        g.detach().cpu().double()).item() for g in gradients))
    if not math.isfinite(norm):
        raise FloatingPointError('Non-finite gradient confirmed by independent FP64 reduction')
    scale = min(1., float(max_norm) / (norm + 1e-6))
    for g in gradients:
        g.mul_(scale)
    print(f'MPS clipping recovered with CPU FP64 norm={norm:.6g} scale={scale:.6g}', flush=True)
    return torch.tensor(norm, dtype=torch.float64)


def check_gradient_presence(model):
    # The immediately following checked L2 reduction already rejects NaN/Inf.
    missing = [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]
    if missing:
        raise RuntimeError(f'Trainable parameters without gradients: {missing}')


if __name__ == '__main__':
    # Scope the backend workaround to the learner process. The registered
    # checkpoint reader and asynchronous simulator run in separate processes.
    with patch.object(torch.nn.utils, 'clip_grad_norm_', clip_grad_norm), patch.object(
            campaign, 'finite_gradients', check_gradient_presence):
        campaign.main()
