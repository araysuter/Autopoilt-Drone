"""Learner entry point providing a checked fallback for an overflowing MPS L2 norm."""
from contextlib import ExitStack
import math
import os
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


def bound_visual_gradient(gradient):
    # Bound large finite activation derivatives before they propagate into earlier
    # blocks. Preserve NaN and infinity for the checked minibatch rejection path.
    return torch.where(torch.isfinite(gradient), gradient.clamp(-1., 1.), gradient)


_run_epoch = campaign.run_epoch


def resilient_epoch(model, optimizer, *args, progress, **kwargs):
    """Discard a whole invalid minibatch before AdamW sees it; retain honest counts."""
    skipped = 0
    consecutive = 0
    discard = False
    step = optimizer.step

    def checked_clip(*clip_args, **options):
        nonlocal discard, consecutive, skipped
        try:
            result = clip_grad_norm(*clip_args, **options)
        except FloatingPointError:
            consecutive += 1
            skipped += 1
            invalid = [name for name, p in model.named_parameters()
                       if p.grad is not None and not torch.isfinite(p.grad).all().item()]
            print(f'Discarding invalid minibatch {skipped}; affected parameters: {invalid}', flush=True)
            optimizer.zero_grad(set_to_none=True)
            if consecutive >= 3 or skipped > 16:
                raise RuntimeError('Repeated invalid gradients exceeded the per-epoch recovery budget')
            discard = True
            return
        consecutive = 0
        discard = False
        return result

    def safe_step():
        if not discard:
            return step()

    def report(totals, budget):
        progress(dict(totals, updates=totals['updates'] - skipped), budget)

    with ExitStack() as hooks, patch.object(torch.nn.utils, 'clip_grad_norm_', checked_clip), patch.object(
            optimizer, 'step', safe_step):
        stabilize = os.environ.get('DRONE_CLIP_VISUAL_BACKWARD') == '1'
        if stabilize:
            def register_clip(module, inputs, output):
                if output.requires_grad:
                    output.register_hook(bound_visual_gradient)
            for stage in model.backbone.stages:
                for block in stage.blocks:
                    hooks.enter_context(block.register_forward_hook(register_clip))
        metrics = _run_epoch(model, optimizer, *args, progress=report, **kwargs)
    if stabilize:
        metrics['visual_block_gradient_limit'] = 1.0
    metrics['optimizer_steps'] -= skipped
    metrics['skipped_invalid_batches'] = skipped
    return metrics


if __name__ == '__main__':
    # Scope the backend workaround to the learner process. The registered
    # checkpoint reader and asynchronous simulator run in separate processes.
    with patch.object(campaign, 'run_epoch', resilient_epoch), patch.object(
            campaign, 'finite_gradients', check_gradient_presence):
        campaign.main()
