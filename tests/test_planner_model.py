"""Contract, spatial information, and transfer-learning checks; no weights fetched."""
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from torch import nn

from drone_nav.planner_model import MODEL_CONTRACT, MobileNetWaypointPlanner, load_planner_state


@pytest.fixture
def model():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    # Even a mistakenly introduced implicit fetch must fail rather than download.
    with patch("torch.hub.download_url_to_file", side_effect=AssertionError("tests must not download weights")):
        result = MobileNetWaypointPlanner(pretrained=False)
        yield result
    torch.set_num_threads(old_threads)


def test_image_state_contract_normalization_and_bounds(model):
    images = torch.full((2, 224, 224, 3), 255, dtype=torch.uint8)
    state = torch.zeros(2, 13)
    seen = []
    hook = model.backbone.register_forward_pre_hook(lambda _, args: seen.append(args[0].detach().clone()))
    model.eval()
    with torch.inference_mode():
        output = model(images, state)
    hook.remove()
    assert output.shape == (2, 3, 3)
    assert torch.isfinite(output).all()
    assert torch.all(output.abs() <= model.waypoint_scale)
    assert seen[0].is_contiguous()
    torch.testing.assert_close(seen[0], ((torch.ones(2, 3, 224, 224) - model.image_mean) / model.image_std))
    for bad_images, bad_state, message in [
        (images.float(), state, "uint8"),
        (images[:, :96, :96], state, "224"),
        (images.unsqueeze(1), state, "224"),
        (images, state[:, :12], "13"),
    ]:
        with pytest.raises(ValueError, match=message):
            model(bad_images, bad_state)


def test_spatial_pool_matches_adaptive_7_to_2(model):
    features = torch.arange(2 * 960 * 7 * 7, dtype=torch.float32).reshape(2, 960, 7, 7)
    pooled = model.pool(features)
    assert pooled.shape == (2, 960, 2, 2)
    torch.testing.assert_close(pooled, nn.functional.adaptive_avg_pool2d(features, (2, 2)))
    assert not torch.equal(pooled[:, :, 0, 0], pooled[:, :, 1, 1])
    assert model.head[0].in_features == 960 * 2 * 2 + 13


def test_nchw_materialization_preserves_values_and_gradients():
    image = torch.randn(2, 224, 224, 3, requires_grad=True)
    weights = torch.randn(2, 3, 224, 224)
    original = image.permute(0, 3, 1, 2).float() / 255.0
    contiguous = image.permute(0, 3, 1, 2).contiguous().float() / 255.0
    assert contiguous.is_contiguous()
    torch.testing.assert_close(contiguous, original, rtol=0, atol=0)
    before = torch.autograd.grad((original * weights).sum(), image)[0]
    after = torch.autograd.grad((contiguous * weights).sum(), image)[0]
    torch.testing.assert_close(after, before, rtol=0, atol=0)


def test_backbone_phase_gradients_and_batch_norm_stability(model):
    images = torch.randint(0, 256, (1, 224, 224, 3), dtype=torch.uint8)
    state = torch.zeros(1, 13)
    batch_norms = [m for m in model.backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    before = [(m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone()) for m in batch_norms]
    assert model.configure_phase(19) == "head"
    model.train()
    assert all(not m.training for m in batch_norms)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    model(images, state).square().mean().backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.head.parameters())

    model.zero_grad(set_to_none=True)
    assert model.configure_phase(20) == "finetune"
    blocks = list(model.backbone.children())
    assert not any(p.requires_grad for block in blocks[:-3] for p in block.parameters())
    assert all(p.requires_grad for block in blocks[-3:] for p in block.parameters())
    model(images, state).square().mean().backward()
    assert all(p.grad is None for block in blocks[:-3] for p in block.parameters())
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for block in blocks[-3:] for p in block.parameters())
    for module, expected in zip(batch_norms, before):
        for actual, saved in zip((module.running_mean, module.running_var, module.num_batches_tracked), expected):
            torch.testing.assert_close(actual, saved, rtol=0, atol=0)


def test_parameter_metadata_tracks_actual_phase(model):
    metadata = model.parameter_metadata()
    assert metadata["model_contract"] == MODEL_CONTRACT
    assert metadata["initialized_from"] is None
    assert 4_900_000 < metadata["total_parameters"] < 5_000_000
    assert metadata["total_parameters"] == metadata["backbone_parameters"] + metadata["head_parameters"]
    assert metadata["trainable_parameters"] == metadata["head_parameters"]
    assert metadata["trainable_backbone_parameters"] == 0
    assert metadata["batch_norm_running_stats"] == "frozen"
    model.configure_phase(20)
    fine = model.parameter_metadata()
    assert fine["trainable_parameters"] > metadata["trainable_parameters"]
    assert fine["trainable_parameters"] == sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert fine["total_parameters"] == metadata["total_parameters"]


@pytest.mark.parametrize("contract", [None, "cnn96x4-state13-world-velocity-yaw-v1", "unknown"])
def test_checkpoint_rejects_old_or_missing_contract(model, contract):
    with pytest.raises(ValueError, match="contract"):
        load_planner_state(model, {"model_contract": contract, "model": model.state_dict()})


def test_checkpoint_roundtrip_and_strict_state(model):
    saved = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        model.head[-1].bias.add_(1)
    load_planner_state(model, {"model_contract": MODEL_CONTRACT, "model": saved})
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, saved[key], rtol=0, atol=0)
    incomplete = dict(saved)
    incomplete.pop("head.2.bias")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_planner_state(model, {"model_contract": MODEL_CONTRACT, "model": incomplete})
    with pytest.raises(ValueError, match="missing model"):
        load_planner_state(model, {"model_contract": MODEL_CONTRACT})
