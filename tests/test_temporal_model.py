"""Memory contract tests with an injected encoder; no torchvision/downloads."""
from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from drone_nav.temporal_model import (
    CONTEXT_LENGTH, FEATURE_DIM, MODEL_CONTRACT, PARENT_MODEL_CONTRACT,
    TemporalPlannerSession, TemporalWaypointPlanner, encoder_sha256,
    load_temporal_state,
)


class FakeParent(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.AvgPool2d(32), nn.Conv2d(3, 960, 1), nn.BatchNorm2d(960))
        self.pool = nn.AvgPool2d(4, 3)
        self.head = nn.Sequential(nn.Linear(FEATURE_DIM + 13, 16), nn.ReLU(), nn.Linear(16, 9))
        self.register_buffer("image_mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        self.register_buffer("state_scale", torch.tensor([4, 4, 2, .8, .8, .5, torch.pi, torch.pi, torch.pi, 4, 4, 4, 2]))
        self.register_buffer("waypoint_scale", torch.tensor([2., 2., .5]).reshape(1, 1, 3))


@pytest.fixture
def model():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    parent = FakeParent()
    result = TemporalWaypointPlanner(parent)
    result.load_parent({"model_contract": PARENT_MODEL_CONTRACT, "model": parent.state_dict()}, checkpoint_sha256="a" * 64)
    yield result
    torch.set_num_threads(old_threads)


def inputs(batch=3, steps=16):
    return torch.randn(batch, steps, FEATURE_DIM) * .1, torch.randn(batch, steps, 13) * .1


def activate_residual(model):
    with torch.no_grad():
        model.residual.weight.normal_(std=.02)


def test_zero_initialized_residual_exactly_matches_parent_endpoint(model):
    features, states = inputs()
    lengths = torch.tensor([1, 7, 16])
    actual = model.forward_features(features, states, lengths)
    endpoint_features = features[torch.arange(3), lengths - 1]
    endpoint_states = states[torch.arange(3), lengths - 1]
    expected = torch.tanh(model.parent.head(torch.cat((endpoint_features, endpoint_states / model.parent.state_scale), dim=-1)).reshape(3, 3, 3)) * model.parent.waypoint_scale
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (3, 3, 3)
    assert (actual.abs() <= model.parent.waypoint_scale).all()


def test_padding_is_ignored_even_when_nonfinite_and_gradients_remain_finite(model):
    activate_residual(model)
    features, states = inputs(batch=2)
    lengths = torch.tensor([2, 9])
    expected = model(features, states, lengths)
    for row, length in enumerate(lengths):
        features[row, length:] = float("nan")
        states[row, length:] = float("inf")
    actual = model(features, states, lengths)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    # A shorter prefix is mathematically the same window as right padding.
    torch.testing.assert_close(actual[:1], model(features[:1, :2], states[:1, :2], torch.tensor([2])), rtol=1e-6, atol=1e-7)


def test_history_changes_prediction_and_repeated_windows_have_no_hidden_carry(model):
    activate_residual(model)
    features, states = inputs(batch=1)
    lengths = torch.tensor([16])
    before = model(features, states, lengths)
    changed = features.clone()
    changed[:, :-1] += 3
    after = model(changed, states, lengths)
    assert not torch.allclose(before, after)
    torch.testing.assert_close(model(features, states, lengths), before, rtol=0, atol=0)


def test_parent_is_copied_and_frozen_in_training_including_bn(model):
    model.train()
    before = deepcopy(model.parent.state_dict())
    assert all(not module.training for module in model.parent.modules())
    assert all(not p.requires_grad for p in model.parent.parameters())
    activate_residual(model)
    features, states = inputs(batch=2, steps=4)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.001)
    model(features, states, torch.tensor([1, 4])).square().mean().backward()
    assert all(p.grad is None for p in model.parent.parameters())
    assert all(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()) for module in (model.projection, model.cell, model.residual))
    optimizer.step()
    for key, expected in before.items():
        torch.testing.assert_close(model.parent.state_dict()[key], expected, rtol=0, atol=0)
    original = FakeParent()
    copied = TemporalWaypointPlanner(original)
    with torch.no_grad():
        original.head[-1].bias.add_(1)
    assert not torch.equal(copied.parent.head[-1].bias, original.head[-1].bias)


def test_encoding_matches_parent_preprocessing_and_keeps_no_graph(model):
    images = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    features = model.encode_frames(images)
    with torch.no_grad():
        pixels = (images.permute(0, 3, 1, 2).contiguous().float() / 255 - model.parent.image_mean) / model.parent.image_std
        expected = model.parent.pool(model.parent.backbone(pixels)).flatten(1)
    assert features.shape == (2, FEATURE_DIM)
    assert not features.requires_grad and features.grad_fn is None
    torch.testing.assert_close(features, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="uint8"):
        model.encode_frames(images.float())
    with pytest.raises(ValueError, match="224"):
        model.encode_frames(images[:, :96])


def test_session_encodes_latest_once_caps_window_and_reset_has_no_cross_flight_leakage(model):
    activate_residual(model)
    session = TemporalPlannerSession(model)
    calls = []
    handle = model.parent.backbone.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[0]))
    image = torch.randint(0, 256, (224, 224, 3), dtype=torch.uint8)
    state = torch.randn(13) * .1
    for step in range(CONTEXT_LENGTH + 3):
        session.predict(image, state + step / 10)
    handle.remove()
    assert calls == [1] * (CONTEXT_LENGTH + 3)
    assert len(session.features) == len(session.states) == CONTEXT_LENGTH
    expected = model(torch.stack(tuple(session.features)).unsqueeze(0), torch.stack(tuple(session.states)).unsqueeze(0), torch.tensor([16]))[0]
    actual = session.predict(image, state)
    expected_latest = model(torch.stack(tuple(session.features)).unsqueeze(0), torch.stack(tuple(session.states)).unsqueeze(0), torch.tensor([16]))[0]
    torch.testing.assert_close(actual, expected_latest)
    session.reset()
    assert len(session.features) == len(session.states) == 0
    reset = session.predict(image, state)
    fresh = TemporalPlannerSession(model).predict(image, state)
    torch.testing.assert_close(reset, fresh, rtol=0, atol=0)
    assert not torch.allclose(expected, reset)
    # A mutable caller tensor must not rewrite session history.
    saved = session.states[0].clone()
    state.add_(100)
    torch.testing.assert_close(session.states[0], saved, rtol=0, atol=0)


def test_metadata_and_encoder_fingerprint_provenance(model):
    metadata = model.parameter_metadata()
    assert metadata["model_contract"] == MODEL_CONTRACT
    assert metadata["parent_checkpoint_sha256"] == "a" * 64
    assert metadata["encoder_sha256"] == encoder_sha256(model.parent)
    assert metadata["trainable_parameters"] == metadata["temporal_parameters"] == 1_383_689
    assert metadata["total_parameters"] == metadata["parent_parameters"] + metadata["temporal_parameters"]
    assert metadata["trainable_parent_parameters"] == 0
    assert metadata["context_length"] == 16
    assert metadata["maximum_context_span_seconds"] == 1.5
    assert metadata["previous_commands"] == "unavailable_not_used"
    before = encoder_sha256(model.parent)
    with torch.no_grad():
        model.parent.head[-1].bias.add_(1)
    assert encoder_sha256(model.parent) == before
    with torch.no_grad():
        model.parent.image_mean.add_(.01)
    assert encoder_sha256(model.parent) != before


def test_checkpoint_roundtrip_and_encoder_hash_validation(model):
    features, states = inputs(batch=1, steps=3)
    activate_residual(model)
    expected = model(features, states, torch.tensor([3]))
    checkpoint = {"model_contract": MODEL_CONTRACT, "model": deepcopy(model.state_dict()), "model_metadata": model.parameter_metadata()}
    restored = TemporalWaypointPlanner(FakeParent())
    load_temporal_state(restored, checkpoint)
    torch.testing.assert_close(restored(features, states, torch.tensor([3])), expected, rtol=0, atol=0)
    assert restored.parameter_metadata()["parent_checkpoint_sha256"] == "a" * 64
    checkpoint["model_metadata"]["encoder_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="encoder hash"):
        load_temporal_state(restored, checkpoint)
    for contract in (None, PARENT_MODEL_CONTRACT, "unknown"):
        with pytest.raises(ValueError, match="contract"):
            load_temporal_state(restored, {"model_contract": contract, "model": restored.state_dict()})


def test_parent_checkpoint_rejects_incompatible_contract_and_incomplete_state(model):
    for contract in (None, MODEL_CONTRACT, "unknown"):
        with pytest.raises(ValueError, match="contract"):
            model.load_parent({"model_contract": contract, "model": model.parent.state_dict()})
    with pytest.raises(ValueError, match="missing model"):
        model.load_parent({"model_contract": PARENT_MODEL_CONTRACT})
    saved = dict(model.parent.state_dict())
    saved.pop("head.2.bias")
    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_parent({"model_contract": PARENT_MODEL_CONTRACT, "model": saved})


def test_window_contract_rejects_bad_shapes_lengths_and_overlong_history(model):
    features, states = inputs(batch=2)
    for lengths in (torch.tensor([0, 16]), torch.tensor([1, 17]), torch.tensor([1., 16.]), torch.tensor([1])):
        with pytest.raises(ValueError, match="lengths"):
            model(features, states, lengths)
    with pytest.raises(ValueError, match="features"):
        model(torch.zeros(2, 17, FEATURE_DIM), torch.zeros(2, 17, 13), torch.tensor([17, 17]))
    with pytest.raises(ValueError, match="states"):
        model(features, states[..., :12], torch.tensor([1, 16]))
