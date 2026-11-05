"""Action-memory contracts without torchvision, downloads, or a training run."""
from copy import deepcopy
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from drone_nav.action_temporal_model import (
    ACTION_SCALE, FEATURE_DIM, PARENT_MODEL_CONTRACT,
    ActionTemporalPlannerSession, ActionTemporalWaypointPlanner,
    context_length_from_contract, contract_metadata, encoder_sha256,
    load_action_temporal_state, model_contract,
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


@pytest.fixture(autouse=True)
def one_thread():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    yield
    torch.set_num_threads(old_threads)


def make_model(context_length=64):
    parent = FakeParent()
    model = ActionTemporalWaypointPlanner(parent=parent, context_length=context_length)
    model.load_parent({"model_contract": PARENT_MODEL_CONTRACT, "model": parent.state_dict()}, checkpoint_sha256="a" * 64)
    return model


def inputs(batch=2, steps=4):
    features = torch.randn(batch, steps, FEATURE_DIM) * .1
    states = torch.randn(batch, steps, 13) * .1
    actions = (torch.rand(batch, steps, 9) - .5) * torch.tensor(ACTION_SCALE)
    actions[..., -1] = 1
    actions[:, 0] = 0
    return features, states, actions, torch.full((batch,), steps, dtype=torch.long)


def activate_residual(model):
    with torch.no_grad():
        model.residual.weight.normal_(std=.05)


def test_default_candidate_uses_explicit_128_context_contract():
    model = ActionTemporalWaypointPlanner(parent=FakeParent())
    assert model.context_length == 128
    assert model.model_contract == model_contract(128)
    assert model.parameter_metadata()["maximum_context_span_seconds"] == 12.7


@pytest.mark.parametrize("context", [64, 128])
def test_distinct_explicit_contexts_and_metadata_counts(context):
    model = make_model(context)
    metadata = model.parameter_metadata()
    assert model.model_contract == model_contract(context)
    assert context_length_from_contract(model.model_contract) == context
    assert metadata["context_length"] == context
    assert metadata["maximum_context_span_seconds"] == (context - 1) / 10
    assert metadata["temporal_parameters"] == metadata["trainable_parameters"] == 1_385_993
    assert metadata["total_parameters"] == metadata["parent_parameters"] + metadata["temporal_parameters"]
    assert metadata["trainable_parent_parameters"] == 0
    assert metadata["action_scale"] == list(ACTION_SCALE)
    assert metadata["action_alignment"] == "observation_i_uses_executed_commands_i_minus_1_only"
    assert all(metadata[key] == value for key, value in contract_metadata(context).items())


@pytest.mark.parametrize("context", [16, 63, 127, 256, True, 64.0, "64", None])
def test_invalid_or_implicit_contexts_rejected(context):
    with pytest.raises(ValueError, match="64 or 128"):
        ActionTemporalWaypointPlanner(context_length=context, parent=FakeParent())


def test_zero_residual_matches_frozen_endpoint_and_exposes_training_components():
    model = make_model()
    features, states, actions, lengths = inputs()
    lengths[0] = 1
    output = model.forward_components(features, states, actions, lengths)
    endpoint = torch.cat((features[torch.arange(2), lengths - 1], states[torch.arange(2), lengths - 1] / model.parent.state_scale), dim=-1)
    expected = torch.tanh(model.parent.head(endpoint).reshape(2, 3, 3)) * model.parent.waypoint_scale
    assert set(output) == {"prediction", "parent_prediction", "logit_residual"}
    torch.testing.assert_close(output["prediction"], expected, rtol=0, atol=0)
    torch.testing.assert_close(output["parent_prediction"], expected, rtol=0, atol=0)
    torch.testing.assert_close(model.parent_prediction(features, states, lengths), expected, rtol=0, atol=0)
    assert torch.count_nonzero(output["logit_residual"]) == 0
    assert not output["parent_prediction"].requires_grad
    assert output["prediction"].requires_grad


def test_real_action_conditioning_uses_declared_scaling_and_missingness():
    model = make_model()
    activate_residual(model)
    features, states, actions, lengths = inputs()
    captured = []
    hook = model.projection.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach().clone()))
    conditioned = model(features, states, actions, lengths)
    hook.remove()
    torch.testing.assert_close(captured[0][..., -9:], actions / torch.tensor(ACTION_SCALE), rtol=0, atol=0)
    missing = model(features, states, torch.zeros_like(actions), lengths)
    assert not torch.allclose(conditioned, missing)
    assert (conditioned.abs() <= model.parent.waypoint_scale).all()


@pytest.mark.parametrize("context", [64, 128])
def test_future_padding_ignored_with_finite_gradients_and_no_window_carry(context):
    model = make_model(context)
    activate_residual(model)
    features, states, actions, lengths = inputs(steps=context)
    lengths[:] = torch.tensor([2, context // 2])
    expected = model(features, states, actions, lengths)
    for row, length in enumerate(lengths):
        features[row, length:] = float("nan")
        states[row, length:] = float("inf")
        actions[row, length:] = float("nan")
    actual = model(features, states, actions, lengths)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    torch.testing.assert_close(model(features[:1, :2], states[:1, :2], actions[:1, :2], torch.tensor([2])), actual[:1], rtol=1e-6, atol=1e-7)
    # Running another unrelated window cannot alter a future repeat.
    model(*inputs(batch=1, steps=5))
    torch.testing.assert_close(model(features, states, actions, lengths), expected, rtol=0, atol=0)


def test_parent_is_independent_frozen_and_bn_statistics_stay_fixed():
    parent = FakeParent()
    model = ActionTemporalWaypointPlanner(parent=parent)
    model.load_parent({"model_contract": PARENT_MODEL_CONTRACT, "model": parent.state_dict()}, checkpoint_sha256="a" * 64)
    before = deepcopy(model.parent.state_dict())
    model.train()
    activate_residual(model)
    images = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    features = model.encode_frames(images).unsqueeze(1)
    states = torch.zeros(2, 1, 13)
    actions = torch.zeros(2, 1, 9)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
    model(features, states, actions, torch.ones(2, dtype=torch.long)).square().mean().backward()
    optimizer.step()
    assert all(not module.training for module in model.parent.modules())
    assert all(not p.requires_grad and p.grad is None for p in model.parent.parameters())
    for key, value in before.items():
        torch.testing.assert_close(model.parent.state_dict()[key], value, rtol=0, atol=0)
    with torch.no_grad():
        parent.head[-1].bias.add_(1)
    assert not torch.equal(parent.head[-1].bias, model.parent.head[-1].bias)


def test_encoding_requires_explicit_parent_and_matches_normalization():
    model = ActionTemporalWaypointPlanner(parent=FakeParent())
    images = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    with pytest.raises(ValueError, match="original parent"):
        model.encode_frames(images)
    with pytest.raises(ValueError, match="original parent"):
        model(*inputs())
    model = make_model()
    actual = model.encode_frames(images)
    with torch.no_grad():
        pixels = (images.permute(0, 3, 1, 2).contiguous().float() / 255 - model.parent.image_mean) / model.parent.image_std
        expected = model.parent.pool(model.parent.backbone(pixels)).flatten(1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not actual.requires_grad and actual.grad_fn is None
    assert model.parameter_metadata()["encoder_sha256"] == encoder_sha256(model.parent)
    with pytest.raises(ValueError, match="uint8"):
        model.encode_frames(images.float())
    with pytest.raises(ValueError, match="224"):
        model.encode_frames(images[:, :96])


@pytest.mark.parametrize("context", [64, 128])
def test_streaming_matches_training_window_caps_history_and_resets_flight(context):
    model = make_model(context)
    activate_residual(model)
    session = ActionTemporalPlannerSession(model)
    image = torch.zeros(224, 224, 3, dtype=torch.uint8)
    state = torch.zeros(13)
    action = torch.tensor([.2, -.1, .1, .3, .1, -.2, .1, .4, 1.])
    # Replacing only image encoding keeps this a cheap exact session/head test.
    # A distinct feature value for each frame also checks eviction order.
    calls = []
    def encode(images):
        calls.append(images.shape[0])
        return torch.full((1, FEATURE_DIM), float(len(calls)) / 100)
    with patch.object(model, "encode_frames", side_effect=encode):
        for index in range(context + 2):
            actual = session.predict(image, state + index / 100, torch.zeros(9) if index == 0 else action)
        assert calls == [1] * (context + 2)
        assert len(session.features) == len(session.states) == len(session.actions) == context
        assert session.features[0][0].item() == pytest.approx(.03)
        features = torch.stack(tuple(session.features)).unsqueeze(0)
        states = torch.stack(tuple(session.states)).unsqueeze(0)
        actions = torch.stack(tuple(session.actions)).unsqueeze(0)
        expected = model(features, states, actions, torch.tensor([context]))[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        state_before, action_before = session.states[-1].clone(), session.actions[-1].clone()
        state.add_(100)
        action.zero_()
        torch.testing.assert_close(session.states[-1], state_before, rtol=0, atol=0)
        torch.testing.assert_close(session.actions[-1], action_before, rtol=0, atol=0)
        session.reset()
        assert not session.features and not session.states and not session.actions
        with pytest.raises(ValueError, match="first observation"):
            session.predict(image, torch.zeros(13), action_before)
        assert not session.features
    # Use the same encoded frame for both fresh sessions to compare reset.
    with patch.object(model, "encode_frames", return_value=torch.ones(1, FEATURE_DIM) * .01):
        reset = session.predict(image, torch.zeros(13), torch.zeros(9))
        fresh = ActionTemporalPlannerSession(model).predict(image, torch.zeros(13), torch.zeros(9))
    torch.testing.assert_close(reset, fresh, rtol=0, atol=0)


@pytest.mark.parametrize("context", [64, 128])
def test_strict_checkpoint_roundtrip_rejects_context_semantics_hash_and_tensor_changes(context):
    model = make_model(context)
    activate_residual(model)
    batch = inputs()
    expected = model(*batch)
    saved = {"model_contract": model.model_contract, "model_metadata": model.parameter_metadata(), "model": deepcopy(model.state_dict())}
    restored = ActionTemporalWaypointPlanner(context_length=context, parent=FakeParent())
    load_action_temporal_state(restored, saved)
    torch.testing.assert_close(restored(*batch), expected, rtol=0, atol=0)
    for changes, message in [
        ({"model_contract": model_contract(128 if context == 64 else 64)}, "contract"),
        ({"model_contract": PARENT_MODEL_CONTRACT}, "contract"),
        ({"model_metadata": dict(saved["model_metadata"], action_alignment="current_interval")}, "semantics"),
        ({"model_metadata": dict(saved["model_metadata"], context_length=16)}, "semantics"),
        ({"model_metadata": dict(saved["model_metadata"], parent_loaded=False)}, "provenance"),
        ({"model_metadata": dict(saved["model_metadata"], encoder_sha256="f" * 64)}, "restored model"),
        ({"model_metadata": dict(saved["model_metadata"], temporal_parameters=1)}, "restored model"),
        ({"model_metadata": dict(saved["model_metadata"], unknown="ignored?")}, "restored model"),
    ]:
        with pytest.raises(ValueError, match=message):
            load_action_temporal_state(restored, dict(saved, **changes))
    altered = deepcopy(saved)
    altered["model"]["action_scale"][0] = .8
    with pytest.raises(ValueError, match="scale tensor"):
        load_action_temporal_state(restored, altered)
    incomplete = dict(saved["model"])
    incomplete.pop("residual.bias")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_action_temporal_state(restored, dict(saved, model=incomplete))
    with pytest.raises(ValueError, match="model_metadata"):
        load_action_temporal_state(restored, {"model_contract": model.model_contract, "model": saved["model"]})


def test_shape_length_and_action_contract_validation():
    model = make_model()
    features, states, actions, lengths = inputs()
    for bad_lengths in (torch.tensor([0, 4]), torch.tensor([1, 5]), lengths.float(), lengths[:1]):
        with pytest.raises(ValueError, match="lengths"):
            model(features, states, actions, bad_lengths)
    with pytest.raises(ValueError, match="features"):
        model(*inputs(steps=65))
    with pytest.raises(ValueError, match="states"):
        model(features, states[..., :12], actions, lengths)
    with pytest.raises(ValueError, match="actions"):
        model(features, states, actions[..., :8], lengths)
    for coordinate, value in ((0, .66), (2, .51), (3, 1.01), (8, .5), (0, float("nan"))):
        bad = actions.clone()
        bad[0, 1, coordinate] = value
        with pytest.raises(ValueError, match="finite bounded"):
            model(features, states, bad, lengths)
    bad = actions.clone()
    bad[0, 1, -1] = 0
    with pytest.raises(ValueError, match="zero missing"):
        model(features, states, bad, lengths)


def test_parent_contract_does_not_accept_existing_memory_checkpoints():
    model = make_model()
    for contract in (None, "mobilenetv3large224-state13-context16-gru256-waypoints3-v1", model.model_contract):
        with pytest.raises(ValueError, match="parent model contract"):
            model.load_parent({"model_contract": contract, "model": model.parent.state_dict()})
    with pytest.raises(ValueError, match="missing model"):
        model.load_parent({"model_contract": PARENT_MODEL_CONTRACT})
    with pytest.raises(ValueError, match="SHA256"):
        model.load_parent({"model_contract": PARENT_MODEL_CONTRACT, "model": model.parent.state_dict()}, checkpoint_sha256="bad")
