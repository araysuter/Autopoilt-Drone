"""Full-student gradients and legacy-equivalent inference without a training run."""
from copy import deepcopy
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from drone_nav.action_temporal_model import (
    ACTION_SCALE, FEATURE_DIM, PARENT_MODEL_CONTRACT, ActionTemporalWaypointPlanner,
)
from drone_nav.full_finetune_model import (
    CONTEXT_LENGTH, MODEL_CONTRACT, FullFinetunePlannerSession, FullFinetuneWaypointPlanner,
    contract_metadata, initialize_from_memory_checkpoint, load_full_finetune_state,
)


class FakeParent(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.AvgPool2d(32), nn.Conv2d(3, 8, 1), nn.BatchNorm2d(8), nn.SiLU(),
            nn.Conv2d(8, 960, 1), nn.BatchNorm2d(960), nn.SiLU(),
        )
        self.pool = nn.AvgPool2d(4, 3)
        self.head = nn.Sequential(nn.Linear(FEATURE_DIM + 13, 16), nn.ReLU(), nn.Linear(16, 9))
        self.register_buffer("image_mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        self.register_buffer("state_scale", torch.tensor([4, 4, 2, .8, .8, .5, torch.pi, torch.pi, torch.pi, 4, 4, 4, 2]))
        self.register_buffer("waypoint_scale", torch.tensor([2., 2., .5]).reshape(1, 1, 3))


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    yield
    torch.set_num_threads(old)


def source_checkpoint():
    parent = FakeParent()
    source = ActionTemporalWaypointPlanner(parent=parent, context_length=128)
    source.load_parent({"model_contract": PARENT_MODEL_CONTRACT, "model": parent.state_dict()}, checkpoint_sha256="a" * 64)
    # A trained nonzero residual is essential: it exposes the encoder->memory
    # path and meaningful gradients through projection/GRU from the first step.
    with torch.no_grad():
        source.residual.weight.normal_(std=.02)
        source.residual.bias.normal_(std=.01)
    saved = {"model_contract": source.model_contract, "model_metadata": source.parameter_metadata(),
             "model": deepcopy(source.state_dict()), "optimizer": {"must_not_be_loaded": True}}
    return source, saved


def make_model():
    source, saved = source_checkpoint()
    model = FullFinetuneWaypointPlanner(parent=FakeParent())
    initialize_from_memory_checkpoint(model, saved, checkpoint_sha256="b" * 64, expected_sha256="b" * 64)
    return model, source, saved


def inputs(batch=2, steps=4):
    images = torch.randint(0, 256, (batch, steps, 224, 224, 3), dtype=torch.uint8)
    states = torch.randn(batch, steps, 13) * .1
    actions = (torch.rand(batch, steps, 9) - .5) * torch.tensor(ACTION_SCALE)
    actions[..., -1] = 1
    actions[:, 0] = 0
    lengths = torch.full((batch,), steps, dtype=torch.long)
    return images, states, actions, lengths


def test_new_contract_requires_128_and_explicit_initialization():
    model = FullFinetuneWaypointPlanner(parent=FakeParent())
    assert model.model_contract == MODEL_CONTRACT
    assert model.context_length == CONTEXT_LENGTH == 128
    assert contract_metadata()["hidden_state"] == "zero_at_every_window_no_cross_flight_state"
    with pytest.raises(ValueError, match="explicitly identified"):
        model(*inputs())
    for context in (64, 127, 129, True, 128., "128", None):
        with pytest.raises(ValueError, match="128"):
            FullFinetuneWaypointPlanner(parent=FakeParent(), context_length=context)


def test_epoch_zero_exact_legacy_outputs_and_source_is_independent():
    model, source, _ = make_model()
    model.eval()
    source.eval()
    images, states, actions, lengths = inputs()
    lengths[0] = 1
    batch, steps = images.shape[:2]
    features = source.encode_frames(images.reshape(batch * steps, 224, 224, 3)).reshape(batch, steps, FEATURE_DIM)
    expected = source.forward_components(features, states, actions, lengths)
    actual = model.forward_components(images, states, actions, lengths)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert actual["parent_prediction"].requires_grad  # Student head, not a teacher target.
    for key, value in source.state_dict().items():
        torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
    assert next(model.parameters()).data_ptr() != next(source.parameters()).data_ptr()
    metadata = model.parameter_metadata()
    assert metadata["total_parameters"] == source.parameter_metadata()["total_parameters"]
    assert metadata["trainable_parameters"] == metadata["total_parameters"]
    assert metadata["trainable_parent_parameters"] == metadata["parent_parameters"]
    assert metadata["initialization_checkpoint_sha256"] == "b" * 64
    assert metadata["parent_checkpoint_sha256"] == "a" * 64


def test_raw_backward_reaches_every_student_group_bn_affine_and_changes_weights():
    model, source, _ = make_model()
    source_before = deepcopy(source.state_dict())
    model.train()
    before = deepcopy(model.state_dict())
    bn_modules = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert bn_modules and all(not m.training and m.weight.requires_grad and m.bias.requires_grad for m in bn_modules)
    assert all(p.requires_grad for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    prediction = model(*inputs())
    target = torch.full_like(prediction, .3)
    (prediction - target).square().mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name
    optimizer.step()
    for name, param in model.named_parameters():
        assert not torch.equal(param, before[name]), name
    for name, buffer in model.named_buffers():
        torch.testing.assert_close(buffer, before[name], rtol=0, atol=0)
    for name, value in source.state_dict().items():
        torch.testing.assert_close(value, source_before[name], rtol=0, atol=0)
    model.eval()
    model.train()
    assert all(not m.training for m in bn_modules)
    assert all(p.requires_grad for p in model.parameters())


def test_encoder_gradient_from_memory_branch_without_endpoint_head_path():
    model, _, _ = make_model()
    output = model.forward_components(*inputs())
    output["logit_residual"].square().mean().backward()
    for module in (model.parent.backbone, model.projection, model.cell, model.residual):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                   for p in module.parameters())
    assert all(p.grad is None for p in model.parent.head.parameters())


def test_padding_future_rows_and_unrelated_windows_do_not_affect_output():
    model, _, _ = make_model()
    images, states, actions, lengths = inputs(steps=5)
    lengths[:] = torch.tensor([2, 4])
    expected = model(images, states, actions, lengths)
    for row, length in enumerate(lengths):
        images[row, length:] = 255
        states[row, length:] = float("nan")
        actions[row, length:] = float("inf")
    torch.testing.assert_close(model(images, states, actions, lengths), expected, rtol=0, atol=0)
    trimmed = model(images[:1, :2], states[:1, :2], actions[:1, :2], torch.tensor([2]))
    torch.testing.assert_close(trimmed, expected[:1], rtol=1e-6, atol=1e-7)
    model(*inputs(batch=1, steps=3))
    torch.testing.assert_close(model(images, states, actions, lengths), expected, rtol=0, atol=0)


def test_session_caps_window_uses_previous_actions_and_resets():
    model, _, _ = make_model()
    session = FullFinetunePlannerSession(model)
    image = torch.zeros(224, 224, 3, dtype=torch.uint8)
    state = torch.zeros(13)
    action = torch.tensor([.2, -.1, .1, .3, .1, -.2, .1, .4, 1.])
    calls = []
    def encode(images):
        calls.append(images.shape[0])
        return torch.full((1, FEATURE_DIM), len(calls) / 100)
    with patch.object(model, "encode_frames", side_effect=encode):
        for index in range(130):
            actual = session.predict(image, state + index / 100, torch.zeros(9) if index == 0 else action)
        assert calls == [1] * 130
        assert len(session.features) == len(session.states) == len(session.actions) == 128
        assert session.features[0][0].item() == pytest.approx(.03)
        expected = model.forward_features(torch.stack(tuple(session.features))[None],
            torch.stack(tuple(session.states))[None], torch.stack(tuple(session.actions))[None], torch.tensor([128]))[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        session.reset()
        assert not session.features and not session.states and not session.actions
        with pytest.raises(ValueError, match="first observation"):
            session.predict(image, state, action)
    with patch.object(model, "encode_frames", return_value=torch.ones(1, FEATURE_DIM) * .01):
        reset = session.predict(image, state, torch.zeros(9))
        fresh = FullFinetunePlannerSession(model).predict(image, state, torch.zeros(9))
    torch.testing.assert_close(reset, fresh, rtol=0, atol=0)


def test_strict_initialization_and_new_contract_checkpoint_roundtrip():
    model, source, saved = make_model()
    with pytest.raises(ValueError, match="selected artifact"):
        initialize_from_memory_checkpoint(model, saved, checkpoint_sha256="b" * 64, expected_sha256="c" * 64)
    with pytest.raises(ValueError, match="SHA256"):
        initialize_from_memory_checkpoint(model, saved, checkpoint_sha256="bad", expected_sha256="bad")
    changed = deepcopy(saved)
    changed["model_metadata"]["action_alignment"] = "current_interval"
    with pytest.raises(ValueError, match="semantics"):
        initialize_from_memory_checkpoint(model, changed, checkpoint_sha256="b" * 64, expected_sha256="b" * 64)
    # Mutable student encoder identity must survive a new-contract restore and
    # differs from the original frozen encoder after actual training updates.
    with torch.no_grad():
        model.parent.backbone[1].weight.add_(.1)
    assert model.parameter_metadata()["encoder_sha256"] != source.parameter_metadata()["encoder_sha256"]
    new = {"model_contract": MODEL_CONTRACT, "model_metadata": model.parameter_metadata(),
           "model": deepcopy(model.state_dict())}
    restored = FullFinetuneWaypointPlanner(parent=FakeParent())
    load_full_finetune_state(restored, new)
    batch = inputs()
    torch.testing.assert_close(restored(*batch), model(*batch), rtol=0, atol=0)
    assert restored.parameter_metadata() == model.parameter_metadata()
    with pytest.raises(ValueError, match="contract"):
        load_full_finetune_state(restored, saved)
    for changes, match in [
        ({"initialization_checkpoint_sha256": None}, "provenance"),
        ({"encoder_sha256": "c" * 64}, "restored model"),
        ({"trainable_parent_parameters": 0}, "restored model"),
        ({"batch_norm_affine_parameters": "frozen"}, "semantics"),
        ({"unknown": "ignored?"}, "restored model"),
    ]:
        with pytest.raises(ValueError, match=match):
            load_full_finetune_state(restored, {**new, "model_metadata": {**new["model_metadata"], **changes}})
    for key in ("action_scale", "parent.image_mean", "parent.image_std", "parent.state_scale", "parent.waypoint_scale"):
        bad_scale = deepcopy(new)
        bad_scale["model"][key].flatten()[0] += .1
        with pytest.raises(ValueError, match="scale tensor"):
            load_full_finetune_state(restored, bad_scale)


def test_raw_only_forward_and_action_input_validation():
    model, _, _ = make_model()
    images, states, actions, lengths = inputs()
    with pytest.raises(ValueError, match="uint8"):
        model(images.float(), states, actions, lengths)
    with pytest.raises(ValueError, match="224"):
        model(images[:, :, :96], states, actions, lengths)
    with pytest.raises(ValueError, match="224"):
        model(torch.zeros(2, 4, FEATURE_DIM), states, actions, lengths)
    with pytest.raises(ValueError, match="lengths"):
        model(images, states, actions, torch.tensor([0, 4]))
    actions[0, 1, -1] = .5
    with pytest.raises(ValueError, match="binary availability"):
        model(images, states, actions, lengths)
