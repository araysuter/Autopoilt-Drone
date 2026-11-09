import inspect

import pytest
import torch
from torch import nn

from drone_nav.slam_model import SlamVelocityPolicy, MODEL_CONTRACT, STATE_ORDER
from drone_nav.velocity_model import MODEL_CONTRACT as VELOCITY_CONTRACT


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 512, 1)
        self.norm = nn.BatchNorm2d(512)

    def forward_features(self, images):
        return self.norm(self.projection(torch.nn.functional.avg_pool2d(images, 56)))


def policy(seed=19):
    torch.manual_seed(seed)
    return SlamVelocityPolicy(backbone=TinyBackbone())


def inputs(steps=3, batch=1):
    return (torch.randint(0, 256, (batch, steps, 224, 224, 3), dtype=torch.uint8),
            torch.randn(batch, steps, 13), torch.rand(batch, steps, 3, 32, 32))


def test_shapes_new_local_contract_and_action_scales():
    model = policy().eval()
    images, states, maps = inputs(batch=2)
    actions, hidden = model.sequence(images, states, maps)
    assert actions.shape == (2, 3, 3) and hidden.shape == (2, 512)
    assert torch.isfinite(actions).all() and actions.abs().max() <= 1
    assert model.memory.input_size == 640 and model.memory.hidden_size == 512
    assert model.telemetry[0].in_features == 13
    assert list(inspect.signature(model.forward).parameters) == ['images', 'states', 'maps', 'hidden']
    metadata = model.metadata()
    assert metadata['model_contract'] == MODEL_CONTRACT != VELOCITY_CONTRACT
    assert metadata['map_shape'] == [3, 32, 32] and metadata['map_features'] == 64
    assert metadata['map_spatial_grid'] == [64, 4, 4]
    assert metadata['map_channels'] == ['occupied', 'observed_free', 'visited']
    assert model.map_encoder[7].in_features == 1024
    assert metadata['state_order'] == list(STATE_ORDER) and len(STATE_ORDER) == 13
    assert metadata['gps_input'] is False and metadata['previous_action_dim'] == 0
    assert metadata['altitude_target_m'] == 1. and metadata['simulator_only'] is True
    assert metadata['parameters'] == sum(p.numel() for p in model.parameters())
    torch.testing.assert_close(model.physical_commands(torch.ones(1, 3)), torch.tensor([[.55, .55, .8]]))


def test_sequence_matches_streaming_and_carried_chunks_without_internal_reset():
    model = policy().eval()
    images, states, maps = inputs(steps=4)
    expected, expected_hidden = model.sequence(images, states, maps)
    hidden = model.initial_state(1)
    actions = []
    for index in range(4):
        action, hidden = model(images[:, index], states[:, index], maps[:, index], hidden)
        actions.append(action)
    torch.testing.assert_close(torch.stack(actions, 1), expected)
    torch.testing.assert_close(hidden, expected_hidden)
    first, hidden = model.sequence(images[:, :2], states[:, :2], maps[:, :2])
    second, actual_hidden = model.sequence(images[:, 2:], states[:, 2:], maps[:, 2:], hidden.detach())
    torch.testing.assert_close(torch.cat((first, second), 1), expected)
    torch.testing.assert_close(actual_hidden, expected_hidden)
    reset, _ = model.sequence(images[:, 2:], states[:, 2:], maps[:, 2:])
    assert not torch.equal(reset, second)


def test_all_components_train_with_finite_nonzero_gradients_and_frozen_bn_stats():
    model = policy().train()
    images, states, maps = inputs()
    previous_mean = model.backbone.norm.running_mean.clone()
    previous_variance = model.backbone.norm.running_var.clone()
    actions, hidden = model.sequence(images, states, maps)
    assert hidden.grad_fn is not None
    (actions - .4).square().mean().backward()
    for name, parameter in model.named_parameters():
        assert parameter.requires_grad, name
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    for parameter in (model.backbone.projection.weight, model.visual[0].weight,
                      model.telemetry[0].weight, model.map_encoder[0].weight,
                      model.memory.weight_hh, model.control[-1].weight):
        assert parameter.grad.abs().sum() > 0
    torch.testing.assert_close(previous_mean, model.backbone.norm.running_mean, rtol=0, atol=0)
    torch.testing.assert_close(previous_variance, model.backbone.norm.running_var, rtol=0, atol=0)


def test_visible_and_zero_map_arms_share_initialization_but_maps_affect_policy():
    visible = policy().eval()
    zero = policy().eval()
    for name, value in visible.state_dict().items():
        torch.testing.assert_close(value, zero.state_dict()[name], rtol=0, atol=0)
    images, states, maps = inputs()
    actual, actual_hidden = visible.sequence(images, states, maps)
    ablated, ablated_hidden = zero.sequence(images, states, torch.zeros_like(maps))
    assert not torch.equal(actual, ablated)
    assert not torch.equal(actual_hidden, ablated_hidden)
    shared, shared_hidden = zero.sequence(images, states, maps)
    torch.testing.assert_close(actual, shared, rtol=0, atol=0)
    torch.testing.assert_close(actual_hidden, shared_hidden, rtol=0, atol=0)


def test_map_and_sequence_shape_contracts_reject_legacy_or_malformed_inputs():
    model = policy().eval()
    images, states, maps = inputs()
    with pytest.raises(ValueError, match='floating local maps'):
        model(images[:, 0], states[:, 0], maps[:, 0].to(torch.uint8), model.initial_state(1))
    with pytest.raises(ValueError, match='floating local maps'):
        model.sequence(images, states, maps[:, :, :, :16])
    with pytest.raises(ValueError, match='local state'):
        model.sequence(images, states[:, :, :12], maps)
    with pytest.raises(ValueError, match='nonempty uint8 RGB'):
        model.sequence(images[:, :0], states[:, :0], maps[:, :0])
    with pytest.raises(ValueError, match='nonempty uint8 RGB'):
        model.sequence(images.float(), states, maps)


def test_map_projection_retains_left_right_obstacle_position():
    model = policy().eval()
    left = torch.zeros(1, 3, 32, 32)
    left[:, 0, 12:16, 6:10] = 1.
    left[:, 2, 16, 16] = 1.
    right = left.clone()
    right[:, 0] = left[:, 0].flip(-1)
    assert left.sum() == right.sum()
    left_features, right_features = model.encode_map(left), model.encode_map(right)
    assert not torch.allclose(left_features, right_features, rtol=1e-5, atol=1e-7)
    images, states, _ = inputs(steps=1)
    left_action, left_hidden = model(images[:, 0], states[:, 0], left, model.initial_state(1))
    right_action, right_hidden = model(images[:, 0], states[:, 0], right, model.initial_state(1))
    assert not torch.equal(left_action, right_action)
    assert not torch.equal(left_hidden, right_hidden)
