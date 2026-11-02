"""Training recovery checks on a tiny deterministic synthetic dataset."""
import json
import random
import signal
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from drone_nav.model import NavigationPolicy
from drone_nav.training import main, mounted_nas


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(4)
    path = tmp_path / "data.npz"
    np.savez(path, frames=rng.integers(0, 256, (4, 4, 96, 96, 3), dtype=np.uint8),
             state=rng.normal(size=(4, 13)).astype(np.float32),
             actions=rng.normal(0, .1, (4, 4)).astype(np.float32),
             scene_seeds=np.array([10, 10, 20, 20]))
    return path


def arguments(dataset, run):
    return ["--dataset", str(dataset), "--run-dir", str(run), "--epochs", "2",
            "--batch-size", "1", "--threads", "1", "--max-seconds", "30"]


def read(run):
    return torch.load(run / "latest.pt", weights_only=False)


def test_interrupted_batch_resume_matches_uninterrupted(dataset, tmp_path):
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    main(arguments(dataset, full))
    original = torch.optim.Adam.step
    calls = []
    def interrupt_after_step(optimizer, *args, **kwargs):
        result = original(optimizer, *args, **kwargs)
        calls.append(True)
        signal.raise_signal(signal.SIGTERM)
        return result
    with patch.object(torch.optim.Adam, "step", interrupt_after_step):
        main(arguments(dataset, resumed))
    interrupted = read(resumed)
    assert len(calls) == 1
    assert interrupted["epoch"] == 0 and interrupted["batch_offset"] == 1
    assert interrupted["optimizer"]["state"]
    assert all(key in interrupted for key in ("rng_python", "rng_numpy", "rng_torch", "config", "seed"))
    # Disturb all RNGs: resume must restore saved state.
    random.random(); np.random.random(); torch.rand(3)
    main(arguments(dataset, resumed) + ["--resume", str(resumed / "latest.pt")])
    expected, actual = read(full), read(resumed)
    for key in expected["model"]:
        assert torch.equal(expected["model"][key], actual["model"][key]), key
    for index, state in expected["optimizer"]["state"].items():
        for key, value in state.items():
            assert torch.equal(value, actual["optimizer"]["state"][index][key])
    assert torch.equal(expected["rng_torch"], actual["rng_torch"])
    assert expected["rng_python"] == actual["rng_python"]
    np.testing.assert_equal(expected["rng_numpy"], actual["rng_numpy"])
    manifest = json.loads((resumed / "manifest.json").read_text())
    assert set(manifest["train_scene_seeds"]).isdisjoint(manifest["eval_scene_seeds"])
    assert len(manifest["identity"]["dataset"]) == 64
    assert (resumed / "config.json").exists()
    assert len((resumed / "metrics.jsonl").read_text().splitlines()) == 2
    assert (resumed / "best.pt").exists()


def test_resume_rejects_changed_contents(dataset, tmp_path):
    run = tmp_path / "run"
    main(arguments(dataset, run))
    with np.load(dataset) as source:
        contents = {key: source[key] for key in source.files}
    contents["actions"][0, 0] += .01
    np.savez(dataset, **contents)
    with pytest.raises(ValueError, match="resume dataset"):
        main(arguments(dataset, run) + ["--resume", str(run / "latest.pt")])


def test_nas_requires_actual_mount(tmp_path):
    with pytest.raises(ValueError, match="mounted volume"):
        mounted_nas(tmp_path)
    with pytest.raises(FileNotFoundError):
        mounted_nas(tmp_path / "missing")


def test_model_shapes_normalization_and_limits():
    model = NavigationPolicy()
    frames = torch.zeros(2, 4, 96, 96, 3, dtype=torch.uint8)
    output = model(frames, torch.zeros(2, 13))
    assert output.shape == (2, 4)
    assert torch.all(output.abs() <= model.action_scale)
    with pytest.raises(ValueError, match="uint8"):
        model(frames.float(), torch.zeros(2, 13))


def test_initialize_new_dataset_loads_only_model(dataset, tmp_path):
    original, warm = tmp_path / "original", tmp_path / "warm"
    main(arguments(dataset, original))
    source_checkpoint = read(original)
    with np.load(dataset) as source:
        contents = {key: source[key] for key in source.files}
    contents["actions"] += .1
    contents["scene_seeds"] += 100
    new_data = tmp_path / "corrective.npz"
    np.savez(new_data, **contents)
    # An immediately expired budget exposes initialization before any optimizer steps.
    main(arguments(new_data, warm) + ["--initialize", str(original / "latest.pt"), "--max-seconds", "0.000000001"])
    initialized = read(warm)
    assert initialized["epoch"] == 0 and initialized["batch_offset"] == 0
    assert initialized["optimizer"]["state"] == {}
    assert initialized["best"] == float("inf")
    assert initialized["identity"]["dataset"] != source_checkpoint["identity"]["dataset"]
    for key in source_checkpoint["model"]:
        assert torch.equal(source_checkpoint["model"][key], initialized["model"][key])


def test_explicit_evaluation_rejects_overlapping_scenes(dataset, tmp_path):
    with pytest.raises(ValueError, match="scene seeds overlap"):
        main(arguments(dataset, tmp_path / "run") + ["--eval-dataset", str(dataset)])


def test_metrics_and_patience(dataset, tmp_path):
    run = tmp_path / "run"
    # Constant validation predictions force precisely one stale epoch.
    with patch.object(torch.optim.Adam, "step", lambda self: None):
        main(arguments(dataset, run) + ["--epochs", "10", "--patience", "1"])
    assert read(run)["epoch"] == 2
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 2
    for metric in metrics:
        assert metric["train_mse"] >= 0
        assert metric["epoch_seconds"] > 0 and metric["samples_per_second"] > 0
        assert metric["cumulative_wall_seconds"] > 0
        assert metric["cpu_threads"] == 1 and metric["device"] == "cpu"


def test_fixed_pooling_matches_original_and_contract_validation():
    from drone_nav.model import MODEL_CONTRACT, load_policy_state
    features=torch.randn(3,64,7,7,requires_grad=True)
    expected=torch.nn.functional.adaptive_avg_pool2d(features,(2,2))
    actual=torch.nn.functional.avg_pool2d(features,4,stride=3)
    torch.testing.assert_close(actual,expected)
    g1=torch.autograd.grad(expected.sum(),features,retain_graph=True)[0]
    g2=torch.autograd.grad(actual.sum(),features)[0]
    torch.testing.assert_close(g1,g2)
    model=NavigationPolicy()
    load_policy_state(model,{'model_contract':MODEL_CONTRACT,'model':model.state_dict()})
    with pytest.raises(ValueError,match='Incompatible model contract'):
        load_policy_state(model,{'model_contract':'different','model':model.state_dict()})
    with pytest.warns(UserWarning,match='Legacy checkpoint'):
        load_policy_state(model,{'model':model.state_dict()})


@pytest.mark.parametrize('bad_loss',[float('nan'),float('inf'),-float('inf')])
def test_single_loss_read_rejects_nonfinite_before_backward(dataset,tmp_path,bad_loss):
    loss=torch.tensor(bad_loss,requires_grad=True)
    original_item=torch.Tensor.item
    reads=[]
    def item(tensor,*args,**kwargs):
        if tensor is loss:
            reads.append(True)
        return original_item(tensor,*args,**kwargs)
    with patch('drone_nav.training.nn.functional.mse_loss',return_value=loss), \
         patch.object(torch.Tensor,'item',item), \
         patch.object(torch.Tensor,'backward') as backward, \
         patch.object(torch.optim.Adam,'step') as optimizer_step:
        with pytest.raises(ValueError,match='nonfinite training loss'):
            main(arguments(dataset,tmp_path/'nonfinite'))
    assert reads == [True]
    backward.assert_not_called()
    optimizer_step.assert_not_called()
