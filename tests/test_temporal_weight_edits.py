"""Direct edit audit and artifact safety; no training or simulator needed."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from drone_nav.temporal_model import FEATURE_DIM, HIDDEN_DIM, MODEL_CONTRACT

spec = importlib.util.spec_from_file_location("edit_temporal_weights", Path(__file__).resolve().parents[1] / "scripts/edit-temporal-weights.py")
edit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(edit)


@pytest.fixture
def checkpoint():
    return {"model_contract": MODEL_CONTRACT,
            "model": {"residual.weight": torch.ones(9, HIDDEN_DIM), "residual.bias": torch.arange(9.).float(),
                      "projection.0.weight": torch.zeros(HIDDEN_DIM, FEATURE_DIM + 13),
                      "cell.weight_hh": torch.ones(3 * HIDDEN_DIM, HIDDEN_DIM),
                      "parent.backbone.0.weight": torch.arange(12.).reshape(3, 4),
                      "parent.head.0.weight": torch.ones(9, 4), "parent.counter": torch.tensor(3)},
            "optimizer": {"state": {0: {"step": torch.tensor(1.)}}}, "rng_torch": torch.tensor([1]),
            "model_metadata": {"parent_checkpoint_sha256": "c" * 64, "encoder_sha256": "d" * 64},
            "identity": {"run_id": "trained-memory"}, "config": {"seed": 17},
            "reserved_test_scene_seeds": [700000, 700001],
            "evaluation": {"success": 99}, "best_eval_mse": .123}


def test_only_residual_changes_exact_counts_and_original_provenance_preserved(checkpoint):
    original = deepcopy(checkpoint)
    result, audit = edit.attenuate_residual(checkpoint, .5, source_sha256="a" * 64)
    assert audit["changed_elements"] == 9 * HIDDEN_DIM + 8
    assert audit["per_key"]["residual.weight"]["relative_l2"] == pytest.approx(.5)
    assert 0 < audit["relative_l2_all_model_tensors"] < .5
    for key, tensor in original["model"].items():
        assert torch.equal(checkpoint["model"][key], tensor)
        expected = tensor * .5 if key in edit.EDIT_KEYS else tensor
        assert torch.equal(result["model"][key], expected)
    assert result["checkpoint_type"] == "evaluation-only-weight-edit" and result["resumable"] is False
    assert "optimizer" not in result and "rng_torch" not in result
    assert "optimizer" not in result["source_checkpoint_metadata"]
    assert "rng_torch" not in result["source_checkpoint_metadata"]
    assert result["identity"]["source_identity"] == original["identity"]
    assert result["config"] == original["config"]
    assert result["model_metadata"] == original["model_metadata"]
    assert result["reserved_test_scene_seeds"] == original["reserved_test_scene_seeds"]
    assert "best_eval_mse" not in result and "evaluation" not in result
    assert result["source_checkpoint_metadata"]["evaluation"] == original["evaluation"]
    assert audit["before_model_sha256"] == edit.model_sha256(original["model"])
    assert audit["after_model_sha256"] == edit.model_sha256(result["model"])
    assert audit["before_model_sha256"] != audit["after_model_sha256"]
    assert audit["evaluation"]["status"] == "not_evaluated"


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), -.1, 1., 1.25])
def test_rejects_nonfinite_or_out_of_bound_scale(checkpoint, scale):
    with pytest.raises(ValueError, match="scale"):
        edit.attenuate_residual(checkpoint, scale, source_sha256="a" * 64)


def test_rejects_legacy_nonfinite_noop_and_already_edited(checkpoint):
    bad = deepcopy(checkpoint)
    bad["model_contract"] = "legacy"
    with pytest.raises(ValueError, match="contract"):
        edit.attenuate_residual(bad, .5, source_sha256="a" * 64)
    bad = deepcopy(checkpoint)
    bad["model"]["parent.head.0.weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        edit.attenuate_residual(bad, .5, source_sha256="a" * 64)
    bad = deepcopy(checkpoint)
    for key in edit.EDIT_KEYS:
        bad["model"][key].zero_()
    with pytest.raises(ValueError, match="changed no weights"):
        edit.attenuate_residual(bad, .5, source_sha256="a" * 64)
    result, _ = edit.attenuate_residual(checkpoint, .5, source_sha256="a" * 64)
    with pytest.raises(ValueError, match="untouched"):
        edit.attenuate_residual(result, .5, source_sha256="a" * 64)


def test_saved_copy_hashes_and_overwrite_refusal(tmp_path, checkpoint):
    source, output = tmp_path / "best.pt", tmp_path / "half-residual.pt"
    torch.save(checkpoint, source)
    before = source.read_bytes()
    audit = edit.create_edit(source, output)
    assert source.read_bytes() == before
    assert audit["source_checkpoint_sha256"] == edit.file_sha256(source)
    assert audit["output_checkpoint_sha256"] == edit.file_sha256(output)
    assert json.loads(Path(audit["report_path"]).read_text())["changed_elements"] == 2312
    saved = torch.load(output, weights_only=False)
    assert saved["weight_edit"]["after_model_sha256"] == audit["after_model_sha256"]
    assert edit.model_sha256(saved["model"]) == audit["after_model_sha256"]
    with pytest.raises(ValueError, match="overwrite"):
        edit.create_edit(source, source)
    with pytest.raises(ValueError, match="overwrite"):
        edit.create_edit(source, output)
    with pytest.raises(ValueError, match="already exist"):
        edit.create_edit(source, tmp_path / "missing-mount" / "edit.pt")
    assert not (tmp_path / "missing-mount").exists()


def test_actual_temporal_policy_attenuation_moves_predictions_toward_parent():
    from test_temporal_model import FakeParent
    from drone_nav.temporal_model import TemporalWaypointPlanner, load_temporal_state
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(19)
        model = TemporalWaypointPlanner(FakeParent()).eval()
        with torch.no_grad():
            model.residual.weight.normal_(std=.04)
            model.residual.bias.fill_(.2)
        features = torch.randn(2, 4, FEATURE_DIM) * .01
        states = torch.randn(2, 4, 13) * .01
        lengths = torch.tensor([2, 4])
        original = model(features, states, lengths)
        rows = torch.arange(2)
        endpoint = torch.cat((features[rows, lengths - 1], states[rows, lengths - 1] / model.parent.state_scale), -1)
        parent_prediction = model.parent.head(endpoint).reshape(2, 3, 3).tanh() * model.parent.waypoint_scale
        edited, _ = edit.attenuate_residual({"model_contract": MODEL_CONTRACT, "model": model.state_dict(),
                                            "model_metadata": model.parameter_metadata()}, .5, source_sha256="a" * 64)
        candidate = TemporalWaypointPlanner(FakeParent()).eval()
        load_temporal_state(candidate, edited)
        actual = candidate(features, states, lengths)
        assert not torch.allclose(actual, original)
        assert ((actual - parent_prediction).abs() <= (original - parent_prediction).abs() + 1e-7).all()
        assert (actual.abs() <= candidate.parent.waypoint_scale).all()
        for key, tensor in model.parent.state_dict().items():
            assert torch.equal(candidate.parent.state_dict()[key], tensor)
    finally:
        torch.set_num_threads(old_threads)


def test_saved_edit_loads_and_passes_evaluator_contract_with_complete_split_provenance(tmp_path):
    """Exercise the actual artifact boundary, not only the pure edit mapping."""
    from test_temporal_model import FakeParent
    from test_temporal_evaluate import checkpoint as evaluation_checkpoint
    from drone_nav.temporal_model import PARENT_MODEL_CONTRACT, TemporalWaypointPlanner, load_temporal_state
    from drone_nav.temporal_evaluate import validate_checkpoint
    from drone_nav.planner_evaluate import checkpoint_suite
    import hashlib

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        parent = FakeParent()
        model = TemporalWaypointPlanner(parent)
        model.load_parent({"model_contract": PARENT_MODEL_CONTRACT, "model": parent.state_dict()},
                          checkpoint_sha256="b" * 64)
        with torch.no_grad():
            model.residual.bias.fill_(.1)
        checkpoint = evaluation_checkpoint()
        checkpoint.update({"model": model.state_dict(), "model_metadata": model.parameter_metadata(),
                           "checkpoint_type": "temporal-training", "resumable": True,
                           "source_commit": "e" * 40})
        checkpoint["environment_metadata"].update({"scene_suite": "diverse20-v1", "nested_camera_contract": {"latency_seconds": 0}})
        checkpoint["contract_hash"] = hashlib.sha256(json.dumps(checkpoint["environment_metadata"], sort_keys=True,
                                                               separators=(",", ":")).encode()).hexdigest()
        source, output = tmp_path / "trained-best.pt", tmp_path / "half-residual.pt"
        torch.save(checkpoint, source)
        audit = edit.create_edit(source, output)
        saved = torch.load(output, map_location="cpu", weights_only=False)
        restored = TemporalWaypointPlanner(FakeParent())
        load_temporal_state(restored, saved)
        assert checkpoint_suite(saved) == "diverse20-v1"
        for key in ("environment_metadata", "contract_hash", "source_commit", "train_scene_seeds",
                    "validation_scene_seeds", "reserved_test_scene_seeds", "development_scene_seeds", "initialization"):
            assert saved[key] == checkpoint[key]
        settings = checkpoint["environment_metadata"]
        dev = validate_checkpoint(saved, settings, [650000], expected_model_metadata=restored.parameter_metadata())
        final = validate_checkpoint(saved, settings, [700000], expected_model_metadata=restored.parameter_metadata(),
                                    evaluation_role="held_out")
        assert dev["scene_counts"] == validate_checkpoint(checkpoint, settings, [650000])["scene_counts"]
        assert dev["development_overlap"] == [650000]
        assert final["unseen_test_claim"] is True
        with pytest.raises(ValueError, match="overlap"):
            validate_checkpoint(saved, settings, [400000])
        with pytest.raises(ValueError, match="overlap"):
            validate_checkpoint(saved, settings, [650000], evaluation_role="held_out")
        assert saved["resumable"] is False and "optimizer" not in saved
        assert audit["source_checkpoint_sha256"] == edit.file_sha256(source)
    finally:
        torch.set_num_threads(old_threads)
