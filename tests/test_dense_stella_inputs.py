"""CPU checks for dense Stella checkpoint restoration and recorded/live input parity."""
from contextlib import nullcontext
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from drone_nav import dense_stella, dense_stella_data, real_slam_evaluation, real_slam_model
from drone_nav import simulator_goal_history, simulator_goal_velocity, simulator_gps
from drone_nav.real_slam_cache import EpisodeCache
from drone_nav.real_slam_data import load_episode, signature
from tests.test_slam_model import TinyBackbone


def test_profile_applies_exact_overlay_and_keeps_original_binary(monkeypatch, tmp_path):
    config = tmp_path / 'mapper.yaml'
    config.write_text('Camera:\n  fps: 20\n')

    def construct(env, *, bridge, vocabulary, mapper_config):
        assert mapper_config == dense_stella.LOSS_RECOVERY_CONFIG
        subprocess.run([bridge, config], check=True)
        return 'initialized'

    monkeypatch.setattr(dense_stella, 'make_replay_slam', construct)
    for profile in (dense_stella.LOSS_RECOVERY_CONFIG, dense_stella.DENSE_CONFIG):
        assert dense_stella.make_profile_slam(None, bridge='/usr/bin/true', vocabulary='voc',
                                             mapper_config=profile) == 'initialized'
    assert config.read_text().count('min_size: 400') == 1
    with pytest.raises(ValueError):
        dense_stella.make_profile_slam(None, bridge='/usr/bin/true', vocabulary='voc',
                                       mapper_config=dict(dense_stella.DENSE_CONFIG, orb_min_size=300))


@pytest.mark.parametrize('history', [False, True])
def test_fitted_sidecar_matches_live_exposure_and_legacy_refuses_it(tmp_path, monkeypatch, history):
    native = np.zeros((3, 224, 224), np.uint8)
    native[0, 3, 9] = native[1, 222, 3] = native[2, 223, 223] = 1
    sidecar = tmp_path / 'dense.npz'
    np.savez(sidecar, maps=dense_stella_data._pack(native)[None])
    source = tmp_path / 'original.npz'
    frame = np.zeros((224, 224, 3), np.uint8)
    inertial = np.zeros(13, np.float32)
    np.savez(source, frames=frame[None], state=inertial[None], timestamps=[0.],
             actions=np.zeros((1, 3), np.float32), slam_status=['lost'], slam_raster=np.zeros_like(native)[None])
    raw = np.zeros(20)
    raw[10:12] = [3., -2.]
    goal = np.array([4., 0., 1.])
    gps = simulator_gps.gps_features(raw[:3], raw[9], raw[10:13], goal)
    row = dict(path=source, signature=signature(source), n=1, tracked_frames=0,
               dataset_contract=dense_stella.HISTORY_DATA_CONTRACT if history else dense_stella.DATA_CONTRACT,
               dense_maps_path=sidecar,
               dense_maps_signature=signature(sidecar), gps_features=gps.tobytes(),
               velocity_features=simulator_goal_velocity.from_gps(gps, raw[9], raw[10:13]).tobytes())
    cache = EpisodeCache([row], map_size=96, budget_bytes=1024*1024)
    episode = cache.get(row)
    with pytest.raises(ValueError):
        load_episode(dict(row, dataset_contract=simulator_goal_velocity.DATA_CONTRACT), map_size=96)
    with pytest.raises(ValueError):
        load_episode(row, map_size=224)

    env = SimpleNamespace(raw=raw, goal=goal, slam_frame=frame, max_steps=1,
                          reset_case=lambda _: dict(timestamp=0., frame_timestamp=0., frame=frame),
                          step=lambda _: (dict(timestamp=.05), 0., False, True,
                                          dict(success=False, collision=False, goal_hold_steps=0)))
    monkeypatch.setattr(real_slam_evaluation, 'PolicyInertialState',
                        lambda _: SimpleNamespace(update=lambda _: inertial))
    vision = SimpleNamespace(status='tracked', map_lineage=1, raster=native)
    def act(frame, state, raster):
        np.testing.assert_array_equal(episode['state'][0].numpy(), state)
        np.testing.assert_array_equal(episode['maps'][0].numpy(), raster)
        return np.zeros(3)
    real_slam_evaluation.fly({}, act, env=env, map_size=96, goal_velocity=True, goal_history=history, guard=lambda: None,
                             slam_factory=lambda _: nullcontext(SimpleNamespace(update=lambda *args: vision)))
    sidecar.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        cache.get(row)


@pytest.mark.parametrize('history', [False, True])
def test_dense_restore_uses_compatible_weights_and_distinct_provenance(monkeypatch, history):
    policy = real_slam_model.RealSlamPolicy
    monkeypatch.setattr(real_slam_model, 'RealSlamPolicy', lambda **kw: policy(backbone=TinyBackbone(), **kw))
    legacy = policy(map_size=96, goal_velocity=True, goal_history=history, backbone=TinyBackbone())
    engines = dict(bridge_sha256='1'*64, vocabulary_sha256='2'*64)
    receipt = dict(profile=dense_stella.DENSE_CONFIG, stella=engines, catalog_sha256='3'*64,
                   index_sha256='4'*64, config_sha256='5'*64, contract=dense_stella_data.CONTRACT)
    identity = dict(model_contract=dense_stella.MODEL_CONTRACT, trainer_contract=dense_stella.TRAINER_CONTRACT,
                    dataset_contract=dense_stella.DATA_CONTRACT, map_size=96, mapper_config=dense_stella.DENSE_CONFIG,
                    dense_maps=receipt, stella=engines, catalog_sha256='3'*64,
                    goal_sensor=simulator_gps.identity(), goal_velocity_sensor=simulator_goal_velocity.identity())
    if history:
        identity.update(model_contract=dense_stella.HISTORY_MODEL_CONTRACT,
                        trainer_contract=dense_stella.HISTORY_TRAINER_CONTRACT,
                        dataset_contract=dense_stella.HISTORY_DATA_CONTRACT,
                        goal_history_sensor=simulator_goal_history.identity())
    restored = real_slam_model.policy_from_identity(identity)
    restored.load_state_dict(legacy.state_dict(), strict=True)
    assert restored.dense_maps and restored.metadata()['model_contract'] == identity['model_contract']
    assert restored.goal_history == history
    monkeypatch.setattr(dense_stella_data, 'read_identity', lambda _: receipt)
    assert dense_stella.verified_mapper(identity, Path('/synthetic')) == dense_stella.DENSE_CONFIG
    for override in (dict(model_contract=legacy.metadata()['model_contract']), dict(map_size=224),
                     dict(mapper_config=dense_stella.LOSS_RECOVERY_CONFIG), dict(dense_maps={})):
        with pytest.raises(ValueError):
            real_slam_model.policy_from_identity({**identity, **override})
    with pytest.raises(ValueError):
        dense_stella.verified_mapper(identity, None)
