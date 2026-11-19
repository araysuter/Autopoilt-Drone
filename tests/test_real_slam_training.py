"""Regression checks for the independent Stella training contract."""
from pathlib import Path

import numpy as np
import pytest
import torch

from drone_nav.real_slam_data import load_episode, manifest_records, signature, verify_replay_qa
from drone_nav.real_slam_model import MAP_SHAPE, RealSlamPolicy, load_warmstart, policy_raster
from drone_nav.recovery96_model import RecoveryPolicy
from drone_nav.slam96_training import optimizer_for, resume_preflight
from tests.test_slam_model import TinyBackbone


@pytest.mark.parametrize('map_size', [96, 224])
def test_warmstart_preserves_learned_tensors_and_supports_causal_uint8_maps(tmp_path, map_size):
    torch.manual_seed(7)
    torch.set_num_threads(2)
    parent = RecoveryPolicy(backbone=TinyBackbone())
    model = RealSlamPolicy(map_size=map_size, backbone=TinyBackbone())
    load_warmstart(model, dict(metadata=parent.metadata(), epoch=5, trained=True, model=parent.state_dict()))
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, parent.state_dict()[name], atol=0, rtol=0)
        assert value.requires_grad
    assert not torch.equal(model.state_scale, parent.state_scale)

    images = torch.randint(256, (2, 224, 224, 3), dtype=torch.uint8)
    maps = torch.randint(2, (2, *model.map_shape), dtype=torch.uint8)
    state = torch.rand((2, 13))
    model.eval()
    batched, expected_hidden = model.sequence(images[None], state[None], maps[None])
    hidden = model.initial_state(1)
    streamed = []
    for index in range(2):
        action, hidden = model(images[index:index+1], state[index:index+1], maps[index:index+1], hidden)
        streamed.append(action)
    torch.testing.assert_close(torch.stack(streamed, dim=1), batched)
    torch.testing.assert_close(hidden, expected_hidden)

    example = dict(images=images, maps=maps, state=state,
                   actions=torch.full((2, 3), .4), critical=torch.tensor([True, False]))
    report = resume_preflight(model, optimizer_for(model), [example], tmp_path / 'proof.pt',
                              {'model_contract': model.metadata()['model_contract']},
                              critical_probability=.5, device='cpu', map_dtype=torch.uint8)
    assert report['passed']


def test_binary_presence_pooling_preserves_channels_full_extent_and_frame_order():
    native = np.zeros((2, *MAP_SHAPE), np.uint8)
    native[0, 0, 0, 0] = native[0, 1, 112, 112] = native[0, 2, 223, 223] = 1
    native[0, 0, 1, 1] = 1
    reduced = policy_raster(native, 96)
    assert reduced.shape == (2, 3, 96, 96) and reduced.dtype == np.uint8
    assert reduced[0, 0, 0, 0] == reduced[0, 1, 48, 48] == reduced[0, 2, 95, 95] == 1
    assert int(reduced.sum()) == 3 and not reduced[1].any()
    assert policy_raster(native, 224) is native
    np.testing.assert_array_equal(policy_raster(native[0], 96), reduced[0])


def test_flight_ingress_checks_index_alignment_and_tracking(tmp_path):
    n = 3
    maps = np.zeros((n, *MAP_SHAPE), dtype=np.uint8)
    maps[1, 0, 112, 112] = 1
    data = dict(frames=np.zeros((n, 224, 224, 3), dtype=np.uint8),
                state=np.zeros((n, 13), dtype=np.float32),
                actions=np.zeros((n, 3), dtype=np.float32), slam_raster=maps,
                timestamps=np.arange(n, dtype=np.float64) / 20,
                slam_status=np.array(['initializing', 'tracked', 'lost']))
    path = Path(tmp_path) / 'data.npz'

    def read():
        np.savez(path, **data)
        return load_episode(dict(path=path, signature=signature(path), n=n, tracked_frames=1))

    assert read()['maps'].dtype == torch.uint8
    data['timestamps'][1] += .001
    with pytest.raises(ValueError, match='camera times'):
        read()
    data['timestamps'][1] -= .001
    maps[2, 0, 112, 112] = 1
    with pytest.raises(ValueError, match='Stale Stella'):
        read()


@pytest.mark.parametrize('path_length,cold', [(.9, True), (3., False)])
def test_qualified_physics_replay_reports_blank_maps_without_replacement(tmp_path, path_length, cold):
    import json

    from drone_nav import catalog_collection, catalog_replay
    from drone_nav.levit_training import digest

    route = dict(id='reviewed-overshoot', seed=123, family='orchard_rows', split='train',
                 scenario='near-goal-overshoot', trainingEligible=False, review={'revision': 2})
    plan = catalog_collection.plan_record(route)
    flight = tmp_path / route['id']
    flight.mkdir()
    path, qa_path = flight / 'data.npz', flight / 'qa.npz'
    timestamps = np.array([0.], np.float64)
    np.savez(path, frames=np.zeros((1, 224, 224, 3), np.uint8), state=np.zeros((1, 13), np.float32),
             actions=np.zeros((1, 3), np.float32), slam_raster=np.zeros((1, *MAP_SHAPE), np.uint8),
             timestamps=timestamps, slam_status=np.array(['initializing']),
             slam_frame_jpeg_bytes=np.array([1], np.uint8), slam_frame_jpeg_offsets=np.array([0, 1], np.int64))
    metrics = np.array([[0., 0., 1.]])
    np.savez(qa_path, slam_metrics=metrics, timestamps=timestamps, slam_camera_position=np.full((1, 3), np.nan),
             slam_camera_rotation=np.full((1, 3, 3), np.nan), slam_map_lineage=np.array([-1], np.int32),
             slam_live_cadence_ms=np.array([[0., 1.]], np.float64))
    row = dict(plan, directory=route['id'], sha256=digest(path), qa_sha256=digest(qa_path), n=1,
               physics_qualified=True, collision=False, out_of_bounds=False, truncated=False,
               goal_distance_m=.1, goal_radius_m=.22, physics_clearance_m=.5, required_clearance_m=.4,
               path_length_m=path_length, altitude_range_m=[.9, 1.1], tracking_degraded=not cold,
               raw_capture=dict(manifest_sha256='a'*64, data_sha256='b'*64, qa_sha256='c'*64),
               cadence=dict(target_fps=20, wall_elapsed_s=.001, achieved_fps=1000., deadline_misses=0,
                            submission_lag_ms_p50_p95=[0., 0.], completion_lag_ms_p50_p95=[1., 1.]))
    quality, reason = catalog_collection.tracking_quality(['initializing'], metrics, path_length, route['scenario'], 1)
    row.update(quality, tracking_failure=reason)
    names = ('catalog_collection.py', 'catalog_replay.py', 'planner_sim.py', 'attitude_sim.py', 'velocity_control.py',
             'sim.py', 'scene_suite.py', 'scenes.py', 'visual_slam.py')
    source = Path(catalog_collection.__file__).parent
    camera = catalog_collection.camera_metadata()
    config = catalog_replay.LOSS_RECOVERY_CONFIG
    manifest = dict(schema=catalog_collection.SCHEMA, catalog_sha256='test', split='train', status='complete',
                    physics_only=False, capture_only=False, replay_realtime=True, replay_version=catalog_replay.REPLAY_VERSION,
                    mapper_config=config, stella={}, camera=camera, state_fields=list(catalog_collection.STATE_FIELDS),
                    tracking_gate=catalog_collection.TRACKING_GATE, plan=[plan], episodes=[row], failures=[],
                    source_hashes={name: digest(source / name) for name in names}, max_steps=1800,
                    coverage=catalog_replay.coverage([row]))
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    records, coverage = manifest_records(manifest_path, 'train', [route], 'test', {}, camera, config, lambda: None)
    assert coverage['all']['degraded_flights'] == int(not cold)
    assert records[0]['cold_start_sample'] is cold
    assert not load_episode(records[0])['maps'].any()
    assert verify_replay_qa(records[0]) == 0
    records[0]['tracking_failure'] = 'invalid'
    with pytest.raises(ValueError, match='tracking evidence'):
        verify_replay_qa(records[0])


def test_resume_after_batch_two_prefix_preserves_checkpoint_identity():
    from drone_nav.real_slam_training import checkpoint_identity

    previous_sources = {
        'real_slam_evaluation.py': '2a72a3798c34a4caea88e658b255aa4660fdfe72f3b7ced0c5b3544fee47dc0c',
        'real_slam_training.py': '617185f7fd873e2b2bfb8962864f577870854dacba2babee8f69bcd89320e8a6',
        'real_slam_model.py': 'unchanged',
    }
    previous = dict(batch_size=2, seed=17, manifests={'train': 'verified'}, source_sha256=previous_sources)
    current = dict(previous, batch_size=4, initial_batch_epochs=1,
                   source_sha256=dict(previous_sources, **{'real_slam_training.py': 'updated',
                                                            'real_slam_cache.py': 'new'}))
    saved = dict(identity=previous, epoch=1)
    assert checkpoint_identity(saved, current) == previous
    assert checkpoint_identity(dict(identity=current, epoch=2), current) == current

    with pytest.raises(ValueError, match='schedule'):
        checkpoint_identity(dict(saved, epoch=2), current)
    for change in [dict(seed=9), dict(manifests={'train': 'different'}),
                   dict(source_sha256=dict(previous_sources, **{'real_slam_model.py': 'different'}))]:
        with pytest.raises(ValueError, match='differ'):
            checkpoint_identity(dict(saved, identity=dict(previous, **change)), current)


def test_parallel_evaluation_migration_requires_same_training_and_legacy_evaluator():
    from drone_nav.real_slam_training import checkpoint_identity

    old_sources = {
        'real_slam_training.py': '2e63e7fef44b2343b896029644a25529fdc85ab7cb1a46fb3052f9a16b27ad4a',
        'real_slam_evaluation.py': '2a72a3798c34a4caea88e658b255aa4660fdfe72f3b7ced0c5b3544fee47dc0c',
        'real_slam_cache.py': 'same',
    }
    old = dict(source_sha256=old_sources, batch_size=4, initial_batch_epochs=1, seed=7)
    current = dict(old, source_sha256=dict(old_sources, **{'real_slam_training.py': 'new-trainer',
                                                          'real_slam_evaluation.py': 'new-evaluator'}))
    assert checkpoint_identity(dict(identity=old, epoch=5), current) == old
    for change in [dict(seed=8), dict(batch_size=8),
                   dict(source_sha256=dict(old_sources, **{'real_slam_evaluation.py': 'other'}))]:
        with pytest.raises(ValueError):
            checkpoint_identity(dict(identity=dict(old, **change), epoch=5), current)
