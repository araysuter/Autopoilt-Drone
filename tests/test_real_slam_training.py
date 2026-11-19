"""Regression checks for the independent Stella training contract."""
from pathlib import Path

import numpy as np
import pytest
import torch

from drone_nav.real_slam_data import load_episode, manifest_records, signature
from drone_nav.real_slam_model import MAP_SHAPE, RealSlamPolicy, load_warmstart
from drone_nav.recovery96_model import RecoveryPolicy
from drone_nav.slam96_training import optimizer_for, resume_preflight
from tests.test_slam_model import TinyBackbone


def test_warmstart_preserves_learned_tensors_and_supports_causal_uint8_maps(tmp_path):
    torch.manual_seed(7)
    torch.set_num_threads(2)
    parent = RecoveryPolicy(backbone=TinyBackbone())
    model = RealSlamPolicy(backbone=TinyBackbone())
    load_warmstart(model, dict(metadata=parent.metadata(), epoch=5, trained=True, model=parent.state_dict()))
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, parent.state_dict()[name], atol=0, rtol=0)
        assert value.requires_grad
    assert not torch.equal(model.state_scale, parent.state_scale)

    images = torch.randint(256, (2, 224, 224, 3), dtype=torch.uint8)
    maps = torch.randint(2, (2, *MAP_SHAPE), dtype=torch.uint8)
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


def test_short_labelled_cold_start_has_real_zero_rasters(tmp_path):
    import json

    from drone_nav import catalog_collection
    from drone_nav.levit_training import digest

    route = dict(id='reviewed-overshoot', seed=123, family='orchard_rows', split='train',
                 scenario='near-goal-overshoot', trainingEligible=False, review={'revision': 2})
    plan = catalog_collection.plan_record(route)
    flight = tmp_path / route['id']
    flight.mkdir()
    path = flight / 'data.npz'
    np.savez(path, frames=np.zeros((1, 224, 224, 3), np.uint8), state=np.zeros((1, 13), np.float32),
             actions=np.zeros((1, 3), np.float32), slam_raster=np.zeros((1, *MAP_SHAPE), np.uint8),
             timestamps=np.array([0.], np.float64), slam_status=np.array(['initializing']))
    row = dict(plan, directory=route['id'], sha256=digest(path), n=1, tracked_frames=0, tracked_fraction=0.,
               longest_consecutive_tracking_loss_s=None, collision=False, out_of_bounds=False, truncated=False,
               goal_distance_m=.1, goal_radius_m=.22, physics_clearance_m=.5, required_clearance_m=.4,
               path_length_m=.9, slam_qualified=False, cold_start_sample=True)
    names = ('catalog_collection.py', 'planner_sim.py', 'attitude_sim.py', 'velocity_control.py',
             'sim.py', 'scene_suite.py', 'scenes.py', 'visual_slam.py')
    source = Path(catalog_collection.__file__).parent
    camera = catalog_collection.camera_metadata()
    manifest = dict(schema=catalog_collection.SCHEMA, catalog_sha256='test', split='train', status='complete',
                    physics_only=False, stella={}, camera=camera, state_fields=list(catalog_collection.STATE_FIELDS),
                    tracking_gate=catalog_collection.TRACKING_GATE, plan=[plan], episodes=[row], failures=[],
                    source_hashes={name: digest(source / name) for name in names}, max_steps=1800)
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest))
    records = manifest_records(manifest_path, 'train', [route], 'test', {}, camera, lambda: None)
    assert not load_episode(records[0])['maps'].any()
    row['path_length_m'] = 3.
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='tracking qualification'):
        manifest_records(manifest_path, 'train', [route], 'test', {}, camera, lambda: None)
