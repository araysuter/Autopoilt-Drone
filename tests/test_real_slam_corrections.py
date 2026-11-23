import json
from types import SimpleNamespace

import numpy as np
import pytest

from drone_nav import real_slam_corrections as correction


def test_recovery_checks_the_takeover_observation_and_excludes_it_from_learner_actions(tmp_path, monkeypatch):
    route = dict(id='unit-train', seed=7, split='train', trainingEligible=True, scenario='baseline',
                 start=[0., 0.], goal=[2., 0.], radius=.4)
    n, start = 32, 10
    times = np.arange(n)/20
    physics = np.zeros((n*12+1, 20))
    physics[:,2] = 1.
    physics[12*start,1] = .3
    physics[12*13:,0] = 2.
    hold = np.r_[np.zeros(12,np.int16),np.arange(1,21,dtype=np.int16)]
    actions = np.zeros((n,3),np.float32)
    statuses = np.array(['initializing']*n)
    observations = dict(frames=np.zeros((n,1),np.uint8),state=np.zeros((n,13),np.float32),
                        slam_raster=np.zeros((n,1),np.uint8),slam_status=statuses,timestamps=times)
    qa = dict(timestamps=times,physics_state=physics,goal_hold_steps=hold,contact=np.zeros(n,bool),
              out_of_bounds=np.zeros(n,bool),executed_actions=actions,learner_actions=actions[:start],
              requested_learner_actions=actions[:start],takeover_physics_state=physics[12*start],
              smoothed_xy=np.array([[0.,0.],[1.,0.],[2.,0.]]), route_progress_m=np.arange(n)*.05,
              exposures=np.zeros((n,32),np.uint8),lineage=np.zeros(n,np.int32))
    orig=tmp_path/'autonomous-inputs.npz'
    np.savez(orig,**observations,physics_state=physics,lineage=qa['lineage'],requested_actions=actions,
             executed_actions=actions,exposures=qa['exposures'])
    source = dict(route_id=route['id'],seed=7,split='train',launch='exact',launch_state=dict(
        position_world_xyz=[0.,0.,1.],velocity_world_xyz=[0.,0.,0.],angular_velocity_world_xyz=[0.,0.,0.],yaw=0.),
        checkpoint_sha256='f'*64,status='collision',max_steps=100,takeover_step=start,
        inputs_sha256=correction.file_hash(orig),trace=[dict(step=i,timestamp=i/20,action=[0.,0.,0.],
        post_action_privileged_diagnostic=dict(world_position=[0.,0.,1.],success=False,collision=i==n-1))
        for i in range(n)])
    probe_path=tmp_path/'autonomous.json'
    probe_path.write_text(json.dumps(source))
    row = dict(route_id=route['id'],seed=7,split='train',kind='recovery',launch='exact',n=n,takeover_step=start,
               goal_hold_steps=20,goal_distance_m=0.,physics_clearance_m=1.,parent_sha256='f'*64,
               physics_qualified=True,collision=False,out_of_bounds=False,truncated=False,tracked_frames=0,
               trigger='cross_track',prefix_identical_native_rasters=start+1,prefix_native_rasters_verified=True,
               autonomous_sha256=correction.file_hash(probe_path), path=tmp_path/'data.npz',qa_path=tmp_path/'qa.npz')
    monkeypatch.setattr(correction,'reviewed_geometry',lambda _:SimpleNamespace())
    monkeypatch.setattr(correction,'physical_clearance',lambda *_:1.)
    np.savez(row['qa_path'],**qa)
    data={**observations,'actions':actions,'expert_mask':np.arange(n)>=start}
    np.savez(row['path'],**data)
    correction.verify_correction_evidence(row,route)
    data['expert_mask'][start-1]=True
    np.savez(row['path'],**data)
    with pytest.raises(ValueError,match='behavior mask'):
        correction.verify_correction_evidence(row,route)
    data['expert_mask'][start-1]=False
    data['slam_raster'][start]=1
    np.savez(row['path'],**data)
    with pytest.raises(ValueError,match='prefix differs'):
        correction.verify_correction_evidence(row,route)


def test_development_and_noneligible_starts_rejected():
    for fields in (dict(split='development',trainingEligible=False),dict(split='train',trainingEligible=False)):
        with pytest.raises(ValueError,match='eligible baseline training'):
            correction.launch_for(fields,'jitter')
