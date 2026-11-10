"""CPU-only teacher and persisted wall-repair qualification checks."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from drone_nav import recovery96_wallrepair as repair
from drone_nav.attitude_collection import atomic_json


class Tests(unittest.TestCase):
    def _teacher(self, yaw=0., phase='approach', velocity=.8, obstacle=None):
        raw=np.zeros(16);raw[2]=1.;raw[9]=yaw;raw[10]=velocity
        env=SimpleNamespace(raw=raw,goal=np.array([10.,0.,1.]),phase=phase,
            scene=SimpleNamespace(obstacles=[obstacle or SimpleNamespace(x=1.,y=0.,half_x=.2,half_y=1.)]))
        expert=repair.WallRecoveryExpert.__new__(repair.WallRecoveryExpert);expert.env=env
        nominal=repair.normalized_velocity_action(np.r_[repair.world_to_heading([.55,0.],yaw),0.])
        with patch.object(repair.RecoveryExpert,'action',return_value=(nominal,dict(valid=True))):
            return expert.action()

    def test_predictive_brake_opposes_momentum_and_is_slow(self):
        action,status=self._teacher()
        self.assertEqual(status['wall_mode'],'predictive_momentum_brake')
        self.assertLess(action[0],0.)
        self.assertLessEqual(np.linalg.norm(action[:2])*.55,.250001)

    def test_teacher_independent_of_collection_phase(self):
        a,_=self._teacher(phase='approach')
        for phase in ('pulse','repair'):
            b,_=self._teacher(phase=phase);np.testing.assert_allclose(a,b)

    def test_brake_rotation_equivalence(self):
        a,_=self._teacher(yaw=0.);b,_=self._teacher(yaw=.9)
        np.testing.assert_allclose(repair.heading_to_world(a[:2]*.55,0.),
            repair.heading_to_world(b[:2]*.55,.9),atol=1e-6)

    def test_closing_nearwall_slows_without_inventing_brake(self):
        action,status=self._teacher(velocity=.1)
        self.assertEqual(status['wall_mode'],'clearance_speed_and_lateral_damping')
        self.assertGreater(action[0],0.);self.assertLess(action[0]*.55,.55)

    def test_parallel_wall_keeps_nominal_speed_without_false_predictive_brake(self):
        # A long surface beside the route, including clearance below the old
        # .45 m predictive threshold: future clearance stays constant.
        for clearance in (.4,.8):
            for yaw in (0.,.9):
                with self.subTest(clearance=clearance,yaw=yaw):
                    obstacle=SimpleNamespace(x=0.,y=clearance+.2,half_x=10.,half_y=.2)
                    action,status=self._teacher(velocity=.4,yaw=yaw,obstacle=obstacle)
                    self.assertEqual(status['wall_mode'],'clearance_speed_and_lateral_damping')
                    world=repair.heading_to_world(action[:2]*.55,yaw)
                    np.testing.assert_allclose(world,[.55,0.],atol=1e-6)

    @staticmethod
    def fixture():
        n=68;raw={k:np.zeros((n,*shape),dtype=repair.DTYPES[k]) for k,shape in repair.SHAPES.items()}
        raw['state'][:,0]=10.;raw['state'][:,3]=.4
        raw['actions'][:,0]=-.3;raw['executed_actions'][:]=raw['actions']
        raw['behavior_scripted'][40:44]=True;raw['executed_actions'][40:44,0]=.45/.55
        raw['recovery'][40:]=True;raw['teacher_valid'][:]=True
        raw['timestamps'][:]=np.arange(n)*.05;raw['next_timestamps'][:]=(np.arange(n)+1)*.05
        raw['terminal'][-1]=True
        labels=[]
        for i in range(n):
            phase='approach' if i<40 else 'pulse' if i<44 else 'repair'
            labels.append(dict(step=i,timestamp=i*.05,valid=True,status=dict(valid=True),
                label_policy=repair.TEACHER,behavior_policy=repair.SCRIPTED if phase=='pulse' else repair.TEACHER,
                phase=phase,requested_behavior_action=raw['executed_actions'][i].tolist(),
                actual_goal_distance_m=10.,obstacle_clearance_m=1. if i<44 else .79,preaction_yaw=0.))
        events=[dict(kind='scripted_wall_drift_begin',step=40,timestamp=2.,world_command_xy=[.45,0.],
                     start_xy=[0.,0.],nearest_point_xy=[1.,0.]),
                dict(kind='expert_wall_repair_begin',step=44,timestamp=2.2,reason='clearance_guard')]
        outcome=dict(success=True,collision=False,out_of_bounds=False,altitude_violation=False,distance=.08,
            horizontal_speed=.01,goal_hold_steps=20,eligible_for_training=True,terminated=True,truncated=False,
            wall_budget_reached=False,error=None,frames=n,scripted_pulse_steps=4,student_steps=0,
            expert_repair_steps=24,full_history_from_launch=True,**repair.coverage(raw))
        return raw,labels,events,outcome

    def test_scripted_and_approach_brakes_do_not_count_as_executed_repair(self):
        raw,*_=self.fixture();raw['actions'][44:,0]=.7
        counts=repair.coverage(raw)
        self.assertGreater(counts['far_active_braking_frames'],0)
        self.assertEqual(counts['executed_repair_braking_frames'],0)
        self.assertEqual(counts['executed_repair_slow_frames'],0)

    def test_qualified_payload_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw,labels,events,outcome=self.fixture()
            row=repair._write_episode(root,repair.flight_plan('train')[0],raw,labels,events,outcome)
            self.assertEqual(repair.check_episode(root,row,True),len(raw['actions']))

    def test_rehashed_pulse_tampering_rejected(self):
        for tamper in ('magnitude','direction','end_reason','yaw'):
            with self.subTest(tamper=tamper),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);raw,labels,events,outcome=self.fixture()
                if tamper=='magnitude':events[0]['world_command_xy']=[.3,0.]
                elif tamper=='direction':events[0]['nearest_point_xy']=[-1.,0.]
                elif tamper=='end_reason':events[1]['reason']='pulse_cap'
                else:labels[41]['preaction_yaw']=.5
                row=repair._write_episode(root,repair.flight_plan('train')[0],raw,labels,events,outcome)
                with self.assertRaises(ValueError):repair.check_episode(root,row,True)

    def test_corrective_pulse_can_qualify_without_perflight_braking(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw,labels,events,outcome=self.fixture()
            raw['actions'][44:,0]=.7;raw['executed_actions'][44:,0]=.7
            for i in range(44,len(labels)):labels[i]['requested_behavior_action']=raw['executed_actions'][i].tolist()
            outcome.update(repair.coverage(raw))
            self.assertEqual(outcome['executed_repair_braking_frames'],0)
            self.assertEqual(outcome['executed_repair_slow_frames'],0)
            row=repair._write_episode(root,repair.flight_plan('train')[0],raw,labels,events,outcome)
            self.assertEqual(repair.check_episode(root,row,True),len(raw['actions']))

    def test_no_corrective_labels_during_scripted_pulse_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw,labels,events,outcome=self.fixture()
            raw['actions'][40:44]=raw['executed_actions'][40:44]
            outcome.update(repair.coverage(raw))
            self.assertEqual(outcome['scripted_correction_frames'],0)
            self.assertGreater(outcome['executed_repair_braking_frames'],0)
            row=repair._write_episode(root,repair.flight_plan('train')[0],raw,labels,events,outcome)
            with self.assertRaises(ValueError):repair.check_episode(root,row,True)

    def test_payload_hash_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw,labels,events,outcome=self.fixture()
            row=repair._write_episode(root,repair.flight_plan('train')[0],raw,labels,events,outcome)
            atomic_json(root/row['directory']/'events.json',[])
            with self.assertRaises(ValueError):repair.check_episode(root,row,True)

    def test_train_validation_disjoint_no_evaluation_collection(self):
        train=repair.flight_plan('train');val=repair.flight_plan('validation')
        self.assertFalse({r['seed'] for r in train}&{r['seed'] for r in val})
        for split in ('development','final'):
            with self.assertRaises(ValueError):repair.flight_plan(split)


if __name__=='__main__':unittest.main()
