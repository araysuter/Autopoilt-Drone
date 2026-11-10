"""Guard and chronology tests; real physics qualification is recorded separately."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from drone_nav import recovery96_stoprepair as repair
from drone_nav.attitude_collection import atomic_json


class Env:
    def __init__(self):
        self.index=0; self.distance=10.; self.speed=.3; self.hold=0
        self.goal=np.array([10.,0.,1.]); self.raw=np.zeros(16); self.raw[2]=1.
        self.image=np.zeros((224,224,3),np.uint8)
        self.map=np.zeros((3,96,96),np.float32)
        self._update()
    def _update(self):
        self.raw[0]=10.-self.distance; self.raw[10]=self.speed
    def teacher_clearance(self): return 2.
    def _observation(self):
        state=np.zeros(13,np.float32); state[0]=self.distance; state[3]=self.speed; state[12]=1.
        return dict(frame=self.image,map=self.map,state=state,timestamp=self.index*.05)
    def step(self,action):
        self.index+=1
        if self.index<=200:
            self.distance=10.-9.55*self.index/200
        elif np.linalg.norm(action[:2])>0:
            self.distance=max(.08,self.distance-.02); self.speed=.1
        else:
            self.speed=0.
        self.hold=self.hold+1 if self.distance<.1 and self.speed<.05 else 0
        self._update();self.image[:]=self.index%256
        return self._observation(),0.,self.hold>=20,False,dict(success=self.hold>=20,
            collision=False,out_of_bounds=False,altitude_violation=False,
            applied_action=action.tolist(),distance=self.distance,horizontal_speed=self.speed,
            goal_hold_steps=self.hold)


class Expert:
    def __init__(self,env):self.env=env
    def action(self):
        return np.array([.2 if self.env.distance>=.1 else 0.,0.,0.],np.float32),dict(valid=True)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env=Env();cls.item=repair.flight_plan('train')[0]
        cls.raw,cls.labels,cls.events,cls.outcome=repair.collect_episode(
            cls.env,Expert(cls.env),cls.item,deadline=1,clock=lambda:0)

    def test_registered_train_validation_disjoint_and_no_evaluation_collection(self):
        train=repair.flight_plan('train');val=repair.flight_plan('validation')
        self.assertEqual(len(train),20);self.assertEqual(len(val),20)
        self.assertFalse({r['seed'] for r in train}&{r['seed'] for r in val})
        self.assertEqual(len({r['family'] for r in train}),20)
        for split in ('development','final'):
            with self.assertRaises(ValueError):repair.flight_plan(split)

    def test_actual_preaction_target_differs_honestly_from_scripted_execution(self):
        raw=self.raw;scripted=raw['behavior_scripted']
        self.assertTrue(self.outcome['eligible_for_training'])
        self.assertEqual(scripted.sum(),60)
        self.assertFalse(raw['behavior_student'].any())
        self.assertTrue((raw['actions'][scripted,0]>0).all())
        self.assertTrue((raw['executed_actions'][scripted]==0).all())
        self.assertGreaterEqual(self.outcome['slow_finish_corrective_frames'],20)
        self.assertGreaterEqual(self.events[0]['step'],200)
        self.assertTrue(np.array_equal(raw['frames'][:,0,0,0],np.arange(len(raw['actions']))%256))
        self.assertTrue(np.allclose(raw['next_timestamps'][:-1],raw['timestamps'][1:]))

    def test_cannot_mislabel_scripted_behavior_as_student(self):
        raw=dict(self.raw);raw['behavior_student']=self.raw['behavior_scripted'].copy()
        with self.assertRaises(ValueError):repair.validate_arrays(raw)

    def test_noncontiguous_pause_rejected(self):
        raw=dict(self.raw);raw['behavior_scripted']=raw['behavior_scripted'].copy()
        raw['behavior_scripted'][220]=False
        with self.assertRaises(ValueError):repair.validate_arrays(raw)

    def _write(self,root):
        return repair._write_episode(root,self.item,self.raw,copy.deepcopy(self.labels),
                                     copy.deepcopy(self.events),copy.deepcopy(self.outcome))

    def test_qualified_payload_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row=self._write(root)
            self.assertEqual(repair.check_episode(root,row,True),len(self.raw['actions']))

    def test_repair_counter_and_nonfinite_outcome_rejected(self):
        for key,value in [('expert_repair_steps',0),('horizontal_speed',float('nan'))]:
            with self.subTest(key=key),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);row=self._write(root);row['outcome'][key]=value
                atomic_json(root/row['directory']/'episode.json',row)
                with self.assertRaises(ValueError):repair.check_episode(root,row,True)

    def test_missing_payload_hash_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);row=self._write(root);row['files'].pop('events.json')
            atomic_json(root/row['directory']/'episode.json',row)
            with self.assertRaises(ValueError):repair.check_episode(root,row,True)

    def test_wall_budget_produces_ineligible_record(self):
        env=Env()
        raw,labels,events,outcome=repair.collect_episode(env,Expert(env),self.item,deadline=0,clock=lambda:1)
        self.assertEqual(len(raw['actions']),0);self.assertFalse(outcome['eligible_for_training'])
        self.assertTrue(outcome['wall_budget_reached'])


if __name__=='__main__':unittest.main()
