import tempfile
import unittest
from pathlib import Path
import numpy as np
from drone_nav import recovery96_hardcases as hard


class Env:
    def __init__(self,**kwargs):
        self.index=0;self.finish=45;self.clearance=.9;self.distance=4.
        self.goal=np.array([4.,0.,1.]);self.raw=np.zeros(16);self.raw[2]=1.
        self.frame=np.zeros((224,224,3),np.uint8);self.map=np.zeros((3,96,96),np.float32)
        self.reset_calls=[];self.actions=[]
    def reset(self,**kwargs): self.reset_calls.append(kwargs);return self._observation()
    def close(self):pass
    def settings(self):return dict(contract=hard.MODEL_CONTRACT)
    def teacher_clearance(self):return self.clearance
    def _observation(self):
        state=np.zeros(13,np.float32);state[0]=self.distance
        return dict(frame=self.frame,state=state,map=self.map,timestamp=self.index*.05)
    def step(self,action):
        self.actions.append(action.copy());self.index+=1
        self.frame[:]=self.index%256;self.map[2,0,self.index%96]=1
        return self._observation(),0.,self.index==self.finish,False,dict(success=self.index==self.finish,
            collision=False,out_of_bounds=False,altitude_violation=False,applied_action=action.tolist(),
            distance=.1,horizontal_speed=0.,goal_hold_steps=20)


class Expert:
    def __init__(self,env):self.env=env
    def action(self):return np.array([-.3,0.,0.],np.float32),dict(valid=True)


class Student:
    identity=hard.parent_identity()
    def __init__(self):self.resets=0;self.calls=[]
    def reset(self):self.resets+=1
    def __call__(self,inputs):
        self.calls.append(set(inputs))
        return np.array([.8,0.,0.],np.float32)


class Tests(unittest.TestCase):
    def test_all20_fresh_splits_preserve_protected_namespaces(self):
        seen=set()
        for split,start in [('train',1880000),('validation',1890000)]:
            plan=hard.flight_plan(split)
            seeds={row['seed'] for row in plan}
            self.assertEqual(seeds,set(range(start,start+20)))
            self.assertEqual(len({r['family'] for r in plan}),20)
            self.assertEqual(len({r['layout_id'] for r in plan}),20)
            self.assertFalse(seeds&seen);seen.update(seeds)
            self.assertTrue(all(row['scenario']=='full-route-hardcase' for row in plan))
        for split in ('development','final'):
            with self.assertRaises(ValueError):hard.flight_plan(split)

    def test_successful_student_needs_no_expert_takeover(self):
        env=Env();student=Student()
        arrays,labels,events,outcome=hard._episode(env,Expert(env),student=student,deadline=1,clock=lambda:0)
        self.assertTrue(outcome['eligible_for_training'])
        self.assertFalse(outcome['expert_takeover'])
        self.assertEqual(student.resets,1)
        self.assertEqual(len(student.calls),45)
        self.assertTrue(all(keys=={'frames','state','maps'} for keys in student.calls))
        self.assertTrue(arrays['behavior_student'].all())
        self.assertFalse(events)
        self.assertAlmostEqual(arrays['actions'][0,0],-.3)
        self.assertAlmostEqual(arrays['executed_actions'][0,0],.8)
        self.assertEqual(arrays['frames'][0,0,0,0],0)
        self.assertEqual(arrays['frames'][1,0,0,0],1)
        self.assertEqual(hard.validate_episode_arrays(arrays),45)
        self.assertTrue(all(row['behavior_policy']=='pinned_recovery_parent_student' for row in labels))

    def test_actual_clearance_guard_takes_over_without_resetting_gru(self):
        env=Env();original=env.step
        def step(action):
            result=original(action)
            if env.index==5:env.clearance=.69
            return result
        env.step=step;student=Student()
        arrays,labels,events,outcome=hard._episode(env,Expert(env),student=student,deadline=1,clock=lambda:0)
        self.assertTrue(outcome['eligible_for_training'])
        self.assertEqual(student.resets,1)
        self.assertEqual(len(student.calls),5)
        self.assertEqual(events[0]['reason'],'clearance_guard')
        self.assertEqual(events[0]['step'],5)
        self.assertTrue(arrays['recovery'][5:].all())
        np.testing.assert_allclose(arrays['actions'][5:],arrays['executed_actions'][5:])

    def test_full_800_step_parent_history_precedes_cap_takeover(self):
        env=Env();env.finish=805;student=Student()
        arrays,_,events,outcome=hard._episode(env,Expert(env),student=student,deadline=1,clock=lambda:0)
        self.assertEqual(len(student.calls),800)
        self.assertEqual(student.resets,1)
        self.assertEqual(outcome['student_steps'],800)
        self.assertEqual(events[0]['step'],800)
        self.assertEqual(events[0]['reason'],'student_40second_cap')
        self.assertEqual(hard.validate_episode_arrays(arrays),805)
        self.assertTrue(outcome['eligible_for_training'])

    def test_near_goal_stall_uses_actual_or_observed_progress(self):
        env=Env();env.finish=50;env.distance=.4;student=Student()
        arrays,_,events,outcome=hard._episode(env,Expert(env),student=student,deadline=1,clock=lambda:0)
        self.assertEqual(events[0]['reason'],'stalled_near_goal')
        self.assertEqual(events[0]['step'],39)
        self.assertEqual(outcome['student_steps'],39)
        self.assertTrue(arrays['recovery'][39:].all())
        self.assertFalse(hard.stalled_near_goal([.4]*39,[.4]*39))
        self.assertFalse(hard.stalled_near_goal(np.linspace(.6,.3,40).tolist(),[4.]*40))
        self.assertFalse(hard.stalled_near_goal([.1]*40,[.1]*40))

    def test_invalid_teacher_blocks_actual_transition(self):
        env=Env();student=Student()
        class Unsafe:
            def action(self):return np.zeros(3),dict(valid=False,reason='unsafe_origin')
        arrays,labels,_,outcome=hard._episode(env,Unsafe(),student=student,deadline=1,clock=lambda:0)
        self.assertFalse(outcome['eligible_for_training'])
        self.assertFalse(env.actions)
        self.assertFalse(student.calls)
        self.assertFalse(labels[0]['transition_executed'])
        self.assertEqual(hard.validate_episode_arrays(arrays),0)

    def test_validator_rejects_nonprefix_mask_or_future_data(self):
        env=Env();arrays,*_=hard._episode(env,Expert(env),student=Student(),deadline=1,clock=lambda:0)
        altered={k:v.copy() for k,v in arrays.items()};altered['behavior_student'][4]=False
        with self.assertRaises(ValueError):hard.validate_episode_arrays(altered)
        altered={k:v.copy() for k,v in arrays.items()};altered['timestamps'][1]=.4
        with self.assertRaises(ValueError):hard.validate_episode_arrays(altered)
        with self.assertRaises(ValueError):hard.validate_episode_arrays({**arrays,'privileged_goal':np.zeros((45,3))})

    def test_partial_manifest_resume_and_file_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'data'
            value=hard.collect(output,max_episodes=1,env_factory=Env,expert_factory=Expert,student_policy=Student())
            self.assertEqual(value['status'],'incomplete')
            self.assertEqual(value['student_identity'],hard.parent_identity())
            hard.validate_manifest(output,require_complete=False)
            with self.assertRaises(ValueError):hard.validate_manifest(output)
            value=hard.collect(output,resume=True,max_episodes=1,env_factory=Env,expert_factory=Expert,student_policy=Student())
            self.assertEqual(len(value['episodes']),2)
            self.assertEqual(value['episodes'][0]['scenario'],'full-route-hardcase')
            arrays=output/value['episodes'][0]['directory']/'arrays.npz'
            with arrays.open('ab') as stream:stream.write(b'corruption')
            with self.assertRaisesRegex(ValueError,'hash'):hard.validate_manifest(output,require_complete=False)

    def test_parent_pin_is_required_and_wrong_split_never_collects(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):hard.collect(Path(temp)/'data',student_sha256='0'*64,student_policy=Student())
            with self.assertRaises(ValueError):hard.collect(Path(temp)/'data','development',student_policy=Student())


if __name__=='__main__':unittest.main()
