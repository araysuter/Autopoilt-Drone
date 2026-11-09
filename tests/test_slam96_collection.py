import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from drone_nav import slam96_collection as collection


class Env:
    def __init__(self, **kwargs):
        self.index=0
        self.disturbed=False
        self.frame=np.zeros((224,224,3),np.uint8)
        self.map=np.zeros((3,96,96),np.float32)
        self.events=[]
    def reset(self, **kwargs): return self._observation()
    def close(self): pass
    def settings(self): return {'contract':collection.MODEL_CONTRACT}
    def _observation(self):
        state=np.zeros(13,np.float32)
        state[0]=self.index
        state[1]=float(self.disturbed)
        return dict(frame=self.frame,state=state,map=self.map,timestamp=self.index*.05)
    def step(self, target):
        self.events.append(('step',self.index))
        self.index+=1
        self.frame[:]=self.index
        self.map[2,0,self.index % 96]=1
        return self._observation(),0.,self.index==42,False,dict(
            success=self.index==42,collision=False,out_of_bounds=False,altitude_violation=False)


class Expert:
    def __init__(self, env): self.env=env
    def action(self):
        self.env.events.append(('expert',self.env.index))
        return np.full(3,.2 if self.env.disturbed else .1),dict(valid=True)


def perturb(env, kind, **kwargs):
    env.events.append(('perturb',env.index))
    env.disturbed=True
    return env._observation()


class Tests(unittest.TestCase):
    def test_plan_has_independent_balanced_layouts_and_isolated_namespaces(self):
        namespaces=[]
        for split,n,start in [('train',32,1740000),('validation',8,1750000),
                              ('development',8,1760000),('final',8,1770000)]:
            plan=collection.flight_plan(split)
            self.assertEqual(len(plan),n*3)
            seeds={row['seed'] for row in plan}
            self.assertEqual(seeds,set(range(start,start+n)))
            self.assertEqual(len({r['layout_id'] for r in plan}),n)
            self.assertEqual(len({r['family'] for r in plan}),8)
            namespaces.append(seeds)
        for i, first in enumerate(namespaces):
            for second in namespaces[i+1:]: self.assertFalse(first & second)
        with self.assertRaises(ValueError): collection.collect('/tmp/unused','development')

    def test_current_input_and_teacher_target_precede_step(self):
        env=Env()
        arrays,labels,events,outcome=collection._episode(env,Expert(env),
            disturbance='lateral-velocity',deadline=1,clock=lambda:0,perturb=perturb)
        self.assertTrue(outcome['eligible_for_training'])
        self.assertEqual(arrays['maps'].dtype,np.uint8)
        self.assertEqual(arrays['maps'].shape,(42,3,96,96))
        self.assertEqual(arrays['frames'][0,0,0,0],0)
        self.assertEqual(arrays['frames'][1,0,0,0],1)
        self.assertEqual(arrays['maps'][0].sum(),0)
        self.assertEqual(arrays['maps'][1].sum(),1)
        np.testing.assert_allclose(arrays['actions'][40],.2)
        self.assertEqual(arrays['state'][40,1],1)
        self.assertEqual(events,[dict(step=40,timestamp=2.,kind='lateral-velocity',applied=True)])
        self.assertEqual(env.events[80:84],[('perturb',40),('expert',40),('step',40),('expert',41)])
        self.assertEqual(collection.validate_episode_arrays(arrays),42)
        self.assertEqual(len(labels),42)

    def test_teacher_failure_is_retained_without_executing_invalid_target(self):
        env=Env()
        class BadExpert:
            def action(self): return np.ones(3),dict(valid=False,reason='unsafe_origin')
        arrays,labels,events,outcome=collection._episode(env,BadExpert(),
            disturbance='baseline',deadline=1,clock=lambda:0)
        self.assertFalse(outcome['eligible_for_training'])
        self.assertEqual(len(arrays['actions']),0)
        self.assertEqual(collection.validate_episode_arrays(arrays),0)
        self.assertFalse(labels[0]['transition_executed'])
        self.assertEqual(env.index,0)

    def test_array_validator_rejects_future_time_and_nonbinary_or_conflicting_map(self):
        arrays,*_=collection._episode(Env(),Expert(Env()),disturbance='baseline',deadline=1,clock=lambda:0)
        for key,mutate in [
            ('timestamps',lambda a:a.__setitem__(1,.9)),
            ('maps',lambda a:a.__setitem__((0,0,0,0),2)),
            ('maps',lambda a:a.__setitem__((0,slice(0,2),0,0),1)),
            ('terminal',lambda a:a.__setitem__(0,True))]:
            changed={k:v.copy() for k,v in arrays.items()}
            mutate(changed[key])
            with self.assertRaises(ValueError): collection.validate_episode_arrays(changed)
        with self.assertRaises(ValueError): collection.validate_episode_arrays({**arrays,'true_position':np.zeros((42,3))})

    def test_partial_manifest_validates_hashes_and_resume_retains_flights(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'dataset'
            value=collection.collect(output,max_episodes=1,env_factory=Env,expert_factory=Expert)
            self.assertEqual(value['status'],'incomplete')
            self.assertEqual(value['total_frames'],42)
            self.assertEqual(value['action_profile']['count'],42)
            collection.validate_manifest(output,require_complete=False,split='train')
            with self.assertRaises(ValueError): collection.validate_manifest(output)
            with patch('drone_nav.velocity_control.perturb_velocity_env',perturb):
                resumed=collection.collect(output,resume=True,max_episodes=1,env_factory=Env,expert_factory=Expert)
            self.assertEqual(len(resumed['episodes']),2)
            self.assertTrue(resumed['episodes'][1]['eligible_for_training'])
            arrays=output/resumed['episodes'][0]['directory']/'arrays.npz'
            with arrays.open('ab') as stream: stream.write(b'corrupt')
            with self.assertRaisesRegex(ValueError,'hash'): collection.validate_manifest(output,require_complete=False)

    def test_wall_interruption_kept_as_attempt_on_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'dataset'
            tick=iter([0,0,0,2])
            value=collection.collect(output,wall_seconds=1,max_episodes=1,env_factory=Env,
                                     expert_factory=Expert,clock=lambda:next(tick))
            self.assertEqual(value['episodes'][0]['n'],1)
            self.assertTrue(value['episodes'][0]['outcome']['wall_budget_reached'])
            resumed=collection.collect(output,resume=True,max_episodes=1,env_factory=Env,expert_factory=Expert)
            self.assertEqual(len(resumed['episodes']),1)
            self.assertEqual(len(resumed['interrupted_attempts']),1)
            self.assertEqual(resumed['episodes'][0]['n'],42)
            collection.validate_manifest(output,require_complete=False)

    def test_full_plan_without_10000_fresh_frames_is_not_eligible(self):
        # The 96-flight registration itself does not waive the fresh frame floor.
        self.assertEqual(collection.MIN_TRAIN_FRAMES,10000)
        self.assertGreater(10000,len(collection.flight_plan('train'))*42)


if __name__=='__main__': unittest.main()
