import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from drone_nav import recovery96_collection as collection


class Env:
    def __init__(self, **kwargs):
        self.index=0; self.frame=np.zeros((224,224,3),np.uint8)
        self.map=np.zeros((3,96,96),np.float32); self.clearance=.9; self.executed=[]
        self.raw=np.zeros(16); self.goal=np.array([3.5,0.,1.])
    def reset(self, **kwargs): return self._observation()
    def settings(self): return dict(contract=collection.MODEL_CONTRACT)
    def close(self): pass
    def teacher_clearance(self): return self.clearance
    def _observation(self):
        state=np.zeros(13,np.float32)
        state[0]=-1 if self.index<5 else 1
        state[3]=.4 if self.index<5 else 0
        return dict(frame=self.frame,state=state,map=self.map,timestamp=self.index*.05)
    def step(self, action):
        self.executed.append(action.copy()); self.index+=1
        self.frame[:]=self.index; self.map[2,0,self.index%96]=1
        return self._observation(),0.,self.index==42,False,dict(success=self.index==42,
            collision=False,out_of_bounds=False,altitude_violation=False,
            applied_action=action.tolist(),distance=.1,horizontal_speed=0.,goal_hold_steps=20)


class Expert:
    def __init__(self,env): self.env=env
    def action(self):
        return np.array([-.5 if self.env.index<5 else 0.,0.,0.],np.float32),dict(valid=True,routecost_m=3.5)


class Student:
    identity=dict(sha256=collection.PARENT_SHA256,epoch=5,model_contract=collection.PARENT_CONTRACT,trained=True)
    def __init__(self): self.calls=[]; self.resets=0
    def reset(self): self.resets+=1
    def __call__(self,inputs):
        self.calls.append(set(inputs))
        return np.array([.8,0.,0.],np.float32)


def episode(scenario='baseline',env=None,clock=lambda:0):
    env=env or Env()
    return collection._episode(env,Expert(env),scenario=scenario,student=Student(),
        deadline=1,max_steps=400,clock=clock)


class Tests(unittest.TestCase):
    def test_all20_splits_and_layouts_are_registered_and_disjoint(self):
        seen=set()
        for split,layouts,n in [('train',40,160),('validation',20,80),('development',20,60),('final',20,60)]:
            plan=collection.flight_plan(split)
            seeds={row['seed'] for row in plan}
            self.assertEqual(len(plan),n)
            self.assertEqual(len(seeds),layouts)
            self.assertEqual(len({r['family'] for r in plan}),20)
            self.assertFalse(seen&seeds); seen.update(seeds)
        self.assertNotIn('dagger',{r['scenario'] for r in collection.flight_plan('development')})
        with self.assertRaises(ValueError): collection.collect('/tmp/unused','development')

    def test_preaction_targets_maps_and_per_family_coverage(self):
        raw,labels,events,outcome=episode()
        self.assertTrue(outcome['eligible_for_training'])
        self.assertEqual(collection.validate_episode_arrays(raw),42)
        self.assertEqual(raw['frames'][0,0,0,0],0)
        self.assertEqual(raw['frames'][1,0,0,0],1)
        self.assertEqual(raw['maps'][0].sum(),0)
        self.assertEqual(raw['maps'][1].sum(),1)
        self.assertEqual(collection.coverage(raw),dict(reverse=5,braking=5,stop=37,goal_behind=5))
        self.assertTrue(all(row['valid'] for row in labels))
        self.assertFalse(raw['behavior_student'].any())

    def test_dagger_targets_distinct_from_actual_behavior_and_bounded_prefix(self):
        env=Env(); student=Student()
        raw,labels,events,outcome=collection._episode(env,Expert(env),scenario='dagger',student=student,
            deadline=1,max_steps=400,clock=lambda:0)
        self.assertTrue(outcome['eligible_for_training'])
        self.assertEqual(raw['behavior_student'].sum(),40)
        self.assertEqual(student.resets,1)
        self.assertEqual(student.calls[0],{'frames','maps','state'})
        self.assertEqual(raw['actions'][0,0],-.5)
        self.assertAlmostEqual(raw['executed_actions'][0,0],.8)
        self.assertEqual(events[0]['step'],40)
        self.assertEqual(labels[0]['behavior_policy'],'pinned_parent_student')
        self.assertEqual(labels[-1]['behavior_policy'],'recovery_velocity_geometry_expert')
        collection.validate_episode_arrays(raw)

    def test_guard_preempts_student_before_clearance_limit(self):
        env=Env()
        original_step=env.step
        def step(action):
            result=original_step(action)
            if env.index==2: env.clearance=.69
            return result
        env.step=step
        raw,labels,events,outcome=episode('dagger',env)
        self.assertTrue(outcome['eligible_for_training'])
        self.assertEqual(raw['behavior_student'].sum(),2)
        self.assertEqual(events[0]['reason'],'clearance_guard')
        self.assertFalse(raw['behavior_student'][2])

    def test_unqualified_teacher_never_executes_invalid_transition(self):
        env=Env()
        class Unsafe:
            def action(self): return np.zeros(3),dict(valid=False,reason='unsafe_origin')
        raw,labels,_,outcome=collection._episode(env,Unsafe(),scenario='dagger',student=Student(),
            deadline=1,max_steps=400,clock=lambda:0)
        self.assertFalse(outcome['eligible_for_training'])
        self.assertEqual(len(raw['actions']),0)
        self.assertFalse(env.executed)
        self.assertFalse(labels[0]['transition_executed'])

    def test_dagger_launch_rejects_near_goal_and_overlong_route_before_student(self):
        for distance,cost in [(.195,.195),(13.76,13.767),(3.5,8.)]:
            env=Env(); env.goal[0]=distance
            class LaunchExpert(Expert):
                def action(self):
                    target,status=super().action()
                    return target,{**status,'routecost_m':cost}
            student=Student()
            raw,labels,events,outcome=collection._episode(env,LaunchExpert(env),scenario='dagger',
                student=student,deadline=1,max_steps=400,clock=lambda:0)
            self.assertFalse(outcome['eligible_for_training'])
            self.assertFalse(outcome['dagger_launch']['valid'])
            self.assertEqual(outcome['dagger_launch']['canonical_routecost_m'],cost)
            self.assertFalse(student.calls)
            self.assertFalse(env.executed)
            self.assertEqual(len(raw['actions']),0)

    def test_strict_array_masks_and_causality(self):
        raw,*_=episode('dagger')
        for key,index,value in [('maps',(0,0,0,0),2),('timestamps',1,.9),
                               ('behavior_student',41,True),('terminal',0,True)]:
            altered={k:v.copy() for k,v in raw.items()}
            altered[key][index]=value
            with self.assertRaises(ValueError): collection.validate_episode_arrays(altered)
        with self.assertRaises(ValueError): collection.validate_episode_arrays({**raw,'teacher_geometry':np.zeros(42)})

    def test_partial_manifest_checksums_and_resume_keep_all_scenarios(self):
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'collection'
            value=collection.collect(output,max_episodes=4,student_policy=Student(),env_factory=Env,expert_factory=Expert)
            self.assertEqual(value['status'],'incomplete')
            self.assertEqual(value['total_frames'],168)
            self.assertEqual(value['training_cache_bytes_estimate'],168*collection.CACHE_BYTES_PER_FRAME)
            self.assertTrue(value['episodes'][-1]['eligible_for_training'])
            collection.validate_manifest(output,require_complete=False)
            with self.assertRaises(ValueError): collection.validate_manifest(output)
            resumed=collection.collect(output,resume=True,max_episodes=1,student_policy=Student(),env_factory=Env,expert_factory=Expert)
            self.assertEqual(len(resumed['episodes']),5)
            labels=output/resumed['episodes'][0]['directory']/'labels.json'
            labels.write_text('[]')
            with self.assertRaisesRegex(ValueError,'hash'): collection.validate_manifest(output,require_complete=False)

    def test_failed_registered_reset_is_preserved_and_never_silently_retried(self):
        class RejectedOrigin(Env):
            def reset(self,**kwargs): raise ValueError('No safe same-layout launch')
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'collection'
            value=collection.collect(output,max_episodes=1,student_policy=Student(),
                env_factory=RejectedOrigin,expert_factory=Expert)
            self.assertEqual(len(value['episodes']),1)
            self.assertFalse(value['episodes'][0]['eligible_for_training'])
            self.assertEqual(value['episodes'][0]['n'],0)
            self.assertIn('No safe same-layout launch',value['episodes'][0]['outcome']['error'])
            resumed=collection.collect(output,resume=True,max_episodes=1,student_policy=Student(),
                env_factory=RejectedOrigin,expert_factory=Expert)
            self.assertEqual(len(resumed['episodes']),2)
            self.assertEqual(resumed['episodes'][0],value['episodes'][0])

    def test_empty_dagger_prefix_does_not_claim_successful_takeover(self):
        env=Env(); env.clearance=.69
        raw,_,_,outcome=episode('dagger',env)
        self.assertEqual(raw['behavior_student'].sum(),0)
        self.assertFalse(outcome['eligible_for_training'])


if __name__=='__main__': unittest.main()
