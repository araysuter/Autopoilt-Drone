import copy
import unittest
import numpy as np
from drone_nav import slam96_evaluation as evaluation
from drone_nav.slam96_collection import flight_plan, MODEL_CONTRACT


def result():
    cases=flight_plan('development')
    return dict(registration=evaluation.REGISTRATION,contract=MODEL_CONTRACT,
                purpose=evaluation.PURPOSE,split='development',registered_plan=cases,
                complete=True,epoch=5,checkpoint_sha256='a'*64,
                flights=[{**case,'status':'success'} for case in cases])


class Env:
    def __init__(self):
        self.index=0
        self.raw=np.zeros(16)
        self.disturbed=False
        self.steps=[]
    def reset(self, **kwargs): return self.obs()
    def obs(self):
        state=np.zeros(13,np.float32)
        state[0]=self.index
        state[1]=float(self.disturbed)
        maps=np.zeros((3,96,96),np.float32)
        maps[0,0,:self.index]=1
        return dict(frame=np.full((224,224,3),self.index,np.uint8),state=state,map=maps,timestamp=self.index*.05)
    def step(self, action):
        self.steps.append(action.copy())
        self.index+=1
        self.raw[0]=self.index
        return self.obs(),0,self.index==42,False,dict(success=self.index==42,collision=False,out_of_bounds=False)


def perturb(env, kind):
    env.disturbed=True
    return env.obs()


class Tests(unittest.TestCase):
    def test_checkpoint_rejects_initialization_contract_and_source_drift(self):
        saved=dict(trained=True,epoch=5,metadata=dict(model_contract=MODEL_CONTRACT,map_shape=[3,96,96]),
                   identity=dict(model_contract=MODEL_CONTRACT,map_mode='visible',dataset_source_hashes={'file':'sha'}))
        evaluation.validate_checkpoint(saved,expected_source_hashes={'file':'sha'})
        mutations=[lambda v:v.__setitem__('trained',False),lambda v:v.__setitem__('epoch',0),
                   lambda v:v['metadata'].__setitem__('map_shape',[3,32,32]),
                   lambda v:v['identity'].__setitem__('map_mode','zero'),
                   lambda v:v['identity'].__setitem__('dataset_source_hashes',{'file':'other'})]
        for mutate in mutations:
            value=copy.deepcopy(saved); mutate(value)
            with self.assertRaises(ValueError):
                evaluation.validate_checkpoint(value,expected_source_hashes={'file':'sha'})

    def test_exact24_cases_and_balanced_composite(self):
        value=result()
        for row in value['flights']:
            if row['disturbance']=='lateral-velocity': row['status']='collision'
            elif row['disturbance']=='heading-overshoot' and row['seed']%2: row['status']='exit'
        scored=evaluation.summary(value)
        self.assertTrue(scored['selectable'])
        self.assertEqual(scored['independent_layouts'],8)
        self.assertEqual(scored['counts']['success'],12)
        self.assertEqual(scored['balanced_recovery_success_rate'],.25)
        self.assertAlmostEqual(scored['composite'],.7825)
        self.assertAlmostEqual(scored['score_percent'],78.25)
        self.assertEqual(scored['recovery_scores']['heading-overshoot'],.55)
        self.assertEqual(scored['recovery_scores']['lateral-velocity'],0.)

    def test_established_outcome_points_preserved(self):
        for status,score in [('success',1.),('exit',.1),('timeout',.05),('collision',0.)]:
            value=result()
            for row in value['flights']: row['status']=status
            actual=evaluation.summary(value)
            self.assertAlmostEqual(actual['composite'],score)
            self.assertAlmostEqual(actual['score_percent'],score*100)
            self.assertTrue(actual['selectable'])
        self.assertEqual(evaluation.summary(value)['baseline_success_rate'],0.)

    def test_partial_and_invalid_have_no_selectable_score(self):
        value=result()
        value['flights']=value['flights'][:1]
        value['complete']=False
        scored=evaluation.summary(value)
        self.assertFalse(scored['selectable'])
        self.assertIsNone(scored['score'])
        value=result()
        value['flights'][1]['status']='invalid'
        self.assertIsNone(evaluation.summary(value)['composite'])
        value['flights'][1]['status']='wall-budget'
        value['complete']=False
        self.assertIsNone(evaluation.summary(value)['composite'])

    def test_rejects_duplicate_final_or_changed_plan_and_false_complete(self):
        mutations=[lambda v:v['flights'].__setitem__(1,copy.deepcopy(v['flights'][0])),
                   lambda v:v['flights'][0].__setitem__('seed',1770000),
                   lambda v:v.__setitem__('registered_plan',flight_plan('final')),
                   lambda v:v['flights'].pop(),
                   lambda v:v.__setitem__('purpose','final-holdout')]
        for mutate in mutations:
            value=result(); mutate(value)
            with self.assertRaises(ValueError): evaluation.summary(value)

    def test_autonomous_current_state_preaction_and_postpose_are_separate(self):
        env=Env()
        calls=[]
        def act(inputs):
            calls.append(inputs['state'].copy())
            self.assertNotIn('raw',inputs)
            self.assertEqual(set(inputs),{'frames','state','maps'})
            return np.array([.1,.2,.3],np.float32)
        row=evaluation._flight(env,act,flight_plan('development')[1],deadline=1,
                               clock=lambda:0,perturb=perturb)
        self.assertEqual(row['status'],'success')
        self.assertEqual(len(row['trace']),42)
        self.assertEqual(row['trace'][0]['timestamp'],0)
        self.assertEqual(row['trace'][0]['estimated_state'][0],0)
        self.assertEqual(row['trace'][0]['occupied_cells'],0)
        self.assertEqual(row['trace'][1]['occupied_cells'],1)
        self.assertEqual(row['trace'][0]['post_action_privileged_diagnostic']['world_position'][0],1)
        self.assertEqual(row['trace'][40]['estimated_state'][1],1)
        self.assertTrue(row['disturbance_applied'])
        self.assertEqual(len(env.steps),len(calls))

    def test_physics_substep_terminal_collision_retains_collision_classification(self):
        class CollisionEnv(Env):
            def step(self, action):
                following, reward, _, _, info=super().step(action)
                following['timestamp']=1/240
                info.update(success=False,collision=True)
                return following,reward,True,False,info
        env=CollisionEnv()
        row=evaluation._flight(env,lambda _:np.zeros(3),flight_plan('development')[0],
            deadline=1,clock=lambda:0)
        self.assertEqual(row['status'],'collision')
        self.assertIsNone(row['error'])
        self.assertEqual(len(row['trace']),1)
        self.assertEqual(row['trace'][0]['post_action_privileged_diagnostic']['timestamp'],1/240)
        class ShortNoncollisionEnv(CollisionEnv):
            def step(self, action):
                following,reward,done,truncated,info=super().step(action)
                info['collision']=False
                return following,reward,done,truncated,info
        row=evaluation._flight(ShortNoncollisionEnv(),lambda _:np.zeros(3),flight_plan('development')[0],
            deadline=1,clock=lambda:0)
        self.assertEqual(row['status'],'invalid')

    def test_invalid_action_is_never_executed(self):
        for target in [np.array([np.nan,0,0]),np.array([2.,0,0]),np.zeros(4)]:
            env=Env()
            row=evaluation._flight(env,lambda _:target,flight_plan('development')[0],
                deadline=1,clock=lambda:0)
            self.assertEqual(row['status'],'invalid')
            self.assertFalse(env.steps)

    def test_wall_bound_and_unsafe_disturbance_are_explicit(self):
        env=Env()
        wall=evaluation._flight(env,lambda _:np.zeros(3),flight_plan('development')[0],
            deadline=1,clock=lambda:2)
        self.assertEqual(wall['status'],'wall-budget')
        self.assertFalse(wall['trace'])
        def unsafe(env, kind): raise ValueError('physical contact')
        row=evaluation._flight(env,lambda _:np.zeros(3),flight_plan('development')[2],
            deadline=1,clock=lambda:0,perturb=unsafe)
        self.assertEqual(row['status'],'invalid')
        self.assertEqual(len(row['trace']),40)
        self.assertFalse(row['disturbance_applied'])


if __name__=='__main__': unittest.main()
