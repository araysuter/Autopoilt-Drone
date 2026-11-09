import copy
import unittest
import numpy as np
from drone_nav import recovery96_evaluation as evaluation


def result(suite='full'):
    cases=evaluation.evaluation_plan(suite)
    return dict(registration=evaluation.REGISTRATION,contract=evaluation.MODEL_CONTRACT,
        purpose=evaluation.PURPOSE,split='development',suite=suite,sensor_profile='low-drift',
        registered_plan=cases,complete=True,epoch=5,checkpoint_sha256='a'*64,role='child',
        flights=[{**case,'status':'success'} for case in cases])


class Env:
    def __init__(self):
        self.index=0;self.raw=np.zeros(16);self.goal=np.array([1.,0.,1.]);self.raw[2]=1.;self.actions=[]
    def reset(self,**kwargs):self.scenario=kwargs['scenario'];return self.obs()
    def obs(self):
        return dict(frame=np.full((224,224,3),self.index,np.uint8),state=np.full(13,self.index,np.float32),
            map=np.zeros((3,96,96),np.float32),timestamp=self.index*.05)
    def step(self,action):
        self.actions.append(action.copy());self.index+=1;self.raw[0]=1.;self.raw[10]=.01
        return self.obs(),0,self.index==20,False,dict(success=self.index==20,collision=False,
            out_of_bounds=False,horizontal_speed=.01,goal_hold_steps=self.index)


class Tests(unittest.TestCase):
    def test_exact_all20_monitor_and60_full(self):
        for suite,count in [('monitor',20),('full',60)]:
            cases=evaluation.evaluation_plan(suite)
            self.assertEqual(len(cases),count)
            self.assertEqual(len({r['family'] for r in cases}),20)
            self.assertEqual(len({r['seed'] for r in cases}),20)
            self.assertFalse(any(r['scenario']=='dagger' for r in cases))
        self.assertEqual(evaluation.summary(result())['score'],1.)

    def test_recovery_macro_success_and_separate_scope(self):
        value=result()
        for row in value['flights']:
            if row['scenario']==evaluation.SCENARIOS[1]:row['status']='collision'
            elif row['scenario']==evaluation.SCENARIOS[2] and row['seed']%2:row['status']='exit'
        scored=evaluation.summary(value)
        self.assertAlmostEqual(scored['score'],.7825)
        self.assertAlmostEqual(scored['score_percent'],78.25)
        self.assertEqual(scored['counts']['success'],30)
        self.assertEqual(evaluation.summary(result('monitor'))['score_definition'],'baseline_outcome_index_only')

    def test_zero_success_outcome_index_retains_exit_and_timeout_credit(self):
        value=result()
        for row in value['flights']:row['status']='exit'
        value['flights'][0]['status']='collision'
        scored=evaluation.summary(value)
        self.assertEqual(scored['counts']['success'],0)
        self.assertAlmostEqual(scored['score'],.0965)
        for status,expected in [('timeout',.05),('collision',0.),('exit',.1)]:
            for row in value['flights']:row['status']=status
            self.assertAlmostEqual(evaluation.summary(value)['score'],expected)

    def test_partial_invalid_and_changed_registration_never_select(self):
        value=result();value['complete']=False;value['flights']=value['flights'][:1]
        self.assertIsNone(evaluation.summary(value)['score'])
        value=result();value['flights'][0]['status']='invalid'
        self.assertFalse(evaluation.summary(value)['selectable'])
        for mutate in [lambda x:x['flights'].pop(),lambda x:x['flights'][0].__setitem__('seed',999),
                       lambda x:x.__setitem__('sensor_profile','unknown'),
                       lambda x:x['flights'].__setitem__(1,copy.deepcopy(x['flights'][0]))]:
            value=result();mutate(value)
            with self.assertRaises(ValueError):evaluation.summary(value)

    def test_preaction_student_inputs_and_privileged_goal_diagnostics_separate(self):
        env=Env();seen=[]
        def act(inputs):
            self.assertEqual(set(inputs),{'frames','state','maps'})
            seen.append(inputs['state'].copy());return np.array([-.1,0,0],np.float32)
        row=evaluation._flight(env,act,evaluation.evaluation_plan()[0],deadline=1,clock=lambda:0)
        self.assertEqual(row['status'],'success');self.assertEqual(len(row['trace']),20)
        self.assertEqual(row['trace'][0]['timestamp'],0)
        self.assertEqual(row['trace'][0]['estimated_state'][0],0)
        diag=row['trace'][0]['post_action_privileged_diagnostic']
        self.assertEqual(diag['timestamp'],.05);self.assertEqual(diag['actual_goal'],[1.,0.,1.])
        self.assertEqual(diag['actual_speed_m_s'],.01)
        self.assertEqual(row['diagnostics']['near_goal_reverse_steps'],20)
        self.assertTrue(row['diagnostics']['arrived_any'])

    def test_short_collision_retained_but_short_noncollision_invalid(self):
        class Short(Env):
            collision=True
            def step(self,action):
                obs,_,_,_,info=super().step(action);obs['timestamp']=1/240
                info.update(success=False,collision=self.collision)
                return obs,0,True,False,info
        case=evaluation.evaluation_plan()[0]
        self.assertEqual(evaluation._flight(Short(),lambda _:np.zeros(3),case,deadline=1,clock=lambda:0)['status'],'collision')
        env=Short();env.collision=False
        self.assertEqual(evaluation._flight(env,lambda _:np.zeros(3),case,deadline=1,clock=lambda:0)['status'],'invalid')

    def test_wall_and_invalid_actions_execute_nothing(self):
        case=evaluation.evaluation_plan()[0]
        for action in (np.zeros(4),np.array([2,0,0]),np.array([np.nan,0,0])):
            env=Env();row=evaluation._flight(env,lambda _:action,case,deadline=1,clock=lambda:0)
            self.assertEqual(row['status'],'invalid');self.assertFalse(env.actions)
        env=Env();row=evaluation._flight(env,lambda _:np.zeros(3),case,deadline=1,clock=lambda:2)
        self.assertEqual(row['status'],'wall-budget');self.assertFalse(env.actions)

    def test_trained_checkpoint_rejects_parent_and_wrong_source(self):
        saved=dict(trained=True,epoch=1,metadata=dict(model_contract=evaluation.MODEL_CONTRACT,map_shape=[3,96,96]),
            identity=dict(model_contract=evaluation.MODEL_CONTRACT,map_mode='visible',dataset_source_hashes={'x':'sha'}))
        evaluation.validate_checkpoint(saved,expected_source_hashes={'x':'sha'})
        for mutate in (lambda x:x.__setitem__('epoch',0),lambda x:x.__setitem__('trained',False),
                       lambda x:x['identity'].__setitem__('map_mode','zero'),
                       lambda x:x['metadata'].__setitem__('model_contract','old')):
            value=copy.deepcopy(saved);mutate(value)
            with self.assertRaises(ValueError):evaluation.validate_checkpoint(value,expected_source_hashes={'x':'sha'})


if __name__=='__main__':unittest.main()
