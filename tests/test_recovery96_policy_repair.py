import unittest
import numpy as np
from drone_nav.recovery96_policy_repair import takeover_step,validate,SHAPES,DTYPES

class PolicyRepairTests(unittest.TestCase):
    def test_early_clearance_precedes_eventual_collision(self):
        t=[dict(distance=8,clearance=2) for _ in range(500)]
        t[100]['clearance']=.79
        self.assertEqual(takeover_step(t,'collision'),100)
    def test_near_goal_stall(self):
        t=[dict(distance=5,speed=.2) for _ in range(100)]+[dict(distance=.4,speed=.01) for _ in range(100)]
        self.assertEqual(takeover_step(t,'timeout'),100)
    def test_success_is_not_failure_data(self):
        with self.assertRaises(ValueError):takeover_step([], 'success')
    def test_extended_prefix_and_causal_checks(self):
        n=90
        a={k:np.zeros((n,*shape),dtype=DTYPES[k]) for k,shape in SHAPES.items()}
        a['timestamps']=np.arange(n)*.05;a['next_timestamps']=(np.arange(n)+1)*.05
        a['teacher_valid'][:]=True;a['behavior_student'][:60]=True;a['terminal'][-1]=True
        self.assertEqual(validate(a,60),90)
        a['executed_actions'][70,0]=.5
        with self.assertRaises(ValueError):validate(a,60)
        a['executed_actions'][70,0]=0;a['timestamps'][50]+=.02
        with self.assertRaises(ValueError):validate(a,60)

if __name__=='__main__':unittest.main()
