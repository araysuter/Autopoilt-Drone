import unittest
import numpy as np
from drone_nav.velocity_collection import _episode
from drone_nav.velocity_dagger import RollinEnv
from tests.test_velocity_collection import Env, Expert

class Tests(unittest.TestCase):
    def test_actor_visits_have_causal_expert_labels_and_teacher_takeover(self):
        class LongEnv(Env):
            def step(self, action):
                self.events.append(('step',self.index))
                self.index+=1
                return self._observation(),0.,self.index==65,False,{
                    'success':self.index==65,'applied_action':action,'collision':False}
        env=LongEnv()
        class Actor:
            def __init__(self): self.calls=0
            def action(self,obs):
                assert set(obs)=={'frame','state'}
                self.calls+=1
                env.events.append(('actor',env.index))
                return np.full(3,-.7)
        actor=Actor();wrapper=RollinEnv(env,actor)
        arrays,_,_,outcome=_episode(wrapper,Expert(env),disturbance='baseline',deadline=100,clock=lambda:0)
        self.assertTrue(outcome['eligible_for_training'])
        self.assertEqual(actor.calls,65)
        self.assertEqual(sum(wrapper.behavior_actor),20)
        np.testing.assert_allclose(arrays['actions'],.1)
        np.testing.assert_allclose(arrays['applied_actions'][40:60],-.7)
        np.testing.assert_allclose(arrays['applied_actions'][60:],.1)
        self.assertEqual(env.events,[(kind,i) for i in range(65) for kind in ('expert','actor','step')])

if __name__=='__main__':unittest.main()
