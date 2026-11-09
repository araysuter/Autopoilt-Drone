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


# Versioned late-window collection and eligibility tests use tiny images so they
# exercise real array/label hashing without allocating full video-sized fixtures.
def test_variable_windows_and_whole_flight_subset_are_strict(tmp_path):
    import json
    from unittest.mock import patch
    import pytest
    from drone_nav import velocity_collection as base
    from drone_nav import velocity_dagger as dagger
    from drone_nav.attitude_collection import file_hash
    from tests.test_velocity_curriculum import SmallEnv
    calls=[]
    class LateEnv(SmallEnv):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.success_case=len(calls)%4<2;calls.append(self)
        def step(self,action):
            self.index+=1
            terminal=self.index==542
            return self._observation(),0.,terminal,False,dict(
                success=terminal and self.success_case,collision=terminal and not self.success_case,
                applied_action=np.asarray(action))
    class Actor:
        def __init__(self,path):pass
        def action(self,obs):return np.full(3,-.7,np.float32)
    checkpoint=tmp_path/'actor.pt';checkpoint.write_bytes(b'fake-actor-for-causal-fixture')
    with patch.dict(base.SHAPES,frames=(1,1,3)):
        output=tmp_path/'data'
        value=dagger.collect(output,checkpoint,profile=dagger.WINDOW_PROFILE,
            env_factory=LateEnv,expert_factory=Expert,actor_factory=Actor)
        assert value['status']=='failed' and len(value['episodes'])==32
        assert value['eligibility_summary']==dict(attempted=32,eligible=16,rejected=16,rejection_reasons={'collision':16})
        records=dagger.validated_eligible_records(output,expected_source_hashes=dagger.source_identity())
        assert len(records)==16 and len({r['family'] for r in records})==8
        late=value['episodes'][3]
        with np.load(output/late['directory']/'arrays.npz') as a:
            assert a['behavior_actor'].sum()==40
            assert not a['behavior_actor'][:480].any() and a['behavior_actor'][480:520].all()
            assert not a['eligible_for_training'].any()  # Failed raw flight remains present.
        with pytest.raises(ValueError):dagger.validate_manifest(output)
        path=output/'manifest.json'
        original=json.loads(path.read_text())
        for mutation in ('counts','missing','families'):
            import copy
            bad=copy.deepcopy(original)
            if mutation=='counts':bad['eligibility_summary']['rejected']=0
            elif mutation=='missing':bad['episodes'].pop()
            else:bad['episodes'][0]['family']='evaluation-family'
            path.write_text(json.dumps(bad))
            with pytest.raises(ValueError):dagger.validated_eligible_records(output)
        path.write_text(json.dumps(original))
        # Hash-consistent causal tampering still fails the semantic validator.
        record=original['episodes'][0];directory=output/record['directory']
        with np.load(directory/'arrays.npz') as a:arrays={k:a[k] for k in a.files}
        arrays['actual_applied_actions'][40]=0
        arrays['applied_actions'][40]=0
        np.savez_compressed(directory/'arrays.npz',**arrays)
        record['files']['arrays.npz']['sha256']=file_hash(directory/'arrays.npz')
        (directory/'episode.json').write_text(json.dumps(record));path.write_text(json.dumps(original))
        with pytest.raises(ValueError,match='executed actions'):dagger.validated_eligible_records(output)
