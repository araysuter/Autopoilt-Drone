import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from drone_nav.velocity_collection import (_episode, flight_plan, collect,
    validate_manifest, TRAIN_SEEDS, VALIDATION_SEEDS, DEVELOPMENT_SEEDS)


class Env:
    def __init__(self, **kwargs):
        self.index = 0
        self.events = []
        self.disturbed = False
    def reset(self, **kwargs): return self._observation()
    def settings(self): return {'contract': 'fake'}
    def close(self): pass
    def _observation(self):
        state = np.zeros(13, np.float32); state[12] = 1.
        state[0] = 1 if self.disturbed else 0
        return {'frame': np.zeros((224,224,3), np.uint8), 'state': state,
                'timestamp': self.index*.05}
    def apply_disturbance(self, kind):
        self.events.append(('disturbance', self.index)); self.disturbed = True
    def step(self, action):
        self.events.append(('step', self.index))
        self.index += 1
        return self._observation(), 0., self.index == 42, False, {
            'applied_action': action*.5, 'success': self.index == 42,
            'collision': False}

class Expert:
    def __init__(self, env): self.env = env
    def action(self):
        self.env.events.append(('expert', self.env.index))
        return np.full(3, .2 if self.env.disturbed else .1), {'valid': True}

class Tests(unittest.TestCase):
    def test_split_plan_and_reservations(self):
        for split,seeds in [('train',TRAIN_SEEDS),('validation',VALIDATION_SEEDS)]:
            plan = flight_plan(split)
            self.assertEqual(len(plan),32)
            self.assertEqual(set(row['seed'] for row in plan),set(seeds))
            self.assertEqual(len(set(row['family'] for row in plan)),8)
        self.assertFalse(set(TRAIN_SEEDS)&set(VALIDATION_SEEDS)&set(DEVELOPMENT_SEEDS))
        with self.assertRaises(ValueError): flight_plan('development')

    def test_causal_perturbed_observation_and_actual_command(self):
        env = Env()
        arrays, labels, events, outcome = _episode(env,Expert(env),disturbance='altitude',deadline=100,clock=lambda:0)
        self.assertTrue(outcome['eligible_for_training'])
        self.assertEqual(events[0]['step'],40)
        self.assertEqual(arrays['state'][40,0],1)
        np.testing.assert_allclose(arrays['actions'][40],.2)
        np.testing.assert_allclose(arrays['applied_actions'],arrays['actions']*.5)
        self.assertEqual(env.events[-3:], [('step',40),('expert',41),('step',41)])
        self.assertEqual(len(labels),42)
        self.assertTrue(arrays['terminal'][-1])
        self.assertFalse(arrays['terminal'][:-1].any())
        self.assertNotIn('previous_actions',arrays)

    def test_invalid_origin_never_executed(self):
        env = Env()
        class Unsafe(Expert):
            def action(self): raise ValueError('unsafe_origin')
        arrays,labels,_,outcome = _episode(env,Unsafe(env),disturbance='baseline',deadline=100,clock=lambda:0)
        self.assertEqual(len(arrays['state']),0)
        self.assertFalse(outcome['eligible_for_training'])
        self.assertEqual(env.events,[])
        self.assertFalse(labels[0]['transition_executed'])

    def test_budget_does_not_query_expert(self):
        env=Env()
        arrays,_,_,outcome=_episode(env,Expert(env),disturbance='baseline',deadline=0,clock=lambda:0)
        self.assertEqual(len(arrays['frames']),0)
        self.assertTrue(outcome['wall_budget_reached'])

    def test_manifest_hash_verification_and_smoke_never_eligible(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'data'
            value=collect(output,smoke=True,env_factory=Env,expert_factory=Expert)
            self.assertEqual(value['status'],'incomplete')
            self.assertFalse(value['eligible_for_training'])
            validate_manifest(output,require_complete=False)
            with self.assertRaises(ValueError): validate_manifest(output)
            arrays=output/value['episodes'][0]['directory']/'arrays.npz'
            arrays.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash'): validate_manifest(output,require_complete=False)

    def test_complete_dataset_rejects_semantic_outcome_label_and_event_corruption(self):
        import copy
        from drone_nav.attitude_collection import file_hash
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'data'
            original=collect(output,env_factory=Env,expert_factory=Expert)
            self.assertEqual(original['status'],'complete')
            validate_manifest(output)
            manifest_path=output/'manifest.json'
            for key,changed in [('success',False),('error','invalid_expert_origin'),('terminated',False)]:
                value=copy.deepcopy(original)
                value['episodes'][0]['outcome'][key]=changed
                manifest_path.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError,'outcome'): validate_manifest(output)
            value=copy.deepcopy(original)
            value['source_hashes'].pop('attitude_sim.py')
            manifest_path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'file set'): validate_manifest(output)
            for filename,index in [('labels.json',0),('disturbances.json',1)]:
                value=copy.deepcopy(original)
                record=value['episodes'][index]
                path=output/record['directory']/filename
                saved=path.read_text()
                rows=json.loads(saved)
                if filename=='labels.json': rows[0]['timestamp']+=.01
                else: rows[0]['timestamp']+=.05
                path.write_text(json.dumps(rows))
                record['files'][filename]['sha256']=file_hash(path)
                manifest_path.write_text(json.dumps(value))
                with self.assertRaises(ValueError): validate_manifest(output)
                path.write_text(saved)
            manifest_path.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError,'pinned'):
                validate_manifest(output,expected_source_hashes={'different':'teacher'})
            validate_manifest(output)

if __name__=='__main__': unittest.main()
