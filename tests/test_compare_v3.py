import copy
import unittest

from experiments.reward100k.compare_v3 import GROUP_WEIGHTS, compare


def report():
    flights=[dict(episode_id=g,scenario=g,start=[1.,0.,1.],goal=[19.,0.,1.],family='gates',seed=1,
                  status='collision',before_contact_or_end_goal_closure_m=.5) for g in GROUP_WEIGHTS]
    return dict(split='development',launch='historical',checkpoint_sha256='a'*64,bridge_sha256='b'*64,
                vocabulary_sha256='c'*64,evaluation_sha256='d'*64,full_limit=3600,recovery_limit=1200,
                catalog_sha256=None,device='cuda',plan=[r['episode_id'] for r in flights],flights=flights)


class MatchedFlightScoring(unittest.TestCase):
    def test_exits_and_collisions_score_equally_and_a_finish_counts(self):
        old=report()
        new=copy.deepcopy(old)
        new['flights'][0]['status']='exit'
        result=compare(old,new)
        self.assertEqual(result['full_finish_delta'],0)
        self.assertEqual(result['success_only_index_percent'],{'before':0.,'after':0.})
        new['flights'][0]['status']='success'
        self.assertEqual(compare(old,new)['success_only_index_percent']['after'],70.)

    def test_rejects_changed_start_or_partial_or_changed_time_budget(self):
        for change in ('start','partial','time'):
            old=report()
            new=copy.deepcopy(old)
            if change=='start':
                new['flights'][0]['start'][0]=.7
            elif change=='time':
                new['full_limit']=1200
            else:
                new['flights'].pop()
            with self.assertRaises(ValueError):
                compare(old,new)

    def test_requires_matching_optional_host_and_mapper_ids(self):
        for key in ('bridge_runtime_image', 'host_id'):
            old=report()
            new=copy.deepcopy(old)
            new[key]='host-or-bridge-a'
            with self.assertRaises(ValueError):
                compare(old,new)
            old[key]=new[key]
            self.assertEqual(compare(old,new)['full_finish_delta'],0)
