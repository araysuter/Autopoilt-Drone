import json
import numpy as np
import pytest

from drone_nav import improved_correction_data as corpus
from drone_nav.real_slam_data import load_episode, signature


def test_actual_expert_labels_are_loaded_with_the_complete_parent_prefix(tmp_path):
    p = tmp_path/'episode.npz'
    n=4
    expert=np.full((n,3),.3,np.float32)
    np.savez(p,images=np.zeros((n,224,224,3),np.uint8),state=np.zeros((n,19),np.float32),
             packed_maps=np.full((n,3456),255,np.uint8),timestamps=np.arange(n)/20.,
             expert_mask=np.arange(n)>=2,policy_actions=-expert,expert_actions=expert)
    row=dict(path=p,signature=signature(p),n=n,takeover_step=2,improved_correction=True)
    actual=load_episode(row,map_size=96)
    assert actual['state'].shape==(4,19) and actual['maps'].shape==(4,3,96,96)
    np.testing.assert_array_equal(actual['actions'],expert)
    assert actual['maps'].min()==1
    with pytest.raises(ValueError,match='Malformed'):
        load_episode(dict(row,takeover_step=1),map_size=96)


def test_unsealed_corpus_is_rejected(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps(dict(contract=corpus.CONTRACT,status='complete',
                parent_sha256='p',vocabulary_sha256='v',bridge_sha256='b',episodes=[])))
    with pytest.raises(ValueError,match='corpus contract'):
        corpus.records(tmp_path,parent_sha256='p',vocabulary_sha256='v',bridge_sha256='b',forbidden_seeds=[])


def test_reserved_or_duplicate_route_is_rejected_before_loading_arrays(tmp_path):
    seed=corpus.SEED_BASE
    row=dict(route_id=f'onpolicy-{seed}',seed=seed,n=5,takeover_step=1,split='train')
    (tmp_path/'manifest.json').write_text(json.dumps(dict(contract=corpus.CONTRACT,status='complete',
               parent_sha256='p',vocabulary_sha256='v',bridge_sha256='b',coverage=dict(training_family_count=20),
               episodes=[row]*20)))
    with pytest.raises(ValueError,match='route'):
        corpus.records(tmp_path,parent_sha256='p',vocabulary_sha256='v',bridge_sha256='b',forbidden_seeds=[seed])
