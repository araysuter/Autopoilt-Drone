"""Map96 ingress tests use synthetic arrays, never claim simulator qualification."""

import numpy as np
import pytest
import torch

from drone_nav import slam96_data as data
from drone_nav.slam96_model import SlamVelocityPolicy
from drone_nav.slam_training import run_episode
from tests.test_slam_model import TinyBackbone


def episode(n=3):
    frames = np.zeros((n,224,224,3),np.uint8)
    state = np.zeros((n,13),np.float32)
    maps = np.zeros((n,3,96,96),np.uint8)
    actions = np.zeros((n,3),np.float32)
    for i in range(n):
        frames[i].fill(20+i)
        state[i,0] = i/10
        maps[i,1,48,48+i] = 1
        maps[i,2,48,48] = 1
        actions[i,0] = (i+1)/10
    return dict(frames=frames,state=state,maps=maps,actions=actions,
                timestamps=np.arange(n,dtype=np.float64)/20,
                next_timestamps=(np.arange(n,dtype=np.float64)+1)/20,
                terminal=np.arange(n)==n-1, teacher_valid=np.ones(n,np.bool_))


def test_exact_raw_camera_map_local_state_target_pairing(tmp_path):
    path = tmp_path/'arrays.npz'
    raw = episode()
    np.savez(path, **raw)
    loaded = data.load_episode(path)
    assert set(loaded) == {'images','state','maps','actions'}
    assert loaded['images'].dtype == torch.uint8
    assert loaded['maps'].dtype == torch.float32
    for out,key in [('images','frames'),('maps','maps'),('state','state'),('actions','actions')]:
        np.testing.assert_array_equal(loaded[out].numpy(),raw[key])
    assert loaded['maps'].shape == (3,3,96,96)


@pytest.mark.parametrize('hidden', ['previous_actions','previous_action','global_state',
    'global_position','obstacles','expert_features','future_maps'])
def test_rejects_hidden_and_unregistered_inputs(tmp_path, hidden):
    path = tmp_path/'arrays.npz'
    np.savez(path, **episode(), **{hidden:np.zeros(3)})
    with pytest.raises(ValueError):
        data.load_episode(path)


@pytest.mark.parametrize('mutation', ['legacy32','floatmaps','shape','fraction','conflict',
    'nanstate','outofrange','stamps','following','shifted','rgbfloat','empty',
    'nonterminal','earlyterminal','invalidteacher'])
def test_rejects_invalid_or_noncausal_arrays(tmp_path, mutation):
    path = tmp_path/'arrays.npz'
    raw = episode()
    if mutation == 'legacy32': raw['maps'] = raw['maps'][:,:,:32,:32]
    elif mutation == 'floatmaps': raw['maps'] = raw['maps'].astype(np.float32)
    elif mutation == 'shape': raw['state'] = raw['state'][:,:12]
    elif mutation == 'fraction': raw['maps'][0,0,0,0] = 2
    elif mutation == 'conflict': raw['maps'][0,0,48,48] = 1
    elif mutation == 'nanstate': raw['state'][0,0] = np.nan
    elif mutation == 'outofrange': raw['actions'][0,0] = 1.1
    elif mutation == 'stamps': raw['timestamps'][1] += .001
    elif mutation == 'following': raw['next_timestamps'][1] += .001
    elif mutation == 'shifted':
        raw['timestamps'] += .05
        raw['next_timestamps'] += .05
    elif mutation == 'rgbfloat': raw['frames'] = raw['frames'].astype(np.float32)
    elif mutation == 'empty': raw = episode(0)
    elif mutation == 'nonterminal': raw['terminal'][-1] = False
    elif mutation == 'earlyterminal': raw['terminal'][0] = True
    elif mutation == 'invalidteacher': raw['teacher_valid'][0] = False
    np.savez(path, **raw)
    with pytest.raises(ValueError):
        data.load_episode(path)


def test_loaded_batch_runs_real_forward_backward_and_tbppt(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(102)
    path = tmp_path/'arrays.npz'
    np.savez(path, **episode(4))
    loaded = data.load_episode(path)
    model = SlamVelocityPolicy(backbone=TinyBackbone()).train()
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)
    before = {name:p.detach().clone() for name,p in model.named_parameters()}
    squared,frames,updates = run_episode(model,optimizer,loaded,training=True,
        map_mode='visible',device='cpu',chunk_size=2)
    assert frames == 4 and updates == 2 and np.isfinite(squared).all()
    changed = [name for name,p in model.named_parameters() if not torch.equal(before[name],p)]
    for prefix in ('backbone.','visual.','telemetry.','map_encoder.','memory.','control.'):
        assert any(name.startswith(prefix) for name in changed), prefix
    # A serialized uint8 map must affect the learned-policy interface.
    model.eval()
    with torch.no_grad():
        full,_ = model.sequence(loaded['images'][None],loaded['state'][None],loaded['maps'][None])
        zero,_ = model.sequence(loaded['images'][None],loaded['state'][None],torch.zeros_like(loaded['maps'][None]))
    assert not torch.equal(full,zero)


def test_manifest_ingress_pins_sources_and_guards_grouped_split_overlap(tmp_path,monkeypatch):
    from drone_nav import slam96_collection as collection
    root = tmp_path/'train'
    root.mkdir()
    rows=[]
    for i in range(2):
        directory=f'paired-{i}'
        (root/directory).mkdir()
        np.savez(root/directory/'arrays.npz',**episode())
        rows.append(dict(directory=directory,n=3,seed=1740000,
                         files={'arrays.npz':{'sha256':str(i)*64}}))
    calls=[]
    def validate(path,**kwargs):
        calls.append((path,kwargs))
        return dict(contract=collection.MODEL_CONTRACT,episodes=rows)
    monkeypatch.setattr(collection,'validate_manifest',validate)
    monkeypatch.setattr(collection,'source_identity',lambda:{'sensor.py':'a'*64})
    seen=set()
    records=data.manifest_records(root,'train',seen)
    assert len(records)==2 and seen=={1740000}
    assert calls[0][1] == dict(split='train',expected_source_hashes={'sensor.py':'a'*64})
    assert records[0]['path']==(root/'paired-0'/'arrays.npz').resolve()
    assert records[0]['frames']==3
    with pytest.raises(ValueError,match='overlap'):
        data.manifest_records(root,'validation',seen)
    with pytest.raises(ValueError,match='development'):
        data.manifest_records(root,'development',set())
    rows[1]['n']=4
    untouched=set()
    with pytest.raises(ValueError,match='count'):
        data.manifest_records(root,'train',untouched)
    assert not untouched
