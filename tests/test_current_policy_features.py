"""New current-actor provenance without changing original feature identities."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest

from drone_nav import current_policy_features as current
from drone_nav import appearance_features as old
from drone_nav.material_profile import material_assignment,PROFILE_VERSION,profile_metadata
from drone_nav.planner_sim import planner_settings
from drone_nav.recovery_features import sha256,_canonical,RecoverySequenceDataset
from test_recovery_features import raw_source,encode,ENCODER
from test_appearance_features import material_source,build as build_old


def current_source(root,*,split='train',seed=850000,appearance_seed=4100000):
    source,parent,quality=raw_source(root,split=split,lengths=(5,),base_seed=seed)
    value=json.loads(source.read_text());actor=root.parent/'current-actor.pt'
    if not actor.exists():actor.write_bytes(b'unit-test-current-policy-actor')
    hashes={name:sha256(Path(current.__file__).parent/name) for name in (
        'material_profile.py','material_env.py','current_policy_collection.py')}
    value.update(material_dataset_contract=current.CURRENT_DATASET_CONTRACT,material_profile_version=PROFILE_VERSION,
        material_source_hashes=hashes,behavior_checkpoint_sha256=sha256(actor),parent_checkpoint_sha256=sha256(actor),
        encoder_parent_checkpoint_sha256=current.ENCODER_PARENT_SHA,production_eligible=False)
    value['collection'].update(version='planner-current-policy-material-dagger-collection-v1',
        material_dataset_contract=current.CURRENT_DATASET_CONTRACT,material_profile_version=PROFILE_VERSION,
        material_profile=profile_metadata(),material_source_hashes=hashes,parent_checkpoint=str(actor),
        parent_checkpoint_sha256=sha256(actor),behavior_checkpoint_sha256=sha256(actor),
        encoder_parent_checkpoint_sha256=current.ENCODER_PARENT_SHA,actor_validation={'test_only':True},
        actor_settings={'device':'test','test_only':True},
        environment_metadata={**planner_settings('diverse20-v1'),'appearance_version':PROFILE_VERSION})
    episode=value['episodes'][0];assignment=material_assignment(appearance_seed)
    episode.update(appearance_seed=appearance_seed,material_assignment=assignment,materials_sha256=_canonical(assignment),
        material_profile_version=PROFILE_VERSION,material_source_hashes=hashes)
    episode['flight_plan_item']={key:episode[key] for key in ('appearance_seed','materials_sha256','material_profile_version')}
    source.write_text(json.dumps(value));return source,parent,quality


def build_current(source,parent,quality,output,encoder=encode):
    def load(path,**kwargs):return json.loads(Path(path).read_text())
    specs={key:(None,()) for key in json.loads(source.read_text())['episodes'][0]['hashes']}
    with patch.object(current,'_load_current',side_effect=load),patch('drone_nav.dagger_data.validate_dagger_manifest',side_effect=load),\
         patch.dict('drone_nav.dagger_data.ARRAY_SPECS',specs,clear=True):
        return current.build_current_policy_feature_cache(source,output,encoder,parent_checkpoint=parent,
            expected_parent_sha256=sha256(parent),encoder_sha256=ENCODER,teacher_quality_report=quality,
            expected_source_manifest_sha256=sha256(source),teacher_quality_report_sha256=sha256(quality),device='test',_test_mode=True)


def validate_current(path):
    with patch.object(current,'_load_current',side_effect=lambda p,**kw:json.loads(Path(p).read_text())):
        return current.validate_current_policy_feature_cache(path)


def test_actual_current_rgb_encoded_with_separate_actor_and_encoder_and_native_actions(tmp_path):
    source,parent,quality=current_source(tmp_path/'raw');calls=[]
    def observed(frames):calls.append(frames.copy());return encode(frames)
    path=build_current(source,parent,quality,tmp_path/'cache',observed);sidecar=validate_current(path)
    raw=json.loads(source.read_text());base_path=Path(sidecar['base_cache_ref']['path']);base=json.loads(base_path.read_text())
    np.testing.assert_array_equal(calls[0],np.load(source.parent/raw['episodes'][0]['frames']))
    assert sidecar['behavior_checkpoint_sha256']==raw['behavior_checkpoint_sha256']!=sidecar['parent_checkpoint_sha256']
    assert sidecar['encoder_sha256']==ENCODER and sidecar['material_provenance']['declared_encoder_parent_checkpoint_sha256']==current.ENCODER_PARENT_SHA
    features=np.load(base_path.parent/base['episodes'][0]['features'])
    np.testing.assert_array_equal(features,encode(calls[0]))
    actions=np.load(base_path.parent/base['episodes'][0]['actions'])
    assert np.all(actions[0]==0) and actions[1,-1]==1 and actions[1,0]==0
    parity=json.loads(Path(sidecar['parity_report_ref']['path']).read_text())
    assert parity['accepted'] and parity['current_policy_feature_implementation_sha256']==current.implementation_sha256()


def test_current_contract_not_silently_accepted_as_old_sidecar_or_old_producer(tmp_path):
    source,parent,quality=current_source(tmp_path/'raw');path=build_current(source,parent,quality,tmp_path/'cache')
    with pytest.raises(ValueError):old.validate_material_feature_cache(path)
    header=json.loads(path.read_text());header['schema_version']=old.SCHEMA
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError):validate_current(path)


def test_mixed_old_and_current_views_are_ordered_profile_compatible_and_episodebalanced(tmp_path):
    old_raw,parent,quality=material_source(tmp_path/'old',seed=840000,appearance_seed=2100000)
    old_path=build_old(old_raw,parent,quality,tmp_path/'old-cache')
    raw,parent,quality=current_source(tmp_path/'new');new_path=build_current(raw,parent,quality,tmp_path/'new-cache')
    val_raw,parent,quality=current_source(tmp_path/'val',split='validation',seed=950000,appearance_seed=5100000)
    val_path=build_current(val_raw,parent,quality,tmp_path/'val-cache')
    with patch.object(current,'_load_current',side_effect=lambda p,**kw:json.loads(Path(p).read_text())),\
         patch.object(old,'_load_material_manifest',side_effect=lambda p,**kw:json.loads(Path(p).read_text())):
        train,val,report=current.validate_appearance_cache_splits([old_path,new_path],[val_path])
    assert train[0]['appearance_compatibility']['sidecar_ref']['path']==str(old_path)
    assert train[1]['appearance_compatibility']['sidecar_ref']['path']==str(new_path)
    assert train[1]['appearance_compatibility']['current_policy_adapter']['actor_validation_sha256']==_canonical({'test_only':True})
    assert report['current_policy_adapter_source_sha256']==current.implementation_sha256()
    assert [m['source_environment_metadata'] for m in train+val]==[planner_settings('diverse20-v1')]*3
    dataset=RecoverySequenceDataset([m['resolved_cache_ref']['path'] for m in train])
    order=dataset.epoch_order(17,num_samples=100)
    np.testing.assert_array_equal(np.bincount(dataset.endpoints[order,0]),[50,50])


def test_wrong_actor_parent_palette_and_cached_live_mismatch_fail(tmp_path):
    source,parent,quality=current_source(tmp_path/'raw');value=json.loads(source.read_text())
    value['behavior_checkpoint_sha256']='0'*64;source.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='manifest/config|actor identity'):
        build_current(source,parent,quality,tmp_path/'actor-bad')
    source,parent,quality=current_source(tmp_path/'raw2',seed=850001,appearance_seed=4100001)
    def wrong_live(frames):return encode(frames)+(np.float32(1) if len(frames)==1 else np.float32(0))
    with pytest.raises(ValueError,match='cached/live parity'):
        build_current(source,parent,quality,tmp_path/'parity-bad',wrong_live)
    assert not (tmp_path/'parity-bad/current-policy-cache.json').exists()


def test_current_sidecar_actor_and_profile_proof_tampering_rejected(tmp_path):
    source,parent,quality=current_source(tmp_path/'raw');path=build_current(source,parent,quality,tmp_path/'cache')
    original=json.loads(path.read_text())
    for field in ('parent_checkpoint_sha256','behavior_checkpoint_sha256','current_policy_implementation_sha256'):
        changed=deepcopy(original);changed[field]='0'*64;path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):validate_current(path)
    path.write_text(json.dumps(original));actor=Path(json.loads(source.read_text())['collection']['parent_checkpoint'])
    actor.write_bytes(b'mutatedactor')
    with pytest.raises(ValueError,match='SHA256'):validate_current(path)


def test_unmocked_current_producer_to_cache_keeps_full_history_and_distinct_parent(tmp_path):
    from test_current_policy_collection import collect_tiny_current
    from drone_nav.current_policy_collection import validate_current_policy_manifest
    raw_path=collect_tiny_current(tmp_path)
    raw=validate_current_policy_manifest(raw_path)
    assert len(raw['episodes'])==40 and raw['n']==120 and raw['production_eligible'] is False
    parent=tmp_path/'original-encoder.pt';parent.write_bytes(b'unit-test-original-encoder-parent')
    quality=tmp_path/'quality-current.json'
    quality.write_text(json.dumps({'schema_version':'recovery-teacher-quality-v1','status':'complete',
        'teacher_contract':raw['teacher_contract'],'teacher_source_sha256':raw['source_hashes']['recovery_teacher.py'],
        'gate':{'accepted':True}}))
    path=current.build_current_policy_feature_cache(raw_path,tmp_path/'current-features',encode,parent_checkpoint=parent,
        expected_parent_sha256=sha256(parent),encoder_sha256=ENCODER,teacher_quality_report=quality,
        expected_source_manifest_sha256=sha256(raw_path),teacher_quality_report_sha256=sha256(quality),device='test',_test_mode=True)
    sidecar=current.validate_current_policy_feature_cache(path)
    assert sidecar['material_provenance']['behavior_actor_ref']['sha256']==raw['behavior_checkpoint_sha256']
    assert sidecar['material_provenance']['declared_encoder_parent_checkpoint_sha256']==current.ENCODER_PARENT_SHA
    assert sidecar['parent_checkpoint_sha256']==sha256(parent)!=raw['behavior_checkpoint_sha256']
    base_path=Path(sidecar['base_cache_ref']['path']);base=json.loads(base_path.read_text())
    assert base['n']==120 and len(base['episodes'])==40
    for source,cached in zip(raw['episodes'],base['episodes']):
        pixels=np.load(raw_path.parent/source['frames'])[:source['n']]
        np.testing.assert_array_equal(np.load(base_path.parent/cached['features']),encode(pixels))
        np.testing.assert_array_equal(np.load(base_path.parent/cached['mask']),np.load(raw_path.parent/source['endpoint_masks'])[:source['n']])
    view=current.validated_current_policy_manifest(path)
    assert view['source_environment_metadata']==planner_settings('diverse20-v1')
    assert view['appearance_compatibility']['sidecar_ref']['path']==str(path)
