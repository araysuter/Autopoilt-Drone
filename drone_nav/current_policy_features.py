"""Explicit NEW current-policy sidecars over unchanged RGB/encoder cache code.

Behavior actor epoch6/0de209 and frozen feature encoder parent4c007 are distinct
provenance. Existing material/cache validators and headers remain unchanged.
Mixed canonical views normalize only the already audited appearance_version.
"""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import json

from . import appearance_features as legacy
from .recovery_features import (build_recovery_feature_cache,validate_recovery_cache,sha256,
    _canonical,_json,_source_ref,_read_ref,_paths)

CURRENT_SCHEMA='planner-current-policy-material-feature-cache-v1'
ADAPTER_CONTRACT='current-policy-material-appearance-compatibility-v1'
CURRENT_DATASET_CONTRACT='planner-current-policy-material-dagger-dataset-v1'
BEHAVIOR_SHA='0de2099d27903cac40b4b94d9b2ddf6043c4e2672ae34395da4ad36e633cd382'
ENCODER_PARENT_SHA='4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd'
HISTORY='native128observations;causalprevious_executed_interval_mean4_last4_available1;reset_each_flight'


def implementation_sha256():
    root=Path(__file__).parent
    return _canonical({'current_policy_features.py':sha256(root/'current_policy_features.py'),
        'scripts/cache-current-policy-features.py':sha256(root.parent/'scripts/cache-current-policy-features.py'),
        'unchanged_appearance_implementation_sha256':legacy.implementation_sha256()})


def _load_current(path,*,check_hashes=True,require_complete=True):
    from .current_policy_collection import validate_current_policy_manifest
    return validate_current_policy_manifest(path,check_hashes=check_hashes,require_complete=require_complete)


def _current_provenance(source):
    from .current_policy_collection import validate_actor_proof
    version,profile,assignment=legacy._profile()
    config=source['collection']
    if (source.get('material_dataset_contract')!=CURRENT_DATASET_CONTRACT
        or config.get('version')!='planner-current-policy-material-dagger-collection-v1'
        or source.get('material_profile_version')!=version or config.get('material_profile')!=profile):
        raise ValueError('current-policy material contract/profile differs')
    for key in ('material_dataset_contract','material_profile_version','material_source_hashes',
                'behavior_checkpoint_sha256','encoder_parent_checkpoint_sha256'):
        if source.get(key)!=config.get(key):raise ValueError('current-policy manifest/config provenance differs')
    actor=source['behavior_checkpoint_sha256'];parent=source['encoder_parent_checkpoint_sha256']
    if actor!=source['parent_checkpoint_sha256'] or actor!=config['parent_checkpoint_sha256']:
        raise ValueError('behavior actor identity differs from raw collector parent')
    actor_ref=_source_ref(config['parent_checkpoint'],actor)
    proof=config['actor_validation'];production=source.get('production_eligible') is True
    if production:
        validate_actor_proof(proof)
        if actor!=BEHAVIOR_SHA or parent!=ENCODER_PARENT_SHA or proof.get('history_semantics')!=HISTORY:
            raise ValueError('current-policy actor/encoder/history identities differ')
        if (config['actor_settings'].get('model_contract')!=proof['model_contract']
            or config['actor_settings'].get('device')!='mps' or config['actor_settings'].get('mps_fallback') is not False):
            raise ValueError('current-policy behavior is not the strict native MPS actor')
    elif proof.get('test_only') is not True:
        raise ValueError('nonproduction current-policy artifacts require explicit test evidence')
    hashes=source['material_source_hashes']
    if set(hashes)!={'material_profile.py','material_env.py','current_policy_collection.py'}:
        raise ValueError('current-policy material source set differs')
    for name,digest in hashes.items():
        if sha256(Path(__file__).parent/name)!=digest:raise ValueError('current-policy producer source SHA256 differs')
    canonical,differences=legacy._canonical_environment(config['environment_metadata'],version)
    episodes=[];seen=set()
    for episode in source['episodes']:
        seed=episode['appearance_seed'];materials=episode['material_assignment']
        if type(seed) is not int or seed in seen or seed<0:raise ValueError('distinct appearance seeds required')
        seen.add(seed)
        if (materials!=assignment(seed) or _canonical(materials)!=episode['materials_sha256']
            or episode['material_profile_version']!=version or episode['material_source_hashes']!=hashes):
            raise ValueError('current-policy RGB palette/profile provenance differs')
        if any(episode['flight_plan_item'].get(k)!=episode[k] for k in ('appearance_seed','materials_sha256','material_profile_version')):
            raise ValueError('current-policy appearance differs from immutable plan')
        episodes.append({key:episode[key] for key in ('episode_id','scene_id','scene_group_id','seed','n','appearance_seed','materials_sha256')}|
                        {'rgb_array_sha256':episode['hashes']['frames']})
    return {'material_dataset_contract':CURRENT_DATASET_CONTRACT,'material_profile_version':version,
        'material_profile':profile,'material_profile_sha256':_canonical(profile),'material_source_hashes':hashes,
        'base_source_hashes':source['source_hashes'],'actual_environment_metadata':config['environment_metadata'],
        'canonical_environment_metadata':canonical,'allowed_metadata_differences':differences,'episodes':episodes,
        'behavior_actor_ref':actor_ref,'behavior_actor_settings':config['actor_settings'],
        'actor_validation':proof,'actor_validation_sha256':_canonical(proof),
        'declared_encoder_parent_checkpoint_sha256':parent,'production_eligible':production}


def build_current_policy_feature_cache(source_manifest,output_dir,encode_frames,*,parent_checkpoint,
        expected_parent_sha256,encoder_sha256,teacher_quality_report,expected_source_manifest_sha256,
        teacher_quality_report_sha256,batch_size=128,max_seconds=300.,device='mps',_test_mode=False,progress_callback=None):
    raw_ref=_source_ref(source_manifest,expected_source_manifest_sha256);raw_path=Path(raw_ref['path'])
    source=_load_current(raw_path,check_hashes=False);provenance=_current_provenance(source)
    if not _test_mode and (not provenance['production_eligible'] or expected_parent_sha256!=ENCODER_PARENT_SHA):
        raise ValueError('production current-policy caching requires actual RGB and original4c frozen encoder')
    if provenance['production_eligible'] and expected_parent_sha256!=source['encoder_parent_checkpoint_sha256']:
        raise ValueError('behavior actor cannot be substituted for frozen encoder parent')
    base_path=build_recovery_feature_cache(raw_path,output_dir,encode_frames,parent_checkpoint=parent_checkpoint,
        expected_parent_sha256=expected_parent_sha256,encoder_sha256=encoder_sha256,teacher_quality_report=teacher_quality_report,
        expected_source_manifest_sha256=expected_source_manifest_sha256,teacher_quality_report_sha256=teacher_quality_report_sha256,
        batch_size=batch_size,max_seconds=max_seconds,device=device,_test_mode=_test_mode,progress_callback=progress_callback)
    base=validate_recovery_cache(base_path,require_complete=False);parity_ref=None
    if base['status']=='complete':
        parity=legacy._feature_parity(base_path,base,raw_path,source,encode_frames)
        parity.update(current_policy_feature_implementation_sha256=implementation_sha256(),
                      behavior_checkpoint_sha256=source['behavior_checkpoint_sha256'])
        parity_path=base_path.parent/'current-policy-feature-parity.json';_json(parity_path,parity)
        if not parity['accepted']:raise ValueError('actual current-policy RGB cached/live parity failed')
        parity_ref=_source_ref(parity_path)
    sidecar=base_path.parent/'current-policy-cache.json'
    value={'schema_version':CURRENT_SCHEMA,'compatibility_contract':ADAPTER_CONTRACT,'status':base['status'],
        'base_cache_ref':_source_ref(base_path),'raw_source_ref':raw_ref,'current_policy_implementation_sha256':implementation_sha256(),
        'unchanged_appearance_implementation_sha256':legacy.implementation_sha256(),
        'base_cache_implementation_sha256':base['cache_implementation_sha256'],'material_provenance':provenance,
        'parity_report_ref':parity_ref,**{key:base[key] for key in ('parent_checkpoint_sha256','encoder_sha256','teacher_contract',
             'teacher_source_sha256','teacher_quality_report_sha256','behavior_checkpoint_sha256')}}
    _json(sidecar,value);validate_current_policy_feature_cache(sidecar,require_complete=base['status']=='complete')
    return sidecar


def validate_current_policy_feature_cache(path,*,check_hashes=True,require_complete=True):
    path=Path(path).resolve();sidecar=json.loads(path.read_text())
    if (sidecar.get('schema_version')!=CURRENT_SCHEMA or sidecar.get('compatibility_contract')!=ADAPTER_CONTRACT
        or sidecar.get('current_policy_implementation_sha256')!=implementation_sha256()
        or sidecar.get('unchanged_appearance_implementation_sha256')!=legacy.implementation_sha256()):
        raise ValueError('current-policy sidecar adapter/source differs')
    base_path,_=_read_ref(sidecar['base_cache_ref']);base=validate_recovery_cache(base_path,check_hashes=check_hashes,require_complete=require_complete)
    raw_path,_=_read_ref(sidecar['raw_source_ref']);source=_load_current(raw_path,check_hashes=check_hashes)
    provenance=_current_provenance(source)
    if (base['source_name']!='dagger' or base['source_ref']!=sidecar['raw_source_ref']
        or sidecar['status']!=base['status'] or sidecar['material_provenance']!=provenance
        or base['source_environment_metadata']!=provenance['actual_environment_metadata']
        or sidecar['base_cache_implementation_sha256']!=base['cache_implementation_sha256']):
        raise ValueError('current-policy cache/raw RGB/provenance differs')
    for key in ('parent_checkpoint_sha256','encoder_sha256','teacher_contract','teacher_source_sha256','teacher_quality_report_sha256','behavior_checkpoint_sha256'):
        if sidecar[key]!=base[key]:raise ValueError(f'current-policy {key} differs')
    if sidecar['behavior_checkpoint_sha256']!=source['behavior_checkpoint_sha256']:
        raise ValueError('current-policy cached behavior checkpoint differs')
    if provenance['production_eligible'] and sidecar['parent_checkpoint_sha256']!=source['encoder_parent_checkpoint_sha256']:
        raise ValueError('current-policy encoder provenance was relabeled as the behavior actor')
    if base['status']=='complete':
        _,parity=_read_ref(sidecar['parity_report_ref'])
        if (parity.get('schema_version')!=legacy.PARITY_SCHEMA or parity.get('accepted') is not True
            or parity.get('base_cache_ref')!=sidecar['base_cache_ref'] or parity.get('raw_source_ref')!=sidecar['raw_source_ref']
            or parity.get('encoder_sha256')!=base['encoder_sha256'] or not parity.get('samples')
            or parity.get('appearance_cache_implementation_sha256')!=legacy.implementation_sha256()
            or parity.get('current_policy_feature_implementation_sha256')!=implementation_sha256()
            or parity.get('behavior_checkpoint_sha256')!=source['behavior_checkpoint_sha256']
            or any(sample.get('matches') is not True for sample in parity['samples'])):
            raise ValueError('current-policy cache lacks accepted actual-RGB/live feature parity')
    return sidecar


def validated_current_policy_manifest(path,*,check_hashes=True):
    sidecar=validate_current_policy_feature_cache(path,check_hashes=check_hashes)
    base_path=Path(sidecar['base_cache_ref']['path']);view=deepcopy(validate_recovery_cache(base_path,check_hashes=check_hashes))
    provenance=sidecar['material_provenance'];actual=view['source_environment_metadata'];canonical=provenance['canonical_environment_metadata']
    proof={'contract':legacy.COMPATIBILITY,'sidecar_ref':_source_ref(path),
        'allowed_metadata_differences':provenance['allowed_metadata_differences'],
        'material_profile_sha256':provenance['material_profile_sha256'],'parity_report_ref':sidecar['parity_report_ref'],
        'current_policy_adapter':{'contract':ADAPTER_CONTRACT,'source_sha256':implementation_sha256(),
            'unchanged_appearance_implementation_sha256':legacy.implementation_sha256(),
            'material_source_hashes':provenance['material_source_hashes'],'behavior_actor_ref':provenance['behavior_actor_ref'],
            'actor_validation_sha256':provenance['actor_validation_sha256'],
            'declared_encoder_parent_checkpoint_sha256':provenance['declared_encoder_parent_checkpoint_sha256']}}
    view.update(actual_source_environment_metadata=actual,actual_source_contract_hash=view['source_contract_hash'],
        source_environment_metadata=canonical,source_contract_hash=_canonical(canonical),appearance_compatibility=proof,
        resolved_cache_ref=_source_ref(base_path))
    return view


def validate_appearance_cache_splits(train_paths,val_paths,*,check_hashes=True):
    """Explicit schema dispatch; old files are validated by their unchanged code."""
    pairs=[];current_refs=[]
    for paths in (train_paths,val_paths):
        views=[]
        for path in _paths(paths):
            header=json.loads(path.read_text())
            if header.get('schema_version')==CURRENT_SCHEMA:
                views.append(validated_current_policy_manifest(path,check_hashes=check_hashes));current_refs.append(_source_ref(path))
            else:
                views.append(legacy.validated_appearance_manifest(path,check_hashes=check_hashes))
        pairs.append(views)
    if not all(pairs):raise ValueError('both training and validation caches are required')
    values=pairs[0]+pairs[1]
    for key in ('parent_checkpoint_sha256','encoder_sha256','source_contract_hash','source_environment_metadata'):
        if any(view.get(key)!=values[0].get(key) for view in values):raise ValueError(f'current-policy compatible {key} differs')
    for split,views in zip(('train','validation'),pairs):
        if any(view['split']!=split for view in views):raise ValueError('current-policy split differs')
    for key in ('seed','scene_group_id'):
        groups=[{episode[key] for view in views for episode in view['episodes']} for views in pairs]
        if groups[0]&groups[1]:raise ValueError('current-policy geometry group crosses train/validation')
    anchors={e['seed'] for v in values if v['source_name']=='anchor' for e in v['episodes']}
    if any(e['seed'] in anchors for v in values if v['source_name']=='dagger' for e in v['episodes']):
        raise ValueError('current-policy DAgger geometry overlaps original anchors')
    daggers=[v for v in values if v['source_name']=='dagger']
    for key in ('teacher_quality_report_sha256','teacher_contract','teacher_source_sha256'):
        if daggers and any(v[key]!=daggers[0][key] for v in daggers):raise ValueError(f'current-policy teacher {key} differs')
    appearance_sets=[]
    for views in pairs:
        seeds=set()
        for view in views:
            ref=view['appearance_compatibility']['sidecar_ref']
            if ref:
                _,header=_read_ref(ref);seeds.update(e['appearance_seed'] for e in header['material_provenance']['episodes'])
        appearance_sets.append(seeds)
    if appearance_sets[0]&appearance_sets[1]:raise ValueError('current-policy appearance seed crosses splits')
    report={'contract':legacy.COMPATIBILITY,'current_policy_adapter_contract':ADAPTER_CONTRACT,
        'current_policy_adapter_source_sha256':implementation_sha256(),
        'unchanged_appearance_implementation_sha256':legacy.implementation_sha256(),'current_policy_sidecar_refs':current_refs,
        'canonical_environment_metadata':values[0]['source_environment_metadata'],'canonical_contract_hash':values[0]['source_contract_hash'],
        'cache_comparisons':[{'cache_ref':v['resolved_cache_ref'],'actual_environment_metadata':v['actual_source_environment_metadata'],
            'actual_contract_hash':v['actual_source_contract_hash'],'proof':v['appearance_compatibility']} for v in values]}
    return pairs[0],pairs[1],report
