"""Full-student optimizer/objective and exact new-contract resume acceptance."""
from copy import deepcopy
import random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from torch import nn
from drone_nav import full_finetune_training as training
from drone_nav.full_finetune_model import CHECKPOINT_SCHEMA, MODEL_CONTRACT
from drone_nav.finetune_data import RawRGBSequenceDataset
from test_full_finetune_model import make_model, FakeParent
from test_finetune_data import recipe


@pytest.fixture(autouse=True)
def deterministic_threads():
    old = torch.get_num_threads(); torch.set_num_threads(1)
    torch.manual_seed(17); random.seed(17); np.random.seed(17)
    yield
    torch.set_num_threads(old)


def raw_batch(batch=1):
    images = torch.randint(0, 256, (batch, 128, 224, 224, 3), dtype=torch.uint8)
    states = torch.randn(batch, 128, 13) * .1
    actions = torch.zeros(batch, 128, 9); actions[:, 1:, -1] = 1
    return images, states, actions, torch.full((batch,), 128, dtype=torch.long), torch.full((batch, 3, 3), .15)


def test_optimizer_covers_every_student_once_including_all_backbone_and_bn_affine():
    student, _, _ = make_model(); groups, metadata = training.parameter_groups(student)
    named = dict(student.named_parameters())
    assert {id(p) for group in groups for p in group['params']} == {id(p) for p in named.values()}
    assert sum(len(group['params']) for group in groups) == len(named)
    assert groups[0]['lr'] == 1e-5 and groups[1]['lr'] == 1e-4
    assert all(n.startswith('parent.backbone.') for n in metadata[0]['parameters'])
    bn_parameters = {id(p) for module in student.modules() if isinstance(module, nn.BatchNorm2d) for p in module.parameters()}
    assert bn_parameters <= {id(p) for p in groups[0]['params']}
    assert sum(row['parameter_count'] for row in metadata) == sum(p.numel() for p in named.values())
    next(student.parameters()).requires_grad_(False)
    with pytest.raises(ValueError, match='every student'): training.parameter_groups(student)


def test_external_teacher_target_is_immutable_and_never_student_mutable_head():
    student, _, _ = make_model(); batch = raw_batch(batch=3)
    targets = batch[-1].clone(); targets[:2] = float('nan')
    batch = (*batch[:-1], targets)
    teacher = torch.full((3, 3, 3), -.3, requires_grad=True)
    student.eval()
    prediction = student(*batch[:4])
    loss, diagnostics = training.objective(student, batch, ['anchor','retention','dagger'], teacher)
    expected = torch.stack(((prediction[0] + .3).square().mean(),
                            (prediction[1] + .3).square().mean(),
                            (prediction[2] - .15).square().mean()))
    torch.testing.assert_close(diagnostics[:, 1], expected)
    loss.backward()
    assert teacher.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in student.parent.head.parameters())
    assert torch.isfinite(loss)


def test_cached_features_are_teacher_only_and_teacher_stays_frozen():
    teacher = FakeParent(); teacher.requires_grad_(False); teacher.eval()
    before = training.fingerprint(teacher.state_dict().items())
    features, states = torch.randn(2,3840), torch.randn(2,13)
    prediction = training.frozen_teacher_prediction(teacher, features, states)
    assert prediction.shape == (2,3,3) and not prediction.requires_grad
    assert training.fingerprint(teacher.state_dict().items()) == before
    teacher.train()
    with pytest.raises(ValueError, match='separate, frozen'): training.frozen_teacher_prediction(teacher, features, states)


def test_real_raw_loader_context128_updates_encoder_head_and_memory_without_bn_drift(tmp_path):
    original = recipe(tmp_path/'raw', n=131)
    wrapped = RawRGBSequenceDataset(original)
    ids = [len(wrapped)-1]
    arrays = wrapped.batch(ids)
    assert arrays[3].tolist() == [128]
    assert arrays[0].shape == (1,128,224,224,3) and arrays[0].dtype == np.uint8
    # The feature payload is deliberately 999: it is unrelated to real RGB.
    features, _ = wrapped.endpoint_features(ids)
    assert np.all(features == 999)
    batch = tuple(torch.from_numpy(v) for v in arrays)
    student, _, _ = make_model(); student.train()
    before = training.component_fingerprints(student)
    buffers = training.fingerprint(student.named_buffers())
    groups, _ = training.parameter_groups(student)
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    assert not optimizer.state
    loss, _ = training.objective(student, batch, ['dagger'], torch.zeros(1,3,3))
    loss.backward(); gradients = training.gradient_evidence(student); optimizer.step()
    after = training.component_fingerprints(student)
    assert all(after[key] != before[key] for key in before)
    for key in ('encoder','endpoint_head','projection','memory','residual','bn_affine'):
        assert gradients[key]['finite'] and gradients[key]['nonzero_parameters'] > 0
    assert gradients['encoder_edge_parameters'][0]['gradient_norm'] > 0
    assert gradients['encoder_edge_parameters'][-1]['gradient_norm'] > 0
    assert training.fingerprint(student.named_buffers()) == buffers
    wrapped.close()


def checkpoint(student, optimizer):
    return {'schema':CHECKPOINT_SCHEMA,'checkpoint_type':training.CHECKPOINT_TYPE,'resumable':True,
        'model_contract':MODEL_CONTRACT,'model_metadata':student.parameter_metadata(),
        'model':deepcopy(student.state_dict()),'optimizer':deepcopy(optimizer.state_dict()),
        'identity':{'schema':training.TRAINER_SCHEMA}, 'epoch':0,'batch_offset':1,'optimizer_updates':1,
        'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_torch':torch.get_rng_state(),
        'rng_mps':None,'update_evidence':{}}


def equal(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def test_fresh_optimizer_and_exact_model_optimizer_all_cpu_rng_resume():
    student, _, ancestor = make_model(); groups,_ = training.parameter_groups(student)
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    assert ancestor['optimizer']=={'must_not_be_loaded':True} and not optimizer.state
    batch=raw_batch()
    def step(model,opt):
        model.train(); opt.zero_grad(set_to_none=True)
        scale=random.random()+float(np.random.random())+float(torch.rand(()))
        loss,_=training.objective(model,batch,['dagger'],torch.zeros(1,3,3));(loss*scale).backward();opt.step()
    step(student,optimizer); saved=checkpoint(student,optimizer)
    step(student,optimizer)
    expected_model=deepcopy(student.state_dict());expected_optimizer=deepcopy(optimizer.state_dict())
    expected_rng=(random.random(),float(np.random.random()),torch.rand(3))
    resumed,_,_=make_model();groups,_=training.parameter_groups(resumed)
    resumed_optimizer=torch.optim.AdamW(groups,weight_decay=1e-4)
    training.check_resume(saved,saved['identity'])
    training.restore_training_state(resumed,resumed_optimizer,saved,device=torch.device('cpu'))
    step(resumed,resumed_optimizer)
    assert equal(expected_model,resumed.state_dict())
    assert equal(expected_optimizer,resumed_optimizer.state_dict())
    assert equal(expected_rng,(random.random(),float(np.random.random()),torch.rand(3)))


def test_resume_refuses_legacy_edit_changed_identity_and_missing_rng():
    student,_,_=make_model();groups,_=training.parameter_groups(student)
    saved=checkpoint(student,torch.optim.AdamW(groups))
    for changes in ({'checkpoint_type':'recovery-training'},{'resumable':False},
                    {'schema':'legacy'},{'model_contract':'legacy'},{'identity':{'changed':True}}):
        with pytest.raises(ValueError,match='resume|contract'):
            training.check_resume({**saved,**changes},saved['identity'])
    incomplete=deepcopy(saved);incomplete.pop('rng_mps')
    with pytest.raises(ValueError,match='rng_mps'):training.check_resume(incomplete,saved['identity'])


def test_nonfinite_gradient_fails_before_optimizer_step():
    student,_,_=make_model()
    for parameter in student.parameters(): parameter.grad=torch.zeros_like(parameter)
    next(student.parameters()).grad.flatten()[0]=float('nan')
    with pytest.raises(FloatingPointError,match='gradients'):training.gradient_evidence(student)


def test_preflight_cli_rejects_long_or_large_run_before_device_access(monkeypatch):
    def fail():pytest.fail('Device access must follow budget validation')
    monkeypatch.setattr(training,'require_mps',fail)
    argv=[]
    for key in ('initial-checkpoint','teacher-checkpoint','teacher-quality-report','evaluation-ledger','train-cache',
                'val-cache','appearance-train-cache','appearance-val-cache','retention-view','run-dir','nas-root'):
        argv += ['--'+key,'unused']
    for change in (['--max-seconds','301'],['--batch-size','2'],['--stop-after-updates','6']):
        with pytest.raises(SystemExit):training.main(argv+change)


def test_actual_main_terminal_checkpoint_resume_matches_two_uninterrupted_updates(tmp_path, monkeypatch):
    """Exercise disk saves and the real loop; CPU/device+NAS are test doubles only."""
    import json
    import sys
    import types
    from pathlib import Path
    from test_full_finetune_model import source_checkpoint
    from drone_nav.full_finetune_model import FullFinetuneWaypointPlanner
    from drone_nav.action_temporal_model import ActionTemporalWaypointPlanner, encoder_sha256
    from drone_nav import checkpoint_mirror
    source, initial = source_checkpoint()
    initial.update(checkpoint_type='recovery-training',resumable=True)
    initial['model_metadata']['parent_checkpoint_sha256']=training.ORIGINAL_TEACHER_SHA256
    initial_path=tmp_path/'initial.pt';torch.save(initial,initial_path)
    original_path=tmp_path/'original.pt';torch.save({'model':source.parent.state_dict()},original_path)
    ledger=tmp_path/'ledger.json';ledger.write_text('{}')
    quality=tmp_path/'quality.json';quality.write_text('{}')
    original_file_ref=training.file_ref
    def file_ref(path):
        path=Path(path)
        if path==initial_path:return {'path':str(path),'sha256':training.INITIALIZATION_SHA256}
        if path==original_path:return {'path':str(path),'sha256':training.ORIGINAL_TEACHER_SHA256}
        return original_file_ref(path)
    monkeypatch.setattr(training,'file_ref',file_ref)
    monkeypatch.setattr(training,'FullFinetuneWaypointPlanner',lambda:FullFinetuneWaypointPlanner(parent=FakeParent()))
    monkeypatch.setattr(training,'ActionTemporalWaypointPlanner',lambda **kw:ActionTemporalWaypointPlanner(parent=FakeParent(),**kw))
    planner=types.ModuleType('drone_nav.planner_model')
    planner.MobileNetWaypointPlanner=lambda **kw:FakeParent()
    planner.load_planner_state=lambda model,saved:model.load_state_dict(saved['model'])
    monkeypatch.setitem(sys.modules,'drone_nav.planner_model',planner)
    monkeypatch.setattr(training,'require_mps',lambda:torch.device('cpu'))
    monkeypatch.setattr(training,'source_identity',lambda:{'git_revision':'f'*40,'source_sha256':{}})
    nas=tmp_path/'test-nas';nas.mkdir()
    monkeypatch.setattr(training,'mounted_nas',lambda path:nas)
    class Guard:
        def __init__(self,**kw):pass
        def check(self,**kw):return {}
        def preflight(self,*a,**kw):return 64*1024**3
        def report(self):return {'baseline':{},'latest':{}}
    monkeypatch.setattr(training,'MemoryGuard',Guard)
    class Mirror:
        def __init__(self,*a,**kw):pass
        def enqueue(self,*a,**kw):pass
        def report(self):return {'status':'complete','pending':{}}
        def close(self,**kw):return self.report()
    monkeypatch.setattr(checkpoint_mirror,'CheckpointMirror',Mirror)
    encoder=encoder_sha256(source.parent)
    counter=[0]
    def build(args,guard,original,refs):
        counter[0]+=1
        train=RawRGBSequenceDataset(recipe(tmp_path/f'train{counter[0]}',n=131))
        val=RawRGBSequenceDataset(recipe(tmp_path/f'val{counter[0]}',n=131,seed=900000))
        # Same immutable recipe references on fresh+resume; this test isolates
        # disk/RNG execution, while real recipe/hash tests live in data modules.
        for data in (train,val):
            data.manifest_hash='fixed-fixture-manifest'
            data.raw_frame_refs=[]
            data.recipe.origin_labels=lambda ids:['new_dagger']*len(ids)
        train.recipe.epoch_order=lambda *a,**kw:np.arange(len(train),dtype=np.int64)
        return train,val,{'manifests':[{'encoder_sha256':encoder}], 'settings':{},'contract_hash':'test',
            'teacher':{},'appearance':{}}
    monkeypatch.setattr(training,'build_datasets',build)
    def argv(run,updates):
        args=['--initial-checkpoint',str(initial_path),'--teacher-checkpoint',str(original_path),
              '--teacher-quality-report',str(quality),'--evaluation-ledger',str(ledger),'--run-dir',str(run),
              '--nas-root',str(nas),'--stop-after-updates',str(updates)]
        for key in ('train-cache','val-cache','appearance-train-cache','appearance-val-cache','retention-view'):
            args+=['--'+key,str(quality)]
        return args
    uninterrupted=tmp_path/'full';split=tmp_path/'split'
    assert training.main(argv(uninterrupted,2))==2
    assert training.main(argv(split,1))==2
    partial=torch.load(split/'latest.pt',weights_only=False)
    assert partial['epoch']==0 and partial['batch_offset']==1 and partial['optimizer_updates']==1
    assert partial['update_evidence']['epoch0_initialization_policy_equivalence']['context_lengths']==[128]
    assert partial['update_evidence']['optimizer_fresh_at_initialization']
    assert training.main(argv(split,1)+['--resume',str(split/'latest.pt')])==2
    full=torch.load(uninterrupted/'latest.pt',weights_only=False)
    resumed=torch.load(split/'latest.pt',weights_only=False)
    for key in ('model','optimizer','identity','rng_python','rng_numpy','rng_torch','rng_mps',
                'epoch','batch_offset','optimizer_updates','train_source_totals','train_origin_totals'):
        assert equal(full[key],resumed[key]),key
    assert resumed['update_evidence']['epoch0_initialization_policy_equivalence']==partial['update_evidence']['epoch0_initialization_policy_equivalence']
    assert json.loads((split/'heartbeat.json').read_text())['actual_samples_this_partial_epoch']==2

    # Only rows128/130 are genuine length128 here. Exhausting that filtered
    # probe before five requested updates must never become a full epoch.
    limited=tmp_path/'limited-probe'
    assert training.main(argv(limited,5))==2
    limited_saved=torch.load(limited/'latest.pt',weights_only=False)
    assert limited_saved['epoch']==limited_saved['completed_epochs']==0
    assert limited_saved['optimizer_updates']==limited_saved['batch_offset']==2
    assert (limited/'metrics.jsonl').read_text()==''
    assert json.loads((limited/'heartbeat.json').read_text())['status']=='preflight_window_budget'
