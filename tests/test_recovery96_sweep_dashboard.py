import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from drone_nav.recovery96_evaluation import evaluation_plan,MODEL_CONTRACT,REGISTRATION,PURPOSE
from drone_nav.recovery96_collection import source_identity
from drone_nav.attitude_collection import file_hash
import drone_nav.recovery96_evaluation as evaluation_module

SPEC=importlib.util.spec_from_file_location('recovery96_sweep_dashboard',
    Path(__file__).resolve().parents[1]/'scripts'/'recovery96-sweep-dashboard.py')
DASH=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(DASH)


def evaluation(epoch=5,parent=False):
    cases=evaluation_plan('full')
    rows=[]
    baseline=0
    for case in cases:
        status='success'
        if case['scenario']=='baseline':
            status='success' if baseline<5 else 'collision' if baseline<14 else 'timeout'
            baseline+=1
        rows.append({**case,'status':status})
    return dict(registration=REGISTRATION,contract=MODEL_CONTRACT,purpose=PURPOSE,split='development',
        suite='full',sensor_profile='low-drift',registered_plan=cases,flights=rows,complete=True,
        epoch=epoch,checkpoint_sha256=DASH.PARENT_SHA256 if parent else 'a'*64,
        source_hashes=source_identity(),evaluation_source_sha256=file_hash(Path(evaluation_module.__file__)),
        summary={'composite_percent':99999,'counts':{'success':999}})


def provenance(record):
    receipt=dict(epoch=record['epoch'],checkpoint_sha256=record['checkpoint_sha256'],nas_verified=True)
    identity=dict(model_contract=MODEL_CONTRACT,dataset_source_hashes=record['source_hashes'],
                  source_sha256={'recovery96_evaluation.py':record['evaluation_source_sha256']})
    return receipt,identity


def write(root,name,value):
    path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


class Tests(unittest.TestCase):
    def test_raw_full60_verification_recomputes_parent48point55(self):
        row=DASH.evaluation_row(evaluation(10,parent=True),parent=True)
        self.assertTrue(row['valid'])
        self.assertAlmostEqual(row['score'],48.55)
        self.assertEqual(row['baseline_goals'],5)
        self.assertEqual(row['recovery_goals'],40)
        self.assertEqual(row['counts']['collision'],9)
        self.assertEqual(row['counts']['timeout'],6)
        self.assertNotEqual(row['score'],99999)

    def test_rejects_monitors_stress_wrong_task_duplicates_and_pending_score(self):
        for key,value in [('suite','monitor'),('sensor_profile','legacy-stress'),('contract','old-map96')]:
            record=evaluation();record[key]=value
            self.assertIsNone(DASH.evaluation_row(record))
        record=evaluation();record['flights'][1]=record['flights'][0].copy()
        self.assertIsNone(DASH.evaluation_row(record))
        record=evaluation();record['complete']=False;record['flights']=record['flights'][:9]
        pending=DASH.evaluation_row(record)
        self.assertFalse(pending['valid']);self.assertIsNone(pending['score'])

    def test_active_arm_only_and_pilot_separate_from_continuation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write(root,'campaign.json',dict(stage='continuation',active_arm='gentle_lr',selected_arm='gentle_lr',updated='2026-11-10T01:00:00Z'))
            write(root,'parent-evaluation.json',evaluation(10,parent=True))
            for name,mse in [('control',.9),('gentle_lr',.2)]:
                write(root,f'arms/{name}/status.json',dict(stage='train',epoch=6,epochs=50))
                receipt,identity=provenance(evaluation())
                write(root,f'arms/{name}/identity.json',identity)
                write(root,f'arms/{name}/epoch-005.json',dict(**receipt,metrics={'train':{'mse':mse},'validation':{'mse':mse}}))
                write(root,f'arms/{name}/evaluation-005.json',evaluation())
            write(root,'arms/gentle_lr/evaluation-010.json',evaluation(10))
            receipt,_=provenance(evaluation(10))
            write(root,'arms/gentle_lr/epoch-010.json',receipt)
            write(root,'arms/gentle_lr/evaluation-005.summary.json',dict(score=99999,epoch=5))
            # A historical run elsewhere under this root must never be merged.
            write(root,'run/evaluation-050.json',evaluation(50))
            data=DASH.snapshot(root)
            self.assertEqual(data['active']['name'],'gentle_lr')
            self.assertEqual(data['active']['epochs'][0]['train'],.2)
            self.assertEqual([row['epoch'] for row in data['active']['evaluations']],[5,10])
            self.assertEqual(data['active']['pilot']['epoch'],5)
            self.assertEqual(data['continuation']['best']['epoch'],10)
            self.assertAlmostEqual(data['parent']['score'],48.55)
            self.assertIsNone(next(a for a in data['arms'] if a['name']=='hardcase_data')['pilot'])
            json.dumps(data,allow_nan=False)

    def test_missing_or_mismatched_receipt_and_source_identity_cannot_release_score(self):
        record=evaluation();receipt,identity=provenance(record)
        self.assertFalse(DASH.evaluation_row(record)['verified'])
        self.assertIsNone(DASH.evaluation_row(record)['score'])
        self.assertTrue(DASH.evaluation_row(record,receipt=receipt,run_identity=identity)['verified'])
        mutations=[('receipt',lambda r:r.__setitem__('checkpoint_sha256','d'*64)),
                   ('receipt',lambda r:r.__setitem__('epoch',10)),
                   ('identity',lambda r:r['dataset_source_hashes'].__setitem__('recovery96_env.py','e'*64)),
                   ('identity',lambda r:r['source_sha256'].__setitem__('recovery96_evaluation.py','f'*64))]
        for target,mutate in mutations:
            changed_receipt=copy.deepcopy(receipt);changed_identity=copy.deepcopy(identity)
            mutate(changed_receipt if target=='receipt' else changed_identity)
            row=DASH.evaluation_row(record,receipt=changed_receipt,run_identity=changed_identity)
            self.assertFalse(row['verified']);self.assertIsNone(row['score'])
        parent=evaluation(10,parent=True)
        parent['source_hashes']['recovery96_env.py']='e'*64
        self.assertFalse(DASH.evaluation_row(parent,parent=True)['valid'])
        parent=evaluation(10,parent=True);parent['evaluation_source_sha256']='f'*64
        self.assertFalse(DASH.evaluation_row(parent,parent=True)['valid'])

    def test_run_evaluations_need_matching_receipt_without_reading_checkpoint_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/'arms'/'control';record=evaluation()
            write(root,'campaign.json',dict(stage='pilots',active_arm='control'))
            write(root,'arms/control/evaluation-005.json',record)
            write(root,'arms/control/best-flight.json',dict(epoch=5,checkpoint_sha256=record['checkpoint_sha256'],score=99))
            receipt,identity=provenance(record)
            write(root,'arms/control/identity.json',identity)
            row=DASH.snapshot(root)['active']
            self.assertFalse(row['pilot']['verified']);self.assertIsNone(row['pilot']['score'])
            self.assertIsNone(row['selected_best_flight'])
            write(root,'arms/control/epoch-005.json',receipt)
            # The dashboard relies on the coordinator's verified receipt and
            # never reads or hashes large model checkpoint payloads over HTTP.
            (run/'epoch-005.pt').mkdir()
            row=DASH.snapshot(root)['active']
            self.assertTrue(row['pilot']['verified'])
            self.assertAlmostEqual(row['pilot']['score'],48.55)
            self.assertAlmostEqual(row['selected_best_flight']['score'],.4855)
            identity['source_sha256']['recovery96_evaluation.py']='f'*64
            write(root,'arms/control/identity.json',identity)
            self.assertIsNone(DASH.snapshot(root)['active']['pilot']['score'])

    def test_preparation20plus20_no_stale_parent_and_no_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write(root,'campaign.json',dict(stage='preparation',active_arm='../run',reason='Failure in /Users/private/data'))
            write(root,'preparation/status.json',dict(stage='collection',split='train',reason='/Volumes/private/logs',episodes_done=2))
            write(root,'preparation/dataset/train/manifest.json',dict(status='collecting',total_frames=900,
                episodes=[{'eligible_for_training':True},{'eligible_for_training':False}]))
            write(root,'parent-evaluation.json',evaluation(5))
            write(root,'arms/control/latest.json',dict(checkpoint='/Users/private/epoch-005.pt',sha256='/Volumes/private/key',mse='/Users/private/value'))
            data=DASH.snapshot(root)
            self.assertIsNone(data['parent']);self.assertIsNone(data['active'])
            self.assertEqual([r['target'] for r in data['datasets']],[20,20])
            self.assertEqual(data['datasets'][0]['qualified'],1)
            serialized=json.dumps(data)
            self.assertNotIn('/Users/',serialized);self.assertNotIn('/Volumes/',serialized)
            self.assertFalse(data['continuation'])

    def test_missing_or_corrupt_files_stay_pending_without_reference_numbers(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);write(root,'campaign.json',{})
            (root/'campaign.json').write_text('{')
            data=DASH.snapshot(root)
            self.assertEqual(data['campaign']['stage'],'preparation')
            self.assertIsNone(data['parent'])
            self.assertTrue(all(a['pilot'] is None for a in data['arms']))
            self.assertNotIn('48.55',json.dumps(data))

    def test_private_binding_and_self_contained_ui(self):
        for host in ('127.0.0.1','::1','100.110.197.4'):DASH.validate_host(host)
        for host in ('0.0.0.0','192.168.1.1','8.8.8.8'):
            with self.assertRaises(ValueError):DASH.validate_host(host)
        self.assertNotIn('<script src=',DASH.HTML)
        self.assertIn('full 60 registered flights',DASH.HTML)
        self.assertIn('Four arms run one at a time',DASH.HTML)
        self.assertIn('Missing epochs have no estimated score',DASH.HTML)
        self.assertIn('50 total epochs',DASH.HTML)
        self.assertIn("['score','parent_score'],false,true",DASH.HTML)
        self.assertNotIn('48.55',DASH.HTML)


if __name__=='__main__':unittest.main()
