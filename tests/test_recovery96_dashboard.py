import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC=importlib.util.spec_from_file_location('recovery96_dashboard',
    Path(__file__).resolve().parents[1]/'scripts'/'recovery96-dashboard.py')
DASH=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(DASH)
CONTRACT='recovery224-map3x96-gru512-localstate13-bodyxyyaw20hz-v2'


def evaluation(epoch,*,complete=True,suite='full',score=75.):
    return dict(contract=CONTRACT,epoch=epoch,suite=suite,sensor_profile='low-drift',complete=complete,
        summary=dict(suite=suite,expected_flights=60 if suite=='full' else 20,complete=complete,valid=complete,
            composite_percent=score,counts=dict(success=40,collision=10,exit=5,timeout=5)))


class DashboardTests(unittest.TestCase):
    def test_new_run_parent_epoch_zero_and_sidecar_exclusion(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run=root/'run';run.mkdir()
            def write(name,value): (run/name).write_text(json.dumps(value))
            write('status.json',{'stage':'complete','last_complete_epoch':50,'epochs':50})
            write('epoch-050.json',{'epoch':50,'metrics':{'train':{'mse':.1},'validation':
                {'mse':.2,'ordinary_mse':.3,'recovery_mse':.4,'goal_capture_mse':.5}}})
            write('initial-evaluation.json',evaluation(0,score=30.))
            write('initial-evaluation.summary.json',dict(epoch=0,score=.3))
            write('evaluation-005.json',evaluation(5))
            write('evaluation-005.summary.json',dict(epoch=5,score=.75))
            write('evaluation-010.json',evaluation(10,complete=False))
            write('evaluation-006.json',evaluation(6,suite='monitor',score=90.))
            write('best-flight.json',{'epoch':5,'checkpoint_sha256':'flight','score':.75})
            write('best-validation.json',{'epoch':50,'checkpoint_sha256':'validation','mse':.2})
            write('latest.json',{'epoch':50,'checkpoint_sha256':'latest'})
            data=DASH.snapshot(root)
            self.assertEqual([r['epoch'] for r in data['evaluations']],[0,5,10])
            parent,child,pending=data['evaluations']
            self.assertEqual(parent['label'],'Original checkpoint (new task)')
            self.assertEqual(parent['parent_score'],30.);self.assertIsNone(parent['score'])
            self.assertEqual(child['score'],75.);self.assertIsNone(pending['score'])
            self.assertEqual([data['epochs'][0][k] for k in ('ordinary','recovery','goal_capture')],[.3,.4,.5])
            self.assertEqual(data['selected_best_flight']['checkpoint_sha256'],'flight')
            self.assertEqual(data['best_validation']['checkpoint_sha256'],'validation')
            self.assertEqual(data['latest']['checkpoint_sha256'],'latest')
            self.assertEqual(data['status']['last_complete_epoch'],50)
            json.dumps(data,allow_nan=False)

    def test_preparation_manifest_and_status_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'preparation').mkdir();(root/'dataset'/'train').mkdir(parents=True)
            (root/'preparation'/'status.json').write_text(json.dumps({'stage':'qualification','reason':'checking physical teachers'}))
            (root/'dataset'/'train'/'manifest.json').write_text(json.dumps({'status':'collecting',
                'episodes':[{'eligible_for_training':True},{'eligible_for_training':False}]}))
            data=DASH.snapshot(root)
            self.assertIn('train: 2/160 flights, 1 qualified',data['progress'])
            self.assertEqual(data['status']['stage'],'qualification')
            self.assertFalse(data['epochs']);self.assertFalse(data['evaluations'])
            (root/'preparation'/'status.json').write_text('{')
            self.assertEqual(DASH.snapshot(root)['status']['stage'],'dataset preparation')

    def test_evaluation_progress_and_task_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'status.json').write_text(json.dumps({'stage':'evaluation','epoch':5,
                'evaluation_progress':{'flights':22,'expected_flights':60}}))
            self.assertIn('22 / 60',DASH.snapshot(root)['progress'])
        old=evaluation(5);old['contract']='old-map96'
        self.assertIsNone(DASH.evaluation_row(old))
        stress=evaluation(5);stress['sensor_profile']='legacy-stress'
        self.assertIsNone(DASH.evaluation_row(stress))

    def test_private_binding_and_render_contract(self):
        for host in ('127.0.0.1','::1','100.90.0.1'): DASH.validate_host(host)
        with self.assertRaises(ValueError): DASH.validate_host('0.0.0.0')
        self.assertNotIn('<script src=',DASH.HTML)
        self.assertIn('s.epoch??s.last_complete_epoch??0',DASH.HTML)
        self.assertIn('Object.keys(value).length',DASH.HTML)
        self.assertIn("['ordinary','recovery','goal_capture'],true",DASH.HTML)
        self.assertIn("['score','parent_score'],false,true",DASH.HTML)
        self.assertIn('X=e=>75+e*870/maxEpoch',DASH.HTML)
        self.assertIn('not real SLAM',DASH.HTML)

if __name__=='__main__': unittest.main()
