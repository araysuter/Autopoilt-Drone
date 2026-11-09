import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC=importlib.util.spec_from_file_location('slam96_training_dashboard',
    Path(__file__).resolve().parents[1]/'scripts'/'slam96-training-dashboard.py')
DASH=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DASH)


class DashboardTests(unittest.TestCase):
    def test_current_run_metrics_measured_points_and_distinct_identities(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            def write(name,value): (root/name).write_text(json.dumps(value))
            write('status.json',{'stage':'train','epoch':6,'device':'mps','latest_checkpoint':
                {'epoch':5,'checkpoint_sha256':'latest-hash'},'secret':'hidden'})
            write('epoch-001.json',{'epoch':1,'metrics':{'train':{'mse':.01,'weighted_mse':999,'critical_mse':.02},
                'validation':{'mse':.03}}})
            write('evaluation-005.json',{'epoch':5,'complete':True,'summary':{'complete':True,'valid':True,
                'counts':{'success':14,'collision':2,'exit':3,'timeout':5},'composite_percent':71.25}})
            write('evaluation-005.summary.json',{'epoch':5,'complete':True,'score':.7125,
                'composite_percent':71.25,'counts':{'success':14}})
            write('evaluation-010.json',{'epoch':10,'complete':False,'summary':{'counts':{'success':1},'composite_percent':100}})
            write('best-flight.json',{'epoch':5,'checkpoint_sha256':'selected-hash','score':.7125,
                'evaluation_path':'/secret/path','summary':{'irrelevant':'not published'}})
            (root/'history').mkdir()
            (root/'history'/'epoch-099.json').write_text(json.dumps({'epoch':99,'metrics':{}}))
            data=DASH.snapshot(root)
            self.assertEqual(data['epochs'],[{'epoch':1,'train':.01,'train_critical':.02,
                'validation':.03,'validation_critical':None}])
            self.assertEqual(len(data['evaluations']),2)
            self.assertEqual([row['epoch'] for row in data['evaluations']],[5,10])
            self.assertEqual(data['evaluations'][0]['score'],71.25)
            self.assertEqual(data['evaluations'][0]['counts']['collision'],2)
            self.assertIsNone(data['evaluations'][1]['score'])
            self.assertFalse(data['evaluations'][1]['complete'])
            self.assertEqual(data['selected_best_flight']['checkpoint_sha256'],'selected-hash')
            self.assertEqual(data['latest']['checkpoint_sha256'],'latest-hash')
            self.assertNotIn('secret',data['status'])
            self.assertNotIn('evaluation_path',data['selected_best_flight'])
            json.dumps(data,allow_nan=False)

    def test_partial_bad_or_empty_files_remain_honest(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'epoch-001.json').write_text('{')
            (root/'status.json').write_text('[]')
            (root/'evaluation-005.json').write_text(json.dumps({'epoch':5,'complete':True,
                'summary':{'valid':False,'composite_percent':90}}))
            data=DASH.snapshot(root)
            self.assertEqual(data['epochs'],[])
            self.assertIsNone(data['evaluations'][0]['score'])
            self.assertFalse(data['selected_best_flight'])
            self.assertFalse(data['latest'])

    def test_private_bindings_and_html_points_only(self):
        for host in ('127.0.0.1','::1','100.100.22.1'): DASH.validate_host(host)
        for host in ('0.0.0.0','192.168.1.1','8.8.8.8'):
            with self.assertRaises(ValueError): DASH.validate_host(host)
        self.assertNotIn('<script src=',DASH.HTML)
        self.assertIn("['score'],false,true",DASH.HTML)
        self.assertIn('if(!pointsOnly)',DASH.HTML)
        self.assertNotIn('Previous 32',DASH.HTML)
        self.assertIn('Unweighted mean squared',DASH.HTML)

if __name__=='__main__': unittest.main()
