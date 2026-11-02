import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import upload_metrics as uploader

class UploaderTests(unittest.TestCase):
    def test_incremental_partial_and_retry_cursor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/'config.json').write_text(json.dumps({'epochs':12,'device':'mps','nas_root':'/must/not/leave'}))
            complete=json.dumps({'epoch':1,'train_mse':0.1,'eval_mse':0.2,'private':'discard'})+'\n'
            (root/'metrics.jsonl').write_text(complete+'{"epoch":2')
            args=argparse.Namespace(run_dir=root,run_id='test',label=None,kind='smoke',role='student',status='running',status_file=None,evaluation=[],started_at=None)
            first,cursor=uploader.build_payload(args,{})
            self.assertEqual(len(first['metrics']),1)
            self.assertEqual(cursor['offset'],len(complete))
            self.assertNotIn('private',first['metrics'][0])
            self.assertNotIn('nas_root',first['run'])
            again,_=uploader.build_payload(args,{})
            self.assertEqual(first['metrics'],again['metrics'])
            with (root/'metrics.jsonl').open('a') as stream:stream.write(',"eval_mse":0.15}\n')
            second,_=uploader.build_payload(args,cursor)
            self.assertEqual([m['epoch'] for m in second['metrics']],[2])
    def test_redirect_never_carries_token(self):
        self.assertIsNone(uploader.NoRedirect().redirect_request(None,None,302,'',{},'https://other.example'))
    def test_checkpoint_metadata_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'latest.pt').write_bytes(b'not a checkpoint')
            args=argparse.Namespace(run_dir=root,run_id='test',label=None,kind='smoke',role='teacher',status='completed',status_file=None,evaluation=[],started_at=None)
            payload,_=uploader.build_payload(args,{})
            self.assertEqual(payload['run']['checkpoint']['bytes'],16)
            self.assertEqual(payload['metrics'],[])
    def test_dry_run_never_sends_pending_spool(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); state=root/'state';state.mkdir()
            (state/'pending.json').write_text('{"payload":{},"cursor":{}}')
            argv=['upload_metrics.py','--run-dir',str(root),'--run-id','test','--kind','smoke','--state-dir',str(state),'--dry-run']
            with patch('sys.argv',argv),patch('upload_metrics.send') as send,patch('builtins.print'):
                self.assertEqual(uploader.main(),0)
                send.assert_not_called()
            self.assertTrue((state/'pending.json').exists())
    def test_experiment_stages_status_and_independent_cursors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/'experiment.json').write_text(json.dumps({'status':'complete','elapsed_seconds':123,'config':{'device':'mps'},'phases':[{'name':'warm','status':'complete'},{'name':'final','status':'timed_out'}]}))
            for stage in ('warm','final'):
                (root/stage).mkdir()
                (root/stage/'config.json').write_text('{"epochs":10,"device":"mps"}')
                (root/stage/'metrics.jsonl').write_text('{"epoch":1,"eval_mse":0.02}\n')
                (root/stage/'heartbeat.json').write_text('{"epoch":1,"timestamp_utc":"2026-11-02T01:00:00+00:00","cumulative_wall_seconds":10}')
            args=argparse.Namespace(run_dir=root,run_id='studio',label='Studio',kind='long',role='student',status='idle',status_file=None,evaluation=[],started_at=None,experiment=True)
            payloads,cursor=uploader.build_updates(args,{})
            self.assertEqual([p['run']['id'] for p in payloads],['studio-warm','studio-final','studio'])
            self.assertEqual([p['run']['status'] for p in payloads],['completed','stopped','completed'])
            self.assertEqual([p['metrics'][0]['epoch'] for p in payloads[:2]],[1,1])
            self.assertEqual(payloads[0]['run']['observed_at'],'2026-11-02T01:00:00+00:00')
            self.assertEqual(payloads[-1]['run']['device'],'mps')
            again,_=uploader.build_updates(args,cursor)
            self.assertEqual([len(p['metrics']) for p in again],[0,0,0])
    def test_send_target_and_header(self):
        with patch('upload_metrics.urllib.request.build_opener') as opener:
            response=opener.return_value.open.return_value.__enter__.return_value
            response.status=200;response.read.return_value=b'{"ok":true}'
            uploader.send('https://site.example','secret',{'run':{}})
            request=opener.return_value.open.call_args.args[0]
            self.assertEqual(request.full_url,'https://site.example/api/ingest')
            self.assertEqual(request.get_header('Oai-sites-authorization'),'Bearer secret')
if __name__=='__main__':unittest.main()
