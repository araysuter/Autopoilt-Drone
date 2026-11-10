import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('accuracy_sweep',Path(__file__).resolve().parents[1]/'scripts'/'recovery96-accuracy-sweep.py')
SWEEP=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(SWEEP)
COMMIT='a'*40
SOURCES={'recovery96_evaluation.py':'evaluation-source','recovery96_sweep_training.py':'trainer-source'}
DATA_SOURCES={'collection':'data-source'}


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def evaluation(checksum,epoch=5):
    return dict(contract=SWEEP.MODEL_CONTRACT,epoch=epoch,checkpoint_sha256=checksum,suite='full',sensor_profile='low-drift',
        role='child',complete=True,source_hashes=DATA_SOURCES,evaluation_source_sha256=SOURCES['recovery96_evaluation.py'],
        summary=dict(expected_flights=60,flights=60,complete=True,valid=True,selectable=True,score=.75,counts={'success':45,'collision':15}))


def completed(root,nas,arm):
    root.mkdir(parents=True);nas.mkdir(parents=True)
    checkpoint=root/'epoch-005.pt';checkpoint.write_bytes(('checkpoint-'+arm).encode());checksum=SWEEP.digest(checkpoint)
    identity=dict(source_commit=COMMIT,source_sha256=SOURCES,dataset_source_hashes=DATA_SOURCES,
        parent_checkpoint_sha256=SWEEP.PARENT_SHA256,trainer_contract=SWEEP.TRAINER_CONTRACT,model_contract=SWEEP.MODEL_CONTRACT,
        arm_spec={'arm':arm},evaluation_every=5,batch_size=2,microbatch_size=1,chunk_size=128)
    write(root/'identity.json',identity)
    receipt=dict(epoch=5,arm=arm,checkpoint_sha256=checksum,nas_verified=True,new_swapouts=0,metrics={'train':{'mse':.01},'validation':{'mse':.02}},cumulative_wall_seconds=10.)
    write(root/'status.json',{'stage':'complete','last_complete_epoch':5})
    write(root/'epoch-005.json',receipt);write(root/'latest.json',{'epoch':5,'checkpoint_sha256':checksum})
    write(root/'evaluation-005.json',evaluation(checksum))
    for name in ('epoch-005.pt','epoch-005.json','evaluation-005.json'): (nas/name).write_bytes((root/name).read_bytes())
    return checksum


class AccuracySweepTests(unittest.TestCase):
    def test_checkpoint_nas_zero_swap_and_exact_full60_proof(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp).resolve();root=base/'arm';nas=base/'nas';checksum=completed(root,nas,'control')
            with patch.object(SWEEP,'evaluation_summary',side_effect=lambda row:row['summary']):
                result=SWEEP.verify_completed_arm(root,nas,'control',COMMIT,SOURCES,DATA_SOURCES)
                self.assertEqual(result['checkpoint_sha256'],checksum);self.assertEqual(result['evaluation']['score'],.75)
                for mutation in ('swap','nas','evaluation','nan'):
                    receipt=SWEEP.read(root/'epoch-005.json');receipt['new_swapouts']=1 if mutation=='swap' else 0
                    receipt['metrics']['validation']['nested']=[.1,float('nan')] if mutation=='nan' else [.1,.2]
                    write(root/'epoch-005.json',receipt);(nas/'epoch-005.json').write_bytes((root/'epoch-005.json').read_bytes())
                    if mutation=='nas': (nas/'epoch-005.pt').write_bytes(b'changed')
                    else: (nas/'epoch-005.pt').write_bytes((root/'epoch-005.pt').read_bytes())
                    row=evaluation(checksum)
                    if mutation=='evaluation': row['summary']['selectable']=False
                    write(root/'evaluation-005.json',row);(nas/'evaluation-005.json').write_bytes((root/'evaluation-005.json').read_bytes())
                    with self.assertRaises(ValueError): SWEEP.verify_completed_arm(root,nas,'control',COMMIT,SOURCES,DATA_SOURCES)

    def test_incomplete_or_different_task_evaluation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp).resolve()/'eval.json'
            for mutation in ('incomplete','checksum','sensor','source','monitor'):
                row=evaluation('sha')
                if mutation=='incomplete': row['complete']=False
                elif mutation=='checksum': row['checkpoint_sha256']='other'
                elif mutation=='sensor': row['sensor_profile']='legacy-stress'
                elif mutation=='source': row['evaluation_source_sha256']='different'
                else: row['suite']='monitor'
                write(path,row)
                with self.assertRaises(ValueError): SWEEP.verify_evaluation(path,'sha',5,SOURCES,DATA_SOURCES)

    def test_symlinks_and_duplicate_live_launch_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();target=root/'target';target.mkdir();link=root/'link';link.symlink_to(target,target_is_directory=True)
            with self.assertRaises(ValueError): SWEEP.plain_path(link/'child')
            lock=root/'launch.lock';SWEEP.claim_lock(lock)
            with self.assertRaises(RuntimeError): SWEEP.claim_lock(lock)
            SWEEP.release_lock(lock);self.assertFalse(lock.exists())
            write(lock,{'pid':99999999})
            with patch.object(SWEEP,'alive',return_value=False): SWEEP.claim_lock(lock)
            self.assertEqual(SWEEP.lock_pid(lock),os.getpid());SWEEP.release_lock(lock)

    def test_clean_pin_verifies_head_worktree_and_tracked_entrypoints(self):
        with patch.object(SWEEP.subprocess,'check_output',side_effect=[COMMIT+'\n','']),patch.object(SWEEP.subprocess,'check_call') as tracked:
            SWEEP.clean_pin(COMMIT);tracked.assert_called_once()
        with patch.object(SWEEP.subprocess,'check_output',side_effect=[COMMIT+'\n',' M file.py']):
            with self.assertRaises(ValueError): SWEEP.clean_pin(COMMIT)

    def test_verified_completed_arms_resume_without_jobs_then_stop_for_review(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();output=root/'campaign';output.mkdir();nas=root/'nas';nas.mkdir()
            args=SimpleNamespace(output=output,nas=nas,data=root/'base-data',hard_data=root/'hard-data',
                parent=root/'parent.pt',parent_sha256=SWEEP.PARENT_SHA256,source_commit=COMMIT,wall_seconds=100.)
            parent=evaluation(SWEEP.PARENT_SHA256,0);parent.update(role='parent-initialization',source_checkpoint_epoch=10)
            write(output/'parent-evaluation.json',parent)
            for arm in SWEEP.ARMS: completed(output/'arms'/arm,nas/'arms'/arm,arm)
            write(output/'campaign.json',{'configuration':SWEEP.configuration(args),'cumulative_wall_seconds':1.,
                'started':time.time(),'deadline_unix':time.time()+99.,'arms':{arm:{'stage':'pending'} for arm in SWEEP.ARMS}})
            fake_velocity=SimpleNamespace(verified_nas_path=lambda path:path)
            with patch.dict('sys.modules',{'drone_nav.velocity_training':fake_velocity}),patch.object(SWEEP,'clean_pin'),\
                patch.object(SWEEP,'expected_sources',return_value=(SOURCES,DATA_SOURCES)),\
                patch.object(SWEEP,'evaluation_summary',side_effect=lambda row:row['summary']),patch.object(SWEEP.subprocess,'Popen') as process:
                SWEEP.run(args);SWEEP.run(args);process.assert_not_called()
            state=SWEEP.read(output/'campaign.json');comparison=SWEEP.read(output/'comparison.json')
            self.assertEqual(state['stage'],'awaiting-review');self.assertIsNone(state['active_arm'])
            self.assertEqual([row['arm'] for row in comparison['arms']],list(SWEEP.ARMS))
            self.assertFalse(comparison['automatic_continuation']);self.assertFalse(comparison['automatic_selection'])
            self.assertEqual(comparison['original_checkpoint']['source_epoch'],10)

if __name__=='__main__': unittest.main()


class ParentReceiptTests(unittest.TestCase):
    def test_actual_parent_child_epoch10_accepts_explicit_null_source_epoch(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp).resolve()/'parent-evaluation.json'
            row=evaluation(SWEEP.PARENT_SHA256,10);row['source_checkpoint_epoch']=None
            write(path,row)
            with patch.object(SWEEP,'evaluation_summary',side_effect=lambda result:result['summary']):
                summary=SWEEP.verify_evaluation(path,SWEEP.PARENT_SHA256,10,SOURCES,DATA_SOURCES,parent=True)
                self.assertTrue(summary['selectable'])
                row['source_checkpoint_epoch']=5;write(path,row)
                with self.assertRaises(ValueError): SWEEP.verify_evaluation(path,SWEEP.PARENT_SHA256,10,SOURCES,DATA_SOURCES,parent=True)
                row=evaluation(SWEEP.PARENT_SHA256,0);row.update(role='parent-initialization',source_checkpoint_epoch=10);write(path,row)
                self.assertTrue(SWEEP.verify_evaluation(path,SWEEP.PARENT_SHA256,0,SOURCES,DATA_SOURCES,parent=True)['selectable'])
