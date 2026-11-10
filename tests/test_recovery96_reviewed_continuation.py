import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('reviewed',Path(__file__).resolve().parents[1]/'scripts'/'recovery96-reviewed-continuation.py')
REVIEW=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(REVIEW)


def evidence():
    rows=[]
    for arm in REVIEW.ARMS:
        rows.append(dict(arm=arm,epoch=5,nas_verified=True,new_swapouts=0,arm_elapsed=100.,checkpoint_sha256='hash',
            baseline_success=8,recovery_success=40,baseline_collisions=4,
            recovery_by_scenario={'near-goal-overshoot':20,'cross-track-late-correction':20},
            paired_identity={'manifests':{'base':'fixed'},'validation_exposure':['same100'],'initialization':{'parent_lrs':[.1,.2]},'seed':7,'recipe':'same'},
            evaluation=dict(score=.55,complete=True,valid=True,selectable=True,expected_flights=60,flights=60)))
    return dict(parent={'score':.4855},arms=rows)


class ReviewedContinuationTests(unittest.TestCase):
    def test_strict_selection_score_collisions_then_registered_order(self):
        value=evidence()
        value['arms'][1]['evaluation']['score']=.6
        value['arms'][2]['evaluation']['score']=.6;value['arms'][2]['baseline_collisions']=3
        selected,review=REVIEW.select_candidate(value)
        self.assertEqual(selected['arm'],'turn_finish_balance');self.assertTrue(all(row['eligible'] for row in review))
        value['arms'][1]['baseline_collisions']=3
        self.assertEqual(REVIEW.select_candidate(value)[0]['arm'],'gentle_lr')

    def test_no_least_bad_fallback_or_partial_recovery(self):
        for mutation in ('equal-parent','baseline','recovery','collisions','split-recovery'):
            value=evidence()
            for row in value['arms']:
                if mutation=='equal-parent': row['evaluation']['score']=.4855
                elif mutation=='baseline': row['baseline_success']=5
                elif mutation=='recovery': row['recovery_success']=39
                elif mutation=='collisions': row['baseline_collisions']=10
                else: row['recovery_by_scenario']['near-goal-overshoot']=19
            self.assertIsNone(REVIEW.select_candidate(value)[0])
        value=evidence();value['arms'][0]['epoch']=10
        with self.assertRaises(ValueError): REVIEW.select_candidate(value)
        value=evidence();value['arms'][0]['evaluation']['valid']=False
        with self.assertRaises(ValueError): REVIEW.select_candidate(value)

    def test_common_validation_fork_and_recipe_cannot_differ(self):
        for key in ('manifests','validation_exposure','initialization','seed','recipe'):
            value=evidence();value['arms'][2]['paired_identity'][key]='changed'
            with self.assertRaises(ValueError): REVIEW.select_candidate(value)
        value=evidence();value['arms'].pop()
        with self.assertRaises(ValueError): REVIEW.select_candidate(value)

    def test_original_deadline_and_cumulative_branch_budget(self):
        campaign={'started':100.,'deadline_unix':28900.,'configuration':{'wall_seconds':28800.}}
        self.assertEqual(REVIEW.validate_deadline(campaign,28900.,now=200.),28700.)
        for requested in (28901.,30000.,float('nan')):
            with self.assertRaises(ValueError): REVIEW.validate_deadline(campaign,requested,now=200.)
        with self.assertRaises(ValueError): REVIEW.validate_deadline(campaign,28900.,now=28900.)
        self.assertEqual(REVIEW.continuation_budget(300.,1000.),1300.)
        self.assertEqual(REVIEW.continuation_budget(28000.,2000.),28800.)
        with self.assertRaises(ValueError): REVIEW.continuation_budget(300.,0.)

    def test_explicit_dependencies_preserved_without_watcher_or_dot_paths(self):
        args=SimpleNamespace(pilot_source=Path('/frozen/pilot'),dependency_path=[Path('/model-deps')],deadline_unix=time.time()+100.)
        with patch.dict(os.environ,{'PYTHONPATH':'.:/watcher/source:/unregistered'}):
            env=REVIEW.pilot_env(args)
        self.assertEqual(env['PYTHONPATH'],'/frozen/pilot'+os.pathsep+'/model-deps')
        self.assertEqual(env['PYTORCH_ENABLE_MPS_FALLBACK'],'0')
        completed=SimpleNamespace(stdout='{}')
        with patch.object(REVIEW.subprocess,'run',return_value=completed) as run:
            REVIEW.pilot_call(args,'code',['argument'])
            self.assertEqual(run.call_args.kwargs['cwd'],args.pilot_source)
            self.assertEqual(run.call_args.kwargs['env']['PYTHONPATH'],env['PYTHONPATH'])
            self.assertLessEqual(run.call_args.kwargs['timeout'],100.)

    def test_known_learner_locks_and_pids_block_competing_launches(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();arm=root/'arms'/'control';arm.mkdir(parents=True)
            REVIEW.COORD.atomic(root/'campaign.json',{'arms':{}})
            lock=arm/'run.lock';lock.write_text('99999999')
            with patch.object(REVIEW,'no_external_model_job'):
                with self.assertRaises(RuntimeError): REVIEW.no_known_learner(SimpleNamespace(root=root))
            lock.unlink();REVIEW.COORD.atomic(root/'campaign.json',{'arms':{'control':{'pid':os.getpid()}}})
            with patch.object(REVIEW,'no_external_model_job'):
                with self.assertRaises(RuntimeError): REVIEW.no_known_learner(SimpleNamespace(root=root))

    def test_readonly_process_inventory_rejects_other_known_model_workflows(self):
        for command in ('python -u -m drone_nav.recovery96_training --epochs50',
                        'python -m drone_nav.recovery96_evaluation --checkpoint parent.pt',
                        'python /frozen/scripts/recovery96-hardcases-prepare.py'):
            with patch.object(REVIEW.subprocess,'check_output',return_value='999999 '+command):
                with self.assertRaises(RuntimeError): REVIEW.no_external_model_job()
        verifier='python -c pilot_coordinator;c.clean_pin(commit);literal=-m drone_nav.recovery96_training'
        with patch.object(REVIEW.subprocess,'check_output',return_value='999991 python gateway/server.py\n999992 '+verifier):
            REVIEW.no_external_model_job()
        self.assertIn('best_flight_checkpoint=best',REVIEW.FINAL)
        self.assertIn('latest_checkpoint=dict(epoch=50',REVIEW.FINAL)

    def test_metrics_collector_and_training_dashboard_do_not_block(self):
        commands=(
            '/opt/homebrew/Cellar/python@3.14/3.14.7/Frameworks/Python.framework/Versions/3.14/Resources/Python.app/Contents/MacOS/Python /Users/generator/ai/metrics/studio-collector.py --home /Users/generator',
            'python3.10 /frozen/scripts/slam96-training-dashboard.py --port 8765',
            'python /unrelated/data-collector.py',
            'python /gateway/server.py --note train-full-finetune.py',
        )
        for command in commands:
            self.assertFalse(REVIEW.model_job(command),command)
        inventory='\n'.join(f'{999100+i} {command}' for i,command in enumerate(commands))
        with patch.object(REVIEW.subprocess,'check_output',return_value=inventory):
            REVIEW.no_external_model_job()

    def test_only_actual_python_entrypoint_is_classified(self):
        for command in (
            'python -c "print(\'python -m drone_nav.recovery96_training\')"',
            'python -c "print(\'train-full-finetune.py\')"',
            'python -m http.server --note drone_nav.recovery96_training',
            'echo python -m drone_nav.recovery96_training',
        ):
            self.assertFalse(REVIEW.model_job(command),command)
        for command in (
            'python3.10 -u -X faulthandler -m drone_nav.recovery96_sweep_training --epochs 50',
            'python -W ignore /frozen/scripts/train-full-finetune.py',
            'python "/source with spaces/scripts/collect-dagger-round.py"',
            'python /frozen/drone_nav/recovery96_evaluation.py',
        ):
            self.assertTrue(REVIEW.model_job(command),command)

    def test_rejected_review_writes_evidence_and_never_launches_a_learner(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();nas=root/'nas';nas.mkdir();deadline=time.time()+100.
            args=SimpleNamespace(root=root,nas=nas,pilot_source=root/'pilot',pilot_commit='a'*40,source_commit='b'*40,
                deadline_unix=deadline,dependency_path=[])
            REVIEW.COORD.atomic(root/'continuation-state.json',{'stage':'waiting-for-pilots'})
            REVIEW.COORD.atomic(root/'campaign.json',{'stage':'awaiting-review','started':deadline-100.,'deadline_unix':deadline,
                'configuration':{'wall_seconds':100.},'arms':{}})
            value=evidence();value['parent']['score']=.9
            value['configuration']={'nas':str(nas),'source_commit':args.pilot_commit}
            calls=[]
            def call(args,code,extra):
                calls.append(code)
                return value if code==REVIEW.VERIFY else {'sha256':'mirrored'}
            with patch.object(REVIEW.COORD,'clean_pin'),patch.object(REVIEW,'verify_pilot_pin'),\
                patch.object(REVIEW,'pilot_call',side_effect=call),patch.object(REVIEW,'no_external_model_job'),patch.object(REVIEW.subprocess,'Popen') as process:
                REVIEW.run(args);process.assert_not_called()
            self.assertEqual(REVIEW.COORD.read(root/'continuation-state.json')['stage'],'rejected')
            self.assertEqual(REVIEW.COORD.read(root/'campaign.json')['stage'],'review-rejected')
            selection=REVIEW.COORD.read(root/'selection.json')
            self.assertIsNone(selection['selected_arm']);self.assertEqual(selection['criteria'],REVIEW.CRITERIA)
            self.assertEqual(calls,[REVIEW.VERIFY,REVIEW.MIRROR])
            self.assertFalse((root/'launch.lock').exists())

if __name__=='__main__': unittest.main()
