import json
import argparse
import contextlib
import io
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen, Request
from http.server import ThreadingHTTPServer

from drone_nav.dashboard import HTML, handler_for, read_record, safe_file, snapshot, main, validate_host, PLANNER_CONTRACT


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'runs'
        self.root.mkdir()

    def write(self, path, value):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(value))

    def novel_report(self):
        scores = {'completed_episodes': 48, 'success': .75, 'collision': .125,
                  'out_of_bounds': .0625, 'timeout': .0625}
        return {'schema': 'novel48-development-comparison-v1', 'scene_suite': 'novel48-layout-color-v1',
                'evaluation_role': 'development', 'status': 'complete', 'verification_status': 'verified',
                'requested_episodes': 48, 'checkpoint_unchanged': True, 'source_unchanged': True,
                'frozen_parent_unchanged': True,
                'candidate': dict(scores, epoch=8, checkpoint_sha256='a' * 64, path='/secret/candidate'),
                'parent': dict(scores, success=.875, path='/secret/parent'),
                'by_palette': {'cool_bright': {'candidate': dict(scores, completed_episodes=16),
                                             'parent': dict(scores, completed_episodes=16)},
                               '/secret/palette': {'candidate': scores, 'parent': scores}},
                'by_family': {'orchard_rows': {'candidate': dict(scores, completed_episodes=2),
                                              'parent': dict(scores, completed_episodes=2)}},
                'source_path': '/secret/evaluator'}

    def test_pilot_limit_and_training_freshness_are_separate_from_evaluation(self):
        import os
        from drone_nav.dashboard import ACTION_TEMPORAL_CONTRACTS
        self.write('experiment.json', {'model_contract': next(iter(ACTION_TEMPORAL_CONTRACTS)),
                                      'status': 'epoch_budget', 'completed_epochs': 1, 'requested_epochs': 50})
        self.write('config.json', {'stop_after_epochs': 1, 'parent_checkpoint': '/secret/parent'})
        self.write('novel-development.json', self.novel_report())
        self.write('evaluation.json', {})
        os.utime(self.root / 'experiment.json', (100, 100))
        os.utime(self.root / 'evaluation.json', (199, 199))
        result = snapshot(self.root, now=200)['runs'][0]
        self.assertEqual(result['progress'], {'completed_epochs': 1, 'requested_epochs': 1,
                                              'configured_epoch_ceiling': 50})
        self.assertEqual(result['updated_seconds_ago'], 100)
        self.assertEqual(result['novel_development']['status'], 'complete')
        self.assertNotIn('/secret', json.dumps(result))
        for invalid in (True, 0, -1, '1'):
            self.write('config.json', {'stop_after_epochs': invalid})
            self.assertEqual(snapshot(self.root)['runs'][0]['progress']['requested_epochs'], 50)

    def test_novel_results_are_separate_from_legacy_scores_and_allowlisted(self):
        from drone_nav.dashboard import ACTION_TEMPORAL_CONTRACTS, RECOVERY_EVALUATION_KIND
        contract = next(iter(ACTION_TEMPORAL_CONTRACTS))
        self.write('experiment.json', {'model_contract': contract})
        legacy = {'model_contract': contract, 'status': 'complete', 'evaluation_role': 'development',
                  'evaluation_kind': RECOVERY_EVALUATION_KIND, 'verification_status': 'verified',
                  'checkpoint_unchanged': True, 'source_unchanged': True, 'frozen_parent_unchanged': True,
                  'summary': {'normal': {'success': .575, 'collision': .125, 'completed_episodes': 40}}}
        self.write('evaluation.json', legacy)
        self.write('novel-development.json', self.novel_report())
        result = snapshot(self.root)['runs'][0]
        self.assertEqual(result['flight_scores'], legacy['summary']['normal'])
        novel = result['novel_development']
        self.assertEqual(novel['candidate_epoch'], 8)
        self.assertEqual(novel['candidate_sha256_short'], 'a' * 12)
        self.assertEqual(novel['candidate']['completed_episodes'], 48)
        self.assertEqual([row['name'] for row in novel['by_palette']], ['cool_bright'])
        self.assertNotIn('/secret', json.dumps(result))
        self.assertNotIn('a' * 64, json.dumps(result))

    def test_novel_partial_counts_and_untrusted_proofs_are_not_complete_results(self):
        from drone_nav.dashboard import novel_development
        report = self.novel_report()
        report['candidate']['completed_episodes'] = 12
        self.assertIsNone(novel_development(report))
        report['status'] = 'partial'
        result = novel_development(report)
        self.assertEqual(result['status'], 'partial')
        self.assertEqual(result['candidate']['completed_episodes'], 12)
        self.assertEqual(result['parent']['completed_episodes'], 48)
        for changes in ({'evaluation_role': 'held_out'}, {'scene_suite': '/secret/suite'},
                        {'verification_status': 'pending'}, {'source_unchanged': False},
                        {'checkpoint_unchanged': False}, {'frozen_parent_unchanged': False},
                        {'requested_episodes': True}, {'requested_episodes': 40}, {'status': 'running'}):
            self.assertIsNone(novel_development(dict(report, **changes)))
        for field, value in (('epoch', '/secret'), ('epoch', True), ('checkpoint_sha256', '/secret'),
                             ('success', float('nan')), ('collision', float('inf')),
                             ('timeout', -1), ('completed_episodes', 49), ('completed_episodes', True)):
            candidate = dict(report['candidate'], **{field: value})
            self.assertIsNone(novel_development(dict(report, candidate=candidate)))

    def test_novel_results_use_safe_current_run_file_and_recovery_contract(self):
        from drone_nav.dashboard import ACTION_TEMPORAL_CONTRACTS
        self.write('experiment.json', {'model_contract': next(iter(ACTION_TEMPORAL_CONTRACTS))})
        outside = Path(self.tmp.name) / 'private.json'
        outside.write_text(json.dumps(self.novel_report()))
        (self.root / 'novel-development.json').symlink_to(outside)
        self.assertIsNone(snapshot(self.root)['runs'][0]['novel_development'])
        (self.root / 'novel-development.json').unlink()
        self.write('novel-development.json', self.novel_report())
        self.write('experiment.json', {'model_contract': PLANNER_CONTRACT})
        self.assertIsNone(snapshot(self.root)['runs'][0]['novel_development'])

    def test_novel_validation_best_keeps_its_own_checkpoint_and_completion(self):
        from drone_nav.dashboard import novel_development
        report = self.novel_report()
        report['validation_best'] = dict(report['candidate'], epoch=3, checkpoint_sha256='b' * 64,
                                         success=.5, path='/secret/old-best')
        result = novel_development(report)
        self.assertEqual(result['candidate_epoch'], 8)
        self.assertEqual(result['candidate']['success'], .75)
        self.assertEqual(result['validation_best']['epoch'], 3)
        self.assertEqual(result['validation_best']['sha256_short'], 'b' * 12)
        self.assertEqual(result['validation_best']['success'], .5)
        self.assertNotIn('/secret', json.dumps(result))
        report['validation_best']['completed_episodes'] = 12
        self.assertIsNone(novel_development(report))
        report['status'] = 'partial'
        self.assertEqual(novel_development(report)['validation_best']['completed_episodes'], 12)
        report['validation_best']['checkpoint_sha256'] = '/secret'
        self.assertIsNone(novel_development(report))

    @unittest.skipUnless(shutil.which('node'), 'Node is optional for executing dashboard JavaScript')
    def test_novel_render_names_suite_checkpoint_development_and_partial_coverage(self):
        from drone_nav.dashboard import novel_development
        script = HTML.split('<script>', 1)[1].split('</script>', 1)[0].split('refresh();setInterval', 1)[0]
        harness = r'''
const document={createElement:tag=>({tag,style:{},children:[],append(child){this.children.push(child)}})};
'''
        report = self.novel_report()
        report['status'] = 'partial'
        report['candidate']['completed_episodes'] = 12
        report['by_palette']['cool_bright']['candidate']['completed_episodes'] = 4
        report['validation_best'] = dict(report['candidate'], epoch=3, checkpoint_sha256='b' * 64,
                                         completed_episodes=48)
        harness += script + '\nconst root=document.createElement("div");novelDevelopment(root,' + json.dumps(novel_development(report)) + ');' + r'''
function texts(node){return [node.textContent,...node.children.flatMap(texts)].filter(value=>value!==undefined)}
console.log(JSON.stringify({texts:texts(root),collapsed:root.children[0].children.filter(node=>node.tag==='details').map(node=>!!node.open)}));
'''
        rendered = json.loads(subprocess.run([shutil.which('node'), '-e', harness], text=True,
                             capture_output=True, check=True).stdout)
        text = ' '.join(rendered['texts'])
        for expected in ('New scene development', 'novel48-layout-color-v1', 'development evidence',
                         'epoch 8', 'checkpoint aaaaaaaaaaaa', 'Partial', 'memory 12/48', 'parent 48/48',
                         'Success', 'Collision', 'Out of bounds', 'Timeout', 'Latest memory by appearance', 'orchard rows',
                         'Validation best · epoch 3 · checkpoint bbbbbbbbbbbb', 'Memory (validation best)'):
            self.assertIn(expected, text)
        self.assertNotIn('Fresh held-out', text)
        self.assertEqual(rendered['collapsed'], [False, False])

    def test_training_and_experiment_keep_only_public_fields(self):
        self.write('experiment.json', {'status': 'running', 'config': {'nas': '/secret'},
            'phases': [{'name': 'warm', 'status': 'running', 'command': ['/secret']}]})
        self.write('warm/heartbeat.json', {'epoch': 3, 'checkpoint': '/secret', 'device': 'mps'})
        (self.root / 'warm/metrics.jsonl').write_text(
            '{"epoch": 1, "train_mse": 0.2, "eval_mse": 0.3}\n'
            '{"epoch": 2, "eval_mse": NaN, "path": "/secret"}\n{"partial":')
        result = snapshot(self.root)
        self.assertEqual(len(result['runs']), 2)
        self.assertNotIn('/secret', json.dumps(result))
        self.assertIn('unverified', result['runs'][0]['status'])
        warm = result['runs'][1]
        self.assertEqual(warm['metrics'][0]['eval_mse'], .3)
        self.assertEqual(warm['metrics'][1], {'epoch': 2})
        self.assertEqual(warm['heartbeat'], {'epoch': 3})

    def test_terminal_status_and_all_evaluation_modes(self):
        self.write('experiment.json', {'status': 'complete'})
        self.write('evaluation.json', {'checkpoint': '/secret', 'summary': {
            'normal': {'success': .8, 'collision': .1, 'secret': '/secret'},
            'blank': {'success': .2}, 'shuffle': {'success': .3}}})
        result = snapshot(self.root)['runs'][0]
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(set(result['evaluations']['evaluation']), {'normal', 'blank', 'shuffle'})
        self.assertNotIn('/secret', json.dumps(result))

    def test_guarded_and_bounded_stops_are_not_reported_as_activity(self):
        for status in ('memory_guard', 'epoch_budget', 'update_budget'):
            self.write('experiment.json', {'status': status, 'error': '/secret/local/path'})
            result = snapshot(self.root)['runs'][0]
            self.assertEqual(result['status'], status)
            self.assertNotIn('/secret', json.dumps(result))

    def test_planner_distance_is_3d_rmse_not_accuracy(self):
        self.write('experiment.json', {'status': 'running', 'model_contract': PLANNER_CONTRACT,
                                      'completed_epochs': 2, 'requested_epochs': 100})
        (self.root / 'metrics.jsonl').write_text(
            '{"epoch": 2, "train_mse": 0.0003, "eval_mse": 0.0012}\n'
            '{"epoch": 3, "train_mse": -1, "eval_mse": NaN}\n')
        run = snapshot(self.root)['runs'][0]
        self.assertAlmostEqual(run['metrics'][0]['train_waypoint_rmse_cm'], 3)
        self.assertAlmostEqual(run['metrics'][0]['eval_waypoint_rmse_cm'], 6)
        self.assertNotIn('train_waypoint_rmse_cm', run['metrics'][1])
        self.assertNotIn('eval_waypoint_rmse_cm', run['metrics'][1])
        self.assertIsNone(run['flight_scores'])
        self.assertEqual(run['progress'], {'completed_epochs': 2, 'requested_epochs': 100})

    def test_flight_cards_require_completed_learned_evaluation(self):
        self.write('experiment.json', {'model_contract': PLANNER_CONTRACT})
        report = {'model_contract': PLANNER_CONTRACT, 'status': 'complete',
                  'evaluation_kind': 'simulator_learned_policy_replay',
                  'summary': {'normal': {'success': .5, 'collision': .25, 'completed_episodes': 4}}}
        self.write('evaluation.json', report)
        self.assertEqual(snapshot(self.root)['runs'][0]['flight_scores'], report['summary']['normal'])
        for changes in ({'status': 'partial'}, {'evaluation_kind': 'simulator_teacher_preview'},
                        {'model_contract': 'legacy'}, {'summary': {'normal': {'success': 1, 'collision': 0, 'completed_episodes': 0}}}):
            self.write('evaluation.json', dict(report, **changes))
            self.assertIsNone(snapshot(self.root)['runs'][0]['flight_scores'])

    def test_last_completed_evaluation_identity_comes_only_from_report(self):
        self.write('experiment.json', {'model_contract': PLANNER_CONTRACT, 'completed_epochs': 8})
        (self.root / 'metrics.jsonl').write_text('{"epoch":8,"eval_mse":0.01}\n')
        report = {'model_contract': PLANNER_CONTRACT, 'status': 'complete',
                  'evaluation_kind': 'simulator_learned_policy_replay', 'scene_suite': 'diverse20-v1',
                  'checkpoint_sha256': '9161f64e76cd' + '0' * 52, 'checkpoint': '/secret/epoch3.pt',
                  'summary': {'normal': {'success': .575, 'collision': .125, 'completed_episodes': 40}}}
        self.write('evaluation.json', report)
        run = snapshot(self.root)['runs'][0]
        self.assertEqual(run['flight_evaluation_identity'],
                         {'scene_suite': 'diverse20-v1', 'checkpoint_sha256_short': '9161f64e76cd'})
        self.assertNotIn('epoch', run['flight_evaluation_identity'])
        self.assertNotIn('/secret', json.dumps(run))
        self.assertIn('Last completed evaluation', HTML)
        self.assertNotIn('flights with the evaluated checkpoint', HTML)
        self.write('evaluation.json', dict(report, scene_suite='/secret/suite', checkpoint_sha256='/secret/model'))
        self.assertEqual(snapshot(self.root)['runs'][0]['flight_evaluation_identity'],
                         {'scene_suite': 'unspecified', 'checkpoint_sha256_short': None})

    def test_temporal_scores_use_same_units_and_matching_contract(self):
        from drone_nav.dashboard import TEMPORAL_CONTRACT
        self.write('experiment.json', {'model_contract': TEMPORAL_CONTRACT})
        (self.root / 'metrics.jsonl').write_text('{"epoch": 1, "eval_mse": 0.0012}\n')
        report = {'model_contract': TEMPORAL_CONTRACT, 'status': 'complete',
                  'evaluation_kind': 'simulator_learned_temporal_policy_replay', 'evaluation_role': 'development',
                  'summary': {'normal': {'success': .5, 'collision': .25, 'completed_episodes': 4}}}
        self.write('evaluation.json', report)
        run = snapshot(self.root)['runs'][0]
        self.assertAlmostEqual(run['metrics'][0]['eval_waypoint_rmse_cm'], 6)
        self.assertEqual(run['flight_scores'], report['summary']['normal'])
        self.assertEqual(run['flight_evaluation_role'], 'development')
        self.write('evaluation.json', dict(report, model_contract=PLANNER_CONTRACT))
        self.assertIsNone(snapshot(self.root)['runs'][0]['flight_scores'])

    def test_recovery_contracts_separate_objective_teacher_error_and_anchor_drift(self):
        from drone_nav.dashboard import ACTION_TEMPORAL_CONTRACTS, RECOVERY_EVALUATION_KIND
        for contract in ACTION_TEMPORAL_CONTRACTS:
            self.write('experiment.json', {'model_contract': contract, 'status': 'epoch_budget'})
            metric = {'epoch': 5, 'train_mse': 9, 'eval_mse': 9, 'validation_objective': .00075,
                      'training_sources': {
                          'anchor': {'samples': 3, 'objective': .0003, 'supervision_mse': .000075,
                                     'parent_deviation_mse': .000075, 'path': '/secret/anchor'},
                          'dagger': {'samples': 1, 'objective': .0012, 'supervision_mse': .0003,
                                     'parent_deviation_mse': .8}, 'untrusted/secret': {'objective': 9}},
                      'validation_sources': {
                          'anchor': {'samples': 2, 'objective': .0003, 'parent_deviation_mse': .0003},
                          'dagger': {'samples': 2, 'objective': .0012, 'supervision_mse': .0012}},
                      'checkpoint': '/secret/model.pt'}
            (self.root / 'metrics.jsonl').write_text(json.dumps(metric) + '\n')
            report = {'model_contract': contract, 'status': 'complete', 'evaluation_role': 'development',
                      'evaluation_kind': RECOVERY_EVALUATION_KIND, 'verification_status': 'verified',
                      'checkpoint_unchanged': True, 'source_unchanged': True, 'frozen_parent_unchanged': True,
                      'summary': {'normal': {'success': .75, 'collision': .1, 'completed_episodes': 20},
                                  'short_context16': {'success': .6}, 'action_zero': {'success': .5}}}
            self.write('evaluation.json', report)
            run = snapshot(self.root)['runs'][0]
            self.assertTrue(run['is_waypoint_planner'])
            self.assertTrue(run['is_recovery_planner'])
            values = run['metrics'][0]
            self.assertAlmostEqual(values['train_objective'], .000525)
            self.assertAlmostEqual(values['eval_objective'], .00075)
            self.assertAlmostEqual(values['train_dagger_waypoint_rmse_cm'], 3)
            self.assertAlmostEqual(values['eval_dagger_waypoint_rmse_cm'], 6)
            self.assertAlmostEqual(values['train_anchor_drift_cm'], 1.5)
            self.assertAlmostEqual(values['eval_anchor_drift_cm'], 3)
            self.assertNotIn('train_waypoint_rmse_cm', values)
            self.assertNotIn('train_mse', values)
            self.assertEqual(run['flight_scores'], report['summary']['normal'])
            self.assertEqual(set(run['evaluations']['evaluation']), {'normal', 'short_context16', 'action_zero'})
            self.assertNotIn('/secret', json.dumps(run))

    def test_recovery_explicit_objective_and_invalid_nested_fields_are_safe(self):
        from drone_nav.dashboard import ACTION_TEMPORAL_CONTRACTS
        self.write('experiment.json', {'model_contract': next(iter(ACTION_TEMPORAL_CONTRACTS))})
        metric = {'epoch': 1, 'training_objective': .02, 'validation_objective': .03,
                  'training_sources': {'anchor': {'samples': 2, 'objective': .1, 'parent_deviation_mse': -1},
                                       'dagger': {'samples': 2, 'objective': .2, 'supervision_mse': float('nan')}},
                  'validation_sources': ['malformed/secret']}
        (self.root / 'metrics.jsonl').write_text(json.dumps(metric) + '\n')
        values = snapshot(self.root)['runs'][0]['metrics'][0]
        self.assertEqual(values, {'epoch': 1, 'train_objective': .02, 'eval_objective': .03})
        for bad in (True, float('nan'), float('inf'), -1, 10 ** 400, '/secret'):
            (self.root / 'metrics.jsonl').write_text(json.dumps({'epoch': 2, 'training_objective': bad,
                        'validation_objective': bad, 'training_sources': None,
                        'validation_sources': {'dagger': {'supervision_mse': bad}}}) + '\n')
            self.assertEqual(snapshot(self.root)['runs'][0]['metrics'][0], {'epoch': 2})

    def test_retention_and_actual_action_dagger_drift_are_distinct_from_legacy_anchors(self):
        from drone_nav.dashboard import ACTION_TEMPORAL_CONTRACTS
        self.write('experiment.json', {'model_contract': next(iter(ACTION_TEMPORAL_CONTRACTS))})
        metric = {'epoch': 1, 'validation_objective': .05,
                  'training_sources': {
                      'anchor': {'samples': 2, 'objective': .01, 'parent_deviation_mse': .000075},
                      'retention': {'samples': 2, 'objective': .03, 'parent_deviation_mse': .0003,
                                    'raw_manifest': '/secret/retention-manifest.json'},
                      'dagger': {'samples': 4, 'objective': .06, 'supervision_mse': .000075,
                                 'parent_deviation_mse': .0012}},
                  'validation_sources': {
                      'anchor': {'samples': 2, 'parent_deviation_mse': .0003},
                      'dagger': {'samples': 2, 'supervision_mse': .0003, 'parent_deviation_mse': .0048},
                      'retention': {'samples': 2, 'parent_deviation_mse': .03}}}
        (self.root / 'metrics.jsonl').write_text(json.dumps(metric) + '\n')
        run = snapshot(self.root)['runs'][0]
        values = run['metrics'][0]
        self.assertAlmostEqual(values['train_objective'], .04)
        self.assertAlmostEqual(values['train_anchor_drift_cm'], 1.5)
        self.assertAlmostEqual(values['train_retention_drift_cm'], 3)
        self.assertAlmostEqual(values['train_dagger_waypoint_rmse_cm'], 1.5)
        self.assertAlmostEqual(values['train_dagger_parent_drift_cm'], 6)
        self.assertAlmostEqual(values['eval_dagger_parent_drift_cm'], 12)
        self.assertNotIn('eval_retention_drift_cm', values)
        self.assertNotIn('/secret', json.dumps(run))
        # A malformed retention group cannot silently disappear from an inferred
        # three-source training objective, or become a zero-drift observation.
        metric['training_sources']['retention'] = '/secret'
        (self.root / 'metrics.jsonl').write_text(json.dumps(metric) + '\n')
        values = snapshot(self.root)['runs'][0]['metrics'][0]
        self.assertNotIn('train_objective', values)
        self.assertNotIn('train_retention_drift_cm', values)

    @unittest.skipUnless(shutil.which('node'), 'Node is optional for executing dashboard JavaScript')
    def test_retention_render_has_separate_dagger_and_training_only_retention_curves(self):
        script = HTML.split('<script>', 1)[1].split('</script>', 1)[0].split('refresh();setInterval', 1)[0]
        harness = r'''
const document={createElement:tag=>({tag,style:{},children:[],append(child){this.children.push(child)}})};
'''
        harness += script + r'''
const root=document.createElement('div');const plots=[],legends=[];
plot=(parent,rows,keys,unit)=>plots.push({keys,unit});legend=(parent,names)=>legends.push(names);
recoveryCharts(root,[{epoch:1,train_dagger_waypoint_rmse_cm:1.5,eval_dagger_waypoint_rmse_cm:3,
 train_anchor_drift_cm:1.5,eval_anchor_drift_cm:3,train_dagger_parent_drift_cm:6,
 eval_dagger_parent_drift_cm:12,train_retention_drift_cm:3}]);
function texts(node){return [node.textContent,...node.children.flatMap(texts)].filter(value=>value!==undefined)}
console.log(JSON.stringify({texts:texts(root),plots,legends}));
'''
        result = subprocess.run([shutil.which('node'), '-e', harness], text=True, capture_output=True, check=True)
        rendered = json.loads(result.stdout)
        self.assertIn('DAgger drift from parent', rendered['texts'])
        self.assertIn('Successful-flight retention drift', rendered['texts'])
        self.assertIn('Frozen-parent anchor drift', rendered['texts'])
        self.assertEqual(rendered['plots'][-2]['keys'], ['train_dagger_parent_drift_cm', 'eval_dagger_parent_drift_cm'])
        self.assertEqual(rendered['plots'][-1]['keys'], ['train_retention_drift_cm'])
        self.assertEqual(rendered['legends'][-1], ['Training'])

    def test_recovery_flight_cards_require_verified_complete_normal_evaluation(self):
        from drone_nav.dashboard import ACTION_TEMPORAL_CONTRACTS, RECOVERY_EVALUATION_KIND
        contract = next(iter(ACTION_TEMPORAL_CONTRACTS))
        self.write('experiment.json', {'model_contract': contract})
        report = {'model_contract': contract, 'status': 'complete', 'evaluation_kind': RECOVERY_EVALUATION_KIND,
                  'verification_status': 'verified', 'checkpoint_unchanged': True, 'source_unchanged': True,
                  'frozen_parent_unchanged': True,
                  'summary': {'normal': {'success': 1, 'collision': 0, 'completed_episodes': 20},
                              'action_zero': {'success': 0, 'collision': 1, 'completed_episodes': 20}}}
        for changes in ({'status': 'partial'}, {'verification_status': 'pending'},
                        {'checkpoint_unchanged': False}, {'source_unchanged': False},
                        {'frozen_parent_unchanged': False}, {'evaluation_kind': 'simulator_learned_policy_replay'},
                        {'model_contract': PLANNER_CONTRACT}, {'model_contract': []}):
            self.write('evaluation.json', dict(report, **changes))
            self.assertIsNone(snapshot(self.root)['runs'][0]['flight_scores'])
        self.write('evaluation.json', report)
        self.assertEqual(snapshot(self.root)['runs'][0]['flight_scores'], report['summary']['normal'])

    @unittest.skipUnless(shutil.which('node'), 'Node is optional for executing dashboard JavaScript')
    def test_recovery_render_uses_objective_and_two_distinct_distance_charts(self):
        script = HTML.split('<script>', 1)[1].split('</script>', 1)[0].split('refresh();setInterval', 1)[0]
        harness = r'''
const root={children:[],replaceChildren(){this.children=[]},append(child){this.children.push(child)}};
const document={getElementById:()=>root,createTextNode:text=>({textContent:text,children:[]}),createElement:tag=>({tag,style:{},children:[],append(child){this.children.push(child)},setAttribute(){}})};
'''
        harness += script + r'''
let calls=[];plot=(parent,rows,keys,unit)=>{calls.push({keys,unit})};
function texts(node){return [node.textContent,...node.children.flatMap(texts)].filter(value=>value!==undefined)}
const run={name:'current',status:'epoch_budget',updated_seconds_ago:1,progress:{completed_epochs:5,requested_epochs:50},
 is_waypoint_planner:true,is_recovery_planner:true,flight_scores:null,candidate_comparisons:[],metrics:[{epoch:5,
 train_objective:.02,eval_objective:.03,train_dagger_waypoint_rmse_cm:3,eval_dagger_waypoint_rmse_cm:6,
 train_anchor_drift_cm:1.5,eval_anchor_drift_cm:3}]};
render({runs:[run],process_status:'unverified'});
const recovery={texts:texts(root),calls};calls=[];
render({runs:[{...run,is_recovery_planner:false,metrics:[{epoch:5,train_mse:.0003,eval_mse:.0012,train_waypoint_rmse_cm:3,eval_waypoint_rmse_cm:6}]}],process_status:'unverified'});
console.log(JSON.stringify({recovery,legacy:{texts:texts(root),calls}}));
'''
        result = subprocess.run([shutil.which('node'), '-e', harness], text=True, capture_output=True, check=True)
        rendered = json.loads(result.stdout)
        recovery = rendered['recovery']
        self.assertIn('Training objective', recovery['texts'])
        self.assertIn('Validation objective', recovery['texts'])
        self.assertIn('DAgger teacher waypoint error', recovery['texts'])
        self.assertIn('Frozen-parent anchor drift', recovery['texts'])
        self.assertEqual([call['keys'] for call in recovery['calls']], [
            ['train_objective', 'eval_objective'],
            ['train_dagger_waypoint_rmse_cm', 'eval_dagger_waypoint_rmse_cm'],
            ['train_anchor_drift_cm', 'eval_anchor_drift_cm']])
        self.assertNotIn('Training waypoint error', recovery['texts'])
        self.assertNotIn('accuracy', ' '.join(recovery['texts']).lower())
        self.assertIn('Training waypoint error', rendered['legacy']['texts'])
        self.assertEqual([call['keys'] for call in rendered['legacy']['calls']],
                         [['train_mse', 'eval_mse'], ['train_waypoint_rmse_cm', 'eval_waypoint_rmse_cm']])

    def test_candidate_comparisons_keep_only_valid_rates_and_do_not_replace_flight_cards(self):
        self.write('experiment.json', {'model_contract': PLANNER_CONTRACT})
        normal = {'success': .5, 'collision': .25, 'completed_episodes': 4}
        self.write('evaluation.json', {'model_contract': PLANNER_CONTRACT, 'status': 'complete',
                   'evaluation_kind': 'simulator_learned_policy_replay', 'summary': {'normal': normal}})
        row = {'name': 'parent', 'completed_episodes': 20, 'success': .75,
               'collision': .15, 'out_of_bounds': .1, 'timeout': 0,
               'checkpoint': '/private/checkpoints/secret.pt', 'source': '<script>secret</script>'}
        self.write('candidate-comparison.json', {'evaluations': [
            {'evaluation_role': 'held_out', 'path': '/secret/heldout', 'candidates': [dict(row, name='edited')]},
            {'evaluation_role': 'development', 'candidates': [dict(row, name='memory_reset'), row,
                dict(row, name='memory'), dict(row, name='unknown/secret'),
                dict(row, name=['parent']), dict(row, name='edited', completed_episodes=0)]}]})
        run = snapshot(self.root)['runs'][0]
        self.assertEqual(run['flight_scores'], normal)
        groups = run['candidate_comparisons']
        self.assertEqual([group['evaluation_role'] for group in groups], ['development', 'held_out'])
        self.assertEqual([candidate['name'] for candidate in groups[0]['candidates']], ['parent', 'memory', 'memory_reset'])
        self.assertEqual(groups[1]['candidates'][0]['name'], 'edited')
        self.assertEqual(set(groups[0]['candidates'][0]), {'name', 'completed_episodes', 'success', 'collision', 'out_of_bounds', 'timeout'})
        self.assertNotIn('secret', json.dumps(run))
        self.assertNotIn('<script>', json.dumps(run))

    def test_candidate_comparison_malformed_rows_are_ignored(self):
        self.write('experiment.json', {'model_contract': PLANNER_CONTRACT})
        row = {'name': 'memory', 'completed_episodes': 20, 'success': .75, 'collision': .15, 'out_of_bounds': .1}
        invalid = [None, [], 'bad', dict(row, completed_episodes=True), dict(row, completed_episodes=.5),
                   dict(row, completed_episodes=10 ** 400), dict(row, success=float('nan')),
                   dict(row, success=float('inf')), dict(row, success=-.01), dict(row, collision=1.01),
                   dict(row, out_of_bounds='0'), dict(row, timeout=float('nan')), dict(row, timeout=2)]
        self.write('candidate-comparison.json', {'evaluations': [None, {},
                   {'evaluation_role': ['development'], 'candidates': [row]},
                   {'evaluation_role': '/secret', 'candidates': [row]},
                   {'evaluation_role': 'development', 'candidates': invalid}]})
        self.assertEqual(snapshot(self.root)['runs'][0]['candidate_comparisons'], [])
        self.write('candidate-comparison.json', {'evaluations': {'development': [row]}})
        self.assertEqual(snapshot(self.root)['runs'][0]['candidate_comparisons'], [])
        # Timeout is optional; absent values remain absent in the public row.
        self.write('candidate-comparison.json', {'evaluations': [{'evaluation_role': 'development', 'candidates': [row]}]})
        self.assertEqual(snapshot(self.root)['runs'][0]['candidate_comparisons'][0]['candidates'], [row])

    def test_candidate_comparison_rejects_external_file_and_has_static_table_columns(self):
        self.write('experiment.json', {'model_contract': PLANNER_CONTRACT})
        outside = Path(self.tmp.name) / 'private-comparison.json'
        outside.write_text(json.dumps({'evaluations': [{'evaluation_role': 'held_out', 'candidates': [
            {'name': 'parent', 'completed_episodes': 20, 'success': 1, 'collision': 0, 'out_of_bounds': 0}]}]}))
        (self.root / 'candidate-comparison.json').symlink_to(outside)
        self.assertEqual(snapshot(self.root)['runs'][0]['candidate_comparisons'], [])
        self.assertIn('Development comparison', HTML)
        self.assertIn('Fresh held-out comparison', HTML)
        self.assertIn("['Candidate','Flights','Success','Collision','Out of bounds','Timeout']", HTML)
        self.assertIn('comparisonTables(box,run.candidate_comparisons)', HTML)
        self.assertNotIn('innerHTML', HTML)

    def test_edited_candidate_scale_is_optional_numeric_bounded_and_allowlisted(self):
        self.write('experiment.json', {'model_contract': PLANNER_CONTRACT})
        row = {'name': 'edited', 'completed_episodes': 20, 'success': .75,
               'collision': .15, 'out_of_bounds': .1}
        for scale in (0, .1, .5, 1):
            self.write('candidate-comparison.json', {'evaluations': [{'evaluation_role': 'held_out',
                       'candidates': [dict(row, residual_scale=scale, checkpoint='/secret/winner.pt')]}]})
            actual = snapshot(self.root)['runs'][0]['candidate_comparisons'][0]['candidates'][0]
            self.assertEqual(actual, dict(row, residual_scale=scale))
        for scale in (True, '0.1', '/secret', {'path': '/secret'}, -.1, 1.01, float('nan'), float('inf')):
            self.write('candidate-comparison.json', {'evaluations': [{'evaluation_role': 'held_out',
                       'candidates': [dict(row, residual_scale=scale)]}]})
            actual = snapshot(self.root)['runs'][0]['candidate_comparisons'][0]['candidates'][0]
            self.assertEqual(actual, row)
            self.assertNotIn('/secret', json.dumps(actual))
        for name in ('parent', 'memory', 'memory_reset'):
            self.write('candidate-comparison.json', {'evaluations': [{'evaluation_role': 'development',
                       'candidates': [dict(row, name=name, residual_scale=.1)]}]})
            actual = snapshot(self.root)['runs'][0]['candidate_comparisons'][0]['candidates'][0]
            self.assertEqual(actual, dict(row, name=name))

    @unittest.skipUnless(shutil.which('node'), 'Node is optional for executing dashboard JavaScript')
    def test_comparison_table_renders_edit_strength_and_preserves_legacy_label(self):
        # Execute the actual table renderer with a minimal DOM, including its
        # textContent assignments, rather than duplicating label formatting.
        script = HTML.split('<script>', 1)[1].split('</script>', 1)[0]
        script = script.split('refresh();setInterval', 1)[0]
        harness = r'''
const document={createElement:tag=>({tag,style:{},children:[],append(child){this.children.push(child)}})};
'''
        harness += script + r'''
const labels=[];
function texts(node){return [node.textContent,...node.children.flatMap(texts)].filter(v=>v!==undefined)}
for(let scale of [.1,.5,undefined]){
 const root=document.createElement('div');
 comparisonTables(root,[{evaluation_role:'held_out',candidates:[{name:'edited',residual_scale:scale,completed_episodes:20,success:.75,collision:.15,out_of_bounds:.1}]}]);
 labels.push(texts(root));
}
console.log(JSON.stringify(labels));
'''
        result = subprocess.run([shutil.which('node'), '-e', harness], text=True, capture_output=True, check=True)
        rendered = json.loads(result.stdout)
        self.assertIn('Edited memory (10% correction)', rendered[0])
        self.assertIn('Edited memory (50% correction)', rendered[1])
        self.assertIn('Memory (edited)', rendered[2])
        for table in rendered:
            self.assertIn('Fresh held-out comparison', table)
            self.assertIn('Candidate', table)
            self.assertIn('75%', table)

    def test_traversal_and_external_symlinks_are_rejected(self):
        outside = Path(self.tmp.name) / 'secret.json'
        outside.write_text('{"secret": true}')
        (self.root / 'heartbeat.json').symlink_to(outside)
        for relative in ('../secret.json', str(outside), 'heartbeat.json'):
            with self.assertRaises(ValueError):
                safe_file(self.root, relative)
            self.assertIsNone(read_record(self.root, relative))
        self.assertEqual(snapshot(self.root)['runs'], [])
        (self.root / 'escape').symlink_to(outside.parent, target_is_directory=True)
        self.assertEqual(snapshot(self.root)['runs'], [])

    def test_oversized_numeric_fields_are_ignored(self):
        self.write('heartbeat.json', {'epoch': 10 ** 400, 'batch_offset': 2})
        self.write('evaluation.json', {'summary': {'normal': {'success': 10 ** 400, 'collision': .1}}})
        run = snapshot(self.root)['runs'][0]
        self.assertEqual(run['heartbeat'], {'batch_offset': 2})
        self.assertEqual(run['evaluations']['evaluation']['normal'], {'collision': .1})

    def test_malformed_status_and_phases_are_safe(self):
        self.write('experiment.json', {'status': ['complete'], 'phases': [
            {'name': ['warm'], 'status': ['running']},
            {'name': {'stage': 'final'}, 'status': {'complete': True}},
            None, 'bad phase']})
        run = snapshot(self.root)['runs'][0]
        self.assertIn('unverified', run['status'])
        self.assertEqual(run['phases'], [{'name': 'stage', 'status': 'unknown'}] * 2)
        self.write('experiment.json', {'status': {}, 'phases': 'invalid'})
        self.assertEqual(snapshot(self.root)['runs'][0]['phases'], [])

    def test_bind_address_restriction_applies_to_direct_cli(self):
        for host in ('127.0.0.1', '127.0.0.2', '100.64.0.1', '100.127.255.254'):
            self.assertEqual(validate_host(host), host)
        for host in ('0.0.0.0', '192.168.1.2', '8.8.8.8', '100.128.0.1', '::', '::1', 'example.com'):
            with self.assertRaises(argparse.ArgumentTypeError):
                validate_host(host)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(['--run-root', str(self.root), '--host', host])
            self.assertEqual(error.exception.code, 2)

    def test_http_only_exposes_dashboard_and_snapshot(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.root))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f'http://127.0.0.1:{server.server_port}'
        with urlopen(base + '/api/runs') as response:
            self.assertEqual(json.load(response)['runs'], [])
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
        for path in ('/config.json', '/../secret.json', '/api/runs/extra'):
            with self.assertRaises(HTTPError) as error:
                urlopen(base + path)
            self.assertEqual(error.exception.code, 404)
            error.exception.close()
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(base + '/api/runs', data=b'{}', method='POST'))
        self.assertEqual(error.exception.code, 501)
        error.exception.close()


if __name__ == '__main__':
    unittest.main()
