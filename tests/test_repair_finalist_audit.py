import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from drone_nav import repair_finalist_audit as audit
from drone_nav.attitude_collection import atomic_json, file_hash
from drone_nav.catalog_collection import camera_metadata
from drone_nav.catalog_replay import LOSS_RECOVERY_CONFIG
from drone_nav.real_slam_model import MAP_PREPROCESSING, MODEL_CONTRACTS
from drone_nav.recovery96_evaluation import OUTCOME_POINTS, evaluation_plan
from drone_nav.repair_evaluation_metrics import FULL60_REGISTRATION, selection_metrics
from drone_nav.scene_suite import DIVERSE_FAMILIES, generate_suite_scene
from drone_nav.scenes import plan_route


def development(checkpoint, epoch, outcomes, engine, ids):
    plan = evaluation_plan()
    rows = [{**case, 'status': outcomes.get(i, 'timeout')} for i, case in enumerate(plan)]
    weight = {'baseline': .7, 'near-goal-overshoot': .15, 'cross-track-late-correction': .15}
    score = sum(weight[row['scenario']] * OUTCOME_POINTS[row['status']] / 20 for row in rows)
    return dict(flights=rows, score_percent=100 * score, checkpoint_sha256=file_hash(checkpoint), epoch=epoch,
                registration=FULL60_REGISTRATION, teacher_used=False, simulator_only=True,
                suite='full', split='development', registered_plan=plan, complete=True,
                outcome_points=OUTCOME_POINTS, map_size=96, model_contract=MODEL_CONTRACTS[96],
                map_preprocessing=MAP_PREPROCESSING[96], route_ids=ids, engine_identity=engine,
                mapper_config=LOSS_RECOVERY_CONFIG, mapper_realtime_target_fps=20, slam_size=448)


def exit_flight(case):
    diagnostic = dict(timestamp=.05, world_position=[0., 0., 1.], success=False, collision=False, goal_hold_steps=0)
    return dict(case, status='exit', trace=[dict(step=0, timestamp=0., tracking_status='tracked', action=[0., 0., 0.],
                                                post_action_privileged_diagnostic=diagnostic)])


class RepairFinalistAuditTest(unittest.TestCase):
    def test_reserved_layouts_are_disjoint_and_statically_traversable(self):
        plan = audit.audit_plan(case['seed'] for case in evaluation_plan())
        self.assertEqual([case['family'] for case in plan], list(DIVERSE_FAMILIES))
        self.assertEqual([case['seed'] for case in plan], list(audit.RESERVED_SEEDS))
        self.assertTrue(all(len(plan_route(generate_suite_scene(case['seed'], case['family']))) > 1 for case in plan))
        with self.assertRaisesRegex(ValueError, 'Held-out seeds'):
            audit.audit_plan([plan[-1]['seed']])

    def test_frozen_tie_break_resume_and_evidence_validation(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            bridge = root / 'bridge'
            vocabulary = root / 'vocabulary'
            parent = root / 'epoch-045.pt'
            parent_evaluation = root / 'evaluation-045.json'
            output = root / 'heldout'
            for path in (bridge, vocabulary, parent):
                path.write_text(path.name)
            engine = dict(bridge_sha256=file_hash(bridge), vocabulary_sha256=file_hash(vocabulary))
            arms = []
            routes = [dict(id=f'dev-{i}', split='development', seed=1860000 + i)
                      for i in range(20)]
            ids = [route['id'] for route in routes]
            atomic_json(parent_evaluation, development(parent, 45, {}, engine, ids))
            for i, name in enumerate(audit.ARM_NAMES):
                arm = root / name
                arm.mkdir()
                arms.append(arm)
                checkpoint = arm / 'epoch-005.pt'
                checkpoint.write_text(name)
                result = development(checkpoint, 5, {0: 'success'} if i in (1, 2) else {}, engine, ids)
                atomic_json(arm / 'evaluation-005.json', result)
                base = dict(arm=name, parent_sha256=file_hash(parent), map_size=96, model_contract=MODEL_CONTRACTS[96])
                atomic_json(arm / 'status.json', dict(base, stage='complete', last_complete_epoch=50, epochs=50,
                                                     device='mps', simulator_only=True))
                atomic_json(arm / 'identity.json', dict(base, catalog_sha256='catalog-sha', stella=engine,
                                                       total_epochs=50, evaluation_every=5,
                                                       camera=camera_metadata(448), mapper_config=LOSS_RECOVERY_CONFIG))
                selection = dict(base, **selection_metrics(result), path=checkpoint.name,
                                 evaluation_path='evaluation-005.json')
                atomic_json(arm / 'best-flight.json', selection)
                for epoch in audit.DEVELOPMENT_EPOCHS:
                    atomic_json(arm / f'selection-{epoch:03d}.json', dict(selection, epoch=epoch))
            args = argparse.Namespace(arm=arms, catalog=root / 'catalog', exclude_catalog=[], output=output,
                                      bridge=bridge, vocabulary=vocabulary, parent=parent,
                                      parent_evaluation=parent_evaluation, wall_seconds=120)
            frozen = output / 'frozen-selection.json'
            calls = []

            def interrupted(model, pending, rows, *unused):
                self.assertTrue(frozen.is_file())
                self.assertEqual(json.loads(frozen.read_bytes())['policies']['finalist']['arm'], 'jitter')
                calls.append([case['episode_id'] for case in pending])
                yield exit_flight(pending[0])
                raise RuntimeError('simulated interruption')

            def resume(model, pending, rows, *unused):
                calls.append([case['episode_id'] for case in pending])
                yield from map(exit_flight, pending)

            with (patch.object(audit, 'strict_mps'), patch.object(audit.torch.mps, 'set_per_process_memory_fraction'),
                  patch.object(audit.torch.mps, 'empty_cache'), patch.object(audit, '_load_policy'),
                  patch.object(audit, 'load_catalog', return_value=('catalog-sha', routes)),
                  patch.object(audit, 'PARENT_SHA256', file_hash(parent)), patch('builtins.print')):
                with patch.object(audit, '_scheduled_flights', side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, 'interruption'):
                        audit.run(args)
                self.assertEqual(json.loads((output / 'summary.json').read_bytes())['counts']['parent']['exit'], 1)
                with patch.object(audit, '_scheduled_flights', side_effect=resume):
                    result = audit.run(args)
                    self.assertEqual([len(call) for call in calls], [20, 19, 20])
                    self.assertNotIn(calls[0][0], calls[1])
                    self.assertTrue(result['complete'])
                    self.assertEqual(result['counts']['parent']['exit'], 20)
                    self.assertEqual(result['counts']['finalist']['exit'], 20)
                    self.assertEqual(result['paired_outcome_matrix']['exit']['exit'], 20)
                    self.assertFalse(result['automatic_promotion'])
                    receipt = arms[-1] / 'selection-050.json'
                    original = receipt.read_bytes()
                    atomic_json(receipt, dict(json.loads(original), selection_key=[20, 0, 60, 0]))
                    with self.assertRaisesRegex(ValueError, 'highest registered development selection'):
                        audit.run(args)
                    receipt.write_bytes(original)
                    path = output / 'parent' / f'{calls[0][0]}.json'
                    invalid = json.loads(path.read_bytes())
                    invalid['flight']['trace'][0]['post_action_privileged_diagnostic']['world_position'] = [1., 0., 1.]
                    atomic_json(path, invalid)
                    with self.assertRaisesRegex(ValueError, 'stopped hold'):
                        audit.run(args)


if __name__ == '__main__':
    unittest.main()
