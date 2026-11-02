import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

spec = importlib.util.spec_from_file_location('backup_hf', Path(__file__).parents[1] / 'scripts/backup-hf.py')
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'run-1'
        self.stage = Path(self.tmp.name) / 'staged'
        self.root.mkdir()
        self.stage.mkdir()
        self.write('experiment.json', {'status': 'complete'})
        self.write('selection.json', {'selected_checkpoint': '/original/run-1/warm/best.pt'})
        self.write('evaluation.json', {'checkpoint': '/original/run-1/warm/best.pt', 'summary': {}})
        self.write('warm/config.json', {'epochs': 10})
        (self.root / 'warm/best.pt').write_bytes(b'checkpoint')

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def test_allowlist_checksums_and_content_addressed_prefix(self):
        (self.root / 'raw-data.npz').write_bytes(b'not selected')
        (self.root / '.env').write_text('TOKEN=secret')
        (self.root / 'warm/latest.pt').write_bytes(b'not selected')
        prefix, manifest = backup.prepare(self.root, self.stage)
        names = {item['path'] for item in manifest['files']}
        self.assertEqual(names, {'experiment.json', 'selection.json', 'evaluation.json', 'warm/config.json', 'warm/best.pt'})
        self.assertTrue(prefix.startswith('runs/run-1/'))
        self.assertEqual(len(prefix.rsplit('/', 1)[1]), 64)
        for item in manifest['files']:
            self.assertEqual(item['sha256'], backup.digest(self.stage / item['path']))
        self.assertTrue((self.stage / 'backup-manifest.json').is_file())

    def test_active_runs_and_inconsistent_evaluation_are_rejected(self):
        self.write('experiment.json', {'status': 'running'})
        with self.assertRaisesRegex(ValueError, 'completed'):
            backup.prepare(self.root, self.stage)
        self.write('experiment.json', {'status': 'complete'})
        self.write('evaluation.json', {'checkpoint': '/original/run-1/final/best.pt'})
        with self.assertRaisesRegex(ValueError, 'disagree'):
            backup.prepare(self.root, self.stage)

    def test_symlink_sources_are_rejected(self):
        (self.root / 'warm/best.pt').unlink()
        outside = Path(self.tmp.name) / 'secret'
        outside.write_bytes(b'secret')
        (self.root / 'warm/best.pt').symlink_to(outside)
        with self.assertRaisesRegex(ValueError, 'regular file'):
            backup.prepare(self.root, self.stage)

    def test_privacy_and_immutable_prefix_checked_before_upload(self):
        prefix, manifest = backup.prepare(self.root, self.stage)
        api = Mock()
        api.bucket_info.return_value = SimpleNamespace(private=False)
        with self.assertRaisesRegex(ValueError, 'not private'):
            backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, self.stage)
        api.batch_bucket_files.assert_not_called()
        api.list_bucket_tree.assert_not_called()
        api.bucket_info.return_value = SimpleNamespace(private=True)
        api.list_bucket_tree.return_value = iter([SimpleNamespace(path='existing')])
        with self.assertRaisesRegex(ValueError, 'already exists'):
            backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, self.stage)
        api.batch_bucket_files.assert_not_called()

    def test_manifest_is_last_after_remote_size_verification(self):
        prefix, manifest = backup.prepare(self.root, self.stage)
        api = Mock()
        api.bucket_info.return_value = SimpleNamespace(private=True)
        api.list_bucket_tree.side_effect = [iter([]), iter([
            SimpleNamespace(path=prefix + '/' + item['path'], size=item['bytes']) for item in manifest['files']])]
        backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, self.stage)
        calls = api.batch_bucket_files.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[-1].kwargs['add'][0][1], prefix + '/backup-manifest.json')
        self.assertEqual(api.mock_calls[0][0], 'bucket_info')

    def test_bad_remote_sizes_do_not_publish_completion_manifest(self):
        prefix, manifest = backup.prepare(self.root, self.stage)
        api = Mock()
        api.bucket_info.return_value = SimpleNamespace(private=True)
        api.list_bucket_tree.side_effect = [iter([]), iter([])]
        with self.assertRaisesRegex(ValueError, 'verification failed'):
            backup.upload(api, backup.DEFAULT_BUCKET, prefix, manifest, self.stage)
        self.assertEqual(api.batch_bucket_files.call_count, 1)

    def planner_run(self, checkpoint='best.pt'):
        (self.root / 'selection.json').unlink()
        self.write('experiment.json', {'status': 'complete', 'model_contract': backup.PLANNER_CONTRACT})
        self.write('config.json', {'epochs': 50, 'fine_tune_blocks': 3})
        self.write('manifest.json', {'identity': {'model_contract': backup.PLANNER_CONTRACT}})
        (self.root / 'metrics.jsonl').write_text('{"epoch":50}\n')
        (self.root / checkpoint).write_bytes(b'planner selected checkpoint')
        self.write('evaluation.json', {'checkpoint': '/original/run-1/' + checkpoint,
            'model_contract': backup.PLANNER_CONTRACT, 'status': 'complete',
            'evaluation_kind': 'simulator_learned_policy_replay',
            'checkpoint_sha256': backup.digest(self.root / checkpoint)})

    def test_root_planner_best_includes_only_selected_and_root_metadata(self):
        self.planner_run()
        (self.root / 'latest.pt').write_bytes(b'not selected')
        (self.root / 'dataset.npz').write_bytes(b'not selected')
        _, manifest = backup.prepare(self.root, self.stage)
        self.assertEqual({item['path'] for item in manifest['files']}, {
            'best.pt', 'experiment.json', 'evaluation.json', 'config.json', 'manifest.json', 'metrics.jsonl'})
        self.assertEqual(manifest['selected_checkpoint'], 'best.pt')
        self.assertEqual(manifest['model_contract'], backup.PLANNER_CONTRACT)
        self.assertEqual(manifest['trainer_status'], 'complete')
        self.assertEqual(manifest['evaluation_status'], 'complete')

    def test_root_planner_latest_must_be_the_evaluated_selection(self):
        self.planner_run('latest.pt')
        self.write('selection.json', {'selected_checkpoint': 'latest.pt'})
        _, manifest = backup.prepare(self.root, self.stage)
        self.assertEqual(manifest['selected_checkpoint'], 'latest.pt')
        self.write('selection.json', {'selected_checkpoint': 'best.pt'})
        with self.assertRaisesRegex(ValueError, 'disagree'):
            backup.prepare(self.root, self.stage)

    def test_root_planner_rejects_changed_checkpoint_or_contract(self):
        self.planner_run()
        (self.root / 'best.pt').write_bytes(b'changed after evaluation')
        with self.assertRaisesRegex(ValueError, 'SHA-256 disagrees'):
            backup.prepare(self.root, self.stage)
        self.write('experiment.json', {'status': 'complete', 'model_contract': 'legacy'})
        with self.assertRaisesRegex(ValueError, 'matching planner model contracts'):
            backup.prepare(self.root, self.stage)

    def test_root_planner_rejects_partial_teacher_or_arbitrary_checkpoint(self):
        self.planner_run()
        evaluation = json.loads((self.root / 'evaluation.json').read_text())
        for changes in ({'status': 'partial'}, {'evaluation_kind': 'simulator_teacher_preview'},
                        {'checkpoint_sha256': None}):
            self.write('evaluation.json', {**evaluation, **changes})
            with self.assertRaises(ValueError):
                backup.prepare(self.root, self.stage)
        for path in ('nested/best.pt', '/unrelated/other-run/best.pt', 'arbitrary.pt'):
            self.write('evaluation.json', {**evaluation, 'checkpoint': path})
            with self.assertRaisesRegex(ValueError, 'Only selected'):
                backup.prepare(self.root, self.stage)


if __name__ == '__main__':
    unittest.main()
