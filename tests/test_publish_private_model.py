import hashlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location('publish_model', Path(__file__).parents[1] / 'scripts/publish-private-model.py')
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)


class PublishPrivateModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.args = SimpleNamespace(repo='owner/model', create=False, extra=[],
            checkpoint=self.root/'epoch-005.pt', summary=self.root/'summary.json',
            evaluation=self.root/'evaluation.json', route_manifest=self.root/'routes.json',
            card=self.root/'README.md')
        self.args.checkpoint.write_bytes(b'trusted-checkpoint')
        digest = publisher.sha256(self.args.checkpoint)
        flights = [dict(episode_id=f'development-{i:02d}-baseline', seed=i, family=f'family{i}',
                        layout_id=f'{i}:family{i}', scenario='baseline', status='success') for i in range(20)]
        self.evaluation = dict(checkpoint_sha256=digest, epoch=5, complete=True, flights=flights)
        self.write(self.args.evaluation, self.evaluation)
        self.write(self.args.summary, dict(checkpoint_sha256=digest, epoch=5, complete=True, valid=True, flights=20, counts={'success':20}))
        teacher = dict(purpose='consumed-development-plot-reference-only-never-training', source_commit='a'*40, complete=True,
            flights=[dict(f, teacher_used=True, student_autonomous=False) for f in flights])
        self.write(self.root/'teacher-reference-epoch-005.json', teacher)
        (self.root/'routes-epoch-005.png').write_bytes(b'\x89PNG\r\n\x1a\nimage')
        self.manifest = dict(checkpoint_sha256=digest, epoch=5, source_commit='a'*40,
            evaluation_sha256=publisher.sha256(self.args.evaluation),
            evaluation_summary_sha256=publisher.sha256(self.args.summary), plot_file='routes-epoch-005.png',
            plot_sha256=publisher.sha256(self.root/'routes-epoch-005.png'), learned_style='solid',
            baseline_episode_ids=[f['episode_id'] for f in flights],
            teacher_reference=dict(kind='privileged-expert-development-reference', same_scenes=True,
                style='dashed-faded', file='teacher-reference-epoch-005.json', sha256=publisher.sha256(self.root/'teacher-reference-epoch-005.json')))
        self.write(self.args.route_manifest, self.manifest)
        self.args.card.write_text('Repeated development suite; privileged teacher.\n![routes](evaluation/routes-epoch-005.png)')

    def write(self, path, value):
        Path(path).write_text(json.dumps(value))

    def validated(self):
        return publisher.validate(self.args)

    def fake_hub(self, api):
        hub = types.ModuleType('huggingface_hub')
        hub.HfApi = lambda: api
        hub.CommitOperationAdd = lambda **kw: SimpleNamespace(**kw)
        errors = types.ModuleType('huggingface_hub.errors')
        errors.RepositoryNotFoundError = type('RepositoryNotFoundError', (Exception,), {})
        return patch.dict(sys.modules, {'huggingface_hub': hub, 'huggingface_hub.errors': errors})

    def test_matching_evidence_has_only_explicit_artifacts(self):
        (self.root/'.env').write_text('TOKEN=not-selected')
        _, epoch, files = self.validated()
        self.assertEqual(epoch, 5)
        self.assertEqual(len(files), 6)
        self.assertNotIn('.env', files)
        self.assertIn('evaluation/routes-epoch-005.png', files)
        self.assertIn('evaluation/teacher-reference-epoch-005.json', files)

    def test_wrong_checkpoint_missing_plot_or_changed_summary_is_rejected(self):
        self.args.checkpoint.write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            self.validated()
        self.args.checkpoint.write_bytes(b'trusted-checkpoint')
        self.args.summary.write_text(self.args.summary.read_text()+' ')
        with self.assertRaisesRegex(ValueError, 'summary'):
            self.validated()
        self.manifest['evaluation_summary_sha256'] = publisher.sha256(self.args.summary)
        self.write(self.args.route_manifest, self.manifest)
        (self.root/'routes-epoch-005.png').unlink()
        with self.assertRaises(FileNotFoundError):
            self.validated()

    def test_nonportable_teacher_filename_is_rejected(self):
        original = self.root/'teacher-reference-epoch-005.json'
        original.rename(self.root/'teacher.json')
        self.manifest['teacher_reference']['file'] = 'teacher.json'
        self.write(self.args.route_manifest, self.manifest)
        with self.assertRaisesRegex(ValueError, 'canonical teacher'):
            self.validated()

    def test_summary_outcomes_must_match_raw_flights(self):
        summary = publisher.read_json(self.args.summary)
        summary['counts'] = {'success':19, 'collision':1}
        self.write(self.args.summary, summary)
        with self.assertRaisesRegex(ValueError, 'outcome counts'):
            self.validated()

    def test_teacher_scene_mismatch_and_omitted_baseline_rejected(self):
        teacher = publisher.read_json(self.root/'teacher-reference-epoch-005.json')
        teacher['flights'][0]['seed'] = 9999
        self.write(self.root/'teacher-reference-epoch-005.json', teacher)
        self.manifest['teacher_reference']['sha256'] = publisher.sha256(self.root/'teacher-reference-epoch-005.json')
        self.write(self.args.route_manifest, self.manifest)
        with self.assertRaisesRegex(ValueError, 'scene identity'):
            self.validated()
        self.manifest['baseline_episode_ids'].pop()
        self.write(self.args.route_manifest, self.manifest)
        with self.assertRaisesRegex(ValueError, '20 evaluation'):
            self.validated()

    def test_public_or_unknown_privacy_never_commits(self):
        validated = self.validated()
        for private in [False, None]:
            api = Mock()
            api.model_info.return_value = SimpleNamespace(private=private)
            with self.fake_hub(api), self.assertRaisesRegex(ValueError, 'privacy'):
                publisher.publish(self.args, *validated)
            api.create_commit.assert_not_called()
            api.create_repo.assert_not_called()

    def test_existing_checkpoint_cannot_be_replaced(self):
        validated = self.validated()
        api = Mock()
        api.model_info.return_value = SimpleNamespace(private=True, siblings=[
            SimpleNamespace(rfilename='epoch-005.pt', lfs={'sha256': 'different'})])
        with self.fake_hub(api), self.assertRaisesRegex(ValueError, 'replacing'):
            publisher.publish(self.args, *validated)
        api.create_commit.assert_not_called()

    def test_experiment_paths_and_root_index_guard(self):
        self.args.experiment = 'range-c6'
        self.args.index_parent = 'a' * 40
        self.args.index_card = self.root/'index.md'
        self.args.index_card.write_text('![range](experiments/range-c6/evaluation/routes-epoch-005.png)')
        validated = self.validated()
        self.assertIn('experiments/range-c6/epoch-005.pt', validated[2])
        self.assertEqual(validated[2]['README.md'], self.args.index_card)
        api = Mock()
        api.model_info.return_value = SimpleNamespace(private=True, sha='b' * 40)
        with self.fake_hub(api), self.assertRaisesRegex(ValueError, 'parent changed'):
            publisher.publish(self.args, *validated)
        api.create_commit.assert_not_called()
        self.args.experiment = '../escape'
        with self.assertRaisesRegex(ValueError, 'directory name'):
            self.validated()

    def test_existing_versioned_evidence_cannot_be_replaced(self):
        self.args.experiment = 'rgb-c50'
        validated = self.validated()
        api = Mock()
        api.model_info.return_value = SimpleNamespace(private=True, siblings=[
            SimpleNamespace(rfilename='experiments/rgb-c50/README.md', lfs=None, blob_id='different')])
        with self.fake_hub(api), self.assertRaisesRegex(ValueError, 'existing experiment artifact'):
            publisher.publish(self.args, *validated)
        api.create_commit.assert_not_called()

    def test_privacy_change_before_commit_is_rejected(self):
        validated = self.validated()
        api = Mock()
        api.model_info.side_effect = [SimpleNamespace(private=True, siblings=[], sha='base'),
                                     SimpleNamespace(private=False)]
        with self.fake_hub(api), self.assertRaisesRegex(ValueError, 'privacy changed'):
            publisher.publish(self.args, *validated)
        api.create_commit.assert_not_called()

    def test_success_skips_identical_weights_and_verifies_all_remote_blobs(self):
        validated = self.validated()
        digest, _, files = validated
        def remote(name, path):
            data = path.read_bytes()
            return SimpleNamespace(rfilename=name, size=len(data),
                lfs={'sha256': digest} if name == 'epoch-005.pt' else None,
                blob_id=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest())
        before = SimpleNamespace(private=True, sha='base', siblings=[remote('epoch-005.pt', self.args.checkpoint)])
        after = SimpleNamespace(private=True, siblings=[remote(n,p) for n,p in files.items()])
        api = Mock()
        api.model_info.side_effect = [before, SimpleNamespace(private=True), after, SimpleNamespace(private=True)]
        api.create_commit.return_value = SimpleNamespace(oid='new')
        with self.fake_hub(api):
            receipt = publisher.publish(self.args, *validated)
        operations = api.create_commit.call_args.kwargs['operations']
        self.assertNotIn('epoch-005.pt', [o.path_in_repo for o in operations])
        self.assertEqual(api.create_commit.call_args.kwargs['parent_commit'], 'base')
        self.assertEqual(receipt['commit'], 'new')
        self.assertTrue(receipt['private_after_upload'])

    def test_post_upload_privacy_failure_does_not_report_success(self):
        validated = self.validated()
        api = Mock()
        api.model_info.side_effect = [SimpleNamespace(private=True, sha='base', siblings=[]),
            SimpleNamespace(private=True), SimpleNamespace(private=False)]
        api.create_commit.return_value = SimpleNamespace(oid='new')
        with self.fake_hub(api), self.assertRaisesRegex(ValueError, 'Post-publication'):
            publisher.publish(self.args, *validated)


if __name__ == '__main__':
    unittest.main()
