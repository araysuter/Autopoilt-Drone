"""Durability and scheduling checks for the isolated simulator evaluator, without a GPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from drone_nav import real_slam_async_flights as worker


class AsyncEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.args = SimpleNamespace(root=self.root, arms=worker.ARMS, through_epoch=50, coordinator_pid=None)
        self.calls = []

    def register(self, arm, epoch):
        run = self.root / 'runs' / arm
        job_path, _ = worker.paths(run, epoch)
        job_path.parent.mkdir(parents=True, exist_ok=True)
        base = dict(arm=arm, map_size=96, model_contract='test-stella96', trainer_contract='test-trainer',
                    dataset_contract='test-data', parent_sha256='a' * 64)
        identity = dict(base, manifests={'train': 'test-train'}, catalog_sha256='test-catalog',
                        camera={'width': 224}, stella={'bridge_sha256': 'test-engine'}, mapper_config={},
                        evaluation_job_schema=worker.JOB_SCHEMA, evaluation_execution='asynchronous_checkpoint_jobs',
                        evaluation_every=5, total_epochs=50)
        identity_path = run / 'identity.json'
        worker.write(identity_path, identity)
        pt = run / f'epoch-{epoch:03d}.pt'
        pt.write_bytes(f'{arm} weights at epoch {epoch}'.encode())
        receipt = dict(base, checkpoint_sha256=worker.sha256(pt), epoch=epoch)
        worker.write(pt.with_suffix('.json'), receipt)
        job = dict(receipt, schema=worker.JOB_SCHEMA, registration=worker.REGISTRATION,
                   path=str(pt), run_root=str(run), identity_sha256=worker.sha256(identity_path),
                   receipt_sha256=worker.sha256(pt.with_suffix('.json')), train_manifest_sha256='test-train',
                   **{k: identity[k] for k in ('catalog_sha256', 'camera', 'stella', 'mapper_config')})
        worker.write(job_path, job)
        return run, job_path

    def simulator(self, args, run, job, identity, stage, guard):
        epoch = job['epoch']
        self.calls.append((run.name, epoch))
        guard()
        eval_path = run / f'evaluation-{epoch:03d}.json'
        worker.write(eval_path, dict(checkpoint_sha256=job['checkpoint_sha256'], complete=True))
        selection = run / f'selection-{epoch:03d}.json'
        worker.write(selection, dict(job, evaluation_path=str(eval_path)))
        stage('training_starts')
        monitor = run / f'train-flights-{epoch:03d}.json'
        worker.write(monitor, dict(checkpoint_sha256=job['checkpoint_sha256'], complete=True))
        return dict(evaluation_sha256=worker.sha256(eval_path), selection_sha256=worker.sha256(selection),
                    train_flights_sha256=worker.sha256(monitor))

    def test_all_40_and_noop_restart(self):
        for arm in reversed(worker.ARMS):
            for epoch in range(50, 0, -5):
                self.register(arm, epoch)
        worker.run_queue(self.args, runner=self.simulator)
        self.assertEqual(self.calls, [(arm, e) for e in range(5, 51, 5) for arm in worker.ARMS])
        state = worker.read(self.root / 'async-flights.json')
        self.assertEqual((state['state'], state['completed'], state['total']), ('complete', 40, 40))
        status_path = worker.paths(self.root / 'runs/control', 50)[1]
        sealed = status_path.read_bytes()
        self.calls.clear()
        worker.run_queue(self.args, runner=self.simulator)
        self.assertEqual(self.calls, [])
        self.assertEqual(status_path.read_bytes(), sealed)

    def test_poisoned_slot_does_not_block_and_restart_only_retries_that_slot(self):
        self.args.arms = ['control', 'combined']
        self.args.through_epoch = 10
        for arm in self.args.arms:
            for epoch in (5, 10):
                self.register(arm, epoch)
        def poisoned(args, run, job, *rest):
            if (run.name, job['epoch']) == ('control', 5):
                raise ValueError('invalid registered data')
            return self.simulator(args, run, job, *rest)
        with self.assertRaisesRegex(RuntimeError, 'control/005'):
            worker.run_queue(self.args, runner=poisoned)
        self.assertEqual(self.calls, [('combined', 5), ('control', 10), ('combined', 10)])
        state = worker.read(self.root / 'async-flights.json')
        self.assertEqual((state['state'], state['completed'], state['total']), ('failed', 3, 4))
        self.calls.clear()
        worker.run_queue(self.args, runner=self.simulator)
        self.assertEqual(self.calls, [('control', 5)])
        self.assertEqual(worker.verify_completion(self.root / 'runs/control', 5)['attempt'], 2)

    def test_retry_and_partial_artifact_preservation(self):
        self.args.arms, self.args.through_epoch = ['control'], 5
        run, _ = self.register('control', 5)
        partial = run / 'existing-partial.json'
        def flaky(args, run, job, *rest):
            if not partial.exists():
                partial.write_text('first attempt finished case one')
                raise RuntimeError('Stella stopped')
            self.assertEqual(partial.read_text(), 'first attempt finished case one')
            return self.simulator(args, run, job, *rest)
        worker.run_queue(self.args, runner=flaky, poll_seconds=0, retry_seconds=0)
        self.assertEqual(worker.verify_completion(run, 5)['attempt'], 2)

    def test_refuses_modified_completed_evidence_and_checkpoint(self):
        self.args.arms, self.args.through_epoch = ['control'], 5
        run, job = self.register('control', 5)
        worker.run_queue(self.args, runner=self.simulator)
        for name in ('identity.json', 'epoch-005.json', 'epoch-005.pt', str(job.relative_to(run)),
                     'selection-005.json', 'evaluation-005.json', 'train-flights-005.json'):
            with self.subTest(name=name):
                path = run / name
                original = path.read_bytes()
                path.write_bytes(original + b' ')
                with self.assertRaises(ValueError):
                    worker.verify_completion(run, 5)
                path.write_bytes(original)
        self.assertEqual(worker.verify_completion(run, 5)['state'], 'complete')

    def test_second_worker_cannot_write_same_campaign(self):
        self.args.arms, self.args.through_epoch = ['control'], 5
        run, _ = self.register('control', 5)
        with worker.exclusive(self.root / 'async-flights.lock'):
            with self.assertRaises(BlockingIOError):
                worker.run_queue(self.args, runner=self.simulator)
        self.assertFalse((self.root / 'async-flights.json').exists())
        self.assertFalse(worker.paths(run, 5)[1].exists())

    def test_interrupted_worker_resumes_slot(self):
        self.args.arms, self.args.through_epoch = ['jitter'], 5
        run, _ = self.register('jitter', 5)
        def interrupted(*args):
            raise InterruptedError('coordinator exited')
        with self.assertRaises(InterruptedError):
            worker.run_queue(self.args, runner=interrupted)
        self.assertEqual(worker.read(worker.paths(run, 5)[1])['state'], 'interrupted')
        self.assertEqual(worker.read(self.root / 'async-flights.json')['state'], 'interrupted')
        worker.run_queue(self.args, runner=self.simulator)
        self.assertEqual(worker.verify_completion(run, 5)['attempt'], 2)


if __name__ == '__main__':
    unittest.main()
