"""Evaluate immutable four-arm Stella checkpoints in a separate, bounded MPS process."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time
from types import SimpleNamespace


ARMS = ('control', 'jitter', 'recovery', 'combined')
REGISTRATION = 'stella-full60-recovery96-task-v1'
JOB_SCHEMA = 'stella-repair-full60-job-v1'
WORKER_SCHEMA = 'stella-repair-async-worker-v1'
STATUS_SCHEMA = 'stella-repair-flight-status-v1'
BASE_FIELDS = ('arm', 'map_size', 'model_contract', 'trainer_contract', 'dataset_contract', 'parent_sha256')
HEARTBEAT_SECONDS = 15


def stream_digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(8 << 20), b''):
        checksum.update(block)
    return checksum.hexdigest()


def sha256(path):
    with path.open('rb') as stream:
        return stream_digest(stream)


def read(path):
    return json.loads(path.read_bytes())


def write(path, fields):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(fields, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


@contextmanager
def exclusive(path):
    with path.open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check(fields, expected, artifact):
    for key, value in expected.items():
        if key not in fields or fields[key] != value:
            raise ValueError(f'{artifact} differs in {key}')


def paths(run, epoch):
    directory = run / 'evaluation-jobs'
    return directory / f'epoch-{epoch:03d}.json', directory / f'status-{epoch:03d}.json'


def evaluation_slot(epoch, total_epochs):
    return (type(epoch) is int and total_epochs in (50, 150)
            and 5 <= epoch <= total_epochs and epoch % 5 == 0)


def registered_job(run, epoch):
    job_path, _ = paths(run, epoch)
    job = read(job_path)
    checkpoint = run / f'epoch-{epoch:03d}.pt'
    identity_path = run / 'identity.json'
    receipt_path = checkpoint.with_suffix('.json')
    identity = read(identity_path)
    if (run.name not in ARMS or run.resolve() != run or type(epoch) is not int
            or not evaluation_slot(epoch, identity.get('total_epochs')) or checkpoint.resolve() != checkpoint):
        raise ValueError('Invalid campaign run or checkpoint slot')
    check(job, dict(schema=JOB_SCHEMA, registration=REGISTRATION, epoch=epoch, arm=run.name,
                    path=str(checkpoint), run_root=str(run), identity_sha256=sha256(identity_path),
                    receipt_sha256=sha256(receipt_path)), job_path)
    check(identity, dict(evaluation_job_schema=JOB_SCHEMA, evaluation_execution='asynchronous_checkpoint_jobs',
                         evaluation_every=5), identity_path)
    receipt = read(receipt_path)
    base = {key: identity[key] for key in BASE_FIELDS}
    check(job, {**base, 'checkpoint_sha256': receipt['checkpoint_sha256'],
                'catalog_sha256': identity['catalog_sha256'], 'camera': identity['camera'],
                'mapper_config': identity['mapper_config'], 'stella': identity['stella'],
                'train_manifest_sha256': identity['manifests']['train']}, job_path)
    check(receipt, dict(base, epoch=epoch), receipt_path)
    if not re.fullmatch('[0-9a-f]{64}', job['checkpoint_sha256']):
        raise ValueError('Invalid registered checkpoint digest')
    return job, identity


def selection_file(run, epoch, selection):
    path = Path(selection['evaluation_path'])
    if (path.parent != run or path.resolve() != path or
            not re.fullmatch(rf'evaluation-{epoch:03d}(?:-retry-\d{{3,}})?\.json', path.name)):
        raise ValueError('Selection references an evaluation outside its registered checkpoint slot')
    return path


def verify_completion(run_root: Path, epoch: int) -> dict:
    """Verify the raw immutable evidence hashes sealed after both simulator suites passed."""
    run = Path(run_root).resolve()
    job_path, status_path = paths(run, epoch)
    job, _ = registered_job(run, epoch)
    status = read(status_path)
    selection_path = run / f'selection-{epoch:03d}.json'
    selection = read(selection_path)
    check(selection, {key: job[key] for key in (*BASE_FIELDS, 'epoch', 'checkpoint_sha256', 'path')}, selection_path)
    evaluation_path = selection_file(run, epoch, selection)
    check(status, dict(schema=STATUS_SCHEMA, state='complete', stage='complete', arm=run.name, epoch=epoch,
                       job_sha256=sha256(job_path), checkpoint_sha256=job['checkpoint_sha256'],
                       evaluation_sha256=sha256(evaluation_path), selection_sha256=sha256(selection_path),
                       train_flights_sha256=sha256(run / f'train-flights-{epoch:03d}.json')), status_path)
    if sha256(Path(job['path'])) != job['checkpoint_sha256']:
        raise ValueError('Completed checkpoint differs from registered digest')
    return status


def mps_setup():
    import torch
    from .velocity_training import strict_mps

    strict_mps()
    os.environ['DRONE_FULL60_WORKERS'] = '1'
    torch.set_num_threads(1)
    torch.mps.set_per_process_memory_fraction(.20)


def load_policy(path, checksum, epoch, registered=None):
    import torch
    from .real_slam_model import policy_from_identity

    # Deserialize precisely the object hashed on this descriptor, even across an accidental rename.
    with path.open('rb') as stream:
        if stream_digest(stream) != checksum:
            raise ValueError('Evaluation checkpoint digest differs')
        stat = os.fstat(stream.fileno())
        stream.seek(0)
        saved = torch.load(stream, map_location='cpu', weights_only=False)
        after = path.stat()
        if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError('Checkpoint changed while loading')
    identity = saved['identity']
    if registered is not None and identity != registered:
        raise ValueError('Checkpoint and registered training identity differ')
    model = policy_from_identity(identity)
    check(saved, dict(metadata=model.metadata(), trained=True, epoch=epoch), path)
    for key, expected in model.state_dict().items():
        actual = saved['model'][key]
        if (actual.shape != expected.shape or actual.dtype != expected.dtype or not torch.isfinite(actual).all()
                or (key == 'state_scale' and not torch.equal(expected, actual))):
            raise ValueError(f'Invalid checkpoint tensor {key}')
    model.load_state_dict(saved['model'], strict=True)
    return model.to('mps').eval(), identity


def simulator_inputs(args, identity):
    from .catalog_collection import camera_metadata, load_catalog
    from .catalog_replay import LOSS_RECOVERY_CONFIG
    from .dense_stella import make_profile_slam, verified_mapper

    catalog_sha, routes = load_catalog(args.catalog)
    train_manifest = args.data / 'train' / 'manifest.json'
    camera = camera_metadata(read(train_manifest)['camera']['width'])
    engines = dict(bridge_sha256=sha256(args.bridge), vocabulary_sha256=sha256(args.vocabulary))
    mapper = verified_mapper(identity, getattr(args, 'dense_maps', None))
    if read(train_manifest)['mapper_config'] != LOSS_RECOVERY_CONFIG:
        raise ValueError('Historical archive mapper differs')
    check(identity, dict(catalog_sha256=catalog_sha, stella=engines, mapper_config=mapper,
                         camera=camera), 'registered simulator inputs')
    if sha256(train_manifest) != identity['manifests']['train']:
        raise ValueError('Training monitor manifest changed')
    factory = partial(make_profile_slam, bridge=args.bridge, vocabulary=args.vocabulary, mapper_config=mapper)
    return routes, factory


def run_flights(args, run, job, identity, stage, guard):
    from .real_slam_campaign_training import evaluate_epoch
    from .real_slam_evaluation import _check_completed_row
    from .recovery96_evaluation import evaluation_plan
    from .repair_evaluation_metrics import selection_metrics
    from .repair_train_monitor import evaluate_training_starts
    from .velocity_training import mirror_file

    check(job, {key: str(getattr(args, key)) for key in ('catalog', 'data', 'bridge', 'vocabulary')}, 'worker input paths')
    dense_root = getattr(args, 'dense_maps', None)
    if job.get('dense_maps_path') != (str(dense_root.resolve()) if dense_root else None):
        raise ValueError('Worker dense map input path differs from registration')
    baseline = getattr(args, 'publication_baseline', None)
    if (identity.get('publication_baseline') or {}).get('path') != (str(baseline.resolve()) if baseline else None):
        raise ValueError('Worker publication baseline differs from training registration')
    sources = identity['source_sha256']
    module = Path(__file__).parent
    if sources.get(Path(__file__).name) != sha256(Path(__file__)):
        raise ValueError('Worker source differs from training registration')
    for name, expected in sources.items():
        if Path(name).name != name or sha256(module / name) != expected:
            raise ValueError(f'Registered training or simulator source differs: {name}')
    routes, factory = simulator_inputs(args, identity)
    epoch, checksum = job['epoch'], job['checkpoint_sha256']
    model, _ = load_policy(Path(job['path']), checksum, epoch, identity)
    plan = evaluation_plan('full')
    dev_ids = [r['id'] for r in routes if r['split'] == 'development']

    def verify_result(result):
        check(result, dict(epoch=epoch, checkpoint_sha256=checksum, map_size=model.map_size,
                           model_contract=job['model_contract'], map_preprocessing=model.metadata()['map_preprocessing'],
                           route_ids=dev_ids, engine_identity=job['stella'], mapper_config=job['mapper_config'],
                           mapper_realtime_target_fps=20, slam_size=job['camera']['width']), 'Full60 output')
        metrics = selection_metrics(result)
        if not math.isclose(result['score'] * 100, metrics['historical_score_percent'], abs_tol=1e-8, rel_tol=0):
            raise ValueError('Full60 score differs from registered outcome index')
        for row, case in zip(result['flights'], plan, strict=True):
            guard()
            _check_completed_row(row, case)

    def mirror(path):
        if job['nas']:
            mirror_file(path, Path(job['nas']))

    latest = {key: job[key] for key in (*BASE_FIELDS, 'path', 'epoch', 'checkpoint_sha256')}
    evaluate_epoch(model, routes, run, latest, camera=job['camera'], stella=job['stella'], mapper=job['mapper_config'],
                   factory=factory, guard=guard, mirror=mirror, verify_result=verify_result,
                   physical_selection=baseline is not None)
    stage('training_starts')
    monitor_args = SimpleNamespace(data=args.data, catalog=args.catalog, bridge=args.bridge, vocabulary=args.vocabulary,
                                   output=run, dense_maps=dense_root)
    evaluate_training_starts(model, args=monitor_args, epoch=epoch, checkpoint_sha256=checksum, guard=guard)
    monitor_path = run / f'train-flights-{epoch:03d}.json'
    mirror(monitor_path)
    selection_path = run / f'selection-{epoch:03d}.json'
    return dict(selection_sha256=sha256(selection_path), train_flights_sha256=sha256(monitor_path),
                evaluation_sha256=sha256(selection_file(run, epoch, read(selection_path))))


def check_parent(args):
    if args.coordinator_pid is not None and os.getppid() != args.coordinator_pid:
        raise InterruptedError('Flight evaluator coordinator exited')


def process_job(args, run, epoch, runner, update):
    job_path, status_path = paths(run, epoch)
    with exclusive(job_path.parent / 'worker.lock'):
        prior = read(status_path) if status_path.exists() else {}
        if prior.get('state') == 'complete':
            verify_completion(run, epoch)
            return
        job = read(job_path)
        entry = dict(schema=STATUS_SCHEMA, arm=run.name, epoch=epoch, job_sha256=sha256(job_path),
                     checkpoint_sha256=job.get('checkpoint_sha256'), pid=os.getpid(),
                     attempt=prior.get('attempt', 0) + 1, state='running', stage='full60')
        last_beat = 0.

        def heartbeat(force=False):
            nonlocal last_beat
            check_parent(args)
            if force or time.monotonic() - last_beat >= HEARTBEAT_SECONDS:
                last_beat = time.monotonic()
                entry['updated_unix'] = time.time()
                write(status_path, entry)
                update('running', arm=run.name, epoch=epoch)

        def stage(value):
            entry['stage'] = value
            heartbeat(True)

        try:
            heartbeat(True)
            job, identity = registered_job(run, epoch)
            evidence = runner(args, run, job, identity, stage, heartbeat)
            check_parent(args)
            if sha256(job_path) != entry['job_sha256'] or sha256(Path(job['path'])) != job['checkpoint_sha256']:
                raise ValueError('Registered job or checkpoint changed during evaluation')
            registered_job(run, epoch)
            entry.update(state='complete', stage='complete', updated_unix=time.time(), **evidence)
            write(status_path, entry)
        except BaseException as exc:
            interrupted = isinstance(exc, (KeyboardInterrupt, InterruptedError))
            entry.update(state='interrupted' if interrupted else 'failed', updated_unix=time.time(),
                         error=f'{type(exc).__name__}: {exc}')
            write(status_path, entry)
            raise


def run_queue(args, *, runner=run_flights, poll_seconds=2, retry_seconds=15):
    root = args.root
    expected = [(arm, epoch) for epoch in range(5, args.through_epoch + 1, 5) for arm in args.arms]
    done = set()
    failed = {}
    retry_at = {}
    attempts = {}
    global_path = root / 'async-flights.json'
    current = dict(schema=WORKER_SCHEMA, arms=list(args.arms), through_epoch=args.through_epoch,
                   pid=os.getpid(), total=len(expected), completed=0, arm=None, epoch=None)

    def update(state, **fields):
        current.update(state=state, updated_unix=time.time(), completed=len(done), failures=failed, **fields)
        write(global_path, current)

    with exclusive(root / 'async-flights.lock'):
        try:
            update('waiting')
            while len(done) + len(failed) < len(expected):
                check_parent(args)
                for arm, epoch in expected:
                    slot = (arm, epoch)
                    key = f'{arm}/{epoch:03d}'
                    if slot in done or key in failed or time.monotonic() < retry_at.get(slot, 0):
                        continue
                    run = root / 'runs' / arm
                    job_path, _ = paths(run, epoch)
                    if not job_path.is_file():
                        continue
                    try:
                        process_job(args, run, epoch, runner, update)
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        attempts[slot] = attempts.get(slot, 0) + 1
                        if isinstance(exc, (OSError, RuntimeError)) and attempts[slot] < 3:
                            retry_at[slot] = time.monotonic() + attempts[slot] * retry_seconds
                        else:
                            failed[key] = f'{type(exc).__name__}: {exc}'
                    else:
                        done.add(slot)
                    update('waiting', arm=None, epoch=None)
                    # Prefer the earliest available epoch after each completed flight suite.
                    break
                else:
                    if time.time() - current['updated_unix'] >= HEARTBEAT_SECONDS:
                        update('waiting')
                    time.sleep(poll_seconds)
            if failed:
                raise RuntimeError(f'{len(failed)} registered flight slots failed: {", ".join(failed)}')
            baseline = getattr(args, 'publication_baseline', None)
            if baseline is not None:
                from .physical_selection import finalize
                run = root / 'runs' / 'combined'
                identity = read(run / 'identity.json')
                routes, _ = simulator_inputs(args, identity)
                finalize(run, args.through_epoch, baseline, identity, routes)
            update('complete', arm=None, epoch=None)
        except BaseException as exc:
            state = 'interrupted' if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else 'failed'
            update(state, error=f'{type(exc).__name__}: {exc}')
            raise


def profile(args):
    import torch
    from .real_slam_evaluation import _check_completed_row, policy_flight
    from .recovery96_evaluation import evaluation_plan

    if args.profile_output.exists():
        raise ValueError('Profile output must be a fresh path')
    model, identity = load_policy(args.profile_parent, args.profile_parent_sha256, 45)
    if model.map_size != 96:
        raise ValueError('Four-arm profile requires the 96-pixel parent')
    routes, factory = simulator_inputs(args, identity)
    case = next(row for row in evaluation_plan('full') if row['scenario'] == 'near-goal-overshoot')
    if not any((row['seed'], row['family'], row['split']) == (case['seed'], case['family'], 'development') for row in routes):
        raise ValueError('Profile case absent from reviewed development catalog')
    receipt = dict(schema='stella-repair-async-profile-v1', device='mps', pid=os.getpid(),
                   simulator_only=True, teacher_used=False, parent_sha256=args.profile_parent_sha256,
                   epoch=45, map_size=model.map_size, registration=REGISTRATION, engine_identity=identity['stella'])
    @contextmanager
    def ready_slam(env):
        # Synchronize after PyBullet reset and native Stella startup. The release
        # then starts registered flight controls and smoke updates together.
        with factory(env) as slam:
            write(args.profile_barrier_dir / 'evaluator.ready', receipt)
            while not (args.profile_barrier_dir / 'release').exists():
                check_parent(args)
                time.sleep(.05)
            receipt['simulation_started_unix'] = time.time()
            yield slam

    timings = []
    def forward_start(module, inputs):
        timings.append([time.time()])

    def forward_finish(module, inputs, output):
        torch.mps.synchronize()
        timings[-1].append(time.time())

    with model.register_forward_pre_hook(forward_start), model.register_forward_hook(forward_finish):
        flight = policy_flight(model, case, slam_factory=ready_slam, slam_size=identity['camera']['width'],
                               guard=partial(check_parent, args))
    receipt['simulation_finished_unix'] = time.time()
    receipt['policy_forward_unix'] = timings
    if len(timings) != len(flight['trace']):
        raise ValueError('Profile inference count differs from the number of closed-loop actions')
    _check_completed_row(flight, case)
    write(args.profile_output, dict(receipt, flight=flight))


def stop(signum, frame):
    raise InterruptedError(f'Flight evaluator received signal {signum}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'data', 'catalog', 'bridge', 'vocabulary'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    p.add_argument('--through-epoch', type=int, choices=range(1, 151), default=50)
    p.add_argument('--coordinator-pid', type=int)
    for name in ('profile-parent', 'profile-output', 'profile-barrier-dir'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--dense-maps', type=Path)
    p.add_argument('--publication-baseline', type=Path)
    p.add_argument('--profile-parent-sha256')
    args = p.parse_args(argv)
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    profile_fields = [getattr(args, k) for k in vars(args) if k.startswith('profile_')]
    if any(profile_fields) != all(profile_fields) or len(set(args.arms)) != len(args.arms):
        p.error('Require complete profile arguments and unique arm names')
    if args.publication_baseline and (args.arms != ['combined'] or args.through_epoch != 150 or args.profile_parent):
        p.error('Physical selection requires the combined 150-epoch asynchronous campaign')
    if args.root.is_relative_to(Path('/Volumes')) or sys.platform != 'darwin':
        p.error('Active flight evaluation requires local Studio storage on macOS')
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    check_parent(args)
    mps_setup()
    if args.profile_parent:
        profile(args)
    else:
        run_queue(args)


if __name__ == '__main__':
    main()
