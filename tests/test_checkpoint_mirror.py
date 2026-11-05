"""Real local checkpoint snapshots with deterministic delayed/failing NAS workers."""
import json
import os
import hashlib
from pathlib import Path
import threading
import time

import pytest

from drone_nav import checkpoint_mirror as mirror_module
from drone_nav.checkpoint_mirror import CheckpointMirror


def test_immutable_archive_worker_is_idempotent_and_refuses_conflicting_history(paths, workers):
    run, nas = paths
    source = save(run, "latest.pt", b"epoch-one-checkpoint")
    job = {"nas_root": str(nas), "run_name": run.name, "name": "latest.pt", "snapshot": str(source),
           "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "metadata": {"epoch.json": '{"epoch":1}'},
           "immutable": True}
    mirror_module._copy_job(job)
    destination = nas / run.name / "latest.pt"
    original = destination.read_bytes(), destination.stat().st_mtime_ns
    mirror_module._copy_job(job)
    assert (destination.read_bytes(), destination.stat().st_mtime_ns) == original
    source = save(run, "latest.pt", b"conflicting-epoch-checkpoint")
    job.update(snapshot=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="conflicting bytes"):
        mirror_module._copy_job(job)
    assert destination.read_bytes() == original[0]
    metadata = nas / run.name / "epoch.json"
    job["metadata"] = {"epoch.json": '{"epoch":999}'}
    with pytest.raises(ValueError, match="conflicting bytes"):
        mirror_module._copy_job(job)
    assert metadata.read_text() == '{"epoch":1}'
    assert destination.read_bytes() == original[0]


def test_immutable_partial_resumes_verified_prefix_without_replacing_history(paths, workers):
    run, nas = paths
    source = run / "source.pt"
    content = b"checkpoint-state-" * 100000
    source.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    destination = nas / "epoch.pt"
    partial = nas / f".immutable-epoch.pt-{digest}.partial"
    partial.write_bytes(content[:1200000])
    result = mirror_module._immutable_copy(nas, destination, source, digest)
    assert result["resumed_bytes"] == 1200000
    assert result["publication"] in ("hard_link_exclusive", "darwin_rename_exclusive")
    assert destination.read_bytes() == content and not partial.exists()
    assert mirror_module._immutable_copy(nas, destination, source, digest)["status"] == "identical_existing"
    bad_destination = nas / "bad.pt"
    bad_partial = nas / f".immutable-bad.pt-{digest}.partial"
    bad_partial.write_bytes(b"unverified-prefix")
    with pytest.raises(ValueError, match="partial prefix differs"):
        mirror_module._immutable_copy(nas, bad_destination, source, digest)
    assert bad_partial.read_bytes() == b"unverified-prefix" and not bad_destination.exists()


def test_immutable_publication_refuses_destination_that_appears_during_copy(paths, workers, monkeypatch):
    run, nas = paths
    source = run / "source.pt"; source.write_bytes(b"new-checkpoint")
    destination = nas / "epoch.pt"
    publish = mirror_module._exclusive_publish
    def concurrent_writer(temporary, target):
        target.write_bytes(b"pre-existing-archived-history")
        return publish(temporary, target)
    monkeypatch.setattr(mirror_module, "_exclusive_publish", concurrent_writer)
    with pytest.raises(ValueError, match="appeared with conflicting bytes"):
        mirror_module._immutable_copy(nas, destination, source, hashlib.sha256(source.read_bytes()).hexdigest())
    assert destination.read_bytes() == b"pre-existing-archived-history"


def test_immutable_manager_persists_mode_and_failed_conflicts_cannot_resume_mutably(paths, workers):
    run, nas = paths
    target = nas / run.name
    target.mkdir(); (target / "latest.pt").write_bytes(b"archived-history")
    mirror = CheckpointMirror(run, nas, immutable=True, retry_seconds=.05)
    try:
        mirror.enqueue(save(run, "latest.pt", b"different-checkpoint"))
        eventually(lambda: mirror.report()["failures"] > 0)
        processes, _ = workers
        assert processes[0].job["immutable"] is True
        assert (target / "latest.pt").read_bytes() == b"archived-history"
    finally:
        mirror.close(timeout_seconds=0)
    with pytest.raises(ValueError, match="immutability mode differs"):
        CheckpointMirror(run, nas)


def owned_receipt(destination, content):
    expected = hashlib.sha256(content).hexdigest()
    stat = destination.stat()
    receipt = mirror_module._receipt_path(destination, expected)
    with receipt.open("x") as stream:
        json.dump({"schema": "immutable-owned-publish-v1", "sha256": expected, "bytes": len(content),
                   "device": stat.st_dev, "inode": stat.st_ino}, stream)
        stream.flush(); os.fsync(stream.fileno())
    return expected, receipt


def test_SMB_exclusive_create_fallback_and_owned_interrupted_copy_resume(paths, workers, monkeypatch):
    run, nas = paths
    content = b"SMB-archive-state" * 100000
    source = run / "source.pt"; source.write_bytes(content)
    expected = hashlib.sha256(content).hexdigest()
    monkeypatch.setattr(mirror_module, "_exclusive_publish", mirror_module._owned_exclusive_publish)
    first = nas / "first.pt"
    result = mirror_module._immutable_copy(nas, first, source, expected)
    assert result["publication"] == "exclusive_create_owned_receipt"
    assert first.read_bytes() == content
    assert not mirror_module._receipt_path(first, expected).exists()
    interrupted = nas / "interrupted.pt"
    interrupted.touch()
    _, receipt = owned_receipt(interrupted, content)
    with interrupted.open("r+b") as stream:
        stream.write(content[:500000]); stream.flush(); os.fsync(stream.fileno())
    resumed = mirror_module._immutable_copy(nas, interrupted, source, expected)
    assert resumed["publication"] == "exclusive_create_owned_resume"
    assert interrupted.read_bytes() == content and not receipt.exists()


def test_SMB_unowned_crash_gap_conflicts_and_wrong_owned_prefix_fail_closed(paths, workers, monkeypatch):
    run, nas = paths
    content = b"checkpoint-new-state"
    expected = hashlib.sha256(content).hexdigest()
    source = run / "source.pt"; source.write_bytes(content)
    monkeypatch.setattr(mirror_module, "_exclusive_publish", mirror_module._owned_exclusive_publish)
    # Simulates interruption after O_EXCL creation but before the ownership
    # receipt became durable. An empty file is never guessed to be ours.
    unowned = nas / "unowned.pt"; unowned.touch()
    with pytest.raises(ValueError, match="conflicting bytes"):
        mirror_module._immutable_copy(nas, unowned, source, expected)
    assert unowned.read_bytes() == b""
    wrong = nas / "wrong-prefix.pt"; wrong.touch(); _, receipt = owned_receipt(wrong, content)
    wrong.write_bytes(b"foreign-prefix")
    with pytest.raises(ValueError, match="Owned immutable destination prefix differs"):
        mirror_module._immutable_copy(nas, wrong, source, expected)
    assert wrong.read_bytes() == b"foreign-prefix" and receipt.exists()
    replaced = nas / "replaced-inode.pt"; replaced.touch(); owned_receipt(replaced, content)
    replacement = nas / "other-file"; replacement.write_bytes(b"archived-history")
    os.replace(replacement, replaced)
    with pytest.raises(ValueError, match="conflicting bytes"):
        mirror_module._immutable_copy(nas, replaced, source, expected)
    assert replaced.read_bytes() == b"archived-history"


def test_SMB_exclusive_creator_refuses_racing_unowned_destination(tmp_path):
    temporary, target = tmp_path / "complete.partial", tmp_path / "epoch.pt"
    temporary.write_bytes(b"new-state"); target.write_bytes(b"immutable-history")
    with pytest.raises(FileExistsError):
        mirror_module._owned_exclusive_publish(temporary, target)
    assert target.read_bytes() == b"immutable-history" and temporary.read_bytes() == b"new-state"


@pytest.mark.skipif(os.sys.platform != "darwin", reason="Mac-specific atomic exclusive rename fallback")
def test_mac_exclusive_rename_fallback_does_not_assume_NAS_hard_links(tmp_path, monkeypatch):
    import errno
    source, target = tmp_path / "complete.partial", tmp_path / "epoch.pt"
    source.write_bytes(b"verified-complete")
    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, "hard links unavailable")
    monkeypatch.setattr(mirror_module.os, "link", unsupported)
    assert mirror_module._exclusive_publish(source, target) == "darwin_rename_exclusive"
    assert target.read_bytes() == b"verified-complete" and not source.exists()
    source.write_bytes(b"different")
    with pytest.raises(FileExistsError):
        mirror_module._exclusive_publish(source, target)
    assert target.read_bytes() == b"verified-complete" and source.read_bytes() == b"different"


@pytest.mark.skipif(os.sys.platform != "darwin", reason="Mac SMB reports both publication primitives unsupported")
def test_mac_SMB_unsupported_link_and_exclusive_rename_select_owned_creation(tmp_path, monkeypatch):
    import ctypes
    import errno
    from types import SimpleNamespace
    class UnsupportedRename:
        def __call__(self, *args):
            return -1
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace(renamex_np=UnsupportedRename()))
    monkeypatch.setattr(ctypes, "get_errno", lambda: errno.EOPNOTSUPP)
    def no_hard_links(*args):
        raise OSError(errno.EOPNOTSUPP, "SMB hard links unsupported")
    monkeypatch.setattr(mirror_module.os, "link", no_hard_links)
    source, target = tmp_path / "verified.partial", tmp_path / "epoch.pt"
    source.write_bytes(b"complete-owned-SMB-checkpoint")
    assert mirror_module._exclusive_publish(source, target) == "exclusive_create_owned_receipt"
    assert target.read_bytes() == b"complete-owned-SMB-checkpoint" and not source.exists()
    source.write_bytes(b"conflict")
    with pytest.raises(FileExistsError):
        mirror_module._exclusive_publish(source, target)
    assert target.read_bytes() == b"complete-owned-SMB-checkpoint"


def eventually(predicate, seconds=3):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.01)
    assert predicate()


def save(run, name, contents):
    temporary = run / ("new-" + name)
    temporary.write_bytes(contents)
    os.replace(temporary, run / name)
    return run / name


@pytest.fixture
def paths(tmp_path):
    run, nas = tmp_path / "run", tmp_path / "nas"
    run.mkdir()
    nas.mkdir()
    return run, nas


@pytest.fixture
def workers(monkeypatch):
    """Fake the process boundary, preserving the actual copy/atomic-rename code."""
    processes = []
    gate = threading.Event()
    gate.set()
    monkeypatch.setattr(mirror_module, "_mounted", lambda path: Path(path))

    class Process:
        def __init__(self, command, **kwargs):
            self.path = Path(command[command.index("--worker") + 1])
            self.writer_fd = os.dup(kwargs["pass_fds"][0])
            self.job = json.loads(self.path.read_text())
            self.returncode = None
            self.killed = False
            self.lifecycle_lock = threading.Lock()
            processes.append(self)

        def release_writer(self):
            if self.writer_fd is not None:
                os.close(self.writer_fd)
                self.writer_fd = None

        def poll(self):
            with self.lifecycle_lock:
                if self.returncode is None and gate.is_set():
                    self.returncode = mirror_module._worker(self.path, self.writer_fd)
                    self.release_writer()
                return self.returncode

        def kill(self):
            with self.lifecycle_lock:
                self.killed = True
                if self.returncode is None:
                    self.release_writer()
                    self.returncode = -9

    monkeypatch.setattr(mirror_module.subprocess, "Popen", Process)
    return processes, gate


def test_enqueue_is_local_first_nonblocking_and_snapshots_are_immutable(paths, workers):
    run, nas = paths
    processes, gate = workers
    gate.clear()
    mirror = CheckpointMirror(run, nas, timeout_seconds=3, retry_seconds=.05)
    source = save(run, "latest.pt", b"epoch1")
    started = time.monotonic()
    mirror.enqueue(source)
    assert time.monotonic() - started < .5
    eventually(lambda: bool(processes))
    save(run, "latest.pt", b"epoch2")
    assert Path(processes[0].job["snapshot"]).read_bytes() == b"epoch1"
    assert not (nas / run.name).exists()
    gate.set()
    eventually(lambda: not mirror.report()["pending"])
    assert (nas / run.name / "latest.pt").read_bytes() == b"epoch1"
    assert source.read_bytes() == b"epoch2"
    assert mirror.close()["status"] == "complete"


def test_pending_coalesces_latest_best_and_never_late_overwrites(paths, workers):
    run, nas = paths
    processes, gate = workers
    gate.clear()
    mirror = CheckpointMirror(run, nas, timeout_seconds=3, retry_seconds=.05)
    mirror.enqueue(save(run, "latest.pt", b"old"))
    eventually(lambda: bool(processes))
    for epoch in range(20):
        mirror.enqueue(save(run, "latest.pt", str(epoch).encode()))
        mirror.enqueue(save(run, "best.pt", ("best" + str(epoch)).encode()))
    assert set(mirror.report()["pending"]) == {"latest.pt", "best.pt"}
    assert len(list(mirror.spool.glob("*.pt"))) == 3
    gate.set()
    eventually(lambda: not mirror.report()["pending"])
    assert (nas / run.name / "latest.pt").read_bytes() == b"19"
    assert (nas / run.name / "best.pt").read_bytes() == b"best19"
    assert [process.job["name"] for process in processes] == ["latest.pt", "latest.pt", "best.pt"]
    assert len(list(mirror.spool.glob("*.pt"))) == 0
    mirror.close()


def test_failed_worker_retries_nonfatally_and_reports_error(paths, workers, monkeypatch):
    run, nas = paths
    original = mirror_module._copy_job
    fail = threading.Event()
    fail.set()

    def unavailable(job):
        if fail.is_set():
            raise OSError("NAS temporarily unavailable")
        return original(job)

    monkeypatch.setattr(mirror_module, "_copy_job", unavailable)
    mirror = CheckpointMirror(run, nas, timeout_seconds=2, retry_seconds=.05)
    source = save(run, "latest.pt", b"durable")
    mirror.enqueue(source)
    eventually(lambda: mirror.report()["failures"] > 0)
    status = json.loads((mirror.spool / "status.json").read_text())
    assert "temporarily unavailable" in status["last_error"]
    assert source.read_bytes() == b"durable"
    assert status["pending"]
    fail.clear()
    eventually(lambda: not mirror.report()["pending"])
    assert (nas / run.name / "latest.pt").read_bytes() == b"durable"
    assert mirror.report()["last_error"] is None
    mirror.close()


def test_timeout_kills_worker_and_close_is_bounded_with_recoverable_pending(paths, workers):
    run, nas = paths
    processes, gate = workers
    gate.clear()
    mirror = CheckpointMirror(run, nas, timeout_seconds=.15, retry_seconds=.1)
    source = save(run, "latest.pt", b"retained")
    mirror.enqueue(source)
    eventually(lambda: processes and processes[0].killed)
    eventually(lambda: mirror.report()["failures"] >= 1)
    started = time.monotonic()
    result = mirror.close(timeout_seconds=.05)
    assert time.monotonic() - started < .5
    assert result["status"] == "stopped_pending"
    assert result["pending"]
    mirror.thread.join(timeout=1)
    assert json.loads((mirror.spool / "status.json").read_text())["status"] == "stopped_pending"
    assert Path(mirror.pending["latest.pt"]["snapshot"]).read_bytes() == b"retained"
    assert source.read_bytes() == b"retained"
    # Reconstructing the same local run retries its retained immutable job.
    gate.set()
    recovered = CheckpointMirror(run, nas, timeout_seconds=2, retry_seconds=.05)
    eventually(lambda: not recovered.report()["pending"])
    assert (nas / run.name / "latest.pt").read_bytes() == b"retained"
    recovered.close()


def test_metadata_is_snapshotted_with_checkpoint_and_destinations_replaced(paths, workers):
    run, nas = paths
    processes, gate = workers
    gate.clear()
    metadata = run / "manifest.json"
    metadata.write_text('{"epoch":1}')
    mirror = CheckpointMirror(run, nas, timeout_seconds=2, retry_seconds=.05)
    mirror.enqueue(save(run, "latest.pt", b"epoch1"), metadata=(metadata,))
    eventually(lambda: bool(processes))
    metadata.write_text('{"epoch":2}')
    gate.set()
    eventually(lambda: not mirror.report()["pending"])
    assert (nas / run.name / "manifest.json").read_text() == '{"epoch":1}'
    assert not list((nas / run.name).glob("*.tmp"))
    mirror.close()


def test_real_subprocess_refuses_missing_or_unmounted_nas_without_local_fallback(paths):
    run, nas = paths
    missing = nas / "missing-volume"
    mirror = CheckpointMirror(run, missing, timeout_seconds=2, retry_seconds=10)
    mirror.enqueue(save(run, "latest.pt", b"local safe"))
    eventually(lambda: mirror.report()["failures"] == 1)
    assert not missing.exists()
    assert mirror.report()["pending"]
    mirror.close(timeout_seconds=0)
    # Existing local directories must also be refused, never mistaken for NAS.
    mirror = CheckpointMirror(run, nas, timeout_seconds=2, retry_seconds=10)
    # Recovered pending job retains its original NAS identity until replaced.
    mirror.enqueue(run / "latest.pt")
    eventually(lambda: mirror.report()["failures"] >= 1)
    assert "mounted volume" in mirror.report()["last_error"]
    assert not (nas / run.name).exists()
    mirror.close(timeout_seconds=0)


def test_uninterruptible_worker_never_gets_a_concurrent_successor(paths, monkeypatch):
    run, nas = paths
    processes = []
    exited = threading.Event()

    class StuckProcess:
        def __init__(self, *args, **kwargs):
            self.killed = False
            processes.append(self)

        def poll(self):
            return -9 if exited.is_set() else None

        def kill(self):
            self.killed = True

    monkeypatch.setattr(mirror_module.subprocess, "Popen", StuckProcess)
    mirror = CheckpointMirror(run, nas, timeout_seconds=.1, retry_seconds=.01)
    mirror.enqueue(save(run, "latest.pt", b"first"))
    eventually(lambda: processes and processes[0].killed)
    mirror.enqueue(save(run, "latest.pt", b"newest"))
    time.sleep(.15)
    assert len(processes) == 1
    assert mirror.report()["status"] in ("terminating", "pending")
    assert "timed out" in mirror.report()["last_error"]
    started = time.monotonic()
    assert mirror.close(timeout_seconds=.05)["status"] == "stopped_pending"
    assert time.monotonic() - started < .5
    exited.set()
    mirror.thread.join(timeout=1)
    assert len(processes) == 1
    assert Path(mirror.pending["latest.pt"]["snapshot"]).read_bytes() == b"newest"


def test_real_subprocess_timeout_leaves_local_checkpoint_and_retry_job(paths, monkeypatch):
    run, nas = paths
    original_popen = mirror_module.subprocess.Popen
    children = []

    def delayed_worker(command, **kwargs):
        child = original_popen([command[0], "-c", "import time; time.sleep(60)"], **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(mirror_module.subprocess, "Popen", delayed_worker)
    mirror = CheckpointMirror(run, nas, timeout_seconds=.15, retry_seconds=10)
    mirror.enqueue(save(run, "latest.pt", b"survives real timeout"))
    eventually(lambda: mirror.report()["failures"] >= 1)
    assert children[0].poll() is not None
    assert mirror.close(timeout_seconds=0)["pending"]
    assert (run / "latest.pt").read_bytes() == b"survives real timeout"


def test_restart_waits_for_surviving_worker_and_never_acknowledges_its_old_result(paths, monkeypatch):
    """A real child keeps the inherited flock after its original manager closes."""
    run, nas = paths
    gate = run / "release-worker"
    started = run / "worker-started"
    children = []
    original_popen = mirror_module.subprocess.Popen
    source_root = str(Path(mirror_module.__file__).resolve().parent.parent)
    script = '''
import pathlib, sys, time
sys.path.insert(0, sys.argv[1])
from drone_nav import checkpoint_mirror as m
m._mounted = lambda path: pathlib.Path(path)
original = m._copy_job
def delayed(job):
    pathlib.Path(sys.argv[5]).touch()
    while not pathlib.Path(sys.argv[4]).exists():
        time.sleep(.01)
    original(job)
m._copy_job = delayed
raise SystemExit(m._worker(pathlib.Path(sys.argv[2]), int(sys.argv[3])))
'''

    class SurvivingChild:
        def __init__(self, child):
            self.child = child

        def poll(self):
            return self.child.poll()

        def kill(self):
            pass  # Models a worker stuck in an uninterruptible filesystem call.

    def surviving_worker(command, **kwargs):
        job = command[command.index("--worker") + 1]
        writer_fd = command[command.index("--writer-fd") + 1]
        child = original_popen([command[0], "-c", script, source_root, job, writer_fd,
                                str(gate), str(started)], **kwargs)
        children.append(child)
        return SurvivingChild(child)

    monkeypatch.setattr(mirror_module.subprocess, "Popen", surviving_worker)
    first = CheckpointMirror(run, nas, timeout_seconds=5, retry_seconds=.05)
    first.enqueue(save(run, "latest.pt", b"old generation"))
    eventually(started.exists)
    old_generation = first.report()["pending"]["latest.pt"]
    old_active = first.spool / f"active-{old_generation}.pt"
    first.close(timeout_seconds=0)
    second = CheckpointMirror(run, nas, timeout_seconds=5, retry_seconds=.05)
    second.enqueue(save(run, "latest.pt", b"new generation"))
    new_generation = second.report()["pending"]["latest.pt"]
    eventually(lambda: second.report()["status"] == "waiting_prior_writer")
    assert len(children) == 1
    assert old_active.read_bytes() == b"old generation"
    assert second.report()["pending"]["latest.pt"] == new_generation
    gate.touch()
    eventually(lambda: not second.report()["pending"])
    assert len(children) == 2
    assert (nas / run.name / "latest.pt").read_bytes() == b"new generation"
    assert second.report()["last_success"]["generation"] == new_generation
    assert second.report()["last_success"]["sha256"] == mirror_module._digest(run / "latest.pt")
    assert not list(second.spool.glob("active-*"))
    second.close()
    for child in children:
        child.wait(timeout=2)


def test_wrong_generation_result_cannot_clear_pending(paths, workers, monkeypatch):
    run, nas = paths
    original_worker = mirror_module._worker
    corrupt = threading.Event()
    corrupt.set()

    def stale_result(path, writer_fd=None):
        result = original_worker(path, writer_fd)
        if corrupt.is_set():
            contents = json.loads(path.with_suffix(".result.json").read_text())
            contents["generation"] = "older-worker-generation"
            mirror_module._json(path.with_suffix(".result.json"), contents)
        return result

    monkeypatch.setattr(mirror_module, "_worker", stale_result)
    mirror = CheckpointMirror(run, nas, timeout_seconds=2, retry_seconds=.1)
    mirror.enqueue(save(run, "latest.pt", b"current"))
    eventually(lambda: mirror.report()["failures"] >= 1)
    assert mirror.report()["pending"]
    assert mirror.report()["last_success"] is None
    corrupt.clear()
    eventually(lambda: not mirror.report()["pending"])
    mirror.close()


def test_best_never_regresses_shared_latest_metadata(paths, workers):
    run, nas = paths
    processes, gate = workers
    gate.clear()
    metadata = run / "heartbeat.json"
    metadata.write_text('{"epoch":5}')
    mirror = CheckpointMirror(run, nas, timeout_seconds=2, retry_seconds=.05)
    mirror.enqueue(save(run, "latest.pt", b"epoch5"), metadata=(metadata,))
    eventually(lambda: bool(processes))
    metadata.write_text('{"epoch":3}')
    mirror.enqueue(save(run, "best.pt", b"epoch3"), metadata=(metadata,))
    gate.set()
    eventually(lambda: not mirror.report()["pending"])
    assert (nas / run.name / "heartbeat.json").read_text() == '{"epoch":5}'
    assert (nas / run.name / "best.pt").read_bytes() == b"epoch3"
    mirror.close()


def test_manager_owner_flock_refuses_simultaneous_managers(paths):
    run, nas = paths
    first = CheckpointMirror(run, nas)
    with pytest.raises(RuntimeError, match="Another checkpoint mirror"):
        CheckpointMirror(run, nas)
    first.close(timeout_seconds=0)
    second = CheckpointMirror(run, nas)
    second.close(timeout_seconds=0)


def test_crash_before_pending_pointer_commit_keeps_old_generation_bytes(paths, workers, monkeypatch):
    run, nas = paths
    processes, gate = workers
    gate.clear()
    mirror = CheckpointMirror(run, nas, timeout_seconds=3, retry_seconds=.05)
    mirror.enqueue(save(run, "latest.pt", b"committed old bytes"))
    eventually(lambda: bool(processes))
    committed = dict(mirror.pending["latest.pt"])
    original_json = mirror_module._json

    def crash_before_commit(path, value):
        if path.name == "latest.pt.json":
            raise OSError("simulated crash before pointer replacement")
        return original_json(path, value)

    monkeypatch.setattr(mirror_module, "_json", crash_before_commit)
    with pytest.raises(OSError, match="simulated crash"):
        mirror.enqueue(save(run, "latest.pt", b"uncommitted new bytes"))
    assert json.loads((mirror.spool / "latest.pt.json").read_text()) == committed
    assert Path(committed["snapshot"]).read_bytes() == b"committed old bytes"
    assert mirror_module._digest(Path(committed["snapshot"])) == committed["sha256"]
    mirror.close(timeout_seconds=0)
    monkeypatch.setattr(mirror_module, "_json", original_json)
    recovered = CheckpointMirror(run, nas, timeout_seconds=3, retry_seconds=.05)
    assert len(list(recovered.spool.glob("pending-*.pt"))) == 1
    assert recovered.pending["latest.pt"] == committed
    gate.set()
    eventually(lambda: not recovered.report()["pending"])
    assert (nas / run.name / "latest.pt").read_bytes() == b"committed old bytes"
    assert (run / "latest.pt").read_bytes() == b"uncommitted new bytes"
    recovered.close()
