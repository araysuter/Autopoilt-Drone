"""Local-first, bounded NAS mirroring isolated from the learner's NAS latency.

Immutable generations and OS file locks survive parent death. A worker inherits
an already-held writer flock before it starts; its lock remains held through all
NAS I/O and result publication, even if the learner exits or is killed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

CHECKPOINTS = ("latest.pt", "best.pt")


def _json(path: Path, value: dict) -> None:
    fd, temporary = tempfile.mkstemp(prefix=".mirror-json-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _lease(path: Path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def _mounted(path: Path) -> Path:
    path = path.expanduser().resolve(strict=True)
    if not path.is_dir() or not any(os.path.ismount(parent) for parent in (path, *path.parents)
                                     if parent != Path(parent.anchor)):
        raise ValueError("NAS root is not under a mounted volume; refusing local fallback")
    return path


def _exclusive_publish(temporary: Path, destination: Path) -> str:
    """Publish without replacing any destination, including a concurrent writer."""
    try:
        os.link(temporary, destination)
        temporary.unlink()
        return "hard_link_exclusive"
    except FileExistsError:
        raise
    except OSError:
        if sys.platform != "darwin":
            raise
    # macOS exposes atomic exclusive rename for filesystems (including SMB)
    # that do not support hard links. RENAME_EXCL=0x4 is defined in sys/stdio.h.
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renamex_np
    rename.argtypes, rename.restype = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint], ctypes.c_int
    if rename(os.fsencode(temporary), os.fsencode(destination), 0x00000004) != 0:
        error = ctypes.get_errno()
        import errno
        if error in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
            return _owned_exclusive_publish(temporary, destination)
        raise OSError(error, os.strerror(error), str(destination))
    return "darwin_rename_exclusive"


def _receipt_path(destination: Path, expected: str) -> Path:
    return destination.with_name(f".immutable-publishing-{destination.name}-{expected}.json")


def _owned_receipt(destination: Path, expected: str) -> dict | None:
    receipt = _receipt_path(destination, expected)
    if receipt.is_symlink() or not receipt.is_file() or destination.is_symlink() or not destination.is_file():
        return None
    value = json.loads(receipt.read_text())
    stat = destination.stat()
    if (value.get("schema") != "immutable-owned-publish-v1" or value.get("sha256") != expected
            or value.get("device") != stat.st_dev or value.get("inode") != stat.st_ino
            or type(value.get("bytes")) is not int or not 0 <= stat.st_size <= value["bytes"]):
        return None
    return value


def _owned_exclusive_publish(temporary: Path, destination: Path) -> str:
    """SMB fallback: exclusive creation and receipt-bound unfinished ownership.

    Version readers must verify both expected checkpoint hashes. The mirror
    only acknowledges after full readback, so incomplete owned files never
    constitute a committed version. Unowned files are never replaced/edited.
    """
    import errno
    expected, size = _digest(temporary), temporary.stat().st_size
    receipt = _receipt_path(destination, expected)
    existing = destination.exists() or destination.is_symlink()
    if existing:
        ownership = _owned_receipt(destination, expected)
        if ownership is None or ownership["bytes"] != size:
            raise FileExistsError(errno.EEXIST, "Existing immutable destination is not this owned unfinished file", str(destination))
        descriptor = os.open(destination, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
        stat = os.fstat(descriptor)
        if stat.st_dev != ownership["device"] or stat.st_ino != ownership["inode"]:
            os.close(descriptor)
            raise ValueError("Owned immutable destination identity changed; refusing overwrite")
    else:
        # O_EXCL is the atomic no-clobber mechanism supported by SMB. A crash
        # between creation and the durable receipt leaves an unowned empty file
        # which fails closed on retry; it is never guessed to be ours.
        descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        stat = os.fstat(descriptor)
        ownership = {"schema": "immutable-owned-publish-v1", "sha256": expected, "bytes": size,
                     "device": stat.st_dev, "inode": stat.st_ino}
        try:
            with receipt.open("x") as stream:
                json.dump(ownership, stream, allow_nan=False)
                stream.flush(); os.fsync(stream.fileno())
        except BaseException:
            os.close(descriptor)
            raise
    with temporary.open("rb") as inp, os.fdopen(descriptor, "r+b") as out:
        while block := out.read(1024 * 1024):
            if inp.read(len(block)) != block:
                raise ValueError("Owned immutable destination prefix differs; refusing overwrite")
        for block in iter(lambda: inp.read(1024 * 1024), b""):
            out.write(block)
        out.flush(); os.fsync(out.fileno())
    if _digest(destination) != expected:
        raise ValueError("Owned immutable destination full readback SHA256 differs")
    receipt.unlink()
    temporary.unlink()
    return "exclusive_create_owned_resume" if existing else "exclusive_create_owned_receipt"


def _immutable_copy(root: Path, destination: Path, source: Path | bytes, expected: str) -> dict:
    """Idempotent immutable publish; only verified unpublished prefixes resume."""
    _mounted(root)
    if destination.is_symlink():
        raise ValueError("Immutable NAS destination must not be a symlink")
    owned_unfinished = False
    if destination.exists():
        if not destination.is_file():
            raise ValueError("Immutable NAS destination has conflicting bytes; refusing overwrite")
        if _digest(destination) == expected:
            return {"status": "identical_existing", "resumed_bytes": 0, "sha256": expected}
        owned_unfinished = _owned_receipt(destination, expected) is not None
        if not owned_unfinished:
            raise ValueError("Immutable NAS destination has conflicting bytes; refusing overwrite")
    partial = destination.with_name(f".immutable-{destination.name}-{expected}.partial")
    if partial.is_symlink():
        raise ValueError("Immutable NAS partial must not be a symlink")
    import io
    input_stream = io.BytesIO(source) if isinstance(source, bytes) else Path(source).open("rb")
    resumed = 0
    with input_stream as inp, partial.open("r+b" if partial.exists() else "x+b") as out:
        # A wrong prefix is never silently discarded or written over. It is an
        # unpublished artifact requiring review, not an archived checkpoint.
        while block := out.read(1024 * 1024):
            if inp.read(len(block)) != block:
                raise ValueError("Immutable NAS partial prefix differs; refusing overwrite")
            resumed += len(block)
        for block in iter(lambda: inp.read(1024 * 1024), b""):
            _mounted(root)
            out.write(block)
        out.flush()
        os.fsync(out.fileno())
    if _digest(partial) != expected:
        raise ValueError("Immutable NAS completed partial SHA256 differs")
    _mounted(root)
    try:
        method = _owned_exclusive_publish(partial, destination) if owned_unfinished else _exclusive_publish(partial, destination)
    except FileExistsError:
        if destination.is_symlink() or _digest(destination) != expected:
            raise ValueError("Immutable NAS destination appeared with conflicting bytes; refusing overwrite")
        partial.unlink()
        method = "identical_concurrent_destination"
    _mounted(root)
    if _digest(destination) != expected:
        raise ValueError("Immutable NAS published SHA256 differs")
    return {"status": "published", "resumed_bytes": resumed, "publication": method, "sha256": expected}


def _copy_job(job: dict) -> None:
    root = _mounted(Path(job["nas_root"]))
    target = root / job["run_name"]
    if target.is_symlink():
        raise ValueError("NAS run directory must not be a symlink")
    target.mkdir(exist_ok=True)
    if job.get("immutable", False):
        for name, contents in job["metadata"].items() if job["name"] == "latest.pt" else ():
            data = contents.encode("utf-8")
            _immutable_copy(root, target / name, data, hashlib.sha256(data).hexdigest())
        _immutable_copy(root, target / job["name"], Path(job["snapshot"]), job["sha256"])
        return
    # Shared run metadata belongs to latest only. An older best never regresses it.
    for name, contents in job["metadata"].items() if job["name"] == "latest.pt" else ():
        _mounted(root)
        temporary = target / (".mirror-" + name + ".tmp")
        with temporary.open("w") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        _mounted(root)
        os.replace(temporary, target / name)
    temporary = target / (".mirror-" + job["name"] + ".tmp")
    _mounted(root)
    digest = hashlib.sha256()
    with Path(job["snapshot"]).open("rb") as source, temporary.open("wb") as destination:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
            destination.write(block)
        destination.flush()
        os.fsync(destination.fileno())
    if digest.hexdigest() != job["sha256"]:
        raise ValueError("Checkpoint snapshot SHA256 differs from queued generation")
    _mounted(root)
    os.replace(temporary, target / job["name"])


def _worker(path: Path, writer_fd: int | None = None) -> int:
    own_fd = writer_fd is None
    if own_fd:
        writer_fd = _lease(path.parent / "writer.lock")
        if writer_fd is None:
            return 4
    try:
        # An inherited descriptor owns the same flock acquired before Popen.
        fcntl.flock(writer_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = json.loads(path.read_text())
        result = {key: job[key] for key in ("generation", "name", "sha256")}
        try:
            if _digest(Path(job["snapshot"])) != job["sha256"]:
                raise ValueError("Checkpoint snapshot SHA256 differs from queued generation")
            _copy_job(job)
            result["ok"] = True
        except Exception as error:
            result.update(ok=False, error=f"{type(error).__name__}: {error}")
        _json(path.with_suffix(".result.json"), result)
        return 0 if result["ok"] else 1
    finally:
        if own_fd:
            os.close(writer_fd)
        # CLI process keeps inherited descriptor until exit. Never LOCK_UN:
        # inherited descriptors share lock ownership with the spawning process.


class CheckpointMirror:
    """Keep two pending generations plus one active snapshot, with bounded close.

    enqueue/report perform local I/O only. Checkpoints must be atomically replaced
    rather than mutated in place. Reconstruct after close/parent death to retry.
    A surviving previous worker is detected by its flock, never by PID guesses.
    """

    def __init__(self, run: Path, nas_root: Path, *, timeout_seconds: float = 30,
                 retry_seconds: float = 10, immutable: bool = False):
        if not all(math.isfinite(v) and v > 0 for v in (timeout_seconds, retry_seconds)):
            raise ValueError("Mirror timeout and retry interval must be finite and positive")
        self.run = Path(run).resolve(strict=True)
        self.spool = self.run / ".nas-mirror"
        self.spool.mkdir(exist_ok=True)
        self.owner_fd = _lease(self.spool / "manager.lock")
        if self.owner_fd is None:
            raise RuntimeError("Another checkpoint mirror manager owns this run")
        self.nas_root = str(Path(nas_root).expanduser())
        self.immutable = bool(immutable)
        self.timeout, self.retry = timeout_seconds, retry_seconds
        self.lock = threading.RLock()
        self.wake, self.stop = threading.Event(), threading.Event()
        self.process = None
        self.pending = {}
        try:
            for name in CHECKPOINTS:
                path = self.spool / (name + ".json")
                if path.exists():
                    job = json.loads(path.read_text())
                    snapshot = Path(job["snapshot"])
                    if (snapshot.parent != self.spool or snapshot.name != f'pending-{job["generation"]}.pt'
                            or job["name"] != name or len(job["sha256"]) != 64):
                        raise ValueError("Invalid recovered checkpoint mirror spool")
                    if job.get("immutable", False) != self.immutable:
                        raise ValueError("Recovered checkpoint mirror immutability mode differs")
                    self.pending[name] = job
            self.state = {"status": "pending" if self.pending else "idle", "failures": 0,
                          "last_error": None, "last_success": None}
            writer_fd = _lease(self.spool / "writer.lock")
            if writer_fd is not None:
                try:
                    self._cleanup_unreferenced()
                finally:
                    os.close(writer_fd)
            self._persist()
            self.thread = threading.Thread(target=self._loop, name="checkpoint-mirror", daemon=True)
            self.thread.start()
        except BaseException:
            os.close(self.owner_fd)
            self.owner_fd = None
            raise

    def _report(self) -> dict:
        return {**self.state, "pending": {name: job["generation"] for name, job in self.pending.items()},
                "spool": str(self.spool), "timeout_seconds": self.timeout}

    def report(self) -> dict:
        with self.lock:
            return self._report()

    def _persist(self):
        _json(self.spool / "status.json", self._report())

    def enqueue(self, source: Path, *, metadata=()) -> dict:
        source = Path(source)
        if source.is_symlink() or source.name not in CHECKPOINTS or source.resolve().parent != self.run:
            raise ValueError("Mirror accepts only this run's local latest.pt and best.pt")
        with self.lock:
            if self.stop.is_set():
                raise RuntimeError("Checkpoint mirror is closed")
            generation = uuid.uuid4().hex
            snapshot = self.spool / f"pending-{generation}.pt"
            try:
                os.link(source, snapshot)
            except OSError:
                shutil.copyfile(source, snapshot)
                with snapshot.open("rb") as stream:
                    os.fsync(stream.fileno())
            texts = {}
            for path in metadata:
                path = Path(path)
                if path.resolve().parent != self.run or path.name.startswith(".") or path.name in CHECKPOINTS:
                    raise ValueError("Mirror metadata must be ordinary files in this run")
                texts[path.name] = path.read_text()
            job = {"generation": generation, "name": source.name, "snapshot": str(snapshot),
                   "sha256": _digest(snapshot), "nas_root": self.nas_root, "run_name": self.run.name,
                   "metadata": texts if source.name == "latest.pt" else {}}
            if self.immutable:
                job["immutable"] = True
            # Commit the pointer only after the immutable snapshot is durable.
            _json(self.spool / (source.name + ".json"), job)
            previous = self.pending.get(source.name)
            self.pending[source.name] = job
            if previous:
                Path(previous["snapshot"]).unlink(missing_ok=True)
            if self.state["status"] not in ("copying", "terminating", "waiting_prior_writer"):
                self.state["status"] = "pending"
            self._persist()
        self.wake.set()
        return self.report()

    def _cleanup_unreferenced(self):
        # Caller holds writer flock: no surviving process can still read these.
        retained = {Path(job["snapshot"]) for job in self.pending.values()}
        for pattern in ("pending-*.pt", "active-*"):
            for path in self.spool.glob(pattern):
                if path not in retained:
                    path.unlink(missing_ok=True)

    def _attempt(self, job):
        writer_fd = _lease(self.spool / "writer.lock")
        if writer_fd is None:
            self.state["status"] = "waiting_prior_writer"
            self._persist()
            return None
        try:
            self._cleanup_unreferenced()
            generation = job["generation"]
            active = self.spool / f"active-{generation}.pt"
            os.link(job["snapshot"], active)
            path = self.spool / f"active-{generation}.json"
            _json(path, {**job, "snapshot": str(active)})
            self.state.update(status="copying", active=job["name"])
            self._persist()
            self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(path),
                                             "--writer-fd", str(writer_fd)], pass_fds=(writer_fd,),
                                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL, start_new_session=True)
            return self.process, path
        finally:
            # Child inherited this open file description and keeps the flock.
            os.close(writer_fd)

    def _loop(self):
        retry_at = 0.0
        while not self.stop.is_set():
            self.wake.wait(.1)
            self.wake.clear()
            with self.lock:
                if self.stop.is_set():
                    return
                if not self.pending or time.monotonic() < retry_at:
                    continue
                job = self.pending.get("latest.pt") or self.pending["best.pt"]
                try:
                    attempt = self._attempt(job)
                    if attempt is None:
                        continue
                    process, path = attempt
                except Exception as error:
                    self.state.update(status="retrying", last_error=f"{type(error).__name__}: {error}",
                                      failures=self.state["failures"] + 1)
                    self._persist()
                    retry_at = time.monotonic() + self.retry
                    continue
            deadline = time.monotonic() + self.timeout
            timed_out = False
            while process.poll() is None:
                if self.stop.wait(.05) or time.monotonic() >= deadline:
                    timed_out = True
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    with self.lock:
                        if self.stop.is_set():
                            return
                        self.state.update(status="terminating", last_error="NAS worker timed out")
                        self._persist()
                    while process.poll() is None and not self.stop.wait(.05):
                        pass
                    break
            with self.lock:
                if self.stop.is_set():
                    return  # close released manager ownership; never touch a successor's spool.
                self.process = None if process.poll() is not None else process
                result = {"ok": False, "error": "NAS worker timed out or exited without a valid result"}
                result_path = path.with_suffix(".result.json")
                if not timed_out and result_path.exists():
                    try:
                        candidate = json.loads(result_path.read_text())
                        if isinstance(candidate, dict) and all(
                                candidate.get(key) == job[key] for key in ("generation", "name", "sha256")):
                            result = {"ok": candidate.get("ok") is True,
                                      "error": candidate.get("error", "NAS worker reported failure")}
                    except (OSError, ValueError):
                        pass  # A partial/stale result cannot acknowledge a generation.
                if result["ok"]:
                    if self.pending.get(job["name"], {}).get("generation") == job["generation"]:
                        self.pending.pop(job["name"])
                        (self.spool / (job["name"] + ".json")).unlink(missing_ok=True)
                        Path(job["snapshot"]).unlink(missing_ok=True)
                    self.state.update(last_success={"name": job["name"], "generation": job["generation"],
                                                   "sha256": job["sha256"],
                                                   "timestamp_utc": datetime.now(timezone.utc).isoformat()}, last_error=None)
                    retry_at = 0.0
                else:
                    self.state.update(last_error=result["error"], failures=self.state["failures"] + 1)
                    retry_at = time.monotonic() + self.retry
                self.state.pop("active", None)
                self.state["status"] = "retrying" if not result["ok"] else ("pending" if self.pending else "idle")
                if self.process is None:
                    for active in (path, path.with_suffix(".pt"), result_path):
                        active.unlink(missing_ok=True)
                self._persist()

    def close(self, *, timeout_seconds: float = 5) -> dict:
        if not math.isfinite(timeout_seconds) or timeout_seconds < 0:
            raise ValueError("Flush timeout must be finite and nonnegative")
        deadline = time.monotonic() + timeout_seconds
        self.wake.set()
        while time.monotonic() < deadline:
            with self.lock:
                if not self.pending:
                    break
            time.sleep(min(.05, max(0, deadline - time.monotonic())))
        with self.lock:
            self.stop.set()
            self.wake.set()
            if self.process is not None and self.process.poll() is None:
                try:
                    self.process.kill()
                except ProcessLookupError:
                    pass
            self.state["status"] = "stopped_pending" if self.pending else "complete"
            self._persist()
            if self.owner_fd is not None:
                os.close(self.owner_fd)
                self.owner_fd = None
            return self._report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--writer-fd", required=True, type=int)
    args = parser.parse_args()
    raise SystemExit(_worker(args.worker, args.writer_fd))
