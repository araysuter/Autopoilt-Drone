"""Conservative macOS unified-memory observations; never changes OS settings.

Memory pressure's percentage is a health signal, not available RAM. Allocation
preflights instead subtract nonreclaimable VM pages and an explicit reserve from
physical memory. Existing swap is recorded; any new swap activity stops a run.
"""
from __future__ import annotations

import os
import copy
import platform
import re
import resource
import subprocess
import time

GIB = 1024 ** 3


class MemoryGuardError(RuntimeError):
    """The monitor cannot establish healthy memory, or observed a stop condition."""


def parse_vm_stat(text: str) -> dict:
    match = re.search(r"page size of (\d+) bytes", text)
    if not match:
        raise MemoryGuardError("vm_stat omitted its page size")
    page_size = int(match.group(1))
    pages = {name.strip().strip('"'): int(value) for name, value in
             re.findall(r"^([^\n:]+):\s+(\d+)\.?\s*$", text, re.MULTILINE)}
    required = ("Pages wired down", "Anonymous pages", "Pages occupied by compressor", "Swapouts")
    if any(key not in pages for key in required):
        raise MemoryGuardError("vm_stat omitted required memory/swap counters")
    return {"page_size": page_size, "swapouts": pages["Swapouts"],
            "compressor_bytes": pages["Pages occupied by compressor"] * page_size,
            "nonreclaimable_bytes": sum(pages[key] for key in required[:3]) * page_size,
            "vm_pages": pages}


def parse_swapusage(text: str) -> int:
    match = re.search(r"\bused\s*=\s*([\d.]+)\s*([KMGT]?)", text, re.IGNORECASE)
    if not match:
        raise MemoryGuardError("sysctl vm.swapusage omitted used bytes")
    return int(float(match.group(1)) * (1024 ** {"": 0, "K": 1, "M": 2, "G": 3, "T": 4}[match.group(2).upper()]))


def parse_pressure(text: str) -> int:
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", text)
    if not match:
        raise MemoryGuardError("memory_pressure omitted its health percentage")
    return int(match.group(1))


def macos_memory_snapshot() -> dict:
    if platform.system() != "Darwin":
        raise MemoryGuardError("The RAM-resident MPS memory guard requires macOS observations")
    def run(command):
        try:
            return subprocess.run(command, capture_output=True, text=True, check=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError) as error:
            raise MemoryGuardError(f"Memory observation failed: {' '.join(command)}: {error}") from error
    snapshot = parse_vm_stat(run(["/usr/bin/vm_stat"]))
    snapshot.update(physical_bytes=int(run(["/usr/sbin/sysctl", "-n", "hw.memsize"]).strip()),
                    swap_used_bytes=parse_swapusage(run(["/usr/sbin/sysctl", "-n", "vm.swapusage"])),
                    pressure_free_percent=parse_pressure(run(["/usr/bin/memory_pressure", "-Q"])),
                    process_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                    observed_monotonic=time.monotonic())
    # ps is supplementary; failure must not hide the mandatory VM/swap probes.
    try:
        snapshot["process_rss_bytes"] = int(run(["/bin/ps", "-o", "rss=", "-p", str(os.getpid())]).strip()) * 1024
    except (ValueError, MemoryGuardError):
        snapshot["process_rss_bytes"] = None
    return snapshot


class MemoryGuard:
    """Sample VM/swap regularly and retain observed maxima, with no fallback."""
    def __init__(self, *, reserve_bytes=12 * GIB, min_pressure_percent=15,
                 max_compressor_growth_bytes=GIB, interval_seconds=5, snapshot_fn=None, baseline=None):
        self.snapshot_fn = snapshot_fn or macos_memory_snapshot
        self.reserve_bytes = int(reserve_bytes)
        self.min_pressure_percent = min_pressure_percent
        self.max_compressor_growth_bytes = int(max_compressor_growth_bytes)
        self.interval_seconds = interval_seconds
        current = self.snapshot_fn()
        self.baseline = copy.deepcopy(current if baseline is None else baseline)
        self.baseline_restored = baseline is not None
        self.latest = current
        self.last_check = time.monotonic()
        self.maxima = {}
        self.samples = 0
        self.check(force=True)

    def _validate(self, sample):
        reasons = []
        if sample["physical_bytes"] != self.baseline["physical_bytes"]:
            reasons.append("physical memory differs from the original memory baseline")
        if sample["swapouts"] < self.baseline["swapouts"]:
            reasons.append("swapouts counter reset since the original memory baseline")
        if (sample.get("observed_monotonic") is not None and self.baseline.get("observed_monotonic") is not None
                and sample["observed_monotonic"] < self.baseline["observed_monotonic"]):
            reasons.append("monotonic clock reset since the original memory baseline")
        if sample["swapouts"] > self.baseline["swapouts"]:
            reasons.append("vm_stat swapouts increased")
        if sample["swap_used_bytes"] > self.baseline["swap_used_bytes"]:
            reasons.append("swap usage increased")
        if sample["pressure_free_percent"] < self.min_pressure_percent:
            reasons.append("memory pressure health below threshold")
        if sample["physical_bytes"] - sample["nonreclaimable_bytes"] < self.reserve_bytes:
            reasons.append("nonreclaimable memory consumed the OS reserve")
        if sample["compressor_bytes"] - self.baseline["compressor_bytes"] > self.max_compressor_growth_bytes:
            reasons.append("compressor growth exceeded its safety limit")
        if reasons:
            raise MemoryGuardError("; ".join(reasons))

    def check(self, *, force=False, mps=None):
        if not force and time.monotonic() - self.last_check < self.interval_seconds:
            return self.latest
        sample = self.snapshot_fn()
        if mps is not None:
            sample.update(mps_allocated_bytes=int(mps.current_allocated_memory()),
                          mps_driver_allocated_bytes=int(mps.driver_allocated_memory()))
        self.latest, self.last_check = sample, time.monotonic()
        self.samples += 1
        for key in ("process_rss_bytes", "process_peak_rss_bytes", "nonreclaimable_bytes",
                    "compressor_bytes", "swap_used_bytes", "swapouts", "mps_allocated_bytes",
                    "mps_driver_allocated_bytes"):
            if sample.get(key) is not None:
                self.maxima[key] = max(self.maxima.get(key, 0), sample[key])
        self._validate(sample)
        return sample

    def preflight(self, additional_bytes: int, *, stage: str):
        sample = self.check(force=True)
        available = sample["physical_bytes"] - sample["nonreclaimable_bytes"] - self.reserve_bytes
        if additional_bytes > available:
            raise MemoryGuardError(f"{stage}: requested {additional_bytes / GIB:.2f} GiB exceeds conservative "
                                   f"headroom {max(available, 0) / GIB:.2f} GiB after {self.reserve_bytes / GIB:.1f} GiB reserve")
        return max(0, available)

    def report(self):
        return {"baseline": self.baseline, "latest": self.latest, "observed_maxima": self.maxima,
                "samples": self.samples, "reserve_bytes": self.reserve_bytes, "baseline_restored": self.baseline_restored,
                "min_pressure_percent": self.min_pressure_percent,
                "max_compressor_growth_bytes": self.max_compressor_growth_bytes,
                "note": "Sampled maxima are not guaranteed instantaneous peaks. Existing swap is allowed; any growth stops the run."}
