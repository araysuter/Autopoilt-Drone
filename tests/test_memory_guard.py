"""Memory observations fail closed; preflights reserve physical RAM, not a health percentage."""
import pytest

from drone_nav.memory_guard import GIB, MemoryGuard, MemoryGuardError, parse_pressure, parse_swapusage, parse_vm_stat


VM = '''Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 100.
Pages wired down: 200000.
Anonymous pages: 600000.
Pages occupied by compressor: 65000.
Swapouts: 5740472.
'''


def healthy(**updates):
    result = {"physical_bytes": 64 * GIB, "nonreclaimable_bytes": 14 * GIB,
              "compressor_bytes": GIB, "swapouts": 5740472,
              "swap_used_bytes": 1137 * 1024 ** 2, "pressure_free_percent": 91,
              "process_rss_bytes": 100 * 1024 ** 2, "process_peak_rss_bytes": 100 * 1024 ** 2}
    result.update(updates)
    return result


def test_macos_output_parsing_preserves_page_size_and_baseline_swap():
    parsed = parse_vm_stat(VM)
    assert parsed["page_size"] == 16384
    assert parsed["nonreclaimable_bytes"] == (200000 + 600000 + 65000) * 16384
    assert parsed["swapouts"] == 5740472
    assert parse_swapusage("total = 2048.00M used = 1137.88M free = 910.12M (encrypted)") == int(1137.88 * 1024 ** 2)
    assert parse_pressure("The system has 68719476736\nSystem-wide memory free percentage: 91%") == 91


def test_preflight_uses_bytes_and_reserve_instead_of_pressure_percentage():
    guard = MemoryGuard(snapshot_fn=lambda: healthy())
    assert guard.preflight(30 * GIB + 8 * GIB, stage="raw dataset and model") == 38 * GIB
    with pytest.raises(MemoryGuardError, match="headroom"):
        guard.preflight(39 * GIB, stage="too large")


@pytest.mark.parametrize("change,reason", [
    ({"swapouts": 5740473}, "swapouts increased"),
    ({"swap_used_bytes": 1138 * 1024 ** 2}, "swap usage increased"),
    ({"pressure_free_percent": 10}, "health below threshold"),
    ({"compressor_bytes": 3 * GIB}, "compressor growth"),
    ({"nonreclaimable_bytes": 53 * GIB}, "OS reserve"),
])
def test_incremental_memory_unsafe_stops_even_with_existing_swap(change, reason):
    sample = healthy()
    guard = MemoryGuard(snapshot_fn=lambda: dict(sample))
    sample.update(change)
    with pytest.raises(MemoryGuardError, match=reason):
        guard.check(force=True)
    assert guard.report()["latest"] == sample


def test_reduced_baseline_swap_and_sampling_maxima_are_allowed():
    sample = healthy()
    guard = MemoryGuard(snapshot_fn=lambda: dict(sample))
    sample.update(swap_used_bytes=0, process_rss_bytes=5 * GIB)
    guard.check(force=True)
    assert guard.report()["observed_maxima"]["process_rss_bytes"] == 5 * GIB


@pytest.mark.parametrize("parser,text", [(parse_vm_stat, "Pages free: 1."), (parse_swapusage, "permission denied"),
                                       (parse_pressure, "unknown")])
def test_incomplete_observations_fail_closed(parser, text):
    with pytest.raises(MemoryGuardError):
        parser(text)


def test_explicit_larger_compressor_allowance_preserves_original_baseline():
    sample = healthy()
    original = dict(sample)
    guard = MemoryGuard(snapshot_fn=lambda: dict(sample), max_compressor_growth_bytes=12 * GIB)
    sample['compressor_bytes'] = 9 * GIB  # 8 GiB growth is explicitly allowed.
    guard.check(force=True)
    resumed = MemoryGuard(snapshot_fn=lambda: dict(sample), max_compressor_growth_bytes=12 * GIB,
                          baseline=guard.report()['baseline'])
    assert resumed.baseline == original and resumed.report()['baseline_restored'] is True
    sample['compressor_bytes'] = 14 * GIB
    with pytest.raises(MemoryGuardError, match='compressor growth'):
        resumed.check(force=True)


@pytest.mark.parametrize('change,reason', [
    ({'swapouts': 5740473}, 'swapouts increased'),
    ({'swap_used_bytes': 1138 * 1024 ** 2}, 'swap usage increased'),
    ({'pressure_free_percent': 10}, 'health below threshold'),
    ({'nonreclaimable_bytes': 53 * GIB}, 'OS reserve'),
])
def test_larger_compressor_allowance_never_relaxes_other_guards(change, reason):
    sample = healthy()
    guard = MemoryGuard(snapshot_fn=lambda: dict(sample), max_compressor_growth_bytes=12 * GIB)
    sample.update(compressor_bytes=9 * GIB, **change)
    with pytest.raises(MemoryGuardError, match=reason):
        guard.check(force=True)


@pytest.mark.parametrize('change,reason', [
    ({'swapouts': 0}, 'counter reset'),
    ({'physical_bytes': 128 * GIB}, 'physical memory differs'),
    ({'observed_monotonic': 99}, 'monotonic clock reset'),
])
def test_original_baseline_restore_rejects_host_or_counter_reset(change, reason):
    baseline = healthy(observed_monotonic=100)
    current = {**baseline, **change}
    with pytest.raises(MemoryGuardError, match=reason):
        MemoryGuard(snapshot_fn=lambda: dict(current), baseline=baseline)
