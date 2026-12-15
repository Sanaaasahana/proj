from __future__ import annotations

import time

import psutil
import pytest

from edgeforge.benchmark.background import BackgroundLoadError, CpuLoad


def _tree_cpu_percent(processes: list[psutil.Process], seconds: float) -> float:
    for process in processes:
        process.cpu_percent(None)
    time.sleep(seconds)
    return sum(process.cpu_percent(None) for process in processes)


def _gone(process: psutil.Process) -> bool:
    try:
        return process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_load_processes_burn_cpu_and_stop() -> None:
    with CpuLoad(threads=2, duty_cycle=1.0) as load:
        tree = load.processes()
        assert len(load.pids) == 2
        # Both loops are running when the block starts, so over a full second two busy
        # processes use well over one core, even on a shared CI machine.
        usage = _tree_cpu_percent(tree, 1.0)
        assert usage > 100, usage
    assert all(_gone(process) for process in tree)


def test_duty_cycle_limits_the_load() -> None:
    with CpuLoad(threads=1, duty_cycle=0.2) as load:
        usage = _tree_cpu_percent(load.processes(), 1.0)
    assert 5 < usage < 60, usage


def test_a_dead_load_process_is_detected() -> None:
    with CpuLoad(threads=2, duty_cycle=0.5) as load:
        victim = psutil.Process(load.pids[1])
        for process in [*victim.children(recursive=True), victim]:
            process.kill()
        victim.wait(5)
        with pytest.raises(BackgroundLoadError, match="1 of 2 background load processes exited"):
            load.check()


@pytest.mark.parametrize(("threads", "duty"), [(0, 0.5), (1, 0.0), (1, 1.5)])
def test_invalid_load_is_rejected(threads: int, duty: float) -> None:
    with pytest.raises(ValueError, match=r"threads|duty_cycle"):
        CpuLoad(threads=threads, duty_cycle=duty)


def test_load_that_never_starts_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("edgeforge.benchmark.background._BUSY_LOOP", "raise SystemExit(3)")
    with pytest.raises(BackgroundLoadError, match="only 0 of 2"), CpuLoad(2, 0.5):
        pytest.fail("the block must not run")


def test_slow_start_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("edgeforge.benchmark.background._BUSY_LOOP", "import time; time.sleep(60)")
    monkeypatch.setattr("edgeforge.benchmark.background.READY_TIMEOUT_S", 0.5)
    started = time.monotonic()
    with pytest.raises(BackgroundLoadError, match=r"within 0\.5 s"), CpuLoad(1, 0.5):
        pytest.fail("the block must not run")
    assert time.monotonic() - started < 30  # the stuck process was stopped, not waited for
