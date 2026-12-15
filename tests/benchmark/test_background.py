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
        usage = _tree_cpu_percent(tree, 0.5)
        assert usage > 100, usage  # two busy loops: well over one core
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
