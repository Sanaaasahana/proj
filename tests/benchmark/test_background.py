from __future__ import annotations

import time

import psutil
import pytest

from edgeforge.benchmark.background import BackgroundLoadError, CpuLoad


def test_load_processes_burn_cpu_and_stop() -> None:
    with CpuLoad(threads=2, duty_cycle=1.0) as load:
        pids = load.pids
        processes = [psutil.Process(pid) for pid in pids]
        for process in processes:
            process.cpu_percent(None)
        time.sleep(0.5)
        usage = [process.cpu_percent(None) for process in processes]
        assert len(pids) == 2
        assert all(u > 50 for u in usage), usage
    for pid in pids:
        assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def test_duty_cycle_limits_the_load() -> None:
    with CpuLoad(threads=1, duty_cycle=0.2) as load:
        process = psutil.Process(load.pids[0])
        process.cpu_percent(None)
        time.sleep(1.0)
        usage = process.cpu_percent(None)
    assert 5 < usage < 60, usage


def test_a_dead_load_process_is_detected() -> None:
    with CpuLoad(threads=2, duty_cycle=0.5) as load:
        psutil.Process(load.pids[1]).kill()
        psutil.Process(load.pids[1]).wait(5)
        with pytest.raises(BackgroundLoadError, match="1 of 2 background load processes exited"):
            load.check()


@pytest.mark.parametrize(("threads", "duty"), [(0, 0.5), (1, 0.0), (1, 1.5)])
def test_invalid_load_is_rejected(threads: int, duty: float) -> None:
    with pytest.raises(ValueError, match=r"threads|duty_cycle"):
        CpuLoad(threads=threads, duty_cycle=duty)
