"""Per-repeat conditions: background CPU, busiest processes, power (ADR 0039)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace

import psutil
import pytest

from edgeforge.research import environment
from edgeforge.research.environment import (
    EnvironmentProbe,
    PowerSource,
    ProcessSample,
    RepeatEnvironment,
    read_power,
    read_processes,
    summarize,
)


def _sweeps() -> Iterator[tuple[dict[int, ProcessSample], int]]:
    before = {
        0: ProcessSample("System Idle Process", 1.0, 500.0),  # Windows idle: never load
        10: ProcessSample("chrome", 50.0, 10.0),
        11: ProcessSample("chrome", 51.0, 4.0),
        20: ProcessSample("python", 60.0, 5.0),  # this process: excluded
        30: ProcessSample("gone", 40.0, 1.0),  # exits during the repeat
        40: ProcessSample("old-owner", 41.0, 7.0),
    }
    after = {
        0: ProcessSample("System Idle Process", 1.0, 503.0),
        10: ProcessSample("chrome", 50.0, 11.5),
        11: ProcessSample("chrome", 51.0, 4.5),
        20: ProcessSample("python", 60.0, 9.0),
        40: ProcessSample("reused", 90.0, 3.0),  # pid reused before the repeat: unknowable
        50: ProcessSample("updater", 100.5, 0.5),  # started during the repeat
    }
    yield before, 1
    yield after, 3


def _probe(**overrides: object) -> EnvironmentProbe:
    sweeps = _sweeps()
    walls = iter([100.0, 102.0])
    counters = iter([(1000.0, 800.0), (1008.0, 802.0)])
    settings: dict[str, object] = {
        "processes": lambda: next(sweeps),
        "power": lambda: (PowerSource.BATTERY, 64.0),
        "cpu_counters": lambda: next(counters),
        "excluded": lambda: {20},
        "available_memory": lambda: 6 * 1024**3,
        "cpu_count": 2,
        "wall": lambda: next(walls),
        "top": 1,
    }
    settings.update(overrides)
    return EnvironmentProbe(**settings)  # type: ignore[arg-type]


def test_background_load_counts_other_processes_between_the_sweeps() -> None:
    probe = _probe()
    snapshot = probe.start()
    observed = probe.finish(snapshot)
    # 2 s on 2 CPUs = 4 CPU-seconds. Chrome gained 1.5 + 0.5, the updater 0.5.
    assert observed.duration_s == pytest.approx(2.0)
    assert observed.background_cpu == pytest.approx(2.5 / 4)
    (top,) = observed.top_processes
    assert top.name == "chrome"
    assert top.cpu == pytest.approx(0.5)
    assert observed.system_cpu == pytest.approx(6 / 8)
    assert observed.unreadable_processes == 3
    assert observed.power is PowerSource.BATTERY
    assert observed.battery_percent == 64.0
    assert observed.available_memory_bytes == 6 * 1024**3
    assert observed.started_at == datetime.fromtimestamp(100.0, tz=UTC)
    again = RepeatEnvironment.model_validate_json(observed.model_dump_json())
    assert again == observed


def test_no_elapsed_time_gives_no_shares() -> None:
    probe = _probe(wall=lambda: 5.0, cpu_counters=lambda: (10.0, 5.0))
    observed = probe.finish(probe.start())
    assert observed.duration_s == 0.0
    assert observed.background_cpu == 0.0
    assert observed.top_processes == ()
    assert observed.system_cpu is None


def test_power_readings(monkeypatch: pytest.MonkeyPatch) -> None:
    def battery(plugged: bool | None, percent: float | None) -> SimpleNamespace:
        return SimpleNamespace(power_plugged=plugged, percent=percent, secsleft=0)

    cases = [
        (None, (PowerSource.NO_BATTERY, None)),
        (battery(plugged=True, percent=80.0), (PowerSource.AC, 80.0)),
        (battery(plugged=False, percent=55.5), (PowerSource.BATTERY, 55.5)),
        (battery(plugged=None, percent=120.0), (PowerSource.UNKNOWN, None)),
    ]
    for reading, expected in cases:
        monkeypatch.setattr(psutil, "sensors_battery", lambda r=reading: r, raising=False)
        assert read_power() == expected

    def broken() -> None:
        raise OSError("no ACPI")

    monkeypatch.setattr(psutil, "sensors_battery", broken, raising=False)
    assert read_power() == (PowerSource.UNKNOWN, None)


def test_real_probe_reads_this_machine() -> None:
    found, unreadable = read_processes()
    assert os.getpid() in found
    assert unreadable >= 0
    probe = EnvironmentProbe()
    snapshot = probe.start()
    sum(range(200_000))
    observed = probe.finish(snapshot)
    assert 0.0 <= observed.background_cpu <= 1.0
    assert observed.available_memory_bytes > 0
    assert len(observed.top_processes) <= environment.TOP_PROCESSES
    assert all(p.name != "" for p in observed.top_processes)


def test_summary_takes_the_worst_repeat() -> None:
    probe = _probe()
    first = probe.finish(probe.start())
    quiet = first.model_copy(update={"background_cpu": 0.01, "power": PowerSource.AC})
    assert summarize([]) == {}
    assert summarize([quiet, first]) == {
        "max_background_cpu": first.background_cpu,
        "on_battery": True,
        "min_available_memory_bytes": 6 * 1024**3,
    }
