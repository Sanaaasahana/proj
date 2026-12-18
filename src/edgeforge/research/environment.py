"""What else the machine was doing during each benchmark repeat (ADR 0039).

A measurement on someone's daily machine shares the CPU with whatever they have open.
Rather than ask for a quiet machine, each repeat records its conditions, so the analysis
can see and test how much the background load mattered:

* ``system_cpu``: the share of all CPU time that was busy during the repeat (from the
  system's own counters), the benchmark included.
* ``background_cpu``: the share of all CPU time used by other processes, measured as
  the CPU time each process gained between a sweep just before the repeat started and
  one just after it ended. The benchmark child starts after the first sweep and has
  exited before the second, so it never counts; neither does this process or anything
  it started. Processes that both start and end within the repeat are missed, so this
  is a lower bound.
* ``top_processes``: the busiest of those processes by name.
* ``power``: AC, battery, no battery (a desktop) or unknown; with the charge if known.
* ``available_memory_bytes``: memory free for new processes when the repeat ended.

The sweeps run outside the timed loop, so the observation adds no load to it.
"""

from __future__ import annotations

import contextlib
import enum
import os
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Final, Protocol

import psutil
from pydantic import Field, StrictFloat, StrictInt, StrictStr

from edgeforge.contracts._base import ContractModel

TOP_PROCESSES: Final = 5
IDLE_PIDS: Final = frozenset({0})
"""Windows reports its idle time as a process with pid 0; it is not load."""
SAME_START_S: Final = 1e-3
"""Two samples with start times this close are the same process (not a reused pid)."""

Share = Annotated[StrictFloat, Field(ge=0.0, le=1.0)]


class PowerSource(enum.StrEnum):
    """Where the machine drew power from during a repeat."""

    AC = "ac"
    BATTERY = "battery"
    NO_BATTERY = "no_battery"
    UNKNOWN = "unknown"


class ProcessLoad(ContractModel):
    """One other process's share of all CPU time during a repeat."""

    name: Annotated[StrictStr, Field(max_length=128)]
    cpu: Share


class RepeatEnvironment(ContractModel):
    """The conditions of one benchmark repeat."""

    started_at: datetime
    duration_s: Annotated[StrictFloat, Field(ge=0.0)]
    system_cpu: Share | None
    """None when the system's CPU counters did not advance (too short to tell)."""
    background_cpu: Share
    top_processes: tuple[ProcessLoad, ...]
    unreadable_processes: Annotated[StrictInt, Field(ge=0)]
    """Processes whose CPU time the OS would not show (protected system processes)."""
    power: PowerSource
    battery_percent: Annotated[StrictFloat, Field(ge=0.0, le=100.0)] | None
    available_memory_bytes: Annotated[StrictInt, Field(ge=0)]


@dataclass(frozen=True)
class ProcessSample:
    """CPU time of one process at one moment; ``created`` tells a reused pid apart."""

    name: str
    created: float
    cpu_s: float


class ProcessSource(Protocol):
    """Lists processes with their CPU time; returns the samples and the unreadable count."""

    def __call__(self) -> tuple[dict[int, ProcessSample], int]: ...


def read_processes() -> tuple[dict[int, ProcessSample], int]:
    """Every process this user may read, with its CPU time so far."""
    found: dict[int, ProcessSample] = {}
    unreadable = 0
    for process in psutil.process_iter(["name", "create_time", "cpu_times"]):
        info: dict[str, Any] = process.info
        times = info.get("cpu_times")
        created = info.get("create_time")
        if times is None or created is None:
            # psutil puts None where the OS refused (AccessDenied) or the process left.
            unreadable += 1
            continue
        name = info.get("name") or f"pid {process.pid}"
        found[process.pid] = ProcessSample(
            name=str(name)[:128], created=float(created), cpu_s=float(times.user + times.system)
        )
    return found, unreadable


def read_power() -> tuple[PowerSource, float | None]:
    """The power source and battery charge, as the OS reports them."""
    try:
        battery = psutil.sensors_battery()
    except (AttributeError, NotImplementedError, OSError, RuntimeError):
        return PowerSource.UNKNOWN, None
    if battery is None:
        return PowerSource.NO_BATTERY, None
    # psutil documents both fields as possibly None at run time, whatever its stubs say.
    raw_percent: Any = battery.percent
    plugged: Any = battery.power_plugged
    percent = float(raw_percent) if isinstance(raw_percent, int | float) else None
    if percent is not None and not 0.0 <= percent <= 100.0:  # noqa: PLR2004
        percent = None  # some drivers report nonsense while calibrating
    if plugged is None:
        return PowerSource.UNKNOWN, percent
    return (PowerSource.AC if plugged else PowerSource.BATTERY), percent


def read_cpu_counters() -> tuple[float, float]:
    """Total and idle CPU seconds over all cores since boot."""
    times = psutil.cpu_times()
    total = float(sum(times))
    idle = float(times.idle) + float(getattr(times, "iowait", 0.0))
    return total, idle


def own_tree() -> set[int]:
    """This process and everything it started that is still running."""
    me = psutil.Process()
    pids = {me.pid}
    with contextlib.suppress(psutil.Error):
        pids.update(child.pid for child in me.children(recursive=True))
    return pids


@dataclass(frozen=True)
class Snapshot:
    """The state taken just before a repeat starts."""

    wall: float
    started_at: datetime
    processes: dict[int, ProcessSample]
    cpu_total: float
    cpu_idle: float


@dataclass
class EnvironmentProbe:
    """Takes a snapshot before a repeat and turns it into a :class:`RepeatEnvironment` after."""

    processes: ProcessSource = read_processes
    power: Callable[[], tuple[PowerSource, float | None]] = read_power
    cpu_counters: Callable[[], tuple[float, float]] = read_cpu_counters
    excluded: Callable[[], set[int]] = own_tree
    available_memory: Callable[[], int] = lambda: int(psutil.virtual_memory().available)
    cpu_count: int = os.cpu_count() or 1
    wall: Callable[[], float] = time.time
    top: int = TOP_PROCESSES

    def start(self) -> Snapshot:
        """Sweep the processes and counters just before the repeat."""
        processes, _ = self.processes()
        total, idle = self.cpu_counters()
        now = self.wall()
        return Snapshot(now, datetime.fromtimestamp(now, tz=UTC), processes, total, idle)

    def finish(self, snapshot: Snapshot) -> RepeatEnvironment:
        """Sweep again just after the repeat and describe what happened in between."""
        processes, unreadable = self.processes()
        total, idle = self.cpu_counters()
        end = self.wall()
        duration = max(end - snapshot.wall, 0.0)
        excluded = self.excluded() | IDLE_PIDS
        gained = _gains(snapshot.processes, processes, snapshot.wall, excluded)
        loads, background = _top_loads(gained, duration * max(self.cpu_count, 1), self.top)
        elapsed = total - snapshot.cpu_total
        system = None
        if elapsed > 0:
            busy = elapsed - (idle - snapshot.cpu_idle)
            system = min(max(busy / elapsed, 0.0), 1.0)
        source, percent = self.power()
        return RepeatEnvironment(
            started_at=snapshot.started_at,
            duration_s=duration,
            system_cpu=system,
            background_cpu=background,
            top_processes=loads,
            unreadable_processes=unreadable,
            power=source,
            battery_percent=percent,
            available_memory_bytes=max(self.available_memory(), 0),
        )


def _gains(
    before: dict[int, ProcessSample],
    after: dict[int, ProcessSample],
    start_wall: float,
    excluded: set[int],
) -> Iterator[tuple[str, float]]:
    """Name and CPU seconds of each process between the sweeps."""
    for pid, sample in after.items():
        if pid in excluded:
            continue
        earlier = before.get(pid)
        if earlier is not None and abs(earlier.created - sample.created) < SAME_START_S:
            yield sample.name, max(sample.cpu_s - earlier.cpu_s, 0.0)
        elif sample.created >= start_wall:
            yield sample.name, max(sample.cpu_s, 0.0)
        # Otherwise the pid now belongs to a process that started before the repeat but
        # after the first sweep; its CPU time cannot be split, so it is left out.


def _top_loads(
    gained: Iterable[tuple[str, float]], capacity: float, top: int
) -> tuple[tuple[ProcessLoad, ...], float]:
    """The busiest names (same-named processes, like browser tabs, added together) and the
    share of all CPU time every counted process used."""
    by_name: dict[str, float] = {}
    for name, seconds in gained:
        by_name[name] = by_name.get(name, 0.0) + seconds
    if capacity <= 0:
        return (), 0.0
    ranked = sorted(by_name.items(), key=lambda item: (-item[1], item[0]))
    loads = tuple(
        ProcessLoad(name=name, cpu=min(seconds / capacity, 1.0))
        for name, seconds in ranked[:top]
        if seconds > 0
    )
    return loads, min(sum(by_name.values()) / capacity, 1.0)


def summarize(environments: Iterable[RepeatEnvironment]) -> dict[str, object]:
    """The worst conditions over a variant's repeats, for progress lines and reports."""
    items = list(environments)
    if not items:
        return {}
    return {
        "max_background_cpu": max(e.background_cpu for e in items),
        "on_battery": any(e.power is PowerSource.BATTERY for e in items),
        "min_available_memory_bytes": min(e.available_memory_bytes for e in items),
    }
