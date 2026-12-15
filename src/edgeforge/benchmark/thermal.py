"""CPU temperature and throttling, sampled while a benchmark repeat runs.

A :class:`ThermalSampler` thread reads a :class:`ThermalSource` every
``thermal_sample_interval_s`` and timestamps each reading with
``time.perf_counter_ns()``, the same clock the repeat's child process uses to mark the
start and end of its measured loop (system-wide monotonic on Linux and Windows). Only
readings inside the measured loop count.

Linux sources, read from sysfs:

* temperature: the hottest CPU sensor, from hwmon devices named like CPU sensors
  (``coretemp``, ``k10temp``, ``zenpower``, ``cpu_thermal``) or, failing that, thermal
  zones of a CPU type (``x86_pkg_temp``, ``cpu-thermal``, ...);
* throttling on Intel: the kernel's per-CPU ``thermal_throttle`` event counters; a
  reading is throttled when any counter rose since the previous reading;
* throttling on Raspberry Pi: ``vcgencmd get_throttled``; a reading is throttled while
  the firmware reports the ARM frequency capped, throttling, or the soft temperature
  limit active (bits 1 to 3). Under-voltage alone (bit 0) is not throttling.

Where a device offers no such source (AMD throttling, Windows, virtual machines), the
value is ``None`` and the metric is reported as not measured, never as zero.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal, Protocol

from edgeforge.agent.fingerprint import CommandError, CommandRunner, run_command

CPU_HWMON_NAMES: Final = frozenset({"coretemp", "k10temp", "zenpower", "cpu_thermal"})
CPU_ZONE_TYPES: Final = frozenset(
    {"x86_pkg_temp", "cpu-thermal", "cpu_thermal", "soc-thermal", "soc_thermal"}
)
PI_THROTTLED_NOW_MASK: Final = 0b1110
VCGENCMD: Final = ("vcgencmd", "get_throttled")
VCGENCMD_TIMEOUT_S: Final = 2.0


@dataclass(frozen=True)
class ThermalReading:
    """One reading; ``None`` means the device does not expose that value."""

    temperature_c: float | None
    throttled: bool | None


class ThermalSource(Protocol):
    """Something that can be read repeatedly for CPU temperature and throttling."""

    def read(self) -> ThermalReading:
        """Take one reading."""
        ...


class NullThermalSource:
    """For platforms with no readable sensors."""

    def read(self) -> ThermalReading:
        """Always unknown."""
        return ThermalReading(temperature_c=None, throttled=None)


@dataclass
class LinuxThermalSource:
    """CPU temperature and throttling from sysfs and, on a Raspberry Pi, vcgencmd."""

    sys_root: Path = Path("/sys")
    run: CommandRunner | None = run_command
    _temperature_files: tuple[Path, ...] = field(init=False, default=())
    _throttle_files: tuple[Path, ...] = field(init=False, default=())
    _last_throttle_count: int | None = field(init=False, default=None)
    _use_vcgencmd: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self._temperature_files = cpu_temperature_files(self.sys_root)
        self._throttle_files = throttle_count_files(self.sys_root)
        if self._throttle_files:
            self._last_throttle_count = _sum_counts(self._throttle_files)
        elif self.run is not None:
            self._use_vcgencmd = self._vcgencmd() is not None

    def read(self) -> ThermalReading:
        """Hottest CPU sensor now, and whether throttling happened since the last read."""
        temps = [
            t for t in (_read_millidegrees(p) for p in self._temperature_files) if t is not None
        ]
        return ThermalReading(
            temperature_c=max(temps) if temps else None, throttled=self._throttled()
        )

    def _throttled(self) -> bool | None:
        if self._throttle_files:
            count = _sum_counts(self._throttle_files)
            if count is None or self._last_throttle_count is None:
                self._last_throttle_count = count
                return None
            rose = count > self._last_throttle_count
            self._last_throttle_count = count
            return rose
        if self._use_vcgencmd:
            flags = self._vcgencmd()
            return None if flags is None else bool(flags & PI_THROTTLED_NOW_MASK)
        return None

    def _vcgencmd(self) -> int | None:
        if self.run is None:
            return None
        try:
            return parse_get_throttled(self.run(VCGENCMD, VCGENCMD_TIMEOUT_S))
        except (CommandError, ValueError):
            return None


def default_thermal_source(system: str | None = None) -> ThermalSource:
    """The source for this platform; ``system`` overrides ``sys.platform`` in tests."""
    current = sys.platform if system is None else system
    if current.startswith("linux"):
        return LinuxThermalSource()
    return NullThermalSource()


def parse_get_throttled(text: str) -> int:
    """``throttled=0x50005`` to its integer flags."""
    key, sep, value = text.strip().partition("=")
    if key != "throttled" or not sep:
        msg = f"unexpected vcgencmd output: {text.strip()!r}"
        raise ValueError(msg)
    return int(value, 16)


def cpu_temperature_files(sys_root: Path) -> tuple[Path, ...]:
    """Temperature inputs of CPU sensors: hwmon first, CPU thermal zones as fallback."""
    hwmon: list[Path] = []
    for device in _children(sys_root / "class" / "hwmon"):
        if _read_text(device / "name") in CPU_HWMON_NAMES:
            hwmon.extend(sorted(device.glob("temp*_input")))
    if hwmon:
        return tuple(hwmon)
    zones = [
        zone / "temp"
        for zone in _children(sys_root / "class" / "thermal")
        if zone.name.startswith("thermal_zone") and _read_text(zone / "type") in CPU_ZONE_TYPES
    ]
    return tuple(zones)


def throttle_count_files(sys_root: Path) -> tuple[Path, ...]:
    """Intel per-CPU thermal throttle event counters, where the kernel exposes them."""
    files: list[Path] = []
    for cpu in _children(sys_root / "devices" / "system" / "cpu"):
        directory = cpu / "thermal_throttle"
        for name in ("core_throttle_count", "package_throttle_count"):
            if (directory / name).is_file():
                files.append(directory / name)
    return tuple(files)


def _children(directory: Path) -> list[Path]:
    try:
        return sorted(directory.iterdir())
    except OSError:
        return []


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_millidegrees(path: Path) -> float | None:
    text = _read_text(path)
    try:
        return int(text) / 1000.0 if text else None
    except ValueError:
        return None


def _sum_counts(paths: Iterable[Path]) -> int | None:
    total = 0
    for path in paths:
        text = _read_text(path)
        if text is None or not text.isdigit():
            return None
        total += int(text)
    return total


@dataclass(frozen=True)
class TimedReading:
    """A reading and when it was taken (``time.perf_counter_ns``)."""

    at_ns: int
    reading: ThermalReading


class ThermalSampler:
    """Reads a source every ``interval_s`` on a background thread while in a ``with``."""

    def __init__(self, source: ThermalSource, interval_s: float) -> None:
        if not interval_s > 0:
            msg = "interval_s must be positive"
            raise ValueError(msg)
        self.source = source
        self.interval_s = interval_s
        self.readings: list[TimedReading] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="thermal-sampler", daemon=True)

    def __enter__(self) -> ThermalSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def _loop(self) -> None:
        next_at = time.perf_counter()
        while not self._stop.is_set():
            try:
                reading = self.source.read()
            except Exception as exc:  # reported via self.error, never swallowed
                self.error = f"{type(exc).__name__}: {exc}"
                return
            self.readings.append(TimedReading(time.perf_counter_ns(), reading))
            next_at += self.interval_s
            self._stop.wait(max(0.0, next_at - time.perf_counter()))


@dataclass(frozen=True)
class Missing:
    """Why a thermal value is absent, in the terms of ``NotMeasured``."""

    kind: Literal["unavailable", "failed"]
    detail: str


@dataclass(frozen=True)
class ThermalSummary:
    """Thermal values of one repeat's measured loop, or why each is missing."""

    temperature_c_max: float | Missing
    throttled_fraction: float | Missing


def summarize(
    readings: Sequence[TimedReading], start_ns: int, end_ns: int, *, error: str | None = None
) -> ThermalSummary:
    """Hottest temperature and throttled share of the readings within [start, end]."""
    if error is not None:
        failed = Missing("failed", f"thermal sampling failed: {error}")
        return ThermalSummary(failed, failed)
    window = [r.reading for r in readings if start_ns <= r.at_ns <= end_ns]
    if not window:
        failed = Missing(
            "failed",
            f"no thermal reading fell inside the {(end_ns - start_ns) / 1e9:.3f} s measured "
            "loop; use a shorter thermal_sample_interval_s or more measured runs",
        )
        return ThermalSummary(failed, failed)
    temps = [r.temperature_c for r in window if r.temperature_c is not None]
    flags = [r.throttled for r in window if r.throttled is not None]
    temperature: float | Missing = (
        max(temps)
        if len(temps) == len(window)
        else Missing("unavailable", "this device exposes no CPU temperature sensor")
    )
    fraction: float | Missing = (
        sum(flags) / len(flags)
        if len(flags) == len(window)
        else Missing("unavailable", "this device exposes no throttling indicator")
    )
    return ThermalSummary(temperature, fraction)
