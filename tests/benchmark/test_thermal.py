from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from edgeforge.agent.fingerprint import CommandError
from edgeforge.benchmark.thermal import (
    LinuxThermalSource,
    Missing,
    NullThermalSource,
    ThermalReading,
    ThermalSampler,
    TimedReading,
    cpu_temperature_files,
    default_thermal_source,
    parse_get_throttled,
    summarize,
    throttle_count_files,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _hwmon(root: Path, index: int, name: str, temps: Sequence[int]) -> None:
    device = root / "class" / "hwmon" / f"hwmon{index}"
    _write(device / "name", f"{name}\n")
    for i, millidegrees in enumerate(temps, start=1):
        _write(device / f"temp{i}_input", f"{millidegrees}\n")


def _no_command(argv: Sequence[str], timeout: float) -> str:
    raise CommandError(f"{argv[0]} is not installed")


# ----------------------------------------------------------------------- sensors


def test_cpu_hwmon_sensors_are_preferred_and_others_ignored(tmp_path: Path) -> None:
    _hwmon(tmp_path, 0, "acpitz", [90000])
    _hwmon(tmp_path, 1, "coretemp", [45000, 52000])
    _hwmon(tmp_path, 2, "nvme", [70000])
    _write(tmp_path / "class" / "thermal" / "thermal_zone0" / "type", "x86_pkg_temp\n")
    _write(tmp_path / "class" / "thermal" / "thermal_zone0" / "temp", "99000\n")
    files = cpu_temperature_files(tmp_path)
    assert [f.parent.name for f in files] == ["hwmon1", "hwmon1"]
    source = LinuxThermalSource(sys_root=tmp_path, run=_no_command)
    assert source.read() == ThermalReading(temperature_c=52.0, throttled=None)


def test_cpu_thermal_zone_is_the_fallback(tmp_path: Path) -> None:
    zones = tmp_path / "class" / "thermal"
    _write(zones / "thermal_zone0" / "type", "acpitz\n")
    _write(zones / "thermal_zone0" / "temp", "80000\n")
    _write(zones / "thermal_zone1" / "type", "cpu-thermal\n")
    _write(zones / "thermal_zone1" / "temp", "61234\n")
    _write(zones / "cooling_device0" / "type", "Processor\n")
    source = LinuxThermalSource(sys_root=tmp_path, run=_no_command)
    assert source.read().temperature_c == pytest.approx(61.234)


def test_no_sensors_means_unknown(tmp_path: Path) -> None:
    assert LinuxThermalSource(sys_root=tmp_path, run=None).read() == ThermalReading(None, None)
    assert NullThermalSource().read() == ThermalReading(None, None)


def test_unreadable_sensor_value_is_skipped(tmp_path: Path) -> None:
    _hwmon(tmp_path, 0, "k10temp", [50000])
    _write(tmp_path / "class" / "hwmon" / "hwmon0" / "temp2_input", "garbage\n")
    assert LinuxThermalSource(sys_root=tmp_path, run=None).read().temperature_c == 50.0


def test_default_source_by_platform() -> None:
    assert isinstance(default_thermal_source("linux"), LinuxThermalSource)
    assert isinstance(default_thermal_source("win32"), NullThermalSource)


# --------------------------------------------------------------------- throttling


def _cpu_counter(root: Path, cpu: int, core: int, package: int) -> None:
    directory = root / "devices" / "system" / "cpu" / f"cpu{cpu}" / "thermal_throttle"
    _write(directory / "core_throttle_count", f"{core}\n")
    _write(directory / "package_throttle_count", f"{package}\n")


def test_intel_throttle_counters_report_new_events_only(tmp_path: Path) -> None:
    _cpu_counter(tmp_path, 0, 5, 1)
    _cpu_counter(tmp_path, 1, 2, 1)
    _write(tmp_path / "devices" / "system" / "cpu" / "online", "0-1\n")
    assert len(throttle_count_files(tmp_path)) == 4
    source = LinuxThermalSource(sys_root=tmp_path, run=_no_command)
    assert source.read().throttled is False  # counts from before sampling do not count
    _cpu_counter(tmp_path, 1, 3, 1)
    assert source.read().throttled is True
    assert source.read().throttled is False


def test_unreadable_counter_is_unknown(tmp_path: Path) -> None:
    _cpu_counter(tmp_path, 0, 5, 1)
    source = LinuxThermalSource(sys_root=tmp_path, run=_no_command)
    _write(
        tmp_path
        / "devices"
        / "system"
        / "cpu"
        / "cpu0"
        / "thermal_throttle"
        / "core_throttle_count",
        "?\n",
    )
    assert source.read().throttled is None


@pytest.mark.parametrize(
    ("output", "throttled"),
    [
        ("throttled=0x0\n", False),
        ("throttled=0x50000\n", False),  # only "has occurred since boot" bits
        ("throttled=0x1\n", False),  # under-voltage alone
        ("throttled=0x2\n", True),  # ARM frequency capped
        ("throttled=0x4\n", True),  # currently throttled
        ("throttled=0x8\n", True),  # soft temperature limit
        ("throttled=0xE000E\n", True),
    ],
)
def test_raspberry_pi_throttle_flags(tmp_path: Path, output: str, throttled: bool) -> None:
    calls: list[Sequence[str]] = []

    def run(argv: Sequence[str], timeout: float) -> str:
        calls.append(argv)
        return output

    source = LinuxThermalSource(sys_root=tmp_path, run=run)
    assert source.read().throttled is throttled
    assert calls[0] == ("vcgencmd", "get_throttled")


def test_vcgencmd_failure_later_is_unknown(tmp_path: Path) -> None:
    answers = iter(["throttled=0x0", "nonsense"])
    source = LinuxThermalSource(sys_root=tmp_path, run=lambda argv, timeout: next(answers))
    assert source.read().throttled is None


def test_parse_get_throttled() -> None:
    assert parse_get_throttled("throttled=0x50005\n") == 0x50005
    with pytest.raises(ValueError, match="unexpected vcgencmd output"):
        parse_get_throttled("error=1")


# ------------------------------------------------------------------ sampler


class _Counting:
    def __init__(self) -> None:
        self.calls = 0

    def read(self) -> ThermalReading:
        self.calls += 1
        return ThermalReading(temperature_c=40.0 + self.calls, throttled=self.calls % 2 == 0)


def test_sampler_reads_on_its_interval_until_stopped() -> None:
    source = _Counting()
    with ThermalSampler(source, 0.01) as sampler:
        time.sleep(0.2)
    calls = source.calls
    time.sleep(0.05)
    assert source.calls == calls  # stopped
    assert len(sampler.readings) == calls
    assert calls >= 5
    times = [r.at_ns for r in sampler.readings]
    assert times == sorted(times)
    assert sampler.error is None


def test_sampler_records_a_failing_source() -> None:
    class Broken:
        def read(self) -> ThermalReading:
            raise OSError("sensor gone")

    with ThermalSampler(Broken(), 0.01) as sampler:
        time.sleep(0.05)
    assert sampler.error == "OSError: sensor gone"


def test_sampler_needs_a_positive_interval() -> None:
    with pytest.raises(ValueError, match="positive"):
        ThermalSampler(NullThermalSource(), 0)


# ---------------------------------------------------------------- summarise


def _timed(*readings: tuple[int, float | None, bool | None]) -> list[TimedReading]:
    return [TimedReading(at, ThermalReading(temp, flag)) for at, temp, flag in readings]


def test_summary_counts_only_readings_inside_the_loop() -> None:
    readings = _timed(
        (0, 90.0, True),  # warm-up: ignored
        (10, 50.0, False),
        (20, 61.5, True),
        (30, 55.0, False),
        (40, 52.0, True),
        (50, 99.0, True),  # after the loop: ignored
    )
    summary = summarize(readings, 10, 40)
    assert summary.temperature_c_max == 61.5
    assert summary.throttled_fraction == 0.5


def test_forced_throttling_is_detected() -> None:
    readings = _timed(*((t, 85.0, True) for t in range(10)))
    assert summarize(readings, 0, 9).throttled_fraction == 1.0


def test_summary_without_sensors_is_unavailable() -> None:
    summary = summarize(_timed((5, None, None)), 0, 10)
    assert summary.temperature_c_max == Missing(
        "unavailable", "this device exposes no CPU temperature sensor"
    )
    assert summary.throttled_fraction == Missing(
        "unavailable", "this device exposes no throttling indicator"
    )


def test_summary_with_partial_sensor_data_is_unavailable() -> None:
    summary = summarize(_timed((5, 50.0, False), (6, None, False)), 0, 10)
    assert isinstance(summary.temperature_c_max, Missing)
    assert summary.throttled_fraction == 0.0


def test_loop_shorter_than_the_interval_is_a_failure() -> None:
    summary = summarize(_timed((0, 50.0, False), (2_000_000_000, 50.0, False)), 10, 1_000_010)
    assert isinstance(summary.temperature_c_max, Missing)
    assert summary.temperature_c_max.kind == "failed"
    assert "0.001 s measured loop" in summary.temperature_c_max.detail


def test_sampling_error_is_a_failure() -> None:
    summary = summarize(_timed((5, 50.0, False)), 0, 10, error="OSError: gone")
    assert summary.throttled_fraction == Missing("failed", "thermal sampling failed: OSError: gone")
