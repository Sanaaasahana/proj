"""Hardware access checks (ADR 0027)."""

from __future__ import annotations

import importlib
import json
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from edgeforge.agent.access import (
    NPU_VENDORS,
    AccessReport,
    Status,
    check_architecture,
    check_disk,
    check_eval_extra,
    check_npus,
    check_nvidia,
    check_onnxruntime,
    check_openvino,
    check_python,
    check_thermal,
    run_access_checks,
)
from edgeforge.agent.fingerprint import CommandError, PciDevice, discover
from edgeforge.backends.base import BackendError
from edgeforge.backends.conformance import RELU_ONNX
from edgeforge.benchmark.thermal import NullThermalSource, ThermalReading
from edgeforge.cli import main
from edgeforge.contracts.benchmark import Precision

SMI = "00000000:01:00.0, 0x2C0210DE, NVIDIA GeForce RTX 5080, 580.95.05, 16303\n"


def _missing(name: str) -> ModuleType:
    raise ImportError(name)


def _no_command(argv: Sequence[str], timeout: float) -> str:
    raise CommandError(f"{argv[0]} is not installed")


class _Sensor:
    def __init__(self, *readings: ThermalReading) -> None:
        self._readings = list(readings)

    def read(self) -> ThermalReading:
        return self._readings.pop(0)


def test_python_version() -> None:
    assert check_python((3, 12, 1)).status is Status.OK
    old = check_python((3, 10, 11))
    assert old.status is Status.FAIL
    assert "3.11+" in old.detail


def test_architecture() -> None:
    assert check_architecture("aarch64", 8).status is Status.OK
    pi32 = check_architecture("armv7l", 4)
    assert pi32.status is Status.FAIL
    assert "64-bit OS" in pi32.detail
    assert check_architecture("i686", 4).status is Status.FAIL


def test_onnxruntime_runs_the_embedded_model() -> None:
    result = check_onnxruntime()
    assert result.status is Status.OK, result.detail
    assert "CPUExecutionProvider" in result.detail
    assert check_onnxruntime(_missing).status is Status.FAIL


def test_onnxruntime_that_cannot_run_is_a_failure() -> None:
    def broken(name: str) -> ModuleType:
        module = ModuleType(name)
        module.SessionOptions = lambda: (_ for _ in ()).throw(RuntimeError("bad build"))  # type: ignore[attr-defined]
        return module

    result = check_onnxruntime(broken)
    assert result.status is Status.FAIL
    assert "bad build" in result.detail


def test_eval_extra() -> None:
    assert check_eval_extra().status is Status.OK
    assert check_eval_extra(_missing).status is Status.WARN


def test_thermal() -> None:
    full = check_thermal(_Sensor(ThermalReading(55.0, None), ThermalReading(55.5, False)), "linux")
    assert full.status is Status.OK
    assert "CPU 55.0 °C" in full.detail
    windows = check_thermal(NullThermalSource(), "win32")
    assert windows.status is Status.WARN
    assert "Windows" in windows.detail

    class Broken:
        def read(self) -> ThermalReading:
            raise OSError("sensor gone")

    assert check_thermal(Broken(), "linux").status is Status.WARN


def test_nvidia() -> None:
    ok = check_nvidia(lambda argv, timeout: SMI, has_nvidia_pci=True)
    assert ok.status is Status.OK
    assert "RTX 5080 (driver 580.95.05, 16303 MiB)" in ok.detail
    assert check_nvidia(_no_command, has_nvidia_pci=False).status is Status.SKIP
    missing_driver = check_nvidia(_no_command, has_nvidia_pci=True)
    assert missing_driver.status is Status.FAIL
    assert check_nvidia(lambda argv, timeout: "", has_nvidia_pci=False).status is Status.SKIP


def _pci(vendor: int, device: int, driver: str | None) -> PciDevice:
    return PciDevice("0000:03:00.0", 0x120000, vendor, device, driver, "4.23.0" if driver else None)


def test_npus_by_vendor_id() -> None:
    hailo, axelera, deepx = NPU_VENDORS
    devices = [
        _pci(hailo.vendor_id, 0x2864, "hailo_pci"),
        _pci(axelera.vendor_id, 0x1100, None),
        _pci(deepx.vendor_id, 0x0100, "dxrt_driver"),
    ]
    tools = {"hailortcli": "/usr/bin/hailortcli"}
    checks = {c.name: c for c in check_npus(devices, tools.get, "linux")}
    assert checks["npu Hailo"].status is Status.OK
    assert "Hailo-8 at 0000:03:00.0 (driver hailo_pci 4.23.0)" in checks["npu Hailo"].detail
    assert checks["npu Axelera AI"].status is Status.FAIL
    assert "install Voyager SDK" in checks["npu Axelera AI"].detail
    assert checks["npu DEEPX"].status is Status.WARN
    assert "`dxrt-cli` not on PATH" in checks["npu DEEPX"].detail
    unknown = check_npus([_pci(hailo.vendor_id, 0x9999, "hailo_pci")], tools.get, "linux")[0]
    assert "device 9999" in unknown.detail
    none = check_npus([], tools.get, "linux")
    assert {c.status for c in none} == {Status.SKIP}
    windows = check_npus(devices, tools.get, "win32")
    assert [c.status for c in windows] == [Status.SKIP]


def test_disk(tmp_path: Path) -> None:
    assert check_disk(tmp_path / "not" / "yet", usage=lambda p: 50 * 1024**3).status is Status.OK
    low = check_disk(tmp_path, usage=lambda p: 1024**3)
    assert low.status is Status.WARN

    def fails(path: Path) -> int:
        raise OSError("denied")

    assert check_disk(tmp_path, usage=fails).status is Status.WARN
    assert check_disk(tmp_path).status in {Status.OK, Status.WARN}


def test_report_on_this_machine(tmp_path: Path) -> None:
    report = run_access_checks(
        discover(uuid.uuid4()),
        thermal=NullThermalSource(),
        cache_dir=tmp_path,
        run=_no_command,
        importer=importlib.import_module,
        which=lambda name: None,
    )
    names = [c.name for c in report.checks]
    assert names[:8] == [
        "python",
        "architecture",
        "onnxruntime",
        "openvino CPU",
        "onnxruntime-cuda",
        "onnxruntime-tensorrt",
        "accuracy evaluation",
        "thermal sensors",
    ]
    assert names[-1] == "disk space"
    assert not report.failed, report.lines()
    data = json.loads(json.dumps(report.to_json()))
    assert data["checks"][0] == {
        "name": "python",
        "status": "ok",
        "detail": report.checks[0].detail,
    }
    assert "fingerprint" in data
    assert all(line[:4].strip() in {"OK", "WARN", "FAIL", "SKIP"} for line in report.lines())


def test_failed_property() -> None:
    discovery = SimpleNamespace()
    from edgeforge.agent.access import Check  # noqa: PLC0415

    bad = AccessReport(discovery, (Check("x", Status.FAIL, "broken"),))  # type: ignore[arg-type]
    assert bad.failed


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "device",
            "check",
            "--home",
            str(tmp_path / "home"),
            "--cache-dir",
            str(tmp_path),
            "--json",
        ]
    )
    out = capsys.readouterr().out
    report = json.loads(out)
    assert code == (1 if any(c["status"] == "fail" for c in report["checks"]) else 0)
    assert main(
        ["device", "check", "--home", str(tmp_path / "home"), "--cache-dir", str(tmp_path)]
    ) in {0, 1}
    text = capsys.readouterr().out
    assert "python" in text


# ------------------------------------------------------------------------ openvino


class _FakeOpenVino:
    name = "openvino"
    repeat_target = "x:y"

    def __init__(
        self,
        version: str | None = "2026.5.1",
        devices: tuple[str, ...] = ("CPU", "GPU"),
        broken: str | None = None,
        wrong: str | None = None,
    ) -> None:
        self._version = version
        self._devices = devices
        self._broken = broken
        self._wrong = wrong

    def version(self) -> str | None:
        return self._version

    def devices(self) -> tuple[str, ...]:
        return self._devices

    def precisions(self, device: str) -> frozenset[Precision]:
        return frozenset({Precision.FP32})

    def infer(self, model_path: Path, device: str, feeds: Mapping[str, Any]) -> dict[str, Any]:
        assert model_path.read_bytes() == RELU_ONNX
        if device == self._broken:
            msg = "GPU driver missing"
            raise BackendError(msg)
        x = feeds["x"]
        return {"y": x if device == self._wrong else np.maximum(x, 0)}


def test_openvino_not_installed_is_skipped() -> None:
    (check,) = check_openvino(_FakeOpenVino(version=None))  # type: ignore[arg-type]
    assert check.status is Status.SKIP


def test_openvino_without_devices_fails() -> None:
    (check,) = check_openvino(_FakeOpenVino(devices=()))  # type: ignore[arg-type]
    assert check.status is Status.FAIL
    assert "no device is usable" in check.detail


def test_openvino_reports_each_device() -> None:
    checks = check_openvino(_FakeOpenVino(broken="GPU"))  # type: ignore[arg-type]
    assert [(c.name, c.status) for c in checks] == [
        ("openvino CPU", Status.OK),
        ("openvino GPU", Status.FAIL),
    ]
    assert "precisions: fp32" in checks[0].detail
    assert "GPU driver missing" in checks[1].detail


def test_openvino_wrong_result_fails() -> None:
    checks = check_openvino(_FakeOpenVino(wrong="CPU"))  # type: ignore[arg-type]
    assert checks[0].status is Status.FAIL
    assert "wrong result" in checks[0].detail


def test_real_openvino_runs_on_cpu() -> None:
    checks = {c.name: c for c in check_openvino()}
    assert checks["openvino CPU"].status is Status.OK
