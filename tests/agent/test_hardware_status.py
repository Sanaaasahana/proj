"""Hardware status records derived from checks and conformance runs."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from edgeforge.agent.access import AccessReport, Check, Status
from edgeforge.agent.fingerprint import discover
from edgeforge.agent.hardware_status import derive_status, run_all_conformance
from edgeforge.backends.conformance import CaseResult, CaseStatus, ConformanceReport
from edgeforge.backends.onnxruntime import OnnxRuntimeBackend
from edgeforge.cli import main
from edgeforge.contracts.hardware import HardwareStatus, HardwareStatusReport
from edgeforge.contracts.io import ContractError, load_file, validate_document

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)
DISCOVERY = discover(uuid.uuid4())


class _Gpu(OnnxRuntimeBackend):
    """A backend with a CPU and a GPU device, for derivation tests only."""

    name = "fakert"

    def devices(self) -> tuple[str, ...]:
        return ("CPU", "GPU")


class _Missing(OnnxRuntimeBackend):
    name = "missing"

    def version(self) -> str | None:
        return None


def _access(*checks: Check) -> AccessReport:
    return AccessReport(DISCOVERY, checks)


def _report(name: str, device: str, *failed: str) -> tuple[ConformanceReport, datetime]:
    results = [CaseResult("identity", CaseStatus.PASSED), CaseResult("inspect", CaseStatus.SKIPPED)]
    results += [CaseResult(n, CaseStatus.FAILED, f"{n} broke\nsecond line") for n in failed]
    return ConformanceReport(name, device, tuple(results)), NOW


def _by_target(record: HardwareStatusReport) -> dict[str, Any]:
    return {(e.backend and f"{e.backend} {e.device}") or e.hardware: e for e in record.entries}


def test_without_conformance_everything_installed_is_untested() -> None:
    record = derive_status(_access(), [OnnxRuntimeBackend(), _Missing()], now=NOW)
    (entry,) = record.entries
    assert (entry.backend, entry.device, entry.status) == (
        "onnxruntime",
        "CPU",
        HardwareStatus.UNTESTED,
    )
    assert entry.hardware == DISCOVERY.fingerprint.cpu.model
    assert record.fingerprint_id == DISCOVERY.fingerprint.fingerprint_id
    assert record.generated_at == NOW


def test_conformance_decides_supported_and_unsupported() -> None:
    runs = {
        ("fakert", "CPU"): _report("fakert", "CPU"),
        ("fakert", "GPU"): _report("fakert", "GPU", "infer_fp32"),
    }
    entries = _by_target(derive_status(_access(), [_Gpu()], runs, now=NOW))
    cpu, gpu = entries["fakert CPU"], entries["fakert GPU"]
    assert cpu.status is HardwareStatus.SUPPORTED
    assert cpu.evidence.passed == ("identity",)
    assert cpu.evidence.skipped == ("inspect",)
    assert gpu.status is HardwareStatus.UNSUPPORTED
    assert gpu.reason == "conformance infer_fp32 failed: infer_fp32 broke"
    assert gpu.hardware == "GPU"


def test_failed_access_check_makes_a_pair_unsupported() -> None:
    access = _access(Check("fakert GPU", Status.FAIL, "cannot run a test model: no driver"))
    runs = {("fakert", "GPU"): _report("fakert", "GPU")}
    entries = _by_target(derive_status(access, [_Gpu()], runs, now=NOW))
    assert entries["fakert GPU"].status is HardwareStatus.UNSUPPORTED
    assert "no driver" in entries["fakert GPU"].reason
    assert entries["fakert CPU"].status is HardwareStatus.UNTESTED


def test_backend_wide_check_applies_to_its_device() -> None:
    access = _access(Check("onnxruntime", Status.FAIL, "wrong result from a test model"))
    (entry,) = derive_status(access, [OnnxRuntimeBackend()], now=NOW).entries
    assert entry.status is HardwareStatus.UNSUPPORTED


def test_adapterless_hardware_is_discovered() -> None:
    access = _access(
        Check("nvidia gpu", Status.OK, "NVIDIA GeForce RTX 5080, driver 580"),
        Check("npu hailo", Status.FAIL, "Hailo-8 at 0000:01:00.0 (driver none); no kernel driver"),
        Check("npu deepx", Status.SKIP, "no device on the PCI bus"),
    )
    entries = _by_target(derive_status(access, [], now=NOW))
    assert set(entries) == {"NVIDIA GPU", "NPU hailo"}
    assert all(e.status is HardwareStatus.DISCOVERED for e in entries.values())
    assert "no kernel driver" in entries["NPU hailo"].reason


def test_record_round_trips_through_the_contract() -> None:
    record = derive_status(
        _access(Check("nvidia gpu", Status.WARN, "x" * 3000)),
        [OnnxRuntimeBackend()],
        {("onnxruntime", "CPU"): _report("onnxruntime", "CPU")},
        now=NOW,
    )
    data = json.loads(json.dumps(record.model_dump(mode="json")))
    assert validate_document(HardwareStatusReport, data) == record
    assert record.status_of("onnxruntime", "cpu") is HardwareStatus.SUPPORTED
    assert record.status_of("openvino", "CPU") is None
    assert len(_by_target(record)["NVIDIA GPU"].reason) == 2000


def test_real_conformance_run_marks_onnxruntime_supported() -> None:
    backend = OnnxRuntimeBackend()
    runs = run_all_conformance([backend], clock=lambda: NOW)
    (entry,) = derive_status(_access(), [backend], runs, now=NOW).entries
    assert entry.status is HardwareStatus.SUPPORTED, entry.reason
    assert entry.evidence is not None
    assert entry.evidence.run_at == NOW


# ------------------------------------------------------------------ contract rules


def _entry(**fields: Any) -> dict[str, Any]:
    return {
        "hardware": "cpu",
        "backend": "onnxruntime",
        "device": "CPU",
        "runtime_version": "1.32.0",
        "status": "untested",
        "reason": "r",
        **fields,
    }


EVIDENCE = {"run_at": "2026-12-16T12:00:00Z", "passed": ["identity"]}


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (_entry(device=None), "given together"),
        (_entry(status="discovered"), "discovered hardware has no backend"),
        (_entry(runtime_version=None), "needs backend, device and runtime_version"),
        (_entry(status="supported"), "supported needs conformance evidence"),
        (
            _entry(status="supported", evidence={**EVIDENCE, "failed": ["inspect"]}),
            "supported needs conformance evidence",
        ),
        (
            _entry(status="supported", evidence={**EVIDENCE, "passed": [], "skipped": ["a"]}),
            "supported needs conformance evidence",
        ),
        (_entry(evidence=EVIDENCE), "untested entries carry no conformance evidence"),
        (
            _entry(status="unsupported", evidence={**EVIDENCE, "failed": ["identity"]}),
            "listed twice: identity",
        ),
        (_entry(status="unsupported", evidence={**EVIDENCE, "passed": []}), "lists no cases"),
    ],
)
def test_inconsistent_entries_are_refused(entry: dict[str, Any], message: str) -> None:
    data = {
        "schema_version": 1,
        "fingerprint_id": "sha256:" + "a" * 64,
        "hostname": "h",
        "generated_at": "2026-12-16T12:00:00Z",
        "edgeforge_version": "0.1.0",
        "entries": [entry],
    }
    with pytest.raises(ContractError, match=message):
        validate_document(HardwareStatusReport, data)


def test_repeated_pairs_are_refused() -> None:
    data = {
        "schema_version": 1,
        "fingerprint_id": "sha256:" + "a" * 64,
        "hostname": "h",
        "generated_at": "2026-12-16T12:00:00Z",
        "edgeforge_version": "0.1.0",
        "entries": [_entry(), _entry()],
    }
    with pytest.raises(ContractError, match="pairs repeat: onnxruntime/CPU"):
        validate_document(HardwareStatusReport, data)


# ----------------------------------------------------------------------------- CLI


def test_cli_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "status.json"
    args = ["device", "status", "--home", str(tmp_path / "home"), "--cache-dir", str(tmp_path)]
    assert main([*args, "--out", str(out)]) == 0
    assert "UNTESTED     onnxruntime CPU" in capsys.readouterr().out
    record = load_file(HardwareStatusReport, out)
    assert record.status_of("onnxruntime", "CPU") is HardwareStatus.UNTESTED
    assert main([*args, "--conformance", "--json"]) == 0
    printed = validate_document(HardwareStatusReport, json.loads(capsys.readouterr().out))
    assert printed.status_of("onnxruntime", "CPU") is HardwareStatus.SUPPORTED


def test_cli_status_unwritable_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["device", "status", "--home", str(tmp_path / "home"), "--cache-dir", str(tmp_path)]
    assert main([*args, "--out", str(tmp_path / "missing" / "s.json")]) == 1
    assert "cannot write" in capsys.readouterr().err
