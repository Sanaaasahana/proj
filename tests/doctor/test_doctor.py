"""The Compatibility Doctor on good, broken and unsupported models."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import onnx
import pytest
from onnx import TensorProto, helper

from edgeforge.backends import get_backend
from edgeforge.backends.conformance import QDQ_AFFINE_ONNX
from edgeforge.cli import main
from edgeforge.contracts.benchmark import Precision
from edgeforge.contracts.hardware import HardwareStatusReport
from edgeforge.doctor import Severity, Verdict, diagnose, explain_error
from edgeforge.runner import Limits, RunOutcome, RunStatus, TaskError, TaskSpec
from tests.modelio.models import custom_op_model, matmul_model, set_external

ORT_VERSION = get_backend("onnxruntime").version()


def _single_op(path: Path, op: str, dtype: int, out_shape: list[int], domain: str = "") -> Path:
    graph = helper.make_graph(
        [helper.make_node(op, ["x"], ["y"], domain=domain)],
        "g",
        [helper.make_tensor_value_info("x", dtype, [3, 3])],
        [helper.make_tensor_value_info("y", dtype, out_shape)],
    )
    opsets = [helper.make_opsetid("", 17)] + ([helper.make_opsetid(domain, 1)] if domain else [])
    model = helper.make_model(graph, opset_imports=opsets)
    model.ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _codes(diagnosis: Any) -> list[str]:
    return [f.code for f in diagnosis.findings]


def test_good_model_runs(tmp_path: Path) -> None:
    result = diagnose(matmul_model(tmp_path / "m"), "onnxruntime")
    assert result.verdict is Verdict.RUNS
    assert _codes(result) == ["dynamic_shapes", "trial_passed"]
    assert result.findings[0].severity is Severity.INFO  # dynamic shapes are fine on CPU
    assert "'y': [1, 3]" in result.findings[1].evidence


def test_inspection_failure_stops_everything(tmp_path: Path) -> None:
    path = matmul_model(tmp_path / "m")
    set_external(path, {"location": "../w.bin"})
    result = diagnose(path, "onnxruntime")
    assert result.verdict is Verdict.WILL_NOT_RUN
    assert _codes(result) == ["inspection_failed"]
    assert not result.trial_ran


@pytest.mark.parametrize(
    ("backend", "device", "precision", "code"),
    [
        ("tvm", "CPU", Precision.FP32, "unknown_backend"),
        ("onnxruntime", "GPU", Precision.FP32, "device_unavailable"),
        ("onnxruntime", "CPU", Precision.INT8, "precision_unsupported"),
    ],
)
def test_backend_problems(
    tmp_path: Path, backend: str, device: str, precision: Precision, code: str
) -> None:
    result = diagnose(matmul_model(tmp_path / "m"), backend, device, precision)
    assert result.verdict is Verdict.WILL_NOT_RUN
    assert code in _codes(result)
    assert not result.trial_ran


def test_int8_fix_mentions_quantization(tmp_path: Path) -> None:
    result = diagnose(matmul_model(tmp_path / "m"), "onnxruntime", precision=Precision.INT8)
    (finding,) = [f for f in result.findings if f.code == "precision_unsupported"]
    assert "quantized first" in finding.message
    assert "edgeforge quantize" in finding.fix


def _qdq(tmp_path: Path) -> Path:
    path = tmp_path / "q" / "model.onnx"
    path.parent.mkdir()
    path.write_bytes(QDQ_AFFINE_ONNX)
    return path


def test_quantized_model_runs_as_int8(tmp_path: Path) -> None:
    result = diagnose(_qdq(tmp_path), "onnxruntime", precision=Precision.INT8)
    assert result.trial_ran
    assert result.verdict is not Verdict.WILL_NOT_RUN, result.findings
    assert "precision_unsupported" not in _codes(result)


def test_quantized_model_is_refused_at_fp32(tmp_path: Path) -> None:
    result = diagnose(_qdq(tmp_path), "onnxruntime")
    assert result.verdict is Verdict.WILL_NOT_RUN
    (finding,) = [f for f in result.findings if f.code == "precision_unsupported"]
    assert "already quantized (qdq)" in finding.message
    assert "int8" in finding.fix
    assert not result.trial_ran


def test_unsupported_operator_on_onnxruntime(tmp_path: Path) -> None:
    path = _single_op(tmp_path / "m" / "model.onnx", "HardSwish", TensorProto.DOUBLE, [3, 3])
    result = diagnose(path, "onnxruntime")
    assert result.verdict is Verdict.WILL_NOT_RUN
    finding = result.findings[-1]
    assert finding.code == "unsupported_operator"
    assert "HardSigmoid" in finding.message
    assert "Could not find an implementation" in finding.evidence


def test_unsupported_operator_on_openvino(tmp_path: Path) -> None:
    path = _single_op(tmp_path / "m" / "model.onnx", "Det", TensorProto.FLOAT, [])
    result = diagnose(path, "openvino")
    assert result.findings[-1].code == "unsupported_operator"
    assert "OpenVINO cannot convert Det-17" in result.findings[-1].message


def test_contrib_operators_are_refused_off_onnxruntime(tmp_path: Path) -> None:
    result = diagnose(custom_op_model(tmp_path / "m", "com.microsoft"), "openvino")
    assert "runtime_specific_operators" in _codes(result)
    assert "com.microsoft::Mystery" in result.findings[0].evidence
    assert not result.trial_ran


def test_no_trial_gives_unknown(tmp_path: Path) -> None:
    result = diagnose(matmul_model(tmp_path / "m"), "onnxruntime", trial=False)
    assert result.verdict is Verdict.UNKNOWN
    assert _codes(result)[-1] == "trial_skipped"


def test_large_model_warning(tmp_path: Path) -> None:
    result = diagnose(matmul_model(tmp_path / "m"), "onnxruntime", ram_bytes=100)
    assert result.verdict is Verdict.RUNS_WITH_WARNINGS
    assert "model_too_large" in _codes(result)


def _outcome(status: RunStatus, message: str = "") -> RunOutcome:
    if status is RunStatus.SUCCEEDED:
        return RunOutcome(status=status, result={"outputs": {}}, duration_s=0.1)
    return RunOutcome(
        status=status, error=TaskError(type="RuntimeError", message=message), duration_s=0.1
    )


@pytest.mark.parametrize(
    ("status", "message", "code"),
    [
        (RunStatus.TIMED_OUT, "timeout", "trial_timeout"),
        (RunStatus.MEMORY_EXCEEDED, "memory", "trial_memory"),
        (RunStatus.FAILED, "something odd happened", "runtime_error"),
        (RunStatus.CRASHED, "segfault", "runtime_error"),
    ],
)
def test_trial_outcomes(tmp_path: Path, status: RunStatus, message: str, code: str) -> None:
    def runner(spec: TaskSpec, limits: Limits) -> RunOutcome:
        assert spec.target == "edgeforge.doctor.trial:trial_task"
        assert limits.memory_bytes == 4 * 1024**3
        return _outcome(status, message)

    result = diagnose(matmul_model(tmp_path / "m"), "onnxruntime", runner=runner)
    assert result.verdict is Verdict.WILL_NOT_RUN
    assert result.findings[-1].code == code


@pytest.mark.parametrize(
    ("text", "code", "detail"),
    [
        (
            "Fatal error: com.microsoft:FancyOp(-1) is not a registered function/op",
            "unknown_operator",
            "FancyOp",
        ),
        (
            "ONNX Runtime only *guarantees* support for models stamped with official released "
            "onnx opset versions",
            "opset_too_new",
            "opset",
        ),
        (
            "Unsupported model IR version: 12, max supported IR version: 11",
            "ir_version_too_new",
            "12",
        ),
        ("GPU ran at f16 when fp32 was requested", "precision_not_honoured", "f16"),
    ],
)
def test_explain_error(text: str, code: str, detail: str) -> None:
    finding = explain_error(text)
    assert finding.code == code
    assert detail in finding.message
    assert finding.evidence == text


def _status(**entry: Any) -> HardwareStatusReport:
    return HardwareStatusReport.model_validate(
        {
            "schema_version": 1,
            "fingerprint_id": "sha256:" + "a" * 64,
            "hostname": "h",
            "generated_at": datetime(2026, 12, 16, tzinfo=UTC),
            "edgeforge_version": "0.1.0",
            "entries": [
                {
                    "hardware": "cpu",
                    "backend": "onnxruntime",
                    "device": "CPU",
                    "runtime_version": ORT_VERSION,
                    "status": "untested",
                    "reason": "not run",
                    **entry,
                }
            ],
        }
    )


@pytest.mark.parametrize(
    ("entry", "code", "verdict"),
    [
        ({}, "pair_untested", Verdict.RUNS_WITH_WARNINGS),
        ({"runtime_version": "0.0.1"}, "status_stale", Verdict.RUNS_WITH_WARNINGS),
        ({"backend": "openvino"}, "status_missing", Verdict.RUNS_WITH_WARNINGS),
        (
            {"status": "unsupported", "reason": "broken driver"},
            "pair_unsupported",
            Verdict.WILL_NOT_RUN,
        ),
    ],
)
def test_status_record(tmp_path: Path, entry: dict[str, Any], code: str, verdict: Verdict) -> None:
    result = diagnose(matmul_model(tmp_path / "m"), "onnxruntime", status=_status(**entry))
    assert code in _codes(result)
    assert result.verdict is verdict


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = matmul_model(tmp_path / "m")
    assert main(["doctor", str(path)]) == 0
    assert "on onnxruntime CPU at fp32: runs" in capsys.readouterr().out
    assert main(["doctor", str(path), "--precision", "int8", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "will_not_run"
    assert main(["doctor", str(path), "--no-trial"]) == 1
    assert "unknown" in capsys.readouterr().out
    status = tmp_path / "status.json"
    status.write_text(_status().model_dump_json(), encoding="utf-8")
    assert main(["doctor", str(path), "--status", str(status)]) == 0
    assert "pair_untested" in capsys.readouterr().out
    assert main(["doctor", str(path), "--status", str(tmp_path / "missing.json")]) == 1


def test_signed_int8_on_x86_onnxruntime_cpu_is_warned(tmp_path: Path) -> None:
    code = "int8_signed_activations_slow_on_x86_cpu"
    path = _qdq(tmp_path)  # symmetric int8 activations, as `edgeforge quantize` makes
    x86 = diagnose(path, "onnxruntime", precision=Precision.INT8, trial=False, machine="AMD64")
    (finding,) = [f for f in x86.findings if f.code == code]
    assert finding.severity is Severity.WARNING
    assert "OpenVINO" in finding.fix
    arm = diagnose(path, "onnxruntime", precision=Precision.INT8, trial=False, machine="aarch64")
    assert code not in _codes(arm)


def test_unsigned_int8_activations_are_not_warned() -> None:
    import dataclasses  # noqa: PLC0415

    from edgeforge.doctor.diagnose import _int8_findings  # noqa: PLC0415
    from edgeforge.modelio.inspect import inspect_in_process  # noqa: PLC0415

    signed = inspect_in_process_bytes(QDQ_AFFINE_ONNX, inspect_in_process)
    assert _int8_findings(signed, "onnxruntime", "CPU", Precision.INT8, "x86_64")
    unsigned = dataclasses.replace(signed, weight_elements={**signed.weight_elements, "uint8": 2})
    assert _int8_findings(unsigned, "onnxruntime", "CPU", Precision.INT8, "x86_64") == []
    assert _int8_findings(signed, "openvino", "CPU", Precision.INT8, "x86_64") == []
    assert _int8_findings(signed, "onnxruntime", "GPU", Precision.INT8, "x86_64") == []


def inspect_in_process_bytes(data: bytes, inspect: Any) -> Any:
    import tempfile  # noqa: PLC0415

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.onnx"
        path.write_bytes(data)
        return inspect(path)
