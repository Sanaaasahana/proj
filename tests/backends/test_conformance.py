"""Every installed adapter passes the shared conformance suite on every device it has."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from edgeforge.backends import Backend, get_backend, installed_backends
from edgeforge.backends.base import Array, BackendError
from edgeforge.backends.conformance import (
    CASES,
    CaseStatus,
    ConformanceError,
    run_case,
    run_conformance,
)
from edgeforge.backends.onnxruntime import OnnxRuntimeBackend
from edgeforge.contracts.benchmark import Precision

PAIRS = [(b.name, d) for b in installed_backends() for d in b.devices()]


def test_onnxruntime_cpu_is_covered() -> None:
    assert ("onnxruntime", "CPU") in PAIRS


@pytest.mark.parametrize(("name", "device"), PAIRS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_conformance(name: str, device: str, case: str, tmp_path: Path) -> None:
    result = run_case(case, get_backend(name), device, tmp_path)
    assert result.status is not CaseStatus.FAILED, result.detail


# The suite must catch broken adapters, not only pass good ones.


class _WrongOutputs(OnnxRuntimeBackend):
    def infer(self, model_path: Path, device: str, feeds: Mapping[str, Array]) -> dict[str, Array]:
        outputs = super().infer(model_path, device, feeds)
        return {
            name: value + 1 if value.dtype.kind == "f" else value for name, value in outputs.items()
        }


class _CrashesOnBadInput(OnnxRuntimeBackend):
    def inspect(self, model_path: Path) -> Any:
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        return super().inspect(model_path)


class _IgnoresDevice(OnnxRuntimeBackend):
    def infer(self, model_path: Path, device: str, feeds: Mapping[str, Array]) -> dict[str, Array]:
        return super().infer(model_path, "CPU", feeds)


class _ClaimsFp16(OnnxRuntimeBackend):
    def precisions(self, device: str) -> frozenset[Precision]:
        return super().precisions(device) | {Precision.FP16}


class _LeaksInitializers(OnnxRuntimeBackend):
    def inspect(self, model_path: Path) -> Any:
        io = super().inspect(model_path)
        return type(io)(io.inputs + io.inputs, io.outputs)


@pytest.mark.parametrize(
    ("backend", "case", "message"),
    [
        (_WrongOutputs(), "infer_fp32", "differs from the reference"),
        (_CrashesOnBadInput(), "invalid_models", "raised FileNotFoundError"),
        (_IgnoresDevice(), "unknown_device", "infer\\(bad device\\) raised nothing"),
        (_ClaimsFp16(), "compile_each_precision", "does not convert models to fp16"),
        (_LeaksInitializers(), "inspect", "relu inputs are"),
    ],
)
def test_broken_adapters_fail(backend: Backend, case: str, message: str, tmp_path: Path) -> None:
    result = run_case(case, backend, "CPU", tmp_path)
    assert result.status is CaseStatus.FAILED
    assert re.search(message, result.detail), result.detail


def test_report_lists_failures(tmp_path: Path) -> None:
    report = run_conformance(_WrongOutputs(), "cpu", tmp_path / "work")
    assert report.device == "CPU"
    assert [r.name for r in report.results] == list(CASES)
    assert {r.name for r in report.failures} == {
        "infer_fp32",
        "compile_each_precision",
        "runs_prequantized",
    }
    with pytest.raises(ConformanceError, match="infer_fp32: relu: y differs"):
        report.raise_for_failures()


def test_work_folder_must_be_empty(tmp_path: Path) -> None:
    (tmp_path / "left-over").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        run_conformance(OnnxRuntimeBackend(), "CPU", tmp_path)


def test_unsupported_precision_case_skips_when_everything_is_claimed(tmp_path: Path) -> None:
    class _ClaimsAll(OnnxRuntimeBackend):
        def precisions(self, device: str) -> frozenset[Precision]:
            super().precisions(device)
            return frozenset(Precision)

    result = run_case("unsupported_precision", _ClaimsAll(), "CPU", tmp_path)
    assert result.status is CaseStatus.SKIPPED


def test_backend_errors_carry_through(tmp_path: Path) -> None:
    corrupt = tmp_path / "c.onnx"
    corrupt.write_bytes(b"\x00")
    with pytest.raises(BackendError, match=r"cannot load c\.onnx"):
        OnnxRuntimeBackend().inspect(corrupt)
