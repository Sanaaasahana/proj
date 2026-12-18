"""Diagnose one model on one backend, device and precision (ADR 0032).

The Doctor combines four sources, cheapest first, and stops trusting a model as soon
as one of them says it cannot run:

1. **Sandboxed inspection** (ADR 0030): a hostile or broken file fails here and is
   never handed to a runtime.
2. **The backend and device**: is the runtime installed, is the device present, what
   does the hardware status record say (ADR 0031), is the precision offered.
3. **Static model checks**: runtime-specific operator domains, dynamic dimensions,
   model size against the machine's memory.
4. **A trial run** in a child process under time and memory limits: the backend
   compiles the model at the requested precision and runs it once on random inputs.
   Runtime errors are translated into findings (an operator with no implementation,
   an opset too new) with the raw message kept.

Every finding carries a code, a severity, the evidence and a suggested fix.
"""

from __future__ import annotations

import platform
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from edgeforge.backends import BackendError, UnknownBackendError, get_backend
from edgeforge.backends.base import (
    Backend,
    Numerics,
    UnsupportedError,
    check_precision,
    normalize_device,
)
from edgeforge.contracts.benchmark import Precision
from edgeforge.contracts.hardware import HardwareStatus, HardwareStatusReport
from edgeforge.modelio.inspect import DEFAULT_LIMITS as INSPECT_LIMITS
from edgeforge.modelio.inspect import InspectionError, OnnxSummary, inspect_model
from edgeforge.runner import Limits, RunOutcome, RunStatus, TaskSpec, run_task

TRIAL_TARGET: Final = "edgeforge.doctor.trial:trial_task"
DEFAULT_TRIAL_LIMITS: Final = Limits(timeout_s=300, memory_bytes=4 * 1024**3)
"""A trial never takes more than this, so diagnosing cannot take a machine down."""
MEMORY_WARNING_FRACTION: Final = 0.5
"""Weights above this share of the machine's RAM get a warning."""


class Severity(StrEnum):
    """How much a finding matters."""

    ERROR = "error"
    """The model will not run as asked."""
    WARNING = "warning"
    """It may run, but something will be slow, approximate or unproven."""
    INFO = "info"


class Verdict(StrEnum):
    """The overall answer."""

    RUNS = "runs"
    RUNS_WITH_WARNINGS = "runs_with_warnings"
    WILL_NOT_RUN = "will_not_run"
    UNKNOWN = "unknown"
    """No error found, but the trial was not run, so running is not proven."""


@dataclass(frozen=True, slots=True)
class Finding:
    """One thing the Doctor found."""

    code: str
    severity: Severity
    message: str
    fix: str = ""
    evidence: str = ""


@dataclass(frozen=True, slots=True)
class Diagnosis:
    """Everything the Doctor found for one model, backend, device and precision."""

    model: str
    backend: str
    device: str
    precision: Precision
    findings: tuple[Finding, ...]
    trial_ran: bool
    summary: OnnxSummary | None = field(default=None, repr=False)

    @property
    def verdict(self) -> Verdict:
        """Errors decide first; then whether a trial proved the model runs."""
        if any(f.severity is Severity.ERROR for f in self.findings):
            return Verdict.WILL_NOT_RUN
        if not self.trial_ran:
            return Verdict.UNKNOWN
        if any(f.severity is Severity.WARNING for f in self.findings):
            return Verdict.RUNS_WITH_WARNINGS
        return Verdict.RUNS

    def to_json(self) -> dict[str, Any]:
        """Plain JSON-ready dict."""
        return {
            "model": self.model,
            "backend": self.backend,
            "device": self.device,
            "precision": self.precision.value,
            "verdict": self.verdict.value,
            "trial_ran": self.trial_ran,
            "findings": [{**asdict(f), "severity": f.severity.value} for f in self.findings],
        }

    def lines(self) -> list[str]:
        """Human-readable report."""
        out = [
            f"{self.model} on {self.backend} {self.device} at {self.precision.value}: "
            f"{self.verdict.value.replace('_', ' ')}"
        ]
        for f in self.findings:
            out.append(f"  {f.severity.value.upper():7} [{f.code}] {f.message}")
            if f.fix:
                out.append(f"          fix: {f.fix}")
        return out


@dataclass(frozen=True, slots=True)
class _Pattern:
    regex: re.Pattern[str]
    code: str
    message: Callable[[re.Match[str]], str]
    fix: str


# Patterns are taken from the runtimes' real messages (checked against ONNX Runtime 1.32
# and OpenVINO 2026.5). Unknown messages still produce a finding with the raw text.
_PATTERNS: Final = (
    _Pattern(
        re.compile(r"Could not find an implementation for (\w+)\((\d+)\)"),
        "unsupported_operator",
        lambda m: f"ONNX Runtime has no kernel for {m[1]} (opset {m[2]}) with these types",
        "re-export with a supported type for that node (often float32), or try another backend",
    ),
    _Pattern(
        re.compile(r"([\w.]+):(\w+)\(-?\d+\) is not a registered function/op"),
        "unknown_operator",
        lambda m: f"operator {m[2]} from domain {m[1]} is unknown to ONNX Runtime",
        "re-export the model with standard ONNX operators only",
    ),
    _Pattern(
        re.compile(r"No conversion rule found for operations: (.+)"),
        "unsupported_operator",
        lambda m: f"OpenVINO cannot convert {m[1].strip()}",
        "replace those operators when exporting, or use ONNX Runtime for this model",
    ),
    _Pattern(
        re.compile(r"only \*guarantees\* support for models stamped with official released"),
        "opset_too_new",
        lambda _m: "the model's opset is newer than this ONNX Runtime supports",
        "export with an older opset (17 is widely supported) or upgrade the runtime",
    ),
    _Pattern(
        re.compile(r"Unsupported model IR version: (\d+)"),
        "ir_version_too_new",
        lambda m: f"ONNX IR version {m[1]} is newer than this runtime reads",
        "export with an older ONNX version or upgrade the runtime",
    ),
    _Pattern(
        re.compile(r"ran at (\w+) when (\w+) was requested"),
        "precision_not_honoured",
        lambda m: f"the device ran at {m[1]} although {m[2]} was requested",
        "pick a precision listed by `edgeforge device check` for this device",
    ),
)


def explain_error(text: str) -> Finding:
    """Turn a runtime error message into a finding; unknown messages are kept raw."""
    for pattern in _PATTERNS:
        match = pattern.regex.search(text)
        if match:
            return Finding(
                pattern.code, Severity.ERROR, pattern.message(match), pattern.fix, text[:2000]
            )
    return Finding(
        "runtime_error",
        Severity.ERROR,
        "the runtime refused the model",
        "read the evidence; if it names an operator or type, re-export without it",
        text[:2000],
    )


def diagnose(
    model_path: Path,
    backend_name: str,
    device: str = "CPU",
    precision: Precision = Precision.FP32,
    *,
    status: HardwareStatusReport | None = None,
    ram_bytes: int | None = None,
    trial: bool = True,
    trial_limits: Limits = DEFAULT_TRIAL_LIMITS,
    inspect_limits: Limits = INSPECT_LIMITS,
    runner: Callable[[TaskSpec, Limits], RunOutcome] = run_task,
    machine: str | None = None,
) -> Diagnosis:
    """Diagnose ``model_path`` on ``backend_name``/``device`` at ``precision``.

    ``machine`` is the CPU architecture (default: this machine's, ``platform.machine()``).
    """
    wanted = normalize_device(device)
    findings: list[Finding] = []

    def done(*, trial_ran: bool = False, summary: OnnxSummary | None = None) -> Diagnosis:
        return Diagnosis(
            model_path.name, backend_name, wanted, precision, tuple(findings), trial_ran, summary
        )

    try:
        summary = inspect_model(model_path, inspect_limits)
    except InspectionError as exc:
        findings.append(
            Finding(
                "inspection_failed",
                Severity.ERROR,
                str(exc),
                "fix the file as the message says; EdgeForge will not open it otherwise",
            )
        )
        return done()

    backend = _backend_findings(
        backend_name, wanted, precision, status, findings, numerics=summary.numerics
    )
    findings.extend(_static_findings(summary, backend_name, wanted, model_path, ram_bytes))
    findings.extend(
        _int8_findings(summary, backend_name, wanted, precision, machine or platform.machine())
    )
    if backend is None or any(f.severity is Severity.ERROR for f in findings) or not trial:
        if not trial and not any(f.severity is Severity.ERROR for f in findings):
            findings.append(
                Finding(
                    "trial_skipped",
                    Severity.INFO,
                    "no trial run, so running is not proven",
                    "run without --no-trial",
                )
            )
        return done(summary=summary)

    findings.extend(
        _trial(model_path, backend_name, wanted, precision, limits=trial_limits, runner=runner)
    )
    return done(trial_ran=True, summary=summary)


def _backend_findings(
    name: str,
    device: str,
    precision: Precision,
    status: HardwareStatusReport | None,
    findings: list[Finding],
    *,
    numerics: Numerics,
) -> Backend | None:
    try:
        backend = get_backend(name)
    except UnknownBackendError as exc:
        findings.append(Finding("unknown_backend", Severity.ERROR, str(exc)))
        return None
    except BackendError as exc:
        findings.append(Finding("backend_broken", Severity.ERROR, str(exc)))
        return None
    version = backend.version()
    if version is None:
        findings.append(
            Finding(
                "backend_not_installed",
                Severity.ERROR,
                f"{name} is not installed here",
                f"pip install 'edgeforge[{name}]'",
            )
        )
        return None
    devices = backend.devices()
    if device not in devices:
        findings.append(
            Finding(
                "device_unavailable",
                Severity.ERROR,
                f"{name} cannot use {device} here (available: {', '.join(devices) or 'none'})",
                "check drivers with `edgeforge device check`, or pick an available device",
            )
        )
        return None
    try:
        check_precision(backend, device, precision, numerics)
    except UnsupportedError as exc:
        findings.append(
            Finding(
                "precision_unsupported",
                Severity.ERROR,
                str(exc),
                _precision_fix(backend, device, precision, numerics),
            )
        )
    findings.extend(_status_findings(name, device, version, status))
    return backend


def _precision_fix(backend: Backend, device: str, precision: Precision, numerics: Numerics) -> str:
    if numerics.quantization is not None:
        if precision is not Precision.INT8:
            return "diagnose it at int8, or use the float model it was quantized from"
        return "pick a backend that runs it, or quantize the float model to QDQ"
    stored = numerics.weights
    if stored is not Precision.FP32 and precision is not stored:
        return f"diagnose it at {stored.value}, or use the FP32 model it was converted from"
    shown = ", ".join(sorted(p.value for p in backend.precisions(device))) or "none"
    fix = f"use one of: {shown}"
    if precision is Precision.INT8:
        if backend.quantized_formats:
            fix += "; or quantize the model to INT8 first (`edgeforge quantize`)"
        else:
            fix += f"; {backend.name} runs no quantized models"
    elif stored is not Precision.FP32:
        fix = f"{backend.name} on {device} cannot run {stored.value} models; pick another backend"
    return fix


def _status_findings(
    name: str, device: str, version: str, status: HardwareStatusReport | None
) -> list[Finding]:
    if status is None:
        return []
    entry = next(
        (
            e
            for e in status.entries
            if e.backend == name and normalize_device(e.device or "") == device
        ),
        None,
    )
    run_status = "edgeforge device status --conformance"
    if entry is None:
        return [
            Finding(
                "status_missing",
                Severity.WARNING,
                f"the hardware status record does not list {name} {device}",
                f"refresh it with `{run_status}`",
            )
        ]
    if entry.runtime_version != version:
        return [
            Finding(
                "status_stale",
                Severity.WARNING,
                f"the status record is for {name} {entry.runtime_version}, installed is {version}",
                f"refresh it with `{run_status}`",
            )
        ]
    if entry.status is HardwareStatus.UNSUPPORTED:
        return [
            Finding(
                "pair_unsupported",
                Severity.ERROR,
                f"{name} {device} is recorded as unsupported here",
                "fix what the record's reason names, then rerun the conformance suite",
                entry.reason,
            )
        ]
    if entry.status is HardwareStatus.UNTESTED:
        return [
            Finding(
                "pair_untested",
                Severity.WARNING,
                f"{name} {device} has not passed the conformance suite here",
                f"run `{run_status}`",
            )
        ]
    return []


def _static_findings(
    summary: OnnxSummary,
    backend: str,
    device: str,
    model_path: Path,
    ram_bytes: int | None,
) -> list[Finding]:
    findings = []
    if summary.nonstandard_domains and backend != "onnxruntime":
        contrib = sorted(k for k in summary.operators if "::" in k)
        findings.append(
            Finding(
                "runtime_specific_operators",
                Severity.ERROR,
                f"the model uses ONNX Runtime contrib operators, which {backend} does not have",
                "re-export without ONNX Runtime graph optimisations (they add com.microsoft "
                "ops), or use onnxruntime",
                ", ".join(contrib),
            )
        )
    dynamic = [
        f"{t.name}{list(t.shape)}"
        for t in summary.inputs
        if any(not isinstance(d, int) for d in t.shape)
    ]
    if dynamic:
        findings.append(
            Finding(
                "dynamic_shapes",
                Severity.WARNING if device != "CPU" else Severity.INFO,
                f"inputs with dynamic dimensions: {', '.join(dynamic)}",
                "benchmarks fix them from the manifest's input_shapes; accelerators compile "
                "faster with fixed shapes, so export with fixed dimensions where you can",
            )
        )
    weights = model_path.stat().st_size + sum(f.size_bytes for f in summary.external_files)
    if ram_bytes is not None and weights > ram_bytes * MEMORY_WARNING_FRACTION:
        findings.append(
            Finding(
                "model_too_large",
                Severity.WARNING,
                f"the model's files ({weights / 2**20:.0f} MiB) exceed half this machine's "
                f"memory ({ram_bytes / 2**20:.0f} MiB)",
                "use a smaller model or a lower precision",
            )
        )
    return findings


X86_MACHINES: Final = frozenset({"x86_64", "amd64", "x64", "i386", "i686"})


def _int8_findings(
    summary: OnnxSummary, backend: str, device: str, precision: Precision, machine: str
) -> list[Finding]:
    """Signed-INT8 QDQ on ONNX Runtime CPU (x86) is often slower than FP32 (ADR 0043).

    On x86 ONNX Runtime's CPU provider does not fuse QDQ nodes with int8 (signed)
    activations into integer kernels by default, so convolutions run in float between
    dequantize and quantize nodes; when fusion is forced, its signed x signed kernels
    are slower still. The QDQ files ``edgeforge quantize`` makes have signed (S8S8,
    zero point 0) activations, which TensorRT needs. A QDQ file with unsigned
    activations stores uint8 zero points, so no uint8 tensor means signed activations.
    """
    if (
        backend != "onnxruntime"
        or device != "CPU"
        or precision is not Precision.INT8
        or summary.numerics.quantization != "qdq"
        or machine.lower() not in X86_MACHINES
        or summary.weight_elements.get("uint8", 0) > 0
    ):
        return []
    return [
        Finding(
            "int8_signed_activations_slow_on_x86_cpu",
            Severity.WARNING,
            "ONNX Runtime CPU on x86 does not fuse QDQ with signed INT8 activations into "
            "integer kernels by default, so this INT8 file usually runs slower than FP32",
            "on Intel CPUs use OpenVINO for INT8, or keep FP32 on onnxruntime; "
            "`edgeforge plan` and `edgeforge fit` set INT8 aside where it measured no "
            "faster than FP32",
            "QDQ file with int8 zero points and no uint8 tensors; on yolox-s "
            "(2 threads) this measured 230 ms vs 104 ms FP32, and 47 ms with uint8 "
            "activations",
        )
    ]


def _trial(
    model_path: Path,
    backend: str,
    device: str,
    precision: Precision,
    *,
    limits: Limits,
    runner: Callable[[TaskSpec, Limits], RunOutcome],
) -> Sequence[Finding]:
    payload = {
        "model_path": str(model_path),
        "backend": backend,
        "device": device,
        "precision": precision.value,
    }
    outcome = runner(TaskSpec(TRIAL_TARGET, payload), limits)
    if outcome.status is RunStatus.SUCCEEDED:
        result = outcome.result if isinstance(outcome.result, dict) else {}
        return [
            Finding(
                "trial_passed",
                Severity.INFO,
                f"compiled and ran once in {outcome.duration_s:.1f} s",
                evidence=f"outputs: {result.get('outputs')}",
            )
        ]
    if outcome.status is RunStatus.TIMED_OUT:
        return [
            Finding(
                "trial_timeout",
                Severity.ERROR,
                f"compiling and running once took over {limits.timeout_s:g} s",
                "use a smaller model or fixed input shapes",
            )
        ]
    if outcome.status is RunStatus.MEMORY_EXCEEDED:
        return [
            Finding(
                "trial_memory",
                Severity.ERROR,
                f"compiling and running once needed over {limits.memory_bytes // 2**20} MiB",
                "use a smaller model or a lower precision",
            )
        ]
    message = outcome.error.message if outcome.error is not None else outcome.stderr_tail
    return [explain_error(message or f"trial {outcome.status.value}")]
