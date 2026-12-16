"""Derive a machine's hardware status record from its checks (ADR 0031).

Inputs are what EdgeForge already measures: the access checks of
``edgeforge device check`` (ADR 0027), the installed backend adapters and, when it
was run, the conformance suite for each adapter and device (ADR 0028). Nothing here
probes hardware itself.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from edgeforge import __version__
from edgeforge.agent.access import AccessReport, Check, Status
from edgeforge.backends.base import Backend
from edgeforge.backends.conformance import CaseStatus, ConformanceReport, run_conformance
from edgeforge.contracts.hardware import (
    ConformanceEvidence,
    HardwareStatus,
    HardwareStatusEntry,
    HardwareStatusReport,
)

ConformanceRuns = Mapping[tuple[str, str], tuple[ConformanceReport, datetime]]
"""Conformance reports by (backend, device), with when each ran."""

ADAPTERLESS_CHECKS: Final = {"nvidia gpu": "NVIDIA GPU"}
"""Checks for hardware with no adapter yet, beyond the ``npu <vendor>`` checks."""
MAX_REASON: Final = 2000


def run_all_conformance(
    backends: Sequence[Backend],
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> dict[tuple[str, str], tuple[ConformanceReport, datetime]]:
    """Run the conformance suite for every backend and device, each in a fresh folder."""
    runs = {}
    for backend in backends:
        for device in backend.devices():
            started = clock()
            with tempfile.TemporaryDirectory(prefix="edgeforge-conformance-") as folder:
                report = run_conformance(backend, device, Path(folder) / "work")
            runs[(backend.name, device)] = (report, started)
    return runs


def derive_status(
    access: AccessReport,
    backends: Sequence[Backend],
    conformance: ConformanceRuns | None = None,
    *,
    now: datetime | None = None,
) -> HardwareStatusReport:
    """One entry per installed backend and device, plus adapterless accelerators."""
    fingerprint = access.discovery.fingerprint
    checks = {c.name: c for c in access.checks}
    entries = []
    for backend in backends:
        version = backend.version()
        if version is None:
            continue
        for device in backend.devices():
            entries.append(
                _backend_entry(
                    backend.name,
                    device,
                    version,
                    hardware=fingerprint.cpu.model if device == "CPU" else device,
                    check=checks.get(f"{backend.name} {device}") or checks.get(backend.name),
                    run=(conformance or {}).get((backend.name, device)),
                )
            )
    for check in access.checks:
        label = ADAPTERLESS_CHECKS.get(check.name)
        if label is None and check.name.startswith("npu "):
            label = f"NPU {check.name.removeprefix('npu ')}"
        if label is None or check.status is Status.SKIP:
            continue
        entries.append(
            HardwareStatusEntry(
                hardware=label,
                status=HardwareStatus.DISCOVERED,
                reason=_clip(f"no EdgeForge adapter yet; check: {check.detail}"),
            )
        )
    return HardwareStatusReport(
        schema_version=1,
        fingerprint_id=fingerprint.fingerprint_id,
        hostname=fingerprint.hostname,
        generated_at=now or datetime.now(UTC),
        edgeforge_version=__version__,
        entries=tuple(entries),
    )


def _backend_entry(
    backend: str,
    device: str,
    version: str,
    *,
    hardware: str,
    check: Check | None,
    run: tuple[ConformanceReport, datetime] | None,
) -> HardwareStatusEntry:
    evidence = None
    problems = []
    if check is not None and check.status is Status.FAIL:
        problems.append(f"access check failed: {check.detail}")
    if run is not None:
        report, started = run
        evidence = ConformanceEvidence(
            run_at=started,
            passed=_names(report, CaseStatus.PASSED),
            failed=_names(report, CaseStatus.FAILED),
            skipped=_names(report, CaseStatus.SKIPPED),
        )
        problems.extend(
            f"conformance {r.name} failed: {r.detail.splitlines()[0] if r.detail else ''}"
            for r in report.failures
        )
    if problems:
        status, reason = HardwareStatus.UNSUPPORTED, "; ".join(problems)
    elif evidence is not None:
        status = HardwareStatus.SUPPORTED
        reason = f"conformance suite passed ({len(evidence.passed)} cases)"
    else:
        status = HardwareStatus.UNTESTED
        reason = "runtime installed and device present; conformance suite not run"
    return HardwareStatusEntry(
        hardware=hardware[:256],
        backend=backend,
        device=device,
        runtime_version=version,
        status=status,
        reason=_clip(reason),
        evidence=evidence,
    )


def _names(report: ConformanceReport, status: CaseStatus) -> tuple[str, ...]:
    return tuple(r.name for r in report.results if r.status is status)


def _clip(text: str) -> str:
    return text if len(text) <= MAX_REASON else text[: MAX_REASON - 3] + "..."
