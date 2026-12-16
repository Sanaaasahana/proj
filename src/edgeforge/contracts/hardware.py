"""Hardware status records: what EdgeForge can run on one machine, and the evidence (ADR 0031).

One record per machine (by fingerprint) lists every backend and device pair EdgeForge
could use there, plus accelerators it found but has no adapter for. Each pair has one
of four statuses:

* ``supported``: the backend conformance suite (ADR 0028) passed on this device with
  this runtime version; the record carries which cases ran;
* ``untested``: the runtime is installed and reports the device, and its access check
  passed, but the conformance suite has not been run here;
* ``discovered``: the hardware is present (an NVIDIA GPU, a PCIe NPU) but EdgeForge
  has no adapter for it yet, so nothing can run there;
* ``unsupported``: the conformance suite failed, or the access check for the runtime
  or hardware failed (no driver, test model wrong); the reason says which.

Records are evidence for one runtime version: an upgrade makes the old record stale,
and the device goes back to ``untested`` until the suite runs again.
"""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, model_validator

from edgeforge.contracts._base import (
    ContractModel,
    Identifier,
    NonEmptyStr,
    Sha256Digest,
    UtcDatetime,
)
from edgeforge.contracts.passport import Text

HARDWARE_STATUS_SCHEMA_VERSION = 1


class HardwareStatus(StrEnum):
    """How far EdgeForge can rely on one backend and device pair."""

    SUPPORTED = "supported"
    UNTESTED = "untested"
    DISCOVERED = "discovered"
    UNSUPPORTED = "unsupported"


class ConformanceEvidence(ContractModel):
    """Which conformance cases ran, and how each ended."""

    run_at: UtcDatetime
    passed: tuple[NonEmptyStr, ...]
    failed: tuple[NonEmptyStr, ...] = ()
    skipped: tuple[NonEmptyStr, ...] = ()

    @model_validator(mode="after")
    def _disjoint(self) -> Self:
        names = [*self.passed, *self.failed, *self.skipped]
        repeated = sorted(n for n, c in Counter(names).items() if c > 1)
        if repeated:
            msg = f"conformance cases listed twice: {', '.join(repeated)}"
            raise ValueError(msg)
        if not names:
            msg = "conformance evidence lists no cases"
            raise ValueError(msg)
        return self


class HardwareStatusEntry(ContractModel):
    """One backend and device pair, or one accelerator without an adapter."""

    hardware: NonEmptyStr = Field(description="What the device is, e.g. the CPU or GPU model.")
    backend: Identifier | None = Field(
        default=None, description="Adapter name; None for hardware no adapter covers."
    )
    device: NonEmptyStr | None = Field(default=None, description="The backend's device name.")
    runtime_version: NonEmptyStr | None = None
    status: HardwareStatus
    reason: Text
    evidence: ConformanceEvidence | None = None

    @model_validator(mode="after")
    def _status_matches_fields(self) -> Self:
        has_backend = self.backend is not None and self.device is not None
        if (self.backend is None) != (self.device is None):
            msg = "backend and device are given together or not at all"
            raise ValueError(msg)
        if self.status is HardwareStatus.DISCOVERED:
            if has_backend or self.evidence is not None:
                msg = "discovered hardware has no backend, device or evidence"
                raise ValueError(msg)
        elif not has_backend or self.runtime_version is None:
            msg = f"a {self.status.value} entry needs backend, device and runtime_version"
            raise ValueError(msg)
        if self.status is HardwareStatus.SUPPORTED and (
            self.evidence is None or self.evidence.failed or not self.evidence.passed
        ):
            msg = "supported needs conformance evidence with passed cases and no failed one"
            raise ValueError(msg)
        if self.status is HardwareStatus.UNTESTED and self.evidence is not None:
            msg = "untested entries carry no conformance evidence"
            raise ValueError(msg)
        return self


class HardwareStatusReport(ContractModel):
    """Every entry for one machine at one time."""

    schema_version: Literal[1]
    fingerprint_id: Sha256Digest
    hostname: NonEmptyStr
    generated_at: UtcDatetime
    edgeforge_version: NonEmptyStr
    entries: tuple[HardwareStatusEntry, ...]

    @model_validator(mode="after")
    def _unique_pairs(self) -> Self:
        pairs = [(e.backend, e.device) for e in self.entries if e.backend is not None]
        repeated = sorted(f"{b}/{d}" for (b, d), c in Counter(pairs).items() if c > 1)
        if repeated:
            msg = f"backend and device pairs repeat: {', '.join(repeated)}"
            raise ValueError(msg)
        return self

    def status_of(self, backend: str, device: str) -> HardwareStatus | None:
        """The status recorded for a pair, or None if the record does not list it."""
        wanted = device.strip().upper()
        for entry in self.entries:
            if entry.backend == backend and (entry.device or "").upper() == wanted:
                return entry.status
        return None


__all__ = [
    "HARDWARE_STATUS_SCHEMA_VERSION",
    "ConformanceEvidence",
    "HardwareStatus",
    "HardwareStatusEntry",
    "HardwareStatusReport",
]
