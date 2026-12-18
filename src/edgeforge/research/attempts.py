"""Attempts at the variants of a frozen experiment protocol (ADR 0039).

One attempt is one try at measuring a configuration on a device for a protocol. These
types are shared by the collector and the database store, and import nothing heavy.
"""

from __future__ import annotations

import enum
import uuid
from dataclasses import dataclass
from datetime import datetime

from edgeforge.research.environment import RepeatEnvironment


class AttemptRole(enum.StrEnum):
    """First measurement, or a measurement again with more repeats because it was noisy."""

    INITIAL = "initial"
    REMEASURE = "remeasure"


class AttemptStatus(enum.StrEnum):
    """Whether the attempt produced a measured result."""

    MEASURED = "measured"
    FAILED = "failed"


@dataclass(frozen=True)
class Attempt:
    """One attempt, as stored."""

    protocol: str
    protocol_hash: str
    device_name: str
    device_id: uuid.UUID
    fingerprint_id: str
    configuration_key: str
    model: str
    backend: str
    runtime_version: str
    role: AttemptRole
    status: AttemptStatus
    result_id: uuid.UUID | None = None
    used: bool = False
    """The one measured attempt per variant whose result the analysis takes."""
    noisy: bool = False
    """Its per-repeat p50 had a coefficient of variation above the protocol's limit."""
    p50_cv: float | None = None
    environment: tuple[RepeatEnvironment, ...] = ()
    error: str | None = None
    id: uuid.UUID | None = None
    created_at: datetime | None = None

    def __post_init__(self) -> None:
        if (self.status is AttemptStatus.MEASURED) != (self.result_id is not None):
            msg = "a measured attempt needs its result id, and only a measured one has one"
            raise ValueError(msg)
        if self.used and self.status is not AttemptStatus.MEASURED:
            msg = "only a measured attempt can be the one used"
            raise ValueError(msg)
