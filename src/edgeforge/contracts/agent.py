"""Device agent job protocol (schema version 1, first draft).

Device agents run on lab machines and talk to the server over outbound HTTPS only
(ADR 0007). The exchange is:

1. ``POST /agents`` with an :class:`AgentRegistration` (device fingerprint and
   capabilities); the server answers with a :class:`RegistrationAccepted`.
2. ``GET /agents/{id}/jobs/next`` long-polls; the server answers with a
   :class:`JobAssignment` when a matching job is claimed, or 204 when the poll times out.
3. While running, the agent sends :class:`LeaseRenewal` messages; each answer
   (:class:`LeaseRenewed`) extends the lease or tells the agent to cancel.
4. The agent posts a :class:`JobReport`: a measured result or a structured failure.
   Posting the same report again is harmless: the server records it once.

Separately, every agent sends an :class:`AgentHeartbeat` every
``HEARTBEAT_INTERVAL_S`` seconds, busy or idle; a device that misses
``MISSED_HEARTBEATS_OFFLINE`` in a row is shown offline (ADR 0016).

A job whose lease runs out without a report goes back to the queue, so a dropped
network or a crashed device never loses a job silently. The HTTP endpoints arrive with
the server; this module fixes the message formats. Frozen at the end of Phase 1.
"""

from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import (
    AnyHttpUrl,
    Field,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)

from edgeforge.contracts._base import (
    ContractModel,
    FiniteNonNegativeFloat,
    FinitePositiveFloat,
    Identifier,
    NonEmptyStr,
    PositiveInt,
    Sha256Digest,
    UtcDatetime,
    canonical_json,
    sha256_digest,
)
from edgeforge.contracts.benchmark import (
    BenchmarkManifest,
    BenchmarkResult,
    DatasetInput,
    ResultKind,
    check_result_matches_manifest,
    upgrade_manifest_document,
    upgrade_result_document,
)

AGENT_PROTOCOL_VERSION = 1
"""Schema version of the agent messages that embed no benchmark document."""
JOB_ASSIGNMENT_SCHEMA_VERSION = 2
"""Version 2 embeds a version 2 benchmark manifest (ADR 0017)."""
JOB_REPORT_SCHEMA_VERSION = 2
"""Version 2 embeds a version 2 benchmark result (ADR 0017)."""

HEARTBEAT_INTERVAL_S = 15.0
"""How often an agent sends an :class:`AgentHeartbeat` (ADR 0016)."""
MISSED_HEARTBEATS_OFFLINE = 3
"""A device that misses this many heartbeats in a row is offline (ADR 0016)."""

CpuFlag = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_.]{1,32}$", strict=True)]


class OperatingSystem(ContractModel):
    """The OS as the agent reports it."""

    name: NonEmptyStr = Field(description="e.g. 'Ubuntu', 'Windows', 'Raspberry Pi OS'.")
    version: NonEmptyStr
    kernel: NonEmptyStr | None = None


class Cpu(ContractModel):
    """CPU identity and the features that change inference speed."""

    model: NonEmptyStr
    architecture: Literal["x86_64", "aarch64", "armv7l"]
    physical_cores: PositiveInt
    logical_cores: PositiveInt
    flags: tuple[CpuFlag, ...] = Field(
        default=(), description="Instruction-set flags such as avx2 or neon; stored sorted."
    )

    @field_validator("flags")
    @classmethod
    def _sorted_unique_flags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            msg = "cpu flags must not repeat"
            raise ValueError(msg)
        return tuple(sorted(value))

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.logical_cores < self.physical_cores:
            msg = "logical_cores cannot be fewer than physical_cores"
            raise ValueError(msg)
        return self


class Accelerator(ContractModel):
    """A GPU or NPU attached to the machine."""

    kind: Literal["gpu", "npu"]
    vendor: NonEmptyStr
    model: NonEmptyStr
    driver_version: NonEmptyStr | None = None
    memory_bytes: PositiveInt | None = None


class FingerprintBody(ContractModel):
    """Everything an agent reports about its machine, without the hash."""

    machine_id: uuid.UUID = Field(
        description="Random id the agent creates once and keeps, so identical machines differ."
    )
    hostname: NonEmptyStr
    os: OperatingSystem
    cpu: Cpu
    ram_bytes: PositiveInt
    accelerators: tuple[Accelerator, ...] = ()
    runtimes: dict[Identifier, NonEmptyStr] = Field(
        default_factory=dict, description="Installed runtime versions, e.g. onnxruntime."
    )

    def compute_fingerprint_id(self) -> str:
        """Hash of everything except ``hostname`` and ``runtimes``.

        Renaming a machine or upgrading a runtime keeps its identity (runtime versions
        are recorded in every benchmark manifest instead), while a hardware, OS or
        driver change gives it a new one, because those change measurements.
        """
        identity = self.model_dump(mode="json", exclude={"hostname", "runtimes"})
        return sha256_digest(canonical_json(identity))


class DeviceFingerprint(FingerprintBody):
    """A machine description with its identifying hash."""

    fingerprint_id: Sha256Digest

    @classmethod
    def from_body(cls, body: FingerprintBody) -> DeviceFingerprint:
        """Attach the computed hash to a fingerprint body."""
        return cls.model_validate(
            {**body.model_dump(mode="json"), "fingerprint_id": body.compute_fingerprint_id()}
        )

    @model_validator(mode="after")
    def _id_matches_content(self) -> Self:
        expected = FingerprintBody.model_validate(
            self.model_dump(mode="json", exclude={"fingerprint_id"})
        ).compute_fingerprint_id()
        if self.fingerprint_id != expected:
            msg = f"fingerprint_id does not match the fingerprint (expected {expected})"
            raise ValueError(msg)
        return self


class Capability(ContractModel):
    """One backend on one device that the agent can run jobs on."""

    backend: Identifier = Field(description="e.g. 'onnxruntime', 'tensorrt', 'hailort'.")
    device: NonEmptyStr = Field(description="Runtime device string, e.g. 'cpu' or 'cuda:0'.")
    version: NonEmptyStr


class AgentRegistration(ContractModel):
    """Sent by an agent when it starts."""

    schema_version: Literal[1]
    agent_version: NonEmptyStr
    fingerprint: DeviceFingerprint
    capabilities: tuple[Capability, ...] = Field(min_length=1)
    max_concurrent_jobs: PositiveInt = Field(default=1, le=64)

    @model_validator(mode="after")
    def _unique_capabilities(self) -> Self:
        keys = [(c.backend, c.device) for c in self.capabilities]
        if len(set(keys)) != len(keys):
            msg = "capabilities must not repeat a (backend, device) pair"
            raise ValueError(msg)
        return self


class RegistrationAccepted(ContractModel):
    """The server's answer to a registration."""

    schema_version: Literal[1]
    agent_id: uuid.UUID
    device_id: uuid.UUID
    long_poll_timeout_s: FinitePositiveFloat = Field(le=300)
    lease_renew_interval_s: FinitePositiveFloat = Field(le=3600)


class ArtifactRef(ContractModel):
    """A file the agent must download, and verify, before running a job."""

    digest: Sha256Digest
    size_bytes: PositiveInt
    url: AnyHttpUrl | None = Field(
        default=None,
        description=(
            "Where to download it. Null when the agent's control plane serves artifacts "
            "by digest itself, as the local database mode does (ADR 0024)."
        ),
    )


class JobLimits(ContractModel):
    """Resource limits the agent applies to the job's child process."""

    timeout_s: FinitePositiveFloat = Field(le=24 * 3600)
    memory_bytes: PositiveInt


class JobAssignment(ContractModel):
    """A claimed job, sent by the server in answer to a poll."""

    schema_version: Literal[2]
    job_id: uuid.UUID
    kind: Literal["benchmark"]
    attempt: PositiveInt = Field(description="1 on the first try; counts retries.")
    lease_expires_at: UtcDatetime
    manifest: BenchmarkManifest
    artifacts: tuple[ArtifactRef, ...] = Field(min_length=1)
    limits: JobLimits

    @model_validator(mode="after")
    def _artifacts_cover_manifest(self) -> Self:
        digests = [a.digest for a in self.artifacts]
        if len(set(digests)) != len(digests):
            msg = "artifacts must not repeat"
            raise ValueError(msg)
        needed = {self.manifest.model.artifact}
        if isinstance(self.manifest.protocol.input, DatasetInput):
            needed.add(self.manifest.protocol.input.artifact)
        missing = sorted(needed - set(digests))
        if missing:
            msg = f"artifacts are missing files the manifest needs: {', '.join(missing)}"
            raise ValueError(msg)
        return self


class LeaseRenewal(ContractModel):
    """Sent by the agent while a job runs, to keep its lease."""

    schema_version: Literal[1]
    job_id: uuid.UUID
    attempt: PositiveInt
    progress: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)] | None = None
    message: Annotated[str, StringConstraints(max_length=500, strict=True)] | None = None


class LeaseRenewed(ContractModel):
    """The server's answer to a renewal."""

    schema_version: Literal[1]
    cancel: bool = Field(
        strict=True, description="True when the job was cancelled; stop and report 'cancelled'."
    )
    lease_expires_at: UtcDatetime = Field(description="New expiry; ignore when cancelling.")


class FailureCode(StrEnum):
    """Why a job failed, from the agent's point of view."""

    TIMEOUT = "timeout"
    MEMORY_LIMIT = "memory_limit"
    CRASHED = "crashed"
    TASK_ERROR = "task_error"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    DOWNLOAD_FAILED = "download_failed"
    UNSUPPORTED = "unsupported"
    INVALID_JOB = "invalid_job"
    CANCELLED = "cancelled"
    AGENT_ERROR = "agent_error"


NEVER_RETRYABLE = frozenset(
    {FailureCode.UNSUPPORTED, FailureCode.INVALID_JOB, FailureCode.CANCELLED}
)
"""Failures that would happen again on any retry, so the queue must not retry them."""


class JobSucceeded(ContractModel):
    """The job produced a measured result."""

    outcome: Literal["succeeded"]
    result: BenchmarkResult
    duration_s: FiniteNonNegativeFloat

    @model_validator(mode="after")
    def _measured_only(self) -> Self:
        if self.result.kind is not ResultKind.MEASURED:
            msg = "agents report measured results only"
            raise ValueError(msg)
        return self


class JobFailed(ContractModel):
    """The job did not produce a result."""

    outcome: Literal["failed"]
    failure: FailureCode
    message: Annotated[str, StringConstraints(min_length=1, max_length=4000, strict=True)]
    retryable: bool = Field(strict=True)
    details: dict[str, JsonValue] = Field(default_factory=dict)
    duration_s: FiniteNonNegativeFloat

    @model_validator(mode="after")
    def _retry_rules(self) -> Self:
        if self.retryable and self.failure in NEVER_RETRYABLE:
            msg = f"a {self.failure.value} failure cannot be retryable"
            raise ValueError(msg)
        return self


JobOutcome = Annotated[JobSucceeded | JobFailed, Field(discriminator="outcome")]


class JobReport(ContractModel):
    """Sent by the agent when a job ends."""

    schema_version: Literal[2]
    job_id: uuid.UUID
    attempt: PositiveInt
    report: JobOutcome


class RunningJob(ContractModel):
    """A job the agent is working on, as listed in a heartbeat."""

    job_id: uuid.UUID
    attempt: PositiveInt


class AgentHeartbeat(ContractModel):
    """Sent every ``HEARTBEAT_INTERVAL_S`` seconds, whether or not the agent is busy.

    It says the device is reachable. It does not renew job leases: those are renewed
    by :class:`LeaseRenewal`, which carries progress.
    """

    schema_version: Literal[1]
    device_id: uuid.UUID
    sent_at: UtcDatetime = Field(description="Agent clock; for diagnosing clock skew only.")
    running: tuple[RunningJob, ...] = Field(default=(), max_length=64)

    @field_validator("running")
    @classmethod
    def _jobs_unique(cls, running: tuple[RunningJob, ...]) -> tuple[RunningJob, ...]:
        ids = [job.job_id for job in running]
        if len(set(ids)) != len(ids):
            msg = "a job may appear only once in running"
            raise ValueError(msg)
        return running


class HeartbeatAck(ContractModel):
    """The server's answer to a heartbeat."""

    schema_version: Literal[1]
    heartbeat_interval_s: FinitePositiveFloat = Field(
        le=300, description="When to send the next heartbeat; the server may slow agents down."
    )


def upgrade_job_assignment_v1(data: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a version 1 assignment: only its embedded manifest changed."""
    return {**data, "manifest": upgrade_manifest_document(data.get("manifest"))}


def upgrade_job_report_v1(data: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a version 1 report: only an embedded success result changed."""
    report = data.get("report")
    if isinstance(report, dict) and "result" in report:
        report = {**report, "result": upgrade_result_document(report["result"])}
    return {**data, "report": report}


class ReportMismatchError(ValueError):
    """A report does not answer the assignment it is checked against."""


def check_report_matches_assignment(report: JobReport, assignment: JobAssignment) -> None:
    """Raise :class:`ReportMismatchError` unless ``report`` answers ``assignment``."""
    if report.job_id != assignment.job_id:
        msg = f"report is for job {report.job_id}, not {assignment.job_id}"
        raise ReportMismatchError(msg)
    if report.attempt != assignment.attempt:
        msg = (
            f"report is for attempt {report.attempt}, but the job is on attempt "
            f"{assignment.attempt}; it is stale"
        )
        raise ReportMismatchError(msg)
    if isinstance(report.report, JobSucceeded):
        try:
            check_result_matches_manifest(report.report.result, assignment.manifest)
        except ValueError as exc:
            raise ReportMismatchError(str(exc)) from exc
