from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import Engine

from edgeforge.agent.control import (
    BENCHMARK_JOB,
    ControlPlaneError,
    LeaseLostError,
    LocalControlPlane,
    ReportRejectedError,
    benchmark_job_payload,
    report_digest,
    submit_benchmark,
)
from edgeforge.agent.fingerprint import discover
from edgeforge.contracts.agent import (
    AgentHeartbeat,
    AgentRegistration,
    Capability,
    FailureCode,
    JobFailed,
    JobLimits,
    JobReport,
    LeaseRenewal,
    RegistrationAccepted,
)
from edgeforge.db import make_engine, sqlite_url
from edgeforge.db.models import JobStatus
from edgeforge.storage.local import LocalArtifactStore
from tests.benchmark.models import ORT_VERSION, manifest_for, relu_model

LIMITS = JobLimits(timeout_s=60, memory_bytes=2 * 1024**3)
MACHINE = uuid.UUID("0b0c3a52-1f43-4c55-8f0e-5d4e0f6f9b21")


def _registration(backend: str = "onnxruntime") -> AgentRegistration:
    return AgentRegistration(
        schema_version=1,
        agent_version="0.1.0",
        fingerprint=discover(MACHINE).fingerprint,
        capabilities=(Capability(backend=backend, device="CPU", version=ORT_VERSION),),
    )


def _plane(db: Engine, store: LocalArtifactStore) -> LocalControlPlane:
    slept: list[float] = []
    return LocalControlPlane(
        db, store, sleep=slept.append, poll_interval_s=0.01, long_poll_timeout_s=0.05
    )


def _registered(
    plane: LocalControlPlane, backend: str = "onnxruntime"
) -> tuple[RegistrationAccepted, AgentRegistration]:
    registration = _registration(backend)
    return plane.register(registration), registration


def _submit(db: Engine, store: LocalArtifactStore, tmp_path: Path, **kw: object) -> uuid.UUID:
    model = relu_model(tmp_path / "m.onnx")
    plane = LocalControlPlane(db, store)
    return submit_benchmark(plane.queue, store, manifest_for(model), model, LIMITS, **kw)  # type: ignore[arg-type]


def test_registration_ids_and_timings(db: Engine, store: LocalArtifactStore) -> None:
    plane = _plane(db, store)
    first, registration = _registered(plane)
    second = plane.register(registration)
    assert first.device_id == second.device_id  # same machine, same device
    assert first.agent_id != second.agent_id  # a new agent process, a new lease owner
    assert first.lease_renew_interval_s < 60  # renewals well inside the 60 s lease
    ack = plane.heartbeat(
        AgentHeartbeat(schema_version=1, device_id=first.device_id, sent_at=datetime.now(UTC))
    )
    assert ack.heartbeat_interval_s == 15


def test_next_job_builds_an_assignment(
    db: Engine, store: LocalArtifactStore, tmp_path: Path
) -> None:
    job_id = _submit(db, store, tmp_path)
    plane = _plane(db, store)
    accepted, registration = _registered(plane)
    assignment = plane.next_job(accepted, registration)
    assert assignment is not None
    assert assignment.job_id == job_id
    assert assignment.attempt == 1
    assert assignment.limits == LIMITS
    [artifact] = assignment.artifacts
    assert artifact.digest == assignment.manifest.model.artifact
    assert artifact.url is None  # served by digest from the store
    assert artifact.size_bytes == store.size(artifact.digest)
    assert plane.next_job(accepted, registration) is None  # nothing left


def test_jobs_for_another_backend_are_not_taken(
    db: Engine, store: LocalArtifactStore, tmp_path: Path
) -> None:
    _submit(db, store, tmp_path)
    plane = _plane(db, store)
    accepted, registration = _registered(plane, backend="tensorrt")
    assert plane.next_job(accepted, registration) is None


def test_jobs_bound_to_another_device_are_not_taken(
    db: Engine, store: LocalArtifactStore, tmp_path: Path
) -> None:
    plane = _plane(db, store)
    accepted, registration = _registered(plane)
    other = plane.devices.register(
        discover(uuid.UUID("11111111-1111-4111-8111-111111111111")).fingerprint, name="other"
    )
    _submit(db, store, tmp_path, device_id=other)
    assert plane.next_job(accepted, registration) is None
    _submit(db, store, tmp_path, device_id=accepted.device_id)
    assert plane.next_job(accepted, registration) is not None


def test_invalid_payload_fails_the_job_for_good_and_polling_goes_on(
    db: Engine, store: LocalArtifactStore, tmp_path: Path
) -> None:
    plane = _plane(db, store)
    bad = plane.queue.enqueue(BENCHMARK_JOB, {"manifest": {"nonsense": True}})
    good = _submit(db, store, tmp_path)
    accepted, registration = _registered(plane)
    assignment = plane.next_job(accepted, registration)
    assert assignment is not None
    assert assignment.job_id == good
    snapshot = plane.queue.get(bad)
    assert snapshot is not None
    assert snapshot.status is JobStatus.FAILED
    assert snapshot.error is not None
    assert snapshot.error["report"]["failure"] == "invalid_job"
    assert snapshot.error["report"]["retryable"] is False


def test_renew_extends_cancels_or_loses(
    db: Engine, store: LocalArtifactStore, tmp_path: Path
) -> None:
    job_id = _submit(db, store, tmp_path)
    plane = _plane(db, store)
    accepted, registration = _registered(plane)
    assignment = plane.next_job(accepted, registration)
    assert assignment is not None
    renewal = LeaseRenewal(schema_version=1, job_id=job_id, attempt=1)
    renewed = plane.renew(accepted, renewal)
    assert renewed.cancel is False
    assert renewed.lease_expires_at >= assignment.lease_expires_at
    stale = LeaseRenewal(schema_version=1, job_id=job_id, attempt=2)
    with pytest.raises(LeaseLostError, match="attempt 2 is lost"):
        plane.renew(accepted, stale)
    plane.queue.cancel(job_id)
    assert plane.renew(accepted, renewal).cancel is True


def _failure(job_id: uuid.UUID, message: str = "boom") -> JobReport:
    return JobReport(
        schema_version=2,
        job_id=job_id,
        attempt=1,
        report=JobFailed(
            outcome="failed",
            failure=FailureCode.TASK_ERROR,
            message=message,
            retryable=False,
            duration_s=1.0,
        ),
    )


def test_reports_are_idempotent_and_conflicts_refused(
    db: Engine, store: LocalArtifactStore, tmp_path: Path
) -> None:
    job_id = _submit(db, store, tmp_path)
    plane = _plane(db, store)
    accepted, registration = _registered(plane)
    assert plane.next_job(accepted, registration) is not None
    report = _failure(job_id)
    plane.report(accepted, report)
    plane.report(accepted, report)  # the same report again is fine
    with pytest.raises(ReportRejectedError, match="conflict"):
        plane.report(accepted, _failure(job_id, "different"))
    snapshot = plane.queue.get(job_id)
    assert snapshot is not None
    assert snapshot.status is JobStatus.FAILED
    assert snapshot.error == report.model_dump(mode="json")


def test_report_from_a_stranger_is_rejected(
    db: Engine, store: LocalArtifactStore, tmp_path: Path
) -> None:
    job_id = _submit(db, store, tmp_path)
    plane = _plane(db, store)
    accepted, registration = _registered(plane)
    assert plane.next_job(accepted, registration) is not None
    stranger = accepted.model_copy(update={"agent_id": uuid.uuid4()})
    with pytest.raises(ReportRejectedError, match="rejected"):
        plane.report(stranger, _failure(job_id))


def test_report_digest_is_stable() -> None:
    job = uuid.uuid4()
    assert report_digest(_failure(job)) == report_digest(_failure(job))
    assert report_digest(_failure(job)) != report_digest(_failure(job, "other"))


def test_fetch_copies_from_the_store(db: Engine, store: LocalArtifactStore, tmp_path: Path) -> None:
    job_id = _submit(db, store, tmp_path)
    plane = _plane(db, store)
    accepted, registration = _registered(plane)
    assignment = plane.next_job(accepted, registration)
    assert assignment is not None
    target = tmp_path / "copy.onnx"
    plane.fetch_artifact(assignment.artifacts[0], target)
    assert target.read_bytes() == (tmp_path / "m.onnx").read_bytes()
    assert job_id == assignment.job_id


def test_database_failures_become_control_plane_errors(
    store: LocalArtifactStore, tmp_path: Path
) -> None:
    empty = make_engine(sqlite_url(tmp_path / "empty.db"))  # never migrated: no tables
    try:
        plane = _plane(empty, store)
        with pytest.raises(ControlPlaneError, match="registration failed"):
            plane.register(_registration())
        accepted = RegistrationAccepted(
            schema_version=1,
            agent_id=uuid.uuid4(),
            device_id=uuid.uuid4(),
            long_poll_timeout_s=1,
            lease_renew_interval_s=1,
        )
        with pytest.raises(ControlPlaneError, match="heartbeat failed"):
            plane.heartbeat(
                AgentHeartbeat(
                    schema_version=1, device_id=accepted.device_id, sent_at=datetime.now(UTC)
                )
            )
        with pytest.raises(ControlPlaneError, match="polling for jobs failed"):
            plane.next_job(accepted, _registration())
    finally:
        empty.dispose()


def test_unknown_device_heartbeat_is_a_control_plane_error(
    db: Engine, store: LocalArtifactStore
) -> None:
    with pytest.raises(ControlPlaneError, match="UnknownDeviceError"):
        _plane(db, store).heartbeat(
            AgentHeartbeat(schema_version=1, device_id=uuid.uuid4(), sent_at=datetime.now(UTC))
        )


def test_submit_checks_the_model_and_the_store(
    db: Engine, store: LocalArtifactStore, tmp_path: Path
) -> None:
    model = relu_model(tmp_path / "m.onnx")
    other = relu_model(tmp_path / "o.onnx", ["N", 3, 8, 9])
    plane = LocalControlPlane(db, store)
    with pytest.raises(ValueError, match="but the manifest names"):
        submit_benchmark(plane.queue, store, manifest_for(model), other, LIMITS)
    empty = LocalArtifactStore(tmp_path / "empty-store")
    with pytest.raises(ValueError, match="is not in the store"):
        benchmark_job_payload(manifest_for(model), empty, LIMITS)


def test_poll_settings_are_checked(db: Engine, store: LocalArtifactStore) -> None:
    with pytest.raises(ValueError, match="poll_interval_s"):
        LocalControlPlane(db, store, poll_interval_s=5, long_poll_timeout_s=1)
