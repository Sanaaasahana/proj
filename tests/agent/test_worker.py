from __future__ import annotations

import threading
import time
import uuid
from importlib import metadata
from pathlib import Path

import pytest
from sqlalchemy import Engine

from edgeforge.agent.control import (
    ControlPlaneError,
    LeaseLostError,
    LocalControlPlane,
    ReportRejectedError,
    submit_benchmark,
)
from edgeforge.agent.worker import Agent, local_capabilities
from edgeforge.contracts.agent import (
    AgentHeartbeat,
    AgentRegistration,
    ArtifactRef,
    Capability,
    FailureCode,
    HeartbeatAck,
    JobAssignment,
    JobFailed,
    JobLimits,
    JobReport,
    JobSucceeded,
    LeaseRenewal,
    LeaseRenewed,
    RegistrationAccepted,
    check_report_matches_assignment,
)
from edgeforge.contracts.benchmark import BenchmarkManifest
from edgeforge.db.models import JobStatus
from edgeforge.storage.local import LocalArtifactStore
from tests.benchmark.models import ORT_VERSION, manifest_for, relu_model

LIMITS = JobLimits(timeout_s=120, memory_bytes=2 * 1024**3)


class Plane:
    """A LocalControlPlane with knobs for failures and counters for calls."""

    def __init__(self, db: Engine, store: LocalArtifactStore) -> None:
        self.inner = LocalControlPlane(
            db, store, sleep=lambda s: None, poll_interval_s=0.01, long_poll_timeout_s=0.05
        )
        self.renew_interval = 0.05
        self.fetches = 0
        self.heartbeats = 0
        self.reports: list[JobReport] = []
        self.report_failures = 0
        self.cancel = False
        self.lose_lease = False
        self.corrupt_fetch = False
        self.heartbeat_errors = 0

    def register(self, registration: AgentRegistration) -> RegistrationAccepted:
        accepted = self.inner.register(registration)
        return accepted.model_copy(update={"lease_renew_interval_s": self.renew_interval})

    def heartbeat(self, heartbeat: AgentHeartbeat) -> HeartbeatAck:
        self.heartbeats += 1
        if self.heartbeat_errors:
            self.heartbeat_errors -= 1
            raise ControlPlaneError("network down")
        self.inner.heartbeat(heartbeat)
        return HeartbeatAck(schema_version=1, heartbeat_interval_s=0.02)

    def next_job(
        self, accepted: RegistrationAccepted, registration: AgentRegistration
    ) -> JobAssignment | None:
        return self.inner.next_job(accepted, registration)

    def renew(self, accepted: RegistrationAccepted, renewal: LeaseRenewal) -> LeaseRenewed:
        if self.lose_lease:
            raise LeaseLostError("lease lost")
        answer = self.inner.renew(accepted, renewal)
        return answer.model_copy(update={"cancel": True}) if self.cancel else answer

    def report(self, accepted: RegistrationAccepted, report: JobReport) -> None:
        if self.report_failures:
            self.report_failures -= 1
            raise ControlPlaneError("network down")
        self.reports.append(report)
        self.inner.report(accepted, report)

    def fetch_artifact(self, ref: ArtifactRef, destination: Path) -> None:
        self.fetches += 1
        if self.corrupt_fetch:
            destination.write_bytes(b"x" * ref.size_bytes)
            return
        self.inner.fetch_artifact(ref, destination)


@pytest.fixture
def plane(db: Engine, store: LocalArtifactStore) -> Plane:
    return Plane(db, store)


def _agent(plane: Plane, tmp_path: Path, **kw: object) -> Agent:
    slept: list[float] = []
    agent = Agent(plane, tmp_path / "agent-home", sleep=slept.append, **kw)  # type: ignore[arg-type]
    agent.register()
    return agent


def _submit(
    plane: Plane,
    store: LocalArtifactStore,
    tmp_path: Path,
    manifest: BenchmarkManifest | None = None,
    limits: JobLimits = LIMITS,
) -> tuple[uuid.UUID, BenchmarkManifest]:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest or manifest_for(model)
    job_id = submit_benchmark(plane.inner.queue, store, manifest, model, limits)
    return job_id, manifest


def test_capabilities_list_every_installed_backend_and_device() -> None:
    capabilities = local_capabilities()
    assert Capability(backend="onnxruntime", device="CPU", version=ORT_VERSION) in capabilities
    openvino = Capability(backend="openvino", device="CPU", version=metadata.version("openvino"))
    assert openvino in capabilities
    assert len({(c.backend, c.device) for c in capabilities}) == len(capabilities)


def test_agent_runs_a_job_end_to_end(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    job_id, manifest = _submit(plane, store, tmp_path)
    agent = _agent(plane, tmp_path)
    assignment = plane.inner.next_job(*agent._registered())
    assert assignment is not None
    report = agent.execute(assignment)
    assert isinstance(report.report, JobSucceeded)
    check_report_matches_assignment(report, assignment)
    assert agent.deliver(report) is True
    snapshot = plane.inner.queue.get(job_id)
    assert snapshot is not None
    assert snapshot.status is JobStatus.SUCCEEDED
    assert snapshot.result == report.model_dump(mode="json")
    assert report.report.result.manifest_hash == manifest.conditions_hash()


def test_run_once_registers_heartbeats_and_reports(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    job_id, _ = _submit(plane, store, tmp_path)
    agent = Agent(plane, tmp_path / "agent-home")
    agent.run(once=True)
    assert plane.heartbeats >= 1
    assert [r.job_id for r in plane.reports] == [job_id]
    snapshot = plane.inner.queue.get(job_id)
    assert snapshot is not None
    assert snapshot.status is JobStatus.SUCCEEDED


def test_artifacts_are_cached_and_reused(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    _submit(plane, store, tmp_path)
    _submit(plane, store, tmp_path)
    agent = _agent(plane, tmp_path)
    assert agent.run_one() is True
    assert agent.run_one() is True
    assert plane.fetches == 1
    assert all(isinstance(r.report, JobSucceeded) for r in plane.reports)


def test_corrupt_cache_entry_is_fetched_again(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    _, manifest = _submit(plane, store, tmp_path)
    agent = _agent(plane, tmp_path)
    cached = agent.cache / manifest.model.artifact.removeprefix("sha256:")
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"tampered")
    assert agent.run_one() is True
    assert plane.fetches == 1
    assert isinstance(plane.reports[0].report, JobSucceeded)


def _failure(plane: Plane) -> JobFailed:
    [report] = plane.reports
    assert isinstance(report.report, JobFailed)
    return report.report


def test_corrupt_download_is_a_retryable_download_failure(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    job_id, _ = _submit(plane, store, tmp_path)
    plane.corrupt_fetch = True
    agent = _agent(plane, tmp_path)
    assert agent.run_one() is True
    failure = _failure(plane)
    assert failure.failure is FailureCode.DOWNLOAD_FAILED
    assert failure.retryable is True
    assert "arrived with hash" in failure.message
    assert not list(agent.cache.iterdir())  # nothing unverified is kept
    snapshot = plane.inner.queue.get(job_id)
    assert snapshot is not None
    assert snapshot.status is JobStatus.QUEUED  # back in the queue for another try


def test_unsupported_backend_is_reported_not_retried(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(model, runtime={"device": "cuda:0"})
    job_id, _ = _submit(plane, store, tmp_path, manifest)
    agent = _agent(plane, tmp_path)
    assert agent.run_one() is True
    failure = _failure(plane)
    assert failure.failure is FailureCode.UNSUPPORTED
    assert failure.retryable is False
    snapshot = plane.inner.queue.get(job_id)
    assert snapshot is not None
    assert snapshot.status is JobStatus.FAILED


def test_memory_limit_is_a_final_failure(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    _submit(plane, store, tmp_path, limits=JobLimits(timeout_s=120, memory_bytes=5 * 1024**2))
    agent = _agent(plane, tmp_path)
    assert agent.run_one() is True
    failure = _failure(plane)
    assert failure.failure is FailureCode.MEMORY_LIMIT
    assert failure.retryable is False


def test_cancelled_job_stops_and_reports_cancelled(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = manifest_for(model, repeats=50)
    job_id, _ = _submit(plane, store, tmp_path, manifest)
    plane.cancel = True
    agent = _agent(plane, tmp_path)
    started = time.monotonic()
    assert agent.run_one() is True
    assert time.monotonic() - started < 60  # stopped long before 50 repeats
    failure = _failure(plane)
    assert failure.failure is FailureCode.CANCELLED
    assert failure.retryable is False
    assert job_id == plane.reports[0].job_id


def test_lost_lease_stops_the_job_and_the_report_is_refused(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    model = relu_model(tmp_path / "m.onnx")
    _submit(plane, store, tmp_path, manifest_for(model, repeats=50))
    plane.lose_lease = True
    agent = _agent(plane, tmp_path)
    assignment = plane.inner.next_job(*agent._registered())
    assert assignment is not None
    report = agent.execute(assignment)
    assert isinstance(report.report, JobFailed)
    assert report.report.failure is FailureCode.AGENT_ERROR
    assert report.report.message.startswith("lease lost")
    assert report.report.retryable is True


def test_reports_are_retried_then_delivered(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    job_id, _ = _submit(plane, store, tmp_path)
    plane.report_failures = 2
    agent = _agent(plane, tmp_path)
    assert agent.run_one() is True
    snapshot = plane.inner.queue.get(job_id)
    assert snapshot is not None
    assert snapshot.status is JobStatus.SUCCEEDED


def test_undeliverable_report_is_given_up_after_retries(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path
) -> None:
    job_id, _ = _submit(plane, store, tmp_path)
    plane.report_failures = 100
    agent = _agent(plane, tmp_path)
    assignment = plane.inner.next_job(*agent._registered())
    assert assignment is not None
    assert agent.deliver(agent.execute(assignment)) is False
    snapshot = plane.inner.queue.get(job_id)
    assert snapshot is not None
    assert snapshot.status is JobStatus.RUNNING  # its lease will expire and requeue it


def test_refused_report_is_not_retried(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def refuse(accepted: RegistrationAccepted, report: JobReport) -> None:
        nonlocal calls
        calls += 1
        raise ReportRejectedError("stale")

    _submit(plane, store, tmp_path)
    agent = _agent(plane, tmp_path)
    monkeypatch.setattr(plane, "report", refuse)
    assert agent.run_one() is True
    assert calls == 1


def test_heartbeats_continue_after_errors(
    plane: Plane, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("edgeforge.agent.worker.HEARTBEAT_RETRY_S", 0.05)
    plane.heartbeat_errors = 1
    agent = _agent(plane, tmp_path)
    agent._sleep = time.sleep
    agent.start_heartbeats()
    deadline = time.monotonic() + 10
    while plane.heartbeats < 3 and time.monotonic() < deadline:
        time.sleep(0.05)
    agent.stop()
    assert plane.heartbeats >= 3


def test_heartbeat_lists_the_running_job(
    plane: Plane, store: LocalArtifactStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[AgentHeartbeat] = []
    original = plane.heartbeat

    def record(heartbeat: AgentHeartbeat) -> HeartbeatAck:
        seen.append(heartbeat)
        return original(heartbeat)

    monkeypatch.setattr(plane, "heartbeat", record)
    model = relu_model(tmp_path / "m.onnx")
    job_id, _ = _submit(plane, store, tmp_path, manifest_for(model, repeats=5))
    agent = _agent(plane, tmp_path)
    agent.start_heartbeats()
    try:
        assert agent.run_one() is True
    finally:
        agent.stop()
    assert any(job.job_id == job_id for hb in seen for job in hb.running)


def test_agent_without_backends_refuses_to_start(plane: Plane, tmp_path: Path) -> None:
    agent = Agent(plane, tmp_path / "home", capabilities=())
    with pytest.raises(RuntimeError, match="no runnable backend"):
        agent.register()


def test_unregistered_agent_cannot_poll(plane: Plane, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="not registered"):
        Agent(plane, tmp_path / "home").run_one()


def test_polling_errors_are_survived(
    plane: Plane, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _agent(plane, tmp_path)

    def down(accepted: RegistrationAccepted, registration: AgentRegistration) -> None:
        raise ControlPlaneError("database unreachable")

    monkeypatch.setattr(plane, "next_job", down)
    assert agent.run_one() is False


def test_stop_ends_run_forever(plane: Plane, tmp_path: Path) -> None:
    agent = Agent(plane, tmp_path / "home")
    thread = threading.Thread(target=agent.run)
    thread.start()
    time.sleep(0.3)
    agent.stop()
    thread.join(10)
    assert not thread.is_alive()


def test_no_heartbeats_start_after_stop(plane: Plane, tmp_path: Path) -> None:
    agent = _agent(plane, tmp_path)
    agent.stop()
    agent.start_heartbeats()
    assert agent._heartbeat_thread is None


def test_concurrent_stops_join_the_heartbeat_thread_once(plane: Plane, tmp_path: Path) -> None:
    # Regression: stop() from the caller and from run()'s finally used to race, and a
    # stop() between creating and starting the heartbeat thread joined an unstarted one.
    agent = _agent(plane, tmp_path)
    agent.start_heartbeats()
    errors: list[BaseException] = []

    def stop() -> None:
        try:
            agent.stop()
        except BaseException as exc:  # recorded for the assertion
            errors.append(exc)

    stoppers = [threading.Thread(target=stop) for _ in range(8)]
    for thread in stoppers:
        thread.start()
    for thread in stoppers:
        thread.join(10)
    assert errors == []
    assert agent._heartbeat_thread is None
