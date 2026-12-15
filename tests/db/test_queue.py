"""Job queue behaviour on SQLite and PostgreSQL (ADR 0006)."""

from __future__ import annotations

import threading
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from edgeforge.db import (
    Device,
    Job,
    JobQueue,
    JobStatus,
    LeaseState,
    Submission,
    SubmissionState,
    UnknownDeviceError,
)
from edgeforge.db.queue import MAX_LEASE_SECONDS

T0 = datetime(2026, 12, 15, 9, 0, tzinfo=UTC)
D1 = "sha256:" + "1" * 64
D2 = "sha256:" + "2" * 64


class FakeClock:
    """A clock the test moves by hand."""

    def __init__(self, start: datetime = T0) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def queue(migrated: Engine, clock: FakeClock) -> JobQueue:
    return JobQueue(migrated, clock=clock)


def _device(engine: Engine, n: int = 1) -> uuid.UUID:
    with Session(engine) as session:
        device = Device(
            fingerprint_id="sha256:" + f"{n:x}".rjust(64, "0"),
            name=f"device-{n}",
            fingerprint={"cpu": "i7"},
        )
        session.add(device)
        session.commit()
        return device.id


def _job(engine: Engine, job_id: uuid.UUID) -> Job:
    with Session(engine) as session:
        job = session.scalars(select(Job).where(Job.id == job_id)).one()
        session.expunge(job)
        return job


# -- enqueue and claim -----------------------------------------------------------------


def test_claim_returns_none_when_queue_is_empty(queue: JobQueue) -> None:
    assert queue.claim(owner="w1", kinds=["compile"]) is None


def test_enqueue_then_claim_hands_out_job_with_lease(
    queue: JobQueue, migrated: Engine, clock: FakeClock
) -> None:
    job_id = queue.enqueue("compile", {"model": "resnet50"}, max_attempts=2)
    stored = _job(migrated, job_id)
    assert stored.status == JobStatus.QUEUED
    assert stored.attempts == 0
    assert stored.created_at == T0

    clock.advance(5)
    claimed = queue.claim(owner="w1", kinds=["compile"], lease_seconds=30)
    assert claimed is not None
    assert claimed.id == job_id
    assert claimed.kind == "compile"
    assert claimed.payload == {"model": "resnet50"}
    assert claimed.attempt == 1
    assert claimed.max_attempts == 2
    assert claimed.lease_owner == "w1"
    assert claimed.lease_expires_at == T0 + timedelta(seconds=35)

    stored = _job(migrated, job_id)
    assert stored.status == JobStatus.RUNNING
    assert stored.lease_owner == "w1"
    assert stored.lease_expires_at == T0 + timedelta(seconds=35)
    assert stored.started_at == T0 + timedelta(seconds=5)
    assert stored.attempts == 1

    assert queue.claim(owner="w2", kinds=["compile"]) is None


def test_claim_orders_by_priority_then_age(queue: JobQueue, clock: FakeClock) -> None:
    low_old = queue.enqueue("compile", {"n": 1})
    clock.advance(1)
    high = queue.enqueue("compile", {"n": 2}, priority=5)
    clock.advance(1)
    low_new = queue.enqueue("compile", {"n": 3})
    clock.advance(1)
    negative = queue.enqueue("compile", {"n": 4}, priority=-1)

    order = []
    while (claimed := queue.claim(owner="w", kinds=["compile"])) is not None:
        order.append(claimed.id)
    assert order == [high, low_old, low_new, negative]


def test_claim_matches_kind(queue: JobQueue) -> None:
    queue.enqueue("benchmark", {})
    assert queue.claim(owner="w", kinds=["compile"]) is None
    assert queue.claim(owner="w", kinds=[]) is None
    claimed = queue.claim(owner="w", kinds=["compile", "benchmark"])
    assert claimed is not None
    assert claimed.kind == "benchmark"


def test_claim_matches_device(queue: JobQueue, migrated: Engine) -> None:
    device_a = _device(migrated, 1)
    device_b = _device(migrated, 2)
    bound = queue.enqueue("benchmark", {}, device_id=device_a)

    # A compile worker with no device, and another device's agent, cannot take it.
    assert queue.claim(owner="worker", kinds=["benchmark"]) is None
    assert queue.claim(owner="agent-b", kinds=["benchmark"], device_id=device_b) is None

    claimed = queue.claim(owner="agent-a", kinds=["benchmark"], device_id=device_a)
    assert claimed is not None
    assert claimed.id == bound
    assert claimed.device_id == device_a


def test_device_agent_also_takes_unbound_jobs(queue: JobQueue, migrated: Engine) -> None:
    device = _device(migrated)
    unbound = queue.enqueue("benchmark", {})
    claimed = queue.claim(owner="agent", kinds=["benchmark"], device_id=device)
    assert claimed is not None
    assert claimed.id == unbound
    assert claimed.device_id is None


def test_claim_matches_backend(queue: JobQueue) -> None:
    trt = queue.enqueue("compile", {}, backend="tensorrt")
    assert queue.claim(owner="w", kinds=["compile"]) is None
    assert queue.claim(owner="w", kinds=["compile"], backends=["openvino"]) is None
    claimed = queue.claim(owner="w", kinds=["compile"], backends=["openvino", "tensorrt"])
    assert claimed is not None
    assert claimed.id == trt
    assert claimed.backend == "tensorrt"

    any_backend = queue.enqueue("compile", {})
    claimed = queue.claim(owner="w", kinds=["compile"], backends=["openvino"])
    assert claimed is not None
    assert claimed.id == any_backend


# -- renew -----------------------------------------------------------------------------


def test_renew_extends_lease(queue: JobQueue, migrated: Engine, clock: FakeClock) -> None:
    queue.enqueue("compile", {})
    claimed = queue.claim(owner="w", kinds=["compile"], lease_seconds=30)
    assert claimed is not None
    clock.advance(20)
    renewal = queue.renew(claimed.id, owner="w", attempt=1, lease_seconds=30)
    assert renewal.state == LeaseState.RENEWED
    assert renewal.lease_expires_at == T0 + timedelta(seconds=50)
    assert _job(migrated, claimed.id).lease_expires_at == T0 + timedelta(seconds=50)


def test_renew_by_wrong_owner_or_attempt_is_lost(queue: JobQueue) -> None:
    queue.enqueue("compile", {})
    claimed = queue.claim(owner="w", kinds=["compile"])
    assert claimed is not None
    assert queue.renew(claimed.id, owner="intruder", attempt=1).state == LeaseState.LOST
    assert queue.renew(claimed.id, owner="w", attempt=2).state == LeaseState.LOST
    assert queue.renew(uuid.uuid4(), owner="w", attempt=1).state == LeaseState.LOST
    assert queue.renew(claimed.id, owner="w", attempt=1).state == LeaseState.RENEWED


def test_renew_after_expiry_is_lost(queue: JobQueue, clock: FakeClock) -> None:
    queue.enqueue("compile", {})
    claimed = queue.claim(owner="w", kinds=["compile"], lease_seconds=30)
    assert claimed is not None
    clock.advance(30)
    renewal = queue.renew(claimed.id, owner="w", attempt=1)
    assert renewal.state == LeaseState.LOST
    assert renewal.lease_expires_at is None


# -- complete and fail -----------------------------------------------------------------


def test_complete_records_result_and_clears_lease(
    queue: JobQueue, migrated: Engine, clock: FakeClock
) -> None:
    queue.enqueue("compile", {})
    claimed = queue.claim(owner="w", kinds=["compile"])
    assert claimed is not None
    clock.advance(10)
    submission = queue.complete(
        claimed.id, owner="w", attempt=1, result={"ok": True}, report_digest=D1
    )
    assert submission == Submission(SubmissionState.RECORDED, JobStatus.SUCCEEDED)
    assert submission.accepted

    stored = _job(migrated, claimed.id)
    assert stored.status == JobStatus.SUCCEEDED
    assert stored.result == {"ok": True}
    assert stored.lease_owner is None
    assert stored.lease_expires_at is None
    assert stored.finished_at == T0 + timedelta(seconds=10)

    assert stored.report_attempt == 1
    assert stored.report_digest == D1

    # The same report again is accepted and changes nothing.
    clock.advance(5)
    again = queue.complete(claimed.id, owner="w", attempt=1, result={"ok": True}, report_digest=D1)
    assert again == Submission(SubmissionState.DUPLICATE)
    assert again.accepted
    # A different report for the same attempt is refused and changes nothing.
    other = queue.complete(claimed.id, owner="w", attempt=1, result={"ok": False}, report_digest=D2)
    assert other == Submission(SubmissionState.CONFLICT)
    assert not other.accepted
    stored = _job(migrated, claimed.id)
    assert stored.result == {"ok": True}
    assert stored.report_digest == D1
    assert stored.finished_at == T0 + timedelta(seconds=10)
    assert stored.updated_at == T0 + timedelta(seconds=10)


def test_stale_claimant_cannot_complete_after_requeue(
    queue: JobQueue, migrated: Engine, clock: FakeClock
) -> None:
    queue.enqueue("compile", {})
    first = queue.claim(owner="slow", kinds=["compile"], lease_seconds=10)
    assert first is not None
    clock.advance(11)
    assert queue.requeue_expired() == (1, 0)
    second = queue.claim(owner="fast", kinds=["compile"], lease_seconds=10)
    assert second is not None
    assert second.attempt == 2

    stale = queue.complete(
        first.id, owner="slow", attempt=1, result={"from": "slow"}, report_digest=D1
    )
    assert stale == Submission(SubmissionState.REJECTED)
    stale = queue.fail(
        first.id, owner="slow", attempt=1, error={"type": "X"}, retryable=False, report_digest=D1
    )
    assert stale == Submission(SubmissionState.REJECTED)
    assert _job(migrated, first.id).status == JobStatus.RUNNING
    fresh = queue.complete(
        second.id, owner="fast", attempt=2, result={"from": "fast"}, report_digest=D2
    )
    assert fresh.state == SubmissionState.RECORDED
    assert _job(migrated, first.id).result == {"from": "fast"}


def test_same_owner_reclaiming_cannot_use_old_attempt(queue: JobQueue, clock: FakeClock) -> None:
    queue.enqueue("compile", {})
    first = queue.claim(owner="w", kinds=["compile"], lease_seconds=10)
    assert first is not None
    clock.advance(11)
    queue.requeue_expired()
    second = queue.claim(owner="w", kinds=["compile"], lease_seconds=10)
    assert second is not None
    old = queue.complete(first.id, owner="w", attempt=1, result={}, report_digest=D1)
    assert old.state == SubmissionState.REJECTED
    new = queue.complete(second.id, owner="w", attempt=2, result={}, report_digest=D1)
    assert new.state == SubmissionState.RECORDED


def test_retryable_failure_requeues_until_attempts_run_out(
    queue: JobQueue, migrated: Engine
) -> None:
    job_id = queue.enqueue("compile", {}, max_attempts=2)

    first = queue.claim(owner="w", kinds=["compile"])
    assert first is not None
    submission = queue.fail(
        job_id, owner="w", attempt=1, error={"type": "Timeout"}, retryable=True, report_digest=D1
    )
    assert submission == Submission(SubmissionState.RECORDED, JobStatus.QUEUED)
    stored = _job(migrated, job_id)
    assert stored.status == JobStatus.QUEUED
    assert stored.error == {"type": "Timeout"}
    assert stored.lease_owner is None
    assert stored.finished_at is None

    second = queue.claim(owner="w", kinds=["compile"])
    assert second is not None
    assert second.attempt == 2
    # The first attempt's failure report arrives again while attempt 2 runs.
    resent = queue.fail(
        job_id, owner="w", attempt=1, error={"type": "Timeout"}, retryable=True, report_digest=D1
    )
    assert resent == Submission(SubmissionState.DUPLICATE)
    assert _job(migrated, job_id).status == JobStatus.RUNNING

    submission = queue.fail(
        job_id, owner="w", attempt=2, error={"type": "Timeout"}, retryable=True, report_digest=D2
    )
    assert submission == Submission(SubmissionState.RECORDED, JobStatus.FAILED)
    stored = _job(migrated, job_id)
    assert stored.status == JobStatus.FAILED
    assert stored.attempts == 2
    assert stored.finished_at is not None
    assert queue.claim(owner="w", kinds=["compile"]) is None


def test_non_retryable_failure_fails_immediately(queue: JobQueue, migrated: Engine) -> None:
    job_id = queue.enqueue("compile", {}, max_attempts=5)
    assert queue.claim(owner="w", kinds=["compile"]) is not None
    submission = queue.fail(
        job_id,
        owner="w",
        attempt=1,
        error={"type": "Unsupported"},
        retryable=False,
        report_digest=D1,
    )
    assert submission == Submission(SubmissionState.RECORDED, JobStatus.FAILED)
    assert _job(migrated, job_id).attempts == 1


# -- expiry ----------------------------------------------------------------------------


def test_requeue_expired_respects_lease_and_attempts(
    queue: JobQueue, migrated: Engine, clock: FakeClock
) -> None:
    retry = queue.enqueue("compile", {"n": 1}, max_attempts=2, priority=1)
    last = queue.enqueue("compile", {"n": 2}, max_attempts=1)
    assert queue.claim(owner="w", kinds=["compile"], lease_seconds=10) is not None
    assert queue.claim(owner="w", kinds=["compile"], lease_seconds=20) is not None

    clock.advance(9)
    assert queue.requeue_expired() == (0, 0)
    clock.advance(1)  # exactly at the first lease's expiry
    assert queue.requeue_expired() == (1, 0)
    assert _job(migrated, retry).status == JobStatus.QUEUED
    assert _job(migrated, retry).error is not None

    clock.advance(10)
    assert queue.requeue_expired() == (0, 1)
    stored = _job(migrated, last)
    assert stored.status == JobStatus.FAILED
    assert stored.error is not None
    assert stored.error["type"] == "LeaseExpired"
    assert stored.lease_owner is None

    assert queue.requeue_expired() == (0, 0)


def test_lease_renewal_keeps_job_from_expiring(queue: JobQueue, clock: FakeClock) -> None:
    queue.enqueue("compile", {})
    claimed = queue.claim(owner="w", kinds=["compile"], lease_seconds=10)
    assert claimed is not None
    for _ in range(5):
        clock.advance(8)
        assert queue.renew(claimed.id, owner="w", attempt=1, lease_seconds=10).state == (
            LeaseState.RENEWED
        )
        assert queue.requeue_expired() == (0, 0)


# -- cancel ----------------------------------------------------------------------------


def test_cancel_queued_job(queue: JobQueue, migrated: Engine) -> None:
    job_id = queue.enqueue("compile", {})
    assert queue.cancel(job_id)
    assert _job(migrated, job_id).status == JobStatus.CANCELLED
    assert queue.claim(owner="w", kinds=["compile"]) is None
    assert not queue.cancel(job_id)
    assert not queue.cancel(uuid.uuid4())


def test_cancel_running_job_tells_claimant_at_renewal(
    queue: JobQueue, migrated: Engine, clock: FakeClock
) -> None:
    job_id = queue.enqueue("compile", {})
    claimed = queue.claim(owner="w", kinds=["compile"], lease_seconds=10)
    assert claimed is not None
    assert queue.cancel(job_id)

    assert queue.renew(job_id, owner="w", attempt=1).state == LeaseState.CANCELLED
    assert queue.renew(job_id, owner="other", attempt=1).state == LeaseState.LOST
    late = queue.complete(job_id, owner="w", attempt=1, result={}, report_digest=D1)
    assert late == Submission(SubmissionState.REJECTED)

    # Expiry never resurrects a cancelled job.
    clock.advance(60)
    assert queue.requeue_expired() == (0, 0)
    assert _job(migrated, job_id).status == JobStatus.CANCELLED


def test_cancel_finished_job_is_refused(queue: JobQueue, migrated: Engine) -> None:
    job_id = queue.enqueue("compile", {})
    assert queue.claim(owner="w", kinds=["compile"]) is not None
    assert queue.complete(job_id, owner="w", attempt=1, result={}, report_digest=D1).accepted
    assert not queue.cancel(job_id)
    assert _job(migrated, job_id).status == JobStatus.SUCCEEDED


# -- concurrency -----------------------------------------------------------------------


def test_competing_claimants_each_job_claimed_once(migrated: Engine) -> None:
    queue = JobQueue(migrated)
    job_count = 40
    for n in range(job_count):
        queue.enqueue("compile", {"n": n})

    claimed: list[uuid.UUID] = []
    errors: list[BaseException] = []
    lock = threading.Lock()
    start = threading.Barrier(8)

    def worker(name: str) -> None:
        try:
            start.wait()
            while (job := queue.claim(owner=name, kinds=["compile"])) is not None:
                done = queue.complete(
                    job.id, owner=name, attempt=job.attempt, result={}, report_digest=D1
                )
                assert done.state == SubmissionState.RECORDED
                with lock:
                    claimed.append(job.id)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"agent-{i}",)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []

    assert len(claimed) == job_count
    assert Counter(claimed).most_common(1)[0][1] == 1
    with Session(migrated) as session:
        statuses = session.scalars(select(Job.status)).all()
    assert set(statuses) == {JobStatus.SUCCEEDED}


# -- argument checks -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"kind": ""}, "kind"),
        ({"kind": "k" * 65}, "kind"),
        ({"backend": ""}, "backend"),
        ({"backend": "b" * 65}, "backend"),
        ({"max_attempts": 0}, "max_attempts"),
    ],
)
def test_enqueue_rejects_bad_arguments(
    queue: JobQueue, kwargs: dict[str, object], message: str
) -> None:
    args: dict[str, object] = {"kind": "compile", **kwargs}
    kind = args.pop("kind")
    assert isinstance(kind, str)
    with pytest.raises(ValueError, match=message):
        queue.enqueue(kind, {}, **args)  # type: ignore[arg-type]


@pytest.mark.parametrize("lease_seconds", [0, -1, MAX_LEASE_SECONDS + 1])
def test_lease_length_is_bounded(queue: JobQueue, lease_seconds: float) -> None:
    with pytest.raises(ValueError, match="lease_seconds"):
        queue.claim(owner="w", kinds=["compile"], lease_seconds=lease_seconds)
    with pytest.raises(ValueError, match="lease_seconds"):
        queue.renew(uuid.uuid4(), owner="w", attempt=1, lease_seconds=lease_seconds)


@pytest.mark.parametrize("owner", ["", "o" * 201])
def test_owner_is_bounded(queue: JobQueue, owner: str) -> None:
    with pytest.raises(ValueError, match="owner"):
        queue.claim(owner=owner, kinds=["compile"])


@pytest.mark.parametrize(
    "digest", ["", "sha256:" + "A" * 64, "sha256:" + "1" * 63, "md5:" + "1" * 64]
)
def test_report_digest_is_validated(queue: JobQueue, digest: str) -> None:
    job_id = queue.enqueue("compile", {})
    assert queue.claim(owner="w", kinds=["compile"]) is not None
    with pytest.raises(ValueError, match="report_digest"):
        queue.complete(job_id, owner="w", attempt=1, result={}, report_digest=digest)
    with pytest.raises(ValueError, match="report_digest"):
        queue.fail(job_id, owner="w", attempt=1, error={}, retryable=False, report_digest=digest)


def test_report_for_unknown_job_is_rejected(queue: JobQueue) -> None:
    unknown = uuid.uuid4()
    done = queue.complete(unknown, owner="w", attempt=1, result={}, report_digest=D1)
    assert done == Submission(SubmissionState.REJECTED)


# -- claims count as device contact ----------------------------------------------------


def test_claim_by_device_records_contact(
    queue: JobQueue, migrated: Engine, clock: FakeClock
) -> None:
    device = _device(migrated)
    clock.advance(7)
    assert queue.claim(owner="agent", kinds=["benchmark"], device_id=device) is None
    with Session(migrated) as session:
        seen = session.scalars(select(Device.last_seen_at).where(Device.id == device)).one()
    assert seen == T0 + timedelta(seconds=7)


def test_claim_by_unknown_device_is_refused(queue: JobQueue) -> None:
    queue.enqueue("benchmark", {})
    with pytest.raises(UnknownDeviceError):
        queue.claim(owner="agent", kinds=["benchmark"], device_id=uuid.uuid4())
    # The refused claim took nothing.
    assert queue.claim(owner="worker", kinds=["benchmark"]) is not None


def test_get_returns_a_snapshot_or_none(queue: JobQueue, clock: FakeClock) -> None:
    assert queue.get(uuid.uuid4()) is None
    job_id = queue.enqueue("benchmark", {"x": 1}, backend="onnxruntime", max_attempts=2)
    snapshot = queue.get(job_id)
    assert snapshot is not None
    assert (snapshot.id, snapshot.kind, snapshot.status) == (job_id, "benchmark", JobStatus.QUEUED)
    assert (snapshot.attempts, snapshot.max_attempts, snapshot.backend) == (0, 2, "onnxruntime")
    assert snapshot.result is None
    assert snapshot.created_at == T0
    claimed = queue.claim(owner="a", kinds=["benchmark"], backends=["onnxruntime"])
    assert claimed is not None
    queue.complete(job_id, owner="a", attempt=1, result={"ok": True}, report_digest=D1)
    done = queue.get(job_id)
    assert done is not None
    assert done.status is JobStatus.SUCCEEDED
    assert done.result == {"ok": True}
    assert done.finished_at == T0
