from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone

import pytest
from sqlalchemy import Engine, select, text
from sqlalchemy.exc import IntegrityError, StatementError
from sqlalchemy.orm import Session

from edgeforge.db import Artifact, BenchmarkResultRecord, Device, Job, JobStatus

DIGEST = "sha256:" + "a" * 64


@pytest.fixture
def session(migrated: Engine) -> Iterator[Session]:
    with Session(migrated, expire_on_commit=False) as s:
        yield s


def _device(fingerprint_id: str = DIGEST, name: str = "laptop") -> Device:
    return Device(fingerprint_id=fingerprint_id, name=name, fingerprint={"cpu": "i7", "cores": 8})


def test_device_round_trip_with_json_and_utc(session: Session) -> None:
    seen = datetime(2026, 12, 15, 13, 10, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    device = _device()
    device.last_seen_at = seen
    device.fingerprint = {"cpu": "Intel® Core™", "flags": ["avx2", "avx512"], "nested": {"n": 1}}
    session.add(device)
    session.commit()
    session.expunge_all()

    loaded = session.get(Device, device.id)
    assert loaded is not None
    assert loaded.fingerprint == device.fingerprint
    assert loaded.last_seen_at == seen
    assert loaded.last_seen_at is not None
    assert loaded.last_seen_at.tzinfo == UTC
    assert loaded.created_at.tzinfo == UTC


def test_naive_datetime_is_rejected(session: Session) -> None:
    device = _device()
    device.last_seen_at = datetime(2026, 12, 15, 7, 40)
    session.add(device)
    with pytest.raises(StatementError, match="naive datetime"):
        session.commit()


def test_fingerprint_is_unique(session: Session) -> None:
    session.add(_device(name="a"))
    session.commit()
    session.add(_device(name="b"))
    with pytest.raises(IntegrityError):
        session.commit()


@pytest.mark.parametrize("bad", ["sha256:" + "a" * 63, "md5:" + "a" * 67, "a" * 71])
def test_digest_format_is_enforced(session: Session, bad: str) -> None:
    session.add(Artifact(digest=bad, size_bytes=1, media_type="application/onnx"))
    with pytest.raises(IntegrityError):
        session.commit()


def test_artifact_size_cannot_be_negative(session: Session) -> None:
    session.add(Artifact(digest=DIGEST, size_bytes=-1, media_type="application/onnx"))
    with pytest.raises(IntegrityError):
        session.commit()


def test_artifact_size_beyond_32_bits(session: Session) -> None:
    session.add(Artifact(digest=DIGEST, size_bytes=5 * 2**30, media_type="application/onnx"))
    session.commit()
    assert session.scalars(select(Artifact.size_bytes)).one() == 5 * 2**30


def test_job_defaults(session: Session) -> None:
    job = Job(kind="benchmark", payload={"x": 1})
    session.add(job)
    session.commit()
    session.expunge_all()
    loaded = session.get(Job, job.id)
    assert loaded is not None
    assert loaded.status == JobStatus.QUEUED
    assert (loaded.attempts, loaded.max_attempts, loaded.priority) == (0, 3, 0)
    assert loaded.lease_owner is None


def test_job_server_defaults_apply_to_raw_inserts(migrated: Engine) -> None:
    """Rows written by SQL that bypasses the ORM still get valid defaults."""
    now = datetime.now(UTC).replace(tzinfo=None).isoformat(sep=" ")
    with migrated.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO jobs (id, kind, payload, created_at, updated_at) "
                "VALUES (:id, 'benchmark', '{}', :now, :now)"
            ),
            {
                "id": str(uuid.uuid4())
                if migrated.dialect.name == "postgresql"
                else uuid.uuid4().hex,
                "now": now,
            },
        )
        row = conn.execute(text("SELECT status, attempts, max_attempts FROM jobs")).one()
    assert tuple(row) == ("queued", 0, 3)


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "paused"},
        {"attempts": -1},
        {"max_attempts": 0},
        {"attempts": 4, "max_attempts": 3},
        {"lease_owner": "agent-1"},
        {"lease_expires_at": datetime(2026, 12, 15, tzinfo=UTC)},
        {"status": JobStatus.RUNNING},
    ],
)
def test_job_invariants_are_enforced(session: Session, fields: dict[str, object]) -> None:
    session.add(Job(kind="benchmark", payload={}, **fields))
    with pytest.raises(IntegrityError):
        session.commit()


def test_running_job_with_lease_is_valid(session: Session) -> None:
    job = Job(
        kind="benchmark",
        payload={},
        status=JobStatus.RUNNING,
        lease_owner="agent-1",
        lease_expires_at=datetime(2026, 12, 15, 8, tzinfo=UTC),
        attempts=1,
    )
    session.add(job)
    session.commit()


def test_foreign_keys_are_enforced(session: Session) -> None:
    session.add(Job(kind="benchmark", payload={}, device_id=uuid.uuid4()))
    with pytest.raises(IntegrityError):
        session.commit()


def test_device_with_jobs_cannot_be_deleted(session: Session) -> None:
    device = _device()
    session.add(device)
    session.flush()
    session.add(Job(kind="benchmark", payload={}, device_id=device.id))
    session.commit()
    session.expunge_all()
    with session.begin(), pytest.raises(IntegrityError):
        session.execute(text("DELETE FROM devices"))


def test_benchmark_result_links(session: Session) -> None:
    device = _device()
    artifact = Artifact(digest=DIGEST, size_bytes=10, media_type="application/onnx")
    job = Job(kind="benchmark", payload={})
    session.add_all([device, artifact, job])
    session.flush()
    record = BenchmarkResultRecord(
        manifest_hash="sha256:" + "b" * 64,
        kind="measured",
        manifest={"schema_version": 1},
        result={"schema_version": 1},
        device_id=device.id,
        model_artifact=artifact.digest,
        job_id=job.id,
    )
    session.add(record)
    session.commit()

    # Deleting the job keeps the result and clears the link.
    session.delete(job)
    session.commit()
    session.expunge_all()
    loaded = session.get(BenchmarkResultRecord, record.id)
    assert loaded is not None
    assert loaded.job_id is None
    assert loaded.model_artifact == DIGEST


def test_benchmark_result_kind_is_checked(session: Session) -> None:
    session.add(
        BenchmarkResultRecord(
            manifest_hash="sha256:" + "b" * 64, kind="guessed", manifest={}, result={}
        )
    )
    with pytest.raises(IntegrityError):
        session.commit()
