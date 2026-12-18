"""Experiment attempts in the job database (edgeforge.db.experiments, ADR 0039)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine, update
from sqlalchemy.exc import IntegrityError

from edgeforge.db.devices import DeviceRegistry
from edgeforge.db.experiments import ERROR_WIDTH, ExperimentStore
from edgeforge.db.models import ExperimentRecord
from edgeforge.db.results import ResultStore
from edgeforge.research.attempts import Attempt, AttemptRole, AttemptStatus
from edgeforge.research.environment import PowerSource, ProcessLoad, RepeatEnvironment
from tests.benchmark.models import manifest_for, relu_model
from tests.db.test_devices import _fingerprint
from tests.db.test_results import _result, _stored

NOW = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
HASH = "sha256:" + "1" * 64
KEY = "sha256:" + "2" * 64


def _environment(load: float) -> RepeatEnvironment:
    return RepeatEnvironment(
        started_at=NOW,
        duration_s=2.5,
        system_cpu=0.5,
        background_cpu=load,
        top_processes=(ProcessLoad(name="chrome.exe", cpu=load),),
        unreadable_processes=4,
        power=PowerSource.AC,
        battery_percent=None,
        available_memory_bytes=5 * 1024**3,
    )


def _attempt(device_id: uuid.UUID, fingerprint: str, **fields: object) -> Attempt:
    settings: dict[str, object] = {
        "protocol": "P2-H1",
        "protocol_hash": HASH,
        "device_name": "laptop-i5-1135g7",
        "device_id": device_id,
        "fingerprint_id": fingerprint,
        "configuration_key": KEY,
        "model": "yolox-nano",
        "backend": "onnxruntime",
        "runtime_version": "1.32.0",
        "role": AttemptRole.INITIAL,
        "status": AttemptStatus.FAILED,
        "error": "boom",
    }
    settings.update(fields)
    return Attempt(**settings)  # type: ignore[arg-type]


def test_attempts_round_trip_in_order(migrated: Engine, tmp_path: Path) -> None:
    fingerprint = _fingerprint()
    device_id = DeviceRegistry(migrated).register(fingerprint, name="laptop")
    manifest = manifest_for(relu_model(tmp_path / "relu.onnx"))
    result_id = ResultStore(migrated).add(
        manifest, _result(manifest), _stored(manifest), device_id=device_id
    )
    ticks = iter(range(10))
    store = ExperimentStore(migrated, clock=lambda: NOW + timedelta(seconds=next(ticks)))
    failed = _attempt(
        device_id,
        fingerprint.fingerprint_id,
        error="x" * (ERROR_WIDTH + 50),
        environment=(_environment(0.125),),
    )
    first = store.add(failed)
    measured = _attempt(
        device_id,
        fingerprint.fingerprint_id,
        status=AttemptStatus.MEASURED,
        result_id=result_id,
        error=None,
        noisy=True,
        p50_cv=0.0625,
        environment=(_environment(0.25), _environment(0.5)),
    )
    second = store.add(measured)
    other = _attempt(device_id, fingerprint.fingerprint_id, device_name="rtx5080-box")
    store.add(other)

    got = store.attempts("P2-H1", "laptop-i5-1135g7")
    assert [a.id for a in got] == [first, second]
    assert got[0].error == "x" * ERROR_WIDTH
    assert got[0].environment == failed.environment
    assert got[1].environment == measured.environment
    assert (got[1].result_id, got[1].used, got[1].noisy, got[1].p50_cv) == (
        result_id,
        False,
        True,
        0.0625,
    )
    assert got[1].created_at == NOW + timedelta(seconds=1)
    assert len(store.attempts("P2-H1")) == 3
    assert store.attempts("P9-H9") == []

    store.mark_used(second)
    assert store.attempts("P2-H1", "laptop-i5-1135g7")[1].used
    with pytest.raises(LookupError):
        store.mark_used(first)  # a failed attempt cannot be the one used
    with pytest.raises(LookupError):
        store.mark_used(uuid.uuid4())


def test_the_database_enforces_the_attempt_rules(migrated: Engine) -> None:
    fingerprint = _fingerprint()
    device_id = DeviceRegistry(migrated).register(fingerprint, name="laptop")
    store = ExperimentStore(migrated)
    record = store.add(_attempt(device_id, fingerprint.fingerprint_id))
    with pytest.raises(IntegrityError), migrated.begin() as conn:
        conn.execute(
            update(ExperimentRecord).where(ExperimentRecord.id == record).values(used=True)
        )
    with pytest.raises(IntegrityError), migrated.begin() as conn:
        conn.execute(
            update(ExperimentRecord).where(ExperimentRecord.id == record).values(role="third")
        )
