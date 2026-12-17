"""Stored benchmark results (edgeforge.db.results)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, select

from edgeforge.contracts.benchmark import BenchmarkManifest, BenchmarkResult
from edgeforge.db.devices import DeviceRegistry
from edgeforge.db.models import Artifact
from edgeforge.db.results import ResultStore
from edgeforge.storage.base import StoredArtifact
from tests.benchmark.models import manifest_for, relu_model
from tests.db.test_devices import _fingerprint

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)


def _result(manifest: BenchmarkManifest, p50: float = 1.5) -> BenchmarkResult:
    return BenchmarkResult.model_validate(
        {
            "schema_version": 2,
            "manifest_hash": manifest.conditions_hash(),
            "kind": "measured",
            "metrics": {
                metric.value: {"value": p50, "repeat_values": [p50, p50]}
                for metric in manifest.measured
                if metric.value != "peak_accelerator_memory_mb"
            }
            | {
                "peak_accelerator_memory_mb": {"not_measured": "unavailable", "detail": "cpu"},
            },
            "created_at": NOW.isoformat(),
        }
    )


def _stored(manifest: BenchmarkManifest) -> StoredArtifact:
    return StoredArtifact(digest=manifest.model.artifact, size_bytes=123, created=True)


def test_add_and_read_back(migrated: Engine, tmp_path: Path) -> None:
    manifest = manifest_for(relu_model(tmp_path / "relu.onnx"))
    device_id = DeviceRegistry(migrated).register(_fingerprint(), name="lab-pi")
    ticks = iter(range(10))
    results = ResultStore(migrated, clock=lambda: NOW + timedelta(seconds=next(ticks)))
    assert results.recorded([manifest.conditions_hash()]) == set()
    first = results.add(manifest, _result(manifest), _stored(manifest), device_id=device_id)
    second = results.add(manifest, _result(manifest, 2.0), _stored(manifest), device_id=device_id)
    assert first != second
    assert results.recorded([manifest.conditions_hash(), "sha256:" + "f" * 64]) == {
        manifest.conditions_hash()
    }
    assert results.recorded([]) == set()
    stored = results.for_device(device_id)
    assert [m for m, _ in stored] == [manifest, manifest]
    assert [r for _, r in stored] == [_result(manifest), _result(manifest, 2.0)]
    assert results.for_device(uuid.uuid4()) == []
    with migrated.connect() as conn:
        artifacts = conn.execute(select(func.count()).select_from(Artifact)).scalar_one()
    assert artifacts == 1  # the second record reuses the artifact row


def test_mismatches_are_refused(migrated: Engine, tmp_path: Path) -> None:
    manifest = manifest_for(relu_model(tmp_path / "relu.onnx"))
    other = manifest_for(relu_model(tmp_path / "relu2.onnx"), repeats=3)
    results = ResultStore(migrated)
    wrong_file = StoredArtifact(digest="sha256:" + "0" * 64, size_bytes=1, created=True)
    with pytest.raises(ValueError, match="manifest names"):
        results.add(manifest, _result(manifest), wrong_file, device_id=None)
    with pytest.raises(ValueError, match="result is for manifest"):
        results.add(manifest, _result(other), _stored(manifest), device_id=None)
    assert results.recorded([manifest.conditions_hash()]) == set()
