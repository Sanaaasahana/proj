"""Stored benchmark results: each measured result with the manifest that produced it.

A record keeps both documents whole (``manifest`` and ``result`` as JSON) plus the
columns needed to find them: the manifest's conditions hash, the device and the model
artifact. The model file itself lives in the artifact store; its row in ``artifacts``
is created here when missing, so a record never names a file the store does not have.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable
from datetime import datetime

from sqlalchemy import Engine, insert, select
from sqlalchemy.exc import IntegrityError

from edgeforge.contracts.benchmark import BenchmarkManifest, BenchmarkResult
from edgeforge.db.coltypes import utcnow
from edgeforge.db.models import Artifact, BenchmarkResultRecord
from edgeforge.storage.base import StoredArtifact

ONNX_MEDIA_TYPE = "application/onnx"


class ResultStore:
    """Benchmark result records in the job database."""

    def __init__(self, engine: Engine, *, clock: Callable[[], datetime] = utcnow) -> None:
        self._engine = engine
        self._clock = clock

    def add(
        self,
        manifest: BenchmarkManifest,
        result: BenchmarkResult,
        model: StoredArtifact,
        *,
        device_id: uuid.UUID | None,
        media_type: str = ONNX_MEDIA_TYPE,
        job_id: uuid.UUID | None = None,
    ) -> uuid.UUID:
        """Record ``result`` and return the record id.

        ``model`` is what the artifact store returned for the model file; it must be the
        artifact the manifest names, and the result must belong to the manifest.
        """
        if model.digest != manifest.model.artifact:
            msg = f"stored model is {model.digest}, the manifest names {manifest.model.artifact}"
            raise ValueError(msg)
        expected = manifest.conditions_hash()
        if result.manifest_hash != expected:
            msg = f"result is for manifest {result.manifest_hash}, not {expected}"
            raise ValueError(msg)
        now = self._clock()
        record_id = uuid.uuid4()
        with self._engine.begin() as conn:
            known = conn.execute(
                select(Artifact.digest).where(Artifact.digest == model.digest)
            ).scalar_one_or_none()
            if known is None:
                try:
                    with conn.begin_nested():
                        conn.execute(
                            insert(Artifact).values(
                                digest=model.digest,
                                size_bytes=model.size_bytes,
                                media_type=media_type,
                                created_at=now,
                            )
                        )
                except IntegrityError:
                    pass  # another writer recorded the same artifact first: same bytes
            conn.execute(
                insert(BenchmarkResultRecord).values(
                    id=record_id,
                    manifest_hash=expected,
                    kind=result.kind.value,
                    manifest=manifest.model_dump(mode="json"),
                    result=result.model_dump(mode="json"),
                    device_id=device_id,
                    model_artifact=model.digest,
                    job_id=job_id,
                    created_at=now,
                )
            )
        return record_id

    def recorded(self, manifest_hashes: Iterable[str]) -> set[str]:
        """Which of ``manifest_hashes`` already have a measured result."""
        wanted = sorted(set(manifest_hashes))
        if not wanted:
            return set()
        with self._engine.connect() as conn:
            rows = conn.execute(
                select(BenchmarkResultRecord.manifest_hash)
                .where(BenchmarkResultRecord.manifest_hash.in_(wanted))
                .where(BenchmarkResultRecord.kind == "measured")
                .distinct()
            )
            return {row[0] for row in rows}

    def get(self, record_id: uuid.UUID) -> tuple[BenchmarkManifest, BenchmarkResult]:
        """One stored record as validated documents; :class:`LookupError` if absent."""
        with self._engine.connect() as conn:
            row = conn.execute(
                select(BenchmarkResultRecord.manifest, BenchmarkResultRecord.result).where(
                    BenchmarkResultRecord.id == record_id
                )
            ).one_or_none()
        if row is None:
            msg = f"no benchmark result {record_id}"
            raise LookupError(msg)
        return BenchmarkManifest.model_validate(row[0]), BenchmarkResult.model_validate(row[1])

    def devices(self) -> list[uuid.UUID]:
        """Devices that have measured results, in a stable order."""
        with self._engine.connect() as conn:
            rows = conn.execute(
                select(BenchmarkResultRecord.device_id)
                .where(BenchmarkResultRecord.device_id.is_not(None))
                .where(BenchmarkResultRecord.kind == "measured")
                .distinct()
            ).all()
        return sorted(row[0] for row in rows if row[0] is not None)

    def for_device(self, device_id: uuid.UUID) -> list[tuple[BenchmarkManifest, BenchmarkResult]]:
        """Every measured result of one device, oldest first, as validated documents."""
        with self._engine.connect() as conn:
            rows = conn.execute(
                select(BenchmarkResultRecord.manifest, BenchmarkResultRecord.result)
                .where(BenchmarkResultRecord.device_id == device_id)
                .where(BenchmarkResultRecord.kind == "measured")
                .order_by(BenchmarkResultRecord.created_at, BenchmarkResultRecord.id)
            ).all()
        return [
            (BenchmarkManifest.model_validate(m), BenchmarkResult.model_validate(r))
            for m, r in rows
        ]
