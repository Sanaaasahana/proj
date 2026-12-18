"""Experiment attempts in the job database (ADR 0039).

Each attempt at a protocol's variant is one row: measured attempts point at their
benchmark result (stored by :class:`edgeforge.db.results.ResultStore`), failed ones keep
their error. Rows are only added, except that the attempt whose result a variant uses
can be chosen after the fact (:meth:`ExperimentStore.mark_used`).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime

from pydantic import TypeAdapter
from sqlalchemy import Engine, insert, select, update

from edgeforge.db.coltypes import utcnow
from edgeforge.db.models import ExperimentRecord
from edgeforge.research.attempts import Attempt, AttemptRole, AttemptStatus
from edgeforge.research.environment import RepeatEnvironment

ERROR_WIDTH = 2000
_ENVIRONMENTS = TypeAdapter(tuple[RepeatEnvironment, ...])


class ExperimentStore:
    """Experiment attempts for one database."""

    def __init__(self, engine: Engine, *, clock: Callable[[], datetime] = utcnow) -> None:
        self._engine = engine
        self._clock = clock

    def add(self, attempt: Attempt) -> uuid.UUID:
        """Store ``attempt`` and return its id."""
        record_id = uuid.uuid4()
        environment = (
            None
            if not attempt.environment
            else _ENVIRONMENTS.dump_python(attempt.environment, mode="json")
        )
        error = None if attempt.error is None else attempt.error[:ERROR_WIDTH]
        with self._engine.begin() as conn:
            conn.execute(
                insert(ExperimentRecord).values(
                    id=record_id,
                    protocol=attempt.protocol,
                    protocol_hash=attempt.protocol_hash,
                    device_name=attempt.device_name,
                    device_id=attempt.device_id,
                    fingerprint_id=attempt.fingerprint_id,
                    configuration_key=attempt.configuration_key,
                    model=attempt.model,
                    backend=attempt.backend,
                    runtime_version=attempt.runtime_version,
                    role=attempt.role.value,
                    status=attempt.status.value,
                    result_id=attempt.result_id,
                    used=attempt.used,
                    noisy=attempt.noisy,
                    p50_cv=attempt.p50_cv,
                    environment=environment,
                    error=error,
                    created_at=self._clock(),
                )
            )
        return record_id

    def mark_used(self, record_id: uuid.UUID) -> None:
        """Make a measured attempt the one its variant uses."""
        with self._engine.begin() as conn:
            changed = conn.execute(
                update(ExperimentRecord)
                .where(ExperimentRecord.id == record_id)
                .where(ExperimentRecord.status == AttemptStatus.MEASURED.value)
                .values(used=True)
            ).rowcount
        if changed != 1:
            msg = f"no measured attempt {record_id}"
            raise LookupError(msg)

    def attempts(self, protocol: str, device_name: str | None = None) -> list[Attempt]:
        """Every attempt for ``protocol`` (on one device if named), oldest first."""
        query = select(ExperimentRecord).where(ExperimentRecord.protocol == protocol)
        if device_name is not None:
            query = query.where(ExperimentRecord.device_name == device_name)
        query = query.order_by(ExperimentRecord.created_at, ExperimentRecord.id)
        with self._engine.connect() as conn:
            rows = conn.execute(query).mappings().all()
        return [
            Attempt(
                protocol=row["protocol"],
                protocol_hash=row["protocol_hash"],
                device_name=row["device_name"],
                device_id=row["device_id"],
                fingerprint_id=row["fingerprint_id"],
                configuration_key=row["configuration_key"],
                model=row["model"],
                backend=row["backend"],
                runtime_version=row["runtime_version"],
                role=AttemptRole(row["role"]),
                status=AttemptStatus(row["status"]),
                result_id=row["result_id"],
                used=bool(row["used"]),
                noisy=bool(row["noisy"]),
                p50_cv=row["p50_cv"],
                environment=(
                    ()
                    if row["environment"] is None
                    else _ENVIRONMENTS.validate_python(row["environment"])
                ),
                error=row["error"],
                id=row["id"],
                created_at=row["created_at"],
            )
            for row in rows
        ]
