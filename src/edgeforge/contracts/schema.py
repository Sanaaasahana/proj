"""Generate the JSON Schema files committed under ``schemas/``.

The files are generated from the Pydantic models, never edited by hand. A test fails if
the committed files differ from what the models produce (ADR 0010), and
``edgeforge schemas export`` rewrites them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel

from edgeforge.contracts.agent import (
    AgentHeartbeat,
    AgentRegistration,
    HeartbeatAck,
    JobAssignment,
    JobReport,
    LeaseRenewal,
    LeaseRenewed,
    RegistrationAccepted,
)
from edgeforge.contracts.benchmark import BenchmarkManifest, BenchmarkResult
from edgeforge.contracts.deployment import DeploymentSpec
from edgeforge.contracts.passport import ModelPassport

JSON_SCHEMA_DIALECT: Final = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_ID_BASE: Final = "urn:edgeforge:schema:"
"""Schemas are identified by URN until the project has a domain to publish them under."""

CONTRACT_SCHEMAS: Final[dict[str, type[BaseModel]]] = {
    "benchmark-manifest.v1.schema.json": BenchmarkManifest,
    "benchmark-result.v1.schema.json": BenchmarkResult,
    "deployment-spec.v1.schema.json": DeploymentSpec,
    "model-passport.v1.schema.json": ModelPassport,
    "agent-registration.v1.schema.json": AgentRegistration,
    "agent-registration-accepted.v1.schema.json": RegistrationAccepted,
    "agent-job-assignment.v1.schema.json": JobAssignment,
    "agent-lease-renewal.v1.schema.json": LeaseRenewal,
    "agent-lease-renewed.v1.schema.json": LeaseRenewed,
    "agent-job-report.v1.schema.json": JobReport,
    "agent-heartbeat.v1.schema.json": AgentHeartbeat,
    "agent-heartbeat-ack.v1.schema.json": HeartbeatAck,
}


def build_schema(filename: str, model: type[BaseModel]) -> dict[str, Any]:
    """Return the JSON Schema for ``model``, with ``$schema`` and ``$id`` set."""
    generated = model.model_json_schema(mode="validation")
    return {"$schema": JSON_SCHEMA_DIALECT, "$id": SCHEMA_ID_BASE + filename, **generated}


def render_schema(filename: str, model: type[BaseModel]) -> str:
    """Return the exact text written to disk for one schema."""
    return json.dumps(build_schema(filename, model), indent=2, ensure_ascii=False) + "\n"


def stale_schema_files(directory: Path) -> list[str]:
    """Return the names of schema files that are missing, outdated or unexpected."""
    stale = []
    for filename, model in CONTRACT_SCHEMAS.items():
        path = directory / filename
        if not path.is_file() or path.read_text(encoding="utf-8") != render_schema(filename, model):
            stale.append(filename)
    if directory.is_dir():
        stale.extend(
            sorted(
                p.name for p in directory.glob("*.schema.json") if p.name not in CONTRACT_SCHEMAS
            )
        )
    return stale


def write_schema_files(directory: Path) -> list[str]:
    """Write every schema into ``directory``; return the names of files that changed.

    Schema files in ``directory`` that no longer belong to any contract are deleted, so
    a renamed schema cannot linger.
    """
    directory.mkdir(parents=True, exist_ok=True)
    changed = []
    for filename, model in CONTRACT_SCHEMAS.items():
        path = directory / filename
        text = render_schema(filename, model)
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            # newline="\n" keeps the bytes identical on Windows and Linux.
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            changed.append(filename)
    for orphan in directory.glob("*.schema.json"):
        if orphan.name not in CONTRACT_SCHEMAS:
            orphan.unlink()
            changed.append(orphan.name)
    return changed
