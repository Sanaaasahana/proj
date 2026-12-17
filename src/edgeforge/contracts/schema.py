"""Generate the JSON Schema files committed under ``schemas/``.

The files for each contract's current version are generated from the Pydantic models,
never edited by hand. A test fails if the committed files differ from what the models
produce (ADR 0010), and ``edgeforge schemas export`` rewrites them.

Schemas of earlier versions are frozen: when a contract's version goes up, its last
generated schema file is copied into ``edgeforge/contracts/frozen_schemas/`` and from
then on exported byte for byte, so tools that still read old documents keep a schema
for them.
"""

from __future__ import annotations

import json
from functools import cache
from importlib import resources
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
from edgeforge.contracts.calibration import CalibrationSet
from edgeforge.contracts.deployment import DeploymentSpec
from edgeforge.contracts.hardware import HardwareStatusReport
from edgeforge.contracts.model_io import ModelIOContract
from edgeforge.contracts.passport import ModelPassport
from edgeforge.contracts.plan import PlanSpec, QualityEvidence
from edgeforge.contracts.quantization import QuantizationRecord
from edgeforge.contracts.research import SplitRegistry
from edgeforge.contracts.zoo import ModelRegistry

JSON_SCHEMA_DIALECT: Final = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_ID_BASE: Final = "urn:edgeforge:schema:"
"""Schemas are identified by URN until the project has a domain to publish them under."""

CONTRACT_SCHEMAS: Final[dict[str, type[BaseModel]]] = {
    "benchmark-manifest.v2.schema.json": BenchmarkManifest,
    "benchmark-result.v2.schema.json": BenchmarkResult,
    "deployment-spec.v1.schema.json": DeploymentSpec,
    "model-passport.v1.schema.json": ModelPassport,
    "split-registry.v1.schema.json": SplitRegistry,
    "model-registry.v1.schema.json": ModelRegistry,
    "model-io-contract.v1.schema.json": ModelIOContract,
    "hardware-status.v1.schema.json": HardwareStatusReport,
    "calibration-set.v1.schema.json": CalibrationSet,
    "quantization-record.v1.schema.json": QuantizationRecord,
    "plan-spec.v1.schema.json": PlanSpec,
    "quality-evidence.v1.schema.json": QualityEvidence,
    "agent-registration.v1.schema.json": AgentRegistration,
    "agent-registration-accepted.v1.schema.json": RegistrationAccepted,
    "agent-job-assignment.v2.schema.json": JobAssignment,
    "agent-lease-renewal.v1.schema.json": LeaseRenewal,
    "agent-lease-renewed.v1.schema.json": LeaseRenewed,
    "agent-job-report.v2.schema.json": JobReport,
    "agent-heartbeat.v1.schema.json": AgentHeartbeat,
    "agent-heartbeat-ack.v1.schema.json": HeartbeatAck,
}


@cache
def frozen_schemas() -> dict[str, str]:
    """Schema files of earlier contract versions, by file name, exactly as frozen."""
    folder = resources.files("edgeforge.contracts") / "frozen_schemas"
    return {
        entry.name: entry.read_text(encoding="utf-8")
        for entry in sorted(folder.iterdir(), key=lambda e: e.name)
        if entry.name.endswith(".schema.json")
    }


def expected_schema_files() -> dict[str, str]:
    """Every schema file ``schemas/`` must hold, with its exact text."""
    files = {name: render_schema(name, model) for name, model in CONTRACT_SCHEMAS.items()}
    overlap = sorted(set(files) & set(frozen_schemas()))
    if overlap:
        msg = f"schema files both generated and frozen: {', '.join(overlap)}"
        raise RuntimeError(msg)
    return {**files, **frozen_schemas()}


def build_schema(filename: str, model: type[BaseModel]) -> dict[str, Any]:
    """Return the JSON Schema for ``model``, with ``$schema`` and ``$id`` set."""
    generated = model.model_json_schema(mode="validation")
    return {"$schema": JSON_SCHEMA_DIALECT, "$id": SCHEMA_ID_BASE + filename, **generated}


def render_schema(filename: str, model: type[BaseModel]) -> str:
    """Return the exact text written to disk for one schema."""
    return json.dumps(build_schema(filename, model), indent=2, ensure_ascii=False) + "\n"


def stale_schema_files(directory: Path) -> list[str]:
    """Return the names of schema files that are missing, outdated or unexpected."""
    expected = expected_schema_files()
    stale = []
    for filename, text in expected.items():
        path = directory / filename
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            stale.append(filename)
    if directory.is_dir():
        stale.extend(
            sorted(p.name for p in directory.glob("*.schema.json") if p.name not in expected)
        )
    return stale


def write_schema_files(directory: Path) -> list[str]:
    """Write every schema into ``directory``; return the names of files that changed.

    Schema files in ``directory`` that no longer belong to any contract are deleted, so
    a renamed schema cannot linger.
    """
    directory.mkdir(parents=True, exist_ok=True)
    expected = expected_schema_files()
    changed = []
    for filename, text in expected.items():
        path = directory / filename
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            # newline="\n" keeps the bytes identical on Windows and Linux.
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            changed.append(filename)
    for orphan in directory.glob("*.schema.json"):
        if orphan.name not in expected:
            orphan.unlink()
            changed.append(orphan.name)
    return changed
