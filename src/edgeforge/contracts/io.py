"""Load and dump contract documents as JSON or YAML, with version checks.

Loading goes through :func:`load_document`, which parses the text, checks
``schema_version`` against the versions this release understands, and then validates
the model. Parsing is deliberately stricter than plain ``yaml.safe_load``:

* duplicate mapping keys are an error (PyYAML would silently keep the last one);
* YAML timestamps stay strings, so time zones are validated by the model rather than
  being dropped by the YAML parser;
* documents larger than :data:`MAX_DOCUMENT_BYTES` are rejected before parsing;
* a file must hold exactly one document whose top level is a mapping.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Final, Literal, NoReturn, TypeVar, assert_never

import yaml
from pydantic import BaseModel, ValidationError

from edgeforge.contracts.agent import (
    AGENT_PROTOCOL_VERSION,
    JOB_ASSIGNMENT_SCHEMA_VERSION,
    JOB_REPORT_SCHEMA_VERSION,
    AgentHeartbeat,
    AgentRegistration,
    HeartbeatAck,
    JobAssignment,
    JobReport,
    LeaseRenewal,
    LeaseRenewed,
    RegistrationAccepted,
    upgrade_job_assignment_v1,
    upgrade_job_report_v1,
)
from edgeforge.contracts.benchmark import (
    MANIFEST_SCHEMA_VERSION,
    RESULT_SCHEMA_VERSION,
    BenchmarkManifest,
    BenchmarkResult,
    upgrade_manifest_v1,
    upgrade_result_v1,
)
from edgeforge.contracts.calibration import CALIBRATION_SET_SCHEMA_VERSION, CalibrationSet
from edgeforge.contracts.deployment import DEPLOYMENT_SCHEMA_VERSION, DeploymentSpec
from edgeforge.contracts.hardware import HARDWARE_STATUS_SCHEMA_VERSION, HardwareStatusReport
from edgeforge.contracts.model_io import MODEL_IO_CONTRACT_SCHEMA_VERSION, ModelIOContract
from edgeforge.contracts.passport import PASSPORT_SCHEMA_VERSION, ModelPassport
from edgeforge.contracts.plan import (
    PLAN_SPEC_SCHEMA_VERSION,
    QUALITY_EVIDENCE_SCHEMA_VERSION,
    PlanSpec,
    QualityEvidence,
)
from edgeforge.contracts.quantization import QUANTIZATION_RECORD_SCHEMA_VERSION, QuantizationRecord
from edgeforge.contracts.research import SPLIT_REGISTRY_SCHEMA_VERSION, SplitRegistry
from edgeforge.contracts.zoo import MODEL_REGISTRY_SCHEMA_VERSION, ModelRegistry

MAX_DOCUMENT_BYTES: Final = 1024 * 1024
"""Contract documents are small; anything bigger than 1 MiB is not one."""

Format = Literal["json", "yaml"]
ModelT = TypeVar("ModelT", bound=BaseModel)
Migration = Callable[[dict[str, Any]], dict[str, Any]]


class ContractError(ValueError):
    """A document could not be loaded as the requested contract."""


class UnsupportedSchemaVersionError(ContractError):
    """The document's ``schema_version`` is not one this release can read."""


class _StrictSafeLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys and leaves timestamps as strings."""


# Drop the implicit timestamp resolver: the copy keeps SafeLoader itself untouched.
_StrictSafeLoader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag != "tag:yaml.org,2002:timestamp"]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


def _construct_mapping(loader: _StrictSafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            duplicate = key in mapping
        except TypeError as exc:  # unhashable key such as a list
            raise yaml.constructor.ConstructorError(
                None, None, f"unhashable mapping key {key!r}", key_node.start_mark
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                "while constructing a mapping",
                node.start_mark,
                f"duplicate key {key!r}",
                key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=True)
    return mapping


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,
)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            msg = f"duplicate key {key!r}"
            raise ValueError(msg)
        result[key] = value
    return result


def _reject_constant(name: str) -> NoReturn:
    msg = f"non-standard JSON constant {name} is not allowed"
    raise ValueError(msg)


def parse_document(text: str | bytes, fmt: Format) -> dict[str, Any]:
    """Parse one JSON or YAML document into a mapping, applying the rules above."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    if len(raw) > MAX_DOCUMENT_BYTES:
        msg = f"document is {len(raw)} bytes; the limit is {MAX_DOCUMENT_BYTES}"
        raise ContractError(msg)
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        msg = f"document is not valid UTF-8: {exc}"
        raise ContractError(msg) from exc

    data: Any
    if fmt == "json":
        try:
            data = json.loads(
                decoded,
                object_pairs_hook=_reject_duplicate_json_keys,
                parse_constant=_reject_constant,
            )
        except ValueError as exc:
            msg = f"invalid JSON: {exc}"
            raise ContractError(msg) from exc
    elif fmt == "yaml":
        try:
            documents = list(yaml.load_all(decoded, Loader=_StrictSafeLoader))
        except yaml.YAMLError as exc:
            msg = f"invalid YAML: {exc}"
            raise ContractError(msg) from exc
        if len(documents) != 1:
            msg = f"expected exactly one YAML document, found {len(documents)}"
            raise ContractError(msg)
        data = documents[0]
    else:
        assert_never(fmt)

    if not isinstance(data, dict):
        msg = f"top level must be a mapping, not {type(data).__name__}"
        raise ContractError(msg)
    return data


def format_for_path(path: Path) -> Format:
    """Choose the format from a file extension."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in {".yaml", ".yml"}:
        return "yaml"
    msg = f"cannot tell the format of {path.name}: use .json, .yaml or .yml"
    raise ContractError(msg)


class _ContractSpec:
    def __init__(
        self,
        model: type[BaseModel],
        current_version: int,
        migrations: Mapping[int, Migration],
    ) -> None:
        self.model = model
        self.current_version = current_version
        # migrations[n] upgrades a version-n document to version n + 1.
        self.migrations = migrations


_CONTRACTS: Final[dict[type[BaseModel], _ContractSpec]] = {
    BenchmarkManifest: _ContractSpec(
        BenchmarkManifest, MANIFEST_SCHEMA_VERSION, {1: upgrade_manifest_v1}
    ),
    BenchmarkResult: _ContractSpec(BenchmarkResult, RESULT_SCHEMA_VERSION, {1: upgrade_result_v1}),
    JobAssignment: _ContractSpec(
        JobAssignment, JOB_ASSIGNMENT_SCHEMA_VERSION, {1: upgrade_job_assignment_v1}
    ),
    JobReport: _ContractSpec(JobReport, JOB_REPORT_SCHEMA_VERSION, {1: upgrade_job_report_v1}),
    DeploymentSpec: _ContractSpec(DeploymentSpec, DEPLOYMENT_SCHEMA_VERSION, {}),
    ModelPassport: _ContractSpec(ModelPassport, PASSPORT_SCHEMA_VERSION, {}),
    SplitRegistry: _ContractSpec(SplitRegistry, SPLIT_REGISTRY_SCHEMA_VERSION, {}),
    ModelRegistry: _ContractSpec(ModelRegistry, MODEL_REGISTRY_SCHEMA_VERSION, {}),
    CalibrationSet: _ContractSpec(CalibrationSet, CALIBRATION_SET_SCHEMA_VERSION, {}),
    QuantizationRecord: _ContractSpec(QuantizationRecord, QUANTIZATION_RECORD_SCHEMA_VERSION, {}),
    PlanSpec: _ContractSpec(PlanSpec, PLAN_SPEC_SCHEMA_VERSION, {}),
    QualityEvidence: _ContractSpec(QualityEvidence, QUALITY_EVIDENCE_SCHEMA_VERSION, {}),
    HardwareStatusReport: _ContractSpec(HardwareStatusReport, HARDWARE_STATUS_SCHEMA_VERSION, {}),
    ModelIOContract: _ContractSpec(ModelIOContract, MODEL_IO_CONTRACT_SCHEMA_VERSION, {}),
    **{
        message: _ContractSpec(message, AGENT_PROTOCOL_VERSION, {})
        for message in (
            AgentRegistration,
            RegistrationAccepted,
            LeaseRenewal,
            LeaseRenewed,
            AgentHeartbeat,
            HeartbeatAck,
        )
    },
}


def _upgrade(data: dict[str, Any], spec: _ContractSpec) -> dict[str, Any]:
    name = spec.model.__name__
    if "schema_version" not in data:
        msg = f"{name}: missing schema_version"
        raise UnsupportedSchemaVersionError(msg)
    version = data["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        msg = f"{name}: schema_version must be an integer, not {version!r}"
        raise UnsupportedSchemaVersionError(msg)
    if version > spec.current_version:
        msg = (
            f"{name}: schema_version {version} is newer than this EdgeForge release "
            f"supports ({spec.current_version}); upgrade EdgeForge to read it"
        )
        raise UnsupportedSchemaVersionError(msg)
    if version < 1:
        msg = f"{name}: schema_version {version} does not exist"
        raise UnsupportedSchemaVersionError(msg)
    while version < spec.current_version:
        migrate = spec.migrations.get(version)
        if migrate is None:
            msg = f"{name}: no migration from schema_version {version}"
            raise UnsupportedSchemaVersionError(msg)
        data = migrate(copy.deepcopy(data))
        version += 1
        data["schema_version"] = version
    return data


def validate_document(model: type[ModelT], data: Mapping[str, Any]) -> ModelT:
    """Upgrade ``data`` to the current schema version if needed, then validate it."""
    spec = _CONTRACTS.get(model)
    if spec is None:
        msg = f"{model.__name__} is not a registered contract"
        raise TypeError(msg)
    upgraded = _upgrade(dict(data), spec)
    try:
        return model.model_validate(upgraded)
    except ValidationError as exc:
        msg = f"{model.__name__} is invalid:\n{exc}"
        raise ContractError(msg) from exc


def load_document(model: type[ModelT], text: str | bytes, fmt: Format) -> ModelT:
    """Parse and validate a JSON or YAML document as ``model``."""
    return validate_document(model, parse_document(text, fmt))


def load_file(model: type[ModelT], path: Path) -> ModelT:
    """Load a contract from a ``.json``, ``.yaml`` or ``.yml`` file."""
    fmt = format_for_path(path)
    size = path.stat().st_size
    if size > MAX_DOCUMENT_BYTES:
        msg = f"{path.name} is {size} bytes; the limit is {MAX_DOCUMENT_BYTES}"
        raise ContractError(msg)
    return load_document(model, path.read_bytes(), fmt)


def dump_document(instance: BaseModel, fmt: Format) -> str:
    """Serialise a contract as JSON (indented) or YAML, in field order."""
    data = instance.model_dump(mode="json")
    if fmt == "json":
        return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if fmt == "yaml":
        text: str = yaml.safe_dump(
            data, sort_keys=False, allow_unicode=True, default_flow_style=False
        )
        return text
    assert_never(fmt)
