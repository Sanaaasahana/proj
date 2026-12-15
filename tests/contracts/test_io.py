from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from edgeforge.contracts import (
    BenchmarkManifest,
    BenchmarkResult,
    ContractError,
    UnsupportedSchemaVersionError,
    dump_document,
    load_document,
    load_file,
    validate_document,
)
from edgeforge.contracts.io import MAX_DOCUMENT_BYTES, parse_document


def test_yaml_duplicate_keys_are_rejected() -> None:
    with pytest.raises(ContractError, match="duplicate key 'a'"):
        parse_document("a: 1\nb: 2\na: 3\n", "yaml")


def test_nested_yaml_duplicate_keys_are_rejected() -> None:
    with pytest.raises(ContractError, match="duplicate key 'threads'"):
        parse_document("runtime:\n  threads: 1\n  threads: 2\n", "yaml")


def test_yaml_unhashable_key_is_rejected() -> None:
    with pytest.raises(ContractError, match="unhashable"):
        parse_document("? [1, 2]\n: x\n", "yaml")


def test_json_duplicate_keys_are_rejected() -> None:
    with pytest.raises(ContractError, match="duplicate key 'a'"):
        parse_document('{"a": 1, "a": 2}', "json")


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_json_non_standard_constants_are_rejected(constant: str) -> None:
    with pytest.raises(ContractError, match="non-standard"):
        parse_document(f'{{"a": {constant}}}', "json")


def test_yaml_timestamps_stay_strings() -> None:
    data = parse_document("t: 2026-12-15T07:40:00\nd: 2026-12-15\n", "yaml")
    assert data == {"t": "2026-12-15T07:40:00", "d": "2026-12-15"}


def test_yaml_timestamp_resolver_change_does_not_leak_into_safe_loader() -> None:
    import yaml  # noqa: PLC0415

    assert not isinstance(yaml.safe_load("d: 2026-12-15")["d"], str)


@pytest.mark.parametrize(
    ("text", "fmt", "match"),
    [
        ("- 1\n- 2\n", "yaml", "top level must be a mapping, not list"),
        ("", "yaml", "exactly one YAML document, found 0"),
        ("~\n", "yaml", "top level must be a mapping, not NoneType"),
        ("a: 1\n---\nb: 2\n", "yaml", "exactly one YAML document, found 2"),
        ("a: [1\n", "yaml", "invalid YAML"),
        ("[1, 2]", "json", "top level must be a mapping"),
        ("{", "json", "invalid JSON"),
        ("!!python/object:os.system {}", "yaml", "invalid YAML"),
    ],
)
def test_malformed_documents_are_rejected(text: str, fmt: Any, match: str) -> None:
    with pytest.raises(ContractError, match=match):
        parse_document(text, fmt)


def test_oversized_document_is_rejected_before_parsing() -> None:
    with pytest.raises(ContractError, match="limit"):
        parse_document(b"a: " + b"x" * MAX_DOCUMENT_BYTES, "yaml")


def test_invalid_utf8_is_rejected() -> None:
    with pytest.raises(ContractError, match="UTF-8"):
        parse_document(b"a: \xff\xfe\n", "yaml")


def test_utf8_bom_is_accepted() -> None:
    assert parse_document('﻿{"a": 1}'.encode(), "json") == {"a": 1}


def test_validation_errors_are_contract_errors(manifest_data: dict[str, Any]) -> None:
    manifest_data["device"]["ram_gb"] = -1
    with pytest.raises(ContractError, match=r"BenchmarkManifest is invalid:[\s\S]*ram_gb"):
        validate_document(BenchmarkManifest, manifest_data)


@pytest.mark.parametrize(
    ("version", "match"),
    [
        (3, "newer than this EdgeForge release supports"),
        (0, "does not exist"),
        (-1, "does not exist"),
        (True, "must be an integer"),
        ("1", "must be an integer"),
        (1.0, "must be an integer"),
        (None, "must be an integer"),
    ],
)
def test_schema_version_is_checked_first(
    manifest_data: dict[str, Any], version: object, match: str
) -> None:
    manifest_data["schema_version"] = version
    with pytest.raises(UnsupportedSchemaVersionError, match=match):
        validate_document(BenchmarkManifest, manifest_data)


def test_missing_schema_version_is_rejected(manifest_data: dict[str, Any]) -> None:
    del manifest_data["schema_version"]
    with pytest.raises(UnsupportedSchemaVersionError, match="missing schema_version"):
        validate_document(BenchmarkManifest, manifest_data)


def test_unregistered_model_is_rejected() -> None:
    from pydantic import BaseModel  # noqa: PLC0415

    class NotAContract(BaseModel):
        pass

    with pytest.raises(TypeError, match="not a registered contract"):
        validate_document(NotAContract, {"schema_version": 1})


def test_load_file_picks_format_from_extension(tmp_path: Path, manifest: BenchmarkManifest) -> None:
    for name, fmt in [("m.json", "json"), ("m.yaml", "yaml"), ("m.YML", "yaml")]:
        path = tmp_path / name
        path.write_text(dump_document(manifest, fmt), encoding="utf-8")  # type: ignore[arg-type]
        assert load_file(BenchmarkManifest, path) == manifest


def test_load_file_rejects_unknown_extension(tmp_path: Path) -> None:
    path = tmp_path / "manifest.txt"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ContractError, match=r"\.json, \.yaml or \.yml"):
        load_file(BenchmarkManifest, path)


def test_load_file_rejects_oversized_file(tmp_path: Path) -> None:
    path = tmp_path / "big.json"
    path.write_bytes(b" " * (MAX_DOCUMENT_BYTES + 1))
    with pytest.raises(ContractError, match="limit"):
        load_file(BenchmarkManifest, path)


def test_json_dump_is_valid_strict_json(measured_result: BenchmarkResult) -> None:
    text = dump_document(measured_result, "json")
    json.loads(text, parse_constant=lambda name: pytest.fail(f"unexpected {name}"))
    assert text.endswith("\n")


def test_yaml_dump_reads_back_with_plain_safe_load(manifest: BenchmarkManifest) -> None:
    import yaml  # noqa: PLC0415

    data = yaml.safe_load(dump_document(manifest, "yaml"))
    assert data["runtime"]["version"] == "2025.3.0"
    assert data["schema_version"] == 2


def test_load_document_accepts_bytes(manifest: BenchmarkManifest) -> None:
    raw = dump_document(manifest, "json").encode("utf-8")
    assert load_document(BenchmarkManifest, raw, "json") == manifest


def test_migrations_upgrade_old_documents_step_by_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """The upgrade path has no real migration yet; prove the mechanism with a toy one."""
    from typing import Literal  # noqa: PLC0415

    from pydantic import BaseModel  # noqa: PLC0415

    from edgeforge.contracts import io  # noqa: PLC0415

    class Toy(BaseModel):
        schema_version: Literal[3]
        size_mb: float

    def v1_to_v2(doc: dict[str, Any]) -> dict[str, Any]:
        doc["size_kb"] = doc.pop("size_bytes") / 1024
        return doc

    def v2_to_v3(doc: dict[str, Any]) -> dict[str, Any]:
        doc["size_mb"] = doc.pop("size_kb") / 1024
        return doc

    full = io._ContractSpec(Toy, 3, {1: v1_to_v2, 2: v2_to_v3})
    registry_full: dict[type[BaseModel], io._ContractSpec] = dict(io._CONTRACTS)
    registry_full[Toy] = full
    monkeypatch.setattr(io, "_CONTRACTS", registry_full)
    original: dict[str, Any] = {"schema_version": 1, "size_bytes": 3 * 1024 * 1024}
    toy = validate_document(Toy, original)
    assert toy == Toy(schema_version=3, size_mb=3.0)
    assert original == {"schema_version": 1, "size_bytes": 3 * 1024 * 1024}, "input mutated"

    gap = io._ContractSpec(Toy, 3, {2: v2_to_v3})
    registry_gap: dict[type[BaseModel], io._ContractSpec] = dict(io._CONTRACTS)
    registry_gap[Toy] = gap
    monkeypatch.setattr(io, "_CONTRACTS", registry_gap)
    with pytest.raises(UnsupportedSchemaVersionError, match="no migration from schema_version 1"):
        validate_document(Toy, {"schema_version": 1, "size_bytes": 1})
