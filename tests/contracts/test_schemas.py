from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

from edgeforge.cli import main
from edgeforge.contracts.schema import (
    CONTRACT_SCHEMAS,
    expected_schema_files,
    render_schema,
    stale_schema_files,
    write_schema_files,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = REPO_ROOT / "schemas"
FIXTURES_V1 = REPO_ROOT / "tests" / "fixtures" / "contracts" / "v1"


def test_committed_schemas_are_up_to_date() -> None:
    stale = stale_schema_files(SCHEMA_DIR)
    assert not stale, f"run `uv run edgeforge schemas export` and commit: {stale}"


@pytest.mark.parametrize("filename", sorted(CONTRACT_SCHEMAS))
def test_schema_is_valid_draft_2020_12(filename: str) -> None:
    schema = json.loads(render_schema(filename, CONTRACT_SCHEMAS[filename]))
    Draft202012Validator.check_schema(schema)
    assert schema["$id"] == f"urn:edgeforge:schema:{filename}"
    assert schema["additionalProperties"] is False


def _load_fixture(path: Path) -> object:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    # BaseLoader keeps every scalar a string; the schemas want real types, so use the
    # safe loader but read timestamps back as text, as EdgeForge itself does.
    from edgeforge.contracts.io import parse_document  # noqa: PLC0415

    return parse_document(text, "yaml")


@pytest.mark.parametrize(
    ("fixture", "schema_file"),
    [
        ("benchmark-manifest.yaml", "benchmark-manifest.v1.schema.json"),
        ("benchmark-result-measured.json", "benchmark-result.v1.schema.json"),
        ("benchmark-result-predicted.yaml", "benchmark-result.v1.schema.json"),
        ("deployment-spec-detection.yaml", "deployment-spec.v1.schema.json"),
        ("deployment-spec-minimal.yaml", "deployment-spec.v1.schema.json"),
        ("model-passport.yaml", "model-passport.v1.schema.json"),
        ("agent-registration.json", "agent-registration.v1.schema.json"),
        ("agent-job-assignment.json", "agent-job-assignment.v1.schema.json"),
        ("agent-job-report-succeeded.json", "agent-job-report.v1.schema.json"),
        ("agent-job-report-failed.json", "agent-job-report.v1.schema.json"),
        ("agent-heartbeat.json", "agent-heartbeat.v1.schema.json"),
        ("agent-heartbeat-ack.json", "agent-heartbeat-ack.v1.schema.json"),
        ("split-registry.yaml", "split-registry.v1.schema.json"),
        ("model-io-contract.yaml", "model-io-contract.v1.schema.json"),
        ("hardware-status.json", "hardware-status.v1.schema.json"),
        ("calibration-set.yaml", "calibration-set.v1.schema.json"),
        ("quantization-record.yaml", "quantization-record.v1.schema.json"),
    ],
)
def test_fixtures_validate_against_committed_schema(fixture: str, schema_file: str) -> None:
    """Non-Python consumers validate with the JSON Schema; it must accept real files."""
    schema = json.loads((SCHEMA_DIR / schema_file).read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(_load_fixture(FIXTURES_V1 / fixture))


def test_schema_rejects_unknown_field() -> None:
    schema = json.loads((SCHEMA_DIR / "benchmark-manifest.v1.schema.json").read_text("utf-8"))
    data = yaml.safe_load((FIXTURES_V1 / "benchmark-manifest.yaml").read_text("utf-8"))
    data["provenance"]["started_at"] = "2026-12-15T07:40:00Z"
    data["typo_field"] = 1
    assert not Draft202012Validator(schema).is_valid(data)


def test_write_reports_changes_and_removes_orphans(tmp_path: Path) -> None:
    orphan = tmp_path / "old-contract.v1.schema.json"
    orphan.write_text("{}", encoding="utf-8")
    unrelated = tmp_path / "notes.txt"
    unrelated.write_text("keep me", encoding="utf-8")

    assert stale_schema_files(tmp_path) == [*expected_schema_files(), orphan.name]
    changed = write_schema_files(tmp_path)
    assert sorted(changed) == sorted([*expected_schema_files(), orphan.name])
    assert not orphan.exists()
    assert unrelated.exists()
    assert stale_schema_files(tmp_path) == []
    assert write_schema_files(tmp_path) == []


def test_written_files_use_lf_line_endings(tmp_path: Path) -> None:
    write_schema_files(tmp_path)
    for filename in expected_schema_files():
        assert b"\r\n" not in (tmp_path / filename).read_bytes()


def test_cli_check_fails_on_stale_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schemas", "export", "--check", "--dir", str(tmp_path)]) == 1
    assert "out of date" in capsys.readouterr().err
    assert not any(tmp_path.iterdir()), "--check must not write"


def test_cli_export_then_check_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tmp_path / "nested" / "schemas"
    assert main(["schemas", "export", "--dir", str(target)]) == 0
    assert "wrote" in capsys.readouterr().out
    assert main(["schemas", "export", "--check", "--dir", str(target)]) == 0
    assert main(["schemas", "export", "--dir", str(target)]) == 0
    assert "already up to date" in capsys.readouterr().out


def test_cli_schemas_without_action_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["schemas"]) == 2
    assert "usage:" in capsys.readouterr().err
