"""Benchmark manifest and result version 2, and the upgrade from version 1 (ADR 0017)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ValidationError

from edgeforge.contracts import (
    BenchmarkManifest,
    BenchmarkResult,
    JobAssignment,
    JobReport,
    Metric,
    check_report_matches_assignment,
    check_result_matches_manifest,
    dump_document,
    load_document,
    load_file,
)
from edgeforge.contracts.benchmark import (
    MIN_RUNS_FOR_P99,
    NotMeasured,
    ResultMismatchError,
)
from edgeforge.contracts.io import Format
from edgeforge.contracts.schema import frozen_schemas

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "contracts"
V1 = FIXTURES / "v1"
V2 = FIXTURES / "v2"
SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"

# Frozen schema files must never change: tools that read old documents rely on them.
FROZEN_SHA256 = {
    "agent-job-assignment.v1.schema.json": (
        "d3f2ffa876f2f893f9199a2e9cd6873bb97c4fdcbe7cd98506f956afaa3fefb3"
    ),
    "agent-job-report.v1.schema.json": (
        "194cf0e7e44420ce1e42e1856b0aee6c79c15f2de80d2589ccaff9f6043262b0"
    ),
    "benchmark-manifest.v1.schema.json": (
        "95dd634374394d359ec0a8bf08cc7f7b19d1ccccec087bd3a728bb7bdea16643"
    ),
    "benchmark-result.v1.schema.json": (
        "1cfc56a1eaa5ee57cbffd3ac4f9c14d147196678539311a5981758dea2f0b0e3"
    ),
}
V2_FIXTURE_HASH = "sha256:478e1214a466d86e2e222484af630a272483650099a498398bec1307ad99d90c"


@pytest.fixture
def manifest_v2() -> BenchmarkManifest:
    return load_file(BenchmarkManifest, V2 / "benchmark-manifest.yaml")


@pytest.fixture
def result_v2() -> BenchmarkResult:
    return load_file(BenchmarkResult, V2 / "benchmark-result-measured.json")


def _dump(model: BenchmarkManifest | BenchmarkResult) -> dict[str, Any]:
    return model.model_dump(mode="json")


def _set(data: dict[str, Any], path: str, value: object) -> dict[str, Any]:
    changed = copy.deepcopy(data)
    *parents, leaf = path.split(".")
    node: Any = changed
    for key in parents:
        node = node[key]
    node[leaf] = value
    return changed


# -- upgrading version 1 ---------------------------------------------------------------


def test_v1_manifest_upgrades_without_inventing_anything() -> None:
    manifest = load_file(BenchmarkManifest, V1 / "benchmark-manifest.yaml")
    assert manifest.schema_version == 2
    assert manifest.protocol.thermal_sample_interval_s is None
    assert manifest.protocol.background is None
    assert dump_document(manifest, "json").count('"schema_version": 2') == 1


def test_v1_result_upgrades_and_still_answers_its_manifest() -> None:
    manifest = load_file(BenchmarkManifest, V1 / "benchmark-manifest.yaml")
    result = load_file(BenchmarkResult, V1 / "benchmark-result-measured.json")
    assert result.schema_version == 2
    assert result.manifest_hash != manifest.conditions_hash()
    check_result_matches_manifest(result, manifest)


def test_new_metrics_of_an_upgraded_result_read_as_not_requested() -> None:
    result = load_file(BenchmarkResult, V1 / "benchmark-result-measured.json")
    assert result.outcome(Metric.LATENCY_MS_P99) is None
    assert result.outcome(Metric.PEAK_ACCELERATOR_MEMORY_MB) is None


def test_v1_agent_messages_upgrade_their_embedded_documents() -> None:
    assignment = load_file(JobAssignment, V1 / "agent-job-assignment.json")
    report = load_file(JobReport, V1 / "agent-job-report-succeeded.json")
    assert assignment.schema_version == 2
    assert assignment.manifest.schema_version == 2
    assert report.schema_version == 2
    check_report_matches_assignment(report, assignment)


def test_failed_v1_report_upgrades() -> None:
    report = load_file(JobReport, V1 / "agent-job-report-failed.json")
    assert report.schema_version == 2
    assert report.report.outcome == "failed"


def test_upgraded_documents_match_the_v2_schema() -> None:
    cases: list[tuple[str, type[BaseModel], str]] = [
        ("benchmark-manifest.yaml", BenchmarkManifest, "benchmark-manifest.v2.schema.json"),
        ("benchmark-result-measured.json", BenchmarkResult, "benchmark-result.v2.schema.json"),
        ("agent-job-assignment.json", JobAssignment, "agent-job-assignment.v2.schema.json"),
        ("agent-job-report-succeeded.json", JobReport, "agent-job-report.v2.schema.json"),
    ]
    for name, model, schema in cases:
        document = load_file(model, V1 / name).model_dump(mode="json")
        validator = Draft202012Validator(json.loads((SCHEMAS / schema).read_text("utf-8")))
        validator.validate(document)


# -- version 2 fixtures ----------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_v2_fixtures_round_trip(
    manifest_v2: BenchmarkManifest, result_v2: BenchmarkResult, fmt: Format
) -> None:
    for model in (manifest_v2, result_v2):
        text = dump_document(model, fmt)
        again = load_document(type(model), text, fmt)
        assert again == model
        assert dump_document(again, fmt) == text


def test_v2_conditions_hash_is_pinned(manifest_v2: BenchmarkManifest) -> None:
    assert manifest_v2.conditions_hash() == V2_FIXTURE_HASH
    assert manifest_v2.v1_conditions_hash() is None


def test_v2_result_answers_v2_manifest(
    manifest_v2: BenchmarkManifest, result_v2: BenchmarkResult
) -> None:
    check_result_matches_manifest(result_v2, manifest_v2)
    outcome = result_v2.outcome(Metric.PEAK_ACCELERATOR_MEMORY_MB)
    assert isinstance(outcome, NotMeasured)
    assert outcome.not_measured == "unavailable"


@pytest.mark.parametrize(
    ("fixture", "schema"),
    [
        ("benchmark-manifest.yaml", "benchmark-manifest.v2.schema.json"),
        ("benchmark-result-measured.json", "benchmark-result.v2.schema.json"),
    ],
)
def test_v2_fixtures_match_committed_schema(fixture: str, schema: str) -> None:
    model = BenchmarkManifest if fixture.startswith("benchmark-manifest") else BenchmarkResult
    document = load_file(model, V2 / fixture).model_dump(mode="json")
    validator = Draft202012Validator(json.loads((SCHEMAS / schema).read_text("utf-8")))
    validator.validate(document)


def test_frozen_schemas_never_change() -> None:
    texts = frozen_schemas()
    assert sorted(texts) == sorted(FROZEN_SHA256)
    for name, text in texts.items():
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == FROZEN_SHA256[name], name


# -- manifest rules --------------------------------------------------------------------


def test_p99_needs_enough_runs(manifest_v2: BenchmarkManifest) -> None:
    data = _set(_dump(manifest_v2), "protocol.measured_runs", MIN_RUNS_FOR_P99 - 1)
    with pytest.raises(ValidationError, match="p99 metrics need at least"):
        BenchmarkManifest.model_validate(data)
    data = _set(data, "measured", ["latency_ms_p50"])
    assert BenchmarkManifest.model_validate(data).protocol.measured_runs == MIN_RUNS_FOR_P99 - 1


def test_pipeline_metrics_need_dataset_input(manifest_v2: BenchmarkManifest) -> None:
    data = _set(_dump(manifest_v2), "protocol.input", {"kind": "random", "seed": 0})
    with pytest.raises(ValidationError, match="need dataset input"):
        BenchmarkManifest.model_validate(data)


def test_thermal_metrics_need_sampling(manifest_v2: BenchmarkManifest) -> None:
    data = _set(_dump(manifest_v2), "protocol.thermal_sample_interval_s", None)
    with pytest.raises(ValidationError, match="thermal_sample_interval_s"):
        BenchmarkManifest.model_validate(data)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("protocol.thermal_sample_interval_s", 0),
        ("protocol.thermal_sample_interval_s", 61),
        ("protocol.thermal_sample_interval_s", float("nan")),
        ("protocol.background", {"kind": "gpu", "threads": 1}),
        ("protocol.background", {"kind": "cpu", "threads": 0}),
        ("protocol.background", {"kind": "cpu", "threads": 1025}),
        ("protocol.background", {"kind": "cpu", "threads": 1, "duty_cycle": 0}),
        ("protocol.background", {"kind": "cpu", "threads": 1, "duty_cycle": 1.5}),
        ("schema_version", 1),
    ],
)
def test_invalid_v2_manifests(manifest_v2: BenchmarkManifest, path: str, value: object) -> None:
    with pytest.raises(ValidationError):
        BenchmarkManifest.model_validate(_set(_dump(manifest_v2), path, value))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("protocol.thermal_sample_interval_s", 2.0),
        ("protocol.background", None),
        ("protocol.background", {"kind": "cpu", "threads": 3, "duty_cycle": 0.5}),
        ("protocol.background", {"kind": "cpu", "threads": 2, "duty_cycle": 1.0}),
    ],
)
def test_thermal_and_background_are_conditions(
    manifest_v2: BenchmarkManifest, path: str, value: object
) -> None:
    changed = BenchmarkManifest.model_validate(_set(_dump(manifest_v2), path, value))
    assert changed.conditions_hash() != manifest_v2.conditions_hash()


def test_v2_feature_hides_v1_hash(manifest: BenchmarkManifest) -> None:
    data = _dump(manifest)
    assert BenchmarkManifest.model_validate(data).v1_conditions_hash() is not None
    for path, value in [
        ("protocol.thermal_sample_interval_s", 1.0),
        ("protocol.background", {"kind": "cpu", "threads": 1}),
        ("measured", ["latency_ms_p50", "latency_ms_p99"]),
    ]:
        assert (
            BenchmarkManifest.model_validate(_set(data, path, value)).v1_conditions_hash() is None
        )


# -- result rules ----------------------------------------------------------------------


def test_requested_metric_may_be_not_measured_but_not_missing(
    manifest_v2: BenchmarkManifest, result_v2: BenchmarkResult
) -> None:
    data = _dump(result_v2)
    del data["metrics"]["temperature_c_max"]
    with pytest.raises(ResultMismatchError, match="missing requested metrics"):
        check_result_matches_manifest(BenchmarkResult.model_validate(data), manifest_v2)

    data = _set(_dump(result_v2), "metrics.temperature_c_max", {"not_measured": "failed"})
    check_result_matches_manifest(BenchmarkResult.model_validate(data), manifest_v2)


def test_measured_result_needs_one_real_value(result_v2: BenchmarkResult) -> None:
    data = _dump(result_v2)
    data["metrics"] = {m: {"not_measured": "unsupported"} for m in data["metrics"]}
    with pytest.raises(ValidationError, match="at least one measured value"):
        BenchmarkResult.model_validate(data)


def test_estimates_cannot_be_not_measured() -> None:
    data = load_file(BenchmarkResult, V1 / "benchmark-result-predicted.yaml").model_dump(
        mode="json"
    )
    data["metrics"]["load_time_ms"] = {"not_measured": "unavailable"}
    with pytest.raises(ValidationError, match="cannot be not_measured"):
        BenchmarkResult.model_validate(data)


@pytest.mark.parametrize(
    "value",
    [
        {"not_measured": "zero"},
        {"not_measured": "unavailable", "detail": ""},
        {"not_measured": "unavailable", "detail": "x" * 501},
        {"not_measured": "unavailable", "value": 0.0},
        {"value": 1.2, "repeat_values": [0.5, 1.2, 1.3, 1.2, 1.1]},
        {"value": 0.5, "repeat_values": [0.5, 0.5, 0.5, 0.5, 1.01]},
    ],
)
def test_invalid_throttling_outcomes(result_v2: BenchmarkResult, value: object) -> None:
    data = _set(_dump(result_v2), "metrics.throttled_time_fraction", value)
    with pytest.raises(ValidationError):
        BenchmarkResult.model_validate(data)


def test_not_measured_never_reads_as_zero(result_v2: BenchmarkResult) -> None:
    text = dump_document(result_v2, "json")
    memory = json.loads(text)["metrics"]["peak_accelerator_memory_mb"]
    assert "value" not in memory
    assert memory["not_measured"] == "unavailable"
