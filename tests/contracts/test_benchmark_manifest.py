from __future__ import annotations

import copy
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from edgeforge.contracts import BenchmarkManifest, dump_document, load_document
from edgeforge.contracts.benchmark import V1_METRICS
from edgeforge.contracts.io import Format


def _with(data: dict[str, Any], path: str, value: object) -> dict[str, Any]:
    """Return a deep copy of ``data`` with the dotted ``path`` set to ``value``."""
    changed = copy.deepcopy(data)
    *parents, leaf = path.split(".")
    node = changed
    for key in parents:
        node = node[key]
    node[leaf] = value
    return changed


def _without(data: dict[str, Any], path: str) -> dict[str, Any]:
    changed = copy.deepcopy(data)
    *parents, leaf = path.split(".")
    node = changed
    for key in parents:
        node = node[key]
    del node[leaf]
    return changed


@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_round_trip_gives_identical_object_and_text(
    manifest: BenchmarkManifest, fmt: Format
) -> None:
    text = dump_document(manifest, fmt)
    again = load_document(BenchmarkManifest, text, fmt)
    assert again == manifest
    assert dump_document(again, fmt) == text


def test_conditions_hash_is_pinned(
    manifest: BenchmarkManifest, manifest_hash: str, v1_manifest_hash: str
) -> None:
    assert manifest.conditions_hash() == manifest_hash
    # The upgraded manifest still recognises results that name its version 1 hash.
    assert manifest.v1_conditions_hash() == v1_manifest_hash
    assert manifest.answered_by(v1_manifest_hash)
    assert manifest.answered_by(manifest_hash)
    assert not manifest.answered_by("sha256:" + "0" * 64)


def test_conditions_hash_ignores_provenance(
    manifest_data: dict[str, Any], manifest_hash: str
) -> None:
    other = _with(manifest_data, "provenance.started_at", "2027-01-01T00:00:00Z")
    other = _with(other, "provenance.git_commit", None)
    other = _with(other, "provenance.edgeforge_version", "9.9.9")
    assert BenchmarkManifest.model_validate(other).conditions_hash() == manifest_hash


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("runtime.threads", 8),
        ("runtime.threads", None),
        ("runtime.version", "2025.3.1"),
        ("model.precision", "fp16"),
        ("model.input_shapes", {"images": [1, 3, 320, 320]}),
        ("protocol.input", {"kind": "random", "seed": 1}),
        ("protocol.concurrency", 2),
        ("device.fingerprint_id", "sha256:" + "a" * 64),
        ("measured", ["latency_ms_p50"]),
    ],
)
def test_conditions_hash_changes_with_conditions(
    manifest_data: dict[str, Any], path: str, value: object, manifest_hash: str
) -> None:
    changed = BenchmarkManifest.model_validate(_with(manifest_data, path, value))
    assert changed.conditions_hash() != manifest_hash


def test_metric_order_does_not_change_hash(
    manifest_data: dict[str, Any], manifest_hash: str
) -> None:
    reordered = _with(manifest_data, "measured", list(reversed(manifest_data["measured"])))
    assert BenchmarkManifest.model_validate(reordered).conditions_hash() == manifest_hash


def test_measured_metrics_are_stored_sorted(manifest: BenchmarkManifest) -> None:
    assert list(manifest.measured) == sorted(manifest.measured)
    assert set(manifest.measured) == V1_METRICS


def test_timestamps_are_normalised_to_utc(manifest: BenchmarkManifest) -> None:
    # The fixture says 13:10 at +05:30.
    assert manifest.provenance.started_at == datetime(2026, 12, 15, 7, 40, tzinfo=UTC)
    assert manifest.provenance.started_at.utcoffset() is not None


def test_manifest_is_immutable(manifest: BenchmarkManifest) -> None:
    with pytest.raises(ValidationError):
        manifest.runtime.threads = 2  # type: ignore[misc]


@pytest.mark.parametrize(
    ("path", "value", "reason"),
    [
        ("schema_version", 3, "unknown schema version"),
        ("device.fingerprint_id", "sha256:" + "A" * 64, "upper-case digest"),
        ("device.fingerprint_id", "md5:" + "0" * 32, "wrong digest algorithm"),
        ("device.fingerprint_id", "sha256:" + "0" * 63, "short digest"),
        ("device.ram_gb", 0, "zero RAM"),
        ("device.ram_gb", "16", "number given as a string"),
        ("device.ram_gb", True, "boolean given as a number"),
        ("device.ram_gb", float("nan"), "NaN"),
        ("device.ram_gb", float("inf"), "infinity"),
        ("device.os", "", "empty string"),
        ("device.os", False, "YAML 'no' parsed as a boolean"),
        ("runtime.backend", "OpenVINO", "upper-case identifier"),
        ("runtime.backend", "open vino", "space in identifier"),
        ("runtime.threads", 0, "zero threads"),
        ("runtime.threads", 4.0, "float thread count"),
        ("runtime.version", 2025.3, "unquoted version parsed as a float"),
        ("model.precision", "int4", "unsupported precision"),
        ("model.input_shapes", {}, "no inputs"),
        ("model.input_shapes", {"images": []}, "rank-zero input"),
        ("model.input_shapes", {"images": [1, 3, 0, 640]}, "zero dimension"),
        ("model.input_shapes", {"images": [1, 3, -1, 640]}, "dynamic dimension"),
        ("model.input_shapes", {"": [1]}, "empty input name"),
        ("protocol.measured_runs", 0, "no measured runs"),
        ("protocol.repeats", 0, "no repeats"),
        ("protocol.warmup_runs", -1, "negative warm-up"),
        ("protocol.input", {"kind": "dataset"}, "dataset input without artifact"),
        ("protocol.input", {"kind": "camera"}, "unknown input kind"),
        ("measured", [], "no metrics"),
        ("measured", ["latency_ms_p50", "latency_ms_p50"], "duplicate metric"),
        ("measured", ["latency_ms_p999"], "unknown metric"),
        ("provenance.git_commit", "abc123", "short commit hash"),
        ("provenance.started_at", "2026-12-15T07:40:00", "naive timestamp"),
        ("provenance.started_at", "yesterday", "not a timestamp"),
    ],
)
def test_invalid_values_are_rejected(
    manifest_data: dict[str, Any], path: str, value: object, reason: str
) -> None:
    with pytest.raises(ValidationError):
        BenchmarkManifest.model_validate(_with(manifest_data, path, value))


@pytest.mark.parametrize(
    "path",
    ["schema_version", "device", "device.os", "model.artifact", "protocol.repeats", "measured"],
)
def test_required_fields_are_required(manifest_data: dict[str, Any], path: str) -> None:
    with pytest.raises(ValidationError):
        BenchmarkManifest.model_validate(_without(manifest_data, path))


@pytest.mark.parametrize("path", ["extra", "device.extra", "protocol.input.extra"])
def test_unknown_fields_are_rejected(manifest_data: dict[str, Any], path: str) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        BenchmarkManifest.model_validate(_with(manifest_data, path, 1))


def test_optional_fields_have_documented_defaults(manifest_data: dict[str, Any]) -> None:
    data = _without(manifest_data, "runtime.threads")
    data = _without(data, "protocol.concurrency")
    data = _without(data, "protocol.input")
    data = _without(data, "provenance.git_commit")
    data = _without(data, "device.accelerator")
    parsed = BenchmarkManifest.model_validate(data)
    assert parsed.runtime.threads is None
    assert parsed.protocol.concurrency == 1
    assert parsed.protocol.input.kind == "random"
    assert parsed.protocol.input.seed == 0
    assert parsed.provenance.git_commit is None
    assert parsed.device.accelerator is None


def test_dataset_input_is_accepted(manifest_data: dict[str, Any]) -> None:
    data = _with(
        manifest_data,
        "protocol.input",
        {"kind": "dataset", "artifact": "sha256:" + "b" * 64, "sample_count": 500},
    )
    parsed = BenchmarkManifest.model_validate(data)
    assert parsed.protocol.input.kind == "dataset"


def test_multiple_inputs_are_accepted(manifest_data: dict[str, Any]) -> None:
    data = _with(manifest_data, "model.input_shapes", {"images": [1, 3, 640, 640], "scale": [1]})
    assert len(BenchmarkManifest.model_validate(data).model.input_shapes) == 2


def test_input_kind_is_required(manifest_data: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        BenchmarkManifest.model_validate(_with(manifest_data, "protocol.input", {"seed": 3}))
