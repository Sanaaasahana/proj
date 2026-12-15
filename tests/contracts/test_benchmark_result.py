from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from edgeforge.contracts import (
    BenchmarkManifest,
    BenchmarkResult,
    ResultKind,
    ResultMismatchError,
    check_result_matches_manifest,
    dump_document,
    load_document,
)
from edgeforge.contracts.io import Format


@pytest.mark.parametrize("fmt", ["json", "yaml"])
@pytest.mark.parametrize("which", ["measured_result", "predicted_result"])
def test_round_trip_gives_identical_object_and_text(
    request: pytest.FixtureRequest, which: str, fmt: Format
) -> None:
    result: BenchmarkResult = request.getfixturevalue(which)
    text = dump_document(result, fmt)
    again = load_document(BenchmarkResult, text, fmt)
    assert again == result
    assert dump_document(again, fmt) == text


def test_fixtures_answer_the_fixture_manifest(
    manifest: BenchmarkManifest,
    measured_result: BenchmarkResult,
    predicted_result: BenchmarkResult,
) -> None:
    check_result_matches_manifest(measured_result, manifest)
    check_result_matches_manifest(predicted_result, manifest)
    assert measured_result.kind is ResultKind.MEASURED
    assert predicted_result.kind is ResultKind.PREDICTED


def _set_metric(data: dict[str, Any], metric: str, value: dict[str, Any]) -> dict[str, Any]:
    changed = copy.deepcopy(data)
    changed["metrics"][metric] = value
    return changed


def test_measured_value_must_be_median_of_repeats(measured_data: dict[str, Any]) -> None:
    bad = _set_metric(measured_data, "latency_ms_p50", {"value": 18.5, "repeat_values": [18.4]})
    with pytest.raises(ValidationError, match="median"):
        BenchmarkResult.model_validate(bad)


def test_median_of_even_repeat_count(measured_data: dict[str, Any]) -> None:
    ok = _set_metric(measured_data, "latency_ms_p50", {"value": 2.5, "repeat_values": [1, 2, 3, 4]})
    assert BenchmarkResult.model_validate(ok).metrics  # no error


@pytest.mark.parametrize(
    ("metric_value", "match"),
    [
        ({"value": 18.4}, "repeat_values"),
        ({"value": 18.4, "repeat_values": []}, "empty"),
        ({"value": 18.4, "repeat_values": [18.4], "interval": [10, 20]}, "interval"),
        ({"value": -1.0, "repeat_values": [-1.0]}, "greater than or equal"),
        ({"value": 1.0, "repeat_values": [1.0, float("nan"), 1.0]}, "finite"),
    ],
)
def test_measured_metric_rules(
    measured_data: dict[str, Any], metric_value: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        BenchmarkResult.model_validate(_set_metric(measured_data, "latency_ms_p50", metric_value))


def test_measured_result_must_not_name_estimator(measured_data: dict[str, Any]) -> None:
    measured_data["estimator"] = {"name": "x", "version": "1"}
    with pytest.raises(ValidationError, match="estimator"):
        BenchmarkResult.model_validate(measured_data)


@pytest.mark.parametrize("kind", ["predicted", "simulated"])
def test_estimates_need_an_estimator_and_no_repeats(
    predicted_result: BenchmarkResult, kind: str
) -> None:
    data = predicted_result.model_dump(mode="json")
    data["kind"] = kind
    assert BenchmarkResult.model_validate(data).kind.value == kind

    no_estimator = {**data, "estimator": None}
    with pytest.raises(ValidationError, match="estimator"):
        BenchmarkResult.model_validate(no_estimator)

    with_repeats = _set_metric(data, "peak_rss_mb", {"value": 1.0, "repeat_values": [1.0]})
    with pytest.raises(ValidationError, match="repeat_values"):
        BenchmarkResult.model_validate(with_repeats)


@pytest.mark.parametrize("interval", [[20.0, 30.0], [1.0, 10.0], [30.0, 10.0]])
def test_interval_must_contain_value(
    predicted_result: BenchmarkResult, interval: list[float]
) -> None:
    data = _set_metric(
        predicted_result.model_dump(mode="json"),
        "latency_ms_p50",
        {"value": 19.0, "interval": interval},
    )
    with pytest.raises(ValidationError, match="interval"):
        BenchmarkResult.model_validate(data)


def test_result_needs_at_least_one_metric(measured_data: dict[str, Any]) -> None:
    measured_data["metrics"] = {}
    with pytest.raises(ValidationError):
        BenchmarkResult.model_validate(measured_data)


def test_unknown_kind_is_rejected(measured_data: dict[str, Any]) -> None:
    measured_data["kind"] = "estimated"
    with pytest.raises(ValidationError):
        BenchmarkResult.model_validate(measured_data)


def test_mismatch_wrong_manifest(
    manifest: BenchmarkManifest, measured_data: dict[str, Any]
) -> None:
    measured_data["manifest_hash"] = "sha256:" + "f" * 64
    with pytest.raises(ResultMismatchError, match="manifest"):
        check_result_matches_manifest(BenchmarkResult.model_validate(measured_data), manifest)


def test_mismatch_missing_metric(
    manifest: BenchmarkManifest, measured_data: dict[str, Any]
) -> None:
    del measured_data["metrics"]["load_time_ms"]
    with pytest.raises(ResultMismatchError, match="missing requested metrics: load_time_ms"):
        check_result_matches_manifest(BenchmarkResult.model_validate(measured_data), manifest)


def test_mismatch_extra_metric(manifest: BenchmarkManifest, measured_data: dict[str, Any]) -> None:
    narrow = manifest.model_copy(update={"measured": tuple(manifest.measured[:1])})
    measured_data["manifest_hash"] = narrow.conditions_hash()
    with pytest.raises(ResultMismatchError, match="did not request"):
        check_result_matches_manifest(BenchmarkResult.model_validate(measured_data), narrow)


def test_mismatch_wrong_repeat_count(
    manifest: BenchmarkManifest, measured_data: dict[str, Any]
) -> None:
    measured_data["metrics"]["load_time_ms"] = {"value": 640.0, "repeat_values": [640.0]}
    with pytest.raises(ResultMismatchError, match="1 repeat values"):
        check_result_matches_manifest(BenchmarkResult.model_validate(measured_data), manifest)
