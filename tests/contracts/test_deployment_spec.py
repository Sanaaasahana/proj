from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from edgeforge.contracts import (
    Adaptation,
    ContractError,
    DeploymentSpec,
    Objective,
    OfflinePolicy,
    StreamPriority,
    Task,
    dump_document,
    load_document,
    load_file,
)
from edgeforge.contracts.io import Format

V1 = Path(__file__).resolve().parent.parent / "fixtures" / "contracts" / "v1"


@pytest.fixture
def spec() -> DeploymentSpec:
    return load_file(DeploymentSpec, V1 / "deployment-spec-detection.yaml")


@pytest.fixture
def data(spec: DeploymentSpec) -> dict[str, Any]:
    return spec.model_dump(mode="json")


def _with(data: dict[str, Any], path: str, value: object) -> dict[str, Any]:
    changed = copy.deepcopy(data)
    *parents, leaf = path.split(".")
    node = changed
    for key in parents:
        node = node[key]
    node[leaf] = value
    return changed


@pytest.mark.parametrize("name", ["deployment-spec-detection.yaml", "deployment-spec-minimal.yaml"])
@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_fixtures_round_trip(name: str, fmt: Format) -> None:
    spec = load_file(DeploymentSpec, V1 / name)
    text = dump_document(spec, fmt)
    again = load_document(DeploymentSpec, text, fmt)
    assert again == spec
    assert dump_document(again, fmt) == text


def test_detection_fixture_values(spec: DeploymentSpec) -> None:
    assert spec.task is Task.OBJECT_DETECTION
    assert spec.device == "auto"
    assert spec.workload.streams == 4
    assert spec.constraints.quality is not None
    assert spec.constraints.quality.min == 0.45
    assert [spec.stream_priority(i) for i in range(4)] == [
        StreamPriority.CRITICAL,
        StreamPriority.NORMAL,
        StreamPriority.NORMAL,
        StreamPriority.NORMAL,
    ]


def test_minimal_spec_defaults() -> None:
    spec = load_file(DeploymentSpec, V1 / "deployment-spec-minimal.yaml")
    assert spec.objective is Objective.MAXIMIZE_QUALITY
    assert spec.offline is OfflinePolicy.REQUIRED
    assert spec.permitted_adaptations == ()
    assert spec.pipeline is None
    assert spec.constraints.memory_budget_mb is None
    assert spec.constraints.quality is None
    assert spec.stream_priority(0) is StreamPriority.NORMAL


def test_default_priority_applies_to_unlisted_streams(data: dict[str, Any]) -> None:
    spec = DeploymentSpec.model_validate(
        _with(data, "priority", {"default": "critical", "stream_3": "normal"})
    )
    assert [spec.stream_priority(i) for i in range(4)] == [
        StreamPriority.CRITICAL,
        StreamPriority.CRITICAL,
        StreamPriority.CRITICAL,
        StreamPriority.NORMAL,
    ]


@pytest.mark.parametrize("index", [-1, 4])
def test_stream_priority_index_out_of_range(spec: DeploymentSpec, index: int) -> None:
    with pytest.raises(IndexError):
        spec.stream_priority(index)


def test_adaptations_are_stored_sorted(data: dict[str, Any]) -> None:
    spec = DeploymentSpec.model_validate(
        _with(data, "permitted_adaptations", ["switch_variant", "reduce_detection_rate"])
    )
    assert spec.permitted_adaptations == (
        Adaptation.REDUCE_DETECTION_RATE,
        Adaptation.SWITCH_VARIANT,
    )


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("task", "speech_recognition", "task"),
        ("device", "laptop", "device"),
        ("device", "sha256:" + "A" * 64, "device"),
        ("workload.streams", 0, "streams"),
        ("workload.streams", 1025, "streams"),
        ("workload.min_fps_per_stream", 0, "min_fps_per_stream"),
        ("workload.min_fps_per_stream", "10", "min_fps_per_stream"),
        ("workload.input", {"width": 0, "height": 720}, "width"),
        ("constraints.memory_budget_mb", -1, "memory_budget_mb"),
        ("constraints.latency_p95_ms", float("inf"), "latency_p95_ms"),
        ("constraints.quality", {"metric": "coco_map50", "min": 45}, "min"),
        ("constraints.quality", {"metric": "coco_map50", "min": True}, "min"),
        ("constraints.quality", {"metric": "top1_accuracy", "min": 0.5}, "does not apply"),
        ("constraints.quality", {"metric": "bleu", "min": 0.5}, "metric"),
        ("objective", "maximize_fun", "objective"),
        ("offline", True, "offline"),
        ("priority", {"stream_4": "critical"}, "has 4 stream"),
        ("priority", {"stream_01": "critical"}, "stream_<index>"),
        ("priority", {"camera_1": "critical"}, "stream_<index>"),
        ("priority", {"stream_0": "urgent"}, "priority"),
        ("permitted_adaptations", ["switch_variant", "switch_variant"], "repeat"),
        ("permitted_adaptations", ["teleport"], "permitted_adaptations"),
        ("pipeline", "/etc/pipeline.yaml", "relative"),
        ("pipeline", "C:/pipelines/p.yaml", "relative"),
        ("pipeline", "pipelines\\p.yaml", "separators"),
        ("pipeline", "../secrets/p.yaml", "segments"),
        ("pipeline", "pipelines/./p.yaml", "segments"),
        ("pipeline", "pipelines//p.yaml", "segments"),
        ("pipeline", "pipelines/p.json", ".yaml"),
        ("pipeline", "", "pipeline"),
        ("unknown_field", 1, "Extra inputs"),
        ("constraints.max_temperature_c", 70, "Extra inputs"),
    ],
)
def test_invalid_specs_are_rejected(
    data: dict[str, Any], path: str, value: object, match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        DeploymentSpec.model_validate(_with(data, path, value))


def test_reduce_detection_rate_needs_detection() -> None:
    spec = load_file(DeploymentSpec, V1 / "deployment-spec-minimal.yaml")
    data = spec.model_dump(mode="json")
    data["permitted_adaptations"] = ["reduce_detection_rate"]
    with pytest.raises(ValidationError, match="only applies to object_detection"):
        DeploymentSpec.model_validate(data)


def test_shedding_needs_a_normal_stream(data: dict[str, Any]) -> None:
    all_critical = _with(data, "priority", {"default": "critical"})
    with pytest.raises(ValidationError, match="every stream is critical"):
        DeploymentSpec.model_validate(all_critical)
    without_shedding = _with(all_critical, "permitted_adaptations", ["switch_variant"])
    assert DeploymentSpec.model_validate(without_shedding)


def test_yaml_typos_are_errors_not_silent_defaults() -> None:
    text = (V1 / "deployment-spec-minimal.yaml").read_text(encoding="utf-8")
    with pytest.raises(ContractError, match="objectve"):
        load_document(DeploymentSpec, text + "objectve: minimize_latency\n", "yaml")


def test_duplicate_yaml_key_is_an_error() -> None:
    text = (V1 / "deployment-spec-minimal.yaml").read_text(encoding="utf-8")
    with pytest.raises(ContractError, match="duplicate key 'task'"):
        load_document(DeploymentSpec, text + "task: object_detection\n", "yaml")


def test_yaml_boolean_offline_is_rejected() -> None:
    """YAML 1.1 reads an unquoted ``offline: yes`` as true; that must not pass."""
    text = (V1 / "deployment-spec-minimal.yaml").read_text(encoding="utf-8")
    with pytest.raises(ContractError, match="offline"):
        load_document(DeploymentSpec, text + "offline: yes\n", "yaml")
