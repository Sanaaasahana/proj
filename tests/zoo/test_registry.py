"""The curated model registry and its self-checks (ADR 0025)."""

from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from edgeforge.contracts import dump_document, load_document
from edgeforge.contracts.io import ContractError, Format, parse_document
from edgeforge.contracts.zoo import ModelRegistry, NanoDetPlusDecoder, YoloxDecoder
from edgeforge.zoo import load_registry

SCHEMA = Path(__file__).resolve().parents[2] / "schemas" / "model-registry.v1.schema.json"
EXPECTED_IDS = ["yolox-nano", "yolox-tiny", "yolox-s", "nanodet-plus-m-320", "nanodet-plus-m-416"]
COCO_CLASSES = 80


@pytest.fixture
def data() -> dict[str, Any]:
    return copy.deepcopy(load_registry().model_dump(mode="json"))


def _load(data: dict[str, Any]) -> ModelRegistry:
    return load_document(ModelRegistry, json.dumps(data), "json")


def test_ships_the_five_planned_models() -> None:
    registry = load_registry()
    assert [m.id for m in registry.models] == EXPECTED_IDS
    assert len(registry.labels("coco80")) == COCO_CLASSES


def test_every_model_is_permissive_and_pinned_to_a_github_release() -> None:
    for model in load_registry().models:
        assert model.licence.spdx_id == "Apache-2.0"
        assert model.licence.redistribution_allowed
        assert model.licence.conditions, "redistribution conditions must be recorded"
        url = str(model.download_url)
        assert url.startswith("https://github.com/"), url
        assert "/releases/download/" in url
        assert "ultralytics" not in url.lower(), "Ultralytics models are AGPL-3.0"


def test_registry_file_validates_against_committed_schema() -> None:
    text = (resources.files("edgeforge.zoo") / "registry.yaml").read_bytes()
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(parse_document(text, "yaml"))


@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_round_trip(fmt: Format) -> None:
    registry = load_registry()
    text = dump_document(registry, fmt)
    assert load_document(ModelRegistry, text, fmt) == registry


def test_decoder_geometry() -> None:
    yolox = YoloxDecoder(kind="yolox", strides=(8, 16, 32))
    assert yolox.anchors(640, 640) == 80 * 80 + 40 * 40 + 20 * 20
    assert yolox.anchors(416, 416) == 52 * 52 + 26 * 26 + 13 * 13
    assert yolox.channels(80) == 85
    nanodet = NanoDetPlusDecoder(kind="nanodet_plus", strides=(8, 16, 32, 64), reg_max=7)
    # NanoDet rounds grids up: 416 / 64 = 6.5 gives 7 cells.
    assert nanodet.anchors(416, 416) == 52 * 52 + 26 * 26 + 13 * 13 + 7 * 7
    assert nanodet.channels(80) == 80 + 32


def test_output_shape_must_match_decoder(data: dict[str, Any]) -> None:
    data["models"][0]["detection_output"]["decoder"]["strides"] = [8, 16]
    with pytest.raises(ContractError, match=r"yolox-nano: output output is declared as"):
        _load(data)


def test_output_shape_must_match_label_count(data: dict[str, Any]) -> None:
    data["label_sets"].append({"id": "two", "names": ["a", "b"]})
    data["models"][3]["detection_output"]["labels"] = "two"
    with pytest.raises(ContractError, match=r"with 2 classes produces \[1, 2125, 34\]"):
        _load(data)


def test_image_input_must_match_preprocessing(data: dict[str, Any]) -> None:
    data["models"][0]["image_input"]["preprocessing"]["resize_width"] = 320
    with pytest.raises(ContractError, match=r"preprocessing produces \[1, 3, 416, 320\]"):
        _load(data)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m["image_input"].pop("letterbox"), "letterbox resizing needs"),
        (
            lambda m: m["image_input"]["preprocessing"].update(resize_mode="stretch"),
            "letterbox settings given but resize_mode",
        ),
        (lambda m: m["image_input"].update(tensor="pixels"), "is not one of the inputs"),
        (lambda m: m["detection_output"].update(tensor="boxes"), "is not an output"),
        (lambda m: m.update(task="image_classification"), "only object_detection"),
        (
            lambda m: m.update(download_url="http://github.com/x/y/releases/download/1/m.onnx"),
            "download_url must use https",
        ),
        (lambda m: m["detection_output"].update(labels="voc"), "unknown label set 'voc'"),
        (
            lambda m: m["licence"].update(spdx_id="NOASSERTION"),
            "unknown licence .NOASSERTION. cannot be redistributed",
        ),
        (lambda m: m["outputs"][0].update(dtype="float16"), "must be float32"),
        (lambda m: m["outputs"][0].update(name="images"), "names must be unique"),
    ],
)
def test_invalid_entries_are_rejected(data: dict[str, Any], change: Any, message: str) -> None:
    change(data["models"][0])
    with pytest.raises(ContractError, match=message):
        _load(data)


def test_ids_and_hashes_must_be_unique(data: dict[str, Any]) -> None:
    duplicate = copy.deepcopy(data)
    duplicate["models"][1]["id"] = "yolox-nano"
    with pytest.raises(ContractError, match="model ids must be unique"):
        _load(duplicate)
    data["models"][1]["sha256"] = data["models"][0]["sha256"]
    with pytest.raises(ContractError, match="model hashes must be unique"):
        _load(data)


def test_label_names_must_be_unique(data: dict[str, Any]) -> None:
    data["label_sets"][0]["names"][1] = "person"
    with pytest.raises(ContractError, match="label names repeat: person"):
        _load(data)


def test_lookups() -> None:
    registry = load_registry()
    assert registry.model("yolox-s") is not None
    assert registry.model("missing") is None
    with pytest.raises(KeyError):
        registry.labels("missing")
