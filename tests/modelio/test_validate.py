"""Checking a custom model against its I/O contract, end to end."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from edgeforge.backends import get_backend
from edgeforge.backends.base import TensorInfo
from edgeforge.contracts.io import ContractError, load_file, validate_document
from edgeforge.contracts.model_io import GoldenSample, ModelIOContract
from edgeforge.contracts.passport import TensorSpec
from edgeforge.contracts.research import hash_file
from edgeforge.modelio import Status, compare_io, match_detections, validate_custom_model
from edgeforge.modelio.validate import _Detection
from tests.eval.helpers import fake_model

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "contracts" / "v1"
FIXTURE = FIXTURE / "model-io-contract.yaml"


def _base() -> dict[str, Any]:
    return load_file(ModelIOContract, FIXTURE).model_dump(mode="json")


def _setup(tmp_path: Path, **sample: Any) -> tuple[ModelIOContract, Path, Path]:
    """The fake detector, a 128x64 sample image, and a contract naming both.

    Letterboxed to 64x64 at scale 0.5, the fake model's dog box (8..24 in input pixels,
    score 0.9) is 16..48 in the original image.
    """
    model = fake_model(tmp_path / "model.onnx")
    samples = tmp_path / "samples"
    samples.mkdir()
    ok, encoded = cv2.imencode(".png", np.full((64, 128, 3), 90, dtype=np.uint8))
    assert ok
    (samples / "dog.png").write_bytes(encoded.tobytes())
    data = _base()
    data["golden_samples"][0].update(image="dog.png", sha256=hash_file(samples / "dog.png"))
    data["golden_samples"][0].update(sample)
    return validate_document(ModelIOContract, data), model, samples


def _stages(report: Any) -> list[tuple[str, Status]]:
    return [(f.stage, f.status) for f in report.findings]


@pytest.mark.parametrize("backend", ["onnxruntime", "openvino"])
def test_matching_model_passes(tmp_path: Path, backend: str) -> None:
    contract, model, samples = _setup(tmp_path)
    report = validate_custom_model(contract, model, samples, backend=get_backend(backend))
    assert report.passed, report.lines()
    assert _stages(report) == [
        ("inspection", Status.PASSED),
        ("inputs", Status.PASSED),
        ("outputs", Status.PASSED),
        ("golden dog.png", Status.PASSED),
    ]
    assert report.to_json()["passed"] is True


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"expected": [{"label": "cat", "box": [16, 16, 48, 48], "score": 0.9}]}, "expected cat"),
        ({"expected": [{"label": "dog", "box": [16, 16, 48, 48], "score": 0.7}]}, "dog 0.700"),
        ({"expected": [{"label": "dog", "box": [10, 10, 40, 40], "score": 0.9}]}, "IoU 0.4"),
        ({"expected": []}, "unexpected dog 0.900"),
    ],
)
def test_wrong_expectations_fail(tmp_path: Path, change: dict[str, Any], message: str) -> None:
    contract, model, samples = _setup(tmp_path, **change)
    report = validate_custom_model(contract, model, samples)
    assert not report.passed
    golden = report.findings[-1]
    assert golden.status is Status.FAILED
    assert message in golden.detail


def test_wrong_preprocessing_is_caught(tmp_path: Path) -> None:
    """Stretch instead of letterbox maps the box to the wrong place in the image."""
    contract, model, samples = _setup(tmp_path)
    data = contract.model_dump(mode="json")
    data["image_input"]["preprocessing"]["resize_mode"] = "stretch"
    data["image_input"]["letterbox"] = None
    report = validate_custom_model(validate_document(ModelIOContract, data), model, samples)
    assert report.findings[-1].status is Status.FAILED
    assert "was not reproduced" in report.findings[-1].detail


def test_changed_image_fails(tmp_path: Path) -> None:
    contract, model, samples = _setup(tmp_path)
    (samples / "dog.png").write_bytes(b"different")
    report = validate_custom_model(contract, model, samples)
    assert "has hash sha256:" in report.findings[-1].detail


def test_missing_image_fails(tmp_path: Path) -> None:
    contract, model, samples = _setup(tmp_path)
    (samples / "dog.png").unlink()
    report = validate_custom_model(contract, model, samples)
    assert "is not in" in report.findings[-1].detail


def test_unreadable_image_fails(tmp_path: Path) -> None:
    contract, model, samples = _setup(tmp_path)
    (samples / "dog.png").write_bytes(b"not an image")
    data = contract.model_dump(mode="json")
    data["golden_samples"][0]["sha256"] = hash_file(samples / "dog.png")
    report = validate_custom_model(validate_document(ModelIOContract, data), model, samples)
    assert "not a readable image" in report.findings[-1].detail


def test_io_mismatch_skips_golden_samples(tmp_path: Path) -> None:
    contract, model, samples = _setup(tmp_path)
    data = contract.model_dump(mode="json")
    data["inputs"][0]["name"] = "image"
    data["image_input"]["tensor"] = "image"
    report = validate_custom_model(validate_document(ModelIOContract, data), model, samples)
    assert _stages(report) == [
        ("inspection", Status.PASSED),
        ("inputs", Status.FAILED),
        ("outputs", Status.PASSED),
        ("golden dog.png", Status.SKIPPED),
    ]
    assert "input image is not in the file" in report.findings[1].detail


def test_failed_inspection_skips_everything(tmp_path: Path) -> None:
    contract, _, samples = _setup(tmp_path)
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"\xff\xff\xff")
    report = validate_custom_model(contract, corrupt, samples)
    assert [s for _, s in _stages(report)] == [Status.FAILED] + [Status.SKIPPED] * 3


def test_compare_io_rules() -> None:
    declared = [TensorSpec(name="x", dtype="float32", shape=(1, 3, "h"))]  # type: ignore[arg-type]
    assert compare_io("input", declared, [TensorInfo("x", "float32", (None, 3, "H"))]) == []
    problems = compare_io(
        "input",
        declared,
        [TensorInfo("x", "float16", (2, 3, 5)), TensorInfo("extra", "float32", (1,))],
    )
    assert problems == [
        "inputs in the file but not the contract: extra",
        "input x is float16, contract says float32",
        "input x axis 0 is 2, contract says 1",
        "input x axis 2 is fixed at 5 in the file, contract says dynamic (h)",
    ]
    assert compare_io("input", declared, [TensorInfo("x", "float32", (1, 3))]) == [
        "input x has rank 2, contract says 3"
    ]


def test_borderline_detections_are_ignored() -> None:
    sample = GoldenSample.model_validate(
        {"image": "a.png", "sha256": "sha256:" + "0" * 64, "expected": [], "min_score": 0.3}
    )
    near = [_Detection("dog", (0, 0, 10, 10), 0.34)]
    assert match_detections(sample, near) == []
    assert match_detections(sample, [_Detection("dog", (0, 0, 10, 10), 0.36)]) != []


def test_one_detection_cannot_match_two_expected() -> None:
    sample = GoldenSample.model_validate(
        {
            "image": "a.png",
            "sha256": "sha256:" + "0" * 64,
            "expected": [
                {"label": "dog", "box": [0, 0, 10, 10], "score": 0.9},
                {"label": "dog", "box": [0, 0, 10, 10], "score": 0.88},
            ],
        }
    )
    problems = match_detections(sample, [_Detection("dog", (0, 0, 10, 10), 0.9)])
    assert len(problems) == 1
    assert "dog 0.880" in problems[0]


# --------------------------------------------------------------- contract checks


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("task",), "image_classification", "only object_detection"),
        (("image_input", "tensor"), "other", "must be the only input"),
        (("detection_output", "tensor"), "nope", "is not an output"),
        (("detection_output", "labels"), ["cat", "cat"], "label names repeat"),
        (("detection_output", "labels"), ["cat", "dog", "cow"], "produces \\[1, 4, 8\\]"),
        (("outputs", 0, "shape"), [1, 5, 7], "produces \\[1, 4, 7\\]"),
        (("golden_samples",), [], "at least 1"),
        (("golden_samples", 0, "image"), "../dog.png", "goes up a folder"),
        (("golden_samples", 0, "image"), "/srv/dog.png", "is absolute"),
        (("golden_samples", 0, "expected", 0, "label"), "cow", "unknown labels: cow"),
        (("golden_samples", 0, "expected", 0, "score"), 0.2, "at least min_score"),
        (("golden_samples", 0, "expected", 0, "box"), [48, 16, 16, 48], "x2 > x1"),
        (("golden_samples", 0, "min_score"), 0.0, "between 0 and 1"),
        (("golden_samples", 0, "min_iou"), 0.0, "\\(0, 1\\]"),
    ],
)
def test_inconsistent_contracts_are_refused(
    path: tuple[Any, ...], value: Any, message: str
) -> None:
    data = copy.deepcopy(_base())
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ContractError, match=message):
        validate_document(ModelIOContract, data)


def test_repeated_sample_images_are_refused() -> None:
    data = _base()
    data["golden_samples"].append(copy.deepcopy(data["golden_samples"][0]))
    with pytest.raises(ContractError, match="golden sample images repeat"):
        validate_document(ModelIOContract, data)
