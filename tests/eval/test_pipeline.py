"""Running a model over COCO images, and freezing COCO splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pytest

from edgeforge.contracts.io import load_file
from edgeforge.contracts.research import DatasetSplits, SplitRegistry, SplitRole
from edgeforge.contracts.zoo import ModelEntry
from edgeforge.eval.coco import EvaluationError
from edgeforge.eval.coco_data import load_annotations, read_images
from edgeforge.eval.coco_run import evaluate_model
from edgeforge.eval.coco_subsets import DEFAULT_FRACTIONS, add_dataset, freeze_coco, parse_fractions
from tests.eval.helpers import fake_entry, fake_model, write_dataset


class Setup(NamedTuple):
    entry: ModelEntry
    labels: tuple[str, ...]
    model: Path
    images: Path
    annotations: Path


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    model = fake_model(tmp_path / "fake.onnx")
    entry, labels = fake_entry(model)
    images, annotations = write_dataset(tmp_path / "coco")
    return Setup(entry, labels, model, images, annotations)


def test_fake_model_scores_perfectly(setup: Setup) -> None:
    entry, labels, model, images, annotations = setup
    seen: list[tuple[int, int]] = []
    result = evaluate_model(
        entry,
        labels,
        model,
        load_annotations(annotations),
        images,
        progress=lambda d, t: seen.append((d, t)),
    )
    assert result.images == 3
    assert result.stats.ap == pytest.approx(1.0)
    assert result.stats.detections == 3  # the weak cat box is below the score threshold
    assert seen == [(1, 3), (2, 3), (3, 3)]
    report = result.to_json()
    assert report["model_id"] == "fake"
    assert report["postprocess"]["score_threshold"] == 0.01
    assert report["annotations_sha256"].startswith("sha256:")
    json.dumps(report)  # JSON-ready


def test_limit_and_split_select_images(setup: Setup) -> None:
    entry, labels, model, images, annotations = setup
    data = load_annotations(annotations)
    assert evaluate_model(entry, labels, model, data, images, limit=2).images == 2
    second = next(d for i, _, d in read_images(data.images, images) if i.id == 2)
    only = evaluate_model(
        entry, labels, model, data, images, samples={second}, split_name="x/final_test"
    )
    assert only.images == 1
    assert only.split == "x/final_test"
    with pytest.raises(EvaluationError, match="no images selected"):
        evaluate_model(entry, labels, model, data, images, samples={"sha256:" + "0" * 64})
    with pytest.raises(EvaluationError, match="limit must be at least 1"):
        evaluate_model(entry, labels, model, data, images, limit=0)


def test_image_size_must_match_annotations(setup: Setup) -> None:
    entry, labels, model, images, annotations = setup
    ok, encoded = cv2.imencode(".png", np.zeros((10, 10, 3), np.uint8))
    assert ok
    (images / "000000000001.png").write_bytes(encoded.tobytes())
    with pytest.raises(EvaluationError, match="is 10x10, but the annotations say 128x64"):
        evaluate_model(entry, labels, model, load_annotations(annotations), images)


def test_unreadable_image_is_an_error(setup: Setup) -> None:
    entry, labels, model, images, annotations = setup
    (images / "000000000001.png").write_bytes(b"not an image")
    with pytest.raises(EvaluationError, match="not a readable image"):
        evaluate_model(entry, labels, model, load_annotations(annotations), images)


def test_labels_must_exist_in_annotations(setup: Setup) -> None:
    entry, _, model, images, annotations = setup
    with pytest.raises(EvaluationError, match="labels missing from the annotation categories: cow"):
        evaluate_model(entry, ("cat", "cow"), model, load_annotations(annotations), images)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ("[]", "must hold a JSON object"),
        ("{", "not valid JSON"),
        ('{"images": [], "categories": []}', "no 'annotations' list"),
        (
            '{"images": [{"id": 1}], "categories": [], "annotations": []}',
            "missing or wrong field",
        ),
        (
            '{"images": [{"id": true, "file_name": "a", "width": 1, "height": 1}],'
            ' "categories": [], "annotations": []}',
            "image id must be an integer",
        ),
        (
            '{"images": [], "categories": [{"id": 1, "name": "a"}, {"id": 1, "name": "b"}],'
            ' "annotations": []}',
            "repeats category ids",
        ),
        (
            '{"images": [], "categories": [{"id": 1, "name": "a"}], "annotations": '
            '[{"id": 1, "image_id": 5, "category_id": 1, "bbox": [0, 0, 1, 1], "area": 1}]}',
            "unknown image 5",
        ),
        (
            '{"images": [], "categories": [], "annotations": '
            '[{"id": 1, "image_id": 5, "category_id": 1, "bbox": [0, 0, 1], "area": 1}]}',
            "invalid bbox",
        ),
    ],
)
def test_malformed_annotations(tmp_path: Path, document: str, message: str) -> None:
    path = tmp_path / "instances.json"
    path.write_text(document, encoding="utf-8")
    with pytest.raises(EvaluationError, match=message):
        load_annotations(path)


def test_image_names_cannot_escape_the_directory(tmp_path: Path) -> None:
    path = tmp_path / "instances.json"
    path.write_text(
        '{"images": [{"id": 1, "file_name": "../secret.png", "width": 1, "height": 1}],'
        ' "categories": [], "annotations": []}',
        encoding="utf-8",
    )
    data = load_annotations(path)
    with pytest.raises(EvaluationError, match="escapes the image directory"):
        list(read_images(data.images, tmp_path))
    missing = data.images[0].__class__(2, "missing.png", 1, 1)
    with pytest.raises(EvaluationError, match="cannot read image"):
        list(read_images([missing], tmp_path))


def _freeze(images: Path, annotations: Path, name: str = "toy-coco") -> DatasetSplits:
    return freeze_coco(
        load_annotations(annotations),
        images,
        name=name,
        source="synthetic",
        salt="test-salt",
        fractions={SplitRole.TUNING: 0.4, SplitRole.FINAL_TEST: 0.6},
    )


def test_freeze_creates_registry_and_refuses_to_refreeze(tmp_path: Path) -> None:
    images, annotations = write_dataset(tmp_path / "coco", count=5)
    dataset = _freeze(images, annotations)
    assert [s.role for s in dataset.splits] == [SplitRole.TUNING, SplitRole.FINAL_TEST]
    assert [len(s.samples) for s in dataset.splits] == [2, 3]
    registry_path = tmp_path / "research" / "split-registry.yaml"
    add_dataset(registry_path, dataset)
    stored = load_file(SplitRegistry, registry_path)
    assert stored.dataset("toy-coco") == dataset
    assert b"\r\n" not in registry_path.read_bytes()
    # Same images again, deterministic: identical splits.
    assert _freeze(images, annotations) == dataset
    with pytest.raises(EvaluationError, match="already frozen"):
        add_dataset(registry_path, dataset)
    # The same images under a second name would leak across datasets.
    with pytest.raises(EvaluationError, match="appear in more than one split"):
        add_dataset(registry_path, _freeze(images, annotations, name="toy-coco-copy"))
    assert load_file(SplitRegistry, registry_path) == stored  # unchanged on failure
    assert not [p for p in registry_path.parent.iterdir() if p.suffix == ".tmp"]


def test_parse_fractions() -> None:
    assert parse_fractions("calibration=0.1,tuning=0.2,final_test=0.7") == dict(DEFAULT_FRACTIONS)
    for bad in ("calibration", "validation=1", "tuning=x", "tuning=0.5,tuning=0.5"):
        with pytest.raises(ValueError, match=r"invalid fraction|given twice"):
            parse_fractions(bad)
