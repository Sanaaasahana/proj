"""Read COCO instance annotations and the image files they name."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from edgeforge.eval.coco import EvaluationError, GroundTruth


@dataclass(frozen=True, slots=True)
class CocoImage:
    """One image entry of the annotation file."""

    id: int
    file_name: str
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class CocoAnnotations:
    """Images, categories and box ground truth from an ``instances_*.json`` file."""

    images: tuple[CocoImage, ...]
    categories: tuple[tuple[int, str], ...]
    ground_truths: tuple[GroundTruth, ...]
    sha256: str

    def category_ids_for(self, labels: Sequence[str]) -> list[int]:
        """Category id of each model label, matched by name; error if any is missing."""
        by_name = {name: cid for cid, name in self.categories}
        missing = [label for label in labels if label not in by_name]
        if missing:
            msg = f"labels missing from the annotation categories: {', '.join(missing)}"
            raise EvaluationError(msg)
        return [by_name[label] for label in labels]


def _int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"{what} must be an integer, not {value!r}"
        raise EvaluationError(msg)
    return value


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"{what} must be a number, not {value!r}"
        raise EvaluationError(msg)
    return float(value)


def _list(data: Mapping[str, Any], key: str) -> list[Any]:
    value = data.get(key)
    if not isinstance(value, list):
        msg = f"annotation file has no '{key}' list"
        raise EvaluationError(msg)
    return value


def load_annotations(path: Path) -> CocoAnnotations:
    """Parse and check a COCO instances file (bounding boxes only are used)."""
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except ValueError as exc:
        msg = f"{path.name} is not valid JSON: {exc}"
        raise EvaluationError(msg) from exc
    if not isinstance(data, dict):
        msg = f"{path.name} must hold a JSON object"
        raise EvaluationError(msg)
    try:
        images = tuple(
            CocoImage(
                _int(i["id"], "image id"),
                str(i["file_name"]),
                _int(i["width"], "image width"),
                _int(i["height"], "image height"),
            )
            for i in _list(data, "images")
        )
        categories = tuple(
            (_int(c["id"], "category id"), str(c["name"])) for c in _list(data, "categories")
        )
        ground_truths = []
        for a in _list(data, "annotations"):
            bbox = a["bbox"]
            if not isinstance(bbox, list) or len(bbox) != 4:  # noqa: PLR2004
                msg = f"annotation {a.get('id')} has an invalid bbox {bbox!r}"
                raise EvaluationError(msg)
            x, y, w, h = (_number(v, "bbox value") for v in bbox)
            ground_truths.append(
                GroundTruth(
                    _int(a["image_id"], "annotation image_id"),
                    _int(a["category_id"], "annotation category_id"),
                    (x, y, w, h),
                    _number(a["area"], "annotation area"),
                    bool(a.get("iscrowd", 0)),
                )
            )
    except (KeyError, TypeError) as exc:
        msg = f"{path.name} is not a COCO instances file: missing or wrong field {exc}"
        raise EvaluationError(msg) from exc
    for what, ids in (("image", [i.id for i in images]), ("category", [c for c, _ in categories])):
        if len(set(ids)) != len(ids):
            msg = f"{path.name} repeats {what} ids"
            raise EvaluationError(msg)
    known_images = {i.id for i in images}
    known_categories = {c for c, _ in categories}
    for g in ground_truths:
        if g.image_id not in known_images or g.category_id not in known_categories:
            msg = f"annotation refers to unknown image {g.image_id} or category {g.category_id}"
            raise EvaluationError(msg)
    return CocoAnnotations(
        images, categories, tuple(ground_truths), "sha256:" + hashlib.sha256(raw).hexdigest()
    )


def read_images(
    images: Sequence[CocoImage], directory: Path
) -> Iterator[tuple[CocoImage, bytes, str]]:
    """Yield each image's entry, file bytes and ``sha256:`` digest, in the given order."""
    for image in images:
        name = Path(image.file_name)
        if name.is_absolute() or ".." in name.parts:
            msg = f"image file name {image.file_name!r} escapes the image directory"
            raise EvaluationError(msg)
        path = directory / name
        try:
            data = path.read_bytes()
        except OSError as exc:
            msg = f"cannot read image {path}: {exc}"
            raise EvaluationError(msg) from exc
        yield image, data, "sha256:" + hashlib.sha256(data).hexdigest()
