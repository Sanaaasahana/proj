"""The NumPy COCO evaluator must give exactly what pycocotools gives."""

from __future__ import annotations

import contextlib
import io
from dataclasses import astuple
from typing import Any

import numpy as np
import pytest
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from edgeforge.eval.coco import (
    CocoStats,
    Detection,
    EvaluationError,
    GroundTruth,
    evaluate_boxes,
)

CATEGORIES = [1, 2, 3, 5, 7]  # 7 never has ground truth; ids need not be contiguous


def _synthetic(seed: int) -> tuple[list[GroundTruth], list[Detection], list[int]]:
    rng = np.random.default_rng(seed)
    images = list(range(1, 31))
    gts: list[GroundTruth] = []
    dts: list[Detection] = []
    for image in images:
        for _ in range(int(rng.integers(0, 8))):
            category = int(rng.choice(CATEGORIES[:-1]))
            w, h = (
                float(v)
                for v in rng.choice([8, 24, 40, 80, 150, 300], 2) * rng.uniform(0.7, 1.3, 2)
            )
            x, y = (float(v) for v in rng.uniform(0, 400, 2))
            crowd = bool(rng.random() < 0.08)
            # Segmentation area differs from the box area, as in COCO.
            area = w * h * float(rng.uniform(0.4, 1.0))
            gts.append(GroundTruth(image, category, (x, y, w, h), area, crowd))
            for _ in range(int(rng.integers(0, 3))):  # zero, one or duplicate hits
                jitter = rng.normal(0, 0.15, 4) * [w, h, w, h]
                box = (
                    float(x + jitter[0]),
                    float(y + jitter[1]),
                    float(max(1.0, w + jitter[2])),
                    float(max(1.0, h + jitter[3])),
                )
                dts.append(Detection(image, category, box, float(rng.random())))
        for _ in range(int(rng.integers(0, 6))):  # false positives, any category
            w, h = (float(v) for v in rng.uniform(4, 200, 2))
            x, y = (float(v) for v in rng.uniform(0, 400, 2))
            score = float(np.round(rng.random(), 1))  # ties exercise the stable sort
            dts.append(Detection(image, int(rng.choice(CATEGORIES)), (x, y, w, h), score))
    return gts, dts, images


def _pycocotools(gts: list[GroundTruth], dts: list[Detection], images: list[int]) -> list[float]:
    coco = COCO()
    coco.dataset = {
        "images": [{"id": i, "width": 640, "height": 480} for i in images],
        "categories": [{"id": c, "name": f"c{c}"} for c in CATEGORIES],
        "annotations": [
            {
                "id": n,
                "image_id": g.image_id,
                "category_id": g.category_id,
                "bbox": list(g.bbox),
                "area": g.area,
                "iscrowd": int(g.iscrowd),
            }
            for n, g in enumerate(gts, start=1)
        ],
    }
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        results = coco.loadRes(
            [
                {
                    "image_id": d.image_id,
                    "category_id": d.category_id,
                    "bbox": list(d.bbox),
                    "score": d.score,
                }
                for d in dts
            ]
        )
        evaluator = COCOeval(coco, results, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return [float(v) for v in evaluator.stats]


def _ours_as_list(stats: CocoStats) -> list[float]:
    return [-1.0 if v is None else float(v) for v in astuple(stats)[:12]]


@pytest.mark.parametrize("seed", range(6))
def test_matches_pycocotools(seed: int) -> None:
    gts, dts, images = _synthetic(seed)
    ours = evaluate_boxes(gts, dts, images, CATEGORIES)
    assert _ours_as_list(ours) == pytest.approx(_pycocotools(gts, dts, images), abs=1e-12)
    assert ours.ground_truths == len(gts)
    assert ours.detections == len(dts)


def test_perfect_detections_score_one() -> None:
    gts = [
        GroundTruth(1, 1, (10, 10, 50, 50), 2500.0),
        GroundTruth(2, 2, (0, 0, 200, 100), 20000.0),
    ]
    dts = [Detection(g.image_id, g.category_id, g.bbox, 0.9) for g in gts]
    stats = evaluate_boxes(gts, dts, [1, 2], [1, 2])
    assert stats.ap == pytest.approx(1.0)
    assert stats.ap_small is None  # no small objects: undefined, not zero
    assert stats.ap_medium == pytest.approx(1.0)


def test_no_detections_scores_zero() -> None:
    stats = evaluate_boxes([GroundTruth(1, 1, (0, 0, 10, 10), 100.0)], [], [1], [1])
    assert stats.ap == 0.0
    assert stats.ar100 == 0.0


def test_no_ground_truth_is_undefined() -> None:
    stats = evaluate_boxes([], [Detection(1, 1, (0, 0, 10, 10), 0.5)], [1], [1])
    assert stats.ap is None


def test_detections_on_unknown_images_are_rejected() -> None:
    with pytest.raises(EvaluationError, match="image 9 is not in the evaluated image set"):
        evaluate_boxes([], [Detection(9, 1, (0, 0, 1, 1), 0.5)], [1], [1])


@pytest.mark.parametrize(
    "bbox", [(0.0, 0.0, -1.0, 5.0), (float("nan"), 0.0, 1.0, 1.0), (0.0, 0.0, float("inf"), 1.0)]
)
def test_invalid_boxes_are_rejected(bbox: Any) -> None:
    with pytest.raises(EvaluationError, match="invalid box"):
        evaluate_boxes([], [Detection(1, 1, bbox, 0.5)], [1], [1])
