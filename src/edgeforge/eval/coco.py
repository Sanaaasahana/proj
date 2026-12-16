"""COCO bounding-box evaluation, matching pycocotools' ``COCOeval`` exactly.

The algorithm is the one in pycocotools (``evaluateImg``, ``accumulate`` and
``summarize`` for ``iouType='bbox'``), rewritten on NumPy so EdgeForge needs no C
extension at run time and can later score single frames. Tests compare every summary
number with pycocotools on synthetic data, including crowd boxes, ignored area ranges,
duplicate detections and categories without ground truth.

What it reproduces, so differences are not mistaken for model changes:

* IoU thresholds 0.50:0.05:0.95, 101 recall points, area ranges all / small (< 32^2) /
  medium / large (> 96^2) measured on the ground truth's ``area`` field (the
  segmentation area in COCO, not the box area) and on ``w * h`` for detections;
* per image and category, detections sorted by score (stable) and cut to the top
  ``max_dets``; ground truth ignored for crowd or area out of range; greedy matching
  that prefers non-ignored ground truth, where a crowd box can absorb any number of
  detections and its IoU is intersection over the detection's area;
* unmatched detections outside the area range are ignored, not counted as false
  positives;
* a category with no non-ignored ground truth in a range is left out of the mean for
  that range (pycocotools' -1), and a summary with nothing to average is ``None``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

IOU_THRESHOLDS: Final = np.linspace(0.5, 0.95, 10)
RECALL_THRESHOLDS: Final = np.linspace(0.0, 1.0, 101)
MAX_DETS: Final = (1, 10, 100)
AREA_RANGES: Final[dict[str, tuple[float, float]]] = {
    "all": (0.0, 1e10),
    "small": (0.0, 32.0**2),
    "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, 1e10),
}
_EPS: Final = np.spacing(1)


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """One annotated object: box as ``(x, y, width, height)`` in pixels."""

    image_id: int
    category_id: int
    bbox: tuple[float, float, float, float]
    area: float
    iscrowd: bool = False


@dataclass(frozen=True, slots=True)
class Detection:
    """One predicted box ``(x, y, width, height)`` with its confidence."""

    image_id: int
    category_id: int
    bbox: tuple[float, float, float, float]
    score: float


@dataclass(frozen=True, slots=True)
class CocoStats:
    """The twelve numbers ``COCOeval.summarize()`` prints, as fractions; None if undefined."""

    ap: float | None
    ap50: float | None
    ap75: float | None
    ap_small: float | None
    ap_medium: float | None
    ap_large: float | None
    ar1: float | None
    ar10: float | None
    ar100: float | None
    ar_small: float | None
    ar_medium: float | None
    ar_large: float | None
    images: int
    categories: int
    ground_truths: int
    detections: int


class EvaluationError(ValueError):
    """The inputs cannot be evaluated (unknown images, bad boxes)."""


def _iou(
    dt: NDArray[np.float64], gt: NDArray[np.float64], crowd: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """IoU of xywh boxes, [detections, ground truths]; crowd columns use detection area."""
    dx2 = dt[:, 0] + dt[:, 2]
    dy2 = dt[:, 1] + dt[:, 3]
    gx2 = gt[:, 0] + gt[:, 2]
    gy2 = gt[:, 1] + gt[:, 3]
    iw = np.minimum(dx2[:, None], gx2[None, :]) - np.maximum(dt[:, 0][:, None], gt[:, 0][None, :])
    ih = np.minimum(dy2[:, None], gy2[None, :]) - np.maximum(dt[:, 1][:, None], gt[:, 1][None, :])
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    d_area = (dt[:, 2] * dt[:, 3])[:, None]
    g_area = (gt[:, 2] * gt[:, 3])[None, :]
    union = np.where(crowd[None, :], d_area, d_area + g_area - inter)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(union > 0, inter / union, 0.0)
    return np.asarray(result, dtype=np.float64)


@dataclass(slots=True)
class _ImageResult:
    scores: NDArray[np.float64]  # [D] sorted descending, cut to max(MAX_DETS)
    matched: NDArray[np.bool_]  # [T, D]
    det_ignored: NDArray[np.bool_]  # [T, D]
    gt_ignored_count_kept: int  # non-ignored ground truths


def _evaluate_image(
    gts: Sequence[GroundTruth],
    dts: Sequence[Detection],
    area_range: tuple[float, float],
) -> _ImageResult:
    lo, hi = area_range
    gt_ignore = np.array([g.iscrowd or g.area < lo or g.area > hi for g in gts], dtype=bool)
    gt_order = np.argsort(gt_ignore, kind="mergesort")
    gts_sorted = [gts[i] for i in gt_order]
    gt_ignore = gt_ignore[gt_order]
    crowd = np.array([g.iscrowd for g in gts_sorted], dtype=bool)

    dt_scores = np.array([-d.score for d in dts], dtype=np.float64)
    dt_order = np.argsort(dt_scores, kind="mergesort")[: MAX_DETS[-1]]
    dts_sorted = [dts[i] for i in dt_order]

    t_count, d_count, g_count = len(IOU_THRESHOLDS), len(dts_sorted), len(gts_sorted)
    matched = np.zeros((t_count, d_count), dtype=bool)
    det_ignored = np.zeros((t_count, d_count), dtype=bool)
    if d_count and g_count:
        ious = _iou(
            np.array([d.bbox for d in dts_sorted], dtype=np.float64),
            np.array([g.bbox for g in gts_sorted], dtype=np.float64),
            crowd,
        )
        for t_index, threshold in enumerate(IOU_THRESHOLDS):
            gt_taken = np.zeros(g_count, dtype=bool)
            for d_index in range(d_count):
                best_iou = min(float(threshold), 1 - 1e-10)
                best = -1
                for g_index in range(g_count):
                    if gt_taken[g_index] and not crowd[g_index]:
                        continue
                    # Ground truth is sorted non-ignored first: once a real match exists,
                    # ignored ground truth may not take it over.
                    if best > -1 and not gt_ignore[best] and gt_ignore[g_index]:
                        break
                    if ious[d_index, g_index] < best_iou:
                        continue
                    best_iou = float(ious[d_index, g_index])
                    best = g_index
                if best == -1:
                    continue
                det_ignored[t_index, d_index] = gt_ignore[best]
                matched[t_index, d_index] = True
                gt_taken[best] = True
    if d_count:
        areas = np.array([d.bbox[2] * d.bbox[3] for d in dts_sorted], dtype=np.float64)
        outside = (areas < lo) | (areas > hi)
        det_ignored |= ~matched & outside[None, :]
    return _ImageResult(
        scores=np.array([d.score for d in dts_sorted], dtype=np.float64),
        matched=matched,
        det_ignored=det_ignored,
        gt_ignored_count_kept=int(np.count_nonzero(~gt_ignore)),
    )


def _accumulate(
    results: Sequence[_ImageResult], max_det: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Precision [T, R] and recall [T] for one category/area/max_det; None if no ground truth."""
    positives = sum(r.gt_ignored_count_kept for r in results)
    if positives == 0:
        return None
    scores = np.concatenate([r.scores[:max_det] for r in results])
    order = np.argsort(-scores, kind="mergesort")
    matched = np.concatenate([r.matched[:, :max_det] for r in results], axis=1)[:, order]
    ignored = np.concatenate([r.det_ignored[:, :max_det] for r in results], axis=1)[:, order]
    tps = np.cumsum(matched & ~ignored, axis=1, dtype=np.float64)
    fps = np.cumsum(~matched & ~ignored, axis=1, dtype=np.float64)
    t_count = len(IOU_THRESHOLDS)
    precision = np.zeros((t_count, len(RECALL_THRESHOLDS)), dtype=np.float64)
    recall = np.zeros(t_count, dtype=np.float64)
    for t in range(t_count):
        tp, fp = tps[t], fps[t]
        count = len(tp)
        if count == 0:
            continue
        rc = tp / positives
        pr = tp / (fp + tp + _EPS)
        recall[t] = rc[-1]
        envelope = np.maximum.accumulate(pr[::-1])[::-1]
        indices = np.searchsorted(rc, RECALL_THRESHOLDS, side="left")
        valid = indices < count
        precision[t, valid] = envelope[indices[valid]]
    return precision, recall


def _check(items: Iterable[GroundTruth | Detection], images: set[int]) -> None:
    for item in items:
        if item.image_id not in images:
            msg = f"image {item.image_id} is not in the evaluated image set"
            raise EvaluationError(msg)
        values = (*item.bbox, item.score if isinstance(item, Detection) else item.area)
        if not all(np.isfinite(values)) or item.bbox[2] < 0 or item.bbox[3] < 0:
            msg = f"invalid box {item.bbox} on image {item.image_id}"
            raise EvaluationError(msg)


def evaluate_boxes(
    ground_truths: Sequence[GroundTruth],
    detections: Sequence[Detection],
    image_ids: Iterable[int],
    category_ids: Iterable[int],
) -> CocoStats:
    """COCO box AP/AR over ``image_ids`` and ``category_ids`` (all of them count).

    Detections of categories outside ``category_ids`` are dropped, as pycocotools does
    when ``params.catIds`` is set; detections on unknown images are an error.
    """
    images = set(image_ids)
    categories = sorted(set(category_ids))
    _check(ground_truths, images)
    _check(detections, images)
    category_set = set(categories)
    gts = [g for g in ground_truths if g.category_id in category_set]
    dts = [d for d in detections if d.category_id in category_set]

    gt_by: dict[tuple[int, int], list[GroundTruth]] = defaultdict(list)
    dt_by: dict[tuple[int, int], list[Detection]] = defaultdict(list)
    for g in gts:
        gt_by[(g.image_id, g.category_id)].append(g)
    for d in dts:
        dt_by[(d.image_id, d.category_id)].append(d)
    keys_by_category: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for key in sorted(set(gt_by) | set(dt_by)):
        keys_by_category[key[1]].append(key)

    t_count, r_count = len(IOU_THRESHOLDS), len(RECALL_THRESHOLDS)
    shape = (t_count, r_count, len(categories), len(AREA_RANGES), len(MAX_DETS))
    precision = -np.ones(shape)
    recall = -np.ones((t_count, len(categories), len(AREA_RANGES), len(MAX_DETS)))
    for k, category in enumerate(categories):
        keys = keys_by_category.get(category, [])
        for a, area_range in enumerate(AREA_RANGES.values()):
            per_image = [
                _evaluate_image(gt_by.get(key, []), dt_by.get(key, []), area_range) for key in keys
            ]
            for m, max_det in enumerate(MAX_DETS):
                accumulated = _accumulate(per_image, max_det)
                if accumulated is not None:
                    precision[:, :, k, a, m], recall[:, k, a, m] = accumulated

    def mean(values: NDArray[np.float64]) -> float | None:
        kept = values[values > -1]
        return float(np.mean(kept)) if kept.size else None

    area = {name: index for index, name in enumerate(AREA_RANGES)}
    last = len(MAX_DETS) - 1
    t50 = int(np.argmin(np.abs(IOU_THRESHOLDS - 0.5)))
    t75 = int(np.argmin(np.abs(IOU_THRESHOLDS - 0.75)))
    return CocoStats(
        ap=mean(precision[:, :, :, area["all"], last]),
        ap50=mean(precision[t50, :, :, area["all"], last]),
        ap75=mean(precision[t75, :, :, area["all"], last]),
        ap_small=mean(precision[:, :, :, area["small"], last]),
        ap_medium=mean(precision[:, :, :, area["medium"], last]),
        ap_large=mean(precision[:, :, :, area["large"], last]),
        ar1=mean(recall[:, :, area["all"], 0]),
        ar10=mean(recall[:, :, area["all"], 1]),
        ar100=mean(recall[:, :, area["all"], last]),
        ar_small=mean(recall[:, :, area["small"], last]),
        ar_medium=mean(recall[:, :, area["medium"], last]),
        ar_large=mean(recall[:, :, area["large"], last]),
        images=len(images),
        categories=len(categories),
        ground_truths=len(gts),
        detections=len(dts),
    )
