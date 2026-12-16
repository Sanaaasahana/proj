"""Decode raw detection outputs into scored boxes, then apply class-wise NMS.

Both decoders follow the upstream inference code (YOLOX ``demo_postprocess``, NanoDet
``NanoDetPlusHead.get_bboxes``); the registry contract states which one a model uses
and validates the output shape, so a mismatched decoder is caught before this runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.zoo import NanoDetPlusDecoder, YoloxDecoder

OUTPUT_DIMS: Final = 3


@dataclass(frozen=True, slots=True)
class PostprocessConfig:
    """Thresholds applied after decoding.

    The defaults are the usual COCO evaluation settings (YOLOX's ``test_conf`` 0.01,
    NMS IoU 0.65, at most 100 boxes per image, as COCO scores only the top 100).
    """

    score_threshold: float = 0.01
    iou_threshold: float = 0.65
    max_detections: int = 100
    max_candidates: int = 1000

    def __post_init__(self) -> None:
        if not 0 <= self.score_threshold < 1:
            msg = "score_threshold must be in [0, 1)"
            raise ValueError(msg)
        if not 0 < self.iou_threshold <= 1:
            msg = "iou_threshold must be in (0, 1]"
            raise ValueError(msg)
        if self.max_detections < 1 or self.max_candidates < self.max_detections:
            msg = "need 1 <= max_detections <= max_candidates"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class Boxes:
    """Detections of one image: xyxy boxes, scores and class indices."""

    xyxy: NDArray[np.float32] = field(repr=False)
    scores: NDArray[np.float32] = field(repr=False)
    classes: NDArray[np.int64] = field(repr=False)

    def __len__(self) -> int:
        return len(self.scores)


def _grid(width: int, height: int, stride: int, *, ceil: bool) -> NDArray[np.float32]:
    cols = math.ceil(width / stride) if ceil else width // stride
    rows = math.ceil(height / stride) if ceil else height // stride
    ys, xs = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    return np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)


def decode(
    output: NDArray[np.float32],
    decoder: YoloxDecoder | NanoDetPlusDecoder,
    input_width: int,
    input_height: int,
    classes: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Boxes ``[N, 4]`` (xyxy, input pixels) and class scores ``[N, classes]``."""
    if output.ndim != OUTPUT_DIMS or output.shape[0] != 1:
        msg = f"expected a [1, anchors, channels] output, got {list(output.shape)}"
        raise ValueError(msg)
    rows = output[0].astype(np.float32, copy=False)
    expected = (decoder.anchors(input_width, input_height), decoder.channels(classes))
    if rows.shape != expected:
        msg = f"{decoder.kind} output is {list(rows.shape)}, expected {list(expected)}"
        raise ValueError(msg)
    ceil = isinstance(decoder, NanoDetPlusDecoder)
    grids = np.concatenate(
        [_grid(input_width, input_height, s, ceil=ceil) for s in decoder.strides]
    )
    strides = np.concatenate(
        [
            np.full(len(_grid(input_width, input_height, s, ceil=ceil)), s, dtype=np.float32)
            for s in decoder.strides
        ]
    )[:, None]
    if isinstance(decoder, YoloxDecoder):
        centre = (rows[:, :2] + grids) * strides
        with np.errstate(over="ignore"):
            size = np.exp(rows[:, 2:4]) * strides
        boxes = np.concatenate([centre - size / 2, centre + size / 2], axis=1)
        scores = rows[:, 4:5] * rows[:, 5:]
    else:
        scores = rows[:, :classes]
        bins = decoder.reg_max + 1
        logits = rows[:, classes:].reshape(-1, 4, bins)
        logits = logits - logits.max(axis=2, keepdims=True)
        weights = np.exp(logits)
        weights /= weights.sum(axis=2, keepdims=True)
        distances = (weights * np.arange(bins, dtype=np.float32)).sum(axis=2) * strides
        points = grids * strides
        boxes = np.concatenate([points - distances[:, :2], points + distances[:, 2:]], axis=1)
    return boxes.astype(np.float32), scores.astype(np.float32)


def non_max_suppression(
    boxes: NDArray[np.float32], scores: NDArray[np.float32], iou_threshold: float
) -> NDArray[np.int64]:
    """Indices kept by greedy NMS, highest score first (boxes xyxy, one class)."""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = (boxes[:, i].astype(np.float64) for i in range(4))
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep: list[int] = []
    while order.size:
        best = int(order[0])
        keep.append(best)
        rest = order[1:]
        iw = np.clip(np.minimum(x2[best], x2[rest]) - np.maximum(x1[best], x1[rest]), 0, None)
        ih = np.clip(np.minimum(y2[best], y2[rest]) - np.maximum(y1[best], y1[rest]), 0, None)
        inter = iw * ih
        union = areas[best] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def postprocess(
    boxes: NDArray[np.float32], scores: NDArray[np.float32], config: PostprocessConfig
) -> Boxes:
    """Every (box, class) pair above the score threshold, then NMS within each class."""
    anchor, cls = np.nonzero(scores > config.score_threshold)
    candidate_scores = scores[anchor, cls]
    if candidate_scores.size > config.max_candidates:
        top = np.argsort(-candidate_scores, kind="stable")[: config.max_candidates]
        anchor, cls, candidate_scores = anchor[top], cls[top], candidate_scores[top]
    candidate_boxes = boxes[anchor]
    kept: list[NDArray[np.int64]] = []
    for value in np.unique(cls):
        members = np.nonzero(cls == value)[0]
        chosen = non_max_suppression(
            candidate_boxes[members], candidate_scores[members], config.iou_threshold
        )
        kept.append(members[chosen])
    if not kept:
        return Boxes(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))
    index = np.concatenate(kept)
    index = index[np.argsort(-candidate_scores[index], kind="stable")][: config.max_detections]
    return Boxes(
        candidate_boxes[index].astype(np.float32),
        candidate_scores[index].astype(np.float32),
        cls[index].astype(np.int64),
    )
