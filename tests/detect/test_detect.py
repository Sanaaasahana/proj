"""Preprocessing, output decoding and NMS for registry detection models."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from edgeforge.contracts.zoo import ImageInput, NanoDetPlusDecoder, YoloxDecoder
from edgeforge.detect import PostprocessConfig, decode, non_max_suppression, postprocess, prepare
from edgeforge.zoo import load_registry


def _input(model_id: str, **pre: Any) -> ImageInput:
    entry = load_registry().model(model_id)
    assert entry is not None
    data = entry.image_input.model_dump(mode="json")
    data["preprocessing"].update(pre)
    if data["preprocessing"]["resize_mode"] != "letterbox":
        data["letterbox"] = None
    return ImageInput.model_validate(data)


def _image(height: int, width: int) -> np.ndarray[Any, np.dtype[np.uint8]]:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 0] = 10  # B
    image[..., 1] = 20  # G
    image[..., 2] = 30  # R
    return image


def test_yolox_letterbox_top_left_keeps_raw_bgr_pixels() -> None:
    tensor, transform = prepare(_image(200, 400), _input("yolox-nano"))
    assert tensor.shape == (1, 3, 416, 416)
    assert tensor.dtype == np.float32
    # 400x200 scaled by 416/400 = 1.04 -> 416x208, placed top-left, rest padded with 114.
    assert tensor[0, :, 0, 0].tolist() == [10.0, 20.0, 30.0]
    assert tensor[0, :, 207, 415].tolist() == [10.0, 20.0, 30.0]
    assert tensor[0, :, 208, 0].tolist() == [114.0, 114.0, 114.0]
    assert transform.scale_x == pytest.approx(1.04)
    assert (transform.offset_x, transform.offset_y) == (0.0, 0.0)
    back = transform.to_original(np.array([[0, 0, 416, 208]], dtype=np.float32))
    assert back.tolist() == [[0.0, 0.0, 400.0, 200.0]]


def test_letterbox_centre_offsets_and_clipping() -> None:
    spec = ImageInput.model_validate(
        {
            **_input("yolox-nano").model_dump(mode="json"),
            "letterbox": {"pad_value": 0, "anchor": "center"},
        }
    )
    tensor, transform = prepare(_image(100, 200), spec)
    assert transform.offset_y == pytest.approx((416 - 208) // 2)
    assert tensor[0, :, 0, 0].tolist() == [0.0, 0.0, 0.0]
    clipped = transform.to_original(np.array([[-50, -50, 1000, 1000]], dtype=np.float32))
    assert clipped.tolist() == [[0.0, 0.0, 200.0, 100.0]]


def test_nanodet_stretch_and_normalisation() -> None:
    tensor, transform = prepare(_image(100, 200), _input("nanodet-plus-m-320"))
    assert tensor.shape == (1, 3, 320, 320)
    expected = [(10 - 103.53) / 57.375, (20 - 116.28) / 57.12, (30 - 123.675) / 58.395]
    assert tensor[0, :, 5, 5] == pytest.approx(expected, rel=1e-5)
    assert (transform.scale_x, transform.scale_y) == (1.6, 3.2)


def test_rgb_gray_and_nhwc() -> None:
    rgb, _ = prepare(
        _image(32, 32),
        _input("nanodet-plus-m-320", color_order="RGB", mean=[0.0] * 3, std=[1.0] * 3),
    )
    assert rgb[0, :, 0, 0].tolist() == [30.0, 20.0, 10.0]
    gray_spec = _input(
        "nanodet-plus-m-320", color_order="GRAY", mean=[0.0], std=[1.0], layout="NHWC"
    )
    gray, _ = prepare(_image(32, 32), gray_spec)
    assert gray.shape == (1, 320, 320, 1)
    assert gray[0, 0, 0, 0] == pytest.approx(0.114 * 10 + 0.587 * 20 + 0.299 * 30, abs=1)


@pytest.mark.parametrize(
    "image",
    [np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3), np.float32), np.zeros((0, 4, 3), np.uint8)],
)
def test_bad_images_are_rejected(image: Any) -> None:
    with pytest.raises(ValueError, match=r"expected an \[H, W, 3\]|image is empty"):
        prepare(image, _input("yolox-nano"))


def test_center_crop_is_refused() -> None:
    with pytest.raises(ValueError, match="not supported"):
        prepare(_image(8, 8), _input("nanodet-plus-m-320", resize_mode="center_crop"))


def test_yolox_decode_known_cell() -> None:
    decoder = YoloxDecoder(kind="yolox", strides=(8, 16))
    out = np.zeros((1, 2 * 2 + 1, 5 + 2), dtype=np.float32)  # 16x16 input: 2x2 + 1x1 cells
    out[0, 3] = [0.5, 0.25, math.log(2.0), 0.0, 0.5, 0.2, 0.8]  # cell (1, 1) at stride 8
    out[0, 4] = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]  # the stride-16 cell
    boxes, scores = decode(out, decoder, 16, 16, 2)
    # centre ((1 + 0.5) * 8, (1 + 0.25) * 8) = (12, 10); size (16, 8)
    assert boxes[3].tolist() == pytest.approx([4.0, 6.0, 20.0, 14.0])
    assert scores[3].tolist() == pytest.approx([0.1, 0.4])
    assert boxes[4].tolist() == pytest.approx([-8.0, -8.0, 8.0, 8.0])


def test_nanodet_decode_known_point() -> None:
    decoder = NanoDetPlusDecoder(kind="nanodet_plus", strides=(8,), reg_max=3)
    out = np.full((1, 4, 1 + 16), -50.0, dtype=np.float32)  # 12x12 input: ceil -> 2x2 points
    out[0, :, 0] = 0.0
    out[0, 3, 0] = 0.7
    logits = np.full((4, 4), -50.0, dtype=np.float32)
    for side, bin_index in enumerate([1, 2, 0, 3]):
        logits[side, bin_index] = 50.0
    out[0, 3, 1:] = logits.ravel()
    boxes, scores = decode(out, decoder, 12, 12, 1)
    # point (8, 8); distances (1, 2, 0, 3) * 8
    assert boxes[3].tolist() == pytest.approx([0.0, -8.0, 8.0, 32.0], abs=1e-4)
    assert scores[3, 0] == pytest.approx(0.7)


def test_decode_rejects_wrong_shapes() -> None:
    decoder = YoloxDecoder(kind="yolox", strides=(8,))
    with pytest.raises(ValueError, match=r"expected a \[1, anchors, channels\]"):
        decode(np.zeros((4, 7), np.float32), decoder, 16, 16, 2)
    with pytest.raises(ValueError, match="expected"):
        decode(np.zeros((1, 3, 7), np.float32), decoder, 16, 16, 2)


def test_nms_keeps_best_of_overlapping_boxes() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [0, 0, 0, 0]], np.float32)
    scores = np.array([0.8, 0.9, 0.5, 0.4], np.float32)
    assert non_max_suppression(boxes, scores, 0.5).tolist() == [1, 2, 3]


def test_postprocess_is_classwise_and_capped() -> None:
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
    scores = np.array([[0.9, 0.8], [0.7, 0.0], [0.005, 0.3]], np.float32)
    kept = postprocess(boxes, scores, PostprocessConfig())
    # Same box, two classes: both kept; the duplicate class-0 box is suppressed.
    pairs = sorted(zip(kept.classes.tolist(), kept.scores.tolist(), strict=True))
    assert [c for c, _ in pairs] == [0, 1, 1]
    assert [s for _, s in pairs] == pytest.approx([0.9, 0.3, 0.8])
    assert kept.scores.tolist() == sorted(kept.scores.tolist(), reverse=True)
    capped = postprocess(boxes, scores, PostprocessConfig(max_detections=1, max_candidates=1))
    assert len(capped) == 1
    empty = postprocess(boxes, np.zeros_like(scores), PostprocessConfig())
    assert len(empty) == 0
    assert empty.xyxy.shape == (0, 4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"score_threshold": 1.0},
        {"iou_threshold": 0.0},
        {"max_detections": 0},
        {"max_detections": 10, "max_candidates": 5},
    ],
)
def test_postprocess_config_validation(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"must be|need"):
        PostprocessConfig(**kwargs)
