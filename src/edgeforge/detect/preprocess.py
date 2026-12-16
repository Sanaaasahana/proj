"""Turn a decoded image into a model input tensor, as the registry entry says.

Needs OpenCV (``edgeforge[eval]``): resizing uses ``cv2.resize`` because the upstream
projects trained and evaluated with it, and its interpolation differs from Pillow's
(Pillow smooths when shrinking).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.passport import ResizeMode
from edgeforge.contracts.zoo import ImageInput, Interpolation, LetterboxAnchor

IMAGE_DIMS: Final = 3


@dataclass(frozen=True, slots=True)
class Transform:
    """Maps model-input pixel coordinates back to the original image.

    ``original = (input - offset) / scale`` on each axis.
    """

    scale_x: float
    scale_y: float
    offset_x: float
    offset_y: float
    width: int
    height: int

    def to_original(self, boxes: NDArray[np.float32]) -> NDArray[np.float32]:
        """``[N, 4]`` xyxy boxes in input pixels to original pixels, clipped to the image."""
        out = np.empty_like(boxes)
        out[:, 0::2] = (boxes[:, 0::2] - self.offset_x) / self.scale_x
        out[:, 1::2] = (boxes[:, 1::2] - self.offset_y) / self.scale_y
        np.clip(out[:, 0::2], 0, self.width, out=out[:, 0::2])
        np.clip(out[:, 1::2], 0, self.height, out=out[:, 1::2])
        return out


def _cv2() -> ModuleType:
    try:
        import cv2  # noqa: PLC0415 - optional extra
    except ImportError as exc:
        msg = "image preprocessing needs OpenCV: install edgeforge[eval]"
        raise RuntimeError(msg) from exc
    return cv2


def prepare(
    image_bgr: NDArray[np.uint8], spec: ImageInput
) -> tuple[NDArray[np.float32], Transform]:
    """Resize, convert and normalise one ``[H, W, 3]`` BGR uint8 image."""
    if (
        image_bgr.ndim != IMAGE_DIMS
        or image_bgr.shape[2] != IMAGE_DIMS
        or image_bgr.dtype != np.uint8
    ):
        msg = (
            f"expected an [H, W, 3] uint8 BGR image, got {image_bgr.dtype} {list(image_bgr.shape)}"
        )
        raise ValueError(msg)
    height, width = image_bgr.shape[:2]
    if height == 0 or width == 0:
        msg = "image is empty"
        raise ValueError(msg)
    cv2 = _cv2()
    pre = spec.preprocessing
    out_w, out_h = pre.resize_width, pre.resize_height
    flag = cv2.INTER_LINEAR if spec.interpolation is Interpolation.BILINEAR else cv2.INTER_NEAREST

    if pre.resize_mode is ResizeMode.STRETCH:
        canvas = cv2.resize(image_bgr, (out_w, out_h), interpolation=flag)
        transform = Transform(out_w / width, out_h / height, 0.0, 0.0, width, height)
    elif pre.resize_mode is ResizeMode.LETTERBOX:
        if spec.letterbox is None:  # the contract requires it; guard against model_construct
            msg = "letterbox resizing needs letterbox settings"
            raise ValueError(msg)
        ratio = min(out_h / height, out_w / width)
        new_w, new_h = max(1, int(width * ratio)), max(1, int(height * ratio))
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=flag)
        canvas = np.full((out_h, out_w, 3), spec.letterbox.pad_value, dtype=np.uint8)
        if spec.letterbox.anchor is LetterboxAnchor.TOP_LEFT:
            left, top = 0, 0
        else:
            left, top = (out_w - new_w) // 2, (out_h - new_h) // 2
        canvas[top : top + new_h, left : left + new_w] = resized
        transform = Transform(ratio, ratio, float(left), float(top), width, height)
    else:
        msg = f"resize mode {pre.resize_mode} is not supported for detection models"
        raise ValueError(msg)

    if pre.color_order == "RGB":
        canvas = canvas[:, :, ::-1]
    elif pre.color_order == "GRAY":
        canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)[:, :, None]
    pixels = canvas.astype(np.float32) * np.float32(pre.scale)
    pixels = (pixels - np.asarray(pre.mean, dtype=np.float32)) / np.asarray(
        pre.std, dtype=np.float32
    )
    if pre.layout == "NCHW":
        pixels = pixels.transpose(2, 0, 1)
    return np.ascontiguousarray(pixels[None], dtype=np.float32), transform
