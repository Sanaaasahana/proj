"""Run a registry detection model over COCO images and score it (ADR 0026)."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from edgeforge import __version__
from edgeforge.contracts.zoo import ModelEntry
from edgeforge.detect import PostprocessConfig, decode, postprocess, prepare
from edgeforge.eval.coco import CocoStats, Detection, EvaluationError, evaluate_boxes
from edgeforge.eval.coco_data import CocoAnnotations, read_images

Progress = Callable[[int, int], None]
"""Called with (images done, images total)."""


@dataclass(frozen=True, slots=True)
class CocoEvaluation:
    """What was evaluated, how, and the scores."""

    model_id: str
    model_sha256: str
    annotations_sha256: str
    split: str | None
    images: int
    postprocess: PostprocessConfig
    stats: CocoStats
    seconds: float
    edgeforge_version: str
    onnxruntime_version: str

    def to_json(self) -> dict[str, Any]:
        """Plain JSON-ready dict."""
        return asdict(self)


def _decode_image(data: bytes, name: str) -> np.ndarray[Any, np.dtype[np.uint8]]:
    from edgeforge.detect.preprocess import _cv2  # noqa: PLC0415

    cv2 = _cv2()
    # imdecode from bytes works for any path (cv2.imread fails on non-ASCII Windows paths).
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        msg = f"{name} is not a readable image"
        raise EvaluationError(msg)
    return np.asarray(image, dtype=np.uint8)


def evaluate_model(
    entry: ModelEntry,
    labels: tuple[str, ...],
    model_path: Path,
    annotations: CocoAnnotations,
    images_dir: Path,
    *,
    samples: Collection[str] | None = None,
    split_name: str | None = None,
    limit: int | None = None,
    threads: int = 0,
    config: PostprocessConfig | None = None,
    progress: Progress | None = None,
) -> CocoEvaluation:
    """Detect on every selected image and compute COCO box AP/AR.

    ``samples`` restricts the run to images whose file hash is in a frozen split; images
    are taken in id order, and ``limit`` keeps only the first ``limit`` of them (for a
    quick check; a limited run is not a reportable result).
    """
    try:
        import onnxruntime as ort  # noqa: PLC0415 - optional extra
    except ImportError as exc:
        msg = "evaluation needs ONNX Runtime: install edgeforge[eval]"
        raise EvaluationError(msg) from exc
    if limit is not None and limit < 1:
        msg = "limit must be at least 1"
        raise EvaluationError(msg)
    config = config or PostprocessConfig()
    category_ids = annotations.category_ids_for(labels)
    pre = entry.image_input.preprocessing
    decoder = entry.detection_output.decoder

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )

    ordered = sorted(annotations.images, key=lambda image: image.id)
    available = len(ordered) if samples is None else min(len(samples), len(ordered))
    total = available if limit is None else min(limit, available)
    detections: list[Detection] = []
    used: list[int] = []
    start = time.perf_counter()
    for image, data, digest in read_images(ordered, images_dir):
        if limit is not None and len(used) >= limit:
            break
        if samples is not None and digest not in samples:
            continue
        pixels = _decode_image(data, image.file_name)
        if pixels.shape[:2] != (image.height, image.width):
            msg = (
                f"{image.file_name} is {pixels.shape[1]}x{pixels.shape[0]}, but the annotations "
                f"say {image.width}x{image.height}"
            )
            raise EvaluationError(msg)
        tensor, transform = prepare(pixels, entry.image_input)
        (output,) = session.run([entry.detection_output.tensor], {entry.image_input.tensor: tensor})
        boxes, scores = decode(
            np.asarray(output), decoder, pre.resize_width, pre.resize_height, len(labels)
        )
        kept = postprocess(boxes, scores, config)
        xyxy = transform.to_original(kept.xyxy)
        for box, score, cls in zip(xyxy, kept.scores, kept.classes, strict=True):
            x1, y1, x2, y2 = (float(v) for v in box)
            detections.append(
                Detection(
                    image.id, category_ids[int(cls)], (x1, y1, x2 - x1, y2 - y1), float(score)
                )
            )
        used.append(image.id)
        if progress is not None:
            progress(len(used), total)
    if not used:
        msg = "no images selected: check the split and the image directory"
        raise EvaluationError(msg)
    selected = set(used)
    stats = evaluate_boxes(
        [g for g in annotations.ground_truths if g.image_id in selected],
        detections,
        used,
        [cid for cid, _ in annotations.categories],
    )
    return CocoEvaluation(
        model_id=entry.id,
        model_sha256=entry.sha256,
        annotations_sha256=annotations.sha256,
        split=split_name,
        images=len(used),
        postprocess=config,
        stats=stats,
        seconds=round(time.perf_counter() - start, 3),
        edgeforge_version=__version__,
        onnxruntime_version=metadata.version("onnxruntime"),
    )
