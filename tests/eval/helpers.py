"""A tiny fake detection model, its registry entry and a matching COCO dataset."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from edgeforge.contracts.io import validate_document
from edgeforge.contracts.zoo import ModelEntry, ModelRegistry
from edgeforge.zoo import load_registry

LABELS = ("cat", "dog")
CATEGORIES = [
    {"id": 17, "name": "cat"},
    {"id": 18, "name": "dog"},
    {"id": 90, "name": "toothbrush"},
]


def fake_output() -> np.ndarray[Any, np.dtype[np.float32]]:
    """[1, 4, 7] YOLOX output for a 64x64 input with stride 32 and two classes.

    Anchor 0 (cell 0,0) holds a 16x16 'dog' box centred at (16, 16) with score 0.9;
    anchor 3 holds a weak 'cat' box (score 0.005) that the 0.01 threshold drops.
    """
    out = np.zeros((1, 4, 7), dtype=np.float32)
    out[0, 0] = [0.5, 0.5, math.log(0.5), math.log(0.5), 0.9, 0.0, 1.0]
    out[0, 3] = [0.5, 0.5, 0.0, 0.0, 0.1, 0.05, 0.0]
    return out


def fake_model(path: Path) -> Path:
    constant = numpy_helper.from_array(fake_output(), "value")
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["output"], value=constant)],
        "fake_detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 7])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def fake_entry(model_path: Path) -> tuple[ModelEntry, tuple[str, ...]]:
    """A valid registry entry describing the fake model (64x64 letterbox, stride 32)."""
    from edgeforge.contracts.research import hash_file  # noqa: PLC0415

    data = load_registry().model_dump(mode="json")
    entry = data["models"][0]
    entry.update(
        id="fake",
        sha256=hash_file(model_path),
        size_bytes=model_path.stat().st_size,
        inputs=[{"name": "images", "dtype": "float32", "shape": [1, 3, 64, 64]}],
        outputs=[{"name": "output", "dtype": "float32", "shape": [1, 4, 7]}],
    )
    entry["image_input"]["preprocessing"].update(resize_width=64, resize_height=64)
    entry["detection_output"].update(labels="pets", decoder={"kind": "yolox", "strides": [32]})
    data["models"] = [entry]
    data["label_sets"] = [{"id": "pets", "names": list(LABELS)}]
    registry = validate_document(ModelRegistry, data)
    return registry.models[0], LABELS


def write_dataset(directory: Path, *, count: int = 3) -> tuple[Path, Path]:
    """``count`` 128x64 PNG images, each with one dog at (16, 16, 32, 32)."""
    images = directory / "images"
    images.mkdir(parents=True)
    entries, annotations = [], []
    for n in range(1, count + 1):
        pixels = np.full((64, 128, 3), n * 40 % 256, dtype=np.uint8)  # distinct bytes per image
        ok, encoded = cv2.imencode(".png", pixels)
        assert ok
        (images / f"{n:012d}.png").write_bytes(encoded.tobytes())
        entries.append({"id": n, "file_name": f"{n:012d}.png", "width": 128, "height": 64})
        annotations.append(
            {
                "id": n,
                "image_id": n,
                "category_id": 18,
                "bbox": [16, 16, 32, 32],
                "area": 1000.0,
                "iscrowd": 0,
            }
        )
    path = directory / "instances.json"
    path.write_text(
        json.dumps({"images": entries, "categories": CATEGORIES, "annotations": annotations}),
        encoding="utf-8",
    )
    return images, path
