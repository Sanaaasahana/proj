"""Build and load calibration sets for post-training quantization (ADR 0033).

Building streams: each image is decoded, preprocessed and written straight into a
memory-mapped ``.npy`` file, so memory stays at one image whatever the set's size.
Loading checks the data's hash and that the preprocessing matches the model, then
serves samples from the memory map.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts._base import canonical_json, sha256_digest
from edgeforge.contracts.calibration import (
    DATA_FILE,
    CalibrationSet,
    preprocessing_digest,
)
from edgeforge.contracts.io import ContractError, dump_document, load_file
from edgeforge.contracts.research import DatasetSplit, SplitRole, hash_file
from edgeforge.contracts.zoo import ImageInput

MANIFEST_FILE: Final = "calibration.yaml"
IMAGE_SUFFIXES: Final = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
DEFAULT_MAX_SAMPLES: Final = 256
"""Enough for min/max and percentile calibration; a 640x640 set is 1.2 GiB on disk."""

Progress = Callable[[int, int], None]


class CalibrationError(ValueError):
    """A calibration set cannot be built or does not match what it claims."""


def find_split_images(images_dir: Path, split: DatasetSplit) -> dict[str, Path]:
    """Map each of the split's sample hashes to an image file in ``images_dir``."""
    wanted = set(split.samples)
    found: dict[str, Path] = {}
    for path in sorted(images_dir.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        digest = hash_file(path)
        if digest in wanted and digest not in found:
            found[digest] = path
    missing = len(wanted) - len(found)
    if missing:
        msg = f"{missing} of {len(wanted)} calibration images are not in {images_dir}"
        raise CalibrationError(msg)
    return found


def build_calibration_set(
    images_dir: Path,
    dataset: str,
    split: DatasetSplit,
    image_input: ImageInput,
    out_dir: Path,
    *,
    max_samples: int | None = DEFAULT_MAX_SAMPLES,
    progress: Progress | None = None,
) -> CalibrationSet:
    """Preprocess the split's images into ``out_dir`` and write the manifest.

    With ``max_samples``, the first that many sample hashes in sorted order are used,
    so the choice is fixed by the split alone.
    """
    from edgeforge.detect.preprocess import _cv2, prepare  # noqa: PLC0415

    if split.role is not SplitRole.CALIBRATION:
        msg = f"calibration sets use the calibration split, not {split.role.value}"
        raise CalibrationError(msg)
    if max_samples is not None and max_samples < 1:
        msg = "max_samples must be at least 1"
        raise CalibrationError(msg)
    if out_dir.exists() and any(out_dir.iterdir()):
        msg = f"output folder {out_dir} is not empty"
        raise CalibrationError(msg)
    chosen = list(split.samples)[:max_samples] if max_samples else list(split.samples)
    paths = find_split_images(images_dir, split)
    cv2 = _cv2()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / DATA_FILE
    partial = out_dir / (DATA_FILE + ".part")
    array: Any = None
    try:
        for index, digest in enumerate(chosen):
            pixels = cv2.imdecode(np.fromfile(paths[digest], dtype=np.uint8), cv2.IMREAD_COLOR)
            if pixels is None:
                msg = f"{paths[digest].name} is not a readable image"
                raise CalibrationError(msg)
            tensor, _ = prepare(np.asarray(pixels, dtype=np.uint8), image_input)
            if array is None:
                array = np.lib.format.open_memmap(
                    partial, mode="w+", dtype=np.float32, shape=(len(chosen), *tensor.shape[1:])
                )
            array[index] = tensor[0]
            if progress is not None:
                progress(index + 1, len(chosen))
        if array is None:  # unreachable: a split has at least one sample
            msg = "no calibration samples"
            raise CalibrationError(msg)
        array.flush()
        shape = tuple(int(d) for d in array.shape)
        array = None  # close the memory map before renaming (required on Windows)
        partial.replace(data_path)
    except BaseException:
        array = None
        partial.unlink(missing_ok=True)
        raise
    fields: dict[str, Any] = {
        "schema_version": 1,
        "dataset": dataset,
        "split_digest": split.digest,
        "image_input": image_input.model_dump(mode="json"),
        "preprocessing_digest": preprocessing_digest(image_input),
        "tensor": image_input.tensor,
        "shape": list(shape),
        "dtype": "float32",
        "samples": chosen,
        "data_file": DATA_FILE,
        "data_sha256": hash_file(data_path),
    }
    calibration_id = sha256_digest(canonical_json(fields))
    manifest = CalibrationSet.model_validate({**fields, "calibration_id": calibration_id})
    (out_dir / MANIFEST_FILE).write_text(dump_document(manifest, "yaml"), encoding="utf-8")
    return manifest


def load_calibration_set(
    folder: Path, image_input: ImageInput | None = None
) -> tuple[CalibrationSet, NDArray[np.float32]]:
    """The manifest and its data (memory-mapped, read-only), after checking both.

    With ``image_input``, the set must have been made with exactly that preprocessing.
    """
    try:
        manifest = load_file(CalibrationSet, folder / MANIFEST_FILE)
    except (ContractError, OSError) as exc:
        msg = f"cannot read the calibration manifest in {folder}: {exc}"
        raise CalibrationError(msg) from exc
    data_path = folder / manifest.data_file
    if not data_path.is_file():
        msg = f"calibration data {data_path} is missing"
        raise CalibrationError(msg)
    actual = hash_file(data_path)
    if actual != manifest.data_sha256:
        msg = f"calibration data has hash {actual}, the manifest names {manifest.data_sha256}"
        raise CalibrationError(msg)
    if image_input is not None and preprocessing_digest(image_input) != (
        manifest.preprocessing_digest
    ):
        msg = "the calibration set was made with different preprocessing than this model's"
        raise CalibrationError(msg)
    data = np.load(data_path, mmap_mode="r", allow_pickle=False)
    if tuple(data.shape) != manifest.shape or data.dtype != np.float32:
        msg = f"calibration data is {data.dtype} {list(data.shape)}, manifest says {manifest.shape}"
        raise CalibrationError(msg)
    return manifest, data


def batches(data: NDArray[np.float32], batch_size: int = 1) -> Iterator[NDArray[np.float32]]:
    """Contiguous float32 batches in array order (the last may be smaller)."""
    if batch_size < 1:
        msg = "batch_size must be at least 1"
        raise ValueError(msg)
    for start in range(0, data.shape[0], batch_size):
        yield np.ascontiguousarray(data[start : start + batch_size])
