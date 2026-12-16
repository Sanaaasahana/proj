"""Calibration set manifest: preprocessed inputs for post-training quantization (ADR 0033).

A calibration set is the frozen calibration split of a dataset (ADR 0018), each image
run through one model's preprocessing (its I/O contract), stored as one array file.
The manifest pins everything that decides the bytes: the split's digest, the
preprocessing, the ordered sample hashes and the array file's own hash. Its
``calibration_id`` hashes all of them, so two sets with the same id hold the same
numbers, and any change to the data, the split or the preprocessing is detected.
"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, StrictStr, model_validator

from edgeforge.contracts._base import (
    ContractModel,
    Identifier,
    PositiveInt,
    Sha256Digest,
    canonical_json,
    sha256_digest,
)
from edgeforge.contracts.zoo import ImageInput

CALIBRATION_SET_SCHEMA_VERSION = 1
DATA_FILE = "inputs.npy"


def preprocessing_digest(image_input: ImageInput) -> str:
    """Digest of how images become tensors; equal digests give equal tensors."""
    return sha256_digest(canonical_json(image_input.model_dump(mode="json")))


class CalibrationSet(ContractModel):
    """Manifest of one calibration set; the data sits next to it in ``inputs.npy``."""

    schema_version: Literal[1]
    calibration_id: Sha256Digest = Field(description="Digest of every field below.")
    dataset: Identifier = Field(description="Dataset name in the split registry.")
    split_digest: Sha256Digest = Field(description="Digest of the calibration split used.")
    image_input: ImageInput = Field(description="Preprocessing applied to every image.")
    preprocessing_digest: Sha256Digest
    tensor: StrictStr = Field(min_length=1, description="Model input the data feeds.")
    shape: tuple[PositiveInt, ...] = Field(
        min_length=2, description="Array shape: samples first, then one input's shape."
    )
    dtype: Literal["float32"]
    samples: tuple[Sha256Digest, ...] = Field(
        min_length=1, description="Image hashes in array order (sorted)."
    )
    data_file: Literal["inputs.npy"]
    data_sha256: Sha256Digest

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.preprocessing_digest != preprocessing_digest(self.image_input):
            msg = "preprocessing_digest does not match image_input"
            raise ValueError(msg)
        if list(self.samples) != sorted(set(self.samples)):
            msg = "samples must be sorted and unique"
            raise ValueError(msg)
        if self.shape[0] != len(self.samples):
            msg = f"shape has {self.shape[0]} samples, the list has {len(self.samples)}"
            raise ValueError(msg)
        if self.calibration_id != self.compute_id():
            msg = f"calibration_id does not match the manifest ({self.compute_id()})"
            raise ValueError(msg)
        return self

    def compute_id(self) -> str:
        """Digest of every field except ``calibration_id`` itself."""
        return sha256_digest(
            canonical_json(self.model_dump(mode="json", exclude={"calibration_id"}))
        )


__all__ = [
    "CALIBRATION_SET_SCHEMA_VERSION",
    "DATA_FILE",
    "CalibrationSet",
    "preprocessing_digest",
]
