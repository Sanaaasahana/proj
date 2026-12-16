"""I/O contract for a custom ONNX model (ADR 0030).

A user who brings their own detection model states, next to the file, what the model
expects and produces: its input and output tensors, how an image becomes the input
tensor (preprocessing), how the raw output becomes boxes (decoder), the class labels,
and at least one golden sample: an image with the detections the model is known to
produce on it, taken from the framework the model was trained in.

Wrong preprocessing (RGB for BGR, missing normalisation, stretch for letterbox) does
not crash anything; it just gives poor detections. Golden samples are how EdgeForge
notices: the model, run through EdgeForge's own pipeline under this contract, must
reproduce them.

Validation here checks the contract against itself, like the model registry does;
:mod:`edgeforge.modelio` checks it against the file and the samples.
"""

from __future__ import annotations

from collections import Counter
from typing import Annotated, Literal, Self

from pydantic import Field, StrictStr, field_validator, model_validator

from edgeforge.contracts._base import ContractModel, Sha256Digest
from edgeforge.contracts.deployment import Task
from edgeforge.contracts.passport import TensorSpec, TensorType
from edgeforge.contracts.zoo import (
    Decoder,
    ImageInput,
    LabelName,
    check_detection_tensor,
    check_image_tensor,
)
from edgeforge.paths import UnsafePathError, check_relative

MODEL_IO_CONTRACT_SCHEMA_VERSION = 1

Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)]
Pixel = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]


class CustomDetectionOutput(ContractModel):
    """How the raw output tensor becomes detections, with the labels inline."""

    tensor: StrictStr = Field(min_length=1, description="Output tensor holding predictions.")
    decoder: Decoder
    labels: tuple[LabelName, ...] = Field(
        min_length=1, description="Class names in the order of the model's class scores."
    )
    nms_iou_threshold: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False, strict=True)] = (
        Field(default=0.65, description="Per-class NMS IoU threshold the reference used.")
    )

    @field_validator("labels")
    @classmethod
    def _unique(cls, labels: tuple[str, ...]) -> tuple[str, ...]:
        repeated = sorted(n for n, c in Counter(labels).items() if c > 1)
        if repeated:
            msg = f"label names repeat: {', '.join(repeated)}"
            raise ValueError(msg)
        return labels


class ExpectedDetection(ContractModel):
    """One detection the model is known to produce, in original image pixels."""

    label: LabelName
    box: tuple[Pixel, Pixel, Pixel, Pixel] = Field(description="x1, y1, x2, y2.")
    score: Unit

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        x1, y1, x2, y2 = self.box
        if not (x2 > x1 and y2 > y1):
            msg = f"box {list(self.box)} needs x2 > x1 and y2 > y1"
            raise ValueError(msg)
        return self


class GoldenSample(ContractModel):
    """An image and the detections the reference implementation produced on it.

    Only detections scoring at least ``min_score`` are compared. Each expected
    detection needs a detection of the same label with IoU at least ``min_iou`` and a
    score within ``score_tolerance``; a detection scoring above
    ``min_score + score_tolerance`` that matches nothing expected is a failure too.
    """

    image: StrictStr = Field(
        min_length=1,
        max_length=512,
        description="Path of the image, relative to the samples folder; '/' separated.",
    )
    sha256: Sha256Digest
    expected: tuple[ExpectedDetection, ...] = Field(
        description="May be empty: the model must then detect nothing above min_score."
    )
    min_score: Unit = 0.3
    min_iou: Unit = 0.9
    score_tolerance: Unit = 0.05

    @field_validator("image")
    @classmethod
    def _relative(cls, image: str) -> str:
        try:
            check_relative(image)
        except UnsafePathError as exc:
            raise ValueError(str(exc)) from exc
        return image

    @model_validator(mode="after")
    def _scores_above_threshold(self) -> Self:
        if not 0 < self.min_score < 1:
            msg = "min_score must be between 0 and 1"
            raise ValueError(msg)
        if not 0 < self.min_iou <= 1:
            msg = "min_iou must be in (0, 1]"
            raise ValueError(msg)
        low = [d for d in self.expected if d.score < self.min_score]
        if low:
            msg = (
                f"expected detections must score at least min_score {self.min_score}; "
                f"{len(low)} do not"
            )
            raise ValueError(msg)
        return self


class ModelIOContract(ContractModel):
    """What a custom detection model takes, returns and must reproduce."""

    schema_version: Literal[1]
    task: Task
    inputs: tuple[TensorSpec, ...] = Field(min_length=1)
    outputs: tuple[TensorSpec, ...] = Field(min_length=1)
    image_input: ImageInput
    detection_output: CustomDetectionOutput
    golden_samples: tuple[GoldenSample, ...] = Field(
        min_length=1, description="At least one, or preprocessing errors go unnoticed."
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.task is not Task.OBJECT_DETECTION:
            msg = "only object_detection models can be described in this version"
            raise ValueError(msg)
        names = [t.name for t in (*self.inputs, *self.outputs)]
        repeated = sorted(n for n, c in Counter(names).items() if c > 1)
        if repeated:
            msg = f"input and output names must be unique; repeated: {', '.join(repeated)}"
            raise ValueError(msg)
        if [t.name for t in self.inputs] != [self.image_input.tensor]:
            msg = (
                f"the image tensor {self.image_input.tensor!r} must be the only input "
                f"(inputs: {', '.join(t.name for t in self.inputs)})"
            )
            raise ValueError(msg)
        check_image_tensor(self.inputs[0], self.image_input.preprocessing)
        output = next((t for t in self.outputs if t.name == self.detection_output.tensor), None)
        if output is None:
            msg = f"detection_output.tensor {self.detection_output.tensor!r} is not an output"
            raise ValueError(msg)
        if output.dtype is not TensorType.FLOAT32:
            msg = f"output {output.name} must be float32, not {output.dtype}"
            raise ValueError(msg)
        check_detection_tensor(
            output,
            self.image_input.preprocessing,
            self.detection_output.decoder,
            len(self.detection_output.labels),
        )
        known = set(self.detection_output.labels)
        for sample in self.golden_samples:
            unknown = sorted({d.label for d in sample.expected} - known)
            if unknown:
                msg = f"golden sample {sample.image} names unknown labels: {', '.join(unknown)}"
                raise ValueError(msg)
        images = [s.image for s in self.golden_samples]
        repeated = sorted(n for n, c in Counter(images).items() if c > 1)
        if repeated:
            msg = f"golden sample images repeat: {', '.join(repeated)}"
            raise ValueError(msg)
        return self


__all__ = [
    "MODEL_IO_CONTRACT_SCHEMA_VERSION",
    "CustomDetectionOutput",
    "ExpectedDetection",
    "GoldenSample",
    "ModelIOContract",
]
