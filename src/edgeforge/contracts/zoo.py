"""Model registry contract: the curated models EdgeForge can fetch, pin and run (ADR 0025).

Each entry names one pretrained ONNX file by its download URL and SHA-256, records its
licence and where its weights came from, and states its I/O contract: the input and
output tensors, how an image becomes the input tensor, and how the raw output becomes
detections. Validation cross-checks the contract against itself: the output shape must
be what the decoder produces for the input size and the label set, so a wrong stride
list or label set is caught when the registry loads, not when mAP comes out at zero.
"""

from __future__ import annotations

import math
from collections import Counter
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import AnyHttpUrl, Field, field_validator, model_validator

from edgeforge.contracts._base import (
    ContractModel,
    Identifier,
    NonEmptyStr,
    PositiveInt,
    Sha256Digest,
)
from edgeforge.contracts.deployment import Task
from edgeforge.contracts.passport import (
    Preprocessing,
    ResizeMode,
    SpdxId,
    TensorSpec,
    TensorType,
    Text,
)

MODEL_REGISTRY_SCHEMA_VERSION = 1

Stride = Annotated[int, Field(strict=True, ge=1, le=1024)]


class LetterboxAnchor(StrEnum):
    """Where the resized image sits inside the padded input."""

    TOP_LEFT = "top_left"
    CENTER = "center"


class Interpolation(StrEnum):
    """Resampling used when resizing the image."""

    BILINEAR = "bilinear"
    NEAREST = "nearest"


class Letterbox(ContractModel):
    """How a letterboxed image is padded: the fill value and where the image sits."""

    pad_value: Annotated[int, Field(strict=True, ge=0, le=255)]
    anchor: LetterboxAnchor


class ImageInput(ContractModel):
    """How to turn one image into the model's input tensor."""

    tensor: NonEmptyStr = Field(description="Name of the input tensor that takes the image.")
    preprocessing: Preprocessing
    interpolation: Interpolation
    letterbox: Letterbox | None = Field(
        default=None, description="Required when preprocessing.resize_mode is letterbox."
    )

    @model_validator(mode="after")
    def _letterbox_matches_resize_mode(self) -> Self:
        letterboxed = self.preprocessing.resize_mode is ResizeMode.LETTERBOX
        if letterboxed and self.letterbox is None:
            msg = "letterbox resizing needs letterbox.pad_value and letterbox.anchor"
            raise ValueError(msg)
        if not letterboxed and self.letterbox is not None:
            msg = f"letterbox settings given but resize_mode is {self.preprocessing.resize_mode}"
            raise ValueError(msg)
        return self


class YoloxDecoder(ContractModel):
    """YOLOX head exported without in-graph decoding.

    The output is ``[1, anchors, 5 + classes]``: per grid cell, box offsets
    ``(dx, dy, log w, log h)`` in stride units, then objectness and class scores that
    are already sigmoid-activated. Centre = ``(grid + d) * stride``; size =
    ``exp(log) * stride``; score = objectness x class score.
    """

    kind: Literal["yolox"]
    strides: tuple[Stride, ...] = Field(min_length=1)

    def channels(self, classes: int) -> int:
        """Values per anchor in the output tensor."""
        return 5 + classes

    def anchors(self, width: int, height: int) -> int:
        """Anchors for an input of this size: one per cell of each stride's grid."""
        return sum((height // s) * (width // s) for s in self.strides)


class NanoDetPlusDecoder(ContractModel):
    """NanoDet-Plus GFL head as exported by NanoDet's ``export_onnx.py``.

    The output is ``[1, anchors, classes + 4 * (reg_max + 1)]``: sigmoid class scores,
    then for each box side a distribution over ``0..reg_max`` (logits; softmax, then
    expectation, times the stride gives the distance from the anchor point). Anchor
    points sit at ``(x * stride, y * stride)`` on grids of ``ceil(size / stride)``.
    """

    kind: Literal["nanodet_plus"]
    strides: tuple[Stride, ...] = Field(min_length=1)
    reg_max: Annotated[int, Field(strict=True, ge=1, le=64)]

    def channels(self, classes: int) -> int:
        """Values per anchor in the output tensor."""
        return classes + 4 * (self.reg_max + 1)

    def anchors(self, width: int, height: int) -> int:
        """Anchors for an input of this size: one per cell of each stride's grid."""
        return sum(math.ceil(height / s) * math.ceil(width / s) for s in self.strides)


Decoder = Annotated[YoloxDecoder | NanoDetPlusDecoder, Field(discriminator="kind")]


class DetectionOutput(ContractModel):
    """How to read detections out of the model's output tensor."""

    tensor: NonEmptyStr = Field(description="Name of the output tensor holding predictions.")
    decoder: Decoder
    labels: Identifier = Field(description="Label set (from the registry) the classes index.")


class ModelLicence(ContractModel):
    """Licence of the code and of the weights, and whether EdgeForge may hand them out."""

    spdx_id: SpdxId
    url: AnyHttpUrl = Field(description="The licence text upstream.")
    weights_licence_basis: Text = Field(
        description="Why the weights are covered by that licence (where upstream says so)."
    )
    redistribution_allowed: bool = Field(strict=True)
    conditions: tuple[Text, ...] = Field(
        default=(), description="What redistribution requires, e.g. shipping the licence text."
    )

    @model_validator(mode="after")
    def _unknown_licence_is_not_redistributable(self) -> Self:
        if self.spdx_id == "NOASSERTION" and self.redistribution_allowed:
            msg = "a model with an unknown licence (NOASSERTION) cannot be redistributed"
            raise ValueError(msg)
        return self


class ReportedAccuracy(ContractModel):
    """Accuracy upstream reports, to compare our own evaluation against."""

    metric: Literal["coco_map50_95"]
    value: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)]
    dataset: NonEmptyStr = Field(description="e.g. 'COCO val2017'.")
    source: AnyHttpUrl


class ModelEntry(ContractModel):
    """One curated pretrained model."""

    id: Identifier
    name: NonEmptyStr
    family: NonEmptyStr
    task: Task
    homepage: AnyHttpUrl
    download_url: AnyHttpUrl = Field(description="HTTPS URL of the exact ONNX file.")
    sha256: Sha256Digest
    size_bytes: PositiveInt
    licence: ModelLicence
    training_data: NonEmptyStr = Field(description="Dataset the weights were trained on.")
    parameter_count: PositiveInt
    inputs: tuple[TensorSpec, ...] = Field(min_length=1)
    outputs: tuple[TensorSpec, ...] = Field(min_length=1)
    image_input: ImageInput
    detection_output: DetectionOutput
    reported_accuracy: ReportedAccuracy | None = None
    notes: tuple[Text, ...] = ()

    @field_validator("download_url")
    @classmethod
    def _https_only(cls, url: AnyHttpUrl) -> AnyHttpUrl:
        if url.scheme != "https":
            msg = "download_url must use https"
            raise ValueError(msg)
        return url

    @model_validator(mode="after")
    def _io_contract_consistent(self) -> Self:
        names = [t.name for t in (*self.inputs, *self.outputs)]
        repeated = sorted(n for n, c in Counter(names).items() if c > 1)
        if repeated:
            msg = f"input and output names must be unique; repeated: {', '.join(repeated)}"
            raise ValueError(msg)
        if self.task is not Task.OBJECT_DETECTION:
            msg = "only object_detection models can be registered in this version"
            raise ValueError(msg)
        image = next((t for t in self.inputs if t.name == self.image_input.tensor), None)
        if image is None:
            msg = f"image_input.tensor {self.image_input.tensor!r} is not one of the inputs"
            raise ValueError(msg)
        check_image_tensor(image, self.image_input.preprocessing)
        output = next((t for t in self.outputs if t.name == self.detection_output.tensor), None)
        if output is None:
            msg = f"detection_output.tensor {self.detection_output.tensor!r} is not an output"
            raise ValueError(msg)
        if output.dtype is not TensorType.FLOAT32:
            msg = f"output {output.name} must be float32, not {output.dtype}"
            raise ValueError(msg)
        return self


def check_image_tensor(tensor: TensorSpec, pre: Preprocessing) -> None:
    channels = 1 if pre.color_order == "GRAY" else 3
    expected = (
        (1, channels, pre.resize_height, pre.resize_width)
        if pre.layout == "NCHW"
        else (1, pre.resize_height, pre.resize_width, channels)
    )
    if tensor.shape != expected:
        msg = (
            f"image input {tensor.name} has shape {list(tensor.shape)}, but the preprocessing "
            f"produces {list(expected)}"
        )
        raise ValueError(msg)
    if tensor.dtype is not TensorType.FLOAT32:
        msg = f"image input {tensor.name} must be float32, not {tensor.dtype}"
        raise ValueError(msg)


LabelName = Annotated[str, Field(strict=True, min_length=1, max_length=64)]


class LabelSet(ContractModel):
    """Class names in the order of the model's class scores."""

    id: Identifier
    names: tuple[LabelName, ...] = Field(min_length=1)

    @field_validator("names")
    @classmethod
    def _unique(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        repeated = sorted(n for n, c in Counter(names).items() if c > 1)
        if repeated:
            msg = f"label names repeat: {', '.join(repeated)}"
            raise ValueError(msg)
        return names


class ModelRegistry(ContractModel):
    """The curated model list shipped with EdgeForge."""

    schema_version: Literal[1]
    label_sets: tuple[LabelSet, ...] = Field(min_length=1)
    models: tuple[ModelEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _references(self) -> Self:
        for what, values in (
            ("label set ids", [s.id for s in self.label_sets]),
            ("model ids", [m.id for m in self.models]),
            ("model hashes", [m.sha256 for m in self.models]),
        ):
            repeated = sorted(v for v, c in Counter(values).items() if c > 1)
            if repeated:
                msg = f"{what} must be unique; repeated: {', '.join(repeated)}"
                raise ValueError(msg)
        sets = {s.id: s for s in self.label_sets}
        for model in self.models:
            labels = sets.get(model.detection_output.labels)
            if labels is None:
                msg = f"{model.id}: unknown label set {model.detection_output.labels!r}"
                raise ValueError(msg)
            _check_output_shape(model, len(labels.names))
        return self

    def model(self, model_id: str) -> ModelEntry | None:
        """The entry called ``model_id``, or None."""
        return next((m for m in self.models if m.id == model_id), None)

    def labels(self, label_set: str) -> tuple[str, ...]:
        """Names of a label set; KeyError if there is none by that id."""
        for entry in self.label_sets:
            if entry.id == label_set:
                return entry.names
        raise KeyError(label_set)


def _check_output_shape(model: ModelEntry, classes: int) -> None:
    output = next(t for t in model.outputs if t.name == model.detection_output.tensor)
    try:
        check_detection_tensor(
            output, model.image_input.preprocessing, model.detection_output.decoder, classes
        )
    except ValueError as exc:
        msg = f"{model.id}: {exc}"
        raise ValueError(msg) from exc


def check_detection_tensor(
    output: TensorSpec, pre: Preprocessing, decoder: Decoder, classes: int
) -> None:
    """Raise ValueError unless ``output`` has the shape ``decoder`` produces."""
    expected = (
        1,
        decoder.anchors(pre.resize_width, pre.resize_height),
        decoder.channels(classes),
    )
    if output.shape != expected:
        msg = (
            f"output {output.name} is declared as {list(output.shape)}, but a "
            f"{decoder.kind} decoder over {pre.resize_width}x{pre.resize_height} with "
            f"{classes} classes produces {list(expected)}"
        )
        raise ValueError(msg)


__all__ = [
    "MODEL_REGISTRY_SCHEMA_VERSION",
    "Decoder",
    "DetectionOutput",
    "ImageInput",
    "Interpolation",
    "LabelName",
    "LabelSet",
    "Letterbox",
    "LetterboxAnchor",
    "ModelEntry",
    "ModelLicence",
    "ModelRegistry",
    "NanoDetPlusDecoder",
    "ReportedAccuracy",
    "YoloxDecoder",
    "check_detection_tensor",
    "check_image_tensor",
]
