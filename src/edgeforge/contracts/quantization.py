"""Quantization record: how a reduced-precision model was made from its FP32 source (ADR 0034).

``edgeforge quantize`` writes one next to every model it makes. It pins the source and
output files by hash, the method and its settings, the calibration set (for INT8), the
tool versions, and, when the model was evaluated, the accuracy of both models on the
same images, so a reported accuracy loss can be traced to exactly what produced it.
"""

from __future__ import annotations

import math
from typing import Literal, Self

from pydantic import Field, StrictBool, StrictFloat, model_validator

from edgeforge.contracts._base import (
    ContractModel,
    Identifier,
    NonEmptyStr,
    PositiveInt,
    Sha256Digest,
    UtcDatetime,
)

QUANTIZATION_RECORD_SCHEMA_VERSION = 1


class Int8Settings(ContractModel):
    """Static post-training quantization to QDQ with ONNX Runtime."""

    calibration_id: Sha256Digest = Field(description="The calibration set used (ADR 0033).")
    calibration_samples: PositiveInt
    per_channel: StrictBool = Field(description="Weight scales per output channel.")
    reduce_range: StrictBool = Field(description="Weights in 7 bits (x86 without VNNI).")
    activation_type: Literal["int8"]
    weight_type: Literal["int8"]
    symmetric: Literal[True] = Field(description="All zero points are 0.")
    calibrate_method: Literal["minmax"]


class AccuracyComparison(ContractModel):
    """The FP32 source and the reduced model scored on the same images."""

    metric: Literal["coco_box_ap"] = Field(description="COCO box AP averaged over IoU .5:.95.")
    model_id: Identifier = Field(description="Registry model whose decoder scored both.")
    split: NonEmptyStr | None = Field(description="Frozen split, e.g. coco2017/tuning.")
    annotations_sha256: Sha256Digest
    images: PositiveInt
    limited: StrictBool = Field(
        description="Only the first images of the split were used: a quick check, not a result."
    )
    fp32: StrictFloat = Field(ge=0, le=1)
    reduced: StrictFloat = Field(ge=0, le=1)
    delta: StrictFloat = Field(description="reduced - fp32; negative is a loss.")

    @model_validator(mode="after")
    def _delta(self) -> Self:
        if not math.isclose(self.delta, self.reduced - self.fp32, abs_tol=1e-12):
            msg = f"delta is {self.delta}, reduced - fp32 is {self.reduced - self.fp32}"
            raise ValueError(msg)
        return self


class QuantizationRecord(ContractModel):
    """One reduced-precision model and how it was made."""

    schema_version: Literal[1]
    precision: Literal["fp16", "int8"]
    method: Literal["onnxruntime-float16", "onnxruntime-static-qdq"]
    source_sha256: Sha256Digest = Field(description="The FP32 ONNX model it was made from.")
    output_sha256: Sha256Digest
    int8: Int8Settings | None = Field(default=None, description="Present exactly for INT8.")
    tool: NonEmptyStr = Field(description="Quantization tool and version.")
    edgeforge_version: NonEmptyStr
    created_at: UtcDatetime
    accuracy: AccuracyComparison | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        expected = {"fp16": "onnxruntime-float16", "int8": "onnxruntime-static-qdq"}
        if self.method != expected[self.precision]:
            msg = f"{self.precision} is made by {expected[self.precision]}, not {self.method}"
            raise ValueError(msg)
        if (self.precision == "int8") != (self.int8 is not None):
            msg = "int8 settings are required for int8 and not allowed for fp16"
            raise ValueError(msg)
        if self.source_sha256 == self.output_sha256:
            msg = "output is the same file as the source"
            raise ValueError(msg)
        return self


__all__ = [
    "QUANTIZATION_RECORD_SCHEMA_VERSION",
    "AccuracyComparison",
    "Int8Settings",
    "QuantizationRecord",
]
