"""Deployment spec contract (schema version 1, first draft).

The deployment spec is the YAML file a user writes to say what they need: the task, the
target device, the workload, the hard limits, what to optimise, and which runtime
adaptations are allowed. Hard constraints are never relaxed silently: the planner either
meets them or reports which one binds. ``permitted_adaptations`` bounds what the
adaptive runtime may change at run time.

This version is a first draft; it is frozen at the end of Phase 4 (ADR 0010).
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from edgeforge.contracts._base import (
    ContractModel,
    FinitePositiveFloat,
    PositiveInt,
    Sha256Digest,
)

DEPLOYMENT_SCHEMA_VERSION = 1

_STREAM_KEY = re.compile(r"^stream_(0|[1-9][0-9]*)$")
_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:")


class Task(StrEnum):
    """Vision tasks supported in v1."""

    IMAGE_CLASSIFICATION = "image_classification"
    OBJECT_DETECTION = "object_detection"


class QualityMetric(StrEnum):
    """Accuracy metrics, each valid for one task. Values are fractions in [0, 1]."""

    TOP1_ACCURACY = "top1_accuracy"
    TOP5_ACCURACY = "top5_accuracy"
    COCO_MAP50 = "coco_map50"
    COCO_MAP50_95 = "coco_map50_95"


METRICS_BY_TASK: dict[Task, frozenset[QualityMetric]] = {
    Task.IMAGE_CLASSIFICATION: frozenset(
        {QualityMetric.TOP1_ACCURACY, QualityMetric.TOP5_ACCURACY}
    ),
    Task.OBJECT_DETECTION: frozenset({QualityMetric.COCO_MAP50, QualityMetric.COCO_MAP50_95}),
}


class Objective(StrEnum):
    """What to optimise once every hard constraint is met."""

    MAXIMIZE_QUALITY = "maximize_quality"
    MINIMIZE_LATENCY = "minimize_latency"
    MINIMIZE_MEMORY = "minimize_memory"


class StreamPriority(StrEnum):
    """Critical streams are never shed; normal streams may be, if permitted."""

    CRITICAL = "critical"
    NORMAL = "normal"


class OfflinePolicy(StrEnum):
    """Whether the deployment may depend on a network connection at run time."""

    REQUIRED = "required"
    """Must run with no network at all."""
    PREFERRED = "preferred"
    """Should run offline; a network may be used if nothing offline meets the limits."""
    NOT_REQUIRED = "not_required"


class Adaptation(StrEnum):
    """Changes the adaptive runtime may make under load."""

    SWITCH_VARIANT = "switch_variant"
    """Switch between prevalidated model variants (for example INT8 and FP16)."""
    REDUCE_DETECTION_RATE = "reduce_detection_rate"
    """Run detection on fewer frames and track objects in between (detection only)."""
    SHED_NORMAL_STREAMS = "shed_normal_streams"
    """Stop processing normal-priority streams; critical streams are never shed."""


class InputSize(ContractModel):
    """Frame size of each input stream, in pixels."""

    width: PositiveInt
    height: PositiveInt


class Workload(ContractModel):
    """How much work the deployment must sustain."""

    streams: PositiveInt = Field(le=1024, description="Number of concurrent input streams.")
    min_fps_per_stream: FinitePositiveFloat = Field(
        le=1000, description="Frames per second each stream must sustain."
    )
    input: InputSize


class QualityConstraint(ContractModel):
    """A minimum accuracy, measured on the evaluation set of the task."""

    metric: QualityMetric
    min: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)] = Field(
        description="Minimum value as a fraction, e.g. 0.45 for 45 % mAP@50."
    )


class Constraints(ContractModel):
    """Hard limits. Each is optional; any that is set must be met exactly."""

    memory_budget_mb: FinitePositiveFloat | None = Field(
        default=None, description="Peak resident memory of the whole deployment, in MB."
    )
    latency_p95_ms: FinitePositiveFloat | None = Field(
        default=None, description="95th-percentile end-to-end latency per frame, in ms."
    )
    power_budget_w: FinitePositiveFloat | None = Field(
        default=None, description="Average power draw, in watts, where the device reports it."
    )
    quality: QualityConstraint | None = None


PipelinePath = Annotated[str, StringConstraints(min_length=1, max_length=512, strict=True)]


class DeploymentSpec(ContractModel):
    """What a user needs from a deployment."""

    schema_version: Literal[1] = Field(description="Version of this deployment spec format.")
    task: Task
    device: Literal["auto"] | Sha256Digest = Field(
        description="'auto' to let the planner choose, or a registered device fingerprint."
    )
    workload: Workload
    constraints: Constraints = Field(default_factory=Constraints)
    objective: Objective = Objective.MAXIMIZE_QUALITY
    priority: dict[str, StreamPriority] = Field(
        default_factory=dict,
        description=(
            "Per-stream priority keyed 'stream_<index>' (from 0), plus an optional "
            "'default' for every stream not listed. Streams default to normal."
        ),
    )
    offline: OfflinePolicy = OfflinePolicy.REQUIRED
    permitted_adaptations: tuple[Adaptation, ...] = Field(
        default=(),
        description="Runtime adaptations allowed; empty means a static deployment.",
    )
    pipeline: PipelinePath | None = Field(
        default=None,
        description="Relative path of a pipeline YAML file, using '/' separators.",
    )

    @field_validator("permitted_adaptations")
    @classmethod
    def _unique_adaptations(cls, value: tuple[Adaptation, ...]) -> tuple[Adaptation, ...]:
        if len(set(value)) != len(value):
            msg = "permitted_adaptations must not repeat"
            raise ValueError(msg)
        return tuple(sorted(value))

    @field_validator("pipeline")
    @classmethod
    def _safe_relative_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\\" in value or "\x00" in value:
            msg = "pipeline path must use '/' separators and no control characters"
            raise ValueError(msg)
        if value.startswith("/") or _WINDOWS_DRIVE.match(value):
            msg = "pipeline path must be relative"
            raise ValueError(msg)
        parts = value.split("/")
        if any(part in {"", ".", ".."} for part in parts):
            msg = "pipeline path must not contain empty, '.' or '..' segments"
            raise ValueError(msg)
        if not value.endswith((".yaml", ".yml")):
            msg = "pipeline path must name a .yaml or .yml file"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _cross_field_rules(self) -> Self:
        quality = self.constraints.quality
        if quality is not None and quality.metric not in METRICS_BY_TASK[self.task]:
            allowed = ", ".join(sorted(m.value for m in METRICS_BY_TASK[self.task]))
            msg = (
                f"quality metric {quality.metric.value} does not apply to "
                f"{self.task.value}; use {allowed}"
            )
            raise ValueError(msg)

        for key in self.priority:
            if key == "default":
                continue
            match = _STREAM_KEY.fullmatch(key)
            if match is None:
                msg = f"priority key {key!r} must be 'default' or 'stream_<index>'"
                raise ValueError(msg)
            index = int(match.group(1))
            if index >= self.workload.streams:
                msg = (
                    f"priority names {key} but the workload has {self.workload.streams} "
                    f"stream(s), numbered from stream_0"
                )
                raise ValueError(msg)

        if (
            Adaptation.REDUCE_DETECTION_RATE in self.permitted_adaptations
            and self.task is not Task.OBJECT_DETECTION
        ):
            msg = "reduce_detection_rate only applies to object_detection"
            raise ValueError(msg)
        if Adaptation.SHED_NORMAL_STREAMS in self.permitted_adaptations and not any(
            self.stream_priority(i) is StreamPriority.NORMAL for i in range(self.workload.streams)
        ):
            msg = "shed_normal_streams is permitted but every stream is critical"
            raise ValueError(msg)
        return self

    def stream_priority(self, index: int) -> StreamPriority:
        """Priority of stream ``index`` after applying ``default``."""
        if not 0 <= index < self.workload.streams:
            msg = f"stream index {index} out of range 0..{self.workload.streams - 1}"
            raise IndexError(msg)
        return self.priority.get(
            f"stream_{index}", self.priority.get("default", StreamPriority.NORMAL)
        )
