"""Plan spec contract (schema version 1): what ForgePlan v0 plans against (ADR 0037).

A plan spec names hard limits on measured metrics, the objective, and an ordered list of
bounded degradations the user accepts when nothing meets the limits. Each metric has a
fixed good direction: latency, memory and load time must stay at or below a limit;
throughput and accuracy at or above it. A limit is met only on evidence: a missing or
``not_measured`` value neither meets nor breaks it.

Degradations are a ladder. When the spec is infeasible, the planner relaxes the first
degradation's limit (never past its bound) before the second, and so on, and reports the
smallest relaxation that makes some variant feasible (:mod:`edgeforge.plan`).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from edgeforge.contracts._base import ContractModel, NonEmptyStr, Sha256Digest
from edgeforge.contracts.benchmark import Metric

PLAN_SPEC_SCHEMA_VERSION = 1
QUALITY_EVIDENCE_SCHEMA_VERSION = 1


class QualityMetricName(StrEnum):
    """Accuracy metrics a plan can use; fractions in [0, 1], from evaluation runs."""

    COCO_MAP50_95 = "coco_map50_95"
    COCO_MAP50 = "coco_map50"


PlanMetric = Metric | QualityMetricName
"""Any metric a spec may limit or optimise: a benchmark metric or an accuracy metric."""

HIGHER_IS_BETTER: frozenset[str] = frozenset(
    {Metric.THROUGHPUT_FPS.value, *(m.value for m in QualityMetricName)}
)
"""Metrics whose limit is a minimum; every other metric's limit is a maximum."""

NOT_PLANNABLE: frozenset[str] = frozenset(
    {
        Metric.TEMPERATURE_C_MAX.value,
        Metric.THROTTLED_TIME_FRACTION.value,
    }
)
"""Benchmark metrics that describe the run's conditions, not the variant."""

LimitValue = Annotated[float, Field(ge=0, allow_inf_nan=False, strict=True)]


def higher_is_better(metric: str) -> bool:
    """Whether larger values of ``metric`` are better (its limit is a minimum)."""
    return metric in HIGHER_IS_BETTER


def looser(metric: str, a: float, b: float) -> bool:
    """Whether limit ``a`` is looser (accepts more) than limit ``b`` for ``metric``."""
    return a < b if higher_is_better(metric) else a > b


def _check_metric(metric: str) -> str:
    if metric in NOT_PLANNABLE:
        msg = f"{metric} describes the run's conditions and cannot be planned on"
        raise ValueError(msg)
    if metric in {m.value for m in QualityMetricName}:
        return metric
    try:
        Metric(metric)
    except ValueError:
        known = sorted({*(m.value for m in Metric), *(m.value for m in QualityMetricName)})
        msg = f"unknown metric {metric!r}; known: {', '.join(known)}"
        raise ValueError(msg) from None
    return metric


class Degradation(ContractModel):
    """One rung of the ladder: a limit the user accepts relaxing, and how far at most."""

    metric: str = Field(description="A metric that has a limit in this spec.")
    to: LimitValue = Field(description="The loosest value the limit may be relaxed to.")

    @field_validator("metric")
    @classmethod
    def _known(cls, value: str) -> str:
        return _check_metric(value)


class PlanSpec(ContractModel):
    """Hard limits, an objective and permitted degradations for one device."""

    schema_version: Literal[1] = Field(description="Version of this plan spec format.")
    limits: dict[str, LimitValue] = Field(
        default_factory=dict,
        description=(
            "Hard limit per metric: a maximum for latency, memory and load time, a "
            "minimum for throughput and accuracy."
        ),
    )
    objective: str = Field(
        description="Metric to optimise among feasible variants, in its good direction."
    )
    degradations: tuple[Degradation, ...] = Field(
        default=(),
        description="Ordered, bounded relaxations the user accepts when nothing is feasible.",
    )
    pareto: tuple[str, ...] = Field(
        default=(),
        description="Metrics of the Pareto front; empty means the objective plus every limit.",
    )

    @field_validator("limits")
    @classmethod
    def _known_limits(cls, value: dict[str, float]) -> dict[str, float]:
        for metric in value:
            _check_metric(metric)
        return dict(sorted(value.items()))

    @field_validator("objective")
    @classmethod
    def _known_objective(cls, value: str) -> str:
        return _check_metric(value)

    @field_validator("pareto")
    @classmethod
    def _known_pareto(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for metric in value:
            _check_metric(metric)
        if len(set(value)) != len(value):
            msg = "pareto metrics must not repeat"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _degradations_fit_limits(self) -> Self:
        seen: set[str] = set()
        for rung in self.degradations:
            if rung.metric in seen:
                msg = f"degradation for {rung.metric} appears twice"
                raise ValueError(msg)
            seen.add(rung.metric)
            if rung.metric not in self.limits:
                msg = f"degradation for {rung.metric}, which has no limit"
                raise ValueError(msg)
            if not looser(rung.metric, rung.to, self.limits[rung.metric]):
                msg = (
                    f"degradation for {rung.metric} must be looser than its limit "
                    f"{self.limits[rung.metric]}, got {rung.to}"
                )
                raise ValueError(msg)
        return self

    def front_metrics(self) -> tuple[str, ...]:
        """The Pareto front's metrics: as given, or the objective then every limit."""
        if self.pareto:
            return self.pareto
        return (self.objective, *(m for m in self.limits if m != self.objective))


class QualityEntry(ContractModel):
    """One accuracy measurement of one exact model file."""

    artifact: Sha256Digest = Field(description="Content hash of the model file evaluated.")
    metric: QualityMetricName
    value: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)]
    source: NonEmptyStr = Field(description="Where it was measured, e.g. an evaluation run.")


class QualityEvidence(ContractModel):
    """Accuracy of model files, from evaluation runs, for planning on accuracy."""

    schema_version: Literal[1] = Field(description="Version of this evidence format.")
    entries: tuple[QualityEntry, ...] = ()

    @model_validator(mode="after")
    def _one_value_per_file_and_metric(self) -> Self:
        keys = [(e.artifact, e.metric) for e in self.entries]
        if len(set(keys)) != len(keys):
            msg = "an artifact has two values for the same metric"
            raise ValueError(msg)
        return self

    def values(self) -> dict[str, dict[str, float]]:
        """Accuracy by artifact hash, then metric name."""
        found: dict[str, dict[str, float]] = {}
        for entry in self.entries:
            found.setdefault(entry.artifact, {})[entry.metric.value] = entry.value
        return found
