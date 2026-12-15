"""Benchmark manifest and result contracts (schema version 1, first draft).

A :class:`BenchmarkManifest` records exactly how a measurement was taken: device,
runtime, model variant, measurement protocol and the metrics requested. A
:class:`BenchmarkResult` records what came out of one manifest, tagged as measured,
predicted or simulated (ADR 0012). Results are only comparable when their manifests'
:meth:`~BenchmarkManifest.conditions_hash` values match, or differ only in the variable
under test.

This version is a first draft; it is frozen at the end of Phase 1 (ADR 0010).
"""

from __future__ import annotations

from enum import StrEnum
from statistics import median
from typing import Annotated, Literal, Self

from pydantic import Field, StringConstraints, field_validator, model_validator

from edgeforge.contracts._base import (
    ContractModel,
    FiniteNonNegativeFloat,
    FinitePositiveFloat,
    GitCommit,
    Identifier,
    NonEmptyStr,
    NonNegativeInt,
    PositiveInt,
    Sha256Digest,
    UtcDatetime,
    canonical_json,
    sha256_digest,
)

MANIFEST_SCHEMA_VERSION = 1
RESULT_SCHEMA_VERSION = 1

TensorName = Annotated[str, StringConstraints(min_length=1, max_length=256, strict=True)]


class Precision(StrEnum):
    """Numeric precision of the model variant under test."""

    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"


class Metric(StrEnum):
    """A quantity a benchmark can report. Units are part of the name."""

    LATENCY_MS_P50 = "latency_ms_p50"
    LATENCY_MS_P95 = "latency_ms_p95"
    THROUGHPUT_FPS = "throughput_fps"
    PEAK_RSS_MB = "peak_rss_mb"
    LOAD_TIME_MS = "load_time_ms"


class ResultKind(StrEnum):
    """Where a number came from. The three kinds are never mixed (ADR 0012)."""

    MEASURED = "measured"
    PREDICTED = "predicted"
    SIMULATED = "simulated"


class DeviceInfo(ContractModel):
    """The device a benchmark ran on, as identified by its fingerprint."""

    fingerprint_id: Sha256Digest = Field(
        description="Hash of the full device fingerprint recorded by the agent."
    )
    os: NonEmptyStr = Field(description="Operating system and version, e.g. 'Ubuntu 24.04'.")
    cpu: NonEmptyStr = Field(description="CPU model name as reported by the OS.")
    ram_gb: FinitePositiveFloat = Field(description="Installed RAM in GiB.")
    accelerator: NonEmptyStr | None = Field(
        default=None, description="Accelerator model, e.g. 'NVIDIA RTX 5080'; null for CPU-only."
    )


class RuntimeInfo(ContractModel):
    """The inference runtime and its settings."""

    backend: Identifier = Field(description="Backend adapter name, e.g. 'onnxruntime'.")
    version: NonEmptyStr = Field(description="Exact runtime version, e.g. '1.22.0'.")
    device: NonEmptyStr = Field(description="Runtime device string, e.g. 'CPU' or 'cuda:0'.")
    threads: PositiveInt | None = Field(
        default=None, description="Intra-op thread count; null means the runtime's default."
    )


class ModelInfo(ContractModel):
    """The model variant under test."""

    artifact: Sha256Digest = Field(description="Content hash of the exact model file run.")
    precision: Precision
    input_shapes: dict[TensorName, tuple[PositiveInt, ...]] = Field(
        min_length=1,
        description=(
            "Concrete shape of every model input, keyed by input name, batch dimension "
            "included. Benchmarks always run with static shapes."
        ),
    )

    @field_validator("input_shapes")
    @classmethod
    def _shapes_have_rank(cls, value: dict[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
        empty = sorted(name for name, shape in value.items() if not shape)
        if empty:
            msg = f"input shapes must have at least one dimension: {', '.join(empty)}"
            raise ValueError(msg)
        return value


class RandomInput(ContractModel):
    """Synthetic inputs drawn from a seeded random generator."""

    kind: Literal["random"]
    seed: NonNegativeInt = 0


class DatasetInput(ContractModel):
    """Inputs taken, in order, from a stored dataset artifact."""

    kind: Literal["dataset"]
    artifact: Sha256Digest = Field(description="Content hash of the input dataset archive.")
    sample_count: PositiveInt = Field(description="Number of samples used, from the start.")


InputSpec = Annotated[RandomInput | DatasetInput, Field(discriminator="kind")]


class MeasurementProtocol(ContractModel):
    """How runs are repeated and timed."""

    warmup_runs: NonNegativeInt = Field(description="Untimed runs before measurement starts.")
    measured_runs: PositiveInt = Field(description="Timed runs within one repeat.")
    repeats: PositiveInt = Field(
        description="Independent repeats, each in a fresh process, used to report spread."
    )
    concurrency: PositiveInt = Field(default=1, description="Requests in flight at once.")
    input: InputSpec = Field(
        default_factory=lambda: RandomInput(kind="random", seed=0),
        description="Where inputs come from; defaults to random data with seed 0.",
    )


class Provenance(ContractModel):
    """Who and what produced the manifest. Excluded from the conditions hash."""

    edgeforge_version: NonEmptyStr
    git_commit: GitCommit | None = Field(
        default=None, description="Commit of the EdgeForge checkout, when known."
    )
    started_at: UtcDatetime


class BenchmarkManifest(ContractModel):
    """Exactly how one benchmark measurement is taken."""

    schema_version: Literal[1] = Field(description="Version of this manifest format.")
    device: DeviceInfo
    runtime: RuntimeInfo
    model: ModelInfo
    protocol: MeasurementProtocol
    measured: tuple[Metric, ...] = Field(
        min_length=1, description="Metrics to report; stored sorted and without duplicates."
    )
    provenance: Provenance

    @field_validator("measured")
    @classmethod
    def _unique_sorted_metrics(cls, value: tuple[Metric, ...]) -> tuple[Metric, ...]:
        if len(set(value)) != len(value):
            msg = "measured metrics must not repeat"
            raise ValueError(msg)
        return tuple(sorted(value))

    def conditions_hash(self) -> str:
        """Return the hash of everything that defines the measurement conditions.

        Provenance (EdgeForge version, commit, start time) is excluded, so repeated runs
        of the same conditions share a hash and can be grouped and compared.
        """
        conditions = self.model_dump(mode="json", exclude={"provenance"})
        return sha256_digest(canonical_json(conditions))


Interval = tuple[FiniteNonNegativeFloat, FiniteNonNegativeFloat]


class MetricValue(ContractModel):
    """One reported metric value with its evidence of spread or uncertainty."""

    value: FiniteNonNegativeFloat = Field(
        description="Measured: median of repeat_values. Predicted or simulated: point estimate."
    )
    repeat_values: tuple[FiniteNonNegativeFloat, ...] | None = Field(
        default=None,
        description="Measured only: one value per repeat, in run order.",
    )
    interval: Interval | None = Field(
        default=None,
        description="Predicted or simulated only: [low, high] uncertainty interval.",
    )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.repeat_values is not None:
            if not self.repeat_values:
                msg = "repeat_values must not be empty"
                raise ValueError(msg)
            expected = median(self.repeat_values)
            if abs(self.value - expected) > 1e-9 * max(1.0, abs(expected)):
                msg = f"value {self.value} must equal the median of repeat_values ({expected})"
                raise ValueError(msg)
        if self.interval is not None:
            low, high = self.interval
            if not low <= self.value <= high:
                msg = f"interval [{low}, {high}] must contain value {self.value}"
                raise ValueError(msg)
        return self


class Estimator(ContractModel):
    """The predictor or simulator that produced a non-measured result."""

    name: Identifier
    version: NonEmptyStr


class BenchmarkResult(ContractModel):
    """What one benchmark manifest produced."""

    schema_version: Literal[1] = Field(description="Version of this result format.")
    manifest_hash: Sha256Digest = Field(
        description="BenchmarkManifest.conditions_hash() of the manifest this result answers."
    )
    kind: ResultKind
    metrics: dict[Metric, MetricValue] = Field(min_length=1)
    estimator: Estimator | None = Field(
        default=None, description="Required for predicted and simulated results; null otherwise."
    )
    created_at: UtcDatetime

    @model_validator(mode="after")
    def _kind_rules(self) -> Self:
        if self.kind is ResultKind.MEASURED:
            if self.estimator is not None:
                msg = "measured results must not name an estimator"
                raise ValueError(msg)
            for metric, value in self.metrics.items():
                if value.repeat_values is None:
                    msg = f"measured metric {metric.value} needs repeat_values to show spread"
                    raise ValueError(msg)
                if value.interval is not None:
                    msg = f"measured metric {metric.value} must not carry an interval"
                    raise ValueError(msg)
        else:
            if self.estimator is None:
                msg = f"{self.kind.value} results must name their estimator"
                raise ValueError(msg)
            for metric, value in self.metrics.items():
                if value.repeat_values is not None:
                    msg = f"{self.kind.value} metric {metric.value} must not carry repeat_values"
                    raise ValueError(msg)
        return self


class ResultMismatchError(ValueError):
    """A result does not answer the manifest it is checked against."""


def check_result_matches_manifest(result: BenchmarkResult, manifest: BenchmarkManifest) -> None:
    """Raise :class:`ResultMismatchError` unless ``result`` answers ``manifest``.

    Checks the manifest hash; that a measured result reports exactly the requested
    metrics with one value per repeat; and that an estimate reports only requested
    metrics.
    """
    expected_hash = manifest.conditions_hash()
    if result.manifest_hash != expected_hash:
        msg = f"result is for manifest {result.manifest_hash}, not {expected_hash}"
        raise ResultMismatchError(msg)
    requested = set(manifest.measured)
    reported = set(result.metrics)
    extra = sorted(m.value for m in reported - requested)
    if extra:
        msg = f"result reports metrics the manifest did not request: {', '.join(extra)}"
        raise ResultMismatchError(msg)
    if result.kind is ResultKind.MEASURED:
        missing = sorted(m.value for m in requested - reported)
        if missing:
            msg = f"measured result is missing requested metrics: {', '.join(missing)}"
            raise ResultMismatchError(msg)
        repeats = manifest.protocol.repeats
        for metric, value in result.metrics.items():
            count = len(value.repeat_values or ())
            if count != repeats:
                msg = (
                    f"metric {metric.value} has {count} repeat values; "
                    f"the manifest asks for {repeats} repeats"
                )
                raise ResultMismatchError(msg)
