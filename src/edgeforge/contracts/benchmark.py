"""Benchmark manifest and result contracts (schema version 2).

A :class:`BenchmarkManifest` records exactly how a measurement was taken: device,
runtime, model variant, measurement protocol and the metrics requested. A
:class:`BenchmarkResult` records what came out of one manifest, tagged as measured,
predicted or simulated (ADR 0012). Results are only comparable when their manifests'
:meth:`~BenchmarkManifest.conditions_hash` values match, or differ only in the variable
under test.

Version 2 (ADR 0017) adds p99 and end-to-end latency with a per-stage breakdown,
accelerator memory, thermal sampling with throttling detection and background-load
profiles. A metric that was requested but could not be measured is recorded as
:class:`NotMeasured`, never as zero. Version 1 documents upgrade automatically
(:func:`upgrade_manifest_v1`, :func:`upgrade_result_v1`). Frozen at the end of Phase 1
(ADR 0010).
"""

from __future__ import annotations

from enum import StrEnum
from statistics import median
from typing import Annotated, Any, Literal, Self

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

MANIFEST_SCHEMA_VERSION = 2
RESULT_SCHEMA_VERSION = 2

MIN_RUNS_FOR_P99 = 100
"""A p99 from fewer timed runs is just the maximum, so it is refused."""

TensorName = Annotated[str, StringConstraints(min_length=1, max_length=256, strict=True)]


class Precision(StrEnum):
    """Numeric precision of the model variant under test."""

    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"


class Metric(StrEnum):
    """A quantity a benchmark can report. Units are part of the name."""

    # Version 1. Latency here is model-only: one inference call on prepared tensors.
    LATENCY_MS_P50 = "latency_ms_p50"
    LATENCY_MS_P95 = "latency_ms_p95"
    THROUGHPUT_FPS = "throughput_fps"
    PEAK_RSS_MB = "peak_rss_mb"
    LOAD_TIME_MS = "load_time_ms"
    # Version 2.
    LATENCY_MS_P99 = "latency_ms_p99"
    E2E_LATENCY_MS_P50 = "e2e_latency_ms_p50"
    """End to end: decode, preprocess, inference and postprocess of one sample."""
    E2E_LATENCY_MS_P95 = "e2e_latency_ms_p95"
    E2E_LATENCY_MS_P99 = "e2e_latency_ms_p99"
    DECODE_MS_P50 = "decode_ms_p50"
    DECODE_MS_P95 = "decode_ms_p95"
    DECODE_MS_P99 = "decode_ms_p99"
    PREPROCESS_MS_P50 = "preprocess_ms_p50"
    PREPROCESS_MS_P95 = "preprocess_ms_p95"
    PREPROCESS_MS_P99 = "preprocess_ms_p99"
    POSTPROCESS_MS_P50 = "postprocess_ms_p50"
    POSTPROCESS_MS_P95 = "postprocess_ms_p95"
    POSTPROCESS_MS_P99 = "postprocess_ms_p99"
    PEAK_ACCELERATOR_MEMORY_MB = "peak_accelerator_memory_mb"
    TEMPERATURE_C_MAX = "temperature_c_max"
    THROTTLED_TIME_FRACTION = "throttled_time_fraction"
    """Share of the measured time (0 to 1) during which the device reported throttling."""


P99_METRICS: frozenset[Metric] = frozenset(m for m in Metric if m.value.endswith("_p99"))
PIPELINE_METRICS: frozenset[Metric] = frozenset(
    m for m in Metric if m.value.startswith(("e2e_", "decode_", "preprocess_", "postprocess_"))
)
"""Metrics that time the whole pipeline, so they need real encoded samples."""
THERMAL_METRICS: frozenset[Metric] = frozenset(
    {Metric.TEMPERATURE_C_MAX, Metric.THROTTLED_TIME_FRACTION}
)
FRACTION_METRICS: frozenset[Metric] = frozenset({Metric.THROTTLED_TIME_FRACTION})
V1_METRICS: frozenset[Metric] = frozenset(
    {
        Metric.LATENCY_MS_P50,
        Metric.LATENCY_MS_P95,
        Metric.THROUGHPUT_FPS,
        Metric.PEAK_RSS_MB,
        Metric.LOAD_TIME_MS,
    }
)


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


class BackgroundLoad(ContractModel):
    """A deliberate concurrent workload run alongside the benchmark."""

    kind: Literal["cpu"] = Field(description="Busy-loop threads competing for the CPU.")
    threads: PositiveInt = Field(le=1024)
    duty_cycle: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False, strict=True)] = Field(
        default=1.0, description="Share of each period every load thread stays busy."
    )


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
    thermal_sample_interval_s: (
        Annotated[float, Field(gt=0, le=60, allow_inf_nan=False, strict=True)] | None
    ) = Field(
        default=None,
        description="Sample temperature, clocks and throttling this often; null: not sampled.",
    )
    background: BackgroundLoad | None = Field(
        default=None, description="Concurrent workload during the run; null: none started."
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

    schema_version: Literal[2] = Field(description="Version of this manifest format.")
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

    @model_validator(mode="after")
    def _protocol_supports_metrics(self) -> Self:
        requested = set(self.measured)
        protocol = self.protocol
        if requested & P99_METRICS and protocol.measured_runs < MIN_RUNS_FOR_P99:
            msg = (
                f"p99 metrics need at least {MIN_RUNS_FOR_P99} measured_runs per repeat, "
                f"got {protocol.measured_runs}"
            )
            raise ValueError(msg)
        if requested & PIPELINE_METRICS and not isinstance(protocol.input, DatasetInput):
            msg = "end-to-end and per-stage metrics need dataset input: random tensors skip decode"
            raise ValueError(msg)
        if requested & THERMAL_METRICS and protocol.thermal_sample_interval_s is None:
            msg = "thermal metrics need protocol.thermal_sample_interval_s"
            raise ValueError(msg)
        return self

    def conditions_hash(self) -> str:
        """Return the hash of everything that defines the measurement conditions.

        Provenance (EdgeForge version, commit, start time) is excluded, so repeated runs
        of the same conditions share a hash and can be grouped and compared.
        """
        conditions = self.model_dump(mode="json", exclude={"provenance"})
        return sha256_digest(canonical_json(conditions))

    def v1_conditions_hash(self) -> str | None:
        """The hash a version 1 manifest with these conditions had, or None.

        Version 1 results name their manifest by this hash. It exists only when the
        manifest uses nothing new in version 2; it is computed exactly as version 1 did.
        """
        protocol = self.protocol
        if (
            not set(self.measured) <= V1_METRICS
            or protocol.thermal_sample_interval_s is not None
            or protocol.background is not None
        ):
            return None
        conditions = self.model_dump(
            mode="json",
            exclude={
                "provenance": True,
                "protocol": {"thermal_sample_interval_s", "background"},
            },
        )
        conditions["schema_version"] = 1
        return sha256_digest(canonical_json(conditions))

    def answered_by(self, manifest_hash: str) -> bool:
        """True if a result naming ``manifest_hash`` answers this manifest."""
        return manifest_hash in {self.conditions_hash(), self.v1_conditions_hash()}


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


class NotMeasured(ContractModel):
    """A requested metric with no value, and why. Never stored as zero."""

    not_measured: Literal["unavailable", "unsupported", "failed"] = Field(
        description=(
            "unavailable: the device or driver does not expose it (e.g. accelerator memory "
            "on a CPU-only device); unsupported: the backend cannot measure it; failed: "
            "measuring it went wrong."
        )
    )
    detail: Annotated[str, StringConstraints(min_length=1, max_length=500, strict=True)] | None = (
        None
    )


MetricOutcome = MetricValue | NotMeasured


class Estimator(ContractModel):
    """The predictor or simulator that produced a non-measured result."""

    name: Identifier
    version: NonEmptyStr


class BenchmarkResult(ContractModel):
    """What one benchmark manifest produced."""

    schema_version: Literal[2] = Field(description="Version of this result format.")
    manifest_hash: Sha256Digest = Field(
        description=(
            "BenchmarkManifest.conditions_hash() of the manifest this result answers; "
            "results upgraded from version 1 keep the version 1 hash."
        )
    )
    kind: ResultKind
    metrics: dict[Metric, MetricOutcome] = Field(min_length=1)
    estimator: Estimator | None = Field(
        default=None, description="Required for predicted and simulated results; null otherwise."
    )
    created_at: UtcDatetime

    @model_validator(mode="after")
    def _fractions_within_one(self) -> Self:
        for metric in FRACTION_METRICS & set(self.metrics):
            outcome = self.metrics[metric]
            if isinstance(outcome, MetricValue):
                numbers = [outcome.value, *(outcome.repeat_values or ()), *(outcome.interval or ())]
                if max(numbers) > 1:
                    msg = f"{metric.value} is a fraction and must not exceed 1"
                    raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _kind_rules(self) -> Self:
        if self.kind is ResultKind.MEASURED:
            if self.estimator is not None:
                msg = "measured results must not name an estimator"
                raise ValueError(msg)
            values = {m: v for m, v in self.metrics.items() if isinstance(v, MetricValue)}
            if not values:
                msg = "a measured result needs at least one measured value; report a failure"
                raise ValueError(msg)
            for metric, value in values.items():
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
            for metric, outcome in self.metrics.items():
                if isinstance(outcome, NotMeasured):
                    msg = f"{self.kind.value} metric {metric.value} cannot be not_measured"
                    raise ValueError(msg)
                if outcome.repeat_values is not None:
                    msg = f"{self.kind.value} metric {metric.value} must not carry repeat_values"
                    raise ValueError(msg)
        return self

    def outcome(self, metric: Metric) -> MetricOutcome | None:
        """The metric's value or :class:`NotMeasured`; None if it was not requested.

        Readers should treat None as "not measured", never as zero.
        """
        return self.metrics.get(metric)


class ResultMismatchError(ValueError):
    """A result does not answer the manifest it is checked against."""


def check_result_matches_manifest(result: BenchmarkResult, manifest: BenchmarkManifest) -> None:
    """Raise :class:`ResultMismatchError` unless ``result`` answers ``manifest``.

    Checks the manifest hash; that a measured result reports exactly the requested
    metrics with one value per repeat; and that an estimate reports only requested
    metrics.
    """
    if not manifest.answered_by(result.manifest_hash):
        msg = f"result is for manifest {result.manifest_hash}, not {manifest.conditions_hash()}"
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
            if isinstance(value, NotMeasured):
                continue
            count = len(value.repeat_values or ())
            if count != repeats:
                msg = (
                    f"metric {metric.value} has {count} repeat values; "
                    f"the manifest asks for {repeats} repeats"
                )
                raise ResultMismatchError(msg)


def upgrade_manifest_v1(data: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a version 1 manifest document to version 2.

    Version 1 timed the model only, sampled no thermal data and started no background
    load, which is exactly what the version 2 defaults say; nothing is invented.
    """
    return {**data, "schema_version": 2}


def upgrade_result_v1(data: dict[str, Any]) -> dict[str, Any]:
    """Upgrade a version 1 result document to version 2.

    Its metric values keep their shape, and ``manifest_hash`` keeps the version 1 hash,
    which :meth:`BenchmarkManifest.answered_by` still recognises.
    """
    return {**data, "schema_version": 2}


def upgrade_manifest_document(data: object) -> object:
    """Upgrade an embedded manifest mapping to the current version; leave others alone."""
    if isinstance(data, dict) and data.get("schema_version") == 1:
        return upgrade_manifest_v1(data)
    return data


def upgrade_result_document(data: object) -> object:
    """Upgrade an embedded result mapping to the current version; leave others alone."""
    if isinstance(data, dict) and data.get("schema_version") == 1:
        return upgrade_result_v1(data)
    return data
