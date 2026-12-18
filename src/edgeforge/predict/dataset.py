"""Training and evaluation examples from collected protocol data (ADR 0040).

One example is one variant: a configuration measured on a named device, with the value
the protocol uses (the median over repeats of the attempt marked ``used``), and what the
sensitivity analyses need (noisy flag, background load, battery).
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from edgeforge.contracts.benchmark import BenchmarkManifest, BenchmarkResult, Metric, MetricValue
from edgeforge.contracts.research import SplitRole
from edgeforge.research.attempts import Attempt
from edgeforge.research.configurations import Configuration, h1_splits
from edgeforge.research.environment import PowerSource

if TYPE_CHECKING:
    from edgeforge.db.experiments import ExperimentStore
    from edgeforge.db.results import ResultStore

TARGETS: Final = (Metric.LATENCY_MS_P50, Metric.PEAK_RSS_MB)
BUSY_BACKGROUND_CPU: Final = 0.25
"""P2-H1: a variant is busy if any repeat's background CPU share exceeded this."""
H1_TRAINING_MODELS: Final = ("yolox-nano", "yolox-tiny", "yolox-s")
H1_HELD_OUT_MODELS: Final = ("nanodet-plus-m-320", "nanodet-plus-m-416")


class DatasetError(ValueError):
    """The stored data cannot be turned into examples."""


@dataclass(frozen=True)
class Example:
    """One measured variant."""

    configuration: Configuration
    device: str
    values: Mapping[Metric, float]
    """Measured values of the targets the result has (a target not measured is absent)."""
    noisy: bool = False
    busy: bool = False
    median_background_cpu: float = 0.0

    @property
    def model(self) -> str:
        """The curated model id."""
        return self.configuration.model

    def same_setup(self, other: Example) -> bool:
        """Same backend, device type, precision and threads (models and devices may differ)."""
        mine, theirs = self.configuration, other.configuration
        return (mine.backend, mine.device, mine.precision, mine.threads) == (
            theirs.backend,
            theirs.device,
            theirs.precision,
            theirs.threads,
        )


def device_type(device: str) -> str:
    """``GPU.0`` -> ``GPU``: configurations name device types, runtimes name devices."""
    return device.upper().split(".")[0].split(":")[0]


def example_from_records(
    attempt: Attempt, manifest: BenchmarkManifest, result: BenchmarkResult
) -> Example:
    """The example one used attempt and its stored result give."""
    configuration = Configuration(
        model=attempt.model,
        backend=manifest.runtime.backend,
        device=device_type(manifest.runtime.device),
        precision=manifest.model.precision.value,
        threads=manifest.runtime.threads,
    )
    if configuration.key != attempt.configuration_key:
        msg = (
            f"attempt {attempt.id} is for configuration {attempt.configuration_key}, but its "
            f"result's manifest describes {configuration.key}"
        )
        raise DatasetError(msg)
    values: dict[Metric, float] = {}
    for metric in TARGETS:
        outcome = result.metrics.get(metric)
        if isinstance(outcome, MetricValue) and outcome.value > 0:
            values[metric] = outcome.value
    loads = [e.background_cpu for e in attempt.environment]
    busy = any(
        e.background_cpu > BUSY_BACKGROUND_CPU or e.power is PowerSource.BATTERY
        for e in attempt.environment
    )
    return Example(
        configuration=configuration,
        device=attempt.device_name,
        values=values,
        noisy=attempt.noisy,
        busy=busy,
        median_background_cpu=statistics.median(loads) if loads else 0.0,
    )


def load_examples(
    experiments: ExperimentStore, results: ResultStore, protocol: str
) -> list[Example]:
    """Every settled variant of ``protocol``, one per configuration and device."""
    examples: list[Example] = []
    seen: set[tuple[str, str]] = set()
    for attempt in experiments.attempts(protocol):
        if not attempt.used or attempt.result_id is None:
            continue
        identity = (attempt.device_name, attempt.configuration_key)
        if identity in seen:
            msg = f"{attempt.device_name} has two used attempts for {attempt.configuration_key}"
            raise DatasetError(msg)
        seen.add(identity)
        manifest, result = results.get(attempt.result_id)
        examples.append(example_from_records(attempt, manifest, result))
    return examples


def configuration_roles(
    training_models: Iterable[str] = H1_TRAINING_MODELS,
) -> dict[str, SplitRole]:
    """The frozen split role of each training-family configuration key."""
    roles: dict[str, SplitRole] = {}
    for split in h1_splits(training_models).splits:
        for key in split.samples:
            roles[key] = split.role
    return roles


def select(
    examples: Sequence[Example],
    *,
    models: Iterable[str] | None = None,
    devices: Iterable[str] | None = None,
    roles: Iterable[SplitRole] | None = None,
    role_of: Mapping[str, SplitRole] | None = None,
) -> list[Example]:
    """The examples matching every filter given."""
    model_set = None if models is None else set(models)
    device_set = None if devices is None else set(devices)
    role_set = None if roles is None else set(roles)
    if role_set is not None and role_of is None:
        msg = "filtering by role needs role_of"
        raise ValueError(msg)
    chosen = []
    for example in examples:
        if model_set is not None and example.model not in model_set:
            continue
        if device_set is not None and example.device not in device_set:
            continue
        if role_set is not None and role_of is not None:
            role = role_of.get(example.configuration.key)
            if role not in role_set:
                continue
        chosen.append(example)
    return chosen


EXPORT_VERSION: Final = 1


def example_to_json(example: Example) -> dict[str, object]:
    """One example as plain JSON."""
    c = example.configuration
    return {
        "model": c.model,
        "backend": c.backend,
        "device_type": c.device,
        "precision": c.precision,
        "threads": c.threads,
        "configuration_key": c.key,
        "device": example.device,
        "values": {m.value: v for m, v in sorted(example.values.items())},
        "noisy": example.noisy,
        "busy": example.busy,
        "median_background_cpu": example.median_background_cpu,
    }


def example_from_json(data: Mapping[str, object]) -> Example:
    """The inverse of :func:`example_to_json`; checks the configuration key."""
    try:
        threads = data["threads"]
        configuration = Configuration(
            model=str(data["model"]),
            backend=str(data["backend"]),
            device=str(data["device_type"]),
            precision=str(data["precision"]),
            threads=None if threads is None else int(threads),  # type: ignore[call-overload]
        )
        values_data = data["values"]
        if not isinstance(values_data, Mapping):
            msg = "values must be an object"
            raise TypeError(msg)
        values = {Metric(k): float(v) for k, v in values_data.items()}
        example = Example(
            configuration=configuration,
            device=str(data["device"]),
            values=values,
            noisy=bool(data["noisy"]),
            busy=bool(data["busy"]),
            median_background_cpu=float(data["median_background_cpu"]),  # type: ignore[arg-type]
        )
    except (KeyError, TypeError, ValueError) as exc:
        msg = f"bad exported example: {exc}"
        raise DatasetError(msg) from exc
    if data.get("configuration_key") != configuration.key:
        msg = f"exported example's configuration key does not match {configuration}"
        raise DatasetError(msg)
    return example


def export_document(
    protocol: str, protocol_hash: str, examples: Sequence[Example]
) -> dict[str, object]:
    """Settled variants as a JSON document: to analyse them on a machine without the
    database (e.g. where compiled scikit-learn or SQLAlchemy extensions are blocked)."""
    return {
        "export_version": EXPORT_VERSION,
        "protocol": protocol,
        "protocol_hash": protocol_hash,
        "examples": [example_to_json(e) for e in examples],
    }


def read_export(document: object, protocol: str, protocol_hash: str) -> list[Example]:
    """Examples from an export of ``protocol``; refuses another protocol or version."""
    if not isinstance(document, Mapping):
        msg = "an export must be a JSON object"
        raise DatasetError(msg)
    if document.get("export_version") != EXPORT_VERSION:
        msg = f"unsupported export version {document.get('export_version')!r}"
        raise DatasetError(msg)
    if (document.get("protocol"), document.get("protocol_hash")) != (protocol, protocol_hash):
        msg = (
            f"the export is of {document.get('protocol')} ({document.get('protocol_hash')}), "
            f"not {protocol} ({protocol_hash})"
        )
        raise DatasetError(msg)
    rows = document.get("examples")
    if not isinstance(rows, list):
        msg = "an export must list examples"
        raise DatasetError(msg)
    examples = [example_from_json(row) for row in rows]
    seen = {(e.device, e.configuration.key) for e in examples}
    if len(seen) != len(examples):
        msg = "the export has a configuration twice on one device"
        raise DatasetError(msg)
    return examples
