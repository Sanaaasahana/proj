"""Benchmark configurations as split-registry samples (protocol P1-H1).

A configuration is one way to run a curated model: backend, device type, precision and
thread count. Its key is the SHA-256 of that description, so it is known before anything
is measured and is the same on every device. The split registry splits configuration
keys like any other samples, which fixes which measurements may train a predictor and
which are kept for the final test, before any data exists.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final

from edgeforge.contracts._base import canonical_json, sha256_digest
from edgeforge.contracts.benchmark import BenchmarkManifest
from edgeforge.contracts.research import DatasetSplit, DatasetSplits, SplitRole, assign_splits

H1_CPU_THREADS: Final = (1, 2, 4)
"""Thread counts of CPU configurations; at most 4, half the laptop's logical cores."""
H1_SPACE: Final[tuple[tuple[str, str, tuple[str, ...], tuple[int | None, ...]], ...]] = (
    ("onnxruntime", "CPU", ("fp32", "int8"), H1_CPU_THREADS),
    ("openvino", "CPU", ("fp32", "fp16", "int8"), H1_CPU_THREADS),
    ("openvino", "GPU", ("fp32", "fp16", "int8"), (None,)),
    ("onnxruntime-cuda", "GPU", ("fp32", "fp16"), (None,)),
    ("onnxruntime-tensorrt", "GPU", ("fp32", "fp16", "int8"), (None,)),
)
"""Every (backend, device type, precisions, thread counts) protocol P1-H1 measures.
GPU configurations leave threads to the runtime (None). A device measures the subset
its backends offer."""
H1_DATASET: Final = "h1-configurations"
H1_SALT: Final = "P1-H1 2026-12-17"
H1_FRACTIONS: Final[Mapping[SplitRole, float]] = {
    SplitRole.TRAIN: 0.6,
    SplitRole.CALIBRATION: 0.2,
    SplitRole.FINAL_TEST: 0.2,
}


@dataclass(frozen=True, order=True)
class Configuration:
    """One way to run one curated model."""

    model: str
    backend: str
    device: str
    precision: str
    threads: int | None

    @property
    def key(self) -> str:
        """``sha256:`` of the canonical description; the split-registry sample."""
        return configuration_key(
            self.model, self.backend, self.device, self.precision, self.threads
        )


def configuration_key(
    model: str, backend: str, device: str, precision: str, threads: int | None
) -> str:
    """The configuration key: independent of files, devices and measurement."""
    description = {
        "model": model,
        "backend": backend,
        "device": device.upper(),
        "precision": precision,
        "threads": threads,
    }
    return sha256_digest(canonical_json(description))


def manifest_configuration(manifest: BenchmarkManifest, model: str) -> Configuration:
    """The configuration a measured manifest belongs to, given its curated model id."""
    return Configuration(
        model=model,
        backend=manifest.runtime.backend,
        device=manifest.runtime.device.upper(),
        precision=manifest.model.precision.value,
        threads=manifest.runtime.threads,
    )


def h1_configurations(models: Iterable[str]) -> list[Configuration]:
    """Every configuration of ``models`` in the P1-H1 space, sorted."""
    return sorted(
        Configuration(model, backend, device, precision, threads)
        for model in models
        for backend, device, precisions, thread_options in H1_SPACE
        for precision in precisions
        for threads in thread_options
    )


def h1_splits(training_models: Iterable[str]) -> DatasetSplits:
    """The frozen train / calibration / final_test split of the training families'
    configurations (held-out families are evaluation-only and are not split)."""
    keys = [c.key for c in h1_configurations(training_models)]
    splits: dict[SplitRole, DatasetSplit] = assign_splits(keys, H1_FRACTIONS, salt=H1_SALT)
    return DatasetSplits(
        name=H1_DATASET,
        source=(
            f"configuration keys of protocol P1-H1 (salt {H1_SALT!r}), "
            "edgeforge.research.configurations"
        ),
        splits=tuple(splits[role] for role in H1_FRACTIONS),
    )
