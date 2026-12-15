"""Split registry: frozen dataset splits and hardware/model-family holdouts (ADR 0018).

The research methodology requires every dataset to be split into disjoint training,
calibration, tuning and final-test sets, each frozen by content hash, and a registry of
held-out devices and model families committed before any predictor is trained.

A sample is identified by the SHA-256 of its file bytes, so renaming or moving a file
does not change its identity, and two byte-identical files are the same sample. Each
split stores its sorted sample hashes and a digest over them; loading a registry
verifies every digest and fails if any sample appears in more than one split of any
dataset (the leakage check).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from edgeforge.contracts._base import (
    ContractModel,
    Identifier,
    NonEmptyStr,
    Sha256Digest,
    canonical_json,
    sha256_digest,
)

SPLIT_REGISTRY_SCHEMA_VERSION = 1
_CHUNK = 1024 * 1024


class SplitRole(StrEnum):
    """What a split may be used for. Only ``final_test`` feeds reported results."""

    TRAIN = "train"
    CALIBRATION = "calibration"
    TUNING = "tuning"
    FINAL_TEST = "final_test"


def samples_digest(samples: Iterable[str]) -> str:
    """Digest of a set of sample hashes; independent of their order."""
    return sha256_digest(canonical_json(sorted(samples)))


class DatasetSplit(ContractModel):
    """One frozen split: its sample hashes, sorted, and their digest."""

    role: SplitRole
    samples: tuple[Sha256Digest, ...] = Field(
        min_length=1, description="SHA-256 of each sample file's bytes, sorted, no repeats."
    )
    digest: Sha256Digest = Field(description="samples_digest(samples); detects edits.")

    @field_validator("samples")
    @classmethod
    def _sorted_unique(cls, samples: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(samples)) != len(samples):
            msg = "samples must not repeat"
            raise ValueError(msg)
        if list(samples) != sorted(samples):
            msg = "samples must be sorted"
            raise ValueError(msg)
        return samples

    @model_validator(mode="after")
    def _digest_matches(self) -> Self:
        expected = samples_digest(self.samples)
        if self.digest != expected:
            msg = f"{self.role.value} digest {self.digest} does not match its samples ({expected})"
            raise ValueError(msg)
        return self

    @classmethod
    def from_samples(cls, role: SplitRole, samples: Iterable[str]) -> DatasetSplit:
        """Build a split from sample hashes in any order; repeats collapse to one."""
        unique = sorted(set(samples))
        return cls(role=role, samples=tuple(unique), digest=samples_digest(unique))


class DatasetSplits(ContractModel):
    """The frozen splits of one dataset."""

    name: Identifier = Field(description="e.g. 'coco-val2017-subset-a'.")
    source: NonEmptyStr = Field(description="Where the samples come from, e.g. 'COCO val2017'.")
    splits: tuple[DatasetSplit, ...] = Field(min_length=1)

    @field_validator("splits")
    @classmethod
    def _roles_unique(cls, splits: tuple[DatasetSplit, ...]) -> tuple[DatasetSplit, ...]:
        roles = [split.role for split in splits]
        if len(set(roles)) != len(roles):
            msg = "each role may appear only once per dataset"
            raise ValueError(msg)
        return splits

    def split(self, role: SplitRole) -> DatasetSplit | None:
        """The split with ``role``, or None if this dataset has none."""
        return next((s for s in self.splits if s.role is role), None)


class Holdouts(ContractModel):
    """What is held out of training, fixed before any predictor is trained."""

    devices: tuple[NonEmptyStr, ...] = Field(
        default=(),
        description="Devices evaluated leave-one-out: each is held out of training in turn.",
    )
    model_families: tuple[Identifier, ...] = Field(
        default=(), description="Model families never used for training, only for evaluation."
    )

    @field_validator("devices", "model_families")
    @classmethod
    def _unique(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(values)) != len(values):
            msg = "entries must not repeat"
            raise ValueError(msg)
        return values


class SplitRegistry(ContractModel):
    """Every frozen dataset split and holdout used by EdgeForge's experiments."""

    schema_version: Literal[1]
    datasets: tuple[DatasetSplits, ...] = ()
    holdouts: Holdouts = Field(default_factory=Holdouts)

    @model_validator(mode="after")
    def _no_leakage(self) -> Self:
        names = [dataset.name for dataset in self.datasets]
        if len(set(names)) != len(names):
            msg = "dataset names must not repeat"
            raise ValueError(msg)
        leaks = find_leaks(self)
        if leaks:
            shown = "; ".join(
                f"{sample} in {', '.join(f'{d}/{r.value}' for d, r in places)}"
                for sample, places in sorted(leaks.items())[:5]
            )
            more = f" (and {len(leaks) - 5} more)" if len(leaks) > 5 else ""  # noqa: PLR2004
            msg = f"{len(leaks)} samples appear in more than one split: {shown}{more}"
            raise ValueError(msg)
        return self

    def dataset(self, name: str) -> DatasetSplits | None:
        """The dataset called ``name``, or None."""
        return next((d for d in self.datasets if d.name == name), None)


def find_leaks(registry: SplitRegistry) -> dict[str, list[tuple[str, SplitRole]]]:
    """Samples that appear in more than one (dataset, split), with where they appear."""
    seen: dict[str, list[tuple[str, SplitRole]]] = {}
    for dataset in registry.datasets:
        for split in dataset.splits:
            for sample in split.samples:
                seen.setdefault(sample, []).append((dataset.name, split.role))
    return {sample: places for sample, places in seen.items() if len(places) > 1}


def hash_file(path: Path) -> str:
    """``sha256:<hex>`` of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def assign_splits(
    samples: Iterable[str], fractions: Mapping[SplitRole, float], *, salt: str
) -> dict[SplitRole, DatasetSplit]:
    """Split sample hashes deterministically into disjoint splits.

    Each sample's place is decided by the SHA-256 of ``salt`` and its own hash, so the
    result does not depend on the order samples are listed in, and identical files land
    in the same split. Counts follow ``fractions`` (which must sum to 1), rounded so
    they add up exactly; every split gets at least one sample.
    """
    if not fractions:
        msg = "fractions must name at least one split"
        raise ValueError(msg)
    if any(not 0 < f <= 1 for f in fractions.values()):
        msg = "every fraction must be in (0, 1]"
        raise ValueError(msg)
    if abs(sum(fractions.values()) - 1) > 1e-9:  # noqa: PLR2004
        msg = f"fractions must sum to 1, not {sum(fractions.values())}"
        raise ValueError(msg)
    if not salt:
        msg = "salt must not be empty: it is what makes a split reproducible"
        raise ValueError(msg)
    unique = sorted(set(samples))
    roles = [role for role in SplitRole if role in fractions]
    if len(unique) < len(roles):
        msg = f"{len(unique)} distinct samples cannot fill {len(roles)} splits"
        raise ValueError(msg)
    counts = _apportion(len(unique), [fractions[role] for role in roles])
    ordered = sorted(unique, key=lambda s: hashlib.sha256(f"{salt}\0{s}".encode()).digest())
    result: dict[SplitRole, DatasetSplit] = {}
    start = 0
    for role, count in zip(roles, counts, strict=True):
        result[role] = DatasetSplit.from_samples(role, ordered[start : start + count])
        start += count
    return result


def _apportion(total: int, fractions: Sequence[float]) -> list[int]:
    """Largest-remainder rounding, with every share at least 1."""
    exact = [total * f for f in fractions]
    counts = [max(1, int(x)) for x in exact]
    # Hand out what is left by largest remainder; take back extra from the largest.
    while sum(counts) < total:
        index = max(range(len(counts)), key=lambda i: (exact[i] - counts[i], -i))
        counts[index] += 1
    while sum(counts) > total:
        shrinkable = [i for i in range(len(counts)) if counts[i] > 1]
        if not shrinkable:
            msg = "cannot give every split a sample"
            raise ValueError(msg)
        index = max(shrinkable, key=lambda i: (counts[i] - exact[i], -i))
        counts[index] -= 1
    return counts


def verify_files(split: DatasetSplit, paths: Iterable[Path]) -> list[str]:
    """Problems found comparing ``paths`` on disk with a frozen split; empty if none."""
    hashes = [hash_file(path) for path in paths]
    problems = []
    on_disk = set(hashes)
    if len(on_disk) != len(hashes):
        problems.append(f"{len(hashes) - len(on_disk)} files duplicate another file's content")
    missing = sorted(set(split.samples) - on_disk)
    extra = sorted(on_disk - set(split.samples))
    if missing:
        problems.append(f"{len(missing)} frozen samples are missing, e.g. {missing[0]}")
    if extra:
        problems.append(f"{len(extra)} files are not in the frozen split, e.g. {extra[0]}")
    return problems
