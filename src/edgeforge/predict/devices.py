"""Device features: the fingerprint plus microbenchmarks (protocol P2-H1, ADR 0040).

A device is described by what ``edgeforge device discover --bench`` reports, run three
times: CPU cores, memory, and the median over the runs of each microbenchmark (dense
float32 matrix multiply in GFLOP/s, memory copy in GB/s). Every run must come from the
same fingerprint, or the runs describe different machines.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from edgeforge.contracts.agent import DeviceFingerprint

MATMUL: Final = "matmul_f32"
COPY: Final = "memory_copy"


class DeviceProfileError(ValueError):
    """The discovery files do not describe one device with its microbenchmarks."""


@dataclass(frozen=True)
class DeviceProfile:
    """What the predictor knows about a device."""

    name: str
    fingerprint_id: str
    physical_cores: int
    logical_cores: int
    ram_bytes: int
    matmul_gflops: float
    copy_gbps: float
    runs: int

    def similarity_point(self) -> tuple[float, float]:
        """log10 of the two microbenchmarks: the space devices are compared in."""
        return (math.log10(self.matmul_gflops), math.log10(self.copy_gbps))

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "name": self.name,
            "fingerprint_id": self.fingerprint_id,
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "ram_bytes": self.ram_bytes,
            "matmul_gflops": self.matmul_gflops,
            "copy_gbps": self.copy_gbps,
            "runs": self.runs,
        }


def _median_of(benchmarks: object, name: str, source: str) -> float:
    if not isinstance(benchmarks, list):
        msg = f"{source}: no microbenchmarks (run edgeforge device discover --bench)"
        raise DeviceProfileError(msg)
    for item in benchmarks:
        if isinstance(item, dict) and item.get("name") == name:
            value = item.get("median")
            if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
                return float(value)
            msg = f"{source}: {name} has no positive median"
            raise DeviceProfileError(msg)
    msg = f"{source}: no {name} microbenchmark"
    raise DeviceProfileError(msg)


def profile_from_discoveries(name: str, documents: Sequence[tuple[str, Any]]) -> DeviceProfile:
    """One device's profile from its ``discover --bench`` outputs, given as (source, JSON)."""
    if not documents:
        msg = f"{name}: no discovery files"
        raise DeviceProfileError(msg)
    fingerprints: list[DeviceFingerprint] = []
    matmul: list[float] = []
    copy: list[float] = []
    for source, document in documents:
        if not isinstance(document, dict):
            msg = f"{source}: not a discovery document"
            raise DeviceProfileError(msg)
        try:
            fingerprints.append(DeviceFingerprint.model_validate(document.get("fingerprint")))
        except ValidationError as exc:
            msg = f"{source}: invalid fingerprint: {exc.errors()[0]['msg']}"
            raise DeviceProfileError(msg) from exc
        matmul.append(_median_of(document.get("microbenchmarks"), MATMUL, source))
        copy.append(_median_of(document.get("microbenchmarks"), COPY, source))
    ids = {f.fingerprint_id for f in fingerprints}
    if len(ids) != 1:
        msg = f"{name}: the discovery files come from {len(ids)} different fingerprints"
        raise DeviceProfileError(msg)
    first = fingerprints[0]
    return DeviceProfile(
        name=name,
        fingerprint_id=first.fingerprint_id,
        physical_cores=first.cpu.physical_cores,
        logical_cores=first.cpu.logical_cores,
        ram_bytes=first.ram_bytes,
        matmul_gflops=statistics.median(matmul),
        copy_gbps=statistics.median(copy),
        runs=len(documents),
    )


def load_profile(name: str, paths: Sequence[Path]) -> DeviceProfile:
    """Read ``discover --bench`` JSON files (UTF-8 or UTF-16, as PowerShell writes them)."""
    documents = []
    for path in paths:
        try:
            raw = path.read_bytes()
        except OSError as exc:
            msg = f"cannot read {path}: {exc}"
            raise DeviceProfileError(msg) from exc
        text = (
            raw.decode("utf-16")
            if raw[:2] in (b"\xff\xfe", b"\xfe\xff")
            else raw.decode("utf-8-sig")
        )
        try:
            documents.append((str(path), json.loads(text)))
        except json.JSONDecodeError as exc:
            msg = f"{path}: not JSON ({exc})"
            raise DeviceProfileError(msg) from exc
    return profile_from_discoveries(name, documents)


def nearest_device(
    target: DeviceProfile, candidates: Sequence[DeviceProfile]
) -> DeviceProfile | None:
    """The candidate closest to ``target`` in microbenchmark space (ties: by name)."""
    others = [c for c in candidates if c.name != target.name]
    if not others:
        return None
    point = target.similarity_point()
    return min(others, key=lambda c: (math.dist(point, c.similarity_point()), c.name))
