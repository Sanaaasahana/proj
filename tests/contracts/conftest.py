from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from edgeforge.contracts import BenchmarkManifest, BenchmarkResult, load_file

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "contracts"
V1 = FIXTURES / "v1"

# Pinned on purpose: if this changes, every stored result loses its link to its
# manifest. Changing it needs a schema version bump and a migration (ADR 0010).
V1_MANIFEST_HASH = "sha256:11029540952527f9ce304d7268561dd29605038044c3dd121461cbbe75b8563a"
"""conditions_hash() of the v1 fixture manifest under version 1; v1 results name it."""
V2_MANIFEST_HASH = "sha256:28c14ded21568f1231972dfe77fba28189107749891e0455bcd5bb1b2b800f94"
"""conditions_hash() of the same manifest after its upgrade to version 2."""


@pytest.fixture
def manifest() -> BenchmarkManifest:
    return load_file(BenchmarkManifest, V1 / "benchmark-manifest.yaml")


@pytest.fixture
def manifest_data(manifest: BenchmarkManifest) -> dict[str, Any]:
    return manifest.model_dump(mode="json")


@pytest.fixture
def measured_result() -> BenchmarkResult:
    return load_file(BenchmarkResult, V1 / "benchmark-result-measured.json")


@pytest.fixture
def measured_data(measured_result: BenchmarkResult) -> dict[str, Any]:
    return measured_result.model_dump(mode="json")


@pytest.fixture
def predicted_result() -> BenchmarkResult:
    return load_file(BenchmarkResult, V1 / "benchmark-result-predicted.yaml")


@pytest.fixture
def v1_manifest_hash() -> str:
    return V1_MANIFEST_HASH


@pytest.fixture
def manifest_hash() -> str:
    return V2_MANIFEST_HASH
