from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from edgeforge.contracts import (
    ModelPassport,
    PassportReferenceError,
    check_passport_references,
    dump_document,
    load_document,
    load_file,
)
from edgeforge.contracts.io import Format

V1 = Path(__file__).resolve().parent.parent / "fixtures" / "contracts" / "v1"
A = "sha256:" + "1" * 64
B = "sha256:" + "2" * 64
C = "sha256:" + "3" * 64
BENCH = "sha256:11029540952527f9ce304d7268561dd29605038044c3dd121461cbbe75b8563a"


@pytest.fixture
def passport() -> ModelPassport:
    return load_file(ModelPassport, V1 / "model-passport.yaml")


@pytest.fixture
def data(passport: ModelPassport) -> dict[str, Any]:
    return passport.model_dump(mode="json")


def _with(data: dict[str, Any], path: str, value: object) -> dict[str, Any]:
    changed = copy.deepcopy(data)
    *parents, leaf = path.split(".")
    node: Any = changed
    for key in parents:
        node = node[int(key)] if key.isdigit() else node[key]
    if leaf.isdigit():
        node[int(leaf)] = value
    else:
        node[leaf] = value
    return changed


@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_round_trip(passport: ModelPassport, fmt: Format) -> None:
    text = dump_document(passport, fmt)
    again = load_document(ModelPassport, text, fmt)
    assert again == passport
    assert dump_document(again, fmt) == text


def test_fixture_values(passport: ModelPassport) -> None:
    assert passport.identity.name == "pallet-detector"
    assert passport.licence.redistribution_allowed is True
    assert [v.artifact for v in passport.variants] == [A, B, C]
    assert passport.inputs[0].shape == ("batch", 3, 640, 640)
    assert passport.generated.generated_at.isoformat() == "2026-12-15T08:30:00+00:00"


def test_benchmark_references_resolve(passport: ModelPassport) -> None:
    check_passport_references(passport, lambda h: h == BENCH)


def test_unresolvable_benchmark_fails(passport: ModelPassport) -> None:
    with pytest.raises(PassportReferenceError, match="1 unknown benchmark"):
        check_passport_references(passport, lambda _h: False)


def test_no_benchmarks_is_valid(data: dict[str, Any]) -> None:
    passport = ModelPassport.model_validate(_with(data, "benchmarks", []))
    check_passport_references(passport, lambda _h: False)


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("licence.spdx_id", "Apache 2.0", "spdx_id"),
        ("licence.redistribution_allowed", "yes", "redistribution_allowed"),
        ("licence", {"spdx_id": "NOASSERTION", "redistribution_allowed": True}, "unknown licence"),
        ("source.url", "ftp://example.com/x", "url"),
        ("identity.task", "speech", "task"),
        ("architecture.parameter_count", 0, "parameter_count"),
        ("architecture.opset_imports", {}, "opset_imports"),
        (
            "architecture.operators",
            [{"domain": "", "op_type": "Conv", "count": 1}] * 2,
            "operators must be unique",
        ),
        (
            "architecture.operators",
            [{"domain": "com.microsoft", "op_type": "FusedConv", "count": 1}],
            "no opset import",
        ),
        ("inputs", [], "inputs"),
        ("inputs.0.shape", [0, 3], "shape"),
        ("inputs.0.shape", ["1batch", 3], "shape"),
        ("inputs.0.dtype", "float64", "dtype"),
        ("outputs.0.name", "images", "input and output names must be unique"),
        ("preprocessing.mean", [0.0, 0.0], "mean and std"),
        ("preprocessing.std", [1.0, 0.0, 1.0], "std"),
        ("preprocessing.color_order", "GRAY", "mean and std need 1"),
        ("preprocessing.layout", "CHW", "layout"),
        ("labels", [], "labels"),
        ("labels", ["pallet", "pallet"], "labels must be unique; repeated: pallet"),
        ("variants", [], "variants"),
        ("variants.1.artifact", A, "variant artifacts must be unique"),
        ("variants.1.derived_from", "sha256:" + "9" * 64, "unknown variant"),
        ("variants.0.derived_from", A, "derived from itself"),
        ("variants.0.derived_from", B, "cycle|original"),
        ("variants.0.size_bytes", 0, "size_bytes"),
        ("evaluations.0.variant", "sha256:" + "9" * 64, "unknown variant"),
        ("evaluations.0.metric", "top1_accuracy", "does not apply"),
        ("evaluations.0.value", 71, "value"),
        ("evaluations.1.variant", A, "evaluations .* must be unique"),
        ("benchmarks", [BENCH, BENCH], "benchmarks must be unique"),
        ("strengths", [""], "strengths"),
        ("generated.generated_at", "2026-12-15T08:30:00", "generated_at"),
        ("extra", 1, "Extra inputs"),
    ],
)
def test_invalid_passports_are_rejected(
    data: dict[str, Any], path: str, value: object, match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        ModelPassport.model_validate(_with(data, path, value))


def test_derivation_cycle_is_rejected(data: dict[str, Any]) -> None:
    # A is the only original; make B and C derive from each other, A stays original.
    changed = _with(data, "variants.1.derived_from", C)
    changed = _with(changed, "variants.2.derived_from", B)
    with pytest.raises(ValidationError, match="cycle"):
        ModelPassport.model_validate(changed)


def test_unknown_licence_without_redistribution_is_valid(data: dict[str, Any]) -> None:
    changed = _with(data, "licence", {"spdx_id": "NOASSERTION", "redistribution_allowed": False})
    assert ModelPassport.model_validate(changed).licence.spdx_id == "NOASSERTION"


@pytest.mark.parametrize(
    "spdx", ["MIT", "GPL-3.0-or-later", "LicenseRef-vendor-eula", "BSD-3-Clause"]
)
def test_valid_spdx_ids(data: dict[str, Any], spdx: str) -> None:
    assert ModelPassport.model_validate(_with(data, "licence.spdx_id", spdx))


def test_grayscale_preprocessing(data: dict[str, Any]) -> None:
    changed = _with(data, "preprocessing.color_order", "GRAY")
    changed = _with(changed, "preprocessing.mean", [0.5])
    changed = _with(changed, "preprocessing.std", [0.25])
    assert ModelPassport.model_validate(changed).preprocessing.mean == (0.5,)
