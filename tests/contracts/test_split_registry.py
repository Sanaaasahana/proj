"""Split registry: frozen, content-hashed splits and the leakage check (ADR 0018)."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from edgeforge.contracts import dump_document, load_document, load_file
from edgeforge.contracts.io import Format
from edgeforge.contracts.research import (
    DatasetSplit,
    DatasetSplits,
    SplitRegistry,
    SplitRole,
    assign_splits,
    find_leaks,
    hash_file,
    samples_digest,
    verify_files,
)

V1 = Path(__file__).resolve().parent.parent / "fixtures" / "contracts" / "v1"
FRACTIONS = {
    SplitRole.TRAIN: 0.5,
    SplitRole.CALIBRATION: 0.2,
    SplitRole.TUNING: 0.1,
    SplitRole.FINAL_TEST: 0.2,
}


def _hashes(count: int, prefix: str = "image") -> list[str]:
    return ["sha256:" + hashlib.sha256(f"{prefix}-{i}".encode()).hexdigest() for i in range(count)]


@pytest.fixture
def registry() -> SplitRegistry:
    return load_file(SplitRegistry, V1 / "split-registry.yaml")


@pytest.fixture
def registry_data(registry: SplitRegistry) -> dict[str, Any]:
    return registry.model_dump(mode="json")


@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_round_trip(registry: SplitRegistry, fmt: Format) -> None:
    text = dump_document(registry, fmt)
    again = load_document(SplitRegistry, text, fmt)
    assert again == registry
    assert dump_document(again, fmt) == text


def test_fixture_matches_its_recipe(registry: SplitRegistry) -> None:
    dataset = registry.dataset("toy-images")
    assert dataset is not None
    rebuilt = assign_splits(_hashes(10), FRACTIONS, salt="fixture-v1")
    assert tuple(rebuilt.values()) == dataset.splits
    assert [len(s.samples) for s in dataset.splits] == [5, 2, 1, 2]
    assert registry.holdouts.model_families == ("yolo",)


# -- leakage ---------------------------------------------------------------------------


def test_sample_in_two_splits_is_rejected(registry_data: dict[str, Any]) -> None:
    data = copy.deepcopy(registry_data)
    splits = data["datasets"][0]["splits"]
    leaked = splits[0]["samples"][0]
    final = next(s for s in splits if s["role"] == "final_test")
    final["samples"] = sorted([*final["samples"], leaked])
    final["digest"] = samples_digest(final["samples"])
    with pytest.raises(ValidationError, match=r"1 samples appear in more than one split"):
        SplitRegistry.model_validate(data)


def test_sample_in_two_datasets_is_rejected(registry_data: dict[str, Any]) -> None:
    data = copy.deepcopy(registry_data)
    first = data["datasets"][0]
    other = {
        "name": "other-images",
        "source": "a second dataset that reuses one image",
        "splits": [
            DatasetSplit.from_samples(
                SplitRole.CALIBRATION, [first["splits"][3]["samples"][0]]
            ).model_dump(mode="json")
        ],
    }
    data["datasets"].append(other)
    with pytest.raises(ValidationError, match="toy-images/final_test, other-images/calibration"):
        SplitRegistry.model_validate(data)


def test_find_leaks_reports_every_place() -> None:
    shared = _hashes(1, "shared")[0]
    registry = SplitRegistry.model_construct(
        schema_version=1,
        datasets=(
            DatasetSplits.model_construct(
                name="a",
                source="a",
                splits=(
                    DatasetSplit.from_samples(SplitRole.TRAIN, [shared, *_hashes(2, "a")]),
                    DatasetSplit.from_samples(SplitRole.FINAL_TEST, [shared]),
                ),
            ),
        ),
    )
    assert find_leaks(registry) == {shared: [("a", SplitRole.TRAIN), ("a", SplitRole.FINAL_TEST)]}


def test_many_leaks_are_summarised(registry_data: dict[str, Any]) -> None:
    data = copy.deepcopy(registry_data)
    train = data["datasets"][0]["splits"][0]
    copy_of_train = {**train, "role": "tuning"}
    data["datasets"][0]["splits"] = [train, copy_of_train]
    with pytest.raises(ValidationError, match="5 samples appear in more than one split"):
        SplitRegistry.model_validate(data)
    many = _hashes(8, "many")
    data["datasets"][0]["splits"] = [
        DatasetSplit.from_samples(SplitRole.TRAIN, many).model_dump(mode="json"),
        DatasetSplit.from_samples(SplitRole.TUNING, many).model_dump(mode="json"),
    ]
    with pytest.raises(ValidationError, match=r"8 samples .*\(and 3 more\)"):
        SplitRegistry.model_validate(data)


# -- frozen digests and structure ------------------------------------------------------


def test_edited_samples_break_the_digest(registry_data: dict[str, Any]) -> None:
    data = copy.deepcopy(registry_data)
    train = data["datasets"][0]["splits"][0]
    train["samples"] = sorted([*train["samples"][1:], _hashes(1, "new")[0]])
    with pytest.raises(ValidationError, match="does not match its samples"):
        SplitRegistry.model_validate(data)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda d: d["datasets"][0]["splits"][0]["samples"].reverse(), "must be sorted"),
        (
            lambda d: d["datasets"][0]["splits"][0]["samples"].append(
                d["datasets"][0]["splits"][0]["samples"][-1]
            ),
            "must not repeat",
        ),
        (lambda d: d["datasets"][0]["splits"].append(d["datasets"][0]["splits"][0]), "once"),
        (lambda d: d["datasets"].append(d["datasets"][0]), "dataset names must not repeat"),
        (lambda d: d["datasets"][0]["splits"][0].update(role="validation"), "role"),
        (lambda d: d["datasets"][0]["splits"][0].update(samples=[]), "samples"),
        (lambda d: d["datasets"][0].update(name="Bad Name"), "name"),
        (lambda d: d["holdouts"].update(devices=["pi", "pi"]), "must not repeat"),
        (lambda d: d["datasets"][0]["splits"][0]["samples"].__setitem__(0, "md5:x"), "samples"),
    ],
)
def test_invalid_registries(registry_data: dict[str, Any], mutate: Any, match: str) -> None:
    data = copy.deepcopy(registry_data)
    mutate(data)
    with pytest.raises(ValidationError, match=match):
        SplitRegistry.model_validate(data)


def test_empty_registry_is_valid() -> None:
    registry = SplitRegistry.model_validate({"schema_version": 1})
    assert registry.datasets == ()
    assert registry.holdouts.devices == ()


# -- assigning splits ------------------------------------------------------------------


def test_assignment_ignores_order_and_repeats() -> None:
    samples = _hashes(50)
    first = assign_splits(samples, FRACTIONS, salt="s")
    second = assign_splits([*reversed(samples), samples[0], samples[1]], FRACTIONS, salt="s")
    assert first == second
    assert [len(s.samples) for s in first.values()] == [25, 10, 5, 10]


def test_assignment_is_disjoint_and_complete() -> None:
    samples = _hashes(101)
    splits = assign_splits(samples, FRACTIONS, salt="s")
    seen = [h for split in splits.values() for h in split.samples]
    assert sorted(seen) == sorted(samples)
    assert sum(len(s.samples) for s in splits.values()) == 101


def test_salt_changes_assignment() -> None:
    samples = _hashes(50)
    assert assign_splits(samples, FRACTIONS, salt="a") != assign_splits(
        samples, FRACTIONS, salt="b"
    )


def test_adding_a_sample_moves_few_others() -> None:
    """Hash order keeps most samples where they were when the dataset grows a little."""
    samples = _hashes(200)
    before = assign_splits(samples, {SplitRole.TRAIN: 0.5, SplitRole.FINAL_TEST: 0.5}, salt="s")
    after = assign_splits(
        [*samples, *_hashes(1, "extra")],
        {SplitRole.TRAIN: 0.5, SplitRole.FINAL_TEST: 0.5},
        salt="s",
    )
    moved = set(before[SplitRole.TRAIN].samples) ^ set(after[SplitRole.TRAIN].samples)
    assert len(moved) <= 3


def test_every_split_gets_a_sample() -> None:
    splits = assign_splits(_hashes(4), FRACTIONS, salt="s")
    assert all(len(s.samples) == 1 for s in splits.values())


@pytest.mark.parametrize(
    ("samples", "fractions", "salt", "match"),
    [
        (_hashes(10), {}, "s", "at least one split"),
        (_hashes(10), {SplitRole.TRAIN: 0.5, SplitRole.FINAL_TEST: 0.4}, "s", "sum to 1"),
        (_hashes(10), {SplitRole.TRAIN: 1.5, SplitRole.FINAL_TEST: -0.5}, "s", r"\(0, 1\]"),
        (_hashes(10), {SplitRole.TRAIN: 1.0}, "", "salt"),
        (_hashes(3), FRACTIONS, "s", "cannot fill 4 splits"),
        (_hashes(1) * 5, FRACTIONS, "s", "1 distinct samples"),
    ],
)
def test_bad_assignment_arguments(
    samples: list[str], fractions: dict[SplitRole, float], salt: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        assign_splits(samples, fractions, salt=salt)


# -- files on disk ---------------------------------------------------------------------


def test_hash_file_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "big.bin"
    data = bytes(range(256)) * 9000  # larger than one read chunk
    path.write_bytes(data)
    assert hash_file(path) == "sha256:" + hashlib.sha256(data).hexdigest()


def test_verify_files(tmp_path: Path) -> None:
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.jpg"
        path.write_bytes(f"image-{i}".encode())
        paths.append(path)
    split = DatasetSplit.from_samples(SplitRole.FINAL_TEST, [hash_file(p) for p in paths])
    assert verify_files(split, paths) == []
    # Renaming keeps identity.
    renamed = tmp_path / "renamed.jpg"
    paths[0].rename(renamed)
    assert verify_files(split, [renamed, *paths[1:]]) == []
    # An edited file is both missing and extra.
    paths[1].write_bytes(b"edited")
    problems = verify_files(split, [renamed, *paths[1:]])
    assert len(problems) == 2
    assert problems[0].startswith("1 frozen samples are missing")
    assert problems[1].startswith("1 files are not in the frozen split")
    # A byte-identical copy is flagged.
    duplicate = tmp_path / "dup.jpg"
    duplicate.write_bytes(renamed.read_bytes())
    assert "duplicate" in verify_files(split, [renamed, duplicate, *paths[1:]])[0]


def test_committed_registry_is_valid_and_leak_free() -> None:
    """The real registry in docs/research loads, which runs the leakage check on it."""
    path = Path(__file__).parents[2] / "docs" / "research" / "split-registry.yaml"
    registry = load_file(SplitRegistry, path)
    assert registry.datasets, "the committed registry has no datasets"
    assert find_leaks(registry) == {}
