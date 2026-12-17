"""Configuration keys and the frozen P1-H1 splits (protocol P1-H1)."""

from __future__ import annotations

from pathlib import Path

from edgeforge.contracts.io import load_file
from edgeforge.contracts.research import SplitRegistry, SplitRole
from edgeforge.research.configurations import (
    H1_DATASET,
    Configuration,
    configuration_key,
    h1_configurations,
    h1_splits,
    manifest_configuration,
)
from edgeforge.zoo import load_registry
from tests.benchmark.models import manifest_for, relu_model

REGISTRY = Path(__file__).parents[2] / "docs" / "research" / "split-registry.yaml"
TRAINING_MODELS = ("yolox-nano", "yolox-tiny", "yolox-s")


def test_keys_are_stable_and_distinct() -> None:
    key = configuration_key("yolox-nano", "onnxruntime", "cpu", "fp32", 4)
    assert key == configuration_key("yolox-nano", "onnxruntime", "CPU", "fp32", 4)
    assert key != configuration_key("yolox-nano", "onnxruntime", "CPU", "fp32", None)
    assert key != configuration_key("yolox-tiny", "onnxruntime", "CPU", "fp32", 4)
    configs = h1_configurations(TRAINING_MODELS)
    assert len(configs) == 69  # 23 per model
    assert len({c.key for c in configs}) == len(configs)
    # Pinned, so a change to the key definition cannot pass silently.
    assert key == "sha256:1e36a459e15f8e8f1ca1bc8471e1221774277da94aa53a3eb4f0e8683aa54aab"


def test_committed_registry_holds_the_p1_h1_splits_and_holdouts() -> None:
    registry = load_file(SplitRegistry, REGISTRY)
    dataset = registry.dataset(H1_DATASET)
    assert dataset == h1_splits(TRAINING_MODELS)
    assert {s.role: len(s.samples) for s in dataset.splits} == {
        SplitRole.TRAIN: 41,
        SplitRole.CALIBRATION: 14,
        SplitRole.FINAL_TEST: 14,
    }
    assert registry.holdouts.model_families == ("nanodet-plus",)
    assert registry.holdouts.devices == ("laptop-i5-1135g7", "raspberry-pi", "rtx5080-box")
    families = {m.id: m.family.lower() for m in load_registry().models}
    assert {families[m] for m in TRAINING_MODELS} == {"yolox"}
    held_out = [m for m, family in families.items() if family in registry.holdouts.model_families]
    assert sorted(held_out) == ["nanodet-plus-m-320", "nanodet-plus-m-416"]
    # No held-out configuration is in any split.
    split_keys = {k for s in dataset.splits for k in s.samples}
    assert not split_keys & {c.key for c in h1_configurations(held_out)}


def test_manifest_configuration(tmp_path: Path) -> None:
    manifest = manifest_for(relu_model(tmp_path / "m.onnx"))
    config = manifest_configuration(manifest, "yolox-nano")
    assert config == Configuration("yolox-nano", "onnxruntime", "CPU", "fp32", 1)
    assert config.key == configuration_key("yolox-nano", "onnxruntime", "CPU", "fp32", 1)
