"""`edgeforge eval coco` and `edgeforge data freeze-coco`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import edgeforge.zoo
from edgeforge.cli import main
from edgeforge.contracts.io import load_file
from edgeforge.contracts.research import SplitRegistry
from edgeforge.contracts.zoo import LabelSet, ModelEntry, ModelRegistry
from tests.eval.helpers import fake_entry, fake_model, write_dataset


@pytest.fixture
def fake_zoo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    model = fake_model(tmp_path / "fake.onnx")
    entry, labels = fake_entry(model)
    registry = ModelRegistry(
        schema_version=1, label_sets=(LabelSet(id="pets", names=labels),), models=(entry,)
    )
    monkeypatch.setattr(edgeforge.zoo, "load_registry", lambda: registry)

    def fetch(found: ModelEntry, cache_dir: Path) -> Path:
        assert found == entry
        return model

    monkeypatch.setattr(edgeforge.zoo, "fetch_model", fetch)
    return tmp_path


def test_freeze_then_evaluate_a_split(fake_zoo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    images, annotations = write_dataset(fake_zoo / "coco", count=6)
    registry = fake_zoo / "split-registry.yaml"
    common = ["--images", str(images), "--annotations", str(annotations)]
    code = main(
        [
            "data",
            "freeze-coco",
            *common,
            "--name",
            "toy-coco",
            "--salt",
            "s1",
            "--source",
            "synthetic test images",
            "--fractions",
            "tuning=0.5,final_test=0.5",
            "--registry",
            str(registry),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "toy-coco/final_test: 3 images" in out
    stored = load_file(SplitRegistry, registry).dataset("toy-coco")
    assert stored is not None
    assert stored.source.startswith("synthetic test images (annotations sha256:")

    report_path = fake_zoo / "eval.json"
    split = ["--split-registry", str(registry), "--split", "toy-coco/final_test"]
    code = main(["eval", "coco", "fake", *common, *split, "--out", str(report_path)])
    captured = capsys.readouterr()
    assert code == 0, captured.err
    report = json.loads(captured.out)
    assert report == json.loads(report_path.read_text(encoding="utf-8"))
    assert report["images"] == 3
    assert report["split"] == "toy-coco/final_test"
    assert report["stats"]["ap"] == pytest.approx(1.0)
    assert "3/3 images" in captured.err


def test_eval_argument_errors(fake_zoo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    images, annotations = write_dataset(fake_zoo / "coco")
    common = ["--images", str(images), "--annotations", str(annotations)]
    assert main(["eval", "coco", "nope", *common]) == 1
    assert "unknown model nope" in capsys.readouterr().err
    assert main(["eval", "coco", "fake", *common, "--split", "a/final_test"]) == 1
    assert "go together" in capsys.readouterr().err
    registry = fake_zoo / "empty.yaml"
    registry.write_text("schema_version: 1\n", encoding="utf-8")
    split = ["--split-registry", str(registry), "--split", "a/final_test"]
    assert main(["eval", "coco", "fake", *common, *split]) == 1
    assert "no split a/final_test" in capsys.readouterr().err
    assert (
        main(
            [
                "eval",
                "coco",
                "fake",
                *common,
                "--split-registry",
                str(registry),
                "--split",
                "a/bogus",
            ]
        )
        == 1
    )
    assert "error:" in capsys.readouterr().err


def test_freeze_errors_are_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    images, annotations = write_dataset(tmp_path / "coco")
    args = [
        "data",
        "freeze-coco",
        "--images",
        str(images),
        "--annotations",
        str(annotations),
        "--name",
        "x",
        "--salt",
        "s",
        "--source",
        "y",
        "--registry",
        str(tmp_path / "r.yaml"),
    ]
    assert main([*args, "--fractions", "tuning=2"]) == 1
    assert "error:" in capsys.readouterr().err
