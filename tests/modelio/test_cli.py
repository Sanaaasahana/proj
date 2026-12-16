"""``edgeforge models inspect`` and ``edgeforge models validate``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from edgeforge.cli import main
from tests.modelio.models import matmul_model, set_external
from tests.modelio.test_validate import _setup


def test_inspect_text_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = matmul_model(tmp_path / "m")
    assert main(["models", "inspect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "input x: float32 [N, 4]" in out
    assert "external data w.bin: 1 tensor(s), 48 bytes used" in out
    assert main(["models", "inspect", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outputs"][0]["name"] == "y"


def test_inspect_refusal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = matmul_model(tmp_path / "m")
    set_external(path, {"location": "../w.bin"})
    assert main(["models", "inspect", str(path)]) == 1
    assert "goes up a folder" in capsys.readouterr().err


def test_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    contract, model, samples = _setup(tmp_path)
    contract_path = tmp_path / "contract.yaml"
    contract_path.write_text(yaml.safe_dump(contract.model_dump(mode="json")), encoding="utf-8")
    args = ["models", "validate", str(contract_path), str(model)]
    assert main([*args, "--samples", str(samples)]) == 0
    assert "PASSED   golden dog.png" in capsys.readouterr().out
    # Without --samples the paths are relative to the contract's folder, where dog.png is not.
    assert main([*args, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is False
    assert "is not in" in report["findings"][-1]["detail"]


def test_validate_bad_inputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "contract.yaml"
    bad.write_text("schema_version: 1\n", encoding="utf-8")
    assert main(["models", "validate", str(bad), str(tmp_path / "m.onnx")]) == 1
    assert "ModelIOContract is invalid" in capsys.readouterr().err
    (tmp_path / "x").mkdir()
    contract, model, _ = _setup(tmp_path / "x")
    good = tmp_path / "good.yaml"
    good.write_text(yaml.safe_dump(contract.model_dump(mode="json")), encoding="utf-8")
    assert main(["models", "validate", str(good), str(model), "--backend", "tvm"]) == 1
    assert "no backend named 'tvm'" in capsys.readouterr().err
