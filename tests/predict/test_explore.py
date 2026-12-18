"""The exploratory within-device analysis (ADR 0044): what it reads, and its labelling."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from edgeforge.cli import main
from edgeforge.contracts.research import SplitRole
from edgeforge.predict.dataset import H1_TRAINING_MODELS, configuration_roles
from edgeforge.predict.explore import (
    ANALYSIS,
    LEAVE_ONE_MODEL_OUT,
    SPLIT,
    STATEMENT,
    explore_within_device,
    within_device_settings,
)
from edgeforge.predict.model import PredictError
from tests.predict.test_model import DEVICES, FAST_GRID, MODELS, _examples

LAPTOP = "laptop-i5-1135g7"
ALLOWED = {SplitRole.TRAIN, SplitRole.CALIBRATION}


def test_settings_read_only_train_and_calibration_of_the_family_on_one_device() -> None:
    roles = configuration_roles()
    examples = _examples()
    settings = within_device_settings(examples, roles, LAPTOP)
    assert [s.name for s in settings] == [
        SPLIT,
        *(f"{LEAVE_ONE_MODEL_OUT}:{m}" for m in H1_TRAINING_MODELS),
    ]
    for setting in settings:
        assert setting.calibration == ()
        for example in (*setting.train, *setting.evaluate):
            assert example.device == LAPTOP
            assert example.model in H1_TRAINING_MODELS
            assert roles[example.configuration.key] in ALLOWED
    split = settings[0]
    assert {roles[e.configuration.key] for e in split.train} == {SplitRole.TRAIN}
    assert {roles[e.configuration.key] for e in split.evaluate} == {SplitRole.CALIBRATION}
    for setting, model in zip(settings[1:], H1_TRAINING_MODELS, strict=True):
        assert {e.model for e in setting.evaluate} == {model}
        assert model not in {e.model for e in setting.train}
    final = [e for e in examples if roles.get(e.configuration.key) is SplitRole.FINAL_TEST]
    assert final  # the synthetic data has final_test variants, and none was read


def test_report_is_labelled_and_excludes_noisy_variants() -> None:
    examples = _examples()
    noisy = {id(e) for e in examples[::7]}
    marked = [dataclasses.replace(e, noisy=id(e) in noisy) for e in examples]
    report = explore_within_device(
        marked, configuration_roles(), MODELS, DEVICES, LAPTOP, grid=FAST_GRID
    )
    assert report["analysis"] == ANALYSIS
    assert report["registered"] is False
    assert report["statement"] == STATEMENT
    assert "primary" not in report
    counts = report["variants"]
    assert counts["used"] == counts["read"] - counts["noisy"]
    assert counts["noisy"] > 0
    assert sum(counts["by_role"].values()) == counts["used"]
    settings = {(c["setting"], c["metric"]) for c in report["cells"]}
    assert (SPLIT, "latency_ms_p50") in settings
    assert (LEAVE_ONE_MODEL_OUT, "latency_ms_p50") in settings
    for cell in report["cells"]:
        assert cell["device"] == LAPTOP
        if cell["metric"] == "latency_ms_p50":
            assert cell["forgepredict"]["mdape"] < 0.3  # the synthetic law is learnable


def test_refusals(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    roles = configuration_roles()
    with pytest.raises(PredictError, match="no discovery files"):
        explore_within_device(_examples(), roles, MODELS, {}, LAPTOP)
    elsewhere = dataclasses.replace(DEVICES[LAPTOP], name="elsewhere")
    devices = {**DEVICES, "elsewhere": elsewhere}
    with pytest.raises(PredictError, match="no train or calibration"):
        explore_within_device(_examples(), roles, MODELS, devices, "elsewhere")
    with pytest.raises(ValueError, match="unknown exclusions"):
        explore_within_device(_examples(), roles, MODELS, DEVICES, LAPTOP, exclude={"loud"})
    args = ["predict", "evaluate", "P2-H1", "--db", str(tmp_path / "x.sqlite")]
    args += ["--device", "a=b.json", "--exploratory-within-device", LAPTOP, "--final-test"]
    assert main(args) == 1
    assert "cannot be combined" in capsys.readouterr().err
