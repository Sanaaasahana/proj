"""ForgePredict v0, its baselines and the H1 analysis (ADR 0040)."""

from __future__ import annotations

import json
import math
import random
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from edgeforge.contracts.benchmark import Metric
from edgeforge.contracts.research import SplitRole
from edgeforge.predict.analysis import (
    FEW_SHOT,
    HELD_OUT_FAMILY,
    IN_DISTRIBUTION,
    ZERO_SHOT,
    analyse,
    ape,
    h1_settings,
    primary_outcomes,
)
from edgeforge.predict.baselines import FlopsScaling, NearestNeighbour
from edgeforge.predict.dataset import (
    DatasetError,
    Example,
    configuration_roles,
    device_type,
    example_from_records,
    select,
)
from edgeforge.predict.devices import (
    DeviceProfile,
    DeviceProfileError,
    load_profile,
    nearest_device,
    profile_from_discoveries,
)
from edgeforge.predict.features import ModelFeatures
from edgeforge.predict.model import (
    Featurizer,
    ForgePredict,
    PredictError,
    Prediction,
    conformal_quantile,
)
from edgeforge.research.attempts import Attempt, AttemptRole, AttemptStatus
from edgeforge.research.configurations import Configuration, h1_configurations
from edgeforge.research.environment import PowerSource, RepeatEnvironment
from tests.db.test_devices import _fingerprint

FAST_GRID = {"learning_rate": (0.1,), "max_leaf_nodes": (7,), "min_samples_leaf": (3,)}
LATENCY = Metric.LATENCY_MS_P50
MEMORY = Metric.PEAK_RSS_MB
MODELS = {
    "yolox-nano": ModelFeatures(904_481, 1_045_106_816, 519_168, {"Conv": 80, "Sigmoid": 70}),
    "yolox-tiny": ModelFeatures(5_047_209, 6_412_536_000, 519_168, {"Conv": 80, "Sigmoid": 70}),
    "yolox-s": ModelFeatures(8_956_721, 26_685_542_400, 1_228_800, {"Conv": 80, "Sigmoid": 70}),
    "nanodet-plus-m-320": ModelFeatures(1_186_417, 901_425_600, 307_200, {"Conv": 60}),
    "nanodet-plus-m-416": ModelFeatures(1_186_417, 1_524_181_680, 519_168, {"Conv": 60}),
}
DEVICES = {
    "laptop-i5-1135g7": DeviceProfile(
        "laptop-i5-1135g7", "sha256:" + "1" * 64, 4, 8, 16 * 1024**3, 180.0, 14.0, 3
    ),
    "raspberry-pi": DeviceProfile(
        "raspberry-pi", "sha256:" + "2" * 64, 4, 4, 8 * 1024**3, 25.0, 4.0, 3
    ),
    "rtx5080-box": DeviceProfile(
        "rtx5080-box", "sha256:" + "3" * 64, 8, 16, 64 * 1024**3, 600.0, 30.0, 3
    ),
}
OFFERED = {
    "laptop-i5-1135g7": {("onnxruntime", "CPU"), ("openvino", "CPU"), ("openvino", "GPU")},
    "raspberry-pi": {("onnxruntime", "CPU")},
    "rtx5080-box": {
        ("onnxruntime", "CPU"),
        ("onnxruntime-cuda", "GPU"),
        ("onnxruntime-tensorrt", "GPU"),
    },
}


def _law(configuration: Configuration, device: str, rng: random.Random) -> dict[Metric, float]:
    """A known latency law with 3% noise: FLOPs over (device speed x setup efficiency)."""
    profile = DEVICES[device]
    flops = MODELS[configuration.model].flops
    speed = profile.matmul_gflops * 1e9
    if configuration.device == "GPU":
        speed *= 20
    threads = configuration.threads or profile.physical_cores
    efficiency = (threads / profile.physical_cores) ** 0.8 * 0.3
    efficiency *= {"fp32": 1.0, "fp16": 1.6, "int8": 2.2}[configuration.precision]
    efficiency *= 1.2 if configuration.backend == "openvino" else 1.0
    latency = flops / (speed * efficiency) * 1000 * rng.uniform(0.97, 1.03)
    memory = 80 + MODELS[configuration.model].parameters * 4 / 2**20 * 3 * rng.uniform(0.98, 1.02)
    return {LATENCY: latency, MEMORY: memory}


def _examples(seed: int = 7) -> list[Example]:
    rng = random.Random(seed)  # noqa: S311 - synthetic data, not a secret
    found = []
    for device, offered in OFFERED.items():
        for configuration in h1_configurations(MODELS):
            if (configuration.backend, configuration.device) in offered:
                found.append(Example(configuration, device, _law(configuration, device, rng)))
    return found


# Devices ------------------------------------------------------------------------------


def _discovery(matmul: float, copy: float, hostname: str = "lab-pi") -> dict[str, Any]:
    return {
        "fingerprint": _fingerprint(hostname).model_dump(mode="json"),
        "microbenchmarks": [
            {"name": "matmul_f32", "unit": "GFLOP/s", "median": matmul},
            {"name": "memory_copy", "unit": "GB/s", "median": copy},
        ],
    }


def test_device_profile_takes_medians_over_runs(tmp_path: Path) -> None:
    runs = [_discovery(20.0, 4.0), _discovery(30.0, 5.0), _discovery(25.0, 3.0)]
    profile = profile_from_discoveries("raspberry-pi", [(f"run{i}", r) for i, r in enumerate(runs)])
    assert (profile.matmul_gflops, profile.copy_gbps, profile.runs) == (25.0, 4.0, 3)
    assert (profile.physical_cores, profile.logical_cores) == (4, 4)
    utf16 = tmp_path / "fp-1.json"
    utf16.write_text(json.dumps(runs[0]), encoding="utf-16")  # what PowerShell's > writes
    utf8 = tmp_path / "fp-2.json"
    utf8.write_text(json.dumps(runs[1]), encoding="utf-8")
    assert load_profile("pi", [utf16, utf8]).matmul_gflops == 25.0


def test_device_profile_refusals(tmp_path: Path) -> None:
    other = _discovery(20.0, 4.0)
    other["fingerprint"]["machine_id"] = str(uuid.uuid4())
    other["fingerprint"].pop("fingerprint_id")
    from edgeforge.contracts.agent import DeviceFingerprint, FingerprintBody  # noqa: PLC0415

    other["fingerprint"] = DeviceFingerprint.from_body(
        FingerprintBody.model_validate(other["fingerprint"])
    ).model_dump(mode="json")
    with pytest.raises(DeviceProfileError, match="2 different fingerprints"):
        profile_from_discoveries("pi", [("a", _discovery(20.0, 4.0)), ("b", other)])
    no_bench = _discovery(20.0, 4.0)
    del no_bench["microbenchmarks"]
    with pytest.raises(DeviceProfileError, match="--bench"):
        profile_from_discoveries("pi", [("a", no_bench)])
    zero = _discovery(0.0, 4.0)
    with pytest.raises(DeviceProfileError, match="no positive median"):
        profile_from_discoveries("pi", [("a", zero)])
    with pytest.raises(DeviceProfileError, match="no discovery files"):
        profile_from_discoveries("pi", [])
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(DeviceProfileError, match="not JSON"):
        load_profile("pi", [bad])
    with pytest.raises(DeviceProfileError, match="cannot read"):
        load_profile("pi", [tmp_path / "absent.json"])


def test_nearest_device() -> None:
    laptop, pi, rtx = DEVICES.values()
    assert nearest_device(laptop, [laptop, pi, rtx]) is rtx
    assert nearest_device(pi, [pi, laptop, rtx]) is laptop
    assert nearest_device(pi, [pi]) is None


# Conformal intervals ------------------------------------------------------------------


def test_conformal_quantile_needs_enough_calibration() -> None:
    residuals = [0.1 * i for i in range(1, 10)]  # 9 values
    assert conformal_quantile(residuals, 0.1) == pytest.approx(0.9)  # rank ceil(10*0.9) = 9
    assert conformal_quantile(residuals[:8], 0.1) is None  # rank 9 > 8: unbounded
    assert conformal_quantile([-0.5, 0.2, 0.1, 0.3], 0.5) == pytest.approx(0.3)
    assert conformal_quantile([], 0.1) is None
    with pytest.raises(ValueError, match="alpha"):
        conformal_quantile(residuals, 1.0)


def test_prediction_interval_helpers() -> None:
    bounded = Prediction(10.0, 8.0, 12.5)
    assert bounded.covers(8.0)
    assert bounded.covers(12.5)
    assert not bounded.covers(13.0)
    assert bounded.relative_width(10.0) == pytest.approx(0.45)
    unbounded = Prediction(10.0, None, None)
    assert unbounded.covers(1e9)
    assert math.isinf(unbounded.relative_width(10.0))


# The predictor ------------------------------------------------------------------------


def test_forgepredict_learns_the_law_and_calibrates() -> None:
    examples = _examples()
    roles = configuration_roles()
    family = ["yolox-nano", "yolox-tiny", "yolox-s"]
    train = select(examples, models=family, roles={SplitRole.TRAIN}, role_of=roles)
    calibration = select(examples, models=family, roles={SplitRole.CALIBRATION}, role_of=roles)
    test = select(examples, models=family, roles={SplitRole.FINAL_TEST}, role_of=roles)
    featurizer = Featurizer(MODELS, DEVICES, ("Conv", "Sigmoid"))
    assert len(featurizer.names()) == featurizer.matrix(train[:1]).shape[1]
    predictor = ForgePredict.fit(featurizer, train, calibration, LATENCY, seed=0)
    assert predictor.quantile is not None
    assert set(predictor.hyperparameters) == {"learning_rate", "max_leaf_nodes", "min_samples_leaf"}
    predictions = predictor.predict(test)
    errors = sorted(ape(p.value, e.values[LATENCY]) for p, e in zip(predictions, test, strict=True))
    assert errors[len(errors) // 2] < 0.35
    assert all(p.low is not None and p.low < p.value < (p.high or 0) for p in predictions)
    again = ForgePredict.fit(featurizer, train, calibration, LATENCY, seed=0).predict(test)
    assert [p.value for p in again] == [p.value for p in predictions]  # seeded
    assert predictor.predict([]) == []


def test_forgepredict_refuses_missing_inputs() -> None:
    featurizer = Featurizer(MODELS, DEVICES, ())
    with pytest.raises(PredictError, match="no training examples"):
        ForgePredict.fit(featurizer, [], [], LATENCY)
    stranger = Example(
        Configuration("yolox-nano", "onnxruntime", "CPU", "fp32", 1), "pc", {LATENCY: 1.0}
    )
    with pytest.raises(PredictError, match="no profile for device 'pc'"):
        featurizer.row(stranger)
    unknown = Example(Configuration("resnet", "onnxruntime", "CPU", "fp32", 1), "raspberry-pi", {})
    with pytest.raises(PredictError, match="no features for model 'resnet'"):
        featurizer.row(unknown)
    unmeasured = Example(
        Configuration("yolox-nano", "onnxruntime", "CPU", "fp32", 1), "raspberry-pi", {}
    )
    with pytest.raises(PredictError, match="has no latency_ms_p50"):
        ForgePredict.fit(featurizer, [unmeasured], [], LATENCY)


# Baselines ----------------------------------------------------------------------------


def _ex(model: str, device: str, latency: float, threads: int | None = 4) -> Example:
    return Example(
        Configuration(model, "onnxruntime", "CPU", "fp32", threads), device, {LATENCY: latency}
    )


def test_flops_scaling_uses_the_same_device_or_the_most_similar() -> None:
    train = [
        _ex("yolox-nano", "laptop-i5-1135g7", 10.0),
        _ex("yolox-tiny", "laptop-i5-1135g7", 50.0),
        _ex("yolox-nano", "rtx5080-box", 4.0),
        _ex("yolox-nano", "laptop-i5-1135g7", 99.0, threads=1),
    ]
    baseline = FlopsScaling(train, MODELS, DEVICES, LATENCY)
    target = _ex("yolox-s", "laptop-i5-1135g7", 0.0)
    rates = sorted([10.0 / MODELS["yolox-nano"].flops, 50.0 / MODELS["yolox-tiny"].flops])
    expected = (rates[0] + rates[1]) / 2 * MODELS["yolox-s"].flops
    assert baseline.predict(target) == pytest.approx(expected)
    # Zero-shot: the Pi is nearest to the laptop in microbenchmark space.
    on_pi = _ex("yolox-s", "raspberry-pi", 0.0)
    assert baseline.predict(on_pi) == pytest.approx(expected)
    assert baseline.predict(_ex("yolox-s", "laptop-i5-1135g7", 0.0, threads=2)) is None


def test_nearest_neighbour_takes_the_closest_model_on_the_closest_device() -> None:
    train = [
        _ex("yolox-nano", "laptop-i5-1135g7", 10.0),
        _ex("yolox-s", "laptop-i5-1135g7", 200.0),
        _ex("yolox-nano", "rtx5080-box", 4.0),
    ]
    baseline = NearestNeighbour(train, MODELS, DEVICES, LATENCY)
    assert baseline.predict(_ex("nanodet-plus-m-416", "laptop-i5-1135g7", 0.0)) == 10.0
    assert baseline.predict(_ex("yolox-tiny", "rtx5080-box", 0.0)) == 4.0
    # Nearest device to the Pi is the laptop; nearest model to tiny there is s.
    assert baseline.predict(_ex("yolox-tiny", "raspberry-pi", 0.0)) == 200.0
    assert baseline.predict(_ex("yolox-tiny", "raspberry-pi", 0.0, threads=1)) is None


# Dataset ------------------------------------------------------------------------------


def test_configuration_roles_match_the_frozen_splits() -> None:
    roles = configuration_roles()
    assert len(roles) == 69
    counts = {role: sum(r is role for r in roles.values()) for role in SplitRole}
    assert counts[SplitRole.TRAIN] == 41
    assert counts[SplitRole.CALIBRATION] == 14
    assert counts[SplitRole.FINAL_TEST] == 14
    assert device_type("GPU.0") == "GPU"
    assert device_type("cpu") == "CPU"


def test_example_from_records_checks_the_configuration(tmp_path: Path) -> None:
    from tests.benchmark.models import manifest_for, relu_model  # noqa: PLC0415
    from tests.db.test_results import _result  # noqa: PLC0415

    manifest = manifest_for(relu_model(tmp_path / "relu.onnx"))
    configuration = Configuration(
        "yolox-nano",
        manifest.runtime.backend,
        manifest.runtime.device,
        manifest.model.precision.value,
        manifest.runtime.threads,
    )
    busy = RepeatEnvironment(
        started_at=datetime(2026, 12, 18, tzinfo=UTC),
        duration_s=1.0,
        system_cpu=0.5,
        background_cpu=0.4,
        top_processes=(),
        unreadable_processes=0,
        power=PowerSource.AC,
        battery_percent=None,
        available_memory_bytes=1,
    )
    attempt = Attempt(
        protocol="P2-H1",
        protocol_hash="sha256:" + "0" * 64,
        device_name="laptop-i5-1135g7",
        device_id=uuid.uuid4(),
        fingerprint_id="sha256:" + "1" * 64,
        configuration_key=configuration.key,
        model="yolox-nano",
        backend=manifest.runtime.backend,
        runtime_version=manifest.runtime.version,
        role=AttemptRole.INITIAL,
        status=AttemptStatus.MEASURED,
        result_id=uuid.uuid4(),
        used=True,
        environment=(busy, busy.model_copy(update={"background_cpu": 0.1})),
    )
    example = example_from_records(attempt, manifest, _result(manifest, 3.5))
    assert example.values[LATENCY] == 3.5
    assert example.busy
    assert example.median_background_cpu == pytest.approx(0.25)
    wrong = Attempt(**{**attempt.__dict__, "configuration_key": "sha256:" + "f" * 64})
    with pytest.raises(DatasetError, match="describes"):
        example_from_records(wrong, manifest, _result(manifest))


# The analysis -------------------------------------------------------------------------


def test_settings_follow_the_protocol() -> None:
    examples = _examples()
    roles = configuration_roles()
    devices = list(DEVICES)
    settings = h1_settings(examples, roles, devices)
    assert [s.name for s in settings] == [HELD_OUT_FAMILY] + [ZERO_SHOT, "few_shot"] * 3
    family = settings[0]
    assert {e.model for e in family.evaluate} == {"nanodet-plus-m-320", "nanodet-plus-m-416"}
    assert all(roles[e.configuration.key] is SplitRole.TRAIN for e in family.train)
    zero_pi = next(
        s for s in settings if s.name == ZERO_SHOT and s.held_out_device == "raspberry-pi"
    )
    assert all(e.device != "raspberry-pi" for e in zero_pi.train + zero_pi.calibration)
    assert {e.device for e in zero_pi.evaluate} == {"raspberry-pi"}
    few_pi = next(
        s for s in settings if s.name == "few_shot" and s.held_out_device == "raspberry-pi"
    )
    shots = {c.key for c in FEW_SHOT}
    pi_shots = [e for e in few_pi.train if e.device == "raspberry-pi"]
    assert {e.configuration.key for e in pi_shots} == shots
    assert not any(e.configuration.key in shots for e in few_pi.evaluate)
    assert len(few_pi.evaluate) == len(zero_pi.evaluate) - 2
    with_test = h1_settings(examples, roles, devices, final_test=True)
    final = with_test[-1]
    assert final.name == IN_DISTRIBUTION
    assert all(roles[e.configuration.key] is SplitRole.FINAL_TEST for e in final.evaluate)
    assert not any(
        roles.get(e.configuration.key) is SplitRole.FINAL_TEST for s in settings for e in s.train
    )


def test_full_analysis_on_synthetic_data() -> None:
    examples = _examples()
    report = analyse(
        examples,
        configuration_roles(),
        MODELS,
        DEVICES,
        list(DEVICES),
        final_test=True,
        grid=FAST_GRID,
    )
    assert report["variants"]["total"] == len(examples)
    cells = report["cells"]
    family = [c for c in cells if c["setting"] == HELD_OUT_FAMILY and c["metric"] == LATENCY.value]
    assert {c["device"] for c in family} == set(DEVICES)
    for cell in family:
        assert cell["forgepredict"] is not None
        assert set(cell["baselines"]) == {"flops_scaling", "nearest_neighbour"}
    zero = [c for c in cells if c["setting"] == ZERO_SHOT]
    assert all(c["device"] in DEVICES for c in zero)
    assert len({(c["device"], c["metric"]) for c in zero}) == len(zero)
    tested = [
        comparison
        for c in cells
        if c["setting"] != IN_DISTRIBUTION and c["metric"] == LATENCY.value
        for comparison in c["baselines"].values()
        if comparison["p_value"] is not None
    ]
    assert tested
    assert all(comparison["holm_p_value"] >= comparison["p_value"] for comparison in tested)
    inside = [c for c in cells if c["setting"] == IN_DISTRIBUTION]
    assert inside
    assert all(c["coverage"] is not None for c in inside)
    assert set(report["primary"]) == set(DEVICES)
    assert set(report["primary"]["raspberry-pi"]) == {
        "held_out_family_mdape_at_most_20pct",
        "zero_shot_mdape_at_most_30pct",
        "held_out_family_beats_baselines",
        "zero_shot_beats_baselines",
        "in_distribution_coverage_85_to_95pct",
    }
    json.dumps(report, allow_nan=True)  # plain data only


def test_exclusions_and_missing_devices() -> None:
    examples = _examples()
    flagged = [
        Example(e.configuration, e.device, e.values, noisy=i % 5 == 0, busy=i % 7 == 0)
        for i, e in enumerate(examples)
    ]
    report = analyse(
        flagged,
        configuration_roles(),
        MODELS,
        DEVICES,
        list(DEVICES),
        exclude=["noisy", "busy"],
        grid=FAST_GRID,
    )
    expected = sum(1 for e in flagged if not e.noisy and not e.busy)
    assert report["variants"]["used"] == expected
    assert report["excluded"] == ["busy", "noisy"]
    with pytest.raises(ValueError, match="unknown exclusions"):
        analyse(flagged, configuration_roles(), MODELS, DEVICES, list(DEVICES), exclude=["hot"])
    only_two = {k: v for k, v in DEVICES.items() if k != "rtx5080-box"}
    with pytest.raises(PredictError, match="no discovery files for devices with data: rtx5080-box"):
        analyse(examples, configuration_roles(), MODELS, only_two, list(DEVICES))


def test_primary_outcomes_are_unknown_without_evidence() -> None:
    assert primary_outcomes([], ["raspberry-pi"], final_test=False) == {
        "raspberry-pi": {
            "held_out_family_mdape_at_most_20pct": None,
            "zero_shot_mdape_at_most_30pct": None,
            "held_out_family_beats_baselines": None,
            "zero_shot_beats_baselines": None,
            "in_distribution_coverage_85_to_95pct": None,
        }
    }


def test_the_latency_prior_lets_trees_extrapolate_to_a_slower_device() -> None:
    """The Pi is slower than every other device: trees alone would predict the nearest
    training device's latencies, the prior carries the difference in speed."""
    examples = _examples()
    roles = configuration_roles()
    family = ["yolox-nano", "yolox-tiny", "yolox-s"]
    others = ["laptop-i5-1135g7", "rtx5080-box"]
    train = select(examples, models=family, devices=others, roles={SplitRole.TRAIN}, role_of=roles)
    pi = select(examples, models=family, devices=["raspberry-pi"])
    featurizer = Featurizer(MODELS, DEVICES, ("Conv", "Sigmoid"))
    predictor = ForgePredict.fit(featurizer, train, [], LATENCY, grid=FAST_GRID)
    assert predictor.quantile is None  # no calibration set: unbounded intervals
    errors = sorted(
        ape(p.value, e.values[LATENCY]) for p, e in zip(predictor.predict(pi), pi, strict=True)
    )
    assert errors[len(errors) // 2] < 0.1
    assert featurizer.prior(pi[0], MEMORY) == 0.0
