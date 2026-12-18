"""The H1 analysis of protocol P2-H1: settings, predictions and statistics (ADR 0040).

For each setting the protocol defines, ForgePredict and both baselines are given the
same training examples; ForgePredict also gets the calibration examples, used only for
its interval. Every evaluated variant gets each method's absolute percentage error
(APE). Per setting, device and metric the report gives:

* MdAPE with a 95% bootstrap interval (seed 20261217, 10,000 resamples);
* for each baseline: how many variants it could predict, its MdAPE, and the paired
  comparison on those variants (Wilcoxon signed-rank, rank-biserial correlation, median
  paired difference in APE with its interval), marked underpowered below 6 pairs;
* interval coverage and median relative width;
* MdAPE per model (median of each model's MdAPE), and the Spearman correlation between
  background load and APE (descriptive).

Holm's correction runs over every latency comparison of the three numbered settings.
The in-distribution setting reads ``final_test`` configurations, so it runs only when
asked for: the protocol evaluates them once, for the reported run.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from scipy import stats as scipy_stats

from edgeforge.contracts.benchmark import Metric
from edgeforge.contracts.research import SplitRole
from edgeforge.predict.baselines import FlopsScaling, NearestNeighbour
from edgeforge.predict.dataset import (
    H1_HELD_OUT_MODELS,
    H1_TRAINING_MODELS,
    TARGETS,
    Example,
    select,
)
from edgeforge.predict.devices import DeviceProfile
from edgeforge.predict.features import ModelFeatures, op_vocabulary
from edgeforge.predict.model import GRID, Featurizer, ForgePredict, PredictError
from edgeforge.research.configurations import Configuration
from edgeforge.research.stats import bootstrap_ci, compare_paired, holm

BOOTSTRAP_SEED: Final = 20261217
BOOTSTRAP_RESAMPLES: Final = 10_000
MIN_PAIRS: Final = 6
FEW_SHOT: Final = (
    Configuration("yolox-nano", "onnxruntime", "CPU", "fp32", 4),
    Configuration("yolox-s", "onnxruntime", "CPU", "fp32", 4),
)
HELD_OUT_FAMILY: Final = "held_out_family"
ZERO_SHOT: Final = "zero_shot"
FEW_SHOT_SETTING: Final = "few_shot"
IN_DISTRIBUTION: Final = "in_distribution"
NUMBERED_SETTINGS: Final = (HELD_OUT_FAMILY, ZERO_SHOT, FEW_SHOT_SETTING)
HELD_OUT_FAMILY_TARGET: Final = 0.20
ZERO_SHOT_TARGET: Final = 0.30
COVERAGE_RANGE: Final = (0.85, 0.95)
ALPHA: Final = 0.05


@dataclass(frozen=True)
class Setting:
    """One training set and the variants it is evaluated on, reported per device."""

    name: str
    held_out_device: str | None
    train: tuple[Example, ...]
    calibration: tuple[Example, ...]
    evaluate: tuple[Example, ...]


def _few_shot_keys() -> set[str]:
    return {c.key for c in FEW_SHOT}


def h1_settings(
    examples: Sequence[Example],
    role_of: Mapping[str, SplitRole],
    devices: Sequence[str],
    *,
    final_test: bool = False,
) -> list[Setting]:
    """Every setting of protocol P2-H1 that the data allows, in a stable order."""
    train_role, calibration_role = {SplitRole.TRAIN}, {SplitRole.CALIBRATION}
    family = list(H1_TRAINING_MODELS)
    settings = [
        Setting(
            HELD_OUT_FAMILY,
            None,
            tuple(select(examples, models=family, roles=train_role, role_of=role_of)),
            tuple(select(examples, models=family, roles=calibration_role, role_of=role_of)),
            tuple(select(examples, models=H1_HELD_OUT_MODELS)),
        )
    ]
    few = _few_shot_keys()
    for device in devices:
        others = [d for d in devices if d != device]
        train = select(examples, models=family, devices=others, roles=train_role, role_of=role_of)
        calibration = select(
            examples, models=family, devices=others, roles=calibration_role, role_of=role_of
        )
        on_device = select(examples, models=family, devices=[device])
        settings.append(
            Setting(ZERO_SHOT, device, tuple(train), tuple(calibration), tuple(on_device))
        )
        shots = [e for e in on_device if e.configuration.key in few]
        rest = [e for e in on_device if e.configuration.key not in few]
        settings.append(
            Setting(FEW_SHOT_SETTING, device, (*train, *shots), tuple(calibration), tuple(rest))
        )
    if final_test:
        settings.append(
            Setting(
                IN_DISTRIBUTION,
                None,
                tuple(select(examples, models=family, roles=train_role, role_of=role_of)),
                tuple(select(examples, models=family, roles=calibration_role, role_of=role_of)),
                tuple(
                    select(examples, models=family, roles={SplitRole.FINAL_TEST}, role_of=role_of)
                ),
            )
        )
    return settings


def ape(predicted: float, measured: float) -> float:
    """Absolute percentage error, as a fraction."""
    return abs(predicted - measured) / measured


@dataclass
class Cell:
    """One setting x device x metric: every method's errors on the same variants."""

    setting: str
    device: str
    metric: Metric
    variants: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    background: list[float] = field(default_factory=list)
    forgepredict: list[float] = field(default_factory=list)
    covered: list[bool] = field(default_factory=list)
    widths: list[float] = field(default_factory=list)
    baselines: dict[str, list[float | None]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _median_interval(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    interval = bootstrap_ci(values, seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES)
    return {"mdape": interval.estimate, "low": interval.low, "high": interval.high}


def _per_model(models: Sequence[str], errors: Sequence[float]) -> float | None:
    grouped: dict[str, list[float]] = {}
    for model, error in zip(models, errors, strict=True):
        grouped.setdefault(model, []).append(error)
    if not grouped:
        return None
    return statistics.median(statistics.median(v) for v in grouped.values())


def _spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:  # noqa: PLR2004
        return None
    result = scipy_stats.spearmanr(x, y)
    value = float(result.statistic)
    return None if math.isnan(value) else value


def _comparison(mine: Sequence[float], theirs: Sequence[float | None]) -> dict[str, Any]:
    pairs = [(m, t) for m, t in zip(mine, theirs, strict=True) if t is not None]
    report: dict[str, Any] = {
        "predicted": len(pairs),
        "missing": len(theirs) - len(pairs),
        "mdape": statistics.median(t for _, t in pairs) if pairs else None,
        "pairs": len(pairs),
        "underpowered": len(pairs) < MIN_PAIRS,
    }
    if not pairs or all(m == t for m, t in pairs):
        report.update(p_value=None, rank_biserial=None, median_difference=None)
        return report
    x, y = [m for m, _ in pairs], [t for _, t in pairs]
    test, difference = compare_paired(x, y, seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES)
    report.update(
        p_value=test.p_value,
        rank_biserial=test.rank_biserial,
        median_difference={
            "estimate": difference.estimate,
            "low": difference.low,
            "high": difference.high,
        },
        forgepredict_lower=statistics.median(x) < statistics.median(y),
    )
    return report


def summarize(cell: Cell) -> dict[str, Any]:
    """The statistics of one cell."""
    finite_widths = [w for w in cell.widths if math.isfinite(w)]
    return {
        "setting": cell.setting,
        "device": cell.device,
        "metric": cell.metric.value,
        "variants": len(cell.forgepredict),
        "forgepredict": _median_interval(cell.forgepredict),
        "forgepredict_per_model_mdape": _per_model(cell.models, cell.forgepredict),
        "coverage": (sum(cell.covered) / len(cell.covered)) if cell.covered else None,
        "median_relative_width": (
            statistics.median(cell.widths)
            if cell.widths and finite_widths == cell.widths
            else (math.inf if cell.widths else None)
        ),
        "background_ape_spearman": _spearman(cell.background, cell.forgepredict),
        "baselines": {
            name: _comparison(cell.forgepredict, errors) for name, errors in cell.baselines.items()
        },
        "notes": cell.notes,
    }


Progress = Callable[[str], None]


def run_setting(
    setting: Setting,
    models: Mapping[str, ModelFeatures],
    devices: Mapping[str, DeviceProfile],
    *,
    seed: int = 0,
    metrics: Iterable[Metric] = TARGETS,
    grid: Mapping[str, tuple[Any, ...]] = GRID,
) -> list[Cell]:
    """Fit on the setting's training set and score every evaluated variant."""
    operators = op_vocabulary([models[m] for m in H1_TRAINING_MODELS if m in models])
    featurizer = Featurizer(models, devices, operators)
    cells: list[Cell] = []
    for metric in metrics:
        train = [e for e in setting.train if metric in e.values]
        calibration = [e for e in setting.calibration if metric in e.values]
        evaluate = [e for e in setting.evaluate if metric in e.values]
        by_device: dict[str, Cell] = {}
        for example in evaluate:
            by_device.setdefault(example.device, Cell(setting.name, example.device, metric))
        if not evaluate:
            continue
        if not train:
            for cell in by_device.values():
                cell.notes.append("no training variants")
            cells.extend(by_device.values())
            continue
        try:
            predictor = ForgePredict.fit(
                featurizer, train, calibration, metric, seed=seed, grid=grid
            )
        except PredictError as exc:
            for cell in by_device.values():
                cell.notes.append(f"ForgePredict could not be fitted: {exc}")
            cells.extend(by_device.values())
            continue
        baselines: list[FlopsScaling | NearestNeighbour] = [
            FlopsScaling(train, models, devices, metric),
            NearestNeighbour(train, models, devices, metric),
        ]
        for example, prediction in zip(evaluate, predictor.predict(evaluate), strict=True):
            measured = example.values[metric]
            cell = by_device[example.device]
            cell.variants.append(example.configuration.key)
            cell.models.append(example.model)
            cell.background.append(example.median_background_cpu)
            cell.forgepredict.append(ape(prediction.value, measured))
            cell.covered.append(prediction.covers(measured))
            cell.widths.append(prediction.relative_width(measured))
            for baseline in baselines:
                guess = baseline.predict(example)
                cell.baselines.setdefault(baseline.name, []).append(
                    None if guess is None else ape(guess, measured)
                )
        for cell in by_device.values():
            if predictor.quantile is None:
                cell.notes.append(
                    f"interval unbounded: {predictor.calibrated_on} calibration variants are "
                    f"too few for {1 - predictor.alpha:.0%}"
                )
        cells.extend(by_device.values())
    return cells


def _keep(setting: str, held_out: str | None, cell_device: str) -> bool:
    """Zero- and few-shot settings report only their held-out device."""
    return setting not in {ZERO_SHOT, FEW_SHOT_SETTING} or held_out == cell_device


def analyse(
    examples: Sequence[Example],
    role_of: Mapping[str, SplitRole],
    models: Mapping[str, ModelFeatures],
    devices: Mapping[str, DeviceProfile],
    protocol_devices: Sequence[str],
    *,
    seed: int = 0,
    final_test: bool = False,
    exclude: Iterable[str] = (),
    progress: Progress = lambda _message: None,
    grid: Mapping[str, tuple[Any, ...]] = GRID,
) -> dict[str, Any]:
    """The full H1 report: every cell, Holm-adjusted latency tests, and primary outcomes."""
    excluded = set(exclude)
    unknown = excluded - {"noisy", "busy"}
    if unknown:
        msg = f"unknown exclusions: {', '.join(sorted(unknown))} (noisy, busy)"
        raise ValueError(msg)
    kept = [
        e
        for e in examples
        if not ("noisy" in excluded and e.noisy) and not ("busy" in excluded and e.busy)
    ]
    measured_devices = sorted({e.device for e in kept})
    missing = [d for d in measured_devices if d not in devices]
    if missing:
        msg = f"no discovery files for devices with data: {', '.join(missing)}"
        raise PredictError(msg)
    present = [d for d in protocol_devices if d in measured_devices]
    summaries: list[dict[str, Any]] = []
    for setting in h1_settings(kept, role_of, present, final_test=final_test):
        progress(
            f"{setting.name}" + (f" ({setting.held_out_device})" if setting.held_out_device else "")
        )
        for cell in run_setting(setting, models, devices, seed=seed, grid=grid):
            if _keep(setting.name, setting.held_out_device, cell.device):
                summaries.append(summarize(cell))
    _apply_holm(summaries)
    return {
        "seed": seed,
        "excluded": sorted(excluded),
        "variants": {
            "total": len(examples),
            "used": len(kept),
            "noisy": sum(e.noisy for e in examples),
            "busy": sum(e.busy for e in examples),
        },
        "devices": present,
        "cells": summaries,
        "primary": primary_outcomes(summaries, present, final_test=final_test),
    }


def _apply_holm(summaries: list[dict[str, Any]]) -> None:
    tests: list[tuple[dict[str, Any], float]] = []
    for summary in summaries:
        if summary["setting"] not in NUMBERED_SETTINGS:
            continue
        if summary["metric"] != Metric.LATENCY_MS_P50.value:
            continue
        for comparison in summary["baselines"].values():
            if comparison.get("p_value") is not None:
                tests.append((comparison, comparison["p_value"]))
    adjusted = holm([p for _, p in tests]) if tests else []
    for (comparison, _), value in zip(tests, adjusted, strict=True):
        comparison["holm_p_value"] = value


def _find(
    summaries: Sequence[dict[str, Any]], setting: str, device: str, metric: Metric
) -> dict[str, Any] | None:
    return next(
        (
            s
            for s in summaries
            if s["setting"] == setting and s["device"] == device and s["metric"] == metric.value
        ),
        None,
    )


def _beats_baselines(summary: dict[str, Any] | None) -> bool | None:
    if summary is None or not summary["baselines"]:
        return None
    verdicts = []
    for comparison in summary["baselines"].values():
        p_value = comparison.get("holm_p_value")
        if p_value is None:
            return None
        verdicts.append(p_value < ALPHA and bool(comparison.get("forgepredict_lower")))
    return all(verdicts)


def _at_most(summary: dict[str, Any] | None, limit: float) -> bool | None:
    if summary is None or summary["forgepredict"] is None:
        return None
    return bool(summary["forgepredict"]["mdape"] <= limit)


def primary_outcomes(
    summaries: Sequence[dict[str, Any]], devices: Sequence[str], *, final_test: bool
) -> dict[str, dict[str, bool | None]]:
    """H1's primary outcomes per device: True met, False not met, None not evaluable."""
    latency = Metric.LATENCY_MS_P50
    outcomes: dict[str, dict[str, bool | None]] = {}
    for device in devices:
        family = _find(summaries, HELD_OUT_FAMILY, device, latency)
        zero = _find(summaries, ZERO_SHOT, device, latency)
        coverage: bool | None = None
        if final_test:
            inside = _find(summaries, IN_DISTRIBUTION, device, latency)
            if inside is not None and inside["coverage"] is not None:
                low, high = COVERAGE_RANGE
                coverage = low <= inside["coverage"] <= high
        outcomes[device] = {
            "held_out_family_mdape_at_most_20pct": _at_most(family, HELD_OUT_FAMILY_TARGET),
            "zero_shot_mdape_at_most_30pct": _at_most(zero, ZERO_SHOT_TARGET),
            "held_out_family_beats_baselines": _beats_baselines(family),
            "zero_shot_beats_baselines": _beats_baselines(zero),
            "in_distribution_coverage_85_to_95pct": coverage,
        }
    return outcomes
