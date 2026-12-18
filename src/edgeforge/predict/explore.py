"""Exploratory within-device analysis of collected H1 data (ADR 0044).

NOT part of the registered P2-H1 analysis. P2-H1 evaluates ForgePredict across devices
(zero-shot, few-shot) and on a held-out model family; this module asks a narrower,
earlier question with one device's data: how well does ForgePredict predict *on the
device it was trained on*? Its results are labelled exploratory everywhere, are never
written to ``hypothesis-status.md`` as H1 results, and cannot be confused with the
registered tables.

What it reads, so it cannot leak into the registered analysis:

* only the training family (``yolox-*``): the held-out family (``nanodet-plus``) is not
  looked at, in any role;
* only configurations whose frozen role is ``train`` or ``calibration``: ``final_test``
  configurations are never read;
* noisy variants (CV above 5% after the remeasure) are left out by default.

Two splits of that one device's variants, reported per metric:

* ``within_device_split``: fit on ``train``-role configurations, evaluate on
  ``calibration``-role ones. No interval (the calibration variants are the test set).
* ``within_device_leave_one_model_out``: for each training model, fit on the other two
  models' variants and evaluate on its own; the three folds are pooled into one cell.

ForgePredict's hyperparameter grid is fixed in code (ADR 0040), so these results tune
nothing; if they lead to a change in ForgePredict before the registered run, that
change is a deviation to record in ``hypothesis-status.md``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final

from edgeforge.contracts.benchmark import Metric
from edgeforge.contracts.research import SplitRole
from edgeforge.predict.analysis import Cell, Progress, Setting, run_setting, summarize
from edgeforge.predict.dataset import H1_TRAINING_MODELS, TARGETS, Example, select
from edgeforge.predict.devices import DeviceProfile
from edgeforge.predict.features import ModelFeatures
from edgeforge.predict.model import GRID, PredictError

ANALYSIS: Final = "exploratory_within_device"
SPLIT: Final = "within_device_split"
LEAVE_ONE_MODEL_OUT: Final = "within_device_leave_one_model_out"
STATEMENT: Final = (
    "EXPLORATORY: not a registered P2-H1 analysis. One device, training family only, "
    "train/calibration configurations only (final_test and the held-out family are not "
    "read). Not evidence for or against H1; p-values are unadjusted and descriptive."
)
EXCLUSIONS: Final = frozenset({"noisy", "busy"})


def within_device_settings(
    examples: Sequence[Example], role_of: Mapping[str, SplitRole], device: str
) -> list[Setting]:
    """The split and the leave-one-model-out folds for ``device`` (module docstring)."""
    family = list(H1_TRAINING_MODELS)

    def pick(roles: set[SplitRole], models: Iterable[str] = family) -> tuple[Example, ...]:
        return tuple(
            select(examples, models=models, devices=[device], roles=roles, role_of=role_of)
        )

    settings = [Setting(SPLIT, device, pick({SplitRole.TRAIN}), (), pick({SplitRole.CALIBRATION}))]
    usable = {SplitRole.TRAIN, SplitRole.CALIBRATION}
    for model in family:
        others = [m for m in family if m != model]
        settings.append(
            Setting(
                f"{LEAVE_ONE_MODEL_OUT}:{model}",
                device,
                pick(usable, others),
                (),
                pick(usable, [model]),
            )
        )
    return settings


def _pool(cells: Sequence[Cell], name: str) -> list[Cell]:
    """One cell per metric from the folds' cells, notes kept with their fold."""
    pooled: dict[Metric, Cell] = {}
    for cell in cells:
        target = pooled.setdefault(cell.metric, Cell(name, cell.device, cell.metric))
        target.variants.extend(cell.variants)
        target.models.extend(cell.models)
        target.background.extend(cell.background)
        target.forgepredict.extend(cell.forgepredict)
        target.covered.extend(cell.covered)
        target.widths.extend(cell.widths)
        for baseline, errors in cell.baselines.items():
            target.baselines.setdefault(baseline, []).extend(errors)
        target.notes.extend(f"{cell.setting.split(':')[-1]}: {n}" for n in cell.notes)
    return [pooled[m] for m in TARGETS if m in pooled]


def explore_within_device(
    examples: Sequence[Example],
    role_of: Mapping[str, SplitRole],
    models: Mapping[str, ModelFeatures],
    devices: Mapping[str, DeviceProfile],
    device: str,
    *,
    seed: int = 0,
    exclude: Iterable[str] = ("noisy",),
    progress: Progress = lambda _message: None,
    grid: Mapping[str, tuple[Any, ...]] = GRID,
) -> dict[str, Any]:
    """The exploratory within-device report for ``device``."""
    excluded = set(exclude)
    unknown = excluded - EXCLUSIONS
    if unknown:
        msg = f"unknown exclusions: {', '.join(sorted(unknown))} (noisy, busy)"
        raise ValueError(msg)
    if device not in devices:
        msg = f"no discovery files for {device}"
        raise PredictError(msg)
    on_device = [
        e
        for e in examples
        if e.device == device
        and e.model in H1_TRAINING_MODELS
        and role_of.get(e.configuration.key) in {SplitRole.TRAIN, SplitRole.CALIBRATION}
    ]
    if not on_device:
        msg = f"no train or calibration variants of the training family on {device}"
        raise PredictError(msg)
    kept = [
        e
        for e in on_device
        if not ("noisy" in excluded and e.noisy) and not ("busy" in excluded and e.busy)
    ]
    settings = within_device_settings(kept, role_of, device)
    summaries: list[dict[str, Any]] = []
    progress(SPLIT)
    summaries.extend(
        summarize(c) for c in run_setting(settings[0], models, devices, seed=seed, grid=grid)
    )
    folds: list[Cell] = []
    for setting in settings[1:]:
        progress(setting.name)
        folds.extend(run_setting(setting, models, devices, seed=seed, grid=grid))
    summaries.extend(summarize(c) for c in _pool(folds, LEAVE_ONE_MODEL_OUT))
    return {
        "analysis": ANALYSIS,
        "registered": False,
        "statement": STATEMENT,
        "device": device,
        "seed": seed,
        "excluded": sorted(excluded),
        "variants": {
            "read": len(on_device),
            "used": len(kept),
            "noisy": sum(e.noisy for e in on_device),
            "busy": sum(e.busy for e in on_device),
            "by_role": {
                role.value: sum(role_of.get(e.configuration.key) is role for e in kept)
                for role in (SplitRole.TRAIN, SplitRole.CALIBRATION)
            },
        },
        "cells": summaries,
    }
