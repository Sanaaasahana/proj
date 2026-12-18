"""``edgeforge fit``: a model (or family), a device, a plan spec, one report (ADR 0042).

Fit joins the pieces built so far into the question a user asks: *how should this model
run on this device under these limits?* It gathers evidence, plans with ForgePlan v0
(:mod:`edgeforge.plan`), makes the file the plan needs, and writes one report.

Evidence comes one of two ways:

* **measured** (this machine): the model is profiled in stages
  (:class:`~edgeforge.profile.Profiler`). Stage 1 runs FP32 and FP16 on every installed
  backend and device. Only when stage 1 yields no feasible plan, and the stop was not for
  low memory, stage 2 quantizes to INT8 and measures that: quantization costs time and
  accuracy, so it is used only when needed. The plan covers exactly the cells of this
  run, including ones recorded before under the same conditions.
* **predicted** (any device with a discovery profile): ForgePredict v0 is fitted on the
  collected protocol data in the database (train-role variants train it, calibration-role
  variants set its interval; final-test variants are never read) and predicts p50
  latency and peak memory for each setup. A limit is checked against the upper end of
  the 90% interval, so a predicted plan is feasible only if it is feasible at that bound;
  an unbounded interval is no evidence. Metrics ForgePredict does not predict are no
  evidence either, so a spec that limits them gets "insufficient evidence" and should be
  measured.

The plan's model file is then made if it does not exist: an INT8 copy (curated models
with a calibration set), or an FP16 copy for a backend that does not convert on load.
"""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from edgeforge.contracts.benchmark import Metric, Precision
from edgeforge.contracts.plan import PlanSpec, QualityMetricName
from edgeforge.contracts.research import SplitRole, hash_file
from edgeforge.plan import Candidate, PlanResult, Verdict, candidates_from_records, plan
from edgeforge.profile import (
    Cell,
    CellOutcome,
    CellStatus,
    ProfileError,
    ProfileModel,
    Profiler,
    Variants,
    plan_grid,
)

if TYPE_CHECKING:
    from edgeforge.backends import Backend
    from edgeforge.predict.dataset import Example
    from edgeforge.predict.devices import DeviceProfile
    from edgeforge.predict.features import ModelFeatures
    from edgeforge.predict.model import Featurizer

FIT_REPORT_VERSION: Final = 2
"""Version 2 (18 Dec): ``models`` (a list) replaces ``model``, for fitting a model family."""
PREDICTED_METRICS: Final = (Metric.LATENCY_MS_P50, Metric.PEAK_RSS_MB)
"""What ForgePredict v0 predicts; every other spec metric needs measuring."""

Progress = Callable[[str], None]


class Evidence(enum.StrEnum):
    """Where the plan's numbers come from."""

    MEASURED = "measured"
    PREDICTED = "predicted"


class FitError(RuntimeError):
    """Fit cannot produce a plan (no evidence can be gathered)."""


@dataclass(frozen=True)
class Stage:
    """One profiling stage and what planning made of it."""

    name: str
    outcomes: tuple[CellOutcome, ...]
    verdict: Verdict

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "name": self.name,
            "verdict": self.verdict.value,
            "cells": [o.to_json() for o in self.outcomes],
        }


@dataclass(frozen=True)
class ModelFile:
    """The file the plan runs."""

    path: Path
    sha256: str
    made_now: bool

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {"path": str(self.path), "sha256": self.sha256, "made_now": self.made_now}


@dataclass
class FitReport:
    """Everything fit did and decided."""

    spec: PlanSpec
    models: Mapping[str, str]
    """Model name -> sha256 of its source file, for every model fitted."""
    evidence: Evidence
    device: str
    result: PlanResult
    candidates: tuple[Candidate, ...]
    stages: list[Stage] = field(default_factory=list)
    predictions: dict[str, dict[str, dict[str, float | None]]] = field(default_factory=dict)
    model_file: ModelFile | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """A feasible plan was found."""
        return self.result.plan is not None

    def to_json(self) -> dict[str, Any]:
        """The report document (fit report version 2)."""
        return {
            "fit_report_version": FIT_REPORT_VERSION,
            "models": [{"name": n, "sha256": h} for n, h in self.models.items()],
            "device": self.device,
            "evidence": self.evidence.value,
            "spec": self.spec.model_dump(mode="json"),
            "stages": [s.to_json() for s in self.stages],
            "candidates": [c.to_json() for c in self.candidates],
            "predictions": self.predictions,
            "result": self.result.to_json(self.spec),
            "model_file": None if self.model_file is None else self.model_file.to_json(),
            "notes": list(self.notes),
        }


def _usable(outcomes: Iterable[CellOutcome]) -> set[str]:
    """Condition hashes with a measured record: measured now or recorded before."""
    return {
        o.manifest_hash
        for o in outcomes
        if o.manifest_hash is not None
        and o.status in {CellStatus.MEASURED, CellStatus.ALREADY_RECORDED}
    }


def _measured_candidates(
    profiler: Profiler,
    conditions: set[str],
    models: Sequence[ProfileModel],
    quality: Mapping[str, Mapping[str, float]] | None,
) -> list[Candidate]:
    records = [
        (manifest, result)
        for manifest, result in profiler.results.for_device(profiler.device_id)
        if manifest.conditions_hash() in conditions
    ]
    files = _model_files(models, profiler.variants)
    names = {sha: model.name for sha, (model, _) in files.items()}
    sources = {sha: hash_file(model.path) for sha, (model, _) in files.items()}
    return candidates_from_records(records, quality=quality, names=names, sources=sources)


def _model_files(
    models: Sequence[ProfileModel], variants: Variants
) -> dict[str, tuple[ProfileModel, Path]]:
    """Every existing file of ``models`` (sources and kept copies), by content hash."""
    found: dict[str, tuple[ProfileModel, Path]] = {}
    for model in models:
        found.setdefault(hash_file(model.path), (model, model.path))
        for precision in (Precision.FP16, Precision.INT8):
            path = variants.path_for(model, precision)
            if path.is_file():
                found.setdefault(hash_file(path), (model, path))
    return found


def _run_stage(
    profiler: Profiler, name: str, cells: Sequence[Cell], progress: Progress
) -> list[CellOutcome]:
    progress(f"stage {name}: {len(cells)} cells")
    outcomes = []
    for number, outcome in enumerate(profiler.run(cells), start=1):
        detail = f": {outcome.detail}" if outcome.detail else ""
        progress(f"[{number}/{len(cells)}] {outcome.label} {outcome.status.value}{detail}")
        outcomes.append(outcome)
    return outcomes


def _check_models(models: Sequence[ProfileModel]) -> None:
    if not models:
        msg = "no model to fit"
        raise FitError(msg)
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        msg = f"a model is named twice: {', '.join(names)}"
        raise FitError(msg)


def fit_measured(
    spec: PlanSpec,
    models: Sequence[ProfileModel],
    backends: Sequence[Backend],
    profiler: Profiler,
    *,
    devices: Iterable[str] | None = None,
    quality: Mapping[str, Mapping[str, float]] | None = None,
    progress: Progress = lambda _: None,
) -> FitReport:
    """Profile ``models`` here in stages and plan over every variant measured.

    With several models (a family), ForgePlan chooses among all their variants at once:
    the objective decides which model, backend and precision wins (module docstring).
    """
    _check_models(models)
    wanted = None if devices is None else list(devices)
    first = plan_grid(models, backends, [Precision.FP32, Precision.FP16], wanted)
    if not first:
        msg = f"no installed backend runs {', '.join(m.name for m in models)} here at FP32 or FP16"
        raise FitError(msg)
    notes: list[str] = []
    outcomes = _run_stage(profiler, "fp32-fp16", first, progress)
    candidates = _measured_candidates(profiler, _usable(outcomes), models, quality)
    result = plan(spec, candidates)
    stages = [Stage("fp32-fp16", tuple(outcomes), result.verdict)]
    stopped = any(o.status is CellStatus.NOT_RUN for o in outcomes)
    if result.plan is not None:
        notes.append("a feasible plan needs no quantization; INT8 was not tried")
    elif stopped:
        notes.append("profiling stopped for low free memory; INT8 was not tried")
    else:
        second = plan_grid(models, backends, [Precision.INT8], wanted)
        uncalibrated = sorted({c.model.name for c in second if c.model.calibration_dir is None})
        if not second:
            notes.append("no installed backend runs INT8 here")
        elif uncalibrated:
            notes.append(
                f"INT8 may help but needs a calibration set for {', '.join(uncalibrated)}: make "
                "one with `edgeforge data calibration` and give --calibration MODEL=DIR"
            )
        calibrated = [c for c in second if c.model.calibration_dir is not None]
        if calibrated:
            more = _run_stage(profiler, "int8", calibrated, progress)
            outcomes = outcomes + more
            candidates = _measured_candidates(profiler, _usable(outcomes), models, quality)
            result = plan(spec, candidates)
            stages.append(Stage("int8", tuple(more), result.verdict))
    failed = [o for stage in stages for o in stage.outcomes if o.status is CellStatus.FAILED]
    if failed:
        notes.append(f"{len(failed)} cell(s) failed; their variants were not planned on")
    report = FitReport(
        spec=spec,
        models={m.name: hash_file(m.path) for m in models},
        evidence=Evidence.MEASURED,
        device=profiler.fingerprint.hostname,
        result=result,
        candidates=tuple(candidates),
        stages=stages,
        notes=notes,
    )
    if result.plan is not None:
        report.model_file = _measured_file(models, profiler.variants, result.plan)
    return report


def _measured_file(
    models: Sequence[ProfileModel], variants: Variants, chosen: Candidate
) -> ModelFile:
    """The file the measured plan ran: a source, or a copy kept by the profiler."""
    found = _model_files(models, variants).get(chosen.model_artifact)
    if found is None:
        msg = f"the planned file {chosen.model_artifact} of {chosen.label} is no longer there"
        raise FitError(msg)
    return ModelFile(found[1], chosen.model_artifact, made_now=False)


@dataclass(frozen=True)
class Setup:
    """How a model is run, without the model: backend, device type, precision, threads."""

    backend: str
    device: str
    precision: str
    threads: int | None

    @property
    def label(self) -> str:
        """``backend/device precision [tN]``."""
        threads = f" t{self.threads}" if self.threads is not None else ""
        return f"{self.backend}/{self.device} {self.precision}{threads}"


def prediction_setups(
    examples: Sequence[Example], target: str, backends: Iterable[str] | None = None
) -> tuple[list[Setup], list[str]]:
    """Setups to predict for ``target``, and notes on how they were chosen.

    The target's own setups when the data has any (they ran there); otherwise only CPU
    setups seen on other devices, because every device has a CPU but not every GPU
    backend. ``backends`` narrows the result.
    """

    def setup(example: Example) -> Setup:
        c = example.configuration
        return Setup(c.backend, c.device, c.precision, c.threads)

    notes: list[str] = []
    own = {setup(e) for e in examples if e.device == target}
    if own:
        chosen = own
    else:
        chosen = {setup(e) for e in examples if e.configuration.device == "CPU"}
        notes.append(
            f"no data from {target}: predicting the CPU setups measured elsewhere; "
            "check that their backends are installed there"
        )
    if backends is not None:
        allowed = set(backends)
        chosen = {s for s in chosen if s.backend in allowed}
    return sorted(chosen, key=lambda s: s.label), notes


def _converts_on_load(backend: str) -> bool | None:
    from edgeforge.backends import BackendError, get_backend  # noqa: PLC0415

    try:
        return get_backend(backend).converts_on_load
    except BackendError:
        return None


@dataclass(frozen=True)
class TrainingData:
    """What ForgePredict learns from: a protocol's collected variants and their context."""

    examples: Sequence[Example]
    roles: Mapping[str, SplitRole]
    """Frozen split role by configuration key; variants without a role are not used."""
    model_features: Mapping[str, ModelFeatures]
    """Graph features of each training model, by curated id."""
    devices: Mapping[str, DeviceProfile]
    """Discovery profile of every device in the data, and of the target."""


@dataclass(frozen=True)
class _Predicted:
    """Predicted evidence per setup."""

    values: dict[Setup, dict[str, float]]
    missing: dict[Setup, dict[str, str]]
    table: dict[str, dict[str, dict[str, float | None]]]


def _predict_setups(
    featurizer: Featurizer,
    train: Sequence[Example],
    calibration: Sequence[Example],
    queries: Sequence[tuple[Setup, Example]],
    *,
    seed: int,
    grid: Mapping[str, tuple[Any, ...]],
    notes: list[str],
    progress: Progress,
) -> _Predicted:
    from edgeforge.predict.model import ForgePredict  # noqa: PLC0415

    setups = [s for s, _ in queries]
    out = _Predicted(
        {s: {} for s in setups}, {s: {} for s in setups}, {s.label: {} for s in setups}
    )
    for metric in PREDICTED_METRICS:
        metric_train = [e for e in train if metric in e.values]
        metric_calibration = [e for e in calibration if metric in e.values]
        if not metric_train:
            msg = f"no training variants with {metric.value} in the collected data"
            raise FitError(msg)
        progress(f"fitting ForgePredict for {metric.value} on {len(metric_train)} variants")
        predictor = ForgePredict.fit(
            featurizer, metric_train, metric_calibration, metric, seed=seed, grid=grid
        )
        if predictor.quantile is None:
            notes.append(
                f"{metric.value}: {predictor.calibrated_on} calibration variants are too few "
                "for a bounded interval, so its predictions are no evidence"
            )
        predictions = predictor.predict([e for _, e in queries])
        for setup, prediction in zip(setups, predictions, strict=True):
            out.table[setup.label][metric.value] = {
                "value": prediction.value,
                "low": prediction.low,
                "high": prediction.high,
            }
            if prediction.high is None:
                out.missing[setup][metric.value] = "predicted, but the interval is unbounded"
            else:
                out.values[setup][metric.value] = prediction.high
    return out


def fit_predicted(
    spec: PlanSpec,
    model: ProfileModel,
    features: ModelFeatures,
    data: TrainingData,
    *,
    target: str,
    variants: Variants,
    backends: Iterable[str] | None = None,
    quality: Mapping[str, Mapping[str, float]] | None = None,
    seed: int = 0,
    grid: Mapping[str, tuple[Any, ...]] | None = None,
    make_file: bool = True,
    progress: Progress = lambda _: None,
) -> FitReport:
    """Predict every setup of ``model`` on ``target`` and plan (module docstring)."""
    from edgeforge.predict.dataset import H1_TRAINING_MODELS, Example, select  # noqa: PLC0415
    from edgeforge.predict.features import op_vocabulary  # noqa: PLC0415
    from edgeforge.predict.model import GRID, Featurizer  # noqa: PLC0415
    from edgeforge.research.configurations import Configuration  # noqa: PLC0415

    if target not in data.devices:
        msg = f"no discovery profile for {target}; give --profile {target}=FILE[,FILE...]"
        raise FitError(msg)
    key = f"fit:{model.name}"
    train, calibration = (
        select(data.examples, models=H1_TRAINING_MODELS, roles=[role], role_of=data.roles)
        for role in (SplitRole.TRAIN, SplitRole.CALIBRATION)
    )
    setups, notes = prediction_setups([*train, *calibration], target, backends)
    if not setups:
        msg = f"no setup to predict for {target}"
        raise FitError(msg)
    operators = op_vocabulary([data.model_features[m] for m in sorted(data.model_features)])
    featurizer = Featurizer({**data.model_features, key: features}, data.devices, operators)
    configurations = {
        s: Configuration(key, s.backend, s.device, s.precision, s.threads) for s in setups
    }
    predicted = _predict_setups(
        featurizer,
        train,
        calibration,
        [(s, Example(configurations[s], target, {})) for s in setups],
        seed=seed,
        grid=grid or GRID,
        notes=notes,
        progress=progress,
    )
    model_sha = hash_file(model.path)
    candidates = []
    for setup in setups:
        artifact = _known_artifact(model, variants, setup, model_sha)
        known = dict(predicted.values[setup])
        if artifact is not None:
            known.update((quality or {}).get(artifact, {}))
        why = dict(predicted.missing[setup])
        for metric in spec.limits:
            if metric not in known and metric not in why:
                why[metric] = _why_unpredicted(metric, artifact)
        candidates.append(
            Candidate(
                label=f"{model.name} {setup.label}",
                manifest_hash=configurations[setup].key,
                model_artifact=artifact or "",
                backend=setup.backend,
                device=setup.device,
                precision=setup.precision,
                threads=setup.threads,
                values=known,
                missing=why,
                source=model_sha,
            )
        )
    result = plan(spec, candidates)
    notes.append("limits on predicted metrics are checked at the upper end of the 90% interval")
    report = FitReport(
        spec=spec,
        models={model.name: model_sha},
        evidence=Evidence.PREDICTED,
        device=target,
        result=result,
        candidates=tuple(candidates),
        predictions=predicted.table,
        notes=notes,
    )
    if result.plan is not None:
        chosen = next(s for s in setups if f"{model.name} {s.label}" == result.plan.label)
        report.model_file = _predicted_file(model, variants, chosen, make_file, notes)
    return report


def _known_artifact(
    model: ProfileModel, variants: Variants, setup: Setup, source_sha: str
) -> str | None:
    """The hash of the file this setup would run, when that file exists already."""
    precision = Precision(setup.precision)
    if precision is Precision.FP32 or (
        precision is Precision.FP16 and _converts_on_load(setup.backend)
    ):
        return source_sha
    path = variants.path_for(model, precision)
    return hash_file(path) if path.is_file() else None


def _why_unpredicted(metric: str, artifact: str | None) -> str:
    if metric in {m.value for m in QualityMetricName}:
        if artifact is None:
            return "this setup's model file is not made yet, so it has no accuracy evidence"
        return "no accuracy evidence for this model file"
    return "not predicted by ForgePredict v0 (p50 latency and peak memory only); measure it"


def _predicted_file(
    model: ProfileModel, variants: Variants, setup: Setup, make_file: bool, notes: list[str]
) -> ModelFile | None:
    """The planned setup's file, made if needed and allowed."""
    precision = Precision(setup.precision)
    converts = _converts_on_load(setup.backend) if precision is Precision.FP16 else False
    if precision is Precision.FP32 or converts:
        return ModelFile(model.path, hash_file(model.path), made_now=False)
    if converts is None:
        notes.append(f"{setup.backend} is unknown here; whether it needs an FP16 file is too")
        return None
    path = variants.path_for(model, precision)
    existed = path.is_file()
    if not existed and not make_file:
        notes.append(f"the plan needs {path.name}; it was not made (--no-make)")
        return None
    if precision is Precision.INT8 and model.calibration_dir is None:
        notes.append(
            "the plan is INT8: make a calibration set with `edgeforge data calibration` and "
            "run fit again with --calibration DIR to get the file"
        )
        return None
    try:
        made = variants.variant(model, precision)
    except (ProfileError, RuntimeError, OSError, ValueError) as exc:
        notes.append(f"making the {precision.value} file failed: {exc}")
        return None
    if precision is Precision.INT8 and not existed:
        notes.append(
            "the INT8 file's accuracy is not measured; check it with `edgeforge eval quantized`"
        )
    return ModelFile(made, hash_file(made), made_now=not existed)
