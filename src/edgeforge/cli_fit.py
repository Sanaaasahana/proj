"""The ``fit`` command (ADR 0042): model + device + plan spec -> one report."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from edgeforge.contracts.plan import PlanSpec
    from edgeforge.fit import FitReport
    from edgeforge.profile import ProfileModel


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``fit``."""
    fit = commands.add_parser(
        "fit",
        help="Fit a model to a device under a plan spec: evidence, plan, files, one report.",
        description=(
            "Gather evidence for one model (or a family) on one device, plan against the spec with "
            "ForgePlan, and make the file the plan needs. With --evidence measure (the "
            "default) the model is profiled here: FP32 and FP16 first, INT8 only if that "
            "finds no feasible plan and a calibration set is given. With --evidence "
            "predict nothing is run: ForgePredict is fitted on a protocol's collected "
            "data and limits are checked at the upper end of its 90%% interval. Exit "
            "status 0 when a feasible plan is found, 1 otherwise."
        ),
    )
    fit.add_argument("spec", type=Path, help="Plan spec (YAML or JSON).")
    fit.add_argument(
        "--model",
        action="append",
        required=True,
        help="Curated model id or path to an .onnx file; repeat it to fit a family "
        "(measuring only): the plan then chooses among every model's variants.",
    )
    fit.add_argument("--db", required=True, help="Database URL or SQLite file path.")
    fit.add_argument(
        "--evidence",
        choices=("measure", "predict"),
        default="measure",
        help="Measure here, or predict from collected data (default: %(default)s).",
    )
    fit.add_argument(
        "--calibration",
        action="append",
        default=[],
        metavar="[MODEL=]DIR",
        help="Calibration set for INT8 (curated models only); without one INT8 is not made.",
    )
    fit.add_argument(
        "--quality", type=Path, default=None, help="Accuracy evidence file (YAML or JSON)."
    )
    fit.add_argument(
        "--backend", action="append", default=None, help="Only this backend; repeatable."
    )
    fit.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Where FP16/INT8 copies are kept (default: <store>/../profile-variants, or "
        "./fit-variants when predicting).",
    )
    fit.add_argument(
        "--reduce-range", action="store_true", help="Quantize with 7-bit weights (no VNNI)."
    )
    fit.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    fit.add_argument("--out", type=Path, default=None, help="Write the report (JSON).")

    measure = fit.add_argument_group("measuring (--evidence measure)")
    measure.add_argument("--store", type=Path, default=None, help="Local artifact store.")
    measure.add_argument(
        "--device", action="append", default=None, help="Only this device (CPU, GPU); repeatable."
    )
    measure.add_argument("--repeats", type=int, default=5, help="Repeats per cell (default: 5).")
    measure.add_argument("--warmup", type=int, default=10, help="Untimed runs per repeat.")
    measure.add_argument("--runs", type=int, default=50, help="Timed runs per repeat.")
    measure.add_argument("--threads", type=int, default=None, help="Runtime threads.")
    measure.add_argument("--timeout", type=float, default=600.0, help="Seconds per repeat.")
    measure.add_argument("--memory-mb", type=int, default=4096, help="MiB per repeat.")
    measure.add_argument(
        "--min-free-gb",
        type=float,
        default=3.0,
        help="Stop when free memory drops below this many GiB (default: %(default)s).",
    )
    measure.add_argument("--home", type=Path, default=None, help="Agent state directory.")

    predict = fit.add_argument_group("predicting (--evidence predict)")
    predict.add_argument("--protocol", default="P2-H1", help="Collected protocol to learn from.")
    predict.add_argument(
        "--target", default=None, help="Device name to predict for (one of --profile's)."
    )
    predict.add_argument(
        "--profile",
        action="append",
        default=[],
        metavar="NAME=FILE[,FILE...]",
        help="A device's `device discover --bench` outputs; every training device and "
        "the target need one.",
    )
    predict.add_argument("--seed", type=int, default=0, help="Training seed (default: 0).")
    predict.add_argument(
        "--no-make",
        action="store_true",
        help="Do not quantize or convert the planned file; only report it.",
    )


def calibration_dirs(values: Sequence[str], models: Sequence[str]) -> dict[str, Path]:
    """``--calibration`` values by model: ``MODEL=DIR``, or a bare ``DIR`` for one model.

    A value is ``MODEL=DIR`` only when the part before ``=`` names a model being fitted,
    so a folder whose name contains ``=`` still works as a bare ``DIR``.
    """
    found: dict[str, Path] = {}
    for value in values:
        name, sep, folder = value.partition("=")
        if sep and name in models:
            if not folder:
                msg = f"--calibration {value!r} names no folder"
                raise ValueError(msg)
        elif len(models) == 1:
            name, folder = models[0], value
        else:
            msg = f"with several models, --calibration takes MODEL=DIR, got {value!r}"
            raise ValueError(msg)
        if name in found:
            msg = f"--calibration given twice for {name}"
            raise ValueError(msg)
        found[name] = Path(folder)
    return found


def _models(args: argparse.Namespace) -> list[ProfileModel]:
    from edgeforge.profile import file_model, zoo_model  # noqa: PLC0415
    from edgeforge.zoo import default_cache_dir  # noqa: PLC0415

    if len(set(args.model)) != len(args.model):
        msg = "a model is named twice"
        raise ValueError(msg)
    if len(args.model) > 1 and args.evidence == "predict":
        msg = "--evidence predict fits one model at a time"
        raise ValueError(msg)
    calibrations = calibration_dirs(args.calibration, args.model)
    models = []
    for spec in args.model:
        if spec.lower().endswith(".onnx"):
            models.append(file_model(Path(spec), calibrations.get(spec)))
        else:
            cache = args.cache_dir or default_cache_dir()
            models.append(zoo_model(spec, cache, calibrations.get(spec)))
    return models


def _measure(
    args: argparse.Namespace,
    spec: PlanSpec,
    models: list[ProfileModel],
    quality: dict[str, dict[str, float]] | None,
) -> FitReport:
    from edgeforge.backends import get_backend, installed_backends  # noqa: PLC0415
    from edgeforge.cli_profile import _fingerprint  # noqa: PLC0415
    from edgeforge.db.devices import DeviceRegistry  # noqa: PLC0415
    from edgeforge.db.engine import make_engine, sqlite_url  # noqa: PLC0415
    from edgeforge.db.migrate import upgrade  # noqa: PLC0415
    from edgeforge.db.results import ResultStore  # noqa: PLC0415
    from edgeforge.fit import FitError, fit_measured  # noqa: PLC0415
    from edgeforge.profile import GIB, Profiler, Protocol, Variants  # noqa: PLC0415
    from edgeforge.runner import Limits  # noqa: PLC0415
    from edgeforge.storage.local import LocalArtifactStore  # noqa: PLC0415

    if args.store is None:
        msg = "--evidence measure needs --store"
        raise ValueError(msg)
    if min(args.repeats, args.runs) < 1 or args.warmup < 0:
        msg = "--repeats and --runs must be at least 1, --warmup at least 0"
        raise ValueError(msg)
    if args.threads is not None and args.threads < 1:
        msg = "--threads must be at least 1"
        raise ValueError(msg)
    backends = (
        [get_backend(name) for name in args.backend] if args.backend else list(installed_backends())
    )
    fingerprint = _fingerprint(args.home)
    if fingerprint is None:
        msg = "this machine could not be fingerprinted"
        raise FitError(msg)
    engine = make_engine(args.db if "://" in args.db else sqlite_url(Path(args.db)))
    upgrade(engine)
    profiler = Profiler(
        fingerprint=fingerprint,
        device_id=DeviceRegistry(engine).register(fingerprint, name=fingerprint.hostname),
        results=ResultStore(engine),
        store=LocalArtifactStore(args.store),
        variants=Variants(
            args.work_dir or args.store.resolve().parent / "profile-variants",
            reduce_range=args.reduce_range,
        ),
        protocol=Protocol(
            warmup_runs=args.warmup,
            measured_runs=args.runs,
            repeats=args.repeats,
            threads=args.threads,
        ),
        limits=Limits(timeout_s=args.timeout, memory_bytes=args.memory_mb * 1024 * 1024),
        min_free_bytes=int(args.min_free_gb * GIB),
    )
    return fit_measured(
        spec,
        models,
        backends,
        profiler,
        devices=args.device,
        quality=quality,
        progress=lambda line: print(line, flush=True),
    )


def _predict(
    args: argparse.Namespace,
    spec: PlanSpec,
    models: list[ProfileModel],
    quality: dict[str, dict[str, float]] | None,
) -> FitReport:
    from edgeforge.cli_predict import _devices  # noqa: PLC0415
    from edgeforge.db.engine import make_engine, sqlite_url  # noqa: PLC0415
    from edgeforge.db.experiments import ExperimentStore  # noqa: PLC0415
    from edgeforge.db.results import ResultStore  # noqa: PLC0415
    from edgeforge.fit import TrainingData, fit_predicted  # noqa: PLC0415
    from edgeforge.predict.dataset import (  # noqa: PLC0415
        H1_TRAINING_MODELS,
        DatasetError,
        configuration_roles,
        load_examples,
    )
    from edgeforge.predict.features import model_features  # noqa: PLC0415
    from edgeforge.profile import Variants, zoo_model  # noqa: PLC0415
    from edgeforge.research.collect import resolve_protocol  # noqa: PLC0415
    from edgeforge.zoo import default_cache_dir  # noqa: PLC0415

    if args.target is None:
        msg = "--evidence predict needs --target NAME"
        raise ValueError(msg)
    if not args.profile:
        msg = "--evidence predict needs --profile NAME=FILE[,FILE...] for each device"
        raise ValueError(msg)
    protocol = resolve_protocol(args.protocol)
    devices = _devices(args.profile)
    engine = make_engine(args.db if "://" in args.db else sqlite_url(Path(args.db)))
    examples = load_examples(ExperimentStore(engine), ResultStore(engine), protocol.id)
    if not examples:
        msg = f"no settled {protocol.id} variants in {args.db}"
        raise DatasetError(msg)
    unprofiled = sorted({e.device for e in examples} - set(devices))
    if unprofiled:
        msg = f"--profile is missing for devices in the data: {', '.join(unprofiled)}"
        raise ValueError(msg)
    cache = args.cache_dir or default_cache_dir()
    training = {m: model_features(zoo_model(m, cache).path) for m in H1_TRAINING_MODELS}
    return fit_predicted(
        spec,
        models[0],
        model_features(models[0].path),
        TrainingData(examples, configuration_roles(), training, devices),
        target=args.target,
        variants=Variants(args.work_dir or Path("fit-variants"), reduce_range=args.reduce_range),
        backends=args.backend,
        quality=quality,
        seed=args.seed,
        make_file=not args.no_make,
        progress=lambda line: print(line, file=sys.stderr, flush=True),
    )


def _print(report: FitReport) -> None:
    result = report.result
    print(
        f"{', '.join(report.models)} on {report.device} ({report.evidence.value}): "
        f"{len(report.candidates)} variants, {result.verdict.value}"
    )
    for stage in report.stages:
        print(f"stage {stage.name}: {len(stage.outcomes)} cells, {stage.verdict.value}")
    objective = report.spec.objective
    if result.plan is not None:
        print(f"plan: {result.plan.label} ({objective} {result.plan.values[objective]:g})")
    for assessment in result.undecided:
        missing = "; ".join(
            f"{m}: {assessment.candidate.why_missing(m)}" for m in assessment.unknown
        )
        print(f"needs evidence: {assessment.candidate.label} ({missing})")
    if result.relaxation is not None:
        print(f"minimal relaxation (rungs used: {result.relaxation.rungs_used}):")
        for change in result.relaxation.changes:
            print(f"  {change.describe()}")
        print(f"  makes feasible: {', '.join(result.relaxation.enables)}")
    for aside in result.set_aside:
        print(f"set aside: {aside.candidate.label} ({aside.reason})")
    if report.model_file is not None:
        made = " (made now)" if report.model_file.made_now else ""
        print(f"model file: {report.model_file.path}{made}")
    for note in (*result.notes, *report.notes):
        print(f"note: {note}")


def fit(args: argparse.Namespace) -> int:
    """``edgeforge fit``."""
    from edgeforge.contracts.io import ContractError, load_file  # noqa: PLC0415
    from edgeforge.contracts.plan import PlanSpec, QualityEvidence  # noqa: PLC0415
    from edgeforge.fit import FitError  # noqa: PLC0415

    try:
        spec = load_file(PlanSpec, args.spec)
        quality = load_file(QualityEvidence, args.quality).values() if args.quality else None
        models = _models(args)
        report = (_measure if args.evidence == "measure" else _predict)(args, spec, models, quality)
    except ImportError as exc:
        if "sklearn" not in str(exc) and not (exc.name or "").startswith("sklearn"):
            raise
        print(
            "error: predicting needs scikit-learn: pip install 'edgeforge[predict]'",
            file=sys.stderr,
        )
        return 1
    except (ContractError, FitError, OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _print(report)
    if args.out is not None:
        from edgeforge.cli_predict import _finite  # noqa: PLC0415

        args.out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(_finite(report.to_json()), indent=2, allow_nan=False)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if report.ok else 1
