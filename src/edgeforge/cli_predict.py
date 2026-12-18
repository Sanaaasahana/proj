"""The ``predict`` commands (ADR 0040): ForgePredict v0 and the H1 analysis."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from edgeforge.predict.dataset import Example
    from edgeforge.predict.devices import DeviceProfile


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``predict evaluate`` and ``predict export``."""
    predict = commands.add_parser("predict", help="Latency and memory prediction (ForgePredict).")
    actions = predict.add_subparsers(dest="predict_command", metavar="ACTION")
    evaluate = actions.add_parser(
        "evaluate",
        help="Run a protocol's H1 analysis on its collected data.",
        description=(
            "Train ForgePredict and the protocol's baselines in every setting the collected "
            "data allows (held-out family, zero-shot and few-shot device) and report MdAPE "
            "with bootstrap intervals, paired Wilcoxon tests with Holm correction, interval "
            "coverage and the primary outcomes per device. The in-distribution setting reads "
            "final_test configurations and runs only with --final-test."
        ),
    )
    evaluate.add_argument("protocol", help="Protocol id, e.g. P2-H1.")
    source = evaluate.add_mutually_exclusive_group(required=True)
    source.add_argument("--db", help="Database URL or SQLite file path.")
    source.add_argument(
        "--examples",
        type=Path,
        help="A `predict export` file instead of the database (no SQLAlchemy needed).",
    )
    evaluate.add_argument(
        "--device",
        action="append",
        default=[],
        required=True,
        metavar="NAME=FILE[,FILE...]",
        help="A device's `device discover --bench` outputs; repeat for each device.",
    )
    evaluate.add_argument(
        "--final-test",
        action="store_true",
        help="Also evaluate final_test configurations (once, for the reported run).",
    )
    evaluate.add_argument(
        "--exploratory-within-device",
        default=None,
        metavar="NAME",
        help="Instead of the registered analysis, run the EXPLORATORY within-device "
        "analysis for one device (ADR 0044): training family, train/calibration "
        "configurations only, noisy variants left out. Not an H1 result.",
    )
    evaluate.add_argument("--seed", type=int, default=0, help="Training seed (default: 0).")
    evaluate.add_argument(
        "--exclude",
        action="append",
        choices=("noisy", "busy"),
        default=[],
        help="Sensitivity analysis: leave out flagged noisy or busy variants.",
    )
    exporter = actions.add_parser(
        "export",
        help="Write a protocol's settled variants to a JSON file.",
        description=(
            "Write every settled variant of a protocol (configuration, device, measured "
            "values, noisy and busy flags) to JSON, so `predict evaluate --examples` can "
            "analyse it on another machine. Needs the database; not scikit-learn."
        ),
    )
    exporter.add_argument("protocol", help="Protocol id, e.g. P2-H1.")
    exporter.add_argument("--db", required=True, help="Database URL or SQLite file path.")
    exporter.add_argument("--out", type=Path, required=True, help="The JSON file to write.")
    evaluate.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    evaluate.add_argument("--out", type=Path, default=None, help="Write the full report (JSON).")


def _devices(pairs: Sequence[str]) -> dict[str, DeviceProfile]:
    from edgeforge.predict.devices import load_profile  # noqa: PLC0415

    found: dict[str, DeviceProfile] = {}
    for pair in pairs:
        name, sep, files = pair.partition("=")
        paths = [Path(f) for f in files.split(",") if f]
        if not sep or not name or not paths:
            msg = f"--device takes NAME=FILE[,FILE...], got {pair!r}"
            raise ValueError(msg)
        if name in found:
            msg = f"--device given twice for {name}"
            raise ValueError(msg)
        found[name] = load_profile(name, paths)
    return found


def _number(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "inf" if math.isinf(value) else f"{value:.1%}"
    return str(value)


def _print(report: dict[str, Any]) -> None:
    for cell in report["cells"]:
        main = cell["forgepredict"]
        shown = (
            f"MdAPE {main['mdape']:.1%} [{main['low']:.1%}, {main['high']:.1%}]"
            if main
            else "no predictions"
        )
        parts = [
            f"{cell['setting']} {cell['device']} {cell['metric']}: n={cell['variants']}, {shown}"
        ]
        if cell["coverage"] is not None:
            parts.append(f"coverage {_number(cell['coverage'])}")
        for name, comparison in cell["baselines"].items():
            p_value = comparison.get("holm_p_value", comparison.get("p_value"))
            parts.append(
                f"{name} {_number(comparison['mdape'])} "
                f"(n={comparison['predicted']}, p={'-' if p_value is None else f'{p_value:.3g}'}"
                f"{', underpowered' if comparison['underpowered'] else ''})"
            )
        print("; ".join(parts))
        for note in cell["notes"]:
            print(f"  note: {note}")
    for device, outcomes in report.get("primary", {}).items():
        shown = ", ".join(
            f"{name} {'met' if ok else 'not met' if ok is False else 'n/a'}"
            for name, ok in outcomes.items()
        )
        print(f"primary outcomes {device}: {shown}")


def _examples(
    db: str | None, export: Path | None, protocol: str, protocol_hash: str
) -> list[Example]:
    """Settled variants from the database, or from an export file."""
    from edgeforge.predict.dataset import read_export  # noqa: PLC0415

    if export is not None:
        try:
            document = json.loads(export.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            msg = f"{export} is not JSON: {exc}"
            raise ValueError(msg) from exc
        return read_export(document, protocol, protocol_hash)
    from edgeforge.db.engine import make_engine, sqlite_url  # noqa: PLC0415
    from edgeforge.db.experiments import ExperimentStore  # noqa: PLC0415
    from edgeforge.db.results import ResultStore  # noqa: PLC0415
    from edgeforge.predict.dataset import load_examples  # noqa: PLC0415

    if db is None:
        msg = "give --db or --examples"
        raise ValueError(msg)
    engine = make_engine(db if "://" in db else sqlite_url(Path(db)))
    return load_examples(ExperimentStore(engine), ResultStore(engine), protocol)


def export(args: argparse.Namespace) -> int:
    """``edgeforge predict export``."""
    from edgeforge.predict.dataset import DatasetError, export_document  # noqa: PLC0415
    from edgeforge.research.collect import CollectionError, resolve_protocol  # noqa: PLC0415

    try:
        protocol = resolve_protocol(args.protocol)
        examples = _examples(args.db, None, protocol.id, protocol.sha256)
        if not examples:
            msg = f"no settled {protocol.id} variants in {args.db}"
            raise DatasetError(msg)
        document = export_document(protocol.id, protocol.sha256, examples)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    except (CollectionError, DatasetError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    devices = sorted({e.device for e in examples})
    print(
        f"exported {len(examples)} variants of {protocol.id} ({', '.join(devices)}) to {args.out}"
    )
    return 0


def evaluate(args: argparse.Namespace) -> int:
    """``edgeforge predict evaluate``."""
    from edgeforge.predict.analysis import analyse  # noqa: PLC0415
    from edgeforge.predict.dataset import DatasetError, configuration_roles  # noqa: PLC0415
    from edgeforge.predict.devices import DeviceProfileError  # noqa: PLC0415
    from edgeforge.predict.features import FeatureError, model_features  # noqa: PLC0415
    from edgeforge.predict.model import PredictError  # noqa: PLC0415
    from edgeforge.profile import ProfileError, zoo_model  # noqa: PLC0415
    from edgeforge.research.collect import CollectionError, resolve_protocol  # noqa: PLC0415
    from edgeforge.zoo import default_cache_dir  # noqa: PLC0415

    try:
        if args.final_test and args.exploratory_within_device is not None:
            msg = "--final-test cannot be combined with the exploratory analysis"
            raise ValueError(msg)
        protocol = resolve_protocol(args.protocol)
        devices = _devices(args.device)
        examples = _examples(args.db, args.examples, protocol.id, protocol.sha256)
        if not examples:
            msg = f"no settled {protocol.id} variants in {args.db or args.examples}"
            raise DatasetError(msg)
        cache = args.cache_dir or default_cache_dir()
        if args.exploratory_within_device is not None:
            from edgeforge.predict.dataset import H1_TRAINING_MODELS  # noqa: PLC0415
            from edgeforge.predict.explore import explore_within_device  # noqa: PLC0415

            family = {m: model_features(zoo_model(m, cache).path) for m in H1_TRAINING_MODELS}
            report = explore_within_device(
                examples,
                configuration_roles(),
                family,
                devices,
                args.exploratory_within_device,
                seed=args.seed,
                exclude={"noisy", *args.exclude},
                progress=lambda message: print(f"fitting {message}", file=sys.stderr, flush=True),
            )
            models = family
        else:
            models = {m: model_features(zoo_model(m, cache).path) for m in protocol.models}
            report = analyse(
                examples,
                configuration_roles(),
                models,
                devices,
                protocol.devices,
                seed=args.seed,
                final_test=args.final_test,
                exclude=args.exclude,
                progress=lambda message: print(f"fitting {message}", file=sys.stderr, flush=True),
            )
    except ImportError as exc:
        if "sklearn" not in str(exc) and not (exc.name or "").startswith("sklearn"):
            raise
        print(
            "error: ForgePredict needs scikit-learn: pip install 'edgeforge[predict]'",
            file=sys.stderr,
        )
        return 1
    except (
        CollectionError,
        DatasetError,
        DeviceProfileError,
        FeatureError,
        PredictError,
        ProfileError,
        OSError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = {
        "protocol": protocol.id,
        "protocol_hash": protocol.sha256,
        "device_profiles": {name: d.to_json() for name, d in sorted(devices.items())},
        "model_features": {name: f.to_json() for name, f in sorted(models.items())},
        **report,
    }
    if "statement" in report:
        print(report["statement"])
    _print(report)
    if "statement" in report:
        print(report["statement"])
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(_finite(report), indent=2, allow_nan=False)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


def _finite(value: object) -> object:
    """JSON has no infinity: an unbounded width is written as the string "inf"."""
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value > 0 else "-inf" if value < 0 else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value
