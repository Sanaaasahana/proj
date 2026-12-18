"""The ``profile`` and ``gate`` commands (ADR 0036); kept apart from cli.py for size."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from edgeforge.contracts.agent import DeviceFingerprint
    from edgeforge.contracts.plan import PlanSpec
    from edgeforge.plan import PlanResult
    from edgeforge.profile import Cell, ProfileModel
    from edgeforge.runner import Limits

PRECISION_CHOICES = ("fp32", "fp16", "int8")
DEFAULT_GATE_MODEL = "yolox-nano"


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``profile`` and ``gate phase1`` to the top-level parser."""
    profile = commands.add_parser(
        "profile",
        help="Run a model x backend x precision grid here and store every result.",
        description=(
            "Benchmark every runnable combination of the chosen models, backends, devices "
            "and precisions, one at a time, and store each result with its manifest in "
            "the database and the model file in the artifact store. Cells measured before "
            "under the same conditions are skipped unless --again is given. Exit status 1 "
            "if any cell failed or was not run."
        ),
    )
    profile.add_argument("--db", required=True, help="Database URL or SQLite file path.")
    profile.add_argument("--store", type=Path, required=True, help="Local artifact store.")
    profile.add_argument(
        "--model",
        action="append",
        default=None,
        help="Curated model id or path to an .onnx file; repeat it (default: all curated).",
    )
    profile.add_argument(
        "--backend", action="append", default=None, help="Only this backend; repeatable."
    )
    profile.add_argument(
        "--device", action="append", default=None, help="Only this device (CPU, GPU); repeatable."
    )
    profile.add_argument(
        "--precision",
        action="append",
        choices=PRECISION_CHOICES,
        default=None,
        help="Only this precision; repeatable (default: fp32, fp16, int8).",
    )
    profile.add_argument(
        "--calibration",
        action="append",
        default=[],
        metavar="MODEL=DIR",
        help="Calibration set for a curated model's INT8 cells; without one they are skipped.",
    )
    profile.add_argument(
        "--reduce-range",
        action="store_true",
        help="Quantize with 7-bit weights (CPUs without VNNI).",
    )
    profile.add_argument("--repeats", type=int, default=5, help="Repeats per cell (default: 5).")
    profile.add_argument("--warmup", type=int, default=10, help="Untimed runs per repeat.")
    profile.add_argument("--runs", type=int, default=50, help="Timed runs per repeat.")
    profile.add_argument(
        "--threads", type=int, default=None, help="Runtime threads (default: the runtime's)."
    )
    profile.add_argument("--timeout", type=float, default=600.0, help="Seconds per repeat.")
    profile.add_argument("--memory-mb", type=int, default=4096, help="MiB per repeat.")
    profile.add_argument(
        "--min-free-gb",
        type=float,
        default=3.0,
        help="Stop when free memory drops below this many GiB (default: %(default)s).",
    )
    profile.add_argument("--again", action="store_true", help="Measure recorded cells again.")
    profile.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Where FP16/INT8 copies are kept (default: <store>/../profile-variants).",
    )
    profile.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    profile.add_argument("--home", type=Path, default=None, help="Agent state directory.")
    profile.add_argument("--out", type=Path, default=None, help="Also write outcomes (JSON).")
    profile.add_argument("--dry-run", action="store_true", help="Print the grid and run nothing.")

    plan = commands.add_parser(
        "plan",
        help="Plan against a spec over the variants profiled on a device (ForgePlan v0).",
        description=(
            "Check every profiled variant of one device against a plan spec's hard limits "
            "and print the verdict (feasible, infeasible, insufficient evidence), the best "
            "variant on the objective, the Pareto front, and for an infeasible spec the "
            "minimal relaxation its degradations permit. Exit status 0 when feasible, 1 "
            "otherwise."
        ),
    )
    plan.add_argument("spec", type=Path, help="Plan spec (YAML or JSON).")
    plan.add_argument("--db", required=True, help="Database URL or SQLite file path.")
    plan.add_argument(
        "--device-id",
        default=None,
        help="Device to plan for (default: the only device with results).",
    )
    plan.add_argument(
        "--quality", type=Path, default=None, help="Accuracy evidence file (YAML or JSON)."
    )
    plan.add_argument(
        "--variants-dir",
        type=Path,
        default=None,
        help="Profile variants folder, to name FP16/INT8 files after their source model.",
    )
    plan.add_argument("--json", action="store_true", help="Print the full result as JSON.")

    gate = commands.add_parser("gate", help="Run a phase gate's measurements on this machine.")
    gate_commands = gate.add_subparsers(dest="gate_command", metavar="GATE")
    phase1 = gate_commands.add_parser(
        "phase1",
        help="Latency stability (p50 CV) and memory accuracy (known allocation).",
        description=(
            "Run the Phase 1 measurement gate: a curated model on ONNX Runtime CPU "
            "(p50 latency CV over repeats) and a known allocation read by the job runner. "
            "Exit status 0 when both pass, 1 otherwise."
        ),
    )
    phase1.add_argument(
        "--model",
        default=DEFAULT_GATE_MODEL,
        help="Curated model id (default: %(default)s).",
    )
    phase1.add_argument("--repeats", type=int, default=10, help="Repeats (default: 10).")
    phase1.add_argument("--threads", type=int, default=4, help="Runtime threads (default: 4).")
    phase1.add_argument("--warmup", type=int, default=10, help="Untimed runs per repeat.")
    phase1.add_argument("--runs", type=int, default=50, help="Timed runs per repeat.")
    phase1.add_argument("--max-cv", type=float, default=0.05, help="CV limit (default: 0.05).")
    phase1.add_argument(
        "--allocation-mib", type=int, default=500, help="Known allocation (default: 500)."
    )
    phase1.add_argument(
        "--tolerance", type=float, default=0.05, help="Allowed relative error (default: 0.05)."
    )
    phase1.add_argument(
        "--min-free-gb", type=float, default=3.0, help="Refuse below this free memory."
    )
    phase1.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    phase1.add_argument("--home", type=Path, default=None, help="Agent state directory.")
    phase1.add_argument("--out", type=Path, default=None, help="Also write the report (JSON).")


def _fingerprint(home: Path | None) -> DeviceFingerprint | None:
    from edgeforge.agent.fingerprint import DiscoveryError, discover  # noqa: PLC0415
    from edgeforge.agent.identity import (  # noqa: PLC0415
        MachineIdError,
        default_agent_home,
        load_or_create_machine_id,
    )

    try:
        return discover(load_or_create_machine_id(home or default_agent_home())).fingerprint
    except (DiscoveryError, MachineIdError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None


def _calibrations(pairs: Sequence[str]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for pair in pairs:
        name, sep, folder = pair.partition("=")
        if not sep or not name or not folder:
            msg = f"--calibration takes MODEL=DIR, got {pair!r}"
            raise ValueError(msg)
        if name in found:
            msg = f"--calibration given twice for {name}"
            raise ValueError(msg)
        found[name] = Path(folder)
    return found


def _models(
    specs: Sequence[str] | None, cache_dir: Path, calibrations: dict[str, Path]
) -> list[ProfileModel]:
    from edgeforge.profile import ProfileError, file_model, zoo_model  # noqa: PLC0415
    from edgeforge.zoo import load_registry  # noqa: PLC0415

    chosen = list(specs) if specs else [m.id for m in load_registry().models]
    if len(set(chosen)) != len(chosen):
        msg = "a model is named twice"
        raise ProfileError(msg)
    unused = set(calibrations) - set(chosen)
    if unused:
        msg = f"--calibration for models not profiled: {', '.join(sorted(unused))}"
        raise ProfileError(msg)
    models = []
    for spec in chosen:
        if spec.lower().endswith(".onnx"):
            models.append(file_model(Path(spec), calibrations.get(spec)))
        else:
            models.append(zoo_model(spec, cache_dir, calibrations.get(spec)))
    return models


def _plan(args: argparse.Namespace) -> tuple[list[Cell], Limits] | None:
    """The grid and per-repeat limits from the arguments; None after printing why not."""
    from edgeforge.backends import BackendError, get_backend, installed_backends  # noqa: PLC0415
    from edgeforge.contracts.benchmark import Precision  # noqa: PLC0415
    from edgeforge.profile import ProfileError, plan_grid  # noqa: PLC0415
    from edgeforge.runner import Limits  # noqa: PLC0415
    from edgeforge.zoo import default_cache_dir  # noqa: PLC0415

    try:
        if min(args.repeats, args.runs) < 1 or args.warmup < 0:
            msg = "--repeats and --runs must be at least 1, --warmup at least 0"
            raise ValueError(msg)
        if args.threads is not None and args.threads < 1:
            msg = "--threads must be at least 1"
            raise ValueError(msg)
        calibrations = _calibrations(args.calibration)
        models = _models(args.model, args.cache_dir or default_cache_dir(), calibrations)
        backends = (
            [get_backend(name) for name in args.backend]
            if args.backend
            else list(installed_backends())
        )
        precisions = [Precision(p) for p in (args.precision or PRECISION_CHOICES)]
        cells = plan_grid(models, backends, precisions, args.device)
        limits = Limits(timeout_s=args.timeout, memory_bytes=args.memory_mb * 1024 * 1024)
    except (ProfileError, BackendError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None
    return cells, limits


def profile(args: argparse.Namespace) -> int:
    """``edgeforge profile``."""
    from edgeforge.db.devices import DeviceRegistry  # noqa: PLC0415
    from edgeforge.db.engine import make_engine, sqlite_url  # noqa: PLC0415
    from edgeforge.db.migrate import upgrade  # noqa: PLC0415
    from edgeforge.db.results import ResultStore  # noqa: PLC0415
    from edgeforge.profile import (  # noqa: PLC0415
        GIB,
        CellStatus,
        Profiler,
        ProfileReport,
        Protocol,
        Variants,
    )
    from edgeforge.storage.local import LocalArtifactStore  # noqa: PLC0415

    planned = _plan(args)
    if planned is None:
        return 1
    cells, limits = planned
    if not cells:
        print("error: nothing to run: no installed backend runs these models here", file=sys.stderr)
        return 1
    if args.dry_run:
        for cell in cells:
            print(cell.label)
        print(f"{len(cells)} cells")
        return 0
    fingerprint = _fingerprint(args.home)
    if fingerprint is None:
        return 1
    try:
        engine = make_engine(args.db if "://" in args.db else sqlite_url(Path(args.db)))
        upgrade(engine)
        device_id = DeviceRegistry(engine).register(fingerprint, name=fingerprint.hostname)
        store = LocalArtifactStore(args.store)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    profiler = Profiler(
        fingerprint=fingerprint,
        device_id=device_id,
        results=ResultStore(engine),
        store=store,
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
        limits=limits,
        min_free_bytes=int(args.min_free_gb * GIB),
        again=args.again,
    )
    report = ProfileReport()
    print(f"profiling {len(cells)} cells on {fingerprint.hostname} (device {device_id})")
    for number, outcome in enumerate(profiler.run(cells), start=1):
        report.outcomes.append(outcome)
        detail = f": {outcome.detail}" if outcome.detail else ""
        print(f"[{number}/{len(cells)}] {outcome.label} {outcome.status.value}{detail}", flush=True)
    counts = ", ".join(f"{report.count(s)} {s.value}" for s in CellStatus if report.count(s))
    print(counts)
    if args.out is not None:
        document = {
            "device_id": str(device_id),
            "fingerprint_id": fingerprint.fingerprint_id,
            "outcomes": [o.to_json() for o in report.outcomes],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return 0 if report.ok else 1


def gate_phase1(args: argparse.Namespace) -> int:
    """``edgeforge gate phase1``."""
    from edgeforge.gate import GateError, Phase1Gate  # noqa: PLC0415
    from edgeforge.profile import GIB, ProfileError, zoo_model  # noqa: PLC0415
    from edgeforge.zoo import default_cache_dir  # noqa: PLC0415

    fingerprint = _fingerprint(args.home)
    if fingerprint is None:
        return 1
    try:
        model = zoo_model(args.model, args.cache_dir or default_cache_dir())
        gate = Phase1Gate(
            model=model,
            fingerprint=fingerprint,
            repeats=args.repeats,
            threads=args.threads,
            warmup_runs=args.warmup,
            measured_runs=args.runs,
            max_cv=args.max_cv,
            allocation_mib=args.allocation_mib,
            tolerance=args.tolerance,
            min_free_bytes=int(args.min_free_gb * GIB),
        )
        checks = gate.run_all()
    except (GateError, ProfileError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for check in checks:
        print(f"{'PASS' if check.passed else 'FAIL'} {check.name}: {check.summary}")
    report = gate.report(checks)
    print("phase 1 gate: " + ("PASSED" if report["passed"] else "FAILED"))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


def _model_names(variants_dir: Path | None) -> tuple[dict[str, str], dict[str, str]]:
    """Readable names by model file hash (curated models, and copies made from them), and
    each copy's source model hash, from the quantization records in ``variants_dir``."""
    from edgeforge.contracts.io import ContractError, load_file  # noqa: PLC0415
    from edgeforge.contracts.quantization import QuantizationRecord  # noqa: PLC0415
    from edgeforge.quantize import RECORD_SUFFIX  # noqa: PLC0415
    from edgeforge.zoo import load_registry  # noqa: PLC0415

    names = {m.sha256: m.id for m in load_registry().models}
    sources: dict[str, str] = {}
    if variants_dir is None or not variants_dir.is_dir():
        return names, sources
    for path in sorted(variants_dir.glob(f"*{RECORD_SUFFIX}")):
        try:
            record = load_file(QuantizationRecord, path)
        except (ContractError, OSError) as exc:
            print(f"warning: skipping {path.name}: {exc}", file=sys.stderr)
            continue
        sources[record.output_sha256] = record.source_sha256
        source = names.get(record.source_sha256)
        if source is not None:
            names.setdefault(record.output_sha256, source)
    return names, sources


def plan(args: argparse.Namespace) -> int:
    """``edgeforge plan``."""
    import uuid  # noqa: PLC0415

    from edgeforge.contracts.io import ContractError, load_file  # noqa: PLC0415
    from edgeforge.contracts.plan import PlanSpec, QualityEvidence  # noqa: PLC0415
    from edgeforge.db.engine import make_engine, sqlite_url  # noqa: PLC0415
    from edgeforge.db.results import ResultStore  # noqa: PLC0415
    from edgeforge.plan import candidates_from_records  # noqa: PLC0415
    from edgeforge.plan import plan as make_plan  # noqa: PLC0415

    try:
        spec = load_file(PlanSpec, args.spec)
        quality = load_file(QualityEvidence, args.quality).values() if args.quality else None
        results = ResultStore(
            make_engine(args.db if "://" in args.db else sqlite_url(Path(args.db)))
        )
        if args.device_id is not None:
            device_id = uuid.UUID(args.device_id)
        else:
            devices = results.devices()
            if len(devices) != 1:
                found = ", ".join(str(d) for d in devices) or "none"
                msg = f"choose a device with --device-id (devices with results: {found})"
                raise ValueError(msg)
            device_id = devices[0]
        records = results.for_device(device_id)
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    names, sources = _model_names(args.variants_dir)
    candidates = candidates_from_records(records, quality=quality, names=names, sources=sources)
    result = make_plan(spec, candidates)
    if args.json:
        print(json.dumps(result.to_json(spec), indent=2))
        return 0 if result.plan is not None else 1
    print(f"{len(candidates)} variants on device {device_id}: {result.verdict.value}")
    print_plan(result, spec)
    return 0 if result.plan is not None else 1


def print_plan(result: PlanResult, spec: PlanSpec) -> None:
    """The plan, the front, missing evidence, the relaxation, set-asides and notes."""
    if result.plan is not None:
        value = result.plan.values[spec.objective]
        print(f"plan: {result.plan.label} ({spec.objective} {value:g})")
    if result.pareto_front:
        print(f"pareto front on {', '.join(spec.front_metrics())}:")
        for candidate in result.pareto_front:
            shown = ", ".join(f"{m} {candidate.values[m]:g}" for m in spec.front_metrics())
            print(f"  {candidate.label}: {shown}")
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
    for note in result.notes:
        print(f"note: {note}")
