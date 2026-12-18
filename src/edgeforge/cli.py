"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from edgeforge import (
    __version__,
    cli_experiment,
    cli_fit,
    cli_predict,
    cli_profile,
    cli_runtime,
)

if TYPE_CHECKING:
    from sqlalchemy import Engine

    from edgeforge.agent.access import AccessReport

DEFAULT_SCHEMA_DIR = Path("schemas")
SQLALCHEMY_HELP = (
    "SQLAlchemy could not be loaded. On Windows, Smart App Control can block its compiled "
    "modules; reinstall it without them: set DISABLE_SQLALCHEMY_CEXT=1, then "
    "python -m pip install --force-reinstall --no-deps --no-binary sqlalchemy sqlalchemy "
    "(see docs/windows.md). Measurement commands such as gate and bench do not need it."
)


def build_parser() -> argparse.ArgumentParser:
    """Return the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="edgeforge",
        description="Fit AI models to edge hardware limits and adapt them at runtime.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=(
            f"edgeforge {__version__} "
            f"(Python {platform.python_version()}, {platform.system()} {platform.machine()})"
        ),
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    schemas = commands.add_parser("schemas", help="Work with the contract JSON Schemas.")
    schema_commands = schemas.add_subparsers(dest="schemas_command", metavar="ACTION")
    export = schema_commands.add_parser(
        "export", help="Write the JSON Schema files generated from the contract models."
    )
    export.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_SCHEMA_DIR,
        help="Directory to write into (default: %(default)s).",
    )
    export.add_argument(
        "--check",
        action="store_true",
        help="Write nothing; exit 1 if any file is missing or out of date.",
    )

    _add_device_commands(commands)

    bench = commands.add_parser("bench", help="Run benchmark manifests on this machine.")
    bench_commands = bench.add_subparsers(dest="bench_command", metavar="ACTION")
    bench_run = bench_commands.add_parser(
        "run",
        help="Run a benchmark manifest with ONNX Runtime on the CPU; print the result.",
        description=(
            "Run every repeat of MANIFEST on MODEL, each in a fresh process under the "
            "time and memory limits, and print the measured result as JSON."
        ),
    )
    bench_run.add_argument("manifest", type=Path, help="Benchmark manifest (YAML or JSON).")
    bench_run.add_argument("model", type=Path, help="The ONNX file the manifest names.")
    bench_run.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Wall-clock limit per repeat, in seconds (default: %(default)s).",
    )
    bench_run.add_argument(
        "--memory-mb",
        type=int,
        default=4096,
        help="Memory limit per repeat, in MiB (default: %(default)s).",
    )
    bench_run.add_argument("--out", type=Path, default=None, help="Also write the result here.")

    _add_models_commands(commands)
    _add_eval_commands(commands)
    _add_doctor_command(commands)
    _add_quantize_command(commands)
    for module in (cli_profile, cli_experiment, cli_predict, cli_runtime, cli_fit):
        module.add_commands(commands)

    db = commands.add_parser("db", help="Manage the job database.")
    db_commands = db.add_subparsers(dest="db_command", metavar="ACTION")
    db_upgrade = db_commands.add_parser("upgrade", help="Create or migrate the database schema.")
    _add_db_argument(db_upgrade)

    jobs = commands.add_parser("jobs", help="Queue jobs and look at them (local mode).")
    jobs_commands = jobs.add_subparsers(dest="jobs_command", metavar="ACTION")
    submit = jobs_commands.add_parser(
        "submit", help="Store a model and queue a benchmark job; print the job id."
    )
    _add_db_argument(submit)
    _add_store_argument(submit)
    submit.add_argument("manifest", type=Path, help="Benchmark manifest (YAML or JSON).")
    submit.add_argument("model", type=Path, help="The ONNX file the manifest names.")
    submit.add_argument("--device-id", type=uuid.UUID, default=None, help="Only this device.")
    submit.add_argument("--timeout", type=float, default=600.0, help="Seconds per repeat.")
    submit.add_argument("--memory-mb", type=int, default=4096, help="MiB per repeat.")
    submit.add_argument("--max-attempts", type=int, default=3, help="Tries before giving up.")
    show = jobs_commands.add_parser("show", help="Print a job's status and report as JSON.")
    _add_db_argument(show)
    show.add_argument("job_id", type=uuid.UUID)

    agent = commands.add_parser("agent", help="Run the device agent.")
    agent_commands = agent.add_subparsers(dest="agent_command", metavar="ACTION")
    agent_run = agent_commands.add_parser(
        "run",
        help="Register this device and run benchmark jobs from the database (local mode).",
    )
    _add_db_argument(agent_run)
    _add_store_argument(agent_run)
    agent_run.add_argument(
        "--home", type=Path, default=None, help="Agent state directory (default: per-user)."
    )
    agent_run.add_argument("--once", action="store_true", help="Exit after one job.")
    return parser


def _add_device_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    device = commands.add_parser("device", help="Inspect this machine as an agent sees it.")
    device_commands = device.add_subparsers(dest="device_command", metavar="ACTION")
    discover = device_commands.add_parser(
        "discover",
        help="Print this machine's fingerprint and hardware inventory as JSON.",
        description=(
            "Print the device fingerprint plus the PCI/USB inventory and any warnings. "
            "Creates the agent's machine id on first use."
        ),
    )
    discover.add_argument(
        "--home",
        type=Path,
        default=None,
        help="Agent state directory holding the machine id (default: per-user state dir).",
    )
    discover.add_argument(
        "--bench",
        action="store_true",
        help="Also run about a second of CPU microbenchmarks (matmul, memory copy).",
    )
    discover.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Also write the JSON to this file (UTF-8), e.g. a fingerprint for predict.",
    )

    check = device_commands.add_parser(
        "check",
        help="Check what EdgeForge can use here: runtime, GPU, NPUs, sensors, disk.",
        description=(
            "Run the hardware access checks and print one line per check "
            "(ok, warn, fail, skip). Exit status 1 if any check fails."
        ),
    )
    check.add_argument("--home", type=Path, default=None, help="Agent state directory.")
    check.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    check.add_argument("--json", action="store_true", help="Print the full report as JSON.")

    status = device_commands.add_parser(
        "status",
        help="Record which backend and device pairs work here: supported, untested, ...",
        description=(
            "Derive this machine's hardware status record from the access checks and, "
            "with --conformance, the backend conformance suite on every device."
        ),
    )
    status.add_argument("--home", type=Path, default=None, help="Agent state directory.")
    status.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    status.add_argument(
        "--conformance",
        action="store_true",
        help="Run the conformance suite on every backend and device (a few seconds each).",
    )
    status.add_argument("--out", type=Path, default=None, help="Also write the record here.")
    status.add_argument("--json", action="store_true", help="Print the record as JSON.")


def _add_doctor_command(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    doctor = commands.add_parser(
        "doctor",
        help="Explain whether a model runs on a backend and device, and how to fix it.",
        description=(
            "Inspect the model in a sandbox, check the backend, device, precision and "
            "hardware status, then try one compile and run under limits. "
            "Exit status 1 unless the model runs."
        ),
    )
    doctor.add_argument("model", type=Path, help="The ONNX file.")
    doctor.add_argument("--backend", default="onnxruntime", help="Backend (default onnxruntime).")
    doctor.add_argument("--device", default="CPU", help="Backend device (default CPU).")
    doctor.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16", "int8"])
    doctor.add_argument(
        "--status", type=Path, default=None, help="Hardware status record from `device status`."
    )
    doctor.add_argument("--no-trial", action="store_true", help="Skip the trial compile and run.")
    doctor.add_argument("--json", action="store_true", help="Print JSON instead of text.")


def _add_quantize_command(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    quantize = commands.add_parser(
        "quantize",
        help="Make an FP16 or INT8 model from an FP32 ONNX model, with a record of how.",
        description=(
            "FP16 converts the weights; INT8 is static QDQ quantization calibrated on a "
            "calibration set (`edgeforge data calibration`). Runs in a child process under "
            "time and memory limits, and writes <out stem>.quantization.yaml next to the "
            "model. With --annotations and --images (registry models only), both models "
            "are scored on the same images and the AP change is recorded."
        ),
    )
    source = quantize.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-id", default=None, help="Registry model id.")
    source.add_argument("--model", type=Path, default=None, help="Your own FP32 ONNX file.")
    quantize.add_argument(
        "--contract", type=Path, default=None, help="I/O contract of --model (needed for int8)."
    )
    quantize.add_argument("--precision", required=True, choices=["fp16", "int8"])
    quantize.add_argument("--calibration", type=Path, default=None, help="Calibration set folder.")
    quantize.add_argument("--out", type=Path, required=True, help="Output .onnx file.")
    quantize.add_argument(
        "--no-per-channel", action="store_true", help="One weight scale per tensor (int8)."
    )
    quantize.add_argument(
        "--reduce-range",
        action="store_true",
        help="7-bit weights (int8), for x86 CPUs without VNNI, which can saturate otherwise.",
    )
    quantize.add_argument(
        "--memory-mb", type=int, default=4096, help="Memory limit per child (default 4096)."
    )
    quantize.add_argument(
        "--timeout-s", type=float, default=1800.0, help="Time limit per child (default 1800)."
    )
    quantize.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    quantize.add_argument("--annotations", type=Path, default=None, help="instances_*.json file.")
    quantize.add_argument("--images", type=Path, default=None, help="Directory of the images.")
    quantize.add_argument("--split-registry", type=Path, default=None, help="Split registry file.")
    quantize.add_argument(
        "--split", default=None, metavar="DATASET/ROLE", help="e.g. coco-val2017-a/tuning"
    )
    quantize.add_argument("--limit", type=int, default=None, help="Only the first N images.")
    quantize.add_argument(
        "--threads", type=int, default=0, help="ONNX Runtime threads (0: half the cores)."
    )


def _add_models_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    models = commands.add_parser(
        "models", help="Curated models, and checks for your own ONNX models."
    )
    models_commands = models.add_subparsers(dest="models_command", metavar="ACTION")
    models_commands.add_parser("list", help="Print the curated models as a table.")
    for name, text in (
        ("fetch", "Download models into the cache, verified by size and SHA-256."),
        ("check", "Download if needed, then check each file's inputs and outputs."),
    ):
        action = models_commands.add_parser(name, help=text, description=text)
        action.add_argument("ids", nargs="*", metavar="ID", help="Model ids (default: all).")
        action.add_argument(
            "--cache-dir",
            type=Path,
            default=None,
            help="Model cache directory (default: EDGEFORGE_CACHE_DIR or the per-user cache).",
        )
    inspect = models_commands.add_parser(
        "inspect",
        help="Check an untrusted ONNX file in a sandboxed child process and summarise it.",
    )
    inspect.add_argument("model", type=Path, help="The ONNX file.")
    inspect.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    validate = models_commands.add_parser(
        "validate",
        help="Check a custom ONNX model against its I/O contract and golden samples.",
    )
    validate.add_argument("contract", type=Path, help="The model's I/O contract (YAML or JSON).")
    validate.add_argument("model", type=Path, help="The ONNX file.")
    validate.add_argument(
        "--samples",
        type=Path,
        default=None,
        help="Folder the golden sample paths are relative to (default: the contract's).",
    )
    validate.add_argument("--backend", default="onnxruntime", help="Backend to run samples on.")
    validate.add_argument("--device", default="CPU", help="Backend device (default: CPU).")
    validate.add_argument("--json", action="store_true", help="Print JSON instead of text.")


def _add_eval_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    evaluate = commands.add_parser("eval", help="Measure model accuracy on a dataset.")
    eval_commands = evaluate.add_subparsers(dest="eval_command", metavar="ACTION")
    coco = eval_commands.add_parser(
        "coco",
        help="Run a registry model over COCO images and print box AP/AR as JSON.",
        description=(
            "Detect on each image (in image id order), then score with the COCO box "
            "metrics. Use --split to evaluate only a frozen split; --limit is for quick "
            "checks and is not a reportable result."
        ),
    )
    coco.add_argument("model_id", help="Registry model id (see `edgeforge models list`).")
    coco.add_argument("--images", type=Path, required=True, help="Directory of the images.")
    coco.add_argument("--annotations", type=Path, required=True, help="instances_*.json file.")
    coco.add_argument("--split-registry", type=Path, default=None, help="Split registry file.")
    coco.add_argument(
        "--split", default=None, metavar="DATASET/ROLE", help="e.g. coco-val2017-a/final_test"
    )
    coco.add_argument("--limit", type=int, default=None, help="Only the first N selected images.")
    coco.add_argument("--threads", type=int, default=0, help="ONNX Runtime threads (0: default).")
    coco.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    coco.add_argument("--out", type=Path, default=None, help="Also write the JSON here.")
    quantized = eval_commands.add_parser(
        "quantized",
        help="Score a model from `edgeforge quantize` and its FP32 source; record the AP change.",
        description=(
            "Both models are scored on the same images, each in a child process under "
            "limits, and the result is added to the model's .quantization.yaml record."
        ),
    )
    quantized.add_argument("model", type=Path, help="The FP16 or INT8 .onnx file.")
    quantized.add_argument("--model-id", required=True, help="Registry model it was made from.")
    quantized.add_argument("--images", type=Path, required=True, help="Directory of the images.")
    quantized.add_argument("--annotations", type=Path, required=True, help="instances_*.json file.")
    quantized.add_argument("--split-registry", type=Path, default=None, help="Split registry file.")
    quantized.add_argument(
        "--split", default=None, metavar="DATASET/ROLE", help="e.g. coco-val2017-a/tuning"
    )
    quantized.add_argument("--limit", type=int, default=None, help="Only the first N images.")
    quantized.add_argument(
        "--threads", type=int, default=0, help="ONNX Runtime threads (0: half the cores)."
    )
    quantized.add_argument("--cache-dir", type=Path, default=None, help="Model cache directory.")
    quantized.add_argument(
        "--memory-mb", type=int, default=4096, help="Memory limit per child (default 4096)."
    )
    quantized.add_argument(
        "--timeout-s", type=float, default=3600.0, help="Time limit per child (default 3600)."
    )

    data = commands.add_parser(
        "data", help="Freeze datasets into the split registry; build calibration sets."
    )
    data_commands = data.add_subparsers(dest="data_command", metavar="ACTION")
    freeze = data_commands.add_parser(
        "freeze-coco",
        help="Hash every annotated COCO image and add content-hashed splits to the registry.",
    )
    freeze.add_argument("--images", type=Path, required=True, help="Directory of the images.")
    freeze.add_argument("--annotations", type=Path, required=True, help="instances_*.json file.")
    freeze.add_argument("--name", required=True, help="Dataset name, e.g. coco-val2017-a.")
    freeze.add_argument(
        "--salt", required=True, help="Fixed salt that makes the split reproducible."
    )
    freeze.add_argument(
        "--source", required=True, help="Where the images came from, with archive hashes."
    )
    freeze.add_argument(
        "--fractions",
        default="calibration=0.1,tuning=0.2,final_test=0.7",
        help="Split fractions summing to 1 (default: %(default)s).",
    )
    freeze.add_argument(
        "--registry",
        type=Path,
        default=Path("docs/research/split-registry.yaml"),
        help="Split registry file to add to (default: %(default)s).",
    )
    calibration = data_commands.add_parser(
        "calibration",
        help="Preprocess a dataset's calibration split for one model into a pinned set.",
    )
    calibration.add_argument("--dataset", required=True, help="Dataset name in the registry.")
    calibration.add_argument("--images", type=Path, required=True, help="Directory of the images.")
    model_source = calibration.add_mutually_exclusive_group(required=True)
    model_source.add_argument("--model", help="Curated model id; its preprocessing is used.")
    model_source.add_argument("--contract", type=Path, help="A custom model's I/O contract.")
    calibration.add_argument("--out", type=Path, required=True, help="Empty output folder.")
    calibration.add_argument(
        "--max-samples",
        type=int,
        default=256,
        help="Use the first N sample hashes of the split (default: %(default)s; 0 = all).",
    )
    calibration.add_argument(
        "--registry",
        type=Path,
        default=Path("docs/research/split-registry.yaml"),
        help="Split registry file (default: %(default)s).",
    )


def _add_db_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        required=True,
        help="Database URL (postgresql+psycopg://...) or a path to a SQLite file.",
    )


def _add_store_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--store", type=Path, required=True, help="Local artifact store directory.")


def _engine(db: str) -> Engine:
    from edgeforge.db.engine import make_engine, sqlite_url  # noqa: PLC0415

    return make_engine(db if "://" in db else sqlite_url(Path(db)))


def _db_upgrade(db: str) -> int:
    from edgeforge.db.migrate import upgrade  # noqa: PLC0415

    upgrade(_engine(db))
    print("database is at the latest schema")
    return 0


def _jobs_submit(args: argparse.Namespace) -> int:
    from edgeforge.agent.control import submit_benchmark  # noqa: PLC0415
    from edgeforge.contracts.agent import JobLimits  # noqa: PLC0415
    from edgeforge.contracts.benchmark import BenchmarkManifest  # noqa: PLC0415
    from edgeforge.contracts.io import ContractError, load_file  # noqa: PLC0415
    from edgeforge.db.queue import JobQueue  # noqa: PLC0415
    from edgeforge.storage.local import LocalArtifactStore  # noqa: PLC0415

    try:
        manifest = load_file(BenchmarkManifest, args.manifest)
        limits = JobLimits(timeout_s=args.timeout, memory_bytes=args.memory_mb * 1024 * 1024)
        job_id = submit_benchmark(
            JobQueue(_engine(args.db)),
            LocalArtifactStore(args.store),
            manifest,
            args.model,
            limits,
            device_id=args.device_id,
            max_attempts=args.max_attempts,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(job_id)
    return 0


def _jobs_show(db: str, job_id: uuid.UUID) -> int:
    import json  # noqa: PLC0415

    from edgeforge.db.queue import JobQueue  # noqa: PLC0415

    job = JobQueue(_engine(db)).get(job_id)
    if job is None:
        print(f"error: no job {job_id}", file=sys.stderr)
        return 1
    view = {
        "id": str(job.id),
        "kind": job.kind,
        "status": job.status.value,
        "attempts": job.attempts,
        "max_attempts": job.max_attempts,
        "device_id": None if job.device_id is None else str(job.device_id),
        "created_at": job.created_at.isoformat(),
        "finished_at": None if job.finished_at is None else job.finished_at.isoformat(),
        "report": job.result if job.result is not None else job.error,
    }
    print(json.dumps(view, indent=2))
    return 0


def _agent_run(args: argparse.Namespace) -> int:
    import logging  # noqa: PLC0415

    from edgeforge.agent.control import LocalControlPlane  # noqa: PLC0415
    from edgeforge.agent.identity import default_agent_home  # noqa: PLC0415
    from edgeforge.agent.worker import Agent  # noqa: PLC0415
    from edgeforge.storage.local import LocalArtifactStore  # noqa: PLC0415

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    control = LocalControlPlane(_engine(args.db), LocalArtifactStore(args.store))
    agent = Agent(control, args.home or default_agent_home())
    try:
        agent.run(once=args.once)
    except KeyboardInterrupt:
        agent.stop()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _bench_run(
    manifest_path: Path, model: Path, *, timeout: float, memory_mb: int, out: Path | None
) -> int:
    from edgeforge.benchmark.run import (  # noqa: PLC0415
        BenchmarkFailedError,
        ModelMismatchError,
        UnsupportedManifestError,
        run_benchmark,
    )
    from edgeforge.contracts.benchmark import BenchmarkManifest  # noqa: PLC0415
    from edgeforge.contracts.io import ContractError, dump_document, load_file  # noqa: PLC0415
    from edgeforge.runner import Limits  # noqa: PLC0415

    try:
        limits = Limits(timeout_s=timeout, memory_bytes=memory_mb * 1024 * 1024)
        manifest = load_file(BenchmarkManifest, manifest_path)
        result = run_benchmark(manifest, model, limits)
    except (
        ContractError,
        UnsupportedManifestError,
        ModelMismatchError,
        BenchmarkFailedError,
        OSError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = dump_document(result, "json")
    if out is not None:
        out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def _access_report(home: Path | None, cache_dir: Path | None) -> AccessReport | None:
    from edgeforge.agent.access import run_access_checks  # noqa: PLC0415
    from edgeforge.agent.fingerprint import DiscoveryError, discover, run_command  # noqa: PLC0415
    from edgeforge.agent.identity import (  # noqa: PLC0415
        MachineIdError,
        default_agent_home,
        load_or_create_machine_id,
    )
    from edgeforge.benchmark.thermal import default_thermal_source  # noqa: PLC0415
    from edgeforge.zoo import default_cache_dir  # noqa: PLC0415

    try:
        discovery = discover(load_or_create_machine_id(home or default_agent_home()))
    except (DiscoveryError, MachineIdError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None
    return run_access_checks(
        discovery,
        thermal=default_thermal_source(),
        cache_dir=cache_dir or default_cache_dir(),
        run=run_command,
    )


def _device_check(args: argparse.Namespace) -> int:
    report = _access_report(args.home, args.cache_dir)
    if report is None:
        return 1
    discovery = report.discovery
    if args.json:
        print(json.dumps(report.to_json(), indent=2, ensure_ascii=False))
    else:
        fingerprint = discovery.fingerprint
        print(f"{fingerprint.hostname}: {fingerprint.cpu.model}, {fingerprint.os.name}")
        for line in report.lines():
            print(line)
        for warning in discovery.warnings:
            print(f"note: {warning}")
    return 1 if report.failed else 0


def _device_status(args: argparse.Namespace) -> int:
    from edgeforge.agent.hardware_status import derive_status, run_all_conformance  # noqa: PLC0415
    from edgeforge.backends import installed_backends  # noqa: PLC0415
    from edgeforge.contracts.io import dump_document  # noqa: PLC0415

    access = _access_report(args.home, args.cache_dir)
    if access is None:
        return 1
    backends = installed_backends()
    runs = run_all_conformance(backends) if args.conformance else None
    record = derive_status(access, backends, runs)
    text = dump_document(record, "json")
    if args.out is not None:
        try:
            args.out.write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.out}: {exc}", file=sys.stderr)
            return 1
    if args.json:
        print(text, end="" if text.endswith("\n") else "\n")
        return 0
    print(f"{record.hostname} ({record.fingerprint_id[:19]}...)")
    for entry in record.entries:
        target = f"{entry.backend} {entry.device}" if entry.backend else entry.hardware
        version = f" {entry.runtime_version}" if entry.runtime_version else ""
        print(f"{entry.status.value.upper():11}  {target}{version}: {entry.reason}")
    return 0


def _device_discover(home: Path | None, *, bench: bool, out: Path | None = None) -> int:
    import json  # noqa: PLC0415
    from dataclasses import asdict  # noqa: PLC0415

    from edgeforge.agent.fingerprint import DiscoveryError, discover  # noqa: PLC0415
    from edgeforge.agent.identity import (  # noqa: PLC0415
        MachineIdError,
        default_agent_home,
        load_or_create_machine_id,
    )
    from edgeforge.agent.microbench import run_microbenchmarks  # noqa: PLC0415

    try:
        machine_id = load_or_create_machine_id(home or default_agent_home())
        report: dict[str, object] = discover(machine_id).to_json()
    except (DiscoveryError, MachineIdError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if bench:
        report["microbenchmarks"] = [asdict(m) for m in run_microbenchmarks()]
    text = json.dumps(report, indent=2) + "\n"
    if out is not None:
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {out}: {exc}", file=sys.stderr)
            return 1
    print(text, end="")
    return 0


def _models_list() -> int:
    from edgeforge.zoo import load_registry  # noqa: PLC0415

    registry = load_registry()
    rows = [("ID", "FAMILY", "INPUT", "LICENCE", "SIZE MB", "REPORTED mAP")]
    for model in registry.models:
        pre = model.image_input.preprocessing
        reported = model.reported_accuracy
        rows.append(
            (
                model.id,
                model.family,
                f"{pre.resize_width}x{pre.resize_height}",
                model.licence.spdx_id,
                f"{model.size_bytes / 1e6:.1f}",
                "-" if reported is None else f"{reported.value * 100:.1f}",
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print(
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        )
    return 0


def _doctor(args: argparse.Namespace) -> int:
    import psutil  # noqa: PLC0415

    from edgeforge.contracts.benchmark import Precision  # noqa: PLC0415
    from edgeforge.contracts.hardware import HardwareStatusReport  # noqa: PLC0415
    from edgeforge.contracts.io import ContractError, load_file  # noqa: PLC0415
    from edgeforge.doctor import Verdict, diagnose  # noqa: PLC0415

    status = None
    if args.status is not None:
        try:
            status = load_file(HardwareStatusReport, args.status)
        except (ContractError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
    result = diagnose(
        args.model,
        args.backend,
        args.device,
        Precision(args.precision),
        status=status,
        ram_bytes=psutil.virtual_memory().total,
        trial=not args.no_trial,
    )
    if args.json:
        print(json.dumps(result.to_json(), indent=2))
    else:
        print("\n".join(result.lines()))
    return 0 if result.verdict in {Verdict.RUNS, Verdict.RUNS_WITH_WARNINGS} else 1


def _models_inspect(model: Path, *, as_json: bool) -> int:
    from edgeforge.modelio import InspectionError, inspect_model  # noqa: PLC0415

    try:
        summary = inspect_model(model)
    except InspectionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(summary.to_json(), indent=2))
        return 0
    print(f"{model.name}: ONNX IR {summary.ir_version}, opsets {summary.opsets}")
    if summary.producer:
        print(f"  producer: {summary.producer}")
    for kind, tensors in (("input", summary.inputs), ("output", summary.outputs)):
        for t in tensors:
            dims = ", ".join("?" if d is None else str(d) for d in t.shape)
            print(f"  {kind} {t.name}: {t.dtype} [{dims}]")
    for f in summary.external_files:
        print(f"  external data {f.location}: {f.tensors} tensor(s), {f.size_bytes} bytes used")
    for domain in summary.nonstandard_domains:
        print(f"  note: uses {domain} operators (ONNX Runtime only)")
    return 0


def _models_validate(
    contract_path: Path,
    model: Path,
    samples: Path | None,
    backend_name: str,
    device: str,
    *,
    as_json: bool,
) -> int:
    from edgeforge.backends import BackendError, get_backend  # noqa: PLC0415
    from edgeforge.contracts.io import ContractError, load_file  # noqa: PLC0415
    from edgeforge.contracts.model_io import ModelIOContract  # noqa: PLC0415
    from edgeforge.modelio import validate_custom_model  # noqa: PLC0415

    try:
        contract = load_file(ModelIOContract, contract_path)
        backend = get_backend(backend_name)
    except (ContractError, OSError, BackendError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    folder = samples if samples is not None else contract_path.parent
    report = validate_custom_model(contract, model, folder, backend=backend, device=device)
    if as_json:
        print(json.dumps(report.to_json(), indent=2))
    else:
        print("\n".join(report.lines()))
    return 0 if report.passed else 1


def _models_fetch(ids: Sequence[str], cache_dir: Path | None, *, check: bool) -> int:
    from edgeforge.zoo import (  # noqa: PLC0415
        DownloadError,
        IntegrityError,
        IoContractError,
        check_io_contract,
        default_cache_dir,
        fetch_model,
        load_registry,
    )

    registry = load_registry()
    unknown = [i for i in ids if registry.model(i) is None]
    if unknown:
        known = ", ".join(m.id for m in registry.models)
        print(f"error: unknown model(s) {', '.join(unknown)}; known: {known}", file=sys.stderr)
        return 1
    chosen = [m for m in registry.models if not ids or m.id in ids]
    directory = cache_dir or default_cache_dir()
    failed = 0
    for model in chosen:
        try:
            path = fetch_model(model, directory)
            if check:
                check_io_contract(model, path)
        except (DownloadError, IntegrityError, IoContractError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            failed += 1
            continue
        print(f"{model.id}: {'ok' if check else 'cached'} {path}")
    return 1 if failed else 0


def _eval_coco(args: argparse.Namespace) -> int:
    import json  # noqa: PLC0415

    from edgeforge.contracts.io import ContractError, load_file  # noqa: PLC0415
    from edgeforge.contracts.research import SplitRegistry, SplitRole  # noqa: PLC0415
    from edgeforge.eval.coco import EvaluationError  # noqa: PLC0415
    from edgeforge.eval.coco_data import load_annotations  # noqa: PLC0415
    from edgeforge.eval.coco_run import evaluate_model  # noqa: PLC0415
    from edgeforge.zoo import (  # noqa: PLC0415
        DownloadError,
        IntegrityError,
        default_cache_dir,
        fetch_model,
        load_registry,
    )

    registry = load_registry()
    entry = registry.model(args.model_id)
    if entry is None:
        print(f"error: unknown model {args.model_id}", file=sys.stderr)
        return 1
    if (args.split is None) != (args.split_registry is None):
        print("error: --split and --split-registry go together", file=sys.stderr)
        return 1

    def progress(done: int, total: int) -> None:
        if done % 250 == 0 or done == total:
            print(f"{done}/{total} images", file=sys.stderr)

    try:
        samples = None
        if args.split is not None:
            dataset_name, _, role = args.split.partition("/")
            splits = load_file(SplitRegistry, args.split_registry)
            dataset = splits.dataset(dataset_name)
            split = dataset.split(SplitRole(role)) if dataset is not None else None
            if split is None:
                print(f"error: no split {args.split} in {args.split_registry}", file=sys.stderr)
                return 1
            samples = frozenset(split.samples)
        model_path = fetch_model(entry, args.cache_dir or default_cache_dir())
        result = evaluate_model(
            entry,
            registry.labels(entry.detection_output.labels),
            model_path,
            load_annotations(args.annotations),
            args.images,
            samples=samples,
            split_name=args.split,
            limit=args.limit,
            threads=args.threads,
            progress=progress,
        )
    except (
        ContractError,
        EvaluationError,
        DownloadError,
        IntegrityError,
        OSError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result.to_json(), indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def _data_freeze_coco(args: argparse.Namespace) -> int:
    from edgeforge.contracts.io import ContractError  # noqa: PLC0415
    from edgeforge.eval.coco import EvaluationError  # noqa: PLC0415
    from edgeforge.eval.coco_data import load_annotations  # noqa: PLC0415
    from edgeforge.eval.coco_subsets import add_dataset, freeze_coco, parse_fractions  # noqa: PLC0415

    try:
        annotations = load_annotations(args.annotations)
        dataset = freeze_coco(
            annotations,
            args.images,
            name=args.name,
            source=f"{args.source} (annotations {annotations.sha256})",
            salt=args.salt,
            fractions=parse_fractions(args.fractions),
        )
        add_dataset(args.registry, dataset)
    except (ContractError, EvaluationError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for split in dataset.splits:
        print(
            f"{dataset.name}/{split.role.value}: {len(split.samples)} images, digest {split.digest}"
        )
    print(f"added to {args.registry}")
    return 0


def _data_calibration(args: argparse.Namespace) -> int:
    from edgeforge.calibration import CalibrationError, build_calibration_set  # noqa: PLC0415
    from edgeforge.contracts.io import ContractError, load_file  # noqa: PLC0415
    from edgeforge.contracts.model_io import ModelIOContract  # noqa: PLC0415
    from edgeforge.contracts.research import SplitRegistry, SplitRole  # noqa: PLC0415
    from edgeforge.zoo import load_registry  # noqa: PLC0415

    try:
        registry = load_file(SplitRegistry, args.registry)
        dataset = next((d for d in registry.datasets if d.name == args.dataset), None)
        if dataset is None:
            known = ", ".join(d.name for d in registry.datasets) or "none"
            print(f"error: no dataset {args.dataset!r} (known: {known})", file=sys.stderr)
            return 1
        split = dataset.split(SplitRole.CALIBRATION)
        if split is None:
            print(f"error: {args.dataset} has no calibration split", file=sys.stderr)
            return 1
        if args.model is not None:
            entry = load_registry().model(args.model)
            if entry is None:
                print(f"error: unknown model {args.model!r}", file=sys.stderr)
                return 1
            image_input = entry.image_input
        else:
            image_input = load_file(ModelIOContract, args.contract).image_input
        manifest = build_calibration_set(
            args.images,
            dataset.name,
            split,
            image_input,
            args.out,
            max_samples=args.max_samples or None,
        )
    except (CalibrationError, ContractError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{len(manifest.samples)} samples {list(manifest.shape)} -> {args.out}")
    print(f"calibration_id {manifest.calibration_id}")
    return 0


_MIN_CHILD_MEMORY_MB = 256


def _quantize(args: argparse.Namespace) -> int:  # noqa: PLR0911 - one exit per refusal
    from edgeforge.contracts.benchmark import Precision  # noqa: PLC0415
    from edgeforge.contracts.io import ContractError, dump_document, load_file  # noqa: PLC0415
    from edgeforge.contracts.model_io import ModelIOContract  # noqa: PLC0415
    from edgeforge.contracts.zoo import ImageInput  # noqa: PLC0415
    from edgeforge.quantize import (  # noqa: PLC0415
        QuantizationError,
        compare_accuracy,
        quantize_model,
        record_path,
        write_record,
    )
    from edgeforge.runner import Limits  # noqa: PLC0415
    from edgeforge.zoo import (  # noqa: PLC0415
        DownloadError,
        IntegrityError,
        default_cache_dir,
        fetch_model,
        load_registry,
    )

    evaluate = args.annotations is not None or args.images is not None
    if evaluate and (args.annotations is None or args.images is None):
        print("error: --annotations and --images go together", file=sys.stderr)
        return 1
    if evaluate and args.model_id is None:
        print("error: accuracy needs a registry model (--model-id) to decode", file=sys.stderr)
        return 1
    if args.memory_mb < _MIN_CHILD_MEMORY_MB or args.timeout_s <= 0:
        print(
            f"error: --memory-mb must be at least {_MIN_CHILD_MEMORY_MB} and --timeout-s positive",
            file=sys.stderr,
        )
        return 1
    limits = Limits(timeout_s=args.timeout_s, memory_bytes=args.memory_mb * 1024**2)
    registry = load_registry()
    entry = None
    try:
        if args.model_id is not None:
            entry = registry.model(args.model_id)
            if entry is None:
                print(f"error: unknown model {args.model_id!r}", file=sys.stderr)
                return 1
            source = fetch_model(entry, args.cache_dir or default_cache_dir())
            image_input: ImageInput | None = entry.image_input
        else:
            source = args.model
            image_input = (
                load_file(ModelIOContract, args.contract).image_input
                if args.contract is not None
                else None
            )
        precision = Precision(args.precision)
        record = quantize_model(
            source,
            args.out,
            precision,
            calibration_dir=args.calibration,
            image_input=image_input,
            per_channel=not args.no_per_channel,
            reduce_range=args.reduce_range,
            limits=limits,
        )
        print(f"wrote {args.out} ({record.output_sha256})", file=sys.stderr)
        if evaluate and entry is not None:  # --annotations needs --model-id, checked above
            print("scoring the FP32 and the reduced model ...", file=sys.stderr)
            record = compare_accuracy(
                record,
                entry,
                registry.labels(entry.detection_output.labels),
                fp32_path=source,
                reduced_path=args.out,
                annotations=args.annotations,
                images_dir=args.images,
                split_registry=args.split_registry,
                split=args.split,
                limit=args.limit,
                threads=args.threads,
                limits=Limits(
                    timeout_s=max(args.timeout_s, 3600), memory_bytes=limits.memory_bytes
                ),
            )
            write_record(record, record_path(args.out))
    except QuantizationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if args.out.exists():
            print(
                f"{args.out} and its record are kept; retry the scoring with "
                "`edgeforge eval quantized`",
                file=sys.stderr,
            )
        return 1
    except (ContractError, DownloadError, IntegrityError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(dump_document(record, "yaml"), end="")
    return 0


def _eval_quantized(args: argparse.Namespace) -> int:
    from edgeforge.contracts.io import ContractError, dump_document, load_file  # noqa: PLC0415
    from edgeforge.contracts.quantization import QuantizationRecord  # noqa: PLC0415
    from edgeforge.quantize import (  # noqa: PLC0415
        QuantizationError,
        compare_accuracy,
        record_path,
        write_record,
    )
    from edgeforge.runner import Limits  # noqa: PLC0415
    from edgeforge.zoo import (  # noqa: PLC0415
        DownloadError,
        IntegrityError,
        default_cache_dir,
        fetch_model,
        load_registry,
    )

    if args.memory_mb < _MIN_CHILD_MEMORY_MB or args.timeout_s <= 0:
        print(
            f"error: --memory-mb must be at least {_MIN_CHILD_MEMORY_MB} and --timeout-s positive",
            file=sys.stderr,
        )
        return 1
    registry = load_registry()
    entry = registry.model(args.model_id)
    if entry is None:
        print(f"error: unknown model {args.model_id!r}", file=sys.stderr)
        return 1
    try:
        record = load_file(QuantizationRecord, record_path(args.model))
        source = fetch_model(entry, args.cache_dir or default_cache_dir())
        record = compare_accuracy(
            record,
            entry,
            registry.labels(entry.detection_output.labels),
            fp32_path=source,
            reduced_path=args.model,
            annotations=args.annotations,
            images_dir=args.images,
            split_registry=args.split_registry,
            split=args.split,
            limit=args.limit,
            threads=args.threads,
            limits=Limits(timeout_s=args.timeout_s, memory_bytes=args.memory_mb * 1024**2),
        )
        write_record(record, record_path(args.model))
    except (QuantizationError, ContractError, DownloadError, IntegrityError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(dump_document(record, "yaml"), end="")
    return 0


def _schemas_export(directory: Path, *, check: bool) -> int:
    # Imported here so `edgeforge --version` does not pay for importing Pydantic.
    from edgeforge.contracts.schema import stale_schema_files, write_schema_files  # noqa: PLC0415

    if check:
        stale = stale_schema_files(directory)
        for name in stale:
            print(f"out of date: {directory / name}", file=sys.stderr)
        if stale:
            print("run `edgeforge schemas export` and commit the result", file=sys.stderr)
            return 1
        return 0
    changed = write_schema_files(directory)
    for name in changed:
        print(f"wrote {directory / name}")
    if not changed:
        print("schemas already up to date")
    return 0


_ACTIONS: dict[tuple[str, str | None], Callable[[argparse.Namespace], int]] = {
    ("schemas", "export"): lambda a: _schemas_export(a.dir, check=a.check),
    ("device", "discover"): lambda a: _device_discover(a.home, bench=a.bench, out=a.out),
    ("device", "check"): _device_check,
    ("device", "status"): _device_status,
    ("bench", "run"): lambda a: _bench_run(
        a.manifest, a.model, timeout=a.timeout, memory_mb=a.memory_mb, out=a.out
    ),
    ("models", "list"): lambda _a: _models_list(),
    ("models", "fetch"): lambda a: _models_fetch(a.ids, a.cache_dir, check=False),
    ("models", "check"): lambda a: _models_fetch(a.ids, a.cache_dir, check=True),
    ("models", "inspect"): lambda a: _models_inspect(a.model, as_json=a.json),
    ("models", "validate"): lambda a: _models_validate(
        a.contract, a.model, a.samples, a.backend, a.device, as_json=a.json
    ),
    ("doctor", None): _doctor,
    ("quantize", None): _quantize,
    ("eval", "quantized"): _eval_quantized,
    ("eval", "coco"): _eval_coco,
    ("data", "freeze-coco"): _data_freeze_coco,
    ("data", "calibration"): _data_calibration,
    ("db", "upgrade"): lambda a: _db_upgrade(a.db),
    ("jobs", "submit"): _jobs_submit,
    ("jobs", "show"): lambda a: _jobs_show(a.db, a.job_id),
    ("agent", "run"): _agent_run,
    ("profile", None): cli_profile.profile,
    ("plan", None): cli_profile.plan,
    ("gate", "phase1"): cli_profile.gate_phase1,
    ("experiment", "collect"): cli_experiment.collect,
    ("experiment", "status"): cli_experiment.status,
    ("predict", "evaluate"): cli_predict.evaluate,
    ("predict", "export"): cli_predict.export,
    ("runtime", "replay"): cli_runtime.replay,
    ("fit", None): cli_fit.fit,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command
    action = getattr(args, f"{command}_command", None) if command else None
    handler = _ACTIONS.get((command, action)) if command else None
    if handler is None:
        # A command group without an action, or no command at all: show help, fail.
        parser.print_help(sys.stderr)
        return 2
    try:
        return handler(args)
    except ImportError as exc:
        if not (exc.name or "").startswith("sqlalchemy") and "sqlalchemy" not in str(exc):
            raise
        print(f"error: this command needs the job database, but {SQLALCHEMY_HELP}", file=sys.stderr)
        print(f"({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1
