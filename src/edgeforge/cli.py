"""Command-line entry point."""

from __future__ import annotations

import argparse
import platform
import sys
from collections.abc import Sequence
from pathlib import Path

from edgeforge import __version__

DEFAULT_SCHEMA_DIR = Path("schemas")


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
    return parser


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


def _device_discover(home: Path | None, *, bench: bool) -> int:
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
    print(json.dumps(report, indent=2))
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "schemas" and args.schemas_command == "export":
        return _schemas_export(args.dir, check=args.check)
    if args.command == "device" and args.device_command == "discover":
        return _device_discover(args.home, bench=args.bench)
    if args.command == "bench" and args.bench_command == "run":
        return _bench_run(
            args.manifest,
            args.model,
            timeout=args.timeout,
            memory_mb=args.memory_mb,
            out=args.out,
        )
    # A command group without an action, or no command at all: show help, fail.
    parser.print_help(sys.stderr)
    return 2
