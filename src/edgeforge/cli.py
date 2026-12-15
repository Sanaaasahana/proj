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
    return parser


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
    # A command group without an action, or no command at all: show help, fail.
    parser.print_help(sys.stderr)
    return 2
