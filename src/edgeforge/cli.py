"""Command-line entry point.

Phase 0 only exposes ``--version``; commands arrive with the features they drive.
"""

from __future__ import annotations

import argparse
import platform
import sys
from collections.abc import Sequence

from edgeforge import __version__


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    parser.parse_args(argv)
    # No subcommands exist yet: running without arguments prints help instead of
    # silently doing nothing.
    parser.print_help(sys.stderr)
    return 2
