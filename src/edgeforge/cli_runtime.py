"""The ``runtime`` commands (ADR 0041): judge a recorded frame trace window by window."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from edgeforge.runtime.windows import Frame

MIB = 1024 * 1024


def add_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``runtime replay``."""
    runtime = commands.add_parser("runtime", help="Adaptive runtime tools.")
    actions = runtime.add_subparsers(dest="runtime_command", metavar="ACTION")
    replay = actions.add_parser(
        "replay",
        help="Judge a recorded frame trace against a deployment spec, window by window.",
        description=(
            "Read a frame trace (JSON lines: t, stream, latency_ms or null when dropped, "
            "optional rss_mb), judge every W-second window against the spec's hard limits, "
            "and report violation-seconds and the events the adaptive controller raises "
            "(violation started or ended, degraded, recovered, ladder exhausted). The trace "
            "is fixed, so the ladder moves are the decisions the controller would take. "
            "Exit status 0 when no window was violated, 1 otherwise."
        ),
    )
    replay.add_argument("trace", type=Path, help="Frame trace, JSON lines.")
    replay.add_argument("--spec", type=Path, required=True, help="Deployment spec (YAML/JSON).")
    replay.add_argument("--window", type=float, required=True, help="Window length W, seconds.")
    replay.add_argument(
        "--variant",
        action="append",
        default=None,
        help="Prevalidated variant, best quality first; repeat (default: one, 'model').",
    )
    replay.add_argument(
        "--max-dropped", type=float, default=None, help="Permitted share of dropped frames."
    )
    replay.add_argument(
        "--degrade-after", type=int, default=1, help="Violated windows to step down."
    )
    replay.add_argument("--recover-after", type=int, default=3, help="Clean windows to step up.")
    replay.add_argument("--headroom", type=float, default=0.8, help="Recovery headroom (0-1].")
    replay.add_argument("--static", action="store_true", help="Account only; never adapt.")
    replay.add_argument(
        "--end", type=float, default=None, help="Stream end time (default: the last frame)."
    )
    replay.add_argument("--events-out", type=Path, default=None, help="Write events (JSON lines).")
    replay.add_argument("--out", type=Path, default=None, help="Write the summary (JSON).")


class TraceError(ValueError):
    """A trace line cannot be read."""


def read_trace(path: Path) -> Iterator[Frame]:
    """Frames from a JSON-lines trace; blank lines are skipped."""
    from edgeforge.runtime.windows import Frame, RuntimeSpecError  # noqa: PLC0415

    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                msg = f"{path}:{number}: not JSON ({exc.msg})"
                raise TraceError(msg) from exc
            if not isinstance(record, dict):
                msg = f"{path}:{number}: expected an object"
                raise TraceError(msg)
            unknown = set(record) - {"t", "stream", "latency_ms", "rss_mb"}
            if unknown:
                msg = f"{path}:{number}: unknown fields {sorted(unknown)}"
                raise TraceError(msg)
            t, stream = record.get("t"), record.get("stream")
            latency, rss = record.get("latency_ms"), record.get("rss_mb")
            if not isinstance(t, int | float) or not _number(t):
                msg = f"{path}:{number}: t (number) and stream (integer) are required"
                raise TraceError(msg)
            if not isinstance(stream, int) or isinstance(stream, bool):
                msg = f"{path}:{number}: t (number) and stream (integer) are required"
                raise TraceError(msg)
            if (latency is not None and not _number(latency)) or (
                rss is not None and not _number(rss)
            ):
                msg = f"{path}:{number}: latency_ms and rss_mb must be numbers or null"
                raise TraceError(msg)
            try:
                yield Frame(
                    t=float(t),
                    stream=stream,
                    latency_ms=None if latency is None else float(latency),
                    rss_bytes=None if rss is None else int(float(rss) * MIB),
                )
            except RuntimeSpecError as exc:
                msg = f"{path}:{number}: {exc}"
                raise TraceError(msg) from exc


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def replay(args: argparse.Namespace) -> int:
    """``edgeforge runtime replay``."""
    from edgeforge.contracts.deployment import DeploymentSpec, StreamPriority  # noqa: PLC0415
    from edgeforge.contracts.io import ContractError, load_file  # noqa: PLC0415
    from edgeforge.runtime.adapt import (  # noqa: PLC0415
        AdaptiveController,
        Hysteresis,
        ladder_from_spec,
        stream_priorities,
    )
    from edgeforge.runtime.windows import Limits, RuntimeSpecError  # noqa: PLC0415

    events_file: TextIO | None = None
    try:
        spec = load_file(DeploymentSpec, args.spec)
        ladder = ladder_from_spec(spec, args.variant or ["model"])
        priorities = stream_priorities(spec)
        controller = AdaptiveController(
            ladder=ladder,
            limits=Limits.from_spec(spec, max_dropped_fraction=args.max_dropped),
            window_s=args.window,
            streams=sorted(priorities),
            critical=frozenset(s for s, p in priorities.items() if p is StreamPriority.CRITICAL),
            hysteresis=Hysteresis(args.degrade_after, args.recover_after, args.headroom),
            adaptive=not args.static,
        )
        if args.events_out is not None:
            args.events_out.parent.mkdir(parents=True, exist_ok=True)
            events_file = args.events_out.open("w", encoding="utf-8")
        last = 0.0
        for frame in read_trace(args.trace):
            last = frame.t
            for event in controller.observe(frame):
                _emit(event.to_json(), events_file)
        for event in controller.finish(args.end if args.end is not None else last):
            _emit(event.to_json(), events_file)
    except (ContractError, RuntimeSpecError, TraceError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if events_file is not None:
            events_file.close()
    summary = {"ladder": [r.describe() for r in ladder.rungs], **controller.summary()}
    per_ten = summary["violation_seconds_per_10_min"]
    print(
        f"{summary['windows']} windows of {args.window:g} s, {summary['violated_windows']} "
        f"violated: {summary['violation_seconds']:g} violation-seconds"
        + ("" if per_ten is None else f" ({per_ten:.1f} per 10 min)")
        + f"; final rung {summary['final_rung']}"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if summary["violated_windows"] == 0 else 1


def _emit(event: dict[str, object], handle: TextIO | None) -> None:
    line = json.dumps(event)
    print(line)
    if handle is not None:
        handle.write(line + "\n")
