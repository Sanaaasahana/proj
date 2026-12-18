"""Window-by-window constraint checks and violation accounting (H7 definitions, ADR 0041).

Stream time is cut into consecutive, non-overlapping windows of W seconds. Each window
is judged on its own frames against the deployment's hard limits:

* **latency:** the window's end-to-end latency at the spec's percentile (95th, linear
  interpolation) must not exceed ``latency_p95_ms``;
* **throughput:** every stream still expected to run must emit at least
  ``min_fps_per_stream`` frames per second (a dropped frame emits nothing; a frame
  answered by the tracker under rate adaptation counts as emitted);
* **dropped frames:** the share of dropped frames must not exceed the permitted share,
  when one is set;
* **memory:** the window's peak resident memory must not exceed the budget.

A limit the spec does not set is not checked. A limit whose quantity was not measured
in the window (memory on a device that cannot report it, latency in a window where no
frame finished) is **unevaluated**: it is reported, and never counted as met. A window
is violated when any check fails. Violation-seconds are violated windows x W, also
given per 10 minutes of stream time, as H7 defines them.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np

from edgeforge.contracts.deployment import DeploymentSpec

MIB: Final = 1024 * 1024
LATENCY_PERCENTILE: Final = 95.0
NORMALISE_TO_S: Final = 600.0


class RuntimeSpecError(ValueError):
    """Limits or observations that cannot be judged."""


@dataclass(frozen=True)
class Frame:
    """What happened to one input frame of one stream."""

    t: float
    """Stream time the frame arrived, in seconds."""
    stream: int
    latency_ms: float | None
    """End-to-end latency of its output; None when the frame was dropped (no output)."""
    rss_bytes: int | None = None
    """Resident memory of the deployment when the frame finished, if measured."""

    def __post_init__(self) -> None:
        if not math.isfinite(self.t) or self.t < 0:
            msg = f"frame time must be finite and >= 0, got {self.t}"
            raise RuntimeSpecError(msg)
        if self.stream < 0:
            msg = f"stream index must be >= 0, got {self.stream}"
            raise RuntimeSpecError(msg)
        if self.latency_ms is not None and (
            not math.isfinite(self.latency_ms) or self.latency_ms < 0
        ):
            msg = f"latency must be finite and >= 0, got {self.latency_ms}"
            raise RuntimeSpecError(msg)
        if self.rss_bytes is not None and self.rss_bytes < 0:
            msg = f"memory must be >= 0, got {self.rss_bytes}"
            raise RuntimeSpecError(msg)

    @property
    def dropped(self) -> bool:
        """No output was emitted for this frame."""
        return self.latency_ms is None


@dataclass(frozen=True)
class Limits:
    """The hard limits checked in every window."""

    latency_p95_ms: float | None = None
    min_fps_per_stream: float | None = None
    max_dropped_fraction: float | None = None
    memory_bytes: int | None = None

    def __post_init__(self) -> None:
        for name in ("latency_p95_ms", "min_fps_per_stream"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                msg = f"{name} must be finite and positive, got {value}"
                raise RuntimeSpecError(msg)
        if self.max_dropped_fraction is not None and not 0 <= self.max_dropped_fraction <= 1:
            msg = f"max_dropped_fraction must be in [0, 1], got {self.max_dropped_fraction}"
            raise RuntimeSpecError(msg)
        if self.memory_bytes is not None and self.memory_bytes <= 0:
            msg = f"memory_bytes must be positive, got {self.memory_bytes}"
            raise RuntimeSpecError(msg)

    @classmethod
    def from_spec(
        cls, spec: DeploymentSpec, *, max_dropped_fraction: float | None = None
    ) -> Limits:
        """The spec's hard limits. ``memory_budget_mb`` is read in MiB, the unit of the
        ``peak_rss_mb`` metric it is planned against."""
        budget = spec.constraints.memory_budget_mb
        return cls(
            latency_p95_ms=spec.constraints.latency_p95_ms,
            min_fps_per_stream=spec.workload.min_fps_per_stream,
            max_dropped_fraction=max_dropped_fraction,
            memory_bytes=None if budget is None else int(budget * MIB),
        )


class CheckState(enum.StrEnum):
    """How one limit fared in one window."""

    MET = "met"
    VIOLATED = "violated"
    UNEVALUATED = "unevaluated"


@dataclass(frozen=True)
class Check:
    """One limit in one window."""

    name: str
    state: CheckState
    value: float | None
    limit: float
    detail: str = ""

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "name": self.name,
            "state": self.state.value,
            "value": self.value,
            "limit": self.limit,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class WindowResult:
    """The verdict on one window."""

    index: int
    start: float
    end: float
    frames: int
    checks: tuple[Check, ...]

    @property
    def violated(self) -> bool:
        """Any check failed."""
        return any(c.state is CheckState.VIOLATED for c in self.checks)

    @property
    def failed(self) -> tuple[str, ...]:
        """Names of the failed checks."""
        return tuple(c.name for c in self.checks if c.state is CheckState.VIOLATED)

    def check(self, name: str) -> Check | None:
        """The check called ``name``, if it was made."""
        return next((c for c in self.checks if c.name == name), None)

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "index": self.index,
            "start": self.start,
            "end": self.end,
            "frames": self.frames,
            "violated": self.violated,
            "checks": [c.to_json() for c in self.checks],
        }


def _latency(emitted: Sequence[Frame], limit: float) -> Check:
    latencies = [f.latency_ms for f in emitted if f.latency_ms is not None]
    if not latencies:
        return Check(
            "latency_p95_ms",
            CheckState.UNEVALUATED,
            None,
            limit,
            "no frame finished in this window",
        )
    value = float(np.percentile(latencies, LATENCY_PERCENTILE, method="linear"))
    state = CheckState.MET if value <= limit else CheckState.VIOLATED
    return Check("latency_p95_ms", state, value, limit)


def _throughput(
    emitted: Sequence[Frame], streams: Sequence[int], width: float, limit: float
) -> Check:
    counts = dict.fromkeys(streams, 0)
    for frame in emitted:
        if frame.stream in counts:
            counts[frame.stream] += 1
    slowest = min(streams, key=lambda s: (counts[s], s))
    fps = counts[slowest] / width
    state = CheckState.MET if fps >= limit else CheckState.VIOLATED
    return Check("min_fps_per_stream", state, fps, limit, f"slowest stream {slowest}")


def _dropped(frames: Sequence[Frame], emitted: Sequence[Frame], limit: float) -> Check:
    if not frames:
        return Check("dropped_fraction", CheckState.UNEVALUATED, None, limit, "no frames arrived")
    share = (len(frames) - len(emitted)) / len(frames)
    state = CheckState.MET if share <= limit else CheckState.VIOLATED
    return Check("dropped_fraction", state, share, limit)


def _memory(frames: Sequence[Frame], limit: int) -> Check:
    readings = [f.rss_bytes for f in frames if f.rss_bytes is not None]
    if not readings:
        return Check(
            "memory_bytes",
            CheckState.UNEVALUATED,
            None,
            float(limit),
            "memory was not measured in this window",
        )
    peak = max(readings)
    state = CheckState.MET if peak <= limit else CheckState.VIOLATED
    return Check("memory_bytes", state, float(peak), float(limit))


def judge_window(
    frames: Sequence[Frame],
    limits: Limits,
    *,
    index: int,
    start: float,
    width: float,
    expected_streams: Iterable[int],
) -> WindowResult:
    """Check one window's frames against ``limits``.

    ``expected_streams`` are the streams that must sustain the frame rate in this window
    (streams shed by an adaptation are left out by the caller).
    """
    checks: list[Check] = []
    emitted = [f for f in frames if not f.dropped]
    if limits.latency_p95_ms is not None:
        checks.append(_latency(emitted, limits.latency_p95_ms))
    streams = sorted(set(expected_streams))
    if limits.min_fps_per_stream is not None and streams:
        checks.append(_throughput(emitted, streams, width, limits.min_fps_per_stream))
    if limits.max_dropped_fraction is not None:
        checks.append(_dropped(frames, emitted, limits.max_dropped_fraction))
    if limits.memory_bytes is not None:
        checks.append(_memory(frames, limits.memory_bytes))
    return WindowResult(index, start, start + width, len(frames), tuple(checks))


@dataclass
class ViolationAccount:
    """Running totals over judged windows."""

    width: float
    windows: int = 0
    violated: int = 0
    unevaluated: dict[str, int] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)

    def add(self, result: WindowResult) -> None:
        """Count one window."""
        self.windows += 1
        if result.violated:
            self.violated += 1
        for check in result.checks:
            if check.state is CheckState.VIOLATED:
                self.failures[check.name] = self.failures.get(check.name, 0) + 1
            elif check.state is CheckState.UNEVALUATED:
                self.unevaluated[check.name] = self.unevaluated.get(check.name, 0) + 1

    @property
    def stream_seconds(self) -> float:
        """Stream time judged so far."""
        return self.windows * self.width

    @property
    def violation_seconds(self) -> float:
        """Violated windows x W."""
        return self.violated * self.width

    @property
    def per_ten_minutes(self) -> float | None:
        """Violation-seconds per 10 minutes of stream time (None before any window)."""
        if self.windows == 0:
            return None
        return self.violation_seconds / self.stream_seconds * NORMALISE_TO_S

    def to_json(self) -> Mapping[str, object]:
        """A JSON-ready view."""
        return {
            "window_s": self.width,
            "windows": self.windows,
            "violated_windows": self.violated,
            "stream_seconds": self.stream_seconds,
            "violation_seconds": self.violation_seconds,
            "violation_seconds_per_10_min": self.per_ten_minutes,
            "failures": dict(sorted(self.failures.items())),
            "unevaluated": dict(sorted(self.unevaluated.items())),
        }
