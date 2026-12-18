"""Basic runtime adaptation: a bounded degradation ladder driven by window verdicts (ADR 0041).

The deployment starts on the ladder's first rung (full quality). At the end of every
window of W seconds the controller judges the window (:mod:`edgeforge.runtime.windows`)
and decides:

* **degrade** one rung after ``degrade_after`` consecutive violated windows;
* **recover** one rung after ``recover_after`` consecutive windows that met every
  evaluated limit with headroom (latency and memory at most ``headroom`` x their
  limits; throughput and dropped frames met). A window with an unevaluated check never
  counts toward recovery, and never toward degradation either;
* at the last rung and still violating, report the ladder as exhausted, once per
  violation episode.

A decision takes effect from the next window, so each window is judged under one rung.
Every transition is an explicit event: violation started or ended (with the episode's
length), degraded, recovered, ladder exhausted. Each carries the running
violation-seconds.

The ladder is ordered from most to least quality and bounded (at most
:data:`MAX_RUNGS`). It holds only adaptations the deployment spec permits: switching to
a cheaper prevalidated variant, detecting on every n-th frame and tracking in between
(detection tasks only), and shedding normal-priority streams (critical streams are
never shed).
"""

from __future__ import annotations

import enum
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Final

from edgeforge.contracts.deployment import Adaptation, DeploymentSpec, StreamPriority
from edgeforge.runtime.windows import (
    CheckState,
    Frame,
    Limits,
    RuntimeSpecError,
    ViolationAccount,
    WindowResult,
    judge_window,
)

MAX_RUNGS: Final = 16
DEFAULT_DETECTION_INTERVALS: Final = (2, 3, 4)
MIN_DETECTION_INTERVAL: Final = 2
MAX_DETECTION_INTERVAL: Final = 8


@dataclass(frozen=True)
class Rung:
    """One complete runtime configuration on the ladder."""

    name: str
    variant: str
    detect_every: int = 1
    """Run detection on every n-th frame of a stream; track objects in between."""
    shed_normal_streams: bool = False

    def describe(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "name": self.name,
            "variant": self.variant,
            "detect_every": self.detect_every,
            "shed_normal_streams": self.shed_normal_streams,
        }


@dataclass(frozen=True)
class Ladder:
    """Rungs from full quality (first) to most degraded (last)."""

    rungs: tuple[Rung, ...]

    def __post_init__(self) -> None:
        if not self.rungs:
            msg = "a ladder needs at least one rung"
            raise RuntimeSpecError(msg)
        if len(self.rungs) > MAX_RUNGS:
            msg = f"a ladder has at most {MAX_RUNGS} rungs, got {len(self.rungs)}"
            raise RuntimeSpecError(msg)
        first = self.rungs[0]
        if first.detect_every != 1 or first.shed_normal_streams:
            msg = "the first rung must be the full configuration (detect every frame, no shedding)"
            raise RuntimeSpecError(msg)
        names = [r.name for r in self.rungs]
        if len(set(names)) != len(names):
            msg = "rung names must be unique"
            raise RuntimeSpecError(msg)
        for before, after in zip(self.rungs, self.rungs[1:], strict=False):
            if not 1 <= after.detect_every <= MAX_DETECTION_INTERVAL:
                msg = (
                    f"detect_every must be 1 to {MAX_DETECTION_INTERVAL}, got {after.detect_every}"
                )
                raise RuntimeSpecError(msg)
            if after.detect_every < before.detect_every or (
                before.shed_normal_streams and not after.shed_normal_streams
            ):
                msg = f"rung {after.name!r} undoes a degradation of {before.name!r}"
                raise RuntimeSpecError(msg)
            if (after.variant, after.detect_every, after.shed_normal_streams) == (
                before.variant,
                before.detect_every,
                before.shed_normal_streams,
            ):
                msg = f"rung {after.name!r} is the same configuration as {before.name!r}"
                raise RuntimeSpecError(msg)

    def __len__(self) -> int:
        return len(self.rungs)


def ladder_from_spec(
    spec: DeploymentSpec,
    variants: Sequence[str],
    *,
    detection_intervals: Sequence[int] = DEFAULT_DETECTION_INTERVALS,
) -> Ladder:
    """The ladder the spec's permitted adaptations allow.

    ``variants`` are prevalidated model variants, best quality first; switching between
    them must be permitted when more than one is given. Order of degradation: cheaper
    variants, then sparser detection (on the cheapest variant), then shedding.
    """
    if not variants:
        msg = "at least one variant is needed"
        raise RuntimeSpecError(msg)
    if len(set(variants)) != len(variants):
        msg = "variants must not repeat"
        raise RuntimeSpecError(msg)
    permitted = set(spec.permitted_adaptations)
    if len(variants) > 1 and Adaptation.SWITCH_VARIANT not in permitted:
        msg = "several variants given, but the spec does not permit switch_variant"
        raise RuntimeSpecError(msg)
    rungs = [Rung("full", variants[0])]
    for variant in variants[1:]:
        rungs.append(Rung(f"variant {variant}", variant))
    cheapest = variants[-1]
    if Adaptation.REDUCE_DETECTION_RATE in permitted:
        # The spec contract already limits this adaptation to object detection.
        if sorted(set(detection_intervals)) != list(detection_intervals) or any(
            n < MIN_DETECTION_INTERVAL for n in detection_intervals
        ):
            msg = "detection intervals must be increasing and at least 2"
            raise RuntimeSpecError(msg)
        rungs.extend(Rung(f"detect every {n}", cheapest, n) for n in detection_intervals)
    if Adaptation.SHED_NORMAL_STREAMS in permitted and normal_streams(spec):
        last = rungs[-1]
        rungs.append(Rung("shed normal streams", last.variant, last.detect_every, True))
    return Ladder(tuple(rungs))


def stream_priorities(spec: DeploymentSpec) -> dict[int, StreamPriority]:
    """Each stream's priority: its own entry, else ``default``, else normal."""
    default = spec.priority.get("default", StreamPriority.NORMAL)
    return {
        index: spec.priority.get(f"stream_{index}", default)
        for index in range(spec.workload.streams)
    }


def normal_streams(spec: DeploymentSpec) -> list[int]:
    """Streams that may be shed."""
    return [s for s, p in stream_priorities(spec).items() if p is StreamPriority.NORMAL]


class EventKind(enum.StrEnum):
    """What the controller reports."""

    VIOLATION_STARTED = "violation_started"
    VIOLATION_ENDED = "violation_ended"
    DEGRADED = "degraded"
    RECOVERED = "recovered"
    LADDER_EXHAUSTED = "ladder_exhausted"


@dataclass(frozen=True)
class Event:
    """One explicit runtime event, at the end of the window that caused it."""

    kind: EventKind
    t: float
    window: int
    rung: str
    """The rung in force after the event."""
    detail: str
    failed: tuple[str, ...] = ()
    violation_seconds: float = 0.0
    episode_s: float | None = None
    """For ``violation_ended``: how long the violation lasted."""

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "kind": self.kind.value,
            "t": self.t,
            "window": self.window,
            "rung": self.rung,
            "detail": self.detail,
            "failed": list(self.failed),
            "violation_seconds": self.violation_seconds,
            "episode_s": self.episode_s,
        }


@dataclass(frozen=True)
class Hysteresis:
    """How many windows it takes to move on the ladder."""

    degrade_after: int = 1
    recover_after: int = 3
    headroom: float = 0.8

    def __post_init__(self) -> None:
        if self.degrade_after < 1 or self.recover_after < 1:
            msg = "degrade_after and recover_after must be at least 1"
            raise RuntimeSpecError(msg)
        if not 0 < self.headroom <= 1:
            msg = f"headroom must be in (0, 1], got {self.headroom}"
            raise RuntimeSpecError(msg)


HEADROOM_CHECKS: Final = frozenset({"latency_p95_ms", "memory_bytes"})


def has_headroom(result: WindowResult, headroom: float) -> bool:
    """Every check met and evaluated, with latency and memory at most headroom x limit."""
    for check in result.checks:
        if check.state is not CheckState.MET:
            return False
        if check.name in HEADROOM_CHECKS and (
            check.value is None or check.value > headroom * check.limit
        ):
            return False
    return True


@dataclass
class AdaptiveController:
    """Judges windows as frames arrive and moves along the ladder."""

    ladder: Ladder
    limits: Limits
    window_s: float
    streams: Sequence[int]
    critical: frozenset[int] = frozenset()
    hysteresis: Hysteresis = field(default_factory=Hysteresis)
    start: float = 0.0
    adaptive: bool = True
    """False judges and accounts without moving (a static baseline)."""

    current: int = field(init=False, default=0)
    account: ViolationAccount = field(init=False)
    windows: list[WindowResult] = field(init=False, default_factory=list)
    events: list[Event] = field(init=False, default_factory=list)
    _pending: list[Frame] = field(init=False, default_factory=list)
    _index: int = field(init=False, default=0)
    _violated_run: int = field(init=False, default=0)
    _clean_run: int = field(init=False, default=0)
    _episode_start: float | None = field(init=False, default=None)
    _exhausted_reported: bool = field(init=False, default=False)
    _last_t: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        if not math.isfinite(self.window_s) or self.window_s <= 0:
            msg = f"window_s must be finite and positive, got {self.window_s}"
            raise RuntimeSpecError(msg)
        if not self.streams:
            msg = "at least one stream is needed"
            raise RuntimeSpecError(msg)
        unknown = self.critical - set(self.streams)
        if unknown:
            msg = f"critical streams {sorted(unknown)} are not streams of this deployment"
            raise RuntimeSpecError(msg)
        self.account = ViolationAccount(self.window_s)
        self._last_t = self.start

    @property
    def rung(self) -> Rung:
        """The rung in force."""
        return self.ladder.rungs[self.current]

    def _window_start(self, index: int) -> float:
        return self.start + index * self.window_s

    def expected_streams(self) -> list[int]:
        """Streams that must keep their frame rate under the current rung."""
        if self.rung.shed_normal_streams:
            return [s for s in self.streams if s in self.critical]
        return list(self.streams)

    def observe(self, frame: Frame) -> list[Event]:
        """Take one frame; returns the events of any windows it closed."""
        if frame.t < self._last_t:
            msg = f"frames must arrive in time order: {frame.t} after {self._last_t}"
            raise RuntimeSpecError(msg)
        if frame.stream not in self.streams:
            msg = f"frame of unknown stream {frame.stream}"
            raise RuntimeSpecError(msg)
        self._last_t = frame.t
        events = self.advance(frame.t)
        self._pending.append(frame)
        return events

    def advance(self, t: float) -> list[Event]:
        """Close every window that ends at or before ``t`` (empty windows included)."""
        events: list[Event] = []
        while t >= self._window_start(self._index + 1):
            events.extend(self._close())
        return events

    def finish(self, t: float) -> list[Event]:
        """Close the windows up to ``t``; a trailing partial window is not judged."""
        if t < self._last_t:
            msg = f"finish time {t} is before the last frame {self._last_t}"
            raise RuntimeSpecError(msg)
        events = self.advance(t)
        if self._episode_start is not None:
            end = self._window_start(self._index)
            ended = self._event(
                EventKind.VIOLATION_ENDED,
                "the run ended during a violation",
                episode_s=end - self._episode_start,
            )
            self._episode_start = None
            self.events.append(ended)
            events.append(ended)
        return events

    def _event(
        self,
        kind: EventKind,
        detail: str,
        failed: Iterable[str] = (),
        episode_s: float | None = None,
    ) -> Event:
        return Event(
            kind=kind,
            t=self._window_start(self._index),
            window=self._index - 1,
            rung=self.rung.name,
            detail=detail,
            failed=tuple(failed),
            violation_seconds=self.account.violation_seconds,
            episode_s=episode_s,
        )

    def _close(self) -> list[Event]:
        start = self._window_start(self._index)
        frames = [f for f in self._pending if f.t < start + self.window_s]
        self._pending = [f for f in self._pending if f.t >= start + self.window_s]
        result = judge_window(
            frames,
            self.limits,
            index=self._index,
            start=start,
            width=self.window_s,
            expected_streams=self.expected_streams(),
        )
        self.windows.append(result)
        self.account.add(result)
        self._index += 1
        events: list[Event] = []
        if result.violated:
            self._violated_run += 1
            self._clean_run = 0
            if self._episode_start is None:
                self._episode_start = start
                self._exhausted_reported = False
                events.append(
                    self._event(EventKind.VIOLATION_STARTED, "a limit was broken", result.failed)
                )
            if self.adaptive and self._violated_run >= self.hysteresis.degrade_after:
                events.extend(self._degrade(result))
        else:
            self._violated_run = 0
            if self._episode_start is not None:
                episode = start - self._episode_start
                self._episode_start = None
                events.append(
                    self._event(EventKind.VIOLATION_ENDED, "every limit met", episode_s=episode)
                )
            if has_headroom(result, self.hysteresis.headroom):
                self._clean_run += 1
            else:
                self._clean_run = 0
            if (
                self.adaptive
                and self.current > 0
                and self._clean_run >= self.hysteresis.recover_after
            ):
                previous = self.rung.name
                self.current -= 1
                self._clean_run = 0
                events.append(
                    self._event(EventKind.RECOVERED, f"headroom held, back up from {previous}")
                )
        self.events.extend(events)
        return events

    def _degrade(self, result: WindowResult) -> list[Event]:
        if self.current + 1 < len(self.ladder):
            previous = self.rung.name
            self.current += 1
            self._violated_run = 0
            return [
                self._event(
                    EventKind.DEGRADED,
                    f"down from {previous}: {', '.join(result.failed)}",
                    result.failed,
                )
            ]
        if not self._exhausted_reported:
            self._exhausted_reported = True
            return [
                self._event(
                    EventKind.LADDER_EXHAUSTED,
                    "still violating on the last rung",
                    result.failed,
                )
            ]
        return []

    def summary(self) -> dict[str, object]:
        """Accounting and where the controller ended."""
        return {
            **self.account.to_json(),
            "final_rung": self.rung.name,
            "events": {kind.value: sum(e.kind is kind for e in self.events) for kind in EventKind},
        }
