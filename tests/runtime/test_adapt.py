"""The degradation ladder and adaptive controller (edgeforge.runtime.adapt, ADR 0041)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from edgeforge.cli import main
from edgeforge.contracts.deployment import DeploymentSpec
from edgeforge.runtime.adapt import (
    MAX_RUNGS,
    AdaptiveController,
    EventKind,
    Hysteresis,
    Ladder,
    Rung,
    ladder_from_spec,
    normal_streams,
    stream_priorities,
)
from edgeforge.runtime.windows import Frame, Limits, RuntimeSpecError

FPS = 20


def _spec(**overrides: Any) -> DeploymentSpec:
    document: dict[str, Any] = {
        "schema_version": 1,
        "task": "object_detection",
        "device": "auto",
        "workload": {
            "streams": 3,
            "min_fps_per_stream": 15,
            "input": {"width": 640, "height": 480},
        },
        "constraints": {"latency_p95_ms": 50},
        "priority": {"stream_0": "critical"},
        "permitted_adaptations": ["switch_variant", "reduce_detection_rate", "shed_normal_streams"],
    }
    document.update(overrides)
    return DeploymentSpec.model_validate(document)


# The ladder ---------------------------------------------------------------------------


def test_ladder_follows_the_permitted_adaptations_in_order() -> None:
    ladder = ladder_from_spec(_spec(), ["fp32", "int8"])
    assert [r.describe() for r in ladder.rungs] == [
        {"name": "full", "variant": "fp32", "detect_every": 1, "shed_normal_streams": False},
        {
            "name": "variant int8",
            "variant": "int8",
            "detect_every": 1,
            "shed_normal_streams": False,
        },
        {
            "name": "detect every 2",
            "variant": "int8",
            "detect_every": 2,
            "shed_normal_streams": False,
        },
        {
            "name": "detect every 3",
            "variant": "int8",
            "detect_every": 3,
            "shed_normal_streams": False,
        },
        {
            "name": "detect every 4",
            "variant": "int8",
            "detect_every": 4,
            "shed_normal_streams": False,
        },
        {
            "name": "shed normal streams",
            "variant": "int8",
            "detect_every": 4,
            "shed_normal_streams": True,
        },
    ]
    static = ladder_from_spec(_spec(permitted_adaptations=[]), ["fp32"])
    assert [r.name for r in static.rungs] == ["full"]
    assert stream_priorities(_spec()) == {0: "critical", 1: "normal", 2: "normal"}
    everyone_critical = _spec(
        priority={"default": "critical"}, permitted_adaptations=["reduce_detection_rate"]
    )
    assert normal_streams(everyone_critical) == []


def test_ladder_refusals() -> None:
    with pytest.raises(RuntimeSpecError, match="does not permit switch_variant"):
        ladder_from_spec(_spec(permitted_adaptations=[]), ["fp32", "int8"])
    with pytest.raises(RuntimeSpecError, match="increasing and at least 2"):
        ladder_from_spec(_spec(), ["m"], detection_intervals=(3, 2))
    with pytest.raises(RuntimeSpecError, match="must not repeat"):
        ladder_from_spec(_spec(), ["m", "m"])
    with pytest.raises(RuntimeSpecError, match="at least one variant"):
        ladder_from_spec(_spec(), [])
    with pytest.raises(RuntimeSpecError, match="detect_every must be 1 to 8"):
        ladder_from_spec(_spec(), ["m"], detection_intervals=(2, 9))
    with pytest.raises(RuntimeSpecError, match="at most"):
        Ladder(tuple(Rung(f"r{i}", f"v{i}") for i in range(MAX_RUNGS + 1)))
    with pytest.raises(RuntimeSpecError, match="full configuration"):
        Ladder((Rung("a", "m", 2),))
    with pytest.raises(RuntimeSpecError, match="undoes"):
        Ladder((Rung("a", "m"), Rung("b", "m", 3), Rung("c", "m", 2)))
    with pytest.raises(RuntimeSpecError, match="same configuration"):
        Ladder((Rung("a", "m"), Rung("b", "m")))
    with pytest.raises(RuntimeSpecError, match="unique"):
        Ladder((Rung("a", "m"), Rung("a", "n")))


# The controller -----------------------------------------------------------------------


class System:
    """A deployment under contention: latency depends on the rung and the load."""

    BASE: ClassVar[dict[str, float]] = {"full": 30.0, "variant int8": 18.0, "detect every 2": 10.0}

    def __init__(self, busy: tuple[float, float], factor: float) -> None:
        self.busy = busy
        self.factor = factor

    def latency(self, rung: str, t: float) -> float:
        load = self.factor if self.busy[0] <= t < self.busy[1] else 1.0
        return self.BASE[rung] * load


def _run(controller: AdaptiveController, system: System, seconds: float) -> None:
    for tick in range(int(seconds * FPS)):
        t = tick / FPS
        for stream in controller.streams:
            controller.observe(Frame(t, stream, system.latency(controller.rung.name, t)))
    controller.finish(seconds)


def _controller(adaptive: bool = True) -> AdaptiveController:
    ladder = ladder_from_spec(
        _spec(permitted_adaptations=["switch_variant", "reduce_detection_rate"]),
        ["fp32", "int8"],
        detection_intervals=(2,),
    )
    return AdaptiveController(
        ladder=ladder,
        limits=Limits(latency_p95_ms=50.0, min_fps_per_stream=15.0),
        window_s=2.0,
        streams=[0, 1],
        hysteresis=Hysteresis(degrade_after=1, recover_after=3, headroom=0.8),
        adaptive=adaptive,
    )


def test_adaptation_cuts_violation_seconds_and_recovers() -> None:
    system = System(busy=(20.0, 60.0), factor=2.5)  # full: 75 ms, int8: 45 ms under load
    static = _controller(adaptive=False)
    _run(static, system, 100.0)
    adaptive = _controller()
    _run(adaptive, system, 100.0)
    assert static.account.violation_seconds == 40.0  # the whole busy period
    assert adaptive.account.violation_seconds == 2.0  # one window to react
    kinds = [e.kind for e in adaptive.events]
    assert kinds == [
        EventKind.VIOLATION_STARTED,
        EventKind.DEGRADED,
        EventKind.VIOLATION_ENDED,
        EventKind.RECOVERED,
    ]
    started, degraded, ended, recovered = adaptive.events
    assert (started.t, started.window, started.failed) == (22.0, 10, ("latency_p95_ms",))
    assert degraded.rung == "variant int8"
    assert ended.episode_s == 2.0
    # Recovery waits for 3 windows with headroom after the load ends at t = 60.
    assert recovered.t == 66.0
    assert recovered.rung == "full"
    assert adaptive.summary()["final_rung"] == "full"
    assert adaptive.account.per_ten_minutes == pytest.approx(2.0 / 100.0 * 600)
    assert json.dumps([e.to_json() for e in adaptive.events])


def test_no_headroom_means_no_recovery_flapping() -> None:
    # Under load int8 runs at 18 x 2.5 = 45 ms: within 50 but above the 40 ms headroom.
    system = System(busy=(0.0, 1e9), factor=2.5)
    controller = _controller()
    _run(controller, system, 60.0)
    assert [e.kind for e in controller.events].count(EventKind.RECOVERED) == 0
    assert controller.rung.name == "variant int8"


def test_exhausted_ladder_is_reported_once_per_episode() -> None:
    system = System(busy=(10.0, 40.0), factor=10.0)  # even the last rung is too slow
    controller = _controller()
    _run(controller, system, 60.0)
    kinds = [e.kind for e in controller.events]
    assert kinds.count(EventKind.LADDER_EXHAUSTED) == 1
    assert kinds.index(EventKind.LADDER_EXHAUSTED) > kinds.index(EventKind.DEGRADED)
    assert controller.account.failures == {"latency_p95_ms": 15}


def test_stalls_and_the_end_of_the_run() -> None:
    controller = _controller(adaptive=False)
    for tick in range(4 * FPS):
        for stream in (0, 1):
            controller.observe(Frame(tick / FPS, stream, 10.0))
    controller.observe(Frame(10.0, 0, 10.0))  # nothing between 4 s and 10 s: a stall
    events = controller.finish(11.0)
    assert [w.violated for w in controller.windows] == [False, False, True, True, True]
    assert events[-1].kind is EventKind.VIOLATION_ENDED
    assert events[-1].detail == "the run ended during a violation"
    assert events[-1].episode_s == 6.0
    assert controller.events[-1] is events[-1]
    assert len(controller.windows) == 5  # the partial window 10-11 s is not judged


def test_shedding_keeps_critical_streams_only() -> None:
    ladder = Ladder((Rung("full", "m"), Rung("shed", "m", 1, True)))
    controller = AdaptiveController(
        ladder=ladder,
        limits=Limits(min_fps_per_stream=15.0),
        window_s=1.0,
        streams=[0, 1],
        critical=frozenset({0}),
    )
    for tick in range(5 * FPS):
        controller.observe(Frame(tick / FPS, 0, 5.0))
        if controller.rung.name == "full" and tick < FPS:
            controller.observe(Frame(tick / FPS, 1, 5.0))
    controller.finish(5.0)
    assert [w.violated for w in controller.windows] == [False, True, False, False, False]
    assert controller.rung.name == "full" or controller.windows[-1].violated is False


def test_controller_refusals() -> None:
    with pytest.raises(RuntimeSpecError, match="window_s"):
        AdaptiveController(Ladder((Rung("a", "m"),)), Limits(), 0.0, [0])
    with pytest.raises(RuntimeSpecError, match="at least one stream"):
        AdaptiveController(Ladder((Rung("a", "m"),)), Limits(), 1.0, [])
    with pytest.raises(RuntimeSpecError, match="not streams"):
        AdaptiveController(Ladder((Rung("a", "m"),)), Limits(), 1.0, [0], critical=frozenset({3}))
    controller = AdaptiveController(Ladder((Rung("a", "m"),)), Limits(), 1.0, [0])
    controller.observe(Frame(2.0, 0, 1.0))
    with pytest.raises(RuntimeSpecError, match="time order"):
        controller.observe(Frame(1.0, 0, 1.0))
    with pytest.raises(RuntimeSpecError, match="unknown stream"):
        controller.observe(Frame(3.0, 7, 1.0))
    with pytest.raises(RuntimeSpecError, match="before the last frame"):
        controller.finish(1.5)
    with pytest.raises(RuntimeSpecError, match="headroom"):
        Hysteresis(headroom=0)
    with pytest.raises(RuntimeSpecError, match="at least 1"):
        Hysteresis(recover_after=0)


# The replay command -------------------------------------------------------------------


def test_replay_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(
        _spec(
            workload={"streams": 1, "min_fps_per_stream": 5, "input": {"width": 64, "height": 64}},
            priority={},
        ).model_dump_json(),
        encoding="utf-8",
    )
    trace = tmp_path / "trace.jsonl"
    lines: list[dict[str, object]] = [
        {"t": i / 10, "stream": 0, "latency_ms": 20.0 if i < 40 else 90.0, "rss_mb": 100}
        for i in range(80)
    ]
    lines.append({"t": 8.0, "stream": 0, "latency_ms": None})
    trace.write_text("\n".join(json.dumps(line) for line in lines) + "\n\n", encoding="utf-8")
    events = tmp_path / "events.jsonl"
    out = tmp_path / "summary.json"
    code = main(
        [
            "runtime",
            "replay",
            str(trace),
            "--spec",
            str(spec),
            "--window",
            "2",
            "--variant",
            "fp32",
            "--variant",
            "int8",
            "--events-out",
            str(events),
            "--out",
            str(out),
        ]
    )
    stdout = capsys.readouterr().out
    assert code == 1
    assert "4 windows of 2 s, 2 violated: 4 violation-seconds" in stdout
    written = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert [e["kind"] for e in written][:2] == ["violation_started", "degraded"]
    summary = json.loads(out.read_text(encoding="utf-8"))
    assert summary["violated_windows"] == 2
    assert summary["ladder"][0]["variant"] == "fp32"

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"t": 0, "stream": "zero", "latency_ms": 1}\n', encoding="utf-8")
    assert main(["runtime", "replay", str(bad), "--spec", str(spec), "--window", "2"]) == 1
    assert "stream (integer)" in capsys.readouterr().err
    unknown = tmp_path / "unknown.jsonl"
    unknown.write_text('{"t": 0, "stream": 0, "latency_ms": 1, "fps": 3}\n', encoding="utf-8")
    assert main(["runtime", "replay", str(unknown), "--spec", str(spec), "--window", "2"]) == 1
    assert "unknown fields ['fps']" in capsys.readouterr().err
    quiet = tmp_path / "quiet.jsonl"
    quiet.write_text(
        "\n".join(json.dumps({"t": i / 10, "stream": 0, "latency_ms": 5}) for i in range(41)),
        encoding="utf-8",
    )
    assert (
        main(["runtime", "replay", str(quiet), "--spec", str(spec), "--window", "2", "--static"])
        == 0
    )
