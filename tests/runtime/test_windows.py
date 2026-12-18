"""Window checks and violation accounting (edgeforge.runtime.windows, ADR 0041)."""

from __future__ import annotations

import pytest

from edgeforge.contracts.deployment import DeploymentSpec
from edgeforge.runtime.windows import (
    MIB,
    CheckState,
    Frame,
    Limits,
    RuntimeSpecError,
    ViolationAccount,
    judge_window,
)

LIMITS = Limits(
    latency_p95_ms=50.0, min_fps_per_stream=10.0, max_dropped_fraction=0.1, memory_bytes=100 * MIB
)


def _frames(
    stream: int, count: int, latency: float | None = 20.0, rss_mb: float | None = 50.0
) -> list[Frame]:
    return [
        Frame(
            t=i / count,
            stream=stream,
            latency_ms=latency,
            rss_bytes=None if rss_mb is None else int(rss_mb * MIB),
        )
        for i in range(count)
    ]


def _judge(
    frames: list[Frame], limits: Limits = LIMITS, streams: tuple[int, ...] = (0, 1)
) -> dict[str, CheckState]:
    result = judge_window(frames, limits, index=0, start=0.0, width=1.0, expected_streams=streams)
    return {c.name: c.state for c in result.checks}


def test_a_healthy_window_meets_every_limit() -> None:
    states = _judge(_frames(0, 12) + _frames(1, 12))
    assert set(states.values()) == {CheckState.MET}


def test_each_limit_can_fail_on_its_own() -> None:
    slow = _frames(0, 12) + _frames(1, 12, latency=80.0)
    assert _judge(slow)["latency_p95_ms"] is CheckState.VIOLATED
    starved = _frames(0, 12) + _frames(1, 5)
    assert _judge(starved)["min_fps_per_stream"] is CheckState.VIOLATED
    drops = _frames(0, 12) + _frames(1, 12) + _frames(1, 4, latency=None)
    states = _judge(drops)
    assert states["dropped_fraction"] is CheckState.VIOLATED  # 4 of 28
    assert states["min_fps_per_stream"] is CheckState.MET  # dropped frames emit nothing
    heavy = _frames(0, 12) + _frames(1, 12, rss_mb=120.0)
    assert _judge(heavy)["memory_bytes"] is CheckState.VIOLATED


def test_unmeasured_limits_are_unevaluated_not_met() -> None:
    no_memory = _frames(0, 12, rss_mb=None) + _frames(1, 12, rss_mb=None)
    assert _judge(no_memory)["memory_bytes"] is CheckState.UNEVALUATED
    result = judge_window([], LIMITS, index=3, start=3.0, width=1.0, expected_streams=(0,))
    states = {c.name: c.state for c in result.checks}
    assert states == {
        "latency_p95_ms": CheckState.UNEVALUATED,
        "min_fps_per_stream": CheckState.VIOLATED,  # a stall: nothing emitted
        "dropped_fraction": CheckState.UNEVALUATED,
        "memory_bytes": CheckState.UNEVALUATED,
    }
    assert result.violated
    assert result.failed == ("min_fps_per_stream",)
    assert result.to_json()["end"] == 4.0


def test_shed_streams_are_not_expected() -> None:
    only_critical = _frames(0, 12)
    assert _judge(only_critical, streams=(0,))["min_fps_per_stream"] is CheckState.MET
    assert _judge(only_critical, streams=(0, 1))["min_fps_per_stream"] is CheckState.VIOLATED


def test_unset_limits_are_not_checked() -> None:
    assert _judge(_frames(0, 1), Limits()) == {}


def test_latency_uses_the_95th_percentile() -> None:
    frames = [Frame(t=i / 20, stream=0, latency_ms=float(i)) for i in range(20)]
    result = judge_window(
        frames, Limits(latency_p95_ms=18.0), index=0, start=0, width=1, expected_streams=(0,)
    )
    check = result.check("latency_p95_ms")
    assert check is not None
    assert check.value == pytest.approx(18.05)
    assert check.state is CheckState.VIOLATED


def test_limits_from_spec_and_validation() -> None:
    spec = DeploymentSpec.model_validate(
        {
            "schema_version": 1,
            "task": "object_detection",
            "device": "auto",
            "workload": {
                "streams": 2,
                "min_fps_per_stream": 15,
                "input": {"width": 640, "height": 480},
            },
            "constraints": {"memory_budget_mb": 512, "latency_p95_ms": 66},
        }
    )
    limits = Limits.from_spec(spec, max_dropped_fraction=0.05)
    assert limits == Limits(66.0, 15.0, 0.05, 512 * MIB)
    with pytest.raises(RuntimeSpecError, match="max_dropped_fraction"):
        Limits(max_dropped_fraction=1.5)
    with pytest.raises(RuntimeSpecError, match="latency_p95_ms"):
        Limits(latency_p95_ms=0)
    with pytest.raises(RuntimeSpecError, match="memory_bytes"):
        Limits(memory_bytes=0)
    with pytest.raises(RuntimeSpecError, match="frame time"):
        Frame(t=-1, stream=0, latency_ms=1)
    with pytest.raises(RuntimeSpecError, match="latency"):
        Frame(t=0, stream=0, latency_ms=float("nan"))
    with pytest.raises(RuntimeSpecError, match="stream index"):
        Frame(t=0, stream=-1, latency_ms=1)
    with pytest.raises(RuntimeSpecError, match="memory"):
        Frame(t=0, stream=0, latency_ms=1, rss_bytes=-5)


def test_violation_seconds_per_ten_minutes() -> None:
    account = ViolationAccount(width=2.0)
    assert account.per_ten_minutes is None
    healthy = judge_window(
        _frames(0, 30), LIMITS, index=0, start=0, width=2.0, expected_streams=(0,)
    )
    stalled = judge_window([], LIMITS, index=1, start=2, width=2.0, expected_streams=(0,))
    for result in (healthy, stalled, healthy, healthy):
        account.add(result)
    assert (account.windows, account.violated, account.violation_seconds) == (4, 1, 2.0)
    assert account.per_ten_minutes == pytest.approx(2.0 / 8.0 * 600)
    summary = account.to_json()
    assert summary["failures"] == {"min_fps_per_stream": 1}
    assert summary["unevaluated"] == {"dropped_fraction": 1, "latency_p95_ms": 1, "memory_bytes": 1}
