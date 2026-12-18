"""ForgePlan v0 against hand-made cases and an independent exhaustive oracle (ADR 0037)."""

from __future__ import annotations

import dataclasses
import itertools
import json
import random
from pathlib import Path

import pytest
from pydantic import ValidationError

from edgeforge.cli import main
from edgeforge.contracts.plan import PlanSpec, QualityEvidence
from edgeforge.plan import Candidate, Verdict, candidates_from_records, pareto_front, plan

HIGHER = {"throughput_fps", "coco_map50_95"}


def cand(label: str, **values: float | None) -> Candidate:
    present = {k: v for k, v in values.items() if v is not None}
    missing = {k: "not measured (unavailable)" for k, v in values.items() if v is None}
    return Candidate(
        label=label,
        manifest_hash="sha256:" + label.encode().hex().ljust(64, "0")[:64],
        model_artifact="sha256:" + "1" * 64,
        backend="onnxruntime",
        device="CPU",
        precision="fp32",
        threads=None,
        values=present,
        missing=missing,
    )


def spec(**fields: object) -> PlanSpec:
    return PlanSpec.model_validate({"schema_version": 1, **fields})


NANO = cand("nano", latency_ms_p50=8.0, latency_ms_p95=9.0, peak_rss_mb=150.0, coco_map50_95=0.26)
TINY = cand("tiny", latency_ms_p50=15.0, latency_ms_p95=17.0, peak_rss_mb=200.0, coco_map50_95=0.33)
SMALL = cand("s", latency_ms_p50=40.0, latency_ms_p95=44.0, peak_rss_mb=400.0, coco_map50_95=0.40)
ZOO = [NANO, TINY, SMALL]


def test_feasible_plan_and_front() -> None:
    s = spec(limits={"latency_ms_p95": 20, "coco_map50_95": 0.25}, objective="coco_map50_95")
    result = plan(s, ZOO)
    assert result.verdict is Verdict.FEASIBLE
    assert result.plan is TINY
    assert [c.label for c in result.feasible] == ["nano", "tiny"]
    assert [c.label for c in result.pareto_front] == ["nano", "tiny"]  # speed vs accuracy
    assert [(a.candidate.label, a.broken) for a in result.rejected] == [("s", ("latency_ms_p95",))]
    assert result.relaxation is None
    assert json.loads(json.dumps(result.to_json(s)))["plan"]["label"] == "tiny"


def test_a_value_equal_to_the_limit_meets_it() -> None:
    s = spec(limits={"latency_ms_p95": 17.0, "coco_map50_95": 0.33}, objective="latency_ms_p50")
    assert plan(s, ZOO).plan is TINY


def test_missing_evidence_is_never_feasible_nor_infeasible() -> None:
    blind = cand("blind", latency_ms_p50=1.0, latency_ms_p95=None, peak_rss_mb=10.0)
    s = spec(limits={"latency_ms_p95": 10, "coco_map50_95": 0.3}, objective="latency_ms_p50")
    result = plan(s, [blind, SMALL])
    assert result.verdict is Verdict.INSUFFICIENT_EVIDENCE
    (undecided,) = result.undecided
    assert undecided.candidate is blind
    assert undecided.unknown == ("coco_map50_95", "latency_ms_p95")
    assert blind.why_missing("latency_ms_p95") == "not measured (unavailable)"
    assert blind.why_missing("coco_map50_95") == "no accuracy evidence for this model file"
    assert result.relaxation is None
    # Broken on evidence beats missing evidence: that variant is out either way.
    slow_blind = cand("slow", latency_ms_p95=99.0, coco_map50_95=None)
    assert plan(s, [slow_blind]).verdict is Verdict.INFEASIBLE


def test_infeasible_climbs_the_ladder_in_order() -> None:
    s = spec(
        limits={"latency_ms_p95": 8, "coco_map50_95": 0.35, "peak_rss_mb": 300},
        objective="latency_ms_p50",
        degradations=[
            {"metric": "coco_map50_95", "to": 0.30},
            {"metric": "latency_ms_p95", "to": 20},
        ],
    )
    result = plan(s, ZOO)
    assert result.verdict is Verdict.INFEASIBLE
    relaxation = result.relaxation
    assert relaxation is not None
    assert relaxation.rungs_used == 2
    # Rung 1 alone helps nobody; with rung 2, tiny needs accuracy 0.33 and p95 17.
    assert [c.describe() for c in relaxation.changes] == [
        "allow coco_map50_95 >= 0.33 instead of 0.35",
        "allow latency_ms_p95 <= 17 instead of 8",
    ]
    assert relaxation.enables == ("tiny",)


def test_the_least_preferred_rung_moves_least() -> None:
    a = cand("a", latency_ms_p95=12.0, peak_rss_mb=500.0)
    b = cand("b", latency_ms_p95=18.0, peak_rss_mb=310.0)
    s = spec(
        limits={"latency_ms_p95": 10, "peak_rss_mb": 300},
        objective="latency_ms_p95",
        degradations=[
            {"metric": "peak_rss_mb", "to": 1000},
            {"metric": "latency_ms_p95", "to": 30},
        ],
    )
    relaxation = plan(s, [a, b]).relaxation
    assert relaxation is not None
    # Latency is the last rung: a needs +2 ms there, b +8 ms, so a wins although it
    # needs far more memory on the first rung.
    assert {c.metric: c.relaxed for c in relaxation.changes} == {
        "peak_rss_mb": 500.0,
        "latency_ms_p95": 12.0,
    }


def test_no_relaxation_and_empty_sets() -> None:
    s = spec(
        limits={"latency_ms_p95": 1},
        objective="latency_ms_p50",
        degradations=[{"metric": "latency_ms_p95", "to": 5}],
    )
    result = plan(s, ZOO)
    assert result.verdict is Verdict.INFEASIBLE
    assert result.relaxation is None
    assert "even at its bound" in result.notes[0]
    empty = plan(s, [])
    assert empty.verdict is Verdict.INFEASIBLE
    assert "no measured variants" in empty.notes[0]
    bare = spec(limits={"latency_ms_p95": 1}, objective="latency_ms_p50")
    assert "permits no degradations" in plan(bare, ZOO).notes[0]


def test_unranked_feasible_variants_are_reported() -> None:
    s = spec(limits={"peak_rss_mb": 1000}, objective="throughput_fps")
    result = plan(s, ZOO)
    assert result.verdict is Verdict.FEASIBLE
    assert result.plan is None
    assert "none is ranked" in result.notes[0]


def test_spec_validation() -> None:
    with pytest.raises(ValidationError, match="unknown metric"):
        spec(limits={"latency": 3}, objective="latency_ms_p50")
    with pytest.raises(ValidationError, match="conditions"):
        spec(objective="temperature_c_max")
    with pytest.raises(ValidationError, match="has no limit"):
        spec(objective="latency_ms_p50", degradations=[{"metric": "peak_rss_mb", "to": 5}])
    with pytest.raises(ValidationError, match="must be looser"):
        spec(
            limits={"coco_map50_95": 0.3},
            objective="latency_ms_p50",
            degradations=[{"metric": "coco_map50_95", "to": 0.4}],
        )
    with pytest.raises(ValidationError, match="appears twice"):
        spec(
            limits={"peak_rss_mb": 100},
            objective="latency_ms_p50",
            degradations=[{"metric": "peak_rss_mb", "to": 200}] * 2,
        )
    with pytest.raises(ValidationError, match="must not repeat"):
        spec(objective="latency_ms_p50", pareto=["peak_rss_mb", "peak_rss_mb"])
    assert spec(limits={"peak_rss_mb": 1}, objective="latency_ms_p50").front_metrics() == (
        "latency_ms_p50",
        "peak_rss_mb",
    )
    with pytest.raises(ValidationError, match="two values"):
        QualityEvidence.model_validate(
            {
                "schema_version": 1,
                "entries": [
                    {
                        "artifact": "sha256:" + "1" * 64,
                        "metric": "coco_map50",
                        "value": 0.5,
                        "source": "x",
                    },
                ]
                * 2,
            }
        )


# --- independent oracle -------------------------------------------------------------


def _meets(value: float | None, metric: str, limit: float) -> bool | None:
    if value is None:
        return None
    return value >= limit if metric in HIGHER else value <= limit


def _status(c: Candidate, limits: dict[str, float]) -> str:
    checks = [_meets(c.values.get(m), m, v) for m, v in limits.items()]
    if False in checks:
        return "broken"
    if None in checks:
        return "unknown"
    return "ok"


def oracle(s: PlanSpec, candidates: list[Candidate]) -> dict[str, object]:
    statuses = {c.label: _status(c, dict(s.limits)) for c in candidates}
    if "ok" in statuses.values():
        feasible = [c for c in candidates if statuses[c.label] == "ok"]
        scored = [c.values[s.objective] for c in feasible if s.objective in c.values]
        best = (max if s.objective in HIGHER else min)(scored) if scored else None
        return {"verdict": "feasible", "best": best}
    if "unknown" in statuses.values():
        return {"verdict": "insufficient_evidence"}
    # Every combination of relaxed values: the original, or any candidate's value that
    # is looser than it and within the rung's bound.
    options = []
    for rung in s.degradations:
        original = s.limits[rung.metric]
        values = {original}
        for c in candidates:
            v = c.values.get(rung.metric)
            if v is None:
                continue
            looser = v < original if rung.metric in HIGHER else v > original
            within = v >= rung.to if rung.metric in HIGHER else v <= rung.to
            if looser and within:
                values.add(v)
        options.append(sorted(values))
    best_key = None
    for combo in itertools.product(*options):
        limits = dict(s.limits)
        for rung, value in zip(s.degradations, combo, strict=True):
            limits[rung.metric] = value
        if not any(_status(c, limits) == "ok" for c in candidates):
            continue
        amounts = [abs(v - s.limits[r.metric]) for r, v in zip(s.degradations, combo, strict=True)]
        used = max((i + 1 for i, a in enumerate(amounts) if a > 0), default=0)
        key = (used, *reversed(amounts[:used]))
        if best_key is None or key < best_key:
            best_key = key
    return {"verdict": "infeasible", "relaxation": best_key}


def _random_case(rng: random.Random) -> tuple[PlanSpec, list[Candidate]]:
    grids = {
        "latency_ms_p50": [5.0, 10.0, 15.0, 20.0],
        "latency_ms_p95": [6.0, 12.0, 18.0, 24.0, 30.0],
        "peak_rss_mb": [100.0, 200.0, 300.0, 400.0],
        "throughput_fps": [10.0, 30.0, 60.0],
        "coco_map50_95": [0.2, 0.25, 0.3, 0.35, 0.4],
    }
    candidates = []
    for index in range(rng.randint(0, 7)):
        values: dict[str, float | None] = {}
        for metric, grid in grids.items():
            roll = rng.random()
            values[metric] = None if roll < 0.12 else rng.choice(grid)
        candidates.append(cand(f"v{index}", **values))
    limited = rng.sample(sorted(grids), rng.randint(1, 3))
    limits = {m: rng.choice(grids[m]) for m in limited}
    rungs = []
    for metric in rng.sample(limited, rng.randint(0, len(limited))):
        looser = [
            v
            for v in grids[metric]
            if (v < limits[metric] if metric in HIGHER else v > limits[metric])
        ]
        if looser:
            rungs.append({"metric": metric, "to": rng.choice(looser)})
    objective = rng.choice(sorted(grids))
    return spec(limits=limits, objective=objective, degradations=rungs), candidates


def test_planner_matches_the_oracle_on_random_specs() -> None:
    rng = random.Random(20261217)  # noqa: S311 - seeded test data
    verdicts: dict[str, int] = {}
    for _ in range(600):
        s, candidates = _random_case(rng)
        expected = oracle(s, candidates)
        got = plan(s, candidates)
        assert got.verdict.value == expected["verdict"], (s, candidates)
        verdicts[got.verdict.value] = verdicts.get(got.verdict.value, 0) + 1
        if got.verdict is Verdict.FEASIBLE:
            best = expected["best"]
            assert (got.plan is None) == (best is None)
            if got.plan is not None:
                assert got.plan.values[s.objective] == pytest.approx(best, rel=1e-9)
            for c in got.feasible:  # never a plan that breaks a limit
                assert _status(c, dict(s.limits)) == "ok"
        elif got.verdict is Verdict.INFEASIBLE:
            key = expected["relaxation"]
            if key is None:
                assert got.relaxation is None
            else:
                assert got.relaxation is not None
                used = got.relaxation.rungs_used
                amounts = {c.metric: abs(c.relaxed - c.original) for c in got.relaxation.changes}
                mine = [amounts.get(r.metric, 0.0) for r in s.degradations[:used]]
                assert (used, *reversed(mine)) == pytest.approx(key)
    assert all(verdicts.get(v.value, 0) > 20 for v in Verdict), verdicts


def test_pareto_front_matches_brute_force() -> None:
    rng = random.Random(7)  # noqa: S311 - seeded test data
    metrics = ["latency_ms_p50", "coco_map50_95"]
    for _ in range(200):
        pool = [
            cand(
                f"v{i}",
                latency_ms_p50=rng.choice([1.0, 2.0, 3.0]),
                coco_map50_95=rng.choice([0.1, 0.2, 0.3]),
            )
            for i in range(rng.randint(0, 6))
        ]
        expected = {
            c.label
            for c in pool
            if not any(
                o.values["latency_ms_p50"] <= c.values["latency_ms_p50"]
                and o.values["coco_map50_95"] >= c.values["coco_map50_95"]
                and (o.values["latency_ms_p50"], o.values["coco_map50_95"])
                != (c.values["latency_ms_p50"], c.values["coco_map50_95"])
                for o in pool
            )
        }
        assert {c.label for c in pareto_front(pool, metrics)} == expected


def test_candidates_from_records_and_the_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from edgeforge.db import make_engine, sqlite_url, upgrade  # noqa: PLC0415
    from edgeforge.db.devices import DeviceRegistry  # noqa: PLC0415
    from edgeforge.db.results import ResultStore  # noqa: PLC0415
    from edgeforge.storage.base import StoredArtifact  # noqa: PLC0415
    from tests.benchmark.models import manifest_for, relu_model  # noqa: PLC0415
    from tests.db.test_devices import _fingerprint  # noqa: PLC0415
    from tests.db.test_results import _result  # noqa: PLC0415

    db = tmp_path / "plan.sqlite"
    engine = make_engine(sqlite_url(db))
    upgrade(engine)
    device_id = DeviceRegistry(engine).register(_fingerprint(), name="lab-pi")
    results = ResultStore(engine)
    fast = manifest_for(relu_model(tmp_path / "fast.onnx"))
    slow = manifest_for(relu_model(tmp_path / "slow.onnx", ["N", 3, 16, 16]))
    for manifest, p50 in ((fast, 2.0), (slow, 9.0), (fast, 3.0)):  # fast measured twice
        stored = StoredArtifact(digest=manifest.model.artifact, size_bytes=1, created=True)
        results.add(manifest, _result(manifest, p50), stored, device_id=device_id)
    quality = {fast.model.artifact: {"coco_map50_95": 0.2}}
    candidates = candidates_from_records(
        results.for_device(device_id),
        quality=quality,
        names={fast.model.artifact: "fast"},
        sources={slow.model.artifact: fast.model.artifact},
    )
    by_label = {c.label: c for c in candidates}
    assert set(by_label) == {
        "fast onnxruntime/CPU fp32 t1",
        f"{slow.model.artifact[7:19]} onnxruntime/CPU fp32 t1",
    }
    first = by_label["fast onnxruntime/CPU fp32 t1"]
    assert first.values["latency_ms_p50"] == 3.0  # the latest record wins
    assert first.values["coco_map50_95"] == 0.2
    assert "unavailable" in first.why_missing("peak_accelerator_memory_mb")
    assert first.source == fast.model.artifact  # a file with no record is its own source
    assert by_label[f"{slow.model.artifact[7:19]} onnxruntime/CPU fp32 t1"].source == (
        fast.model.artifact
    )

    spec_file = tmp_path / "spec.yaml"
    spec_file.write_text(
        "schema_version: 1\nlimits:\n  latency_ms_p95: 5\nobjective: latency_ms_p50\n",
        encoding="utf-8",
    )
    assert main(["plan", str(spec_file), "--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "2 variants" in out
    assert "feasible" in out
    assert "plan: " in out
    assert main(["plan", str(spec_file), "--db", str(db), "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["verdict"] == "feasible"
    assert document["rejected"][0]["breaks"] == ["latency_ms_p95"]
    tight = tmp_path / "tight.yaml"
    tight.write_text(
        "schema_version: 1\nlimits:\n  latency_ms_p95: 1\nobjective: latency_ms_p50\n"
        "degradations:\n  - metric: latency_ms_p95\n    to: 4\n",
        encoding="utf-8",
    )
    assert main(["plan", str(tight), "--db", str(db)]) == 1
    assert "allow latency_ms_p95 <= 3 instead of 1" in capsys.readouterr().out
    assert main(["plan", str(tight), "--db", str(db), "--device-id", "nonsense"]) == 1
    assert "error:" in capsys.readouterr().err


# INT8 that measured slower than its own FP32 (ADR 0043) ---------------------------------

SOURCE = "sha256:" + "a" * 64


def variant(
    label: str,
    precision: str,
    *,
    source: str = SOURCE,
    backend: str = "onnxruntime",
    **values: float,
) -> Candidate:
    return dataclasses.replace(
        cand(label, **values), precision=precision, source=source, backend=backend
    )


def test_int8_slower_than_its_fp32_is_set_aside() -> None:
    fp32 = variant("s fp32", "fp32", latency_ms_p50=175.6, peak_rss_mb=300.0)
    int8 = variant("s int8", "int8", latency_ms_p50=277.7, peak_rss_mb=300.0)
    s = spec(limits={"latency_ms_p50": 1000}, objective="peak_rss_mb")
    result = plan(s, [int8, fp32])
    assert result.plan is fp32
    assert [a.candidate for a in result.set_aside] == [int8]
    assert "no faster than s fp32" in result.set_aside[0].reason
    assert int8 not in result.feasible
    assert any("set aside" in n for n in result.notes)
    document = json.loads(json.dumps(result.to_json(s)))
    assert document["set_aside"][0]["variant"] == "s int8"


def test_int8_is_kept_when_it_wins_anything_the_spec_uses() -> None:
    fp32 = variant("s fp32", "fp32", latency_ms_p50=175.6, peak_rss_mb=300.0)
    smaller = variant("s int8", "int8", latency_ms_p50=277.7, peak_rss_mb=120.0)
    by_memory = spec(limits={"peak_rss_mb": 200}, objective="latency_ms_p50")
    result = plan(by_memory, [fp32, smaller])
    assert result.set_aside == ()
    assert result.plan is smaller  # slower, but the only variant under the memory limit
    faster = variant("s int8", "int8", latency_ms_p50=48.2, peak_rss_mb=300.0)
    assert plan(by_memory, [fp32, faster]).set_aside == ()


def test_int8_is_compared_only_with_its_own_fp32() -> None:
    other_backend = variant("s fp32 ov", "fp32", backend="openvino", latency_ms_p50=100.0)
    other_model = variant("t fp32", "fp32", source="sha256:" + "b" * 64, latency_ms_p50=100.0)
    unknown = variant("s int8 ?", "int8", source="", latency_ms_p50=277.7)
    int8 = variant("s int8", "int8", latency_ms_p50=277.7)
    s = spec(limits={"latency_ms_p50": 1000}, objective="latency_ms_p50")
    assert plan(s, [other_backend, other_model, unknown, int8]).set_aside == ()
    no_latency = variant("s fp32", "fp32", peak_rss_mb=1.0)
    assert plan(s, [no_latency, int8]).set_aside == ()  # FP32 latency not measured


def test_candidates_carry_their_source() -> None:
    assert NANO.source == ""
    assert NANO.to_json()["source"] is None
