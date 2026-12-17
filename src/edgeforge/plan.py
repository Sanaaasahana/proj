"""ForgePlan v0: exhaustive planning over measured variants (ADR 0037).

The candidates are the variants profiled on one device (model file x backend x device x
precision x threads), each with its measured metrics and, where given, the model file's
accuracy. With a :class:`~edgeforge.contracts.plan.PlanSpec` the planner returns one of
three verdicts (hypothesis H5):

* **feasible**: at least one variant meets every hard limit on evidence. The plan is the
  best of them on the objective, and the Pareto front of the feasible variants is listed.
* **insufficient evidence**: none is proven feasible, but at least one breaks no limit
  and lacks a measurement a limit needs. Those variants and their missing measurements
  are listed; no relaxation is proposed, because none may be needed.
* **infeasible**: every variant breaks at least one limit on evidence. The planner then
  climbs the degradation ladder and proposes the minimal relaxation (below), or says that
  no permitted relaxation helps.

A value missing from a result, or recorded as ``not_measured``, is no evidence: it never
meets and never breaks a limit. A value exactly equal to a limit meets it.

Minimal relaxation. Rungs are used in order: rung ``k`` is used only when relaxing rungs
``1..k-1`` to their bounds makes nothing feasible. Among variants made feasible by rungs
``1..k`` within their bounds, each needs every rung's limit moved to exactly its own
value (or not at all). The relaxation chosen moves the last rung used the least, then the
one before it the least, and so on back to the first: the least preferred concession is
the smallest. Ties go to the variant whose label sorts first.

Everything is enumerated, so answers are exact; the candidate sets here are small
(hundreds of variants per device).
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from edgeforge.contracts.benchmark import (
    BenchmarkManifest,
    BenchmarkResult,
    MetricValue,
    NotMeasured,
)
from edgeforge.contracts.plan import Degradation, PlanSpec, QualityMetricName, higher_is_better


class Verdict(enum.StrEnum):
    """The planner's answer (H5)."""

    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class LimitCheck(enum.StrEnum):
    """One limit against one variant."""

    MET = "met"
    BROKEN = "broken"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Candidate:
    """One measured variant and what is known about it."""

    label: str
    manifest_hash: str
    model_artifact: str
    backend: str
    device: str
    precision: str
    threads: int | None
    values: Mapping[str, float]
    """Measured values by metric name; only real measurements."""
    missing: Mapping[str, str] = field(default_factory=dict)
    """Why a metric has no value, for metrics recorded as not measured."""

    def value(self, metric: str) -> float | None:
        """The measured value, or None when there is no evidence."""
        return self.values.get(metric)

    def why_missing(self, metric: str) -> str:
        """Why ``metric`` has no value."""
        if metric in self.missing:
            return self.missing[metric]
        if metric in {m.value for m in QualityMetricName}:
            return "no accuracy evidence for this model file"
        return "not measured for this variant"

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "label": self.label,
            "manifest_hash": self.manifest_hash,
            "model_artifact": self.model_artifact,
            "backend": self.backend,
            "device": self.device,
            "precision": self.precision,
            "threads": self.threads,
            "values": dict(sorted(self.values.items())),
        }


def candidates_from_records(
    records: Iterable[tuple[BenchmarkManifest, BenchmarkResult]],
    *,
    quality: Mapping[str, Mapping[str, float]] | None = None,
    names: Mapping[str, str] | None = None,
) -> list[Candidate]:
    """One candidate per measured condition set, from stored records (oldest first).

    The latest record of a condition set wins. ``quality`` maps a model file's hash to
    its accuracy metrics; ``names`` maps a model file's hash to a readable name.
    """
    latest: dict[str, tuple[BenchmarkManifest, BenchmarkResult]] = {}
    for manifest, result in records:
        latest[manifest.conditions_hash()] = (manifest, result)
    out = []
    for conditions, (manifest, result) in latest.items():
        artifact = manifest.model.artifact
        values: dict[str, float] = {}
        missing: dict[str, str] = {}
        for metric, outcome in result.metrics.items():
            if isinstance(outcome, MetricValue):
                values[metric.value] = outcome.value
            elif isinstance(outcome, NotMeasured):
                detail = f": {outcome.detail}" if outcome.detail else ""
                missing[metric.value] = f"not measured ({outcome.not_measured}){detail}"
        values.update((quality or {}).get(artifact, {}))
        name = (names or {}).get(artifact, artifact[7:19])
        runtime = manifest.runtime
        threads = f" t{runtime.threads}" if runtime.threads is not None else ""
        label = (
            f"{name} {runtime.backend}/{runtime.device} {manifest.model.precision.value}{threads}"
        )
        out.append(
            Candidate(
                label=label,
                manifest_hash=conditions,
                model_artifact=artifact,
                backend=runtime.backend,
                device=runtime.device,
                precision=manifest.model.precision.value,
                threads=runtime.threads,
                values=values,
                missing=missing,
            )
        )
    labels = [c.label for c in out]
    if len(set(labels)) != len(labels):  # same variant measured under other conditions
        out = [dataclasses.replace(c, label=f"{c.label} [{c.manifest_hash[7:15]}]") for c in out]
    return sorted(out, key=lambda c: c.label)


def check_limit(candidate: Candidate, metric: str, limit: float) -> LimitCheck:
    """Whether ``candidate`` meets ``limit`` on ``metric``, on evidence."""
    value = candidate.value(metric)
    if value is None:
        return LimitCheck.UNKNOWN
    ok = value >= limit if higher_is_better(metric) else value <= limit
    return LimitCheck.MET if ok else LimitCheck.BROKEN


@dataclass(frozen=True)
class Assessment:
    """A candidate against every limit."""

    candidate: Candidate
    broken: tuple[str, ...]
    unknown: tuple[str, ...]

    @property
    def feasible(self) -> bool:
        """Every limit met on evidence."""
        return not self.broken and not self.unknown

    @property
    def undecided(self) -> bool:
        """No limit broken, but some limit lacks evidence."""
        return not self.broken and bool(self.unknown)


def assess(candidate: Candidate, limits: Mapping[str, float]) -> Assessment:
    """Check every limit."""
    broken, unknown = [], []
    for metric, limit in limits.items():
        result = check_limit(candidate, metric, limit)
        if result is LimitCheck.BROKEN:
            broken.append(metric)
        elif result is LimitCheck.UNKNOWN:
            unknown.append(metric)
    return Assessment(candidate, tuple(broken), tuple(unknown))


@dataclass(frozen=True)
class LimitChange:
    """One limit moved by a relaxation."""

    metric: str
    original: float
    relaxed: float

    def describe(self) -> str:
        """In the spec's own terms."""
        sign = ">=" if higher_is_better(self.metric) else "<="
        return f"allow {self.metric} {sign} {self.relaxed:g} instead of {self.original:g}"


@dataclass(frozen=True)
class Relaxation:
    """The minimal relaxation of an infeasible spec."""

    changes: tuple[LimitChange, ...]
    rungs_used: int
    enables: tuple[str, ...]
    """Labels of the variants feasible under the relaxed limits."""


@dataclass(frozen=True)
class PlanResult:
    """Everything the planner decided, and why."""

    verdict: Verdict
    plan: Candidate | None
    feasible: tuple[Candidate, ...]
    pareto_front: tuple[Candidate, ...]
    undecided: tuple[Assessment, ...]
    rejected: tuple[Assessment, ...]
    relaxation: Relaxation | None
    notes: tuple[str, ...] = ()

    def to_json(self, spec: PlanSpec) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "verdict": self.verdict.value,
            "objective": spec.objective,
            "plan": None if self.plan is None else self.plan.to_json(),
            "feasible": [c.label for c in self.feasible],
            "pareto_front": {
                "metrics": list(spec.front_metrics()),
                "variants": [c.label for c in self.pareto_front],
            },
            "insufficient_evidence": [
                {
                    "variant": a.candidate.label,
                    "missing": {m: a.candidate.why_missing(m) for m in a.unknown},
                }
                for a in self.undecided
            ],
            "rejected": [
                {"variant": a.candidate.label, "breaks": list(a.broken)} for a in self.rejected
            ],
            "relaxation": None
            if self.relaxation is None
            else {
                "changes": [
                    {
                        "metric": c.metric,
                        "original": c.original,
                        "relaxed": c.relaxed,
                        "text": c.describe(),
                    }
                    for c in self.relaxation.changes
                ],
                "rungs_used": self.relaxation.rungs_used,
                "enables": list(self.relaxation.enables),
            },
            "notes": list(self.notes),
        }


def _sort_key(metric: str, value: float) -> float:
    return -value if higher_is_better(metric) else value


def rank(candidates: Iterable[Candidate], objective: str) -> list[Candidate]:
    """Candidates with an objective value, best first; ties by label."""
    scored = [c for c in candidates if c.value(objective) is not None]
    return sorted(scored, key=lambda c: (_sort_key(objective, c.values[objective]), c.label))


def dominates(a: Candidate, b: Candidate, metrics: Sequence[str]) -> bool:
    """``a`` is at least as good as ``b`` on every metric and better on one."""
    better = False
    for metric in metrics:
        x, y = _sort_key(metric, a.values[metric]), _sort_key(metric, b.values[metric])
        if x > y:
            return False
        if x < y:
            better = True
    return better


def pareto_front(candidates: Iterable[Candidate], metrics: Sequence[str]) -> list[Candidate]:
    """Candidates no other candidate dominates, among those with every metric measured."""
    pool = [c for c in candidates if all(c.value(m) is not None for m in metrics)]
    front = [c for c in pool if not any(dominates(o, c, metrics) for o in pool if o is not c)]
    return sorted(front, key=lambda c: c.label)


def _needed(metric: str, original: float, value: float) -> float:
    """The limit a variant with ``value`` needs: the original if it already meets it."""
    if higher_is_better(metric):
        return min(original, value)
    return max(original, value)


def _relaxation_cost(
    spec: PlanSpec, rungs: Sequence[Degradation], candidate: Candidate
) -> tuple[tuple[float, ...], str]:
    """How far each rung must move for ``candidate``, last rung first; then its label."""
    amounts = []
    for rung in reversed(rungs):
        original = spec.limits[rung.metric]
        needed = _needed(rung.metric, original, candidate.values[rung.metric])
        amounts.append(abs(needed - original))
    return tuple(amounts), candidate.label


def minimal_relaxation(spec: PlanSpec, candidates: Sequence[Candidate]) -> Relaxation | None:
    """The minimal relaxation under the ladder semantics (module docstring), or None."""
    for used in range(1, len(spec.degradations) + 1):
        rungs = spec.degradations[:used]
        bounds = dict(spec.limits)
        for rung in rungs:
            bounds[rung.metric] = rung.to
        enabled = [c for c in candidates if assess(c, bounds).feasible]
        if not enabled:
            continue

        best = min(enabled, key=lambda c: _relaxation_cost(spec, rungs, c))
        changes = []
        relaxed_limits = dict(spec.limits)
        for rung in rungs:
            original = spec.limits[rung.metric]
            needed = _needed(rung.metric, original, best.values[rung.metric])
            if needed != original:
                changes.append(LimitChange(rung.metric, original, needed))
                relaxed_limits[rung.metric] = needed
        enables = tuple(c.label for c in candidates if assess(c, relaxed_limits).feasible)
        return Relaxation(tuple(changes), used, enables)
    return None


def plan(spec: PlanSpec, candidates: Sequence[Candidate]) -> PlanResult:
    """Decide the verdict, the plan, the Pareto front and (if infeasible) the relaxation."""
    ordered = sorted(candidates, key=lambda c: c.label)
    assessments = [assess(c, spec.limits) for c in ordered]
    feasible = [a.candidate for a in assessments if a.feasible]
    undecided = tuple(a for a in assessments if a.undecided)
    rejected = tuple(a for a in assessments if a.broken)
    notes: list[str] = []
    if feasible:
        ranked = rank(feasible, spec.objective)
        if not ranked:
            notes.append(f"no feasible variant has {spec.objective} measured; none is ranked")
        elif len(ranked) < len(feasible):
            notes.append(
                f"{len(feasible) - len(ranked)} feasible variant(s) lack {spec.objective} "
                "and are not ranked"
            )
        metrics = spec.front_metrics()
        front = pareto_front(feasible, metrics)
        outside = [c for c in feasible if any(c.value(m) is None for m in metrics)]
        if outside:
            notes.append(
                f"{len(outside)} feasible variant(s) lack a Pareto metric and are not on the front"
            )
        return PlanResult(
            verdict=Verdict.FEASIBLE,
            plan=ranked[0] if ranked else None,
            feasible=tuple(feasible),
            pareto_front=tuple(front),
            undecided=undecided,
            rejected=rejected,
            relaxation=None,
            notes=tuple(notes),
        )
    if undecided:
        return PlanResult(
            verdict=Verdict.INSUFFICIENT_EVIDENCE,
            plan=None,
            feasible=(),
            pareto_front=(),
            undecided=undecided,
            rejected=rejected,
            relaxation=None,
            notes=("measure the missing metrics before relaxing anything",),
        )
    relaxation = minimal_relaxation(spec, ordered)
    if not ordered:
        notes.append("there are no measured variants for this device")
    elif relaxation is None:
        if spec.degradations:
            notes.append("no permitted degradation, even at its bound, makes a variant feasible")
        else:
            notes.append("the spec permits no degradations")
    return PlanResult(
        verdict=Verdict.INFEASIBLE,
        plan=None,
        feasible=(),
        pareto_front=(),
        undecided=(),
        rejected=rejected,
        relaxation=relaxation,
        notes=tuple(notes),
    )
