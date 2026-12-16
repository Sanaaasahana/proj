"""Check a custom ONNX model against its I/O contract (ADR 0030).

Stages, in order; a stage that fails stops the ones after it, because their results
would only repeat the same fault in a more confusing form:

1. **inspection**: the sandboxed structural check (:mod:`edgeforge.modelio.inspect`);
2. **inputs** and **outputs**: names, element types and shapes in the file match the
   contract (a dimension the file leaves symbolic accepts the contract's fixed size);
3. **golden samples**: each sample image runs through EdgeForge's own pipeline under the
   contract (preprocessing, the backend, the decoder, NMS) and must reproduce the
   detections the contract expects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from edgeforge.backends import Backend, BackendError, get_backend
from edgeforge.backends.base import TensorInfo
from edgeforge.contracts.model_io import GoldenSample, ModelIOContract
from edgeforge.contracts.passport import TensorSpec
from edgeforge.contracts.research import hash_file
from edgeforge.modelio.inspect import (
    DEFAULT_LIMITS,
    InspectionError,
    OnnxSummary,
    inspect_model,
)
from edgeforge.paths import UnsafePathError, resolve_inside
from edgeforge.runner import Limits


class Status(StrEnum):
    """Outcome of one stage."""

    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class Finding:
    """One stage's outcome."""

    stage: str
    status: Status
    detail: str


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Every stage, in order."""

    findings: tuple[Finding, ...]
    summary: OnnxSummary | None

    @property
    def passed(self) -> bool:
        """True when no stage failed and none was skipped."""
        return all(f.status is Status.PASSED for f in self.findings)

    def lines(self) -> list[str]:
        """One human-readable line per stage."""
        return [f"{f.status.value.upper():8} {f.stage}: {f.detail}" for f in self.findings]

    def to_json(self) -> dict[str, Any]:
        """Plain JSON-ready dict."""
        return {
            "passed": self.passed,
            "findings": [asdict(f) for f in self.findings],
            "summary": None if self.summary is None else self.summary.to_json(),
        }


@dataclass(frozen=True, slots=True)
class _Detection:
    label: str
    box: tuple[float, float, float, float]
    score: float


def compare_io(kind: str, declared: Sequence[TensorSpec], found: Sequence[TensorInfo]) -> list[str]:
    """Differences between the contract's tensors and the file's; empty if they agree."""
    problems = []
    by_name = {t.name: t for t in found}
    extra = sorted(set(by_name) - {t.name for t in declared})
    if extra:
        problems.append(f"{kind}s in the file but not the contract: {', '.join(extra)}")
    for spec in declared:
        actual = by_name.get(spec.name)
        if actual is None:
            problems.append(f"{kind} {spec.name} is not in the file")
            continue
        if actual.dtype != spec.dtype.value:
            problems.append(f"{kind} {spec.name} is {actual.dtype}, contract says {spec.dtype}")
        if len(actual.shape) != len(spec.shape):
            problems.append(
                f"{kind} {spec.name} has rank {len(actual.shape)}, contract says {len(spec.shape)}"
            )
            continue
        for axis, (want, have) in enumerate(zip(spec.shape, actual.shape, strict=True)):
            if isinstance(have, int) and isinstance(want, int) and have != want:
                problems.append(f"{kind} {spec.name} axis {axis} is {have}, contract says {want}")
            elif isinstance(have, int) and isinstance(want, str):
                problems.append(
                    f"{kind} {spec.name} axis {axis} is fixed at {have} in the file, "
                    f"contract says dynamic ({want})"
                )
    return problems


def validate_custom_model(
    contract: ModelIOContract,
    model_path: Path,
    samples_dir: Path,
    *,
    backend: Backend | None = None,
    device: str = "CPU",
    limits: Limits = DEFAULT_LIMITS,
) -> ValidationReport:
    """Run every stage and report each one; never raises for a faulty model."""
    findings: list[Finding] = []
    try:
        summary = inspect_model(model_path, limits)
    except InspectionError as exc:
        findings.append(Finding("inspection", Status.FAILED, str(exc)))
        return ValidationReport(tuple(_skip_rest(findings, contract)), None)
    notes = [f"ONNX IR {summary.ir_version}, opsets {summary.opsets}"]
    if summary.external_files:
        notes.append(f"{len(summary.external_files)} external data file(s) inside the folder")
    if summary.nonstandard_domains:
        notes.append(
            f"uses {', '.join(summary.nonstandard_domains)} operators: "
            "ONNX Runtime only, other backends may refuse it"
        )
    findings.append(Finding("inspection", Status.PASSED, "; ".join(notes)))

    io_ok = True
    for kind, declared, found in (
        ("input", contract.inputs, summary.inputs),
        ("output", contract.outputs, summary.outputs),
    ):
        problems = compare_io(kind, declared, found)
        io_ok = io_ok and not problems
        findings.append(
            Finding(
                f"{kind}s",
                Status.FAILED if problems else Status.PASSED,
                "; ".join(problems) or f"{len(declared)} {kind}(s) match the contract",
            )
        )
    if not io_ok:
        return ValidationReport(tuple(_skip_rest(findings, contract)), summary)

    try:
        runner = backend or get_backend("onnxruntime")
    except BackendError as exc:
        findings.append(Finding("golden samples", Status.FAILED, str(exc)))
        return ValidationReport(tuple(findings), summary)
    findings.extend(
        _golden(
            contract,
            sample,
            model_path=model_path,
            samples_dir=samples_dir,
            backend=runner,
            device=device,
        )
        for sample in contract.golden_samples
    )
    return ValidationReport(tuple(findings), summary)


def _skip_rest(findings: list[Finding], contract: ModelIOContract) -> list[Finding]:
    done = {f.stage for f in findings}
    stages = ["inputs", "outputs"] + [f"golden {s.image}" for s in contract.golden_samples]
    reason = "an earlier stage failed"
    return findings + [Finding(s, Status.SKIPPED, reason) for s in stages if s not in done]


def _golden(
    contract: ModelIOContract,
    sample: GoldenSample,
    *,
    model_path: Path,
    samples_dir: Path,
    backend: Backend,
    device: str,
) -> Finding:
    stage = f"golden {sample.image}"
    try:
        detections = _detect(
            contract,
            sample,
            model_path=model_path,
            samples_dir=samples_dir,
            backend=backend,
            device=device,
        )
    except (UnsafePathError, ValueError, OSError, RuntimeError) as exc:
        # BackendError is a RuntimeError; OpenCV's absence is a RuntimeError too.
        return Finding(stage, Status.FAILED, str(exc))
    problems = match_detections(sample, detections)
    if problems:
        return Finding(stage, Status.FAILED, "; ".join(problems))
    return Finding(
        stage,
        Status.PASSED,
        f"{len(sample.expected)} expected detection(s) reproduced above {sample.min_score:g}",
    )


def _detect(
    contract: ModelIOContract,
    sample: GoldenSample,
    *,
    model_path: Path,
    samples_dir: Path,
    backend: Backend,
    device: str,
) -> list[_Detection]:
    from edgeforge.detect import PostprocessConfig, decode, postprocess, prepare  # noqa: PLC0415
    from edgeforge.detect.preprocess import _cv2  # noqa: PLC0415

    path = resolve_inside(samples_dir, sample.image)
    if not path.is_file():
        msg = f"image {sample.image} is not in {samples_dir}"
        raise ValueError(msg)
    digest = hash_file(path)
    if digest != sample.sha256:
        msg = f"image {sample.image} has hash {digest}, the contract names {sample.sha256}"
        raise ValueError(msg)
    cv2 = _cv2()
    pixels = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        msg = f"{sample.image} is not a readable image"
        raise ValueError(msg)
    tensor, transform = prepare(np.asarray(pixels, dtype=np.uint8), contract.image_input)
    output = contract.detection_output
    raw = backend.infer(model_path, device, {contract.image_input.tensor: tensor})
    if output.tensor not in raw:
        msg = f"the backend returned no output named {output.tensor}"
        raise ValueError(msg)
    pre = contract.image_input.preprocessing
    boxes, scores = decode(
        np.asarray(raw[output.tensor], dtype=np.float32),
        output.decoder,
        pre.resize_width,
        pre.resize_height,
        len(output.labels),
    )
    floor = max(0.0, sample.min_score - sample.score_tolerance)
    kept = postprocess(
        boxes,
        scores,
        PostprocessConfig(score_threshold=floor, iou_threshold=output.nms_iou_threshold),
    )
    xyxy = transform.to_original(kept.xyxy)
    return [
        _Detection(
            output.labels[int(c)], (float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(s)
        )
        for b, s, c in zip(xyxy, kept.scores, kept.classes, strict=True)
    ]


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_detections(sample: GoldenSample, found: Sequence[_Detection]) -> list[str]:
    """Problems matching ``found`` to the sample's expected detections; empty if none.

    Greedy one-to-one matching, highest expected score first, each taking the unused
    detection of its label with the highest IoU among those within tolerance.
    """
    problems: list[str] = []
    used: set[int] = set()
    for want in sorted(sample.expected, key=lambda d: -d.score):
        best, best_iou = None, -1.0
        for index, have in enumerate(found):
            if index in used or have.label != want.label:
                continue
            iou = _iou(want.box, have.box)
            close = abs(have.score - want.score) <= sample.score_tolerance
            if iou >= sample.min_iou and close and iou > best_iou:
                best, best_iou = index, iou
        if best is None:
            problems.append(
                f"expected {_describe(want)} was not reproduced ({_nearest(want, found)})"
            )
        else:
            used.add(best)
    ceiling = sample.min_score + sample.score_tolerance
    for index, have in enumerate(found):
        if index not in used and have.score >= ceiling:
            problems.append(f"unexpected {_describe(have)}")
    return problems


def _describe(d: Any) -> str:  # noqa: ANN401 - ExpectedDetection or _Detection
    box = ", ".join(f"{v:.1f}" for v in d.box)
    return f"{d.label} {d.score:.3f} at [{box}]"


def _nearest(want: Any, found: Sequence[_Detection]) -> str:  # noqa: ANN401
    same = [d for d in found if d.label == want.label]
    if not same:
        return f"no {want.label} detected"
    near = max(same, key=lambda d: _iou(want.box, d.box))
    return f"nearest {want.label}: score {near.score:.3f}, IoU {_iou(want.box, near.box):.3f}"
