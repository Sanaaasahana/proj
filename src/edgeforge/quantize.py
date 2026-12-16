"""Post-training quantization of an FP32 ONNX model to FP16 or INT8 (ADR 0034).

* FP16: ONNX Runtime's float16 converter. Inputs and outputs stay float32
  (``keep_io_types``), so callers feed the same tensors as to the FP32 model.
* INT8: ONNX Runtime static quantization to the QDQ format (QuantizeLinear and
  DequantizeLinear pairs around float operators): symmetric int8 activations and
  weights (S8S8, zero points 0, as TensorRT requires), MinMax calibration over a
  calibration set (ADR 0033), per-channel weight scales by default. ``reduce_range``
  keeps weights in 7 bits for x86 CPUs without VNNI, whose int8 kernels can saturate.
  The model is first pre-processed (ONNX shape inference and graph optimisation) as
  ONNX Runtime recommends.

Both run in a runner child under time and memory limits (ADR 0015), so a large model
cannot take the machine down; the parent then inspects the result in another child
(ADR 0030), checks it is what was asked for, and writes a :class:`QuantizationRecord`
next to it. :func:`compare_accuracy` scores the FP32 and the reduced model on the same
frozen split, each in its own limited child.

Only float FP32 models without external data are accepted: a model already reduced
would be quantized twice, and models over 2 GiB need external-data output, which is
not supported yet.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any, Final

import numpy as np

from edgeforge import __version__
from edgeforge.backends.base import Numerics, TensorInfo
from edgeforge.calibration import CalibrationError, batches, load_calibration_set
from edgeforge.contracts.benchmark import Precision
from edgeforge.contracts.io import dump_document
from edgeforge.contracts.quantization import AccuracyComparison, QuantizationRecord
from edgeforge.contracts.research import hash_file
from edgeforge.contracts.zoo import ImageInput, ModelEntry
from edgeforge.modelio.inspect import DEFAULT_LIMITS as INSPECT_LIMITS
from edgeforge.modelio.inspect import InspectionError, OnnxSummary, inspect_model
from edgeforge.runner import Limits, RunOutcome, RunStatus, TaskSpec, run_task

TARGET: Final = "edgeforge.quantize:quantize_task"
EVALUATE_TARGET: Final = "edgeforge.quantize:evaluate_task"
DEFAULT_LIMITS: Final = Limits(timeout_s=1800, memory_bytes=4 * 1024**3)
"""Quantizing a detection model takes well under this on a laptop; more means trouble."""
DEFAULT_EVAL_LIMITS: Final = Limits(timeout_s=3600, memory_bytes=4 * 1024**3)
RECORD_SUFFIX: Final = ".quantization.yaml"
SUPPORTED: Final = frozenset({Precision.FP16, Precision.INT8})
PER_CHANNEL_OPSET: Final = 13
"""Per-axis QuantizeLinear/DequantizeLinear (the ``axis`` attribute) needs opset 13."""

Runner = Callable[[TaskSpec, Limits], RunOutcome]


class QuantizationError(RuntimeError):
    """The model cannot be quantized as asked, or quantizing it failed."""


def record_path(model_path: Path) -> Path:
    """Where the record of a quantized model is written: ``<model stem>.quantization.yaml``."""
    return model_path.with_name(model_path.stem + RECORD_SUFFIX)


def _describe(outcome: RunOutcome, what: str) -> str:
    if outcome.status is RunStatus.TIMED_OUT:
        return f"{what} took longer than its time limit"
    if outcome.status is RunStatus.MEMORY_EXCEEDED:
        return f"{what} needed more memory than its limit (raise --memory-mb if the machine has it)"
    if outcome.error is not None:
        return f"{what} failed: {outcome.error.message}"
    tail = (outcome.stderr_tail or "").strip().splitlines()
    return f"{what} {outcome.status.value}" + (f": {tail[-1]}" if tail else "")


def _inspect(path: Path, what: str) -> OnnxSummary:
    try:
        return inspect_model(path, INSPECT_LIMITS)
    except InspectionError as exc:
        msg = f"{what}: {exc}"
        raise QuantizationError(msg) from exc


def _check_calibration_fits(
    summary: OnnxSummary, tensor: str, sample_shape: tuple[int, ...]
) -> None:
    """The calibration data feeds the model's only input, one sample per batch of 1."""
    if len(summary.inputs) != 1:
        names = [t.name for t in summary.inputs]
        msg = f"INT8 calibration feeds one image input; the model has inputs {names}"
        raise QuantizationError(msg)
    (model_input,) = summary.inputs
    if model_input.name != tensor:
        msg = f"the calibration set feeds {tensor!r}, the model's input is {model_input.name!r}"
        raise QuantizationError(msg)
    if model_input.dtype != "float32":
        msg = f"the model's input is {model_input.dtype}; calibration data is float32"
        raise QuantizationError(msg)
    wanted = (1, *sample_shape)
    shape = model_input.shape
    fits = len(shape) == len(wanted) and all(
        not isinstance(d, int) or d == w for d, w in zip(shape, wanted, strict=True)
    )
    if not fits:
        msg = f"the model's input is {list(shape)}, calibration samples are {list(wanted)}"
        raise QuantizationError(msg)


def _same_io(source: OnnxSummary, output: OnnxSummary) -> None:
    def signature(tensors: tuple[TensorInfo, ...]) -> list[tuple[str, str, tuple[Any, ...]]]:
        return [(t.name, t.dtype, tuple(t.shape)) for t in tensors]

    for kind, before, after in (
        ("inputs", source.inputs, output.inputs),
        ("outputs", source.outputs, output.outputs),
    ):
        if signature(before) != signature(after):
            msg = f"quantization changed the {kind}: {signature(before)} -> {signature(after)}"
            raise QuantizationError(msg)


def quantize_model(
    source: Path,
    out: Path,
    precision: Precision,
    *,
    calibration_dir: Path | None = None,
    image_input: ImageInput | None = None,
    per_channel: bool = True,
    reduce_range: bool = False,
    limits: Limits = DEFAULT_LIMITS,
    runner: Runner = run_task,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> QuantizationRecord:
    """Write ``out`` (an ONNX file) and its record; return the record.

    INT8 needs ``calibration_dir`` and the ``image_input`` the model expects, which must
    be the preprocessing the calibration set was made with.
    """
    if precision not in SUPPORTED:
        msg = f"cannot quantize to {precision.value} (supported: fp16, int8)"
        raise QuantizationError(msg)
    try:
        metadata.version("onnxruntime")
    except metadata.PackageNotFoundError as exc:
        msg = "quantization needs ONNX Runtime: install edgeforge[onnxruntime]"
        raise QuantizationError(msg) from exc
    if out.suffix.lower() != ".onnx":
        msg = f"the output must be an .onnx file, not {out.name}"
        raise QuantizationError(msg)
    record_file = record_path(out)
    for existing in (out, record_file):
        if existing.exists():
            msg = f"{existing} already exists; EdgeForge does not overwrite models"
            raise QuantizationError(msg)
    summary = _source_summary(source)
    payload: dict[str, Any] = {
        "precision": precision.value,
        "per_channel": per_channel,
        "reduce_range": reduce_range,
    }
    settings = None
    if precision is Precision.INT8:
        settings = _int8_settings(summary, calibration_dir, image_input, payload)

    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.part")
    payload["source"] = str(source.resolve())
    payload["out"] = str(partial.resolve())
    try:
        outcome = runner(TaskSpec(TARGET, payload), limits)
        if outcome.status is not RunStatus.SUCCEEDED or not isinstance(outcome.result, dict):
            raise QuantizationError(_describe(outcome, f"quantizing to {precision.value}"))
        _check_output(summary, partial, precision)
        partial.replace(out)
    finally:
        partial.unlink(missing_ok=True)

    record = QuantizationRecord.model_validate(
        {
            "schema_version": 1,
            "precision": precision.value,
            "method": (
                "onnxruntime-static-qdq" if precision is Precision.INT8 else "onnxruntime-float16"
            ),
            "source_sha256": hash_file(source),
            "output_sha256": hash_file(out),
            "int8": settings,
            "tool": str(outcome.result["tool"]),
            "edgeforge_version": __version__,
            "created_at": clock(),
        }
    )
    write_record(record, record_file)
    return record


def _source_summary(source: Path) -> OnnxSummary:
    summary = _inspect(source, "the source model failed inspection")
    if summary.numerics != Numerics():
        found = summary.numerics.quantization or summary.numerics.weights.value
        msg = f"the source must be an FP32 model; this one is already {found}"
        raise QuantizationError(msg)
    if summary.external_files:
        msg = "models with external data (over 2 GiB) cannot be quantized yet"
        raise QuantizationError(msg)
    return summary


def _int8_settings(
    summary: OnnxSummary,
    calibration_dir: Path | None,
    image_input: ImageInput | None,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Check the calibration set fits the model; add it to ``payload``; the record's settings."""
    if calibration_dir is None or image_input is None:
        msg = "INT8 needs a calibration set and the model's preprocessing (its I/O contract)"
        raise QuantizationError(msg)
    try:
        manifest, data = load_calibration_set(calibration_dir, image_input)
    except CalibrationError as exc:
        raise QuantizationError(str(exc)) from exc
    del data  # only the manifest is needed here; the child maps the data itself
    _check_calibration_fits(summary, manifest.tensor, manifest.shape[1:])
    payload["calibration_dir"] = str(calibration_dir.resolve())
    payload["image_input"] = image_input.model_dump(mode="json")
    return {
        "calibration_id": manifest.calibration_id,
        "calibration_samples": manifest.shape[0],
        "per_channel": payload["per_channel"],
        "reduce_range": payload["reduce_range"],
        "activation_type": "int8",
        "weight_type": "int8",
        "symmetric": True,
        "calibrate_method": "minmax",
    }


def _check_output(source: OnnxSummary, path: Path, precision: Precision) -> None:
    produced = _inspect(path, "the quantized model failed inspection")
    expected = Numerics("qdq") if precision is Precision.INT8 else Numerics(None, Precision.FP16)
    if precision is Precision.INT8 and produced.numerics.quantization is None:
        msg = "ONNX Runtime quantized nothing: the model has no operators it quantizes"
        raise QuantizationError(msg)
    if produced.numerics != expected:
        msg = f"quantizing produced {produced.numerics}, expected {expected}"
        raise QuantizationError(msg)
    _same_io(source, produced)


def write_record(record: QuantizationRecord, path: Path) -> None:
    """Write ``record`` as YAML, atomically."""
    partial = path.with_name(f".{path.name}.part")
    partial.write_text(dump_document(record, "yaml"), encoding="utf-8")
    partial.replace(path)


# ------------------------------------------------------------------ child process side


def quantize_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner target: quantize one model; errors propagate to the runner."""
    import onnxruntime as ort  # noqa: PLC0415 - optional extra, child only

    source = Path(payload["source"])
    out = Path(payload["out"])
    if Precision(payload["precision"]) is Precision.FP16:
        feed = _to_fp16(source, out)
    else:
        feed = _to_int8(
            source,
            out,
            Path(payload["calibration_dir"]),
            ImageInput.model_validate(payload["image_input"]),
            per_channel=bool(payload["per_channel"]),
            reduce_range=bool(payload["reduce_range"]),
        )
    _smoke_test(out, feed)
    return {"tool": f"onnxruntime {ort.__version__}"}


def _to_fp16(source: Path, out: Path) -> dict[str, np.ndarray[Any, Any]] | None:
    convert_to_fp16(source, out)
    return None


def convert_to_fp16(source: Path, out: Path, metadata_props: dict[str, str] | None = None) -> None:
    """Write ``source`` with FP16 weights and arithmetic, float32 inputs and outputs.

    In this process: for trusted files (the quantize child, or an adapter's compile).
    """
    import onnx  # noqa: PLC0415
    from onnxruntime.transformers.float16 import convert_float_to_float16  # noqa: PLC0415

    model = _without_initializer_inputs(onnx.load(str(source)))
    half = convert_float_to_float16(model, keep_io_types=True)
    for key, value in (metadata_props or {}).items():
        onnx.helper.set_model_props(
            half, {**{p.key: p.value for p in half.metadata_props}, key: value}
        )
    onnx.save(half, str(out))


def _to_int8(
    source: Path,
    out: Path,
    calibration_dir: Path,
    image_input: ImageInput,
    *,
    per_channel: bool,
    reduce_range: bool,
) -> dict[str, np.ndarray[Any, Any]]:
    from onnxruntime.quantization import (  # noqa: PLC0415
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process  # noqa: PLC0415

    manifest, data = load_calibration_set(calibration_dir, image_input)
    name = manifest.tensor

    class Reader(CalibrationDataReader):  # type: ignore[misc]
        """One sample at a time from the memory-mapped set, so memory stays flat."""

        def __init__(self) -> None:
            self._batches: Iterator[np.ndarray[Any, Any]] = batches(data, 1)

        def get_next(self) -> dict[str, np.ndarray[Any, Any]] | None:
            batch = next(self._batches, None)
            return None if batch is None else {name: batch}

    sample = {name: np.ascontiguousarray(data[:1])}
    with tempfile.TemporaryDirectory(prefix="edgeforge-quantize-") as tmp:
        start = Path(tmp) / "start.onnx"
        _prepare_source(source, start, sample, per_channel=per_channel)
        prepared = Path(tmp) / "prepared.onnx"
        # Symbolic shape inference needs sympy and only matters for dynamic shapes.
        quant_pre_process(str(start), str(prepared), skip_symbolic_shape=True)
        # Not CalibMaxIntermediateOutputs: in ONNX Runtime 1.32 it discards the
        # collected ranges instead of merging them. MinMax keeps two numbers per
        # tensor per sample, which is small.
        quantize_static(
            str(prepared),
            str(out),
            Reader(),
            quant_format=QuantFormat.QDQ,
            per_channel=per_channel,
            reduce_range=reduce_range,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            # Zero points of 0 everywhere: what TensorRT requires, and ONNX Runtime's
            # recommended S8S8 QDQ setting.
            extra_options={"ActivationSymmetric": True, "WeightSymmetric": True},
        )
    _drop_unused_opsets(out)
    return sample


def _drop_unused_opsets(path: Path) -> None:
    """Remove operator set imports no node uses.

    ONNX Runtime's pre-processing declares every domain it knows (``com.microsoft.nchwc``,
    ``org.pytorch.aten`` and others) whether used or not, and model inspection refuses
    domains that would need custom operator libraries (ADR 0030).
    """
    import onnx  # noqa: PLC0415

    from edgeforge.modelio.inspect import all_graphs  # noqa: PLC0415

    model = onnx.load(str(path))
    used = {"" if n.domain == "ai.onnx" else n.domain for g in all_graphs(model) for n in g.node}
    used |= {n.domain for f in model.functions for n in f.node} | {
        f.domain for f in model.functions
    }
    kept = [
        o for o in model.opset_import if (o.domain if o.domain != "ai.onnx" else "") in used | {""}
    ]
    if len(kept) != len(model.opset_import):
        del model.opset_import[:]
        model.opset_import.extend(kept)
        onnx.save(model, str(path))


def _without_initializer_inputs(model: Any) -> Any:  # noqa: ANN401 - onnx ModelProto
    """Drop graph inputs that are initializers (old exporters list every weight there).

    Nobody feeds them (inspection never counts them as inputs), and ONNX Runtime's
    quantizer treats them as runtime inputs: on NanoDet-Plus that made it produce a
    graph that fails to run.
    """
    initializers = {t.name for t in model.graph.initializer}
    kept = [v for v in model.graph.input if v.name not in initializers]
    if len(kept) != len(model.graph.input):
        del model.graph.input[:]
        model.graph.input.extend(kept)
    return model


def _prepare_source(
    source: Path, out: Path, sample: dict[str, np.ndarray[Any, Any]], *, per_channel: bool
) -> None:
    """Write the model quantization starts from, and check it computes what the source does.

    Initializer inputs are dropped, and the opset is raised to 13 where per-channel
    scales need it (the ``axis`` attribute of QuantizeLinear/DequantizeLinear).
    """
    import onnx  # noqa: PLC0415
    from onnx import version_converter  # noqa: PLC0415

    model = _without_initializer_inputs(onnx.load(str(source)))
    versions = [o.version for o in model.opset_import if o.domain in {"", "ai.onnx"}]
    if per_channel and (versions[0] if versions else 1) < PER_CHANNEL_OPSET:
        model = version_converter.convert_version(model, PER_CHANNEL_OPSET)
    onnx.checker.check_model(model)
    onnx.save(model, str(out))
    before = _run(source, sample)
    after = _run(out, sample)
    for (name, old), new in zip(before.items(), after.values(), strict=True):
        if old.shape != new.shape or not np.allclose(old, new, rtol=1e-4, atol=1e-4):
            msg = f"preparing the model for quantization changed output {name}"
            raise ValueError(msg)


def _run(path: Path, feed: dict[str, np.ndarray[Any, Any]]) -> dict[str, np.ndarray[Any, Any]]:
    import onnxruntime as ort  # noqa: PLC0415

    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    names = [o.name for o in session.get_outputs()]
    return {n: np.asarray(v) for n, v in zip(names, session.run(names, feed), strict=True)}


def _smoke_test(model_path: Path, feed: dict[str, np.ndarray[Any, Any]] | None) -> None:
    """The output loads in ONNX Runtime and gives finite outputs on one input."""
    import onnxruntime as ort  # noqa: PLC0415

    if feed is None:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        rng = np.random.default_rng(0)
        feed = {
            i.name: rng.random(
                [d if isinstance(d, int) and d > 0 else 1 for d in i.shape], dtype=np.float32
            )
            for i in session.get_inputs()
        }
    for name, array in _run(model_path, feed).items():
        if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
            msg = f"the quantized model gives non-finite values in {name}"
            raise ValueError(msg)


# ------------------------------------------------------------------- accuracy


def compare_accuracy(
    record: QuantizationRecord,
    entry: ModelEntry,
    labels: tuple[str, ...],
    *,
    fp32_path: Path,
    reduced_path: Path,
    annotations: Path,
    images_dir: Path,
    split_registry: Path | None = None,
    split: str | None = None,
    limit: int | None = None,
    threads: int = 0,
    limits: Limits = DEFAULT_EVAL_LIMITS,
    runner: Runner = run_task,
) -> QuantizationRecord:
    """``record`` with the COCO box AP of both models on the same images added.

    ``entry`` is the registry model the record's source is; its decoder and labels
    score both files.
    """
    if (split is None) != (split_registry is None):
        msg = "split and split_registry go together"
        raise QuantizationError(msg)
    if limit is not None and limit < 1:
        msg = "limit must be at least 1"
        raise QuantizationError(msg)
    if record.source_sha256 != entry.sha256:
        msg = f"the record's source is not the registry model {entry.id} ({entry.sha256})"
        raise QuantizationError(msg)
    for path, expected, what in (
        (fp32_path, record.source_sha256, "FP32 model"),
        (reduced_path, record.output_sha256, "reduced model"),
    ):
        actual = hash_file(path)
        if actual != expected:
            msg = f"the {what} {path} has hash {actual}, the record names {expected}"
            raise QuantizationError(msg)

    def score(path: Path, what: str) -> dict[str, Any]:
        payload = {
            "entry": entry.model_dump(mode="json"),
            "labels": list(labels),
            "model_path": str(path.resolve()),
            "annotations": str(annotations.resolve()),
            "images": str(images_dir.resolve()),
            "split_registry": str(split_registry.resolve()) if split_registry is not None else None,
            "split": split,
            "limit": limit,
            "threads": threads,
        }
        outcome = runner(TaskSpec(EVALUATE_TARGET, payload), limits)
        if outcome.status is not RunStatus.SUCCEEDED or not isinstance(outcome.result, dict):
            raise QuantizationError(_describe(outcome, f"evaluating the {what}"))
        return outcome.result

    before = score(fp32_path, "FP32 model")
    after = score(reduced_path, f"{record.precision} model")
    if (before["images"], before["annotations_sha256"]) != (
        after["images"],
        after["annotations_sha256"],
    ):
        msg = "the two evaluations did not use the same images"
        raise QuantizationError(msg)
    if before["ap"] is None or after["ap"] is None:
        msg = "AP is undefined on these images (no ground truth boxes)"
        raise QuantizationError(msg)
    fp32 = float(before["ap"])
    reduced = float(after["ap"])
    comparison = AccuracyComparison(
        metric="coco_box_ap",
        model_id=entry.id,
        split=split,
        annotations_sha256=str(before["annotations_sha256"]),
        images=int(before["images"]),
        limited=limit is not None,
        fp32=fp32,
        reduced=reduced,
        delta=reduced - fp32,
    )
    return QuantizationRecord.model_validate(
        {**record.model_dump(mode="json"), "accuracy": comparison.model_dump(mode="json")}
    )


def evaluate_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner target: COCO box AP of one model file with a registry entry's decoder."""
    from edgeforge.contracts.io import load_file  # noqa: PLC0415
    from edgeforge.contracts.research import SplitRegistry, SplitRole  # noqa: PLC0415
    from edgeforge.eval.coco_data import load_annotations  # noqa: PLC0415
    from edgeforge.eval.coco_run import evaluate_model  # noqa: PLC0415

    entry = ModelEntry.model_validate(payload["entry"])
    samples = None
    if payload["split"] is not None:
        dataset_name, _, role = str(payload["split"]).partition("/")
        splits = load_file(SplitRegistry, Path(payload["split_registry"]))
        dataset = splits.dataset(dataset_name)
        chosen = dataset.split(SplitRole(role)) if dataset is not None else None
        if chosen is None:
            msg = f"no split {payload['split']} in {payload['split_registry']}"
            raise ValueError(msg)
        samples = frozenset(chosen.samples)
    annotations = load_annotations(Path(payload["annotations"]))
    threads = int(payload["threads"])
    result = evaluate_model(
        entry,
        tuple(str(label) for label in payload["labels"]),
        Path(payload["model_path"]),
        annotations,
        Path(payload["images"]),
        samples=samples,
        split_name=payload["split"],
        limit=payload["limit"],
        # Half the cores by default, so the machine stays usable during a long run.
        threads=threads if threads > 0 else max(1, (os.cpu_count() or 2) // 2),
    )
    return {
        "ap": result.stats.ap,
        "images": result.images,
        "annotations_sha256": annotations.sha256,
        "onnxruntime": metadata.version("onnxruntime"),
    }


__all__ = [
    "DEFAULT_EVAL_LIMITS",
    "DEFAULT_LIMITS",
    "QuantizationError",
    "compare_accuracy",
    "quantize_model",
    "record_path",
    "write_record",
]
