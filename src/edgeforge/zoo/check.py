"""Check that a model file really has the I/O contract its registry entry declares.

The registry validates itself (the declared output shape must match the decoder), but
only opening the file proves the declaration is about this file. ONNX Runtime reads
the graph's inputs and outputs; weights that an old exporter also listed as graph
inputs are initializers, which ONNX Runtime does not report as inputs, so they are not
mistaken for extra inputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Final

from edgeforge.contracts.passport import TensorSpec
from edgeforge.contracts.zoo import ModelEntry

ORT_TYPES: Final[dict[str, str]] = {
    "tensor(float)": "float32",
    "tensor(float16)": "float16",
    "tensor(bfloat16)": "bfloat16",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
    "tensor(int8)": "int8",
    "tensor(uint8)": "uint8",
    "tensor(bool)": "bool",
}

Declared = tuple[str, str, Sequence[int | str | None]]
"""(name, ONNX Runtime type string, shape) as ONNX Runtime reports a tensor."""


class IoContractError(ValueError):
    """The file's inputs or outputs differ from the registry entry."""


def compare_tensors(
    kind: str, declared: Sequence[TensorSpec], found: Sequence[Declared]
) -> list[str]:
    """Differences between declared tensors and what the file has; empty if none."""
    problems = []
    by_name = {name: (dtype, list(shape)) for name, dtype, shape in found}
    expected_names = [t.name for t in declared]
    extra = sorted(set(by_name) - set(expected_names))
    if extra:
        problems.append(f"{kind}s not in the registry: {', '.join(extra)}")
    for spec in declared:
        if spec.name not in by_name:
            problems.append(f"{kind} {spec.name} is missing from the file")
            continue
        dtype, shape = by_name[spec.name]
        actual_dtype = ORT_TYPES.get(dtype, dtype)
        if actual_dtype != spec.dtype.value:
            problems.append(f"{kind} {spec.name} is {actual_dtype}, registry says {spec.dtype}")
        if shape != list(spec.shape):
            problems.append(
                f"{kind} {spec.name} has shape {shape}, registry says {list(spec.shape)}"
            )
    return problems


def check_io_contract(entry: ModelEntry, model_path: Path) -> None:
    """Raise :class:`IoContractError` listing every mismatch between file and entry.

    Needs the ``onnxruntime`` extra.
    """
    try:
        import onnxruntime as ort  # noqa: PLC0415 - optional extra
    except ImportError as exc:
        msg = "checking a model needs ONNX Runtime: install edgeforge[onnxruntime]"
        raise IoContractError(msg) from exc
    options = ort.SessionOptions()
    options.log_severity_level = 3  # old exports warn about initializers listed as inputs
    try:
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
    except Exception as exc:  # ONNX Runtime raises its own exception types
        msg = f"{entry.id}: ONNX Runtime cannot load {model_path}: {exc}"
        raise IoContractError(msg) from exc
    inputs = [(i.name, i.type, list(i.shape)) for i in session.get_inputs()]
    outputs = [(o.name, o.type, list(o.shape)) for o in session.get_outputs()]
    problems = compare_tensors("input", entry.inputs, inputs) + compare_tensors(
        "output", entry.outputs, outputs
    )
    if problems:
        msg = f"{entry.id}: the file does not match its registry entry: " + "; ".join(problems)
        raise IoContractError(msg)
