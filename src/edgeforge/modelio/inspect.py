"""Sandboxed inspection of an untrusted ONNX file (ADR 0030).

Before any runtime opens a user's model, EdgeForge reads its structure in a child
process under the job runner's time and memory limits (ADR 0015), so a hostile or
broken file can at worst fail its own inspection. The child parses the protobuf with
``onnx`` without loading external weights, and checks:

* every tensor stored as external data (initializers, sparse initializers, constants in
  node attributes, subgraphs, functions, training graphs) names a file inside the
  model's folder: relative, no ``..``, no absolute or drive path, no symbolic link out,
  a regular file, with offset and length inside it and the byte count its type and
  shape need;
* the operator domains are ones the runtimes know (custom operator libraries are not
  loaded);
* the graph's real inputs (graph inputs that are not initializers) and outputs.

Nothing in the file is executed, and ONNX Runtime or OpenVINO only see it afterwards.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from edgeforge.backends.base import Numerics, TensorInfo, quantization_format, weight_precision
from edgeforge.paths import UnsafePathError, resolve_inside
from edgeforge.runner import Limits, RunStatus, TaskSpec, run_task

TARGET: Final = "edgeforge.modelio.inspect:inspect_task"
DEFAULT_LIMITS: Final = Limits(timeout_s=120, memory_bytes=3 * 1024**3)
MAX_MODEL_BYTES: Final = 2 * 1024**3
"""Protobuf's own limit for one message; bigger models must use external data."""
STANDARD_DOMAINS: Final = frozenset({"", "ai.onnx", "ai.onnx.ml"})
PACKED_4BIT: Final = frozenset({"INT4", "UINT4", "FLOAT4E2M1"})
"""Element types stored two to a byte."""
RUNTIME_DOMAINS: Final = frozenset({"com.microsoft"})
"""Contrib operators ONNX Runtime ships; other backends may not have them."""


class InspectionError(ValueError):
    """The model failed inspection, or could not be inspected within the limits."""


@dataclass(frozen=True, slots=True)
class ExternalFile:
    """One file holding external tensor data, and how much of it the model uses."""

    location: str
    size_bytes: int
    tensors: int


@dataclass(frozen=True, slots=True)
class OnnxSummary:
    """What inspection found."""

    ir_version: int
    opsets: dict[str, int]
    producer: str
    inputs: tuple[TensorInfo, ...]
    outputs: tuple[TensorInfo, ...]
    external_files: tuple[ExternalFile, ...]
    nonstandard_domains: tuple[str, ...]
    """Domains outside the ONNX standard that the runtime supplies (``com.microsoft``)."""
    operators: dict[str, int]
    """Node count per operator, keyed ``op_type`` (standard domain) or ``domain::op_type``,
    across the main graph, subgraphs and functions."""

    weight_elements: dict[str, int]
    """Stored tensor elements (initializers and constants) per NumPy type name."""

    @property
    def numerics(self) -> Numerics:
        """How the model stores its numbers: quantization format and weight type (ADR 0034)."""
        return Numerics(quantization_format(self.operators), weight_precision(self.weight_elements))

    def to_json(self) -> dict[str, Any]:
        """Plain JSON-ready dict."""
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> OnnxSummary:
        """The inverse of :meth:`to_json`."""

        def tensors(items: list[dict[str, Any]]) -> tuple[TensorInfo, ...]:
            return tuple(
                TensorInfo(item["name"], item["dtype"], tuple(item["shape"])) for item in items
            )

        return cls(
            ir_version=int(data["ir_version"]),
            opsets={str(k): int(v) for k, v in data["opsets"].items()},
            producer=str(data["producer"]),
            inputs=tensors(data["inputs"]),
            outputs=tensors(data["outputs"]),
            external_files=tuple(ExternalFile(**item) for item in data["external_files"]),
            nonstandard_domains=tuple(data["nonstandard_domains"]),
            operators={str(k): int(v) for k, v in data["operators"].items()},
            weight_elements={str(k): int(v) for k, v in data["weight_elements"].items()},
        )


def inspect_model(model_path: Path, limits: Limits = DEFAULT_LIMITS) -> OnnxSummary:
    """Inspect ``model_path`` in a child process; :class:`InspectionError` if it fails."""
    outcome = run_task(TaskSpec(TARGET, {"model_path": str(model_path)}), limits)
    if outcome.status is RunStatus.SUCCEEDED and isinstance(outcome.result, dict):
        return OnnxSummary.from_json(outcome.result)
    if outcome.status is RunStatus.TIMED_OUT:
        msg = f"inspecting {model_path.name} took longer than {limits.timeout_s:g} s"
    elif outcome.status is RunStatus.MEMORY_EXCEEDED:
        msg = f"inspecting {model_path.name} needed more than {limits.memory_bytes // 2**20} MiB"
    elif outcome.error is not None and outcome.error.type == "InspectionError":
        msg = outcome.error.message
    else:
        detail = outcome.error.message if outcome.error is not None else "no result"
        msg = f"inspecting {model_path.name} failed ({outcome.status.value}): {detail}"
    raise InspectionError(msg)


def inspect_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner target: inspect one model file and return its summary as JSON data."""
    return inspect_in_process(Path(payload["model_path"])).to_json()


def inspect_in_process(model_path: Path) -> OnnxSummary:
    """The inspection itself. Use :func:`inspect_model` on untrusted files."""
    import onnx  # noqa: PLC0415 - heavy import, only in the inspection process

    if not model_path.is_file():
        msg = f"model file {model_path} does not exist"
        raise InspectionError(msg)
    size = model_path.stat().st_size
    if size > MAX_MODEL_BYTES:
        msg = f"{model_path.name} is {size} bytes; models over 2 GiB must use external data"
        raise InspectionError(msg)
    try:
        model = onnx.load(str(model_path), load_external_data=False)
    except Exception as exc:  # protobuf raises its own DecodeError types
        msg = f"{model_path.name} is not a readable ONNX model: {exc}"
        raise InspectionError(msg) from exc
    if not model.HasField("graph"):
        msg = f"{model_path.name} has no graph"
        raise InspectionError(msg)

    folder = model_path.parent
    usage: dict[str, list[int]] = {}
    for tensor in _all_tensors(model):
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            location, end = _check_external(tensor, folder)
            usage.setdefault(location, []).append(end)
    domains = _domains(model)
    unknown = sorted(domains - STANDARD_DOMAINS - RUNTIME_DOMAINS)
    if unknown:
        msg = (
            f"{model_path.name} uses operators from {', '.join(unknown)}, which need custom "
            "operator libraries; EdgeForge does not load those"
        )
        raise InspectionError(msg)

    initializers = {t.name for t in model.graph.initializer} | {
        t.values.name for t in model.graph.sparse_initializer
    }
    return OnnxSummary(
        ir_version=int(model.ir_version),
        opsets={o.domain or "ai.onnx": int(o.version) for o in model.opset_import},
        producer=f"{model.producer_name} {model.producer_version}".strip(),
        inputs=tuple(_info(v) for v in model.graph.input if v.name not in initializers),
        outputs=tuple(_info(v) for v in model.graph.output),
        external_files=tuple(
            ExternalFile(name, max(ends), len(ends)) for name, ends in sorted(usage.items())
        ),
        nonstandard_domains=tuple(sorted(domains & RUNTIME_DOMAINS)),
        operators=_operators(model),
        weight_elements=_weight_elements(model),
    )


def _graphs(graph: Any) -> Iterator[Any]:  # noqa: ANN401 - onnx protobuf messages
    """``graph`` and every subgraph inside it (If, Loop, Scan bodies), depth first."""
    yield graph
    for node in graph.node:
        yield from _node_subgraphs(node)


def _node_subgraphs(node: Any) -> Iterator[Any]:  # noqa: ANN401
    for attribute in node.attribute:
        if attribute.HasField("g"):
            yield from _graphs(attribute.g)
        for sub in attribute.graphs:
            yield from _graphs(sub)


def all_graphs(model: Any) -> Iterator[Any]:  # noqa: ANN401
    """The main graph, training graphs, and every subgraph inside them."""
    yield from _graphs(model.graph)
    for info in model.training_info:
        yield from _graphs(info.initialization)
        yield from _graphs(info.algorithm)


def _node_tensors(node: Any) -> Iterator[Any]:  # noqa: ANN401
    for attribute in node.attribute:
        if attribute.HasField("t"):
            yield attribute.t
        yield from attribute.tensors
        if attribute.HasField("sparse_tensor"):
            yield attribute.sparse_tensor.values
            yield attribute.sparse_tensor.indices
        for sparse in attribute.sparse_tensors:
            yield sparse.values
            yield sparse.indices


def _all_tensors(model: Any) -> Iterator[Any]:  # noqa: ANN401
    """Every TensorProto the model holds, wherever it is."""
    for graph in all_graphs(model):
        yield from graph.initializer
        for sparse in graph.sparse_initializer:
            yield sparse.values
            yield sparse.indices
        for node in graph.node:
            yield from _node_tensors(node)
    for function in model.functions:
        for node in function.node:
            yield from _node_tensors(node)
            for sub in _node_subgraphs(node):
                for inner in _graphs(sub):
                    yield from inner.initializer
                    for inner_node in inner.node:
                        yield from _node_tensors(inner_node)


def _domains(model: Any) -> set[str]:  # noqa: ANN401
    found = {o.domain for o in model.opset_import}
    local = {f.domain for f in model.functions}
    for graph in all_graphs(model):
        found.update(n.domain for n in graph.node)
    for function in model.functions:
        found.update(n.domain for n in function.node)
    return {"" if d == "ai.onnx" else d for d in found} - local


def _operators(model: Any) -> dict[str, int]:  # noqa: ANN401
    local = {(f.domain, f.name) for f in model.functions}
    counts: dict[str, int] = {}
    nodes = [n for g in all_graphs(model) for n in g.node]
    nodes += [n for f in model.functions for n in f.node]
    for node in nodes:
        if (node.domain, node.op_type) in local:
            continue  # a model-local function; its body's nodes are counted instead
        domain = "" if node.domain in {"", "ai.onnx"} else node.domain
        key = node.op_type if not domain else f"{domain}::{node.op_type}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


_TYPE_NAMES: Final = {
    "FLOAT": "float32",
    "FLOAT16": "float16",
    "BFLOAT16": "bfloat16",
    "DOUBLE": "float64",
}


def _weight_elements(model: Any) -> dict[str, int]:  # noqa: ANN401
    import onnx  # noqa: PLC0415

    counts: dict[str, int] = {}
    for tensor in _all_tensors(model):
        raw = onnx.TensorProto.DataType.Name(tensor.data_type)
        name = _TYPE_NAMES.get(raw, raw.lower())
        counts[name] = counts.get(name, 0) + math.prod(int(d) for d in tensor.dims)
    return dict(sorted(counts.items()))


def _check_external(tensor: Any, folder: Path) -> tuple[str, int]:  # noqa: ANN401
    """The data file's location and the end of this tensor's bytes in it."""
    import onnx  # noqa: PLC0415

    entries: dict[str, str] = {}
    for entry in tensor.external_data:
        if entry.key in entries:
            msg = f"tensor {tensor.name!r} repeats external data key {entry.key!r}"
            raise InspectionError(msg)
        entries[entry.key] = entry.value
    location = entries.get("location")
    if location is None:
        msg = f"tensor {tensor.name!r} is external but names no location"
        raise InspectionError(msg)
    try:
        path = resolve_inside(folder, location)
    except UnsafePathError as exc:
        msg = f"tensor {tensor.name!r}: external data {exc}"
        raise InspectionError(msg) from exc
    if not path.is_file():
        msg = f"tensor {tensor.name!r}: external data file {location!r} is missing"
        raise InspectionError(msg)
    file_size = path.stat().st_size
    offset = _non_negative(entries.get("offset", "0"), "offset", tensor.name)
    length = (
        _non_negative(entries["length"], "length", tensor.name)
        if "length" in entries
        else file_size - offset
    )
    if offset > file_size or offset + length > file_size:
        msg = (
            f"tensor {tensor.name!r}: bytes {offset}..{offset + length} are past the end of "
            f"{location!r} ({file_size} bytes)"
        )
        raise InspectionError(msg)
    if tensor.data_type == onnx.TensorProto.STRING:
        msg = f"tensor {tensor.name!r}: string tensors cannot be stored externally"
        raise InspectionError(msg)
    count = math.prod(int(d) for d in tensor.dims)
    if onnx.TensorProto.DataType.Name(tensor.data_type) in PACKED_4BIT:
        needed = (count + 1) // 2
    else:
        try:
            itemsize = onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type).itemsize
        except (KeyError, ValueError, TypeError) as exc:
            msg = f"tensor {tensor.name!r} has unknown element type {tensor.data_type}"
            raise InspectionError(msg) from exc
        needed = count * itemsize
    if length != needed:
        msg = f"tensor {tensor.name!r} needs {needed} bytes but its external data has {length}"
        raise InspectionError(msg)
    return location, offset + length


def _non_negative(value: str, key: str, tensor: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 0:
        msg = f"tensor {tensor!r}: external data {key} {value!r} is not a non-negative integer"
        raise InspectionError(msg)
    return number


def _info(value: Any) -> TensorInfo:  # noqa: ANN401
    import onnx  # noqa: PLC0415

    kind = value.type.WhichOneof("value")
    if kind != "tensor_type":
        msg = f"{value.name!r} is a {kind}, only tensors are supported"
        raise InspectionError(msg)
    tensor_type = value.type.tensor_type
    try:
        dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor_type.elem_type).name
    except KeyError:
        dtype = onnx.TensorProto.DataType.Name(tensor_type.elem_type).lower()
    if not tensor_type.HasField("shape"):
        msg = f"{value.name!r} has no declared rank"
        raise InspectionError(msg)
    dims: list[int | str | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value") and dim.dim_value > 0:
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param") and dim.dim_param:
            dims.append(str(dim.dim_param))
        else:
            dims.append(None)
    return TensorInfo(value.name, dtype, tuple(dims))
