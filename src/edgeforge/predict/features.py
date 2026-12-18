"""Model features from the ONNX graph, as protocol P2-H1 defines them (ADR 0040).

* ``parameters``: elements of every initializer (weights and constants).
* ``flops``: 2 x the multiply-accumulates of Conv, ConvTranspose, Gemm and MatMul
  nodes, from shapes ONNX infers at the model's fixed input sizes.
* ``op_counts``: how many nodes of each operator type.
* ``input_elements``: elements of every graph input that is not an initializer.

The graph is read in a runner child process (ADR 0030): a model file is input from the
user, and parsing it must not be able to take the parent down.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import onnx

from edgeforge.runner import Limits, TaskSpec, run_task

FEATURES_TARGET: Final = "edgeforge.predict.features:features_task"
DEFAULT_LIMITS: Final = Limits(timeout_s=120.0, memory_bytes=2 * 1024**3)
COMPUTE_OPS: Final = frozenset({"Conv", "ConvTranspose", "Gemm", "MatMul"})


class FeatureError(RuntimeError):
    """The model's features cannot be computed."""


@dataclass(frozen=True)
class ModelFeatures:
    """What the predictor knows about a model."""

    parameters: int
    flops: int
    input_elements: int
    op_counts: Mapping[str, int] = field(default_factory=dict)

    def to_json(self) -> dict[str, object]:
        """A JSON-ready view."""
        return {
            "parameters": self.parameters,
            "flops": self.flops,
            "input_elements": self.input_elements,
            "op_counts": dict(sorted(self.op_counts.items())),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ModelFeatures:
        """Read back :meth:`to_json`, checking every field."""
        counts = data.get("op_counts")
        numbers = [data.get(k) for k in ("parameters", "flops", "input_elements")]
        if not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in numbers):
            msg = f"invalid model features: {dict(data)}"
            raise FeatureError(msg)
        if not isinstance(counts, Mapping) or not all(
            isinstance(k, str) and isinstance(v, int) and v >= 0 for k, v in counts.items()
        ):
            msg = f"invalid operator counts: {counts}"
            raise FeatureError(msg)
        parameters, flops, inputs = (int(n) for n in numbers)  # type: ignore[arg-type]
        return cls(parameters, flops, inputs, dict(counts))


def _dims(value_info: onnx.ValueInfoProto) -> tuple[int, ...] | None:
    tensor = value_info.type.tensor_type
    if not tensor.HasField("shape"):
        return None
    dims = []
    for dim in tensor.shape.dim:
        if not dim.HasField("dim_value") or dim.dim_value <= 0:
            return None
        dims.append(int(dim.dim_value))
    return tuple(dims)


def _int_attribute(node: onnx.NodeProto, name: str, default: int) -> int:
    for attribute in node.attribute:
        if attribute.name == name:
            return int(onnx.helper.get_attribute_value(attribute))
    return default


def node_macs(node: onnx.NodeProto, shapes: Mapping[str, tuple[int, ...]]) -> int:
    """Multiply-accumulates of one compute node; :class:`FeatureError` if shapes are unknown."""

    def shape(name: str) -> tuple[int, ...]:
        found = shapes.get(name)
        if found is None:
            msg = f"{node.op_type} node {node.name or '?'}: shape of {name!r} is unknown"
            raise FeatureError(msg)
        return found

    if node.op_type == "Conv":
        weight = shape(node.input[1])  # (C_out, C_in / group, k...)
        output = shape(node.output[0])
        return math.prod(output) * math.prod(weight[1:])
    if node.op_type == "ConvTranspose":
        weight = shape(node.input[1])  # (C_in, C_out / group, k...)
        source = shape(node.input[0])
        return math.prod(source) * math.prod(weight[1:])
    if node.op_type == "Gemm":
        a = shape(node.input[0])
        output = shape(node.output[0])
        k = a[0] if _int_attribute(node, "transA", 0) else a[1]
        return math.prod(output) * k
    if node.op_type == "MatMul":
        a = shape(node.input[0])
        output = shape(node.output[0])
        return math.prod(output) * a[-1]
    return 0


def graph_features(model: onnx.ModelProto) -> ModelFeatures:
    """Features of a loaded ONNX model whose inputs all have fixed sizes."""
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    graph = inferred.graph
    initializers = {i.name: i for i in graph.initializer}
    shapes: dict[str, tuple[int, ...]] = {
        name: tuple(int(d) for d in tensor.dims) for name, tensor in initializers.items()
    }
    for value in (*graph.input, *graph.value_info, *graph.output):
        dims = _dims(value)
        if dims is not None:
            shapes.setdefault(value.name, dims)
    inputs = [v for v in graph.input if v.name not in initializers]
    input_elements = 0
    for value in inputs:
        dims = _dims(value)
        if dims is None:
            msg = f"input {value.name!r} has no fixed shape"
            raise FeatureError(msg)
        input_elements += math.prod(dims)
    macs = sum(node_macs(n, shapes) for n in graph.node if n.op_type in COMPUTE_OPS)
    subgraphs = [n.op_type for n in graph.node if n.op_type in {"If", "Loop", "Scan"}]
    if subgraphs:
        msg = f"control flow ({', '.join(sorted(set(subgraphs)))}) is not supported"
        raise FeatureError(msg)
    parameters = sum(math.prod(t.dims) for t in initializers.values())
    counts = Counter(n.op_type for n in graph.node)
    return ModelFeatures(int(parameters), int(2 * macs), int(input_elements), dict(counts))


def features_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner task: the features of ``payload['path']``."""
    model = onnx.load(payload["path"])
    return graph_features(model).to_json()


def model_features(path: Path, limits: Limits = DEFAULT_LIMITS) -> ModelFeatures:
    """The features of the ONNX file at ``path``, computed in a child process."""
    outcome = run_task(TaskSpec(FEATURES_TARGET, {"path": str(path.resolve())}), limits)
    if not outcome.ok:
        error = outcome.error
        detail = f"{error.type}: {error.message}" if error is not None else outcome.status.value
        msg = f"{path.name}: {detail}"
        raise FeatureError(msg)
    if not isinstance(outcome.result, dict):
        msg = f"{path.name}: the feature task returned {type(outcome.result).__name__}"
        raise FeatureError(msg)
    return ModelFeatures.from_json(outcome.result)


def op_vocabulary(features: Sequence[ModelFeatures], *, minimum: int = 1) -> tuple[str, ...]:
    """Operator types present in at least ``minimum`` of ``features``, sorted."""
    seen: Counter[str] = Counter()
    for item in features:
        seen.update(op for op, count in item.op_counts.items() if count > 0)
    return tuple(sorted(op for op, n in seen.items() if n >= minimum))
