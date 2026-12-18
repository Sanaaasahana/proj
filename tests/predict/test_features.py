"""Model features from the ONNX graph (edgeforge.predict.features, ADR 0040)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from edgeforge.predict.features import (
    FeatureError,
    ModelFeatures,
    graph_features,
    model_features,
    op_vocabulary,
)


def _weights(name: str, shape: tuple[int, ...]) -> onnx.TensorProto:
    return numpy_helper.from_array(np.zeros(shape, dtype=np.float32), name)


def _model(batch: int | str = 1) -> onnx.ModelProto:
    """Conv(3->8, 3x3, pad 1, groups 1) on 1x3x16x16, then flatten, Gemm 2048->10,
    then MatMul with a 10x4 matrix, then ConvTranspose-free tail."""
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [batch, 3, 16, 16])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    nodes = [
        helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1], kernel_shape=[3, 3]),
        helper.make_node("Relu", ["c"], ["r"]),
        helper.make_node("Flatten", ["r"], ["f"]),
        helper.make_node("Gemm", ["f", "g", "gb"], ["h"], transB=1),
        helper.make_node("MatMul", ["h", "m"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny",
        [x],
        [y],
        initializer=[
            _weights("w", (8, 3, 3, 3)),
            _weights("g", (10, 8 * 16 * 16)),
            _weights("gb", (10,)),
            _weights("m", (10, 4)),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def test_flops_parameters_and_operators() -> None:
    features = graph_features(_model())
    conv = (1 * 8 * 16 * 16) * (3 * 3 * 3)
    gemm = 1 * 10 * 2048
    matmul = 1 * 4 * 10
    assert features.flops == 2 * (conv + gemm + matmul)
    assert features.parameters == 8 * 27 + 10 * 2048 + 10 + 40
    assert features.input_elements == 3 * 16 * 16
    assert features.op_counts == {"Conv": 1, "Relu": 1, "Flatten": 1, "Gemm": 1, "MatMul": 1}


def test_grouped_and_transposed_convolutions() -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    nodes = [
        helper.make_node("Conv", ["x", "dw"], ["d"], group=4, kernel_shape=[3, 3], pads=[1] * 4),
        helper.make_node("ConvTranspose", ["d", "up"], ["y"], kernel_shape=[2, 2], strides=[2, 2]),
    ]
    graph = helper.make_graph(
        nodes,
        "g",
        [x],
        [y],
        initializer=[_weights("dw", (4, 1, 3, 3)), _weights("up", (4, 2, 2, 2))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    features = graph_features(model)
    depthwise = (4 * 8 * 8) * (1 * 3 * 3)
    transposed = (4 * 8 * 8) * (2 * 2 * 2)
    assert features.flops == 2 * (depthwise + transposed)


def test_dynamic_inputs_are_refused() -> None:
    with pytest.raises(FeatureError, match="no fixed shape"):
        graph_features(_model(batch="N"))


def test_features_round_trip_and_validation() -> None:
    features = graph_features(_model())
    assert ModelFeatures.from_json(features.to_json()) == features
    with pytest.raises(FeatureError, match="invalid model features"):
        ModelFeatures.from_json({**features.to_json(), "flops": -1})
    with pytest.raises(FeatureError, match="invalid model features"):
        ModelFeatures.from_json({**features.to_json(), "parameters": True})
    with pytest.raises(FeatureError, match="invalid operator counts"):
        ModelFeatures.from_json({**features.to_json(), "op_counts": {"Conv": "1"}})


def test_features_are_computed_in_a_child(tmp_path: Path) -> None:
    path = tmp_path / "tiny.onnx"
    onnx.save(_model(), path)
    assert model_features(path) == graph_features(_model())
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    with pytest.raises(FeatureError, match=r"broken\.onnx"):
        model_features(broken)


def test_operator_vocabulary() -> None:
    a = ModelFeatures(1, 1, 1, {"Conv": 2, "Relu": 0})
    b = ModelFeatures(1, 1, 1, {"Conv": 1, "Sigmoid": 3})
    assert op_vocabulary([a, b]) == ("Conv", "Sigmoid")
    assert op_vocabulary([a, b], minimum=2) == ("Conv",)
