"""ONNX files for inspection tests, including hostile external-data layouts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

WEIGHTS = np.arange(12, dtype=np.float32).reshape(4, 3)


def matmul_model(folder: Path, *, external: bool = True, name: str = "model.onnx") -> Path:
    """y = x @ W with W (4x3 float32, 48 bytes) stored in ``w.bin`` when external."""
    folder.mkdir(parents=True, exist_ok=True)
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["y"])],
        "matmul",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 4]),
            # Old exporters list initializers as graph inputs too; they are not inputs.
            helper.make_tensor_value_info("W", TensorProto.FLOAT, [4, 3]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 3])],
        [numpy_helper.from_array(WEIGHTS, "W")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = folder / name
    if external:
        onnx.save_model(
            model,
            str(path),
            save_as_external_data=True,
            location="w.bin",
            size_threshold=0,
        )
    else:
        onnx.save_model(model, str(path))
    return path


def set_external(path: Path, entries: dict[str, str], tensor: str = "W") -> None:
    """Replace one tensor's external data entries, without touching the data file."""
    model = onnx.load(str(path), load_external_data=False)
    for initializer in model.graph.initializer:
        if initializer.name == tensor:
            del initializer.external_data[:]
            for key, value in entries.items():
                entry = initializer.external_data.add()
                entry.key, entry.value = key, value
    onnx.save_model(model, str(path))


def constant_model(folder: Path) -> Path:
    """A Constant node whose tensor attribute lives in ``c.bin``."""
    folder.mkdir(parents=True, exist_ok=True)
    value = numpy_helper.from_array(np.ones(4, dtype=np.float32), "value")
    value.data_location = TensorProto.EXTERNAL
    value.ClearField("raw_data")
    for key, item in (("location", "c.bin"), ("offset", "0"), ("length", "16")):
        entry = value.external_data.add()
        entry.key, entry.value = key, item
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["y"], value=value)],
        "constant",
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = folder / "model.onnx"
    onnx.save_model(model, str(path))
    return path


def subgraph_model(folder: Path, location: str) -> Path:
    """An If node whose then-branch holds an external initializer at ``location``."""
    folder.mkdir(parents=True, exist_ok=True)
    inner_value = numpy_helper.from_array(np.ones(4, dtype=np.float32), "inner")
    inner_value.data_location = TensorProto.EXTERNAL
    inner_value.ClearField("raw_data")
    for key, item in (("location", location), ("length", "16")):
        entry = inner_value.external_data.add()
        entry.key, entry.value = key, item
    out = helper.make_tensor_value_info("z", TensorProto.FLOAT, [4])
    then_graph = helper.make_graph(
        [helper.make_node("Identity", ["inner"], ["z"])], "then", [], [out], [inner_value]
    )
    else_graph = helper.make_graph(
        [helper.make_node("Constant", [], ["z"], value_floats=[0.0] * 4)], "else", [], [out]
    )
    graph = helper.make_graph(
        [helper.make_node("If", ["c"], ["y"], then_branch=then_graph, else_branch=else_graph)],
        "branch",
        [helper.make_tensor_value_info("c", TensorProto.BOOL, [])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    path = folder / "model.onnx"
    onnx.save_model(model, str(path))
    return path


def custom_op_model(folder: Path, domain: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    graph = helper.make_graph(
        [helper.make_node("Mystery", ["x"], ["y"], domain=domain)],
        "custom",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(domain, 1)]
    )
    model.ir_version = 9
    path = folder / "model.onnx"
    onnx.save_model(model, str(path))
    return path
