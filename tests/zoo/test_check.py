"""The I/O contract check compares a real ONNX file with its registry entry."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from edgeforge.contracts.passport import TensorSpec, TensorType
from edgeforge.contracts.zoo import ModelEntry
from edgeforge.zoo import (
    IoContractError,
    check_io_contract,
    default_cache_dir,
    fetch_model,
    load_registry,
)
from edgeforge.zoo.check import compare_tensors


def _stand_in(
    path: Path,
    *,
    input_name: str = "images",
    input_shape: tuple[int, ...] = (1, 3, 416, 416),
    output_shape: tuple[int, ...] = (1, 3549, 85),
    extra_output: bool = False,
) -> Path:
    """A tiny graph with yolox-nano's declared inputs and outputs (zeros out)."""
    shape = numpy_helper.from_array(np.array(output_shape, dtype=np.int64), "shape")
    zero = numpy_helper.from_array(np.zeros((), dtype=np.float32), "zero")
    nodes = [helper.make_node("Expand", ["zero", "shape"], ["output"])]
    outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT, list(output_shape))]
    if extra_output:
        nodes.append(helper.make_node("Identity", [input_name], ["debug"]))
        outputs.append(helper.make_tensor_value_info("debug", TensorProto.FLOAT, list(input_shape)))
    graph = helper.make_graph(
        nodes,
        "stand_in",
        [helper.make_tensor_value_info(input_name, TensorProto.FLOAT, list(input_shape))],
        outputs,
        initializer=[shape, zero],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _nano() -> ModelEntry:
    entry = load_registry().model("yolox-nano")
    assert entry is not None
    return entry


def test_matching_file_passes(tmp_path: Path) -> None:
    check_io_contract(_nano(), _stand_in(tmp_path / "m.onnx"))


def test_every_mismatch_is_listed(tmp_path: Path) -> None:
    path = _stand_in(tmp_path / "m.onnx", input_shape=(1, 3, 320, 320), output_shape=(1, 2100, 85))
    with pytest.raises(IoContractError) as caught:
        check_io_contract(_nano(), path)
    text = str(caught.value)
    assert "input images has shape [1, 3, 320, 320], registry says [1, 3, 416, 416]" in text
    assert "output output has shape [1, 2100, 85]" in text


def test_renamed_and_extra_tensors_are_reported(tmp_path: Path) -> None:
    path = _stand_in(tmp_path / "m.onnx", input_name="pixels", extra_output=True)
    with pytest.raises(IoContractError) as caught:
        check_io_contract(_nano(), path)
    text = str(caught.value)
    assert "inputs not in the registry: pixels" in text
    assert "input images is missing from the file" in text
    assert "outputs not in the registry: debug" in text


def test_unloadable_file_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "broken.onnx"
    path.write_bytes(b"this is not a protobuf")
    with pytest.raises(IoContractError, match="ONNX Runtime cannot load"):
        check_io_contract(_nano(), path)


def test_compare_tensors_maps_types_and_symbolic_dims() -> None:
    spec = TensorSpec(name="x", dtype=TensorType.FLOAT32, shape=("batch", 3))
    assert compare_tensors("input", [spec], [("x", "tensor(float)", ["batch", 3])]) == []
    problems = compare_tensors("input", [spec], [("x", "tensor(float16)", [1, 3])])
    assert problems == [
        "input x is float16, registry says float32",
        "input x has shape [1, 3], registry says ['batch', 3]",
    ]


@pytest.mark.skipif(
    os.environ.get("EDGEFORGE_TEST_MODEL_DOWNLOADS") != "1",
    reason="set EDGEFORGE_TEST_MODEL_DOWNLOADS=1 to download the real models (~70 MB)",
)
def test_real_models_download_and_match() -> None:
    for entry in load_registry().models:
        check_io_contract(entry, fetch_model(entry, default_cache_dir()))
