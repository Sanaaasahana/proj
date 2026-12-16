"""Tiny ONNX models and matching manifests for benchmark tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto, helper

from edgeforge.backends.onnxruntime import OnnxRuntimeBackend
from edgeforge.contracts.benchmark import BenchmarkManifest
from edgeforge.contracts.research import hash_file

_installed = OnnxRuntimeBackend().version()
assert _installed is not None, "tests need onnxruntime (in the dev dependency group)"
ORT_VERSION: str = _installed


def _save(model: onnx.ModelProto, path: Path) -> Path:
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def relu_model(path: Path, shape: list[int | str] | None = None) -> Path:
    """One Relu on a float input named x, batch dimension symbolic by default."""
    dims: list[int | str] = shape or ["N", 3, 8, 8]
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])],
        "relu",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, dims)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, dims)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return _save(model, path)


def manifest_for(model: Path, **protocol: Any) -> BenchmarkManifest:
    measured = protocol.pop("measured", None) or [
        "latency_ms_p50",
        "latency_ms_p95",
        "throughput_fps",
        "peak_rss_mb",
        "load_time_ms",
        "peak_accelerator_memory_mb",
    ]
    runtime = protocol.pop("runtime", {})
    model_fields = protocol.pop("model_fields", {})
    input_shapes = protocol.pop("input_shapes", {"x": [2, 3, 8, 8]})
    return BenchmarkManifest.model_validate(
        {
            "schema_version": 2,
            "device": {
                "fingerprint_id": "sha256:" + "a" * 64,
                "os": "Ubuntu 24.04",
                "cpu": "test cpu",
                "ram_gb": 16.0,
            },
            "runtime": {
                "backend": "onnxruntime",
                "version": ORT_VERSION,
                "device": "CPU",
                "threads": 1,
                **runtime,
            },
            "model": {
                "artifact": hash_file(model),
                "precision": "fp32",
                "input_shapes": input_shapes,
                **model_fields,
            },
            "protocol": {
                "warmup_runs": 2,
                "measured_runs": 5,
                "repeats": 2,
                "input": {"kind": "random", "seed": 7},
                **protocol,
            },
            "measured": measured,
            "provenance": {"edgeforge_version": "0.1.0", "started_at": "2026-12-15T12:00:00Z"},
        }
    )
