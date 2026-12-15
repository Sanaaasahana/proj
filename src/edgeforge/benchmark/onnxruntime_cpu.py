"""ONNX Runtime on the CPU: one benchmark repeat, run inside a runner child process.

:func:`measure_repeat` is the runner target. It loads the model, builds seeded random
inputs for the manifest's static shapes, runs the warm-up and the timed runs, and
returns raw timings. Aggregation into metrics happens in the parent
(:mod:`edgeforge.benchmark.run`), so a crash or limit kill loses only this repeat.

Fixed session settings (recorded here because the manifest does not carry them):
sequential execution, one inter-op thread, all graph optimisations, CPU execution
provider only, and ``intra_op_num_threads`` from the manifest (0, ORT's default of
one thread per physical core, when the manifest leaves it null).
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np

ORT_TYPES: Final[Mapping[str, Any]] = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(int16)": np.int16,
    "tensor(uint16)": np.uint16,
    "tensor(int32)": np.int32,
    "tensor(uint32)": np.uint32,
    "tensor(int64)": np.int64,
    "tensor(uint64)": np.uint64,
    "tensor(bool)": np.bool_,
}
"""ONNX input types the random generator can fill."""


class InputMismatchError(ValueError):
    """The manifest's input shapes do not fit the model."""


def random_inputs(
    declared: Sequence[tuple[str, str, Sequence[int | str | None]]],
    shapes: Mapping[str, Sequence[int]],
    seed: int,
) -> dict[str, np.ndarray[Any, Any]]:
    """Seeded random feeds for ``declared`` model inputs ``(name, type, shape)``.

    Every model input needs a manifest shape and the other way round; fixed model
    dimensions must match, symbolic or unknown ones take the manifest's value.
    Floating-point inputs are uniform on [0, 1); integer inputs are 0 or 1, valid as
    masks and as indices into any embedding; booleans are random.
    """
    names = [name for name, _, _ in declared]
    missing = sorted(set(names) - set(shapes))
    extra = sorted(set(shapes) - set(names))
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"no shape for model inputs {', '.join(missing)}")
        if extra:
            parts.append(f"model has no inputs named {', '.join(extra)}")
        raise InputMismatchError("; ".join(parts))
    rng = np.random.default_rng(seed)
    feeds: dict[str, np.ndarray[Any, Any]] = {}
    for name, onnx_type, model_shape in declared:
        shape = tuple(shapes[name])
        _check_shape(name, model_shape, shape)
        dtype = ORT_TYPES.get(onnx_type)
        if dtype is None:
            msg = f"input {name} has type {onnx_type}, which random inputs do not support"
            raise InputMismatchError(msg)
        if np.issubdtype(dtype, np.floating):
            feeds[name] = rng.random(shape, dtype=np.float64).astype(dtype)
        elif dtype is np.bool_:
            feeds[name] = rng.integers(0, 2, size=shape).astype(np.bool_)
        else:
            feeds[name] = rng.integers(0, 2, size=shape).astype(dtype)
    return feeds


def _check_shape(
    name: str, model_shape: Sequence[int | str | None], shape: tuple[int, ...]
) -> None:
    if len(model_shape) != len(shape):
        msg = (
            f"input {name} has rank {len(model_shape)} in the model "
            f"but {len(shape)} in the manifest"
        )
        raise InputMismatchError(msg)
    for axis, (declared, given) in enumerate(zip(model_shape, shape, strict=True)):
        if isinstance(declared, int) and declared > 0 and declared != given:
            msg = (
                f"input {name} axis {axis} is fixed at {declared} in the model, "
                f"manifest says {given}"
            )
            raise InputMismatchError(msg)


def measure_repeat(payload: dict[str, Any]) -> dict[str, Any]:
    """Runner target: one repeat. Returns load time, per-run latencies and loop time."""
    import onnxruntime as ort  # noqa: PLC0415 - imported in the child only

    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.inter_op_num_threads = 1
    options.intra_op_num_threads = int(payload["threads"] or 0)
    options.log_severity_level = 3  # errors only; warnings would flood stderr

    start = time.perf_counter_ns()
    session = ort.InferenceSession(
        payload["model_path"], sess_options=options, providers=["CPUExecutionProvider"]
    )
    load_ns = time.perf_counter_ns() - start

    declared = [(i.name, i.type, list(i.shape)) for i in session.get_inputs()]
    feeds = random_inputs(declared, payload["input_shapes"], int(payload["seed"]))

    for _ in range(int(payload["warmup_runs"])):
        session.run(None, feeds)
    latencies_ns: list[int] = []
    loop_start = time.perf_counter_ns()
    for _ in range(int(payload["measured_runs"])):
        run_start = time.perf_counter_ns()
        session.run(None, feeds)
        latencies_ns.append(time.perf_counter_ns() - run_start)
    loop_ns = time.perf_counter_ns() - loop_start
    return {
        "runtime_version": ort.__version__,
        "providers": session.get_providers(),
        "load_ns": load_ns,
        "latencies_ns": latencies_ns,
        "loop_ns": loop_ns,
        # perf_counter_ns is system-wide monotonic on Linux and Windows, so the parent's
        # thermal sampler can place its readings inside this window.
        "loop_start_ns": loop_start,
        "loop_end_ns": loop_start + loop_ns,
    }
