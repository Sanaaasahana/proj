"""Seeded random inputs for benchmarks, shared by every backend."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from edgeforge.backends.base import Array, Dim, TensorInfo


class InputMismatchError(ValueError):
    """The manifest's input shapes do not fit the model."""


SUPPORTED_DTYPES = frozenset(
    {
        "float16",
        "float32",
        "float64",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "bool",
    }
)


def random_inputs(
    declared: Sequence[TensorInfo], shapes: Mapping[str, Sequence[int]], seed: int
) -> dict[str, Array]:
    """Seeded random feeds for ``declared`` model inputs.

    Every model input needs a manifest shape and the other way round; fixed model
    dimensions must match, symbolic or unknown ones take the manifest's value.
    Floating-point inputs are uniform on [0, 1); integer inputs are 0 or 1, valid as
    masks and as indices into any embedding; booleans are random.
    """
    names = [t.name for t in declared]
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
    for tensor in declared:
        shape = tuple(shapes[tensor.name])
        _check_shape(tensor.name, tensor.shape, shape)
        if tensor.dtype not in SUPPORTED_DTYPES:
            msg = f"input {tensor.name} has type {tensor.dtype}, which random inputs do not support"
            raise InputMismatchError(msg)
        dtype = np.dtype(tensor.dtype)
        if np.issubdtype(dtype, np.floating):
            feeds[tensor.name] = rng.random(shape, dtype=np.float64).astype(dtype)
        else:
            feeds[tensor.name] = rng.integers(0, 2, size=shape).astype(dtype)
    return feeds


def _check_shape(name: str, model_shape: Sequence[Dim], shape: tuple[int, ...]) -> None:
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
