"""Backend adapters and how they are found (ADR 0011, ADR 0028).

Adapters register under the ``edgeforge.backends`` entry point group; the entry point's
name is the backend name used in manifests. EdgeForge's own adapters are registered in
its ``pyproject.toml`` the same way, so a third-party package adds a backend by
declaring one entry point and passing the conformance suite.
"""

from __future__ import annotations

import logging
from functools import cache
from importlib import metadata
from typing import Final

from edgeforge.backends.base import (
    Backend,
    BackendError,
    BackendNotInstalledError,
    ModelIO,
    Numerics,
    TensorInfo,
    UnsupportedError,
    check_precision,
    file_numerics,
    normalize_device,
    quantization_format,
    require_device,
    weight_precision,
)

ENTRY_POINT_GROUP: Final = "edgeforge.backends"
log = logging.getLogger(__name__)


class UnknownBackendError(UnsupportedError):
    """No adapter is registered under that name."""


@cache
def _registered() -> dict[str, metadata.EntryPoint]:
    points = metadata.entry_points(group=ENTRY_POINT_GROUP)
    found: dict[str, metadata.EntryPoint] = {}
    for point in points:
        if point.name in found and found[point.name].value != point.value:
            msg = (
                f"two packages register backend {point.name!r}: "
                f"{found[point.name].value} and {point.value}"
            )
            raise BackendError(msg)
        found[point.name] = point
    return found


def backend_names() -> tuple[str, ...]:
    """Names of every registered adapter, sorted."""
    return tuple(sorted(_registered()))


@cache
def get_backend(name: str) -> Backend:
    """The adapter registered as ``name``."""
    point = _registered().get(name)
    if point is None:
        known = ", ".join(backend_names()) or "none"
        msg = f"no backend named {name!r} (registered: {known})"
        raise UnknownBackendError(msg)
    try:
        factory = point.load()
        backend = factory()
    except Exception as exc:  # a broken third-party adapter must not crash the caller
        msg = f"backend {name!r} ({point.value}) failed to load: {exc}"
        raise BackendError(msg) from exc
    if not isinstance(backend, Backend) or backend.name != name:
        msg = f"{point.value} does not provide a Backend named {name!r}"
        raise BackendError(msg)
    return backend


def installed_backends() -> tuple[Backend, ...]:
    """Adapters whose runtime is installed here, sorted by name."""
    result = []
    for name in backend_names():
        try:
            backend = get_backend(name)
        except BackendError as exc:
            log.warning("skipping backend %s: %s", name, exc)
            continue
        if backend.version() is not None:
            result.append(backend)
    return tuple(result)


__all__ = [
    "ENTRY_POINT_GROUP",
    "Backend",
    "BackendError",
    "BackendNotInstalledError",
    "ModelIO",
    "Numerics",
    "TensorInfo",
    "UnknownBackendError",
    "UnsupportedError",
    "backend_names",
    "check_precision",
    "file_numerics",
    "get_backend",
    "installed_backends",
    "normalize_device",
    "quantization_format",
    "require_device",
    "weight_precision",
]
