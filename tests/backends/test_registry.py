"""Finding adapters through entry points."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from importlib import metadata

import pytest

from edgeforge import backends
from edgeforge.backends import (
    ENTRY_POINT_GROUP,
    BackendError,
    UnknownBackendError,
    backend_names,
    get_backend,
    installed_backends,
)
from edgeforge.backends.onnxruntime import OnnxRuntimeBackend

ORT = "edgeforge.backends.onnxruntime:OnnxRuntimeBackend"


class _Uninstalled(OnnxRuntimeBackend):
    name = "uninstalled"

    def version(self) -> str | None:
        return None


class _Misnamed(OnnxRuntimeBackend):
    name = "something-else"


def _not_a_backend() -> object:
    return object()


def _raises() -> object:
    msg = "SDK missing"
    raise ImportError(msg)


def _clear() -> None:
    backends._registered.cache_clear()
    get_backend.cache_clear()


@pytest.fixture
def entry_points(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[metadata.EntryPoint]]:
    points: list[metadata.EntryPoint] = []

    def fake(*, group: str) -> list[metadata.EntryPoint]:
        assert group == ENTRY_POINT_GROUP
        return points

    monkeypatch.setattr(metadata, "entry_points", fake)
    _clear()
    yield points
    _clear()


def _point(name: str, value: str) -> metadata.EntryPoint:
    return metadata.EntryPoint(name=name, value=value, group=ENTRY_POINT_GROUP)


def test_onnxruntime_is_registered_by_the_package() -> None:
    assert "onnxruntime" in backend_names()
    backend = get_backend("onnxruntime")
    assert isinstance(backend, OnnxRuntimeBackend)
    assert get_backend("onnxruntime") is backend


def test_unknown_backend(entry_points: list[metadata.EntryPoint]) -> None:
    entry_points.append(_point("onnxruntime", ORT))
    with pytest.raises(UnknownBackendError, match=r"no backend named 'tvm' \(registered: onnx"):
        get_backend("tvm")


def test_same_registration_twice_is_fine(entry_points: list[metadata.EntryPoint]) -> None:
    entry_points.extend([_point("onnxruntime", ORT), _point("onnxruntime", ORT)])
    assert backend_names() == ("onnxruntime",)


def test_conflicting_registrations_are_refused(entry_points: list[metadata.EntryPoint]) -> None:
    entry_points.extend([_point("onnxruntime", ORT), _point("onnxruntime", "other.pkg:Ort")])
    with pytest.raises(BackendError, match="two packages register backend 'onnxruntime'"):
        backend_names()


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("no_such_module_xyz:Backend", "failed to load: No module named"),
        (f"{__name__}:_raises", "failed to load: SDK missing"),
        (f"{__name__}:_not_a_backend", "does not provide a Backend named 'broken'"),
        (f"{__name__}:_Misnamed", "does not provide a Backend named 'broken'"),
    ],
)
def test_broken_adapters_raise(
    entry_points: list[metadata.EntryPoint], value: str, message: str
) -> None:
    entry_points.append(_point("broken", value))
    with pytest.raises(BackendError, match=message):
        get_backend("broken")


def test_installed_skips_broken_and_uninstalled(
    entry_points: list[metadata.EntryPoint], caplog: pytest.LogCaptureFixture
) -> None:
    entry_points.extend(
        [
            _point("onnxruntime", ORT),
            _point("broken", "no_such_module_xyz:Backend"),
            _point("uninstalled", f"{__name__}:_Uninstalled"),
        ]
    )
    with caplog.at_level(logging.WARNING, logger="edgeforge.backends"):
        found = installed_backends()
    assert [b.name for b in found] == ["onnxruntime"]
    assert "skipping backend broken" in caplog.text
