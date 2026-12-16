"""Sandboxed inspection of untrusted ONNX files."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import edgeforge.modelio.inspect as inspect_module
from edgeforge.backends import TensorInfo
from edgeforge.modelio import InspectionError, inspect_model
from edgeforge.modelio.inspect import inspect_in_process
from edgeforge.runner import Limits
from tests.modelio.models import (
    constant_model,
    custom_op_model,
    matmul_model,
    set_external,
    subgraph_model,
)


def test_external_data_inside_the_folder_is_accepted(tmp_path: Path) -> None:
    summary = inspect_in_process(matmul_model(tmp_path / "m"))
    assert summary.inputs == (TensorInfo("x", "float32", ("N", 4)),)
    assert summary.outputs == (TensorInfo("y", "float32", ("N", 3)),)
    assert [(f.location, f.size_bytes, f.tensors) for f in summary.external_files] == [
        ("w.bin", 48, 1)
    ]
    assert summary.opsets == {"ai.onnx": 17}
    assert summary.nonstandard_domains == ()


def test_inline_weights(tmp_path: Path) -> None:
    summary = inspect_in_process(matmul_model(tmp_path / "m", external=False))
    assert summary.external_files == ()


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ({"location": "../w.bin"}, "goes up a folder"),
        ({"location": "sub/../../w.bin"}, "goes up a folder"),
        ({"location": "/etc/passwd"}, "is absolute"),
        ({"location": "C:\\Windows\\win.ini"}, "is absolute"),
        ({"location": "\\\\server\\share\\w.bin"}, "is absolute"),
        ({"location": "other.bin"}, "'other.bin' is missing"),
        ({"location": "w.bin", "offset": "60"}, "past the end"),
        ({"location": "w.bin", "offset": "40"}, "needs 48 bytes but its external data has 8"),
        ({"location": "w.bin", "offset": "0", "length": "64"}, "past the end"),
        ({"location": "w.bin", "offset": "0", "length": "40"}, "needs 48 bytes"),
        ({"location": "w.bin", "offset": "-1"}, "not a non-negative integer"),
        ({"location": "w.bin", "offset": "ten"}, "not a non-negative integer"),
        ({"offset": "0"}, "names no location"),
    ],
)
def test_hostile_external_data_is_refused(
    tmp_path: Path, entries: dict[str, str], message: str
) -> None:
    path = matmul_model(tmp_path / "m")
    set_external(path, entries)
    with pytest.raises(InspectionError, match=message):
        inspect_in_process(path)


def test_repeated_external_key_is_refused(tmp_path: Path) -> None:
    import onnx  # noqa: PLC0415

    path = matmul_model(tmp_path / "m")
    model = onnx.load(str(path), load_external_data=False)
    entry = model.graph.initializer[0].external_data.add()
    entry.key, entry.value = "location", "../w.bin"
    onnx.save_model(model, str(path))
    with pytest.raises(InspectionError, match="repeats external data key 'location'"):
        inspect_in_process(path)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_symlinked_data_file_pointing_outside_is_refused(tmp_path: Path) -> None:
    path = matmul_model(tmp_path / "m")
    real = tmp_path / "m" / "w.bin"
    outside = tmp_path / "secret.bin"
    real.rename(outside)
    real.symlink_to(outside)
    with pytest.raises(InspectionError, match="outside"):
        inspect_in_process(path)


def test_constant_attribute_external_data_is_checked(tmp_path: Path) -> None:
    path = constant_model(tmp_path / "m")
    with pytest.raises(InspectionError, match=r"'c\.bin' is missing"):
        inspect_in_process(path)
    (tmp_path / "m" / "c.bin").write_bytes(bytes(16))
    assert [f.location for f in inspect_in_process(path).external_files] == ["c.bin"]


def test_subgraph_external_data_is_checked(tmp_path: Path) -> None:
    with pytest.raises(InspectionError, match="goes up a folder"):
        inspect_in_process(subgraph_model(tmp_path / "m", "../inner.bin"))


def test_custom_operator_domains_are_refused(tmp_path: Path) -> None:
    with pytest.raises(InspectionError, match=r"com\.example.*custom operator libraries"):
        inspect_in_process(custom_op_model(tmp_path / "m", "com.example"))


def test_onnxruntime_contrib_domain_is_reported(tmp_path: Path) -> None:
    summary = inspect_in_process(custom_op_model(tmp_path / "m", "com.microsoft"))
    assert summary.nonstandard_domains == ("com.microsoft",)


def test_corrupt_and_missing_files(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"\xff\xff\xff\xff not protobuf")
    with pytest.raises(InspectionError, match="not a readable ONNX model"):
        inspect_in_process(corrupt)
    with pytest.raises(InspectionError, match="does not exist"):
        inspect_in_process(tmp_path / "missing.onnx")


def test_oversized_file_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = matmul_model(tmp_path / "m", external=False)
    monkeypatch.setattr(inspect_module, "MAX_MODEL_BYTES", 10)
    with pytest.raises(InspectionError, match="must use external data"):
        inspect_in_process(path)


# ------------------------------------------------------------------ child process


def test_child_process_inspection_matches_in_process(tmp_path: Path) -> None:
    path = matmul_model(tmp_path / "m")
    assert inspect_model(path) == inspect_in_process(path)


def test_child_process_passes_the_finding_through(tmp_path: Path) -> None:
    path = matmul_model(tmp_path / "m")
    set_external(path, {"location": "../w.bin"})
    with pytest.raises(InspectionError, match=r"^tensor 'W': external data path"):
        inspect_model(path)


def test_child_process_limits(tmp_path: Path) -> None:
    path = matmul_model(tmp_path / "m")
    with pytest.raises(InspectionError, match="needed more than 1 MiB"):
        inspect_model(path, Limits(timeout_s=60, memory_bytes=1024 * 1024))
