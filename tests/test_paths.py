"""Untrusted relative paths stay inside their folder."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from edgeforge.paths import UnsafePathError, check_relative, resolve_inside


@pytest.mark.parametrize(
    "name", ["w.bin", "weights/w.bin", "a b/c.bin", "w..bin", "weights\\w.bin"]
)
def test_plain_relative_names_are_accepted(name: str) -> None:
    check_relative(name)


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("", "empty"),
        (" w.bin", "padded"),
        ("w\x00.bin", "NUL"),
        ("/etc/passwd", "absolute"),
        ("C:\\Windows\\win.ini", "absolute"),
        ("C:win.ini", "absolute"),
        ("\\\\server\\share\\w.bin", "absolute"),
        ("\\w.bin", "absolute"),
        ("../w.bin", r"goes up"),
        ("a/../../w.bin", r"goes up"),
        ("a\\..\\..\\w.bin", r"goes up"),
    ],
)
def test_escaping_names_are_refused(name: str, message: str) -> None:
    with pytest.raises(UnsafePathError, match=message):
        check_relative(name)


def test_resolve_inside(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    assert resolve_inside(tmp_path, "sub\\w.bin") == (tmp_path / "sub" / "w.bin").resolve()


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_symlink_out_of_the_folder_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x")
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "w.bin").symlink_to(outside)
    with pytest.raises(UnsafePathError, match="outside"):
        resolve_inside(folder, "w.bin")
