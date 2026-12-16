"""Confining untrusted relative paths to a folder (ADR 0030).

Model files, contracts and datasets name other files by relative path. Those names
come from users, so a name must never reach outside its folder: not by ``..``, not by
an absolute or drive path in either POSIX or Windows form, and not through a symbolic
link that points elsewhere.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath


class UnsafePathError(ValueError):
    """A relative path names something outside the folder it must stay in."""


def check_relative(name: str) -> None:
    """Raise :class:`UnsafePathError` unless ``name`` is a plain relative path.

    Checked without touching the file system, in both path syntaxes, because a file
    written on one system is read on the other.
    """
    if not name or name.strip() != name or "\x00" in name:
        msg = f"path {name!r} is empty, padded with spaces or contains NUL"
        raise UnsafePathError(msg)
    windows = PureWindowsPath(name)
    posix = PurePosixPath(name)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or windows.root:
        msg = f"path {name!r} is absolute"
        raise UnsafePathError(msg)
    if ".." in windows.parts or ".." in posix.parts:
        msg = f"path {name!r} goes up a folder ('..')"
        raise UnsafePathError(msg)


def resolve_inside(folder: Path, name: str) -> Path:
    """``folder / name`` with symbolic links resolved, if that stays inside ``folder``."""
    check_relative(name)
    root = folder.resolve()
    target = (root / name.replace("\\", "/")).resolve()
    if not target.is_relative_to(root):
        msg = f"path {name!r} resolves to {target}, outside {root}"
        raise UnsafePathError(msg)
    return target
