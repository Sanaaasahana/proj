"""Artifact store in a local directory (local mode, and the server until S3 is added).

Layout: ``<root>/sha256/<first 2 hex>/<next 2 hex>/<all 64 hex>``, which keeps any one
directory small. Uploads stream into ``<root>/tmp`` on the same filesystem and are
renamed into place once their hash and size are known, so the rename is atomic. Stored
files are made read-only to prevent accidental edits.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from edgeforge.storage.base import (
    CHUNK_SIZE,
    ArtifactNotFoundError,
    ArtifactStore,
    ArtifactTooLargeError,
    DigestMismatchError,
    StoredArtifact,
    validate_digest,
)

_READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH


def _fsync_directory(path: Path) -> None:
    """Make a rename durable. Not possible (or needed) on Windows."""
    if sys.platform == "win32":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class LocalArtifactStore(ArtifactStore):
    """Content-addressed files under one root directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self._objects = self.root / "sha256"
        self._tmp = self.root / "tmp"
        self._objects.mkdir(parents=True, exist_ok=True)
        self._tmp.mkdir(parents=True, exist_ok=True)

    def path_for(self, digest: str) -> Path:
        """Where an artifact lives (whether or not it exists)."""
        hex_digest = validate_digest(digest).removeprefix("sha256:")
        return self._objects / hex_digest[:2] / hex_digest[2:4] / hex_digest

    def put_stream(
        self,
        stream: BinaryIO,
        *,
        max_bytes: int | None = None,
        expected_digest: str | None = None,
    ) -> StoredArtifact:
        if expected_digest is not None:
            validate_digest(expected_digest)
        if max_bytes is not None and max_bytes < 0:
            msg = f"max_bytes must not be negative, got {max_bytes}"
            raise ValueError(msg)
        hasher = hashlib.sha256()
        size = 0
        fd, tmp_name = tempfile.mkstemp(dir=self._tmp, prefix="upload-")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as out:
                while chunk := stream.read(CHUNK_SIZE):
                    size += len(chunk)
                    if max_bytes is not None and size > max_bytes:
                        msg = f"artifact exceeds the {max_bytes}-byte limit"
                        raise ArtifactTooLargeError(msg)
                    hasher.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
            digest = "sha256:" + hasher.hexdigest()
            if expected_digest is not None and digest != expected_digest:
                msg = f"content hashes to {digest}, expected {expected_digest}"
                raise DigestMismatchError(msg)
            final = self.path_for(digest)
            if final.exists():
                return StoredArtifact(digest=digest, size_bytes=size, created=False)
            final.parent.mkdir(parents=True, exist_ok=True)
            tmp.chmod(_READ_ONLY)
            try:
                tmp.replace(final)
            except PermissionError:
                # Windows refuses to replace a read-only file. If another writer stored
                # the same content first, that is a success: the bytes are identical.
                if final.exists():
                    return StoredArtifact(digest=digest, size_bytes=size, created=False)
                raise
            _fsync_directory(final.parent)
            return StoredArtifact(digest=digest, size_bytes=size, created=True)
        finally:
            if tmp.exists():
                tmp.chmod(stat.S_IWUSR | stat.S_IRUSR)
                tmp.unlink()

    def exists(self, digest: str) -> bool:
        return self.path_for(digest).is_file()

    def size(self, digest: str) -> int:
        try:
            return self.path_for(digest).stat().st_size
        except FileNotFoundError as exc:
            raise ArtifactNotFoundError(digest) from exc

    def open(self, digest: str) -> BinaryIO:
        try:
            return self.path_for(digest).open("rb")
        except FileNotFoundError as exc:
            raise ArtifactNotFoundError(digest) from exc

    def delete(self, digest: str) -> bool:
        path = self.path_for(digest)
        try:
            path.chmod(stat.S_IWUSR | stat.S_IRUSR)  # Windows cannot delete read-only files
            path.unlink()
        except FileNotFoundError:
            return False
        for parent in (path.parent, path.parent.parent):
            with contextlib.suppress(OSError):  # not empty, or removed concurrently
                parent.rmdir()
        return True

    def iter_digests(self) -> Iterator[str]:
        for path in self._objects.glob("*/*/*"):
            name = path.name
            if (
                path.is_file()
                and len(name) == 64  # noqa: PLR2004
                and path.parent.name == name[2:4]
                and path.parent.parent.name == name[:2]
            ):
                yield "sha256:" + name

    def remove_stale_uploads(self, older_than_s: float = 24 * 3600) -> int:
        """Delete upload temp files left by crashed writers; return how many."""
        cutoff = time.time() - older_than_s
        removed = 0
        for path in self._tmp.glob("upload-*"):
            with contextlib.suppress(FileNotFoundError):
                if path.stat().st_mtime < cutoff:
                    path.chmod(stat.S_IWUSR | stat.S_IRUSR)
                    path.unlink()
                    removed += 1
        return removed
