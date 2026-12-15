"""Content-addressed artifact store interface (ADR 0005).

Every artifact is addressed by ``sha256:<64 hex digits>`` of its bytes. Implementations
must guarantee that:

* a reader never sees a partial file under a valid digest (writes are atomic);
* a stored file's bytes hash to its digest, checked while writing;
* digests are validated before they are used to build any path or key, so a crafted
  digest cannot reach outside the store.

Only a local-directory implementation exists today. An S3-compatible implementation
(MinIO when self-hosted) can be added later behind the same interface.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final

DIGEST_PATTERN: Final = re.compile(r"^sha256:[0-9a-f]{64}$")
CHUNK_SIZE: Final = 1024 * 1024


class ArtifactStoreError(Exception):
    """Base class for artifact store errors."""


class InvalidDigestError(ArtifactStoreError, ValueError):
    """The string is not a valid ``sha256:<hex>`` digest."""


class ArtifactNotFoundError(ArtifactStoreError, KeyError):
    """No artifact is stored under the digest."""


class DigestMismatchError(ArtifactStoreError):
    """Bytes do not hash to the digest they were expected to have."""


class ArtifactTooLargeError(ArtifactStoreError):
    """An upload exceeded the size limit and was discarded."""


@dataclass(frozen=True)
class StoredArtifact:
    """What a write produced."""

    digest: str
    size_bytes: int
    created: bool
    """False when identical content was already stored (deduplicated)."""


def validate_digest(digest: str) -> str:
    """Return ``digest`` if it is a well-formed SHA-256 digest, else raise."""
    if not isinstance(digest, str) or not DIGEST_PATTERN.fullmatch(digest):
        msg = f"invalid artifact digest {digest!r}; expected 'sha256:' and 64 lower-case hex"
        raise InvalidDigestError(msg)
    return digest


def digest_bytes(data: bytes) -> str:
    """The digest of ``data``."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    """The digest of a file, read in chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


class ArtifactStore(ABC):
    """Interface every artifact store implements."""

    @abstractmethod
    def put_stream(
        self,
        stream: BinaryIO,
        *,
        max_bytes: int | None = None,
        expected_digest: str | None = None,
    ) -> StoredArtifact:
        """Store everything read from ``stream``.

        Raises :class:`ArtifactTooLargeError` if more than ``max_bytes`` arrive and
        :class:`DigestMismatchError` if ``expected_digest`` is given and does not match.
        In both cases nothing is stored.
        """

    def put_bytes(self, data: bytes, *, expected_digest: str | None = None) -> StoredArtifact:
        """Store ``data``."""
        import io  # noqa: PLC0415

        return self.put_stream(io.BytesIO(data), expected_digest=expected_digest)

    def put_file(self, path: Path, *, max_bytes: int | None = None) -> StoredArtifact:
        """Store the contents of a local file."""
        with path.open("rb") as handle:
            return self.put_stream(handle, max_bytes=max_bytes)

    @abstractmethod
    def exists(self, digest: str) -> bool:
        """Whether an artifact is stored under ``digest``."""

    @abstractmethod
    def size(self, digest: str) -> int:
        """Size in bytes of a stored artifact."""

    @abstractmethod
    def open(self, digest: str) -> BinaryIO:
        """Open a stored artifact for reading. The caller closes it.

        The stream is not verified as it is read; use :meth:`copy_to` or :meth:`verify`
        where integrity matters.
        """

    def read_bytes(self, digest: str) -> bytes:
        """Read a whole artifact and verify it. For small artifacts only."""
        with self.open(digest) as handle:
            data = handle.read()
        if digest_bytes(data) != digest:
            msg = f"stored artifact {digest} is corrupt"
            raise DigestMismatchError(msg)
        return data

    def copy_to(self, digest: str, destination: Path) -> None:
        """Copy an artifact to ``destination``, verifying it on the way.

        The copy is written next to ``destination`` and renamed into place only after
        its hash matches, so ``destination`` never holds unverified bytes.
        """
        validate_digest(digest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(destination.name + ".partial")
        hasher = hashlib.sha256()
        try:
            with self.open(digest) as source, partial.open("wb") as target:
                while chunk := source.read(CHUNK_SIZE):
                    hasher.update(chunk)
                    target.write(chunk)
            if "sha256:" + hasher.hexdigest() != digest:
                msg = f"stored artifact {digest} is corrupt"
                raise DigestMismatchError(msg)
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)

    def verify(self, digest: str) -> bool:
        """Whether the stored bytes still hash to ``digest``."""
        hasher = hashlib.sha256()
        with self.open(digest) as handle:
            while chunk := handle.read(CHUNK_SIZE):
                hasher.update(chunk)
        return "sha256:" + hasher.hexdigest() == digest

    @abstractmethod
    def delete(self, digest: str) -> bool:
        """Delete an artifact; return False if it was not stored.

        Callers must first check that no database record still refers to it.
        """

    @abstractmethod
    def iter_digests(self) -> Iterator[str]:
        """Every stored digest, in no particular order."""
