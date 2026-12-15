"""Content-addressed artifact storage (ADR 0005)."""

from edgeforge.storage.base import (
    ArtifactNotFoundError,
    ArtifactStore,
    ArtifactStoreError,
    ArtifactTooLargeError,
    DigestMismatchError,
    InvalidDigestError,
    StoredArtifact,
    digest_bytes,
    digest_file,
    validate_digest,
)
from edgeforge.storage.local import LocalArtifactStore

__all__ = [
    "ArtifactNotFoundError",
    "ArtifactStore",
    "ArtifactStoreError",
    "ArtifactTooLargeError",
    "DigestMismatchError",
    "InvalidDigestError",
    "LocalArtifactStore",
    "StoredArtifact",
    "digest_bytes",
    "digest_file",
    "validate_digest",
]
