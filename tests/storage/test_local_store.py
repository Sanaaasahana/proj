from __future__ import annotations

import io
import os
import stat
import threading
import time
from pathlib import Path

import pytest

from edgeforge.storage import (
    ArtifactNotFoundError,
    ArtifactTooLargeError,
    DigestMismatchError,
    InvalidDigestError,
    LocalArtifactStore,
    digest_bytes,
    digest_file,
    validate_digest,
)

EMPTY_DIGEST = "sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


@pytest.fixture
def store(tmp_path: Path) -> LocalArtifactStore:
    return LocalArtifactStore(tmp_path / "artifacts")


def _make_writable(path: Path) -> None:
    path.chmod(stat.S_IWUSR | stat.S_IRUSR)


def _temp_files(store: LocalArtifactStore) -> list[Path]:
    return list((store.root / "tmp").iterdir())


def test_put_and_read_round_trip(store: LocalArtifactStore) -> None:
    stored = store.put_bytes(b"model bytes")
    assert stored.digest == digest_bytes(b"model bytes")
    assert stored.size_bytes == len(b"model bytes")
    assert stored.created
    assert store.exists(stored.digest)
    assert store.size(stored.digest) == len(b"model bytes")
    assert store.read_bytes(stored.digest) == b"model bytes"
    assert store.verify(stored.digest)
    assert _temp_files(store) == []


def test_layout_is_sharded_by_digest(store: LocalArtifactStore) -> None:
    stored = store.put_bytes(b"x")
    hex_digest = stored.digest.removeprefix("sha256:")
    expected = store.root / "sha256" / hex_digest[:2] / hex_digest[2:4] / hex_digest
    assert store.path_for(stored.digest) == expected
    assert expected.is_file()


def test_stored_files_are_read_only(store: LocalArtifactStore) -> None:
    stored = store.put_bytes(b"x")
    mode = store.path_for(stored.digest).stat().st_mode
    # Checked by mode bits, not os.access, which says yes to root regardless.
    assert not mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_empty_artifact(store: LocalArtifactStore) -> None:
    stored = store.put_bytes(b"")
    assert stored.digest == EMPTY_DIGEST
    assert store.read_bytes(EMPTY_DIGEST) == b""


def test_identical_content_is_stored_once(store: LocalArtifactStore) -> None:
    first = store.put_bytes(b"same")
    second = store.put_bytes(b"same")
    assert first.digest == second.digest
    assert first.created
    assert not second.created
    assert list(store.iter_digests()) == [first.digest]
    assert _temp_files(store) == []


def test_large_artifact_is_streamed(store: LocalArtifactStore, tmp_path: Path) -> None:
    source = tmp_path / "big.bin"
    source.write_bytes(os.urandom(5 * 1024 * 1024 + 17))
    stored = store.put_file(source)
    assert stored.size_bytes == source.stat().st_size
    assert stored.digest == digest_file(source)
    out = tmp_path / "out" / "copy.bin"
    store.copy_to(stored.digest, out)
    assert out.read_bytes() == source.read_bytes()


def test_expected_digest_mismatch_stores_nothing(store: LocalArtifactStore) -> None:
    with pytest.raises(DigestMismatchError, match="expected"):
        store.put_bytes(b"actual", expected_digest=digest_bytes(b"something else"))
    assert list(store.iter_digests()) == []
    assert _temp_files(store) == []


def test_expected_digest_match_is_accepted(store: LocalArtifactStore) -> None:
    stored = store.put_bytes(b"data", expected_digest=digest_bytes(b"data"))
    assert stored.created


@pytest.mark.parametrize(("data", "limit"), [(b"12345", 4), (b"x" * (3 * 1024 * 1024), 1024)])
def test_size_limit_stores_nothing(store: LocalArtifactStore, data: bytes, limit: int) -> None:
    with pytest.raises(ArtifactTooLargeError):
        store.put_stream(io.BytesIO(data), max_bytes=limit)
    assert list(store.iter_digests()) == []
    assert _temp_files(store) == []


def test_size_limit_is_inclusive(store: LocalArtifactStore) -> None:
    assert store.put_stream(io.BytesIO(b"1234"), max_bytes=4).size_bytes == 4


def test_negative_size_limit_is_rejected(store: LocalArtifactStore) -> None:
    with pytest.raises(ValueError, match="negative"):
        store.put_stream(io.BytesIO(b""), max_bytes=-1)


def test_failing_stream_leaves_no_temp_file(store: LocalArtifactStore) -> None:
    class Broken(io.RawIOBase):
        def readable(self) -> bool:
            return True

        def readinto(self, _buffer: object) -> int:
            raise OSError("network dropped")

    with pytest.raises(OSError, match="network dropped"):
        store.put_stream(Broken())  # type: ignore[arg-type]
    assert _temp_files(store) == []


@pytest.mark.parametrize(
    "digest",
    [
        "sha256:../../../../etc/passwd",
        "sha256:" + "A" * 64,
        "sha256:" + "a" * 63,
        "sha256:" + "a" * 65,
        "md5:" + "a" * 32,
        "a" * 64,
        "sha256:" + "a" * 63 + "\n",
        "",
    ],
)
def test_invalid_digests_never_reach_the_filesystem(store: LocalArtifactStore, digest: str) -> None:
    with pytest.raises(InvalidDigestError):
        store.exists(digest)
    with pytest.raises(InvalidDigestError):
        store.open(digest)
    with pytest.raises(InvalidDigestError):
        store.delete(digest)
    with pytest.raises(InvalidDigestError):
        store.put_bytes(b"", expected_digest=digest)


def test_validate_digest_rejects_non_strings() -> None:
    with pytest.raises(InvalidDigestError):
        validate_digest(123)  # type: ignore[arg-type]


def test_missing_artifact(store: LocalArtifactStore, tmp_path: Path) -> None:
    missing = digest_bytes(b"never stored")
    assert not store.exists(missing)
    with pytest.raises(ArtifactNotFoundError):
        store.open(missing)
    with pytest.raises(ArtifactNotFoundError):
        store.size(missing)
    with pytest.raises(ArtifactNotFoundError):
        store.copy_to(missing, tmp_path / "x")
    assert not (tmp_path / "x").exists()
    assert not (tmp_path / "x.partial").exists()
    assert store.delete(missing) is False


def test_corruption_is_detected(store: LocalArtifactStore, tmp_path: Path) -> None:
    stored = store.put_bytes(b"original")
    path = store.path_for(stored.digest)
    _make_writable(path)
    path.write_bytes(b"tampered")
    assert not store.verify(stored.digest)
    with pytest.raises(DigestMismatchError, match="corrupt"):
        store.read_bytes(stored.digest)
    destination = tmp_path / "copy.bin"
    with pytest.raises(DigestMismatchError):
        store.copy_to(stored.digest, destination)
    assert not destination.exists(), "unverified bytes must never reach the destination"
    assert not destination.with_name("copy.bin.partial").exists()


def test_copy_to_replaces_existing_destination(store: LocalArtifactStore, tmp_path: Path) -> None:
    stored = store.put_bytes(b"new")
    destination = tmp_path / "file.bin"
    destination.write_bytes(b"old")
    store.copy_to(stored.digest, destination)
    assert destination.read_bytes() == b"new"


def test_delete_removes_file_and_empty_directories(store: LocalArtifactStore) -> None:
    stored = store.put_bytes(b"to delete")
    path = store.path_for(stored.digest)
    assert store.delete(stored.digest) is True
    assert not path.exists()
    assert not path.parent.exists()
    assert not store.exists(stored.digest)
    assert store.put_bytes(b"to delete").created, "can be stored again after deletion"


def test_iter_digests_ignores_foreign_files(store: LocalArtifactStore) -> None:
    stored = store.put_bytes(b"real")
    (store.root / "sha256" / "zz").mkdir()
    (store.root / "sha256" / "zz" / "notes.txt").write_text("x", encoding="utf-8")
    misplaced = store.root / "sha256" / "00" / "00"
    misplaced.mkdir(parents=True)
    (misplaced / ("ab" * 32)).write_bytes(b"wrong shard")
    assert list(store.iter_digests()) == [stored.digest]


def test_concurrent_writers_of_same_content(store: LocalArtifactStore) -> None:
    data = os.urandom(256 * 1024)
    results = []
    errors: list[BaseException] = []

    def write() -> None:
        try:
            results.append(store.put_bytes(data))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=write) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert {r.digest for r in results} == {digest_bytes(data)}
    assert sum(r.created for r in results) >= 1
    assert store.read_bytes(digest_bytes(data)) == data
    assert _temp_files(store) == []


def test_remove_stale_uploads(store: LocalArtifactStore) -> None:
    old = store.root / "tmp" / "upload-old"
    new = store.root / "tmp" / "upload-new"
    old.write_bytes(b"x")
    new.write_bytes(b"y")
    two_days_ago = time.time() - 2 * 24 * 3600
    os.utime(old, (two_days_ago, two_days_ago))
    assert store.remove_stale_uploads() == 1
    assert not old.exists()
    assert new.exists()


def test_store_can_be_reopened(tmp_path: Path) -> None:
    first = LocalArtifactStore(tmp_path / "s")
    stored = first.put_bytes(b"persist")
    second = LocalArtifactStore(tmp_path / "s")
    assert second.read_bytes(stored.digest) == b"persist"
