"""Downloads are verified by size and SHA-256 before they reach the cache."""

from __future__ import annotations

import hashlib
import io
import os
import urllib.error
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from email.message import Message
from pathlib import Path

import pytest

from edgeforge.contracts.zoo import ModelEntry
from edgeforge.zoo import (
    DownloadError,
    IntegrityError,
    cached_path,
    default_cache_dir,
    fetch_model,
    load_registry,
)
from edgeforge.zoo.fetch import Opener

PAYLOAD = b"not really onnx, but the bytes are what is pinned" * 1000


def _entry(payload: bytes = PAYLOAD) -> ModelEntry:
    base = load_registry().models[0]
    return base.model_copy(
        update={
            "sha256": "sha256:" + hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        }
    )


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, length: str | None = None) -> None:
        super().__init__(body)
        self.status = status
        self._length = str(len(body)) if length is None else length

    def getheader(self, name: str, default: str | None = None, /) -> str | None:
        return self._length if name == "Content-Length" and self._length else default


def _opener(
    body: bytes = PAYLOAD, *, status: int = 200, length: str | None = None
) -> tuple[Opener, list[str]]:
    calls: list[str] = []

    @contextmanager
    def open_url(url: str, timeout_s: float) -> Iterator[FakeResponse]:
        assert timeout_s > 0
        calls.append(url)
        yield FakeResponse(body, status, length)

    return open_url, calls


def _no_partials(directory: Path) -> None:
    assert not [p for p in directory.iterdir() if p.name.endswith(".part")]


def test_downloads_verifies_and_caches(tmp_path: Path) -> None:
    entry = _entry()
    open_url, calls = _opener()
    path = fetch_model(entry, tmp_path, open_url=open_url)
    assert path == cached_path(entry, tmp_path)
    assert path.read_bytes() == PAYLOAD
    assert calls == [str(entry.download_url)]
    # Second call: the cached copy is re-hashed and used, nothing is downloaded.
    assert fetch_model(entry, tmp_path, open_url=open_url) == path
    assert len(calls) == 1
    _no_partials(tmp_path)


def test_corrupt_cache_is_replaced(tmp_path: Path) -> None:
    entry = _entry()
    target = cached_path(entry, tmp_path)
    target.write_bytes(b"x" * len(PAYLOAD))  # right size, wrong bytes
    open_url, calls = _opener()
    assert fetch_model(entry, tmp_path, open_url=open_url).read_bytes() == PAYLOAD
    assert len(calls) == 1


def test_wrong_bytes_are_rejected_and_not_cached(tmp_path: Path) -> None:
    entry = _entry()
    tampered = b"Y" + PAYLOAD[1:]
    open_url, _ = _opener(tampered)
    with pytest.raises(IntegrityError, match="downloaded file has sha256:"):
        fetch_model(entry, tmp_path, open_url=open_url)
    assert not cached_path(entry, tmp_path).exists()
    _no_partials(tmp_path)


def test_oversized_download_stops_early(tmp_path: Path) -> None:
    entry = _entry()
    open_url, _ = _opener(PAYLOAD + b"extra", length="")
    with pytest.raises(IntegrityError, match="larger than the pinned"):
        fetch_model(entry, tmp_path, open_url=open_url)
    _no_partials(tmp_path)


def test_truncated_download_is_rejected(tmp_path: Path) -> None:
    entry = _entry()
    open_url, _ = _opener(PAYLOAD[:-10], length="")
    with pytest.raises(IntegrityError, match=r"stopped at \d+ of \d+ bytes"):
        fetch_model(entry, tmp_path, open_url=open_url)
    _no_partials(tmp_path)


def test_content_length_mismatch_is_rejected_before_download(tmp_path: Path) -> None:
    open_url, _ = _opener(length="12")
    with pytest.raises(IntegrityError, match="server offers 12 bytes"):
        fetch_model(_entry(), tmp_path, open_url=open_url)


def test_http_errors_are_download_errors(tmp_path: Path) -> None:
    open_url, _ = _opener(status=203)
    with pytest.raises(DownloadError, match="answered HTTP 203"):
        fetch_model(_entry(), tmp_path, open_url=open_url)

    def not_found(url: str, timeout_s: float) -> AbstractContextManager[FakeResponse]:
        raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)

    with pytest.raises(DownloadError, match="answered HTTP 404"):
        fetch_model(_entry(), tmp_path, open_url=not_found)

    def offline(url: str, timeout_s: float) -> AbstractContextManager[FakeResponse]:
        raise urllib.error.URLError("Name or service not known")

    with pytest.raises(DownloadError, match="cannot download"):
        fetch_model(_entry(), tmp_path, open_url=offline)
    _no_partials(tmp_path)


def test_unusable_cache_dir_is_a_download_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a directory", encoding="utf-8")
    open_url, _ = _opener()
    with pytest.raises(DownloadError, match="cannot use model cache"):
        fetch_model(_entry(), blocker / "models", open_url=open_url)


def test_default_cache_dir(tmp_path: Path) -> None:
    assert default_cache_dir({"EDGEFORGE_CACHE_DIR": str(tmp_path)}) == tmp_path / "models"
    if os.name == "nt":
        local = default_cache_dir({"LOCALAPPDATA": str(tmp_path)})
        assert local == tmp_path / "EdgeForge" / "cache" / "models"
    else:
        xdg = default_cache_dir({"XDG_CACHE_HOME": str(tmp_path)})
        assert xdg == tmp_path / "edgeforge" / "models"
