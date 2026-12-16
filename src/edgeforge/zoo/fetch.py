"""Download registry models into a local cache, verified by size and SHA-256.

A cached file is only ever used after its hash has been checked, a download goes to a
temporary file that is renamed into place only once the whole file matches the pinned
size and digest, and a download that grows past the pinned size is stopped at once. A
cached file that no longer matches (a partial copy, disk corruption, a hand edit) is
replaced by a fresh download.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from pathlib import Path
from typing import IO, Final, Protocol

from edgeforge import __version__
from edgeforge.contracts.zoo import ModelEntry

CACHE_ENV: Final = "EDGEFORGE_CACHE_DIR"
CHUNK_BYTES: Final = 1024 * 1024
DEFAULT_TIMEOUT_S: Final = 60.0
HTTP_OK: Final = 200


class DownloadError(RuntimeError):
    """The file could not be downloaded (network, HTTP status, disk)."""


class IntegrityError(RuntimeError):
    """The bytes downloaded are not the pinned file."""


class Response(Protocol):
    """The parts of an HTTP response the downloader uses."""

    status: int

    def read(self, amt: int, /) -> bytes: ...

    def getheader(self, name: str, default: str | None = None, /) -> str | None: ...


Opener = Callable[[str, float], AbstractContextManager[Response]]
"""Opens a URL with a timeout in seconds; the default uses urllib (honours HTTPS_PROXY)."""


def _urllib_open(url: str, timeout_s: float) -> AbstractContextManager[Response]:
    request = urllib.request.Request(url, headers={"User-Agent": f"edgeforge/{__version__}"})  # noqa: S310 - the registry only allows https URLs
    response: AbstractContextManager[Response] = urllib.request.urlopen(  # noqa: S310
        request, timeout=timeout_s
    )
    return response


def default_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    """Where downloaded models live.

    ``EDGEFORGE_CACHE_DIR`` wins when set (models go in its ``models`` folder). Otherwise
    ``%LOCALAPPDATA%\\EdgeForge\\cache\\models`` on Windows and
    ``$XDG_CACHE_HOME/edgeforge/models`` (default ``~/.cache``) elsewhere.
    """
    env = os.environ if environ is None else environ
    if override := env.get(CACHE_ENV):
        return Path(override).expanduser() / "models"
    if sys.platform == "win32":
        local = env.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return base / "EdgeForge" / "cache" / "models"
    cache = env.get("XDG_CACHE_HOME")
    base = Path(cache) if cache else Path.home() / ".cache"
    return base / "edgeforge" / "models"


def cached_path(entry: ModelEntry, cache_dir: Path) -> Path:
    """The file name a model is cached under: its id plus the start of its hash."""
    return cache_dir / f"{entry.id}-{entry.sha256.removeprefix('sha256:')[:16]}.onnx"


def _file_matches(path: Path, entry: ModelEntry) -> bool:
    if path.stat().st_size != entry.size_bytes:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest() == entry.sha256


def fetch_model(
    entry: ModelEntry,
    cache_dir: Path,
    *,
    open_url: Opener = _urllib_open,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Path:
    """Return the verified local copy of ``entry``, downloading it if needed."""
    target = cached_path(entry, cache_dir)
    try:
        if target.is_file():
            if _file_matches(target, entry):
                return target
            target.unlink()
        cache_dir.mkdir(parents=True, exist_ok=True)
        handle, temp_name = tempfile.mkstemp(dir=cache_dir, prefix=f".{entry.id}-", suffix=".part")
    except OSError as exc:
        msg = f"cannot use model cache {cache_dir}: {exc}"
        raise DownloadError(msg) from exc
    temp = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as out:
            _download(entry, out, open_url, timeout_s)
        temp.replace(target)
    except OSError as exc:
        msg = f"cannot write {entry.id} into {cache_dir}: {exc}"
        raise DownloadError(msg) from exc
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()
    return target


def _download(entry: ModelEntry, out: IO[bytes], open_url: Opener, timeout_s: float) -> None:
    url = str(entry.download_url)
    digest = hashlib.sha256()
    received = 0
    try:
        with open_url(url, timeout_s) as response:
            if response.status != HTTP_OK:
                msg = f"{entry.id}: {url} answered HTTP {response.status}"
                raise DownloadError(msg)
            length = response.getheader("Content-Length")
            offered = int(length) if length is not None and length.strip().isdigit() else None
            if offered is not None and offered != entry.size_bytes:
                msg = (
                    f"{entry.id}: server offers {offered} bytes, but the pinned "
                    f"file is {entry.size_bytes} bytes"
                )
                raise IntegrityError(msg)
            while chunk := response.read(CHUNK_BYTES):
                received += len(chunk)
                if received > entry.size_bytes:
                    msg = f"{entry.id}: download is larger than the pinned {entry.size_bytes} bytes"
                    raise IntegrityError(msg)
                digest.update(chunk)
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        msg = f"{entry.id}: {url} answered HTTP {exc.code}"
        raise DownloadError(msg) from exc
    except (urllib.error.URLError, OSError) as exc:  # includes timeouts, TLS, disk full
        msg = f"{entry.id}: cannot download {url}: {exc}"
        raise DownloadError(msg) from exc
    if received != entry.size_bytes:
        msg = f"{entry.id}: download stopped at {received} of {entry.size_bytes} bytes"
        raise IntegrityError(msg)
    actual = "sha256:" + digest.hexdigest()
    if actual != entry.sha256:
        msg = f"{entry.id}: downloaded file has {actual}, but the pinned hash is {entry.sha256}"
        raise IntegrityError(msg)
