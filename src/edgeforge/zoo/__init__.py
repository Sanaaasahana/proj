"""Curated model zoo: the pinned registry, downloads and I/O contract checks (ADR 0025)."""

from edgeforge.zoo.check import IoContractError, check_io_contract
from edgeforge.zoo.fetch import (
    DownloadError,
    IntegrityError,
    cached_path,
    default_cache_dir,
    fetch_model,
)
from edgeforge.zoo.registry import load_registry

__all__ = [
    "DownloadError",
    "IntegrityError",
    "IoContractError",
    "cached_path",
    "check_io_contract",
    "default_cache_dir",
    "fetch_model",
    "load_registry",
]
