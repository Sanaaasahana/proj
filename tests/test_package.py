from __future__ import annotations

import re
from importlib import metadata, resources

import edgeforge


def test_version_is_pep440_release() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", edgeforge.__version__)


def test_installed_metadata_matches_source_version() -> None:
    assert metadata.version("edgeforge") == edgeforge.__version__


def test_package_ships_py_typed_marker() -> None:
    assert resources.files("edgeforge").joinpath("py.typed").is_file()
