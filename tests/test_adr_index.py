"""Keep docs/adr consistent: numbering, required sections and the README index."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ADR_DIR = Path(__file__).resolve().parent.parent / "docs" / "adr"
ADR_FILE = re.compile(r"^(\d{4})-[a-z0-9]+(?:-[a-z0-9]+)*\.md$")
TITLE = re.compile(r"^# (\d{4})\. (\S.*)$")
STATUS = re.compile(
    r"^- Status: (Proposed|Accepted|Rejected|Deprecated|Superseded by \d{4})$", re.MULTILINE
)
DATE = re.compile(r"^- Date: \d{4}-\d{2}-\d{2}$", re.MULTILINE)
REQUIRED_SECTIONS = (
    "## Context",
    "## Decision",
    "## Consequences",
    "## Alternatives considered",
    "## Revisit when",
)
INDEX_ROW = re.compile(r"^\| \[(\d{4})\]\(([^)]+)\) \| (.+?) \| (.+?) \|$", re.MULTILINE)


def _adr_files() -> list[Path]:
    return sorted(p for p in ADR_DIR.glob("*.md") if ADR_FILE.match(p.name))


def _records() -> list[Path]:
    return [p for p in _adr_files() if not p.name.startswith("0000-")]


def test_adr_directory_has_records() -> None:
    assert _records(), "no ADRs found"


def test_every_markdown_file_is_an_adr_or_the_readme() -> None:
    stray = [
        p.name for p in ADR_DIR.glob("*.md") if p.name != "README.md" and not ADR_FILE.match(p.name)
    ]
    assert not stray, f"ADR files must be named NNNN-lowercase-title.md: {stray}"


def test_numbers_are_unique_and_contiguous() -> None:
    numbers = [int(ADR_FILE.match(p.name).group(1)) for p in _records()]  # type: ignore[union-attr]
    assert numbers == list(range(1, len(numbers) + 1))


@pytest.mark.parametrize("path", _records(), ids=lambda p: p.name)
def test_adr_has_title_status_date_and_sections(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    title = TITLE.match(text.splitlines()[0])
    assert title, "first line must be '# NNNN. Title'"
    assert title.group(1) == path.name[:4], "title number must match file name"
    assert STATUS.search(text), "missing or invalid '- Status:' line"
    assert DATE.search(text), "missing or invalid '- Date:' line"
    positions = [text.find(section) for section in REQUIRED_SECTIONS]
    assert all(pos >= 0 for pos in positions), "missing a required section"
    assert positions == sorted(positions), "sections out of order"


def test_readme_index_matches_records() -> None:
    index = {
        m.group(1): (m.group(2), m.group(3), m.group(4))
        for m in INDEX_ROW.finditer((ADR_DIR / "README.md").read_text(encoding="utf-8"))
    }
    expected = {}
    for path in _records():
        text = path.read_text(encoding="utf-8")
        title = TITLE.match(text.splitlines()[0])
        status = STATUS.search(text)
        assert title
        assert status
        expected[path.name[:4]] = (path.name, title.group(2), status.group(1))
    assert index == expected


def test_cross_references_point_to_existing_adrs() -> None:
    existing = {p.name[:4] for p in _records()}
    for path in _records():
        for ref in re.findall(r"ADR (\d{4})", path.read_text(encoding="utf-8")):
            assert ref in existing, f"{path.name} refers to missing ADR {ref}"
