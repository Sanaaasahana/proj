"""Registered hypotheses and frozen protocols are immutable records.

Adding a record means adding its hash here in the same commit. Editing a registered
record fails this test: register a new one that supersedes it instead, and put status
changes in docs/research/hypothesis-status.md.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

RESEARCH = Path(__file__).resolve().parent.parent / "docs" / "research"
HYPOTHESES = RESEARCH / "hypotheses"
PROTOCOLS = RESEARCH / "protocols"
STATUS = RESEARCH / "hypothesis-status.md"

REGISTERED = {
    # The shared rules are part of every registration.
    "hypotheses/README.md": "224ef0cb8884efebd4ba39bf0b318b4851bf1f2624a3336213eddc63b4b1a329",
    "hypotheses/H1-forgepredict.md": (
        "5739fb6eb9a875135a5b3a57ef1974f444a80573d1c1cd224671aaafd2aaabf5"
    ),
    "hypotheses/H2-forgeplan.md": (
        "09ad3301314b185d9e3f2281fafb4cbfe899566fed35e1df4c1c2a01aa157ab5"
    ),
    "hypotheses/H3-forgesearch.md": (
        "5fa2c4848d9eb511e11609535feeab6b71b9e9b2cd54b1dc4c7112ebba8e3ff8"
    ),
    "hypotheses/H4-adaptive-runtime.md": (
        "20268e6e69e02307c0976b3fc6ded47f09056dbfbd867e3f5cd5237b4e4df254"
    ),
    "hypotheses/H5-forgeplan.md": (
        "5abcbf72b8d5dcbcafce160afcf7f0300f21dab56451cdffd5640003f7f93ee4"
    ),
    "hypotheses/H6-forgesearch.md": (
        "c4181bda62bdfd666316baf808b66dc3a53a516f096d91c81c4318fa2646bb29"
    ),
    "hypotheses/H7-adaptive-runtime.md": (
        "7f599b7b106822ea152971b0dd4142cf44129d45653088f390d4121800046c7c"
    ),
    "protocols/P1-H1-forgepredict.md": (
        "ce1d3a8adffaf8e49e83a1a56bbb764c2c328dc72e3f6f105c9dc6094f4f3baa"
    ),
    "protocols/P2-H1-forgepredict.md": (
        "874eac7a972466b14c3aeed4af273cfbaa0119d7b0d0a158f1f309eb800d0ae8"
    ),
}


def _records() -> list[str]:
    files = [*HYPOTHESES.glob("*.md"), *PROTOCOLS.glob("P*.md")]
    return sorted(str(path.relative_to(RESEARCH)).replace("\\", "/") for path in files)


def test_every_record_is_pinned() -> None:
    unpinned = sorted(set(_records()) - set(REGISTERED))
    assert not unpinned, f"add the SHA-256 of these new records to REGISTERED: {unpinned}"


def test_no_registered_record_was_deleted() -> None:
    missing = sorted(set(REGISTERED) - set(_records()))
    assert not missing, f"registered records must never be deleted: {missing}"


@pytest.mark.parametrize("name", sorted(REGISTERED))
def test_registered_record_is_unchanged(name: str) -> None:
    digest = hashlib.sha256((RESEARCH / name).read_bytes()).hexdigest()
    assert digest == REGISTERED[name], (
        f"{name} is a registered record and must not change; "
        "register a new record that supersedes it instead"
    )


def test_status_lists_every_hypothesis() -> None:
    status = STATUS.read_text(encoding="utf-8")
    for path in HYPOTHESES.glob("H*.md"):
        assert f"hypotheses/{path.name}" in status, f"{path.name} has no status row"


@pytest.mark.parametrize("path", sorted(HYPOTHESES.glob("H*.md")), ids=lambda p: p.name)
def test_hypothesis_has_required_sections(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert re.match(r"# H\d+\. ", text)
    assert re.search(r"^- Registered: \d{4}-\d{2}-\d{2}$", text, re.MULTILINE)
    assert re.search(r"^- Supersedes: (none|H\d+ \(.+\))$", text, re.MULTILINE)
    for heading in ("## Question", "## Primary outcomes and success thresholds", "## Analysis"):
        assert heading in text, f"{path.name} lacks {heading}"


def test_superseded_hypotheses_exist_and_are_superseded_once() -> None:
    ids = {path.name.split("-")[0] for path in HYPOTHESES.glob("H*.md")}
    superseded: list[str] = []
    for path in HYPOTHESES.glob("H*.md"):
        match = re.search(r"^- Supersedes: (H\d+) ", path.read_text("utf-8"), re.MULTILINE)
        if match:
            assert match.group(1) in ids, f"{path.name} supersedes unknown {match.group(1)}"
            assert match.group(1) != path.name.split("-")[0]
            superseded.append(match.group(1))
    assert len(superseded) == len(set(superseded)), "a hypothesis is superseded twice"


@pytest.mark.parametrize("path", sorted(PROTOCOLS.glob("P*.md")), ids=lambda p: p.name)
def test_protocol_has_required_sections(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert re.match(r"# P\d+-H\d+\. ", text)
    assert re.search(r"^- Frozen: \d{4}-\d{2}-\d{2}", text, re.MULTILINE)
    hypothesis = re.search(r"^- Hypothesis: \[(H\d+)\]\(\.\./hypotheses/(.+?\.md)\)", text, re.M)
    assert hypothesis, f"{path.name} does not link its hypothesis"
    assert (HYPOTHESES / hypothesis.group(2)).is_file()
    for heading in (
        "## Data",
        "## Workloads",
        "## Devices",
        "## Sample sizes and seeds",
        "## Metrics",
        "## Stopping criteria and failures",
        "## Analysis",
    ):
        assert heading in text, f"{path.name} lacks {heading}"
    assert "exploratory" in text, "every protocol states the exploratory scope"
