"""In-process tests of the child entry point, so its logic is covered directly."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from edgeforge.runner import _child

TASKS_DIR = str(Path(__file__).resolve().parent)


@pytest.fixture(autouse=True)
def _tasks_importable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(TASKS_DIR)


def _run(tmp_path: Path, target: str, payload: object = None) -> dict[str, object]:
    result = tmp_path / "result.json"
    spec = tmp_path / "spec.json"
    spec.write_text(
        json.dumps({"target": target, "payload": payload, "result_path": str(result)}),
        encoding="utf-8",
    )
    assert _child.main(["_child", str(spec)]) == 0
    assert not (tmp_path / "result.json.tmp").exists()
    report: dict[str, object] = json.loads(result.read_text(encoding="utf-8"))
    return report


def test_success_report(tmp_path: Path) -> None:
    report = _run(tmp_path, "edgeforge_test_tasks:echo", [1, "a"])
    assert report["ok"] is True
    assert isinstance(report["result"], dict)
    assert report["result"]["echo"] == [1, "a"]
    if sys.platform != "darwin":
        assert isinstance(report["peak_rss_bytes"], int)


def test_error_report(tmp_path: Path) -> None:
    report = _run(tmp_path, "edgeforge_test_tasks:raise_error", 7)
    assert report["ok"] is False
    assert report["error"] == {
        "type": "RuntimeError",
        "message": "boom: 7",
        "traceback": report["error"]["traceback"],  # type: ignore[index]
    }


def test_unserialisable_result_report(tmp_path: Path) -> None:
    report = _run(tmp_path, "edgeforge_test_tasks:return_nan")
    assert report["ok"] is False
    assert report["error"]["type"] == "ResultNotSerializable"  # type: ignore[index]


def test_nested_attribute_target(tmp_path: Path) -> None:
    report = _run(tmp_path, "json:JSONDecoder.decode")
    # JSONDecoder.decode is an unbound method; calling it with one argument fails cleanly.
    assert report["ok"] is False


def test_wrong_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    assert _child.main(["_child"]) == 2
    assert "usage" in capsys.readouterr().err


def test_vm_hwm_parsing() -> None:
    status = "Name:\tpython\nVmPeak:\t  20000 kB\nVmHWM:\t   11996 kB\nVmRSS:\t 9000 kB\n"
    assert _child.vm_hwm_bytes(status) == 11996 * 1024
    assert _child.vm_hwm_bytes("Name:\tpython\n") is None
    assert _child.vm_hwm_bytes("VmHWM:\t garbage\n") is None
