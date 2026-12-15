from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from edgeforge import __version__
from edgeforge.agent.identity import MACHINE_ID_FILE
from edgeforge.cli import main
from edgeforge.contracts.agent import DeviceFingerprint


def test_version_flag_prints_version_and_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.startswith(f"edgeforge {__version__} (Python ")


def test_no_arguments_prints_help_and_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
    assert "usage: edgeforge" in capsys.readouterr().err


def test_unknown_argument_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--no-such-flag"])
    assert excinfo.value.code == 2


def test_module_entry_point_runs() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "edgeforge", "--version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.startswith(f"edgeforge {__version__}")


def test_device_discover_prints_fingerprint_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["device", "discover", "--home", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    fingerprint = DeviceFingerprint.model_validate(report["fingerprint"])
    stored = (tmp_path / MACHINE_ID_FILE).read_text(encoding="ascii").strip()
    assert str(fingerprint.machine_id) == stored
    assert set(report) == {"fingerprint", "board", "pci", "usb", "warnings"}


def test_device_discover_with_microbenchmarks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["device", "discover", "--home", str(tmp_path), "--bench"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [m["name"] for m in report["microbenchmarks"]] == ["matmul_f32", "memory_copy"]
    assert all(m["median"] > 0 for m in report["microbenchmarks"])


def test_device_discover_refuses_a_corrupt_machine_id(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / MACHINE_ID_FILE).write_text("garbage", encoding="ascii")
    assert main(["device", "discover", "--home", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "does not hold a UUID" in captured.err


def test_device_without_action_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["device"]) == 2
    assert "usage: edgeforge" in capsys.readouterr().err
