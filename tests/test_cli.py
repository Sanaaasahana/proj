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
from edgeforge.contracts.benchmark import BenchmarkResult
from edgeforge.contracts.io import dump_document, load_file
from tests.benchmark.models import manifest_for, relu_model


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


def test_device_discover_writes_the_file_predict_reads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from edgeforge.predict.devices import load_profile  # noqa: PLC0415

    out = tmp_path / "fingerprints" / "fp-1.json"
    assert main(["device", "discover", "--home", str(tmp_path), "--bench", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert out.read_text(encoding="utf-8") == printed
    profile = load_profile("this-machine", [out])
    assert profile.matmul_gflops > 0
    blocked = tmp_path / "file"
    blocked.write_text("", encoding="utf-8")
    assert main(["device", "discover", "--home", str(tmp_path), "--out", str(blocked / "x")]) == 1
    assert "cannot write" in capsys.readouterr().err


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


def test_bench_run_prints_and_writes_the_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(dump_document(manifest_for(model), "yaml"), encoding="utf-8")
    out = tmp_path / "result.json"
    assert main(["bench", "run", str(manifest), str(model), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    result = load_file(BenchmarkResult, out)
    assert json.loads(printed) == json.loads(out.read_text(encoding="utf-8"))
    assert result.manifest_hash == manifest_for(model).conditions_hash()


def test_bench_run_reports_an_unsupported_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = relu_model(tmp_path / "m.onnx")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(dump_document(manifest_for(model, concurrency=4), "json"), encoding="utf-8")
    assert main(["bench", "run", str(manifest), str(model)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "concurrency 4 is not supported yet" in captured.err


def test_bench_run_reports_a_missing_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["bench", "run", str(tmp_path / "none.yaml"), str(tmp_path / "m.onnx")]) == 1
    assert capsys.readouterr().err.startswith("error: ")


def test_local_mode_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = str(tmp_path / "jobs.db")
    store = str(tmp_path / "store")
    model = relu_model(tmp_path / "m.onnx")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(dump_document(manifest_for(model), "yaml"), encoding="utf-8")

    assert main(["db", "upgrade", "--db", db]) == 0
    capsys.readouterr()
    args = ["jobs", "submit", "--db", db, "--store", store, str(manifest), str(model)]
    assert main(args) == 0
    job_id = capsys.readouterr().out.strip()
    home = str(tmp_path / "agent")
    assert main(["agent", "run", "--db", db, "--store", store, "--home", home, "--once"]) == 0
    capsys.readouterr()
    assert main(["jobs", "show", "--db", db, job_id]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["status"] == "succeeded"
    assert shown["attempts"] == 1
    assert shown["report"]["report"]["outcome"] == "succeeded"


def test_jobs_show_unknown_job(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = str(tmp_path / "jobs.db")
    assert main(["db", "upgrade", "--db", db]) == 0
    assert main(["jobs", "show", "--db", db, "00000000-0000-4000-8000-000000000000"]) == 1
    assert "no job" in capsys.readouterr().err


def test_jobs_submit_with_the_wrong_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = str(tmp_path / "jobs.db")
    model = relu_model(tmp_path / "m.onnx")
    other = relu_model(tmp_path / "o.onnx", ["N", 3, 8, 9])
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(dump_document(manifest_for(model), "yaml"), encoding="utf-8")
    assert main(["db", "upgrade", "--db", db]) == 0
    store = str(tmp_path / "store")
    assert main(["jobs", "submit", "--db", db, "--store", store, str(manifest), str(other)]) == 1
    assert "but the manifest names" in capsys.readouterr().err
