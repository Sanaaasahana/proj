"""`edgeforge models list | fetch | check`."""

from __future__ import annotations

from pathlib import Path

import pytest

import edgeforge.zoo
from edgeforge.cli import main
from edgeforge.contracts.zoo import ModelEntry
from edgeforge.zoo import DownloadError, IoContractError


def test_list_prints_every_model(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].split()[:2] == ["ID", "FAMILY"]
    assert [line.split()[0] for line in out[1:]] == [
        "yolox-nano",
        "yolox-tiny",
        "yolox-s",
        "nanodet-plus-m-320",
        "nanodet-plus-m-416",
    ]
    assert "640x640" in out[3]
    assert out[3].split()[-1] == "40.5"


def test_unknown_id_fails_without_downloading(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("must not download")

    monkeypatch.setattr(edgeforge.zoo, "fetch_model", explode)
    assert main(["models", "fetch", "yolox-s", "yolov8n"]) == 1
    assert "unknown model(s) yolov8n" in capsys.readouterr().err


def test_check_reports_each_model_and_fails_if_any_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_fetch(entry: ModelEntry, cache_dir: Path) -> Path:
        assert cache_dir == tmp_path
        if entry.id == "yolox-tiny":
            msg = "yolox-tiny: cannot download"
            raise DownloadError(msg)
        return cache_dir / f"{entry.id}.onnx"

    def fake_check(entry: ModelEntry, path: Path) -> None:
        if entry.id == "yolox-s":
            msg = "yolox-s: the file does not match"
            raise IoContractError(msg)

    monkeypatch.setattr(edgeforge.zoo, "fetch_model", fake_fetch)
    monkeypatch.setattr(edgeforge.zoo, "check_io_contract", fake_check)
    code = main(
        ["models", "check", "yolox-nano", "yolox-tiny", "yolox-s", "--cache-dir", str(tmp_path)]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert f"yolox-nano: ok {tmp_path / 'yolox-nano.onnx'}" in captured.out
    assert "error: yolox-tiny: cannot download" in captured.err
    assert "error: yolox-s: the file does not match" in captured.err


def test_fetch_all_by_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched: list[str] = []

    def fake_fetch(entry: ModelEntry, cache_dir: Path) -> Path:
        fetched.append(entry.id)
        return cache_dir / entry.id

    monkeypatch.setattr(edgeforge.zoo, "fetch_model", fake_fetch)
    assert main(["models", "fetch", "--cache-dir", str(tmp_path)]) == 0
    assert len(fetched) == 5
    assert capsys.readouterr().out.count(": cached ") == 5
