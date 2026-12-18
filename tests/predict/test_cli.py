"""Loading collected data and the ``predict evaluate`` command (ADR 0040)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import Engine

from edgeforge.cli import main
from edgeforge.contracts.benchmark import Metric
from edgeforge.db import make_engine, sqlite_url, upgrade
from edgeforge.db.devices import DeviceRegistry
from edgeforge.db.experiments import ExperimentStore
from edgeforge.db.results import ResultStore
from edgeforge.predict.dataset import DatasetError, load_examples
from edgeforge.research.attempts import Attempt, AttemptRole, AttemptStatus
from edgeforge.research.collect import P2_H1
from edgeforge.research.configurations import Configuration
from tests.benchmark.models import manifest_for, relu_model
from tests.db.test_devices import _fingerprint
from tests.db.test_results import _result, _stored
from tests.predict.test_model import _discovery


def _store_variant(engine: Engine, tmp_path: Path, *, used: bool, threads: int = 1) -> None:
    fingerprint = _fingerprint()
    device_id = DeviceRegistry(engine).register(fingerprint, name="pi")
    manifest = manifest_for(
        relu_model(tmp_path / f"relu{threads}.onnx"), runtime={"threads": threads}
    )
    result_id = ResultStore(engine).add(
        manifest, _result(manifest, 4.0), _stored(manifest), device_id=device_id
    )
    configuration = Configuration("yolox-nano", "onnxruntime", "CPU", "fp32", threads)
    ExperimentStore(engine).add(
        Attempt(
            protocol="P2-H1",
            protocol_hash=P2_H1.sha256,
            device_name="raspberry-pi",
            device_id=device_id,
            fingerprint_id=fingerprint.fingerprint_id,
            configuration_key=configuration.key,
            model="yolox-nano",
            backend="onnxruntime",
            runtime_version=manifest.runtime.version,
            role=AttemptRole.INITIAL,
            status=AttemptStatus.MEASURED,
            result_id=result_id,
            used=used,
        )
    )


@pytest.fixture
def engine(tmp_path: Path) -> Engine:
    created = make_engine(sqlite_url(tmp_path / "db.sqlite"))
    upgrade(created)
    return created


def test_only_used_attempts_become_examples(engine: Engine, tmp_path: Path) -> None:
    _store_variant(engine, tmp_path, used=False, threads=1)
    _store_variant(engine, tmp_path, used=True, threads=2)
    (example,) = load_examples(ExperimentStore(engine), ResultStore(engine), "P2-H1")
    assert example.configuration.threads == 2
    assert example.device == "raspberry-pi"
    assert example.values == {Metric.LATENCY_MS_P50: 4.0, Metric.PEAK_RSS_MB: 4.0}
    _store_variant(engine, tmp_path, used=True, threads=2)
    with pytest.raises(DatasetError, match="two used attempts"):
        load_examples(ExperimentStore(engine), ResultStore(engine), "P2-H1")


def test_evaluate_reports_input_problems(
    engine: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    discovery = tmp_path / "pi.json"
    discovery.write_text(json.dumps(_discovery(25.0, 4.0)), encoding="utf-8")
    db = str(tmp_path / "db.sqlite")
    assert (
        main(["predict", "evaluate", "P2-H1", "--db", db, "--device", f"raspberry-pi={discovery}"])
        == 1
    )
    assert "no settled P2-H1 variants" in capsys.readouterr().err
    assert (
        main(["predict", "evaluate", "P1-H1", "--db", db, "--device", f"raspberry-pi={discovery}"])
        == 1
    )
    assert "superseded by P2-H1" in capsys.readouterr().err
    assert main(["predict", "evaluate", "P2-H1", "--db", db, "--device", "raspberry-pi"]) == 1
    assert "NAME=FILE" in capsys.readouterr().err
    twice = f"raspberry-pi={discovery}"
    assert (
        main(["predict", "evaluate", "P2-H1", "--db", db, "--device", twice, "--device", twice])
        == 1
    )
    assert "given twice" in capsys.readouterr().err


def test_export_round_trips_and_is_checked(
    engine: Engine, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from edgeforge.predict.dataset import read_export  # noqa: PLC0415

    _store_variant(engine, tmp_path, used=True, threads=2)
    out = tmp_path / "out" / "p2-h1.json"
    db = str(tmp_path / "db.sqlite")
    assert main(["predict", "export", "P2-H1", "--db", db, "--out", str(out)]) == 0
    assert "exported 1 variants of P2-H1 (raspberry-pi)" in capsys.readouterr().out
    document = json.loads(out.read_text(encoding="utf-8"))
    from_db = load_examples(ExperimentStore(engine), ResultStore(engine), "P2-H1")
    assert read_export(document, "P2-H1", P2_H1.sha256) == from_db

    with pytest.raises(DatasetError, match="not P2-H1"):
        read_export({**document, "protocol_hash": "sha256:" + "0" * 64}, "P2-H1", P2_H1.sha256)
    with pytest.raises(DatasetError, match="version"):
        read_export({**document, "export_version": 9}, "P2-H1", P2_H1.sha256)
    tampered = json.loads(json.dumps(document))
    tampered["examples"][0]["threads"] = 4
    with pytest.raises(DatasetError, match="configuration key"):
        read_export(tampered, "P2-H1", P2_H1.sha256)
    doubled = {**document, "examples": document["examples"] * 2}
    with pytest.raises(DatasetError, match="twice"):
        read_export(doubled, "P2-H1", P2_H1.sha256)

    discovery = tmp_path / "pi.json"
    discovery.write_text(json.dumps(_discovery(25.0, 4.0)), encoding="utf-8")
    args = ["predict", "evaluate", "P2-H1", "--examples", str(out)]
    args += ["--device", f"raspberry-pi={discovery}", "--exploratory-within-device", "raspberry-pi"]
    assert main(args) == 0  # read from the export, without the database
    assert capsys.readouterr().out.startswith("EXPLORATORY: not a registered P2-H1 analysis")
    with pytest.raises(SystemExit):  # one source only: argparse refuses both
        main([*args[:3], "--db", db, "--examples", str(out)])
