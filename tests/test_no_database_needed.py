"""Measurement commands must work where SQLAlchemy cannot load.

Windows Smart App Control can block SQLAlchemy's compiled modules. Only commands that
use the job database may import it, so the gate, benchmarks and checks keep working.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from edgeforge.contracts.io import dump_document
from tests.benchmark.models import manifest_for, relu_model

BLOCK = (
    "import sys\n"
    "class _Blocker:\n"
    "    def find_spec(self, name, path=None, target=None):\n"
    "        if name == 'sqlalchemy' or name.startswith('sqlalchemy.'):\n"
    "            raise ImportError('DLL load failed: blocked by policy (test)', name=name)\n"
    "        return None\n"
    "sys.meta_path.insert(0, _Blocker())\n"
)
MODULES = (
    "edgeforge.cli",
    "edgeforge.cli_profile",
    "edgeforge.cli_experiment",
    "edgeforge.research.collect",
    "edgeforge.research.environment",
    "edgeforge.cli_predict",
    "edgeforge.predict.analysis",
    "edgeforge.predict.explore",
    "edgeforge.cli_runtime",
    "edgeforge.runtime.adapt",
    "edgeforge.gate",
    "edgeforge.profile",
    "edgeforge.plan",
    "edgeforge.benchmark.run",
    "edgeforge.runner._child",
    "edgeforge.backends.onnxruntime",
    "edgeforge.backends.openvino",
    "edgeforge.backends.onnxruntime_gpu",
    "edgeforge.backends.conformance",
    "edgeforge.agent.access",
    "edgeforge.agent.hardware_status",
    "edgeforge.quantize",
    "edgeforge.calibration",
    "edgeforge.doctor",
    "edgeforge.eval.coco_run",
)


def _run_blocked(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-c", BLOCK + code],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=300,
        check=False,
    )


def test_measurement_modules_import_without_sqlalchemy(tmp_path: Path) -> None:
    code = (
        "import importlib\n"
        f"for name in {MODULES!r}:\n"
        "    importlib.import_module(name)\n"
        "assert not any(m == 'sqlalchemy' or m.startswith('sqlalchemy.') for m in sys.modules)\n"
        "print('ok')\n"
    )
    done = _run_blocked(code, tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_bench_run_works_without_sqlalchemy(tmp_path: Path) -> None:
    model = relu_model(tmp_path / "relu.onnx")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(dump_document(manifest_for(model), "json"), encoding="utf-8")
    code = (
        "from edgeforge.cli import main\n"
        f"raise SystemExit(main(['bench', 'run', {str(manifest)!r}, {str(model)!r}]))\n"
    )
    done = _run_blocked(code, tmp_path)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["kind"] == "measured"


def test_database_commands_say_what_is_wrong(tmp_path: Path) -> None:
    code = (
        "from edgeforge.cli import main\n"
        f"raise SystemExit(main(['db', 'upgrade', '--db', {str(tmp_path / 'x.db')!r}]))\n"
    )
    done = _run_blocked(code, tmp_path)
    assert done.returncode == 1
    assert "SQLAlchemy" in done.stderr
    assert "DISABLE_SQLALCHEMY_CEXT" in done.stderr
