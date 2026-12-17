"""Child-process side of the job runner. Not part of the public API.

Invoked as ``python -m edgeforge.runner._child <spec.json>``. Reads the spec, imports
the target callable, calls it with the payload, and writes a report to the result path
given in the spec. The report is written to a temporary file and renamed, so the parent
never reads a half-written report. Anything printed by the task goes to stdout or
stderr, never into the report.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast


def vm_hwm_bytes(status_text: str) -> int | None:
    """The ``VmHWM`` line of ``/proc/<pid>/status`` in bytes; None when absent."""
    for line in status_text.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) == 3 and parts[1].isdigit() and parts[2] == "kB":  # noqa: PLR2004
                return int(parts[1]) * 1024
            return None
    return None


def _peak_rss_bytes() -> int | None:
    """This process's own peak resident memory, where the OS reports it.

    On Linux this is ``VmHWM``, the high-water mark of the current address space. Not
    ``ru_maxrss``: Linux carries that across ``exec`` from the process that forked the
    child, so a child of a large parent would report the parent's size.
    """
    current = sys.platform  # a variable, so mypy checks the branches below on Linux too
    try:
        if sys.platform == "win32":
            import psutil  # noqa: PLC0415

            return int(psutil.Process().memory_info().peak_wset)
        if current.startswith("linux"):
            return vm_hwm_bytes(Path("/proc/self/status").read_text(encoding="ascii"))
        import resource  # noqa: PLC0415

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes, the BSDs KiB.
        return int(peak) if current == "darwin" else int(peak) * 1024
    except Exception:
        return None


def _write_report(path: Path, report: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def _error_report(error_type: str, message: str, tb: str | None = None) -> dict[str, Any]:
    return {"ok": False, "error": {"type": error_type, "message": message, "traceback": tb}}


def _load_target(target: str) -> Callable[[object], object]:
    module_name, sep, attribute = target.partition(":")
    if not sep or not module_name or not attribute:
        msg = f"target must look like 'package.module:function', got {target!r}"
        raise ValueError(msg)
    obj: Any = importlib.import_module(module_name)
    for part in attribute.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        msg = f"target {target!r} is not callable"
        raise TypeError(msg)
    return cast("Callable[[object], object]", obj)


def main(argv: list[str]) -> int:
    """Run the task described by ``argv[1]`` and write its report."""
    if len(argv) != 2:  # noqa: PLR2004
        print("usage: python -m edgeforge.runner._child SPEC_JSON", file=sys.stderr)
        return 2
    spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    result_path = Path(spec["result_path"])
    report: dict[str, Any]
    try:
        func = _load_target(spec["target"])
        value = func(spec["payload"])
    except BaseException as exc:
        report = _error_report(type(exc).__name__, str(exc), traceback.format_exc())
    else:
        try:
            # Encode here, so a bad return value is the task's failure, not a crash.
            report = {"ok": True, "result": json.loads(json.dumps(value, allow_nan=False))}
        except (TypeError, ValueError, RecursionError) as exc:
            report = _error_report("ResultNotSerializable", f"task result is not JSON: {exc}")
    report["peak_rss_bytes"] = _peak_rss_bytes()
    _write_report(result_path, report)
    sys.stdout.flush()
    sys.stderr.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
