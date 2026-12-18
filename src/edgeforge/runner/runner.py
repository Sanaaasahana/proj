"""Run one task in a child process with wall-clock and memory limits.

The parent starts ``python -m edgeforge.runner._child`` in a fresh temporary working
directory with a minimal environment, then watches it: every ``poll_interval_s`` it sums
the resident memory of the child and all its descendants. If the sum passes the memory
limit, or the wall-clock limit passes, the whole process tree is killed and the run ends
with a structured :class:`~edgeforge.runner.outcome.RunOutcome` saying why.

Memory is enforced by sampling rather than by an OS limit because the same code must
work on Linux and Windows, and because address-space limits (``RLIMIT_AS``) reject
runtimes that reserve large virtual ranges without using them. The cost is that a task
allocating very fast can overshoot the limit by what it allocates within one poll
interval before it is killed. Job containers (ADR 0013) add a hard limit on top later.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import psutil

from edgeforge.runner.outcome import RunOutcome, RunStatus, TaskError

log = logging.getLogger(__name__)
CLEANUP_ATTEMPTS: Final = 8
"""Tries to remove a run's folder; Windows releases a killed process's handles late."""
ORPHAN_SWEEPS: Final = 3

MAX_REPORT_BYTES: Final = 16 * 1024 * 1024
"""A task result larger than this is rejected; results are summaries, not data."""

OUTPUT_TAIL_BYTES: Final = 64 * 1024
"""How much of the end of stdout and stderr is kept in the outcome."""

_PASSTHROUGH_ENV: Final = (
    # Needed for the interpreter and the OS to work at all.
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
)


@dataclass(frozen=True)
class Limits:
    """Resource limits for one run."""

    timeout_s: float
    """Wall-clock limit from launch, in seconds."""
    memory_bytes: int
    """Limit on the summed resident memory of the child process tree."""
    poll_interval_s: float = 0.02
    """How often memory and liveness are checked."""
    kill_grace_s: float = 2.0
    """After a limit is hit, how long to wait for a graceful exit before force-killing."""

    def __post_init__(self) -> None:
        if not self.timeout_s > 0:
            msg = f"timeout_s must be positive, got {self.timeout_s}"
            raise ValueError(msg)
        if self.memory_bytes <= 0:
            msg = f"memory_bytes must be positive, got {self.memory_bytes}"
            raise ValueError(msg)
        if not 0 < self.poll_interval_s <= self.timeout_s:
            msg = "poll_interval_s must be positive and no longer than timeout_s"
            raise ValueError(msg)
        if self.kill_grace_s < 0:
            msg = f"kill_grace_s must not be negative, got {self.kill_grace_s}"
            raise ValueError(msg)


@dataclass(frozen=True)
class TaskSpec:
    """What to run: an importable callable and its JSON payload."""

    target: str
    """``package.module:function``; the function takes the payload and returns JSON data."""
    payload: Any = None
    extra_env: Mapping[str, str] = field(default_factory=dict)
    """Variables added to the minimal child environment. Never put secrets here."""
    python_path: tuple[Path, ...] = ()
    """Extra import roots for the child, for targets outside installed packages."""


def _child_env(spec: TaskSpec) -> dict[str, str]:
    env = {key: os.environ[key] for key in _PASSTHROUGH_ENV if key in os.environ}
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if spec.python_path:
        env["PYTHONPATH"] = os.pathsep.join(str(p.resolve()) for p in spec.python_path)
    env.update(spec.extra_env)
    return env


def _tree_rss(process: psutil.Process) -> int:
    """Summed resident memory of a process and its descendants; 0 if it is gone."""
    total = 0
    try:
        members = [process, *process.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return 0
    for member in members:
        try:
            total += member.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return total


def _descendants(process: psutil.Process) -> list[psutil.Process]:
    try:
        return process.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return []


def _orphans(parents: set[int], since: float) -> list[psutil.Process]:
    """Processes started since ``since`` (epoch seconds) whose parent is in ``parents``.

    Catches a grandchild created while its parent was being killed: on Windows a venv's
    python.exe is a launcher that starts the real interpreter, and a child the scan
    missed keeps running, holding the run folder open, once its parent is gone.
    """
    found = []
    for process in psutil.process_iter(["ppid", "create_time"]):
        info = process.info
        if info.get("ppid") in parents and (info.get("create_time") or 0) >= since - 1:
            found.append(process)
    return found


def _kill_tree(
    popen: subprocess.Popen[bytes],
    known: Iterable[psutil.Process],
    grace: float,
    since: float = 0.0,
) -> None:
    """Terminate the child and every descendant seen, then force-kill survivors; then
    sweep for processes those started while being killed (:func:`_orphans`)."""
    killed = _terminate(popen, known, grace)
    for _ in range(ORPHAN_SWEEPS):
        orphans = [p for p in _orphans(killed, since) if p.pid not in killed]
        if not orphans:
            break
        killed |= {p.pid for p in orphans}
        for orphan in orphans:
            with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                orphan.kill()
        psutil.wait_procs(orphans, timeout=grace)


def _terminate(
    popen: subprocess.Popen[bytes], known: Iterable[psutil.Process], grace: float
) -> set[int]:
    """Terminate, then kill, the child and its descendants; the pids handled."""
    try:
        root = psutil.Process(popen.pid)
        members = [root, *_descendants(root)]
    except psutil.NoSuchProcess:
        members = []
    # Include descendants seen earlier whose parent has already exited (orphans).
    seen = {p.pid for p in members}
    members.extend(p for p in known if p.pid not in seen)
    for member in members:
        try:
            member.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    _, alive = psutil.wait_procs(members, timeout=grace)
    for member in alive:
        try:
            member.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    psutil.wait_procs(alive, timeout=grace)
    try:
        popen.wait(timeout=grace)
    except subprocess.TimeoutExpired:  # pragma: no cover - kill() above should prevent it
        popen.kill()
        popen.wait()
    return {popen.pid, *(p.pid for p in members)}


@contextlib.contextmanager
def _work_dir() -> Iterator[Path]:
    """A fresh run folder, removed afterwards with retries (Windows frees handles late).

    If it still cannot be removed, the folder is left and a warning names it, rather
    than turning the task's outcome into a runner error.
    """
    path = Path(tempfile.mkdtemp(prefix="edgeforge-run-"))
    try:
        yield path
    finally:
        delay = 0.05
        for attempt in range(CLEANUP_ATTEMPTS):
            try:
                shutil.rmtree(path)
                break
            except FileNotFoundError:
                break
            except OSError as exc:
                if attempt == CLEANUP_ATTEMPTS - 1:
                    log.warning("could not remove run folder %s: %s", path, exc)
                    break
                time.sleep(delay)
                delay = min(delay * 2, 1.0)


def _tail(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - OUTPUT_TAIL_BYTES))
            data = handle.read()
    except OSError:
        return ""
    # Normalise Windows line endings so tails read the same on every platform.
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return text if size <= OUTPUT_TAIL_BYTES else "[...truncated...]\n" + text


def _read_report(path: Path) -> tuple[dict[str, Any] | None, TaskError | None]:
    """Return the child's report, or an error explaining why it is unusable."""
    if not path.is_file():
        return None, None
    size = path.stat().st_size
    if size > MAX_REPORT_BYTES:
        return None, TaskError(
            type="ResultTooLarge",
            message=f"task result is {size} bytes; the limit is {MAX_REPORT_BYTES}",
        )
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, TaskError(type="CorruptReport", message=f"unreadable task report: {exc}")
    if not isinstance(report, dict) or not isinstance(report.get("ok"), bool):
        return None, TaskError(type="CorruptReport", message="task report has the wrong shape")
    return report, None


def run_task(spec: TaskSpec, limits: Limits) -> RunOutcome:
    """Run ``spec`` in a child process under ``limits`` and describe how it ended.

    Never raises for anything the task does; problems on the runner's side (for example
    an unwritable temporary directory) still raise, since they are not the task's fault.
    """
    with _work_dir() as work:
        spec_path = work / "spec.json"
        result_path = work / "result.json"
        stdout_path = work / "stdout.log"
        stderr_path = work / "stderr.log"
        try:
            spec_text = json.dumps(
                {"target": spec.target, "payload": spec.payload, "result_path": str(result_path)},
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            msg = f"payload must be JSON-serialisable: {exc}"
            raise ValueError(msg) from exc
        spec_path.write_text(spec_text, encoding="utf-8")
        job_dir = work / "cwd"
        job_dir.mkdir()

        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            creationflags = 0
        start = time.monotonic()
        started_at = time.time()
        with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
            try:
                popen = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                    [sys.executable, "-m", "edgeforge.runner._child", str(spec_path)],
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    cwd=job_dir,
                    env=_child_env(spec),
                    start_new_session=sys.platform != "win32",
                    creationflags=creationflags,
                )
            except OSError as exc:
                return RunOutcome(
                    status=RunStatus.LAUNCH_FAILED,
                    error=TaskError(type=type(exc).__name__, message=str(exc)),
                    duration_s=time.monotonic() - start,
                )
            status, limit_error, peak = _watch(popen, limits, start, started_at)

        duration = time.monotonic() - start
        stdout_tail, stderr_tail = _tail(stdout_path), _tail(stderr_path)
        exit_code = popen.returncode
        report, report_error = _read_report(result_path)

    if report is not None and isinstance(report.get("peak_rss_bytes"), int):
        peak = max(peak, report["peak_rss_bytes"])
    common: dict[str, Any] = {
        "exit_code": exit_code,
        "duration_s": duration,
        "peak_rss_bytes": peak or None,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }

    if status is not None:
        return RunOutcome(status=status, error=limit_error, **common)
    if report_error is not None:
        return RunOutcome(status=RunStatus.FAILED, error=report_error, **common)
    if report is None or exit_code != 0:
        reason = (
            f"killed by signal {-exit_code}"
            if exit_code is not None and exit_code < 0
            else f"exited with code {exit_code}"
        )
        return RunOutcome(
            status=RunStatus.CRASHED,
            error=TaskError(type="ProcessCrashed", message=f"child {reason} without a report"),
            **common,
        )
    if report["ok"]:
        return RunOutcome(status=RunStatus.SUCCEEDED, result=report.get("result"), **common)
    error = report.get("error")
    task_error = (
        TaskError.model_validate(error)
        if isinstance(error, dict)
        else TaskError(type="CorruptReport", message="task failed without an error description")
    )
    return RunOutcome(status=RunStatus.FAILED, error=task_error, **common)


def _watch(
    popen: subprocess.Popen[bytes], limits: Limits, start: float, started_at: float = 0.0
) -> tuple[RunStatus | None, TaskError | None, int]:
    """Poll until the child exits or a limit is hit; return why it stopped."""
    try:
        root: psutil.Process | None = psutil.Process(popen.pid)
    except psutil.NoSuchProcess:
        root = None
    peak = 0
    known: dict[int, psutil.Process] = {}
    while True:
        if popen.poll() is not None:
            # The child is gone, but descendants it started may still be running.
            if known:
                _kill_tree(popen, known.values(), limits.kill_grace_s, started_at)
            return None, None, peak
        if root is not None:
            for child in _descendants(root):
                known.setdefault(child.pid, child)
            rss = _tree_rss(root)
            peak = max(peak, rss)
            if rss > limits.memory_bytes:
                _kill_tree(popen, known.values(), limits.kill_grace_s, started_at)
                return (
                    RunStatus.MEMORY_EXCEEDED,
                    TaskError(
                        type="MemoryLimitExceeded",
                        message=(
                            f"process tree used {rss} bytes; the limit is {limits.memory_bytes}"
                        ),
                    ),
                    peak,
                )
        elapsed = time.monotonic() - start
        if elapsed >= limits.timeout_s:
            _kill_tree(popen, known.values(), limits.kill_grace_s, started_at)
            return (
                RunStatus.TIMED_OUT,
                TaskError(
                    type="TimeLimitExceeded",
                    message=f"still running after {limits.timeout_s} s; killed",
                ),
                peak,
            )
        time.sleep(min(limits.poll_interval_s, max(0.0, limits.timeout_s - elapsed)))
