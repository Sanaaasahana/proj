from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import psutil
import pytest

from edgeforge.runner import Limits, RunOutcome, RunStatus, TaskSpec, run_task
from edgeforge.runner.runner import MAX_REPORT_BYTES, OUTPUT_TAIL_BYTES

TASKS_DIR = Path(__file__).resolve().parent
MIB = 1024 * 1024
DEFAULT = Limits(timeout_s=30, memory_bytes=1024 * MIB)


def run(
    function: str, payload: object = None, limits: Limits = DEFAULT, **kw: object
) -> RunOutcome:
    spec = TaskSpec(
        target=f"edgeforge_test_tasks:{function}",
        payload=payload,
        python_path=(TASKS_DIR,),
        **kw,  # type: ignore[arg-type]
    )
    return run_task(spec, limits)


def _wait_gone(pid: int, timeout: float = 10) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return True
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


def test_success_returns_result_and_metadata() -> None:
    outcome = run("echo", {"a": [1, 2.5, "ü"]})
    assert outcome.status is RunStatus.SUCCEEDED
    assert outcome.ok
    assert isinstance(outcome.result, dict)
    assert outcome.result["echo"] == {"a": [1, 2.5, "ü"]}
    assert outcome.error is None
    assert outcome.exit_code == 0
    assert outcome.duration_s > 0
    assert outcome.peak_rss_bytes is not None
    assert outcome.peak_rss_bytes > MIB


def test_child_runs_in_a_fresh_temporary_directory() -> None:
    outcome = run("echo")
    assert isinstance(outcome.result, dict)
    cwd = Path(str(outcome.result["cwd"]))
    assert cwd.name == "cwd"
    assert cwd.parent.name.startswith("edgeforge-run-")
    assert not cwd.exists(), "temporary directory must be removed after the run"


def test_child_environment_is_minimal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGEFORGE_TEST_SECRET", "hunter2")
    outcome = run("env_keys", extra_env={"EDGEFORGE_JOB": "1"})
    assert isinstance(outcome.result, list)
    keys = set(outcome.result)
    assert "EDGEFORGE_TEST_SECRET" not in keys
    assert "EDGEFORGE_JOB" in keys


def test_task_exception_is_a_structured_failure() -> None:
    outcome = run("raise_error", "x")
    assert outcome.status is RunStatus.FAILED
    assert outcome.error is not None
    assert outcome.error.type == "RuntimeError"
    assert outcome.error.message == "boom: x"
    assert outcome.error.traceback is not None
    assert "raise_error" in outcome.error.traceback
    assert outcome.result is None


@pytest.mark.parametrize("function", ["return_unserialisable", "return_nan"])
def test_non_json_result_is_a_failure(function: str) -> None:
    outcome = run(function)
    assert outcome.status is RunStatus.FAILED
    assert outcome.error is not None
    assert outcome.error.type == "ResultNotSerializable"


def test_sys_exit_inside_task_is_a_failure_not_a_crash() -> None:
    outcome = run("call_sys_exit")
    assert outcome.status is RunStatus.FAILED
    assert outcome.error is not None
    assert outcome.error.type == "SystemExit"


@pytest.mark.parametrize(
    ("target", "error_type"),
    [
        ("edgeforge_test_tasks:no_such_function", "AttributeError"),
        ("no_such_module_xyz:f", "ModuleNotFoundError"),
        ("missing_colon", "ValueError"),
        ("edgeforge_test_tasks:MIB", "TypeError"),
    ],
)
def test_bad_target_is_a_failure(target: str, error_type: str) -> None:
    outcome = run_task(TaskSpec(target=target, python_path=(TASKS_DIR,)), DEFAULT)
    assert outcome.status is RunStatus.FAILED
    assert outcome.error is not None
    assert outcome.error.type == error_type


def test_hard_exit_is_a_crash_with_exit_code_and_output() -> None:
    outcome = run("hard_exit", 3)
    assert outcome.status is RunStatus.CRASHED
    assert outcome.exit_code == 3
    assert outcome.error is not None
    assert "exited with code 3" in outcome.error.message
    assert "about to exit" in outcome.stdout_tail


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_abort_is_a_crash_with_signal() -> None:
    outcome = run("abort")
    assert outcome.status is RunStatus.CRASHED
    assert outcome.exit_code is not None
    assert outcome.exit_code < 0
    assert outcome.error is not None
    assert "killed by signal" in outcome.error.message


def test_hang_is_killed_at_the_time_limit() -> None:
    started = time.monotonic()
    outcome = run("hang", limits=Limits(timeout_s=1.0, memory_bytes=1024 * MIB))
    elapsed = time.monotonic() - started
    assert outcome.status is RunStatus.TIMED_OUT
    assert outcome.error is not None
    assert outcome.error.type == "TimeLimitExceeded"
    assert 1.0 <= outcome.duration_s < 10
    assert elapsed < 15


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM cannot be ignored on Windows")
def test_task_ignoring_sigterm_is_force_killed() -> None:
    limits = Limits(timeout_s=1.0, memory_bytes=1024 * MIB, kill_grace_s=0.5)
    outcome = run("hang_ignoring_sigterm", limits=limits)
    assert outcome.status is RunStatus.TIMED_OUT
    assert outcome.duration_s < 10


def test_gradual_over_allocation_is_killed() -> None:
    limits = Limits(timeout_s=60, memory_bytes=200 * MIB)
    outcome = run("allocate_gradually", {"mib": 1024}, limits=limits)
    assert outcome.status is RunStatus.MEMORY_EXCEEDED
    assert outcome.error is not None
    assert outcome.error.type == "MemoryLimitExceeded"
    assert outcome.peak_rss_bytes is not None
    assert outcome.peak_rss_bytes > 200 * MIB
    # Killed long before the task could reach 1 GiB.
    assert outcome.peak_rss_bytes < 600 * MIB


def test_sudden_over_allocation_is_killed() -> None:
    limits = Limits(timeout_s=60, memory_bytes=100 * MIB)
    outcome = run("allocate_at_once", {"mib": 300}, limits=limits)
    assert outcome.status is RunStatus.MEMORY_EXCEEDED


def test_allocation_under_the_limit_succeeds() -> None:
    limits = Limits(timeout_s=60, memory_bytes=400 * MIB)
    outcome = run("allocate_gradually", {"mib": 64}, limits=limits)
    assert outcome.status is RunStatus.SUCCEEDED
    assert outcome.peak_rss_bytes is not None
    assert outcome.peak_rss_bytes >= 64 * MIB


def test_memory_of_grandchildren_counts() -> None:
    limits = Limits(timeout_s=60, memory_bytes=150 * MIB)
    outcome = run("grandchild_allocates", {"mib": 400}, limits=limits)
    assert outcome.status is RunStatus.MEMORY_EXCEEDED


def test_timeout_kills_grandchildren(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    outcome = run(
        "spawn_and_hang",
        {"pid_file": str(pid_file)},
        limits=Limits(timeout_s=2.0, memory_bytes=1024 * MIB),
    )
    assert outcome.status is RunStatus.TIMED_OUT
    assert _wait_gone(int(pid_file.read_text(encoding="utf-8")))


def test_grandchildren_left_behind_by_a_finished_task_are_killed(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    outcome = run("spawn_and_return", {"pid_file": str(pid_file)})
    assert outcome.status is RunStatus.SUCCEEDED
    assert _wait_gone(int(pid_file.read_text(encoding="utf-8")))


def test_large_output_is_tailed_without_blocking() -> None:
    outcome = run("print_a_lot", {"lines": 50_000})  # about 5 MB
    assert outcome.status is RunStatus.SUCCEEDED
    assert outcome.stdout_tail.startswith("[...truncated...]\n")
    assert len(outcome.stdout_tail.encode()) <= OUTPUT_TAIL_BYTES + 100
    assert outcome.stderr_tail == "to stderr\n"


def test_oversized_result_is_rejected() -> None:
    outcome = run("big_result", {"bytes": MAX_REPORT_BYTES + 1})
    assert outcome.status is RunStatus.FAILED
    assert outcome.error is not None
    assert outcome.error.type == "ResultTooLarge"


def test_unserialisable_payload_is_a_caller_error() -> None:
    with pytest.raises(ValueError, match="JSON-serialisable"):
        run("echo", {1, 2})


def test_launch_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "executable", os.fspath(Path("/no/such/python")))
    outcome = run("echo")
    assert outcome.status is RunStatus.LAUNCH_FAILED
    assert outcome.error is not None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout_s": 0, "memory_bytes": 1},
        {"timeout_s": -1, "memory_bytes": 1},
        {"timeout_s": float("nan"), "memory_bytes": 1},
        {"timeout_s": 1, "memory_bytes": 0},
        {"timeout_s": 1, "memory_bytes": 1, "poll_interval_s": 0},
        {"timeout_s": 1, "memory_bytes": 1, "poll_interval_s": 2},
        {"timeout_s": 1, "memory_bytes": 1, "kill_grace_s": -1},
    ],
)
def test_invalid_limits_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        Limits(**kwargs)  # type: ignore[arg-type]


def test_outcome_enforces_status_rules() -> None:
    with pytest.raises(ValueError, match="must carry an error"):
        RunOutcome(status=RunStatus.FAILED, duration_s=0)
    with pytest.raises(ValueError, match="cannot carry an error"):
        RunOutcome(
            status=RunStatus.SUCCEEDED,
            duration_s=0,
            error={"type": "x", "message": "y"},  # type: ignore[arg-type]
        )


def test_outcome_serialises_to_json() -> None:
    outcome = run("echo", 1)
    again = RunOutcome.model_validate_json(outcome.model_dump_json())
    assert again == outcome
    assert "stdout_tail" not in outcome.summary()


def test_output_tail_normalises_windows_line_endings(tmp_path: Path) -> None:
    from edgeforge.runner.runner import _tail  # noqa: PLC0415

    log = tmp_path / "out.log"
    log.write_bytes(b"one\r\ntwo\r\n")
    assert _tail(log) == "one\ntwo\n"


def test_orphan_sweep_finds_children_of_killed_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psutil  # noqa: PLC0415

    from edgeforge.runner import runner as runner_module  # noqa: PLC0415

    class Fake:
        def __init__(self, pid: int, ppid: int, created: float) -> None:
            self.pid = pid
            self.info = {"ppid": ppid, "create_time": created}

    fakes = [Fake(10, 1, 100.0), Fake(11, 1, 50.0), Fake(12, 7, 100.0), Fake(13, 1, None)]  # type: ignore[arg-type]
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: iter(fakes))
    found = runner_module._orphans({1}, since=99.5)
    assert [p.pid for p in found] == [10]  # 11 predates the run, 12 has another parent


def test_run_folder_cleanup_retries_then_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import shutil  # noqa: PLC0415

    from edgeforge.runner import runner as runner_module  # noqa: PLC0415

    real = shutil.rmtree
    calls: list[str] = []

    def busy_twice(path: object) -> None:
        calls.append(str(path))
        if len(calls) <= 2:
            raise PermissionError(32, "in use")
        real(path)  # type: ignore[arg-type]

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    monkeypatch.setattr(shutil, "rmtree", busy_twice)
    with runner_module._work_dir() as folder:
        (folder / "x").write_text("1", encoding="utf-8")
    assert len(calls) == 3
    assert not folder.exists()

    def always_busy(path: object) -> None:
        raise PermissionError(32, "in use")

    monkeypatch.setattr(shutil, "rmtree", always_busy)
    with caplog.at_level("WARNING"), runner_module._work_dir() as kept:
        pass
    assert kept.exists()
    assert "could not remove run folder" in caplog.text
    real(kept)
