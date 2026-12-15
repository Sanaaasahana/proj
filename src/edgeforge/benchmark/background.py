"""Deliberate background CPU load, started around a benchmark repeat.

:class:`CpuLoad` starts one busy-loop process per requested thread (processes, not
Python threads, so the load reaches several cores despite the GIL). Each spins for
``duty_cycle`` of every 100 ms period and sleeps for the rest. The processes are not
part of the measured process tree, so they do not count towards its memory.
"""

from __future__ import annotations

import subprocess
import sys
import time
from typing import Final

PERIOD_S: Final = 0.1
STOP_TIMEOUT_S: Final = 5.0
_BUSY_LOOP: Final = """
import sys, time
duty = float(sys.argv[1]); period = float(sys.argv[2])
while True:
    start = time.perf_counter()
    while time.perf_counter() - start < duty * period:
        pass
    rest = period - (time.perf_counter() - start)
    if rest > 0:
        time.sleep(rest)
"""


class BackgroundLoadError(RuntimeError):
    """The background load could not be started or did not last the whole repeat."""


class CpuLoad:
    """Busy-loop processes for the duration of a ``with`` block."""

    def __init__(self, threads: int, duty_cycle: float) -> None:
        if threads < 1:
            msg = "threads must be at least 1"
            raise ValueError(msg)
        if not 0 < duty_cycle <= 1:
            msg = "duty_cycle must be in (0, 1]"
            raise ValueError(msg)
        self.threads = threads
        self.duty_cycle = duty_cycle
        self._processes: list[subprocess.Popen[bytes]] = []

    def __enter__(self) -> CpuLoad:
        try:
            for _ in range(self.threads):
                self._processes.append(
                    subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                        [sys.executable, "-c", _BUSY_LOOP, str(self.duty_cycle), str(PERIOD_S)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                )
            time.sleep(PERIOD_S)  # Let every process reach its loop.
            self.check()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def check(self) -> None:
        """Raise :class:`BackgroundLoadError` if any load process has exited."""
        dead = [p.returncode for p in self._processes if p.poll() is not None]
        if dead:
            msg = f"{len(dead)} of {self.threads} background load processes exited ({dead})"
            raise BackgroundLoadError(msg)

    @property
    def pids(self) -> tuple[int, ...]:
        """Process ids of the load processes."""
        return tuple(p.pid for p in self._processes)

    def stop(self) -> None:
        """Terminate every load process, killing any that does not exit in time."""
        for process in self._processes:
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + STOP_TIMEOUT_S
        for process in self._processes:
            try:
                process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
