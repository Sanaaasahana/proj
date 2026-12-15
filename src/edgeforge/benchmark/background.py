"""Deliberate background CPU load, started around a benchmark repeat.

:class:`CpuLoad` starts one busy-loop process per requested thread (processes, not
Python threads, so the load reaches several cores despite the GIL). Each spins for
``duty_cycle`` of every 100 ms period and sleeps for the rest. The processes are not
part of the measured process tree, so they do not count towards its memory. Stopping
terminates each process's whole tree, since on Windows a virtual environment's
``python.exe`` runs the interpreter as a child process.
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
import threading
import time
from typing import Final

import psutil

PERIOD_S: Final = 0.1
STOP_TIMEOUT_S: Final = 5.0
READY_TIMEOUT_S: Final = 60.0
"""How long every load process may take to start (Python start-up on a busy Windows
machine can take seconds)."""
_READY: Final = b"ready"
_BUSY_LOOP: Final = """
import sys, time
duty = float(sys.argv[1]); period = float(sys.argv[2])
sys.stdout.write("ready\\n")
sys.stdout.flush()
sys.stdout.close()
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
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                    )
                )
            self._wait_until_ready()
            self.check()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def _wait_until_ready(self) -> None:
        """Block until every process has started its loop, so the load is on in full
        before the measurement begins."""
        answers: dict[int, bytes] = {}

        def read(index: int, popen: subprocess.Popen[bytes]) -> None:
            if popen.stdout is not None:
                answers[index] = popen.stdout.readline()

        readers = [
            threading.Thread(target=read, args=(i, p), daemon=True)
            for i, p in enumerate(self._processes)
        ]
        for reader in readers:
            reader.start()
        deadline = time.monotonic() + READY_TIMEOUT_S
        for reader in readers:
            reader.join(max(0.0, deadline - time.monotonic()))
        # Windows text-mode stdout ends the line with \r\n.
        ready = sum(1 for answer in dict(answers).values() if answer.strip() == _READY)
        if ready != self.threads:
            # Stop first: a pipe cannot be closed while a reader still blocks on it, and
            # killing the process ends the read.
            self.stop()
            for reader in readers:
                reader.join(STOP_TIMEOUT_S)
        for popen in self._processes:
            if popen.stdout is not None:
                popen.stdout.close()
        if ready != self.threads:
            msg = (
                f"only {ready} of {self.threads} background load processes started "
                f"within {READY_TIMEOUT_S:g} s"
            )
            raise BackgroundLoadError(msg)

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

    def processes(self) -> list[psutil.Process]:
        """Every live load process, including descendants.

        On Windows a virtual environment's ``python.exe`` is a launcher that runs the
        real interpreter as a child, so the busy loop is a grandchild of this process.
        """
        found: list[psutil.Process] = []
        for popen in self._processes:
            try:
                parent = psutil.Process(popen.pid)
                found.extend([parent, *parent.children(recursive=True)])
            except psutil.NoSuchProcess:
                continue
        return found

    def stop(self) -> None:
        """Terminate every load process and its descendants; kill any that lingers."""
        tree = self.processes()
        for process in tree:
            with contextlib.suppress(psutil.NoSuchProcess):
                process.terminate()
        _, alive = psutil.wait_procs(tree, timeout=STOP_TIMEOUT_S)
        for process in alive:
            with contextlib.suppress(psutil.NoSuchProcess):
                process.kill()
        psutil.wait_procs(alive, timeout=STOP_TIMEOUT_S)
        for popen in self._processes:
            # Reap our direct children so no zombie or open handle is left.
            with contextlib.suppress(subprocess.TimeoutExpired):
                popen.wait(timeout=STOP_TIMEOUT_S)
