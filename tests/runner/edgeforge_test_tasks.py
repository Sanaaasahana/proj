"""Tasks the runner tests execute in child processes. Imported only by the child."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

MIB = 1024 * 1024


def echo(payload: Any) -> Any:
    return {"echo": payload, "cwd": str(Path.cwd())}


def env_keys(_payload: Any) -> list[str]:
    return sorted(os.environ)


def raise_error(payload: Any) -> None:
    raise RuntimeError(f"boom: {payload}")


def return_unserialisable(_payload: Any) -> object:
    return {"bad": {1, 2, 3}}


def return_nan(_payload: Any) -> float:
    return float("nan")


def call_sys_exit(_payload: Any) -> None:
    sys.exit(0)


def hard_exit(payload: Any) -> None:
    sys.stdout.write("about to exit\n")
    sys.stdout.flush()
    os._exit(int(payload))


def abort(_payload: Any) -> None:
    os.abort()


def hang(_payload: Any) -> None:
    while True:
        time.sleep(0.05)


def hang_ignoring_sigterm(_payload: Any) -> None:
    import signal  # noqa: PLC0415

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    hang(None)


def allocate_gradually(payload: dict[str, int]) -> int:
    """Grow resident memory in touched 8 MiB chunks up to ``payload['mib']``."""
    chunks = []
    for _ in range(payload["mib"] // 8):
        chunks.append(b"\x01" * (8 * MIB))
        time.sleep(0.01)
    return len(chunks)


def allocate_at_once(payload: dict[str, int]) -> int:
    block = b"\x01" * (payload["mib"] * MIB)
    time.sleep(5)  # hold it so the watchdog sees it
    return len(block)


def spawn_and_hang(payload: dict[str, str]) -> None:
    """Start a long-lived grandchild, record its pid, then hang."""
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    with open(payload["pid_file"], "w", encoding="utf-8") as handle:  # noqa: PTH123
        handle.write(str(grandchild.pid))
    hang(None)


def spawn_and_return(payload: dict[str, str]) -> str:
    """Start a long-lived grandchild and return at once, leaving it behind."""
    grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    with open(payload["pid_file"], "w", encoding="utf-8") as handle:  # noqa: PTH123
        handle.write(str(grandchild.pid))
    time.sleep(0.5)  # long enough for the runner to notice the grandchild
    return "done"


def grandchild_allocates(payload: dict[str, int]) -> int:
    """The memory is used by a grandchild; the runner must count the whole tree."""
    code = (
        "import time\n"
        f"chunks = [b'\\x01' * (8 * 1024 * 1024) for _ in range({payload['mib'] // 8})]\n"
        "time.sleep(300)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code])  # noqa: S603
    return proc.wait()


def print_a_lot(payload: dict[str, int]) -> str:
    line = "x" * 99 + "\n"
    for _ in range(payload["lines"]):
        sys.stdout.write(line)
    sys.stderr.write("to stderr\n")
    return "printed"


def big_result(payload: dict[str, int]) -> str:
    return "y" * payload["bytes"]
