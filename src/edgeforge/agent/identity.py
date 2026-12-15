"""The agent's machine id: a random UUID created once per machine and then kept.

The id is part of the device fingerprint, so two identical machines (same CPU, RAM,
OS and drivers) still get different fingerprints. It must never change silently: a
new id makes the server see a new device and splits that machine's history. So an
unreadable or corrupt id file is an error that names the file, never a reason to
make a new id.
"""

from __future__ import annotations

import contextlib
import os
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Final

MACHINE_ID_FILE: Final = "machine-id"
HOME_ENV: Final = "EDGEFORGE_AGENT_HOME"


class MachineIdError(RuntimeError):
    """The machine id file exists but cannot be used."""


def default_agent_home(environ: Mapping[str, str] | None = None) -> Path:
    """Directory for the agent's local state.

    ``EDGEFORGE_AGENT_HOME`` wins when set. Otherwise ``%LOCALAPPDATA%\\EdgeForge\\agent``
    on Windows and ``$XDG_STATE_HOME/edgeforge/agent`` (default ``~/.local/state``)
    elsewhere.
    """
    env = os.environ if environ is None else environ
    if override := env.get(HOME_ENV):
        return Path(override).expanduser()
    if sys.platform == "win32":
        local = env.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return base / "EdgeForge" / "agent"
    state = env.get("XDG_STATE_HOME")
    base = Path(state) if state else Path.home() / ".local" / "state"
    return base / "edgeforge" / "agent"


def load_or_create_machine_id(home: Path) -> uuid.UUID:
    """Return the id stored in ``home``, creating it on first use.

    Creation is atomic: the id is written to a temporary file and hard-linked into
    place, so a crash never leaves a half-written id, and two agents starting at once
    on the same machine agree on one id.
    """
    path = home / MACHINE_ID_FILE
    existing = _read(path)
    if existing is not None:
        return existing
    home.mkdir(parents=True, exist_ok=True)
    candidate = uuid.uuid4()
    temp = home / f".{MACHINE_ID_FILE}.{os.getpid()}.{candidate.hex}.tmp"
    try:
        with temp.open("x", encoding="ascii", newline="\n") as handle:
            handle.write(f"{candidate}\n")
            handle.flush()
            os.fsync(handle.fileno())
        # If another agent won the race, its id is the one read below.
        with contextlib.suppress(FileExistsError):
            os.link(temp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temp.unlink()
    stored = _read(path)
    if stored is None:  # pragma: no cover - only if the file is deleted right after linking
        msg = f"machine id file {path} disappeared while it was being created"
        raise MachineIdError(msg)
    return stored


def _read(path: Path) -> uuid.UUID | None:
    try:
        text = path.read_text(encoding="ascii")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"cannot read machine id file {path}: {exc}"
        raise MachineIdError(msg) from exc
    try:
        value = uuid.UUID(text.strip())
    except ValueError as exc:
        msg = (
            f"machine id file {path} does not hold a UUID. Restore it from a backup, or "
            "delete it to register this machine as a new device."
        )
        raise MachineIdError(msg) from exc
    if str(value) != text.strip().lower():
        msg = f"machine id file {path} is not in canonical UUID form"
        raise MachineIdError(msg)
    return value
