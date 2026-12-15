from __future__ import annotations

import sys
import threading
import uuid
from pathlib import Path

import pytest

from edgeforge.agent.identity import (
    HOME_ENV,
    MACHINE_ID_FILE,
    MachineIdError,
    default_agent_home,
    load_or_create_machine_id,
)


def test_first_call_creates_an_id_and_later_calls_return_it(tmp_path: Path) -> None:
    home = tmp_path / "agent"
    first = load_or_create_machine_id(home)
    assert first.version == 4
    assert load_or_create_machine_id(home) == first
    assert (home / MACHINE_ID_FILE).read_text(encoding="ascii") == f"{first}\n"
    assert [p.name for p in home.iterdir()] == [MACHINE_ID_FILE]  # no temp files left


def test_existing_id_is_kept(tmp_path: Path) -> None:
    known = uuid.UUID("12345678-1234-4234-8234-123456789abc")
    (tmp_path / MACHINE_ID_FILE).write_text(f"{known}\n", encoding="ascii")
    assert load_or_create_machine_id(tmp_path) == known


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not-a-uuid\n",
        "{12345678-1234-4234-8234-123456789abc}",
        "12345678123442348234123456789ABC",
    ],
)
def test_unusable_id_file_is_an_error_not_a_new_id(tmp_path: Path, content: str) -> None:
    path = tmp_path / MACHINE_ID_FILE
    path.write_text(content, encoding="ascii")
    with pytest.raises(MachineIdError, match=MACHINE_ID_FILE):
        load_or_create_machine_id(tmp_path)
    assert path.read_text(encoding="ascii") == content


def test_non_ascii_id_file_is_an_error(tmp_path: Path) -> None:
    (tmp_path / MACHINE_ID_FILE).write_bytes("é".encode())
    with pytest.raises(MachineIdError, match="cannot read"):
        load_or_create_machine_id(tmp_path)


def test_upper_case_uuid_is_accepted(tmp_path: Path) -> None:
    known = uuid.UUID("12345678-1234-4234-8234-123456789abc")
    (tmp_path / MACHINE_ID_FILE).write_text(str(known).upper(), encoding="ascii")
    assert load_or_create_machine_id(tmp_path) == known


def test_agents_starting_together_agree_on_one_id(tmp_path: Path) -> None:
    results: list[uuid.UUID] = []
    barrier = threading.Barrier(8)

    def start() -> None:
        barrier.wait()
        results.append(load_or_create_machine_id(tmp_path))

    threads = [threading.Thread(target=start) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 8
    assert len(set(results)) == 1
    assert [p.name for p in tmp_path.iterdir()] == [MACHINE_ID_FILE]


def test_home_override_from_environment(tmp_path: Path) -> None:
    assert default_agent_home({HOME_ENV: str(tmp_path)}) == tmp_path


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX default location")
def test_posix_default_uses_xdg_state_home(tmp_path: Path) -> None:
    assert default_agent_home({"XDG_STATE_HOME": str(tmp_path)}) == tmp_path / "edgeforge" / "agent"
    assert default_agent_home({}) == Path.home() / ".local" / "state" / "edgeforge" / "agent"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows default location")
def test_windows_default_uses_local_app_data(tmp_path: Path) -> None:
    assert default_agent_home({"LOCALAPPDATA": str(tmp_path)}) == tmp_path / "EdgeForge" / "agent"
