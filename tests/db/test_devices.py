"""Device heartbeats and online state (ADR 0016), on SQLite and PostgreSQL."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from edgeforge.contracts.agent import HEARTBEAT_INTERVAL_S, DeviceFingerprint, FingerprintBody
from edgeforge.db import Device, DeviceRegistry, DeviceState, UnknownDeviceError
from edgeforge.db.devices import OFFLINE_AFTER

T0 = datetime(2026, 12, 15, 9, 0, tzinfo=UTC)


class FakeClock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def registry(migrated: Engine, clock: FakeClock) -> DeviceRegistry:
    return DeviceRegistry(migrated, clock=clock)


def _device(engine: Engine, n: int) -> uuid.UUID:
    with Session(engine) as session:
        device = Device(
            fingerprint_id="sha256:" + f"{n:x}".rjust(64, "0"), name=f"d{n}", fingerprint={}
        )
        session.add(device)
        session.commit()
        return device.id


def test_offline_after_is_three_missed_heartbeats() -> None:
    assert timedelta(seconds=3 * HEARTBEAT_INTERVAL_S) == OFFLINE_AFTER


def test_registered_device_without_heartbeat_is_offline(
    registry: DeviceRegistry, migrated: Engine
) -> None:
    device = _device(migrated, 1)
    assert registry.state(device) == DeviceState.OFFLINE
    assert registry.online() == set()


def test_device_goes_offline_after_three_missed_heartbeats(
    registry: DeviceRegistry, migrated: Engine, clock: FakeClock
) -> None:
    device = _device(migrated, 1)
    registry.heartbeat(device)
    assert registry.state(device) == DeviceState.ONLINE

    # Two missed heartbeats, then the third due one: still within the window.
    clock.advance(45)
    assert registry.state(device) == DeviceState.ONLINE
    assert registry.online() == {device}
    # The third heartbeat is now overdue.
    clock.advance(0.001)
    assert registry.state(device) == DeviceState.OFFLINE
    assert registry.online() == set()

    # One heartbeat brings it back.
    registry.heartbeat(device)
    assert registry.state(device) == DeviceState.ONLINE


def test_regular_heartbeats_keep_device_online(
    registry: DeviceRegistry, migrated: Engine, clock: FakeClock
) -> None:
    device = _device(migrated, 1)
    for _ in range(10):
        registry.heartbeat(device)
        clock.advance(HEARTBEAT_INTERVAL_S)
        assert registry.state(device) == DeviceState.ONLINE


def test_online_lists_only_live_devices(
    registry: DeviceRegistry, migrated: Engine, clock: FakeClock
) -> None:
    quiet = _device(migrated, 1)
    live = _device(migrated, 2)
    _device(migrated, 3)  # never sent a heartbeat
    registry.heartbeat(quiet)
    clock.advance(40)
    registry.heartbeat(live)
    clock.advance(10)
    assert registry.online() == {live}
    assert registry.state(quiet) == DeviceState.OFFLINE


def test_unknown_device_is_refused(registry: DeviceRegistry) -> None:
    with pytest.raises(UnknownDeviceError):
        registry.heartbeat(uuid.uuid4())
    with pytest.raises(UnknownDeviceError):
        registry.state(uuid.uuid4())


def _fingerprint(hostname: str = "lab-pi", ram_gb: int = 8) -> DeviceFingerprint:
    body = FingerprintBody.model_validate(
        {
            "machine_id": "0b0c3a52-1f43-4c55-8f0e-5d4e0f6f9b21",
            "hostname": hostname,
            "os": {"name": "Debian GNU/Linux", "version": "12"},
            "cpu": {
                "model": "Cortex-A76",
                "architecture": "aarch64",
                "physical_cores": 4,
                "logical_cores": 4,
            },
            "ram_bytes": ram_gb * 1024**3,
        }
    )
    return DeviceFingerprint.from_body(body)


def test_register_creates_a_device_that_counts_as_online(
    registry: DeviceRegistry, migrated: Engine
) -> None:
    device_id = registry.register(_fingerprint(), name="lab-pi")
    assert registry.state(device_id) is DeviceState.ONLINE
    with Session(migrated) as session:
        device = session.get(Device, device_id)
        assert device is not None
        assert device.name == "lab-pi"
        assert device.fingerprint_id == _fingerprint().fingerprint_id
        assert device.fingerprint["hostname"] == "lab-pi"


def test_registering_again_keeps_the_id_and_refreshes_the_document(
    registry: DeviceRegistry, migrated: Engine, clock: FakeClock
) -> None:
    first = registry.register(_fingerprint(), name="lab-pi")
    clock.advance(3600)
    renamed = _fingerprint(hostname="pi5")  # hostname is not part of the hash
    assert renamed.fingerprint_id == _fingerprint().fingerprint_id
    assert registry.register(renamed, name="  pi5 \n") == first
    assert registry.state(first) is DeviceState.ONLINE
    with Session(migrated) as session:
        device = session.get(Device, first)
        assert device is not None
        assert device.name == "pi5"
        assert device.fingerprint["hostname"] == "pi5"


def test_different_hardware_is_a_different_device(registry: DeviceRegistry) -> None:
    assert registry.register(_fingerprint(ram_gb=8), name="a") != registry.register(
        _fingerprint(ram_gb=4), name="b"
    )


def test_long_names_are_clipped_and_empty_names_refused(
    registry: DeviceRegistry, migrated: Engine
) -> None:
    device_id = registry.register(_fingerprint(), name="x" * 500)
    with Session(migrated) as session:
        device = session.get(Device, device_id)
        assert device is not None
        assert len(device.name) == 200
    with pytest.raises(ValueError, match="must not be empty"):
        registry.register(_fingerprint(), name="   ")
