"""Device heartbeats and online state (ADR 0016), on SQLite and PostgreSQL."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from edgeforge.contracts.agent import HEARTBEAT_INTERVAL_S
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
