"""Device liveness from agent heartbeats (ADR 0016).

Every agent sends a heartbeat every ``HEARTBEAT_INTERVAL_S`` seconds. A device whose
last contact is older than ``MISSED_HEARTBEATS_OFFLINE`` intervals is offline: the UI
shows it so, and the planner (later) does not send it work. Any contact counts, so a
job claim by the device's agent also refreshes it (see :meth:`JobQueue.claim`).
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timedelta
from enum import StrEnum

from sqlalchemy import Connection, Engine, select, update

from edgeforge.contracts.agent import HEARTBEAT_INTERVAL_S, MISSED_HEARTBEATS_OFFLINE
from edgeforge.db.coltypes import utcnow
from edgeforge.db.models import Device

OFFLINE_AFTER = timedelta(seconds=HEARTBEAT_INTERVAL_S * MISSED_HEARTBEATS_OFFLINE)
"""A device is offline once its last contact is older than this."""


class UnknownDeviceError(LookupError):
    """No device with the given id is registered."""


class DeviceState(StrEnum):
    """Whether a device's agent is reachable."""

    ONLINE = "online"
    OFFLINE = "offline"
    """Missed too many heartbeats, or never sent one."""


def touch_device(conn: Connection, device_id: uuid.UUID, now: datetime) -> None:
    """Record contact from ``device_id`` inside an open transaction.

    Raises :class:`UnknownDeviceError` if the device is not registered.
    """
    result = conn.execute(update(Device).where(Device.id == device_id).values(last_seen_at=now))
    if result.rowcount != 1:
        msg = f"no registered device {device_id}"
        raise UnknownDeviceError(msg)


class DeviceRegistry:
    """Heartbeat bookkeeping against one database."""

    def __init__(self, engine: Engine, *, clock: Callable[[], datetime] = utcnow) -> None:
        self._engine = engine
        self._clock = clock

    def heartbeat(self, device_id: uuid.UUID) -> None:
        """Record a heartbeat. Raises :class:`UnknownDeviceError` for unknown devices."""
        with self._engine.begin() as conn:
            touch_device(conn, device_id, self._clock())

    def state(self, device_id: uuid.UUID) -> DeviceState:
        """Online or offline now. Raises :class:`UnknownDeviceError` for unknown devices."""
        with self._engine.connect() as conn:
            row = conn.execute(
                select(Device.last_seen_at).where(Device.id == device_id)
            ).one_or_none()
        if row is None:
            msg = f"no registered device {device_id}"
            raise UnknownDeviceError(msg)
        last_seen: datetime | None = row.last_seen_at
        if last_seen is None or self._clock() - last_seen > OFFLINE_AFTER:
            return DeviceState.OFFLINE
        return DeviceState.ONLINE

    def online(self) -> set[uuid.UUID]:
        """Ids of every device that is online now."""
        cutoff = self._clock() - OFFLINE_AFTER
        with self._engine.connect() as conn:
            return set(conn.scalars(select(Device.id).where(Device.last_seen_at >= cutoff)))
