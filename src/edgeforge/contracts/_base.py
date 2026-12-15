"""Shared building blocks for EdgeForge data contracts.

Every contract model forbids unknown fields (so a typo in a hand-written file is an
error, not a silently ignored key) and is immutable once validated. Scalar fields use
strict types: ``true`` is never accepted as the number 1, and ``"16"`` is never
accepted as an integer. Containers stay lax so that JSON and YAML lists load into
tuples.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Annotated, Final

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    StringConstraints,
)

SHA256_PREFIX: Final = "sha256:"


class ContractModel(BaseModel):
    """Base class for every contract model."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        str_strip_whitespace=False,
        use_enum_values=False,
    )


Sha256Digest = Annotated[
    StrictStr,
    StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$"),
    Field(
        description="Lower-case hex SHA-256 digest with a 'sha256:' prefix.",
        examples=["sha256:" + "0" * 64],
    ),
]
"""Content address of a file or record, for example ``sha256:9f86d0...``."""

NonEmptyStr = Annotated[StrictStr, StringConstraints(min_length=1, max_length=256)]
"""A short, non-empty, single-line label."""

Identifier = Annotated[
    StrictStr,
    StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.-]{0,63}$"),
    Field(description="Lower-case identifier: letters, digits, '_', '.', '-'; at most 64."),
]
"""A machine name such as a backend (``onnxruntime``, ``tensorrt``)."""

GitCommit = Annotated[StrictStr, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
"""A full 40-character lower-case git commit hash."""

PositiveInt = Annotated[StrictInt, Field(ge=1)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
FiniteNonNegativeFloat = Annotated[
    StrictFloat, Field(ge=0, allow_inf_nan=False, json_schema_extra={"type": "number"})
]
FinitePositiveFloat = Annotated[
    StrictFloat, Field(gt=0, allow_inf_nan=False, json_schema_extra={"type": "number"})
]


def _to_utc(value: datetime) -> datetime:
    return value.astimezone(UTC)


UtcDatetime = Annotated[
    AwareDatetime,
    AfterValidator(_to_utc),
    Field(description="ISO 8601 timestamp with a time zone; stored in UTC."),
]
"""A timezone-aware timestamp, normalised to UTC. Naive timestamps are rejected."""


def canonical_json(data: object) -> bytes:
    """Serialise JSON-compatible data deterministically.

    Keys are sorted, no insignificant whitespace is emitted, and non-ASCII text is kept
    as UTF-8. Non-finite floats are rejected, since JSON cannot represent them. The
    output is stable for a given Python version; it is not RFC 8785 (JCS), whose number
    formatting differs for some floats.
    """
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def sha256_digest(data: bytes) -> str:
    """Return ``sha256:<hex>`` for ``data``."""
    return SHA256_PREFIX + hashlib.sha256(data).hexdigest()
