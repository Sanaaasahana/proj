"""Structured outcome of one job run.

Every run ends in exactly one :class:`RunStatus`, and every non-success status carries
enough detail to tell what happened without reading logs.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class RunStatus(StrEnum):
    """How a run ended."""

    SUCCEEDED = "succeeded"
    """The task returned a JSON-serialisable value."""
    FAILED = "failed"
    """The task raised, could not be imported, or returned something unusable."""
    TIMED_OUT = "timed_out"
    """The wall-clock limit was reached and the process tree was killed."""
    MEMORY_EXCEEDED = "memory_exceeded"
    """The process tree's resident memory passed the limit and the tree was killed."""
    CRASHED = "crashed"
    """The process exited without reporting a result (signal, ``os._exit``, hard crash)."""
    LAUNCH_FAILED = "launch_failed"
    """The child process could not be started."""


class TaskError(BaseModel):
    """An error raised inside the task, or detected by the runner."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str = Field(description="Exception class name, or a runner error code.")
    message: str
    traceback: str | None = None


class RunOutcome(BaseModel):
    """Everything known about one finished run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: RunStatus
    result: JsonValue = Field(default=None, description="The task's return value on success.")
    error: TaskError | None = None
    exit_code: int | None = Field(
        default=None, description="Process exit code; negative means killed by that signal."
    )
    duration_s: float = Field(ge=0, description="Wall-clock time from launch to exit.")
    peak_rss_bytes: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Highest resident memory seen: the larger of the runner's samples of the whole "
            "process tree and the child's own peak, when it reported one."
        ),
    )
    stdout_tail: str = Field(default="", description="Last part of the child's stdout.")
    stderr_tail: str = Field(default="", description="Last part of the child's stderr.")

    @model_validator(mode="after")
    def _status_matches_fields(self) -> RunOutcome:
        if self.status is RunStatus.SUCCEEDED and self.error is not None:
            msg = "a successful run cannot carry an error"
            raise ValueError(msg)
        if self.status is not RunStatus.SUCCEEDED:
            if self.error is None:
                msg = f"a {self.status.value} run must carry an error"
                raise ValueError(msg)
            if self.result is not None:
                msg = f"a {self.status.value} run cannot carry a result"
                raise ValueError(msg)
        return self

    @property
    def ok(self) -> bool:
        """True when the task succeeded."""
        return self.status is RunStatus.SUCCEEDED

    def summary(self) -> dict[str, Any]:
        """A short, log-friendly view without the output tails."""
        return self.model_dump(mode="json", exclude={"stdout_tail", "stderr_tail", "result"})
