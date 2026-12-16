"""Bring-your-own ONNX models: sandboxed inspection and I/O contract checks (ADR 0030)."""

from edgeforge.modelio.inspect import (
    DEFAULT_LIMITS,
    ExternalFile,
    InspectionError,
    OnnxSummary,
    inspect_model,
)
from edgeforge.modelio.validate import (
    Finding,
    Status,
    ValidationReport,
    compare_io,
    match_detections,
    validate_custom_model,
)

__all__ = [
    "DEFAULT_LIMITS",
    "ExternalFile",
    "Finding",
    "InspectionError",
    "OnnxSummary",
    "Status",
    "ValidationReport",
    "compare_io",
    "inspect_model",
    "match_detections",
    "validate_custom_model",
]
