"""Hardware Compatibility Doctor: will this model run on this backend and device, and if
not, why and what to change (ADR 0032)."""

from edgeforge.doctor.diagnose import (
    DEFAULT_TRIAL_LIMITS,
    Diagnosis,
    Finding,
    Severity,
    Verdict,
    diagnose,
    explain_error,
)

__all__ = [
    "DEFAULT_TRIAL_LIMITS",
    "Diagnosis",
    "Finding",
    "Severity",
    "Verdict",
    "diagnose",
    "explain_error",
]
