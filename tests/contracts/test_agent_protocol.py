from __future__ import annotations

import copy
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from edgeforge.contracts import (
    AgentHeartbeat,
    AgentRegistration,
    DeviceFingerprint,
    FailureCode,
    HeartbeatAck,
    JobAssignment,
    JobFailed,
    JobReport,
    JobSucceeded,
    LeaseRenewal,
    LeaseRenewed,
    RegistrationAccepted,
    ReportMismatchError,
    check_report_matches_assignment,
    dump_document,
    load_document,
    load_file,
)
from edgeforge.contracts.agent import (
    HEARTBEAT_INTERVAL_S,
    MISSED_HEARTBEATS_OFFLINE,
    NEVER_RETRYABLE,
    FingerprintBody,
)
from edgeforge.contracts.io import Format

V1 = Path(__file__).resolve().parent.parent / "fixtures" / "contracts" / "v1"
FIXTURES: list[tuple[str, type[Any]]] = [
    ("agent-registration.json", AgentRegistration),
    ("agent-job-assignment.json", JobAssignment),
    ("agent-job-report-succeeded.json", JobReport),
    ("agent-job-report-failed.json", JobReport),
    ("agent-heartbeat.json", AgentHeartbeat),
    ("agent-heartbeat-ack.json", HeartbeatAck),
]


def _load(name: str) -> dict[str, Any]:
    """A fixture as current-version data: version 1 files are upgraded on load."""
    model = dict(FIXTURES)[name]
    data: dict[str, Any] = load_file(model, V1 / name).model_dump(mode="json")
    return data


def _raw(name: str) -> dict[str, Any]:
    """A fixture exactly as stored."""
    data: dict[str, Any] = json.loads((V1 / name).read_text(encoding="utf-8"))
    return data


def _with(data: dict[str, Any], path: str, value: object) -> dict[str, Any]:
    changed = copy.deepcopy(data)
    *parents, leaf = path.split(".")
    node: Any = changed
    for key in parents:
        node = node[int(key)] if key.isdigit() else node[key]
    if leaf.isdigit():
        node[int(leaf)] = value
    else:
        node[leaf] = value
    return changed


@pytest.mark.parametrize(("name", "model"), FIXTURES)
@pytest.mark.parametrize("fmt", ["json", "yaml"])
def test_fixtures_round_trip(name: str, model: type[Any], fmt: Format) -> None:
    message = load_file(model, V1 / name)
    text = dump_document(message, fmt)
    again = load_document(model, text, fmt)
    assert again == message
    assert dump_document(again, fmt) == text


# --- Fingerprint -------------------------------------------------------------------


@pytest.fixture
def fingerprint() -> dict[str, Any]:
    data: dict[str, Any] = _load("agent-registration.json")["fingerprint"]
    return data


def _body(fingerprint: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in fingerprint.items() if k != "fingerprint_id"}


def test_fingerprint_id_is_pinned(fingerprint: dict[str, Any]) -> None:
    # Pinned: changing the hashing would give every registered device a new identity.
    assert fingerprint["fingerprint_id"] == (
        "sha256:2f72fe02750cca39d9ec8a569f497515fa94649ffeefdfd287de59e29f695593"
    )
    assert DeviceFingerprint.model_validate(fingerprint)


def test_wrong_fingerprint_id_is_rejected(fingerprint: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="does not match"):
        DeviceFingerprint.model_validate(_with(fingerprint, "fingerprint_id", "sha256:" + "0" * 64))


@pytest.mark.parametrize(
    ("path", "value"),
    [("hostname", "renamed-pi"), ("runtimes", {"onnxruntime": "1.23.0", "openvino": "2025.3"})],
)
def test_fingerprint_ignores_hostname_and_runtimes(
    fingerprint: dict[str, Any], path: str, value: object
) -> None:
    body = FingerprintBody.model_validate(_with(_body(fingerprint), path, value))
    assert body.compute_fingerprint_id() == fingerprint["fingerprint_id"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("machine_id", "00000000-0000-4000-8000-000000000000"),
        ("os.version", "13"),
        ("cpu.physical_cores", 2),
        ("ram_bytes", 4 * 1024**3),
        ("accelerators", []),
        ("accelerators.0.driver_version", "4.21.0"),
    ],
)
def test_fingerprint_changes_with_hardware_os_and_drivers(
    fingerprint: dict[str, Any], path: str, value: object
) -> None:
    body = FingerprintBody.model_validate(_with(_body(fingerprint), path, value))
    assert body.compute_fingerprint_id() != fingerprint["fingerprint_id"]


def test_cpu_flag_order_does_not_change_id(fingerprint: dict[str, Any]) -> None:
    body = FingerprintBody.model_validate(
        _with(_body(fingerprint), "cpu.flags", ["neon", "fp", "asimd"])
    )
    assert body.compute_fingerprint_id() == fingerprint["fingerprint_id"]


def test_from_body_builds_a_valid_fingerprint(fingerprint: dict[str, Any]) -> None:
    built = DeviceFingerprint.from_body(FingerprintBody.model_validate(_body(fingerprint)))
    assert built.model_dump(mode="json") == fingerprint


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        ("cpu.logical_cores", 2, "logical_cores"),
        ("cpu.flags", ["neon", "neon"], "repeat"),
        ("cpu.flags", ["AVX2"], "flags"),
        ("cpu.architecture", "riscv64", "architecture"),
        ("accelerators.0.kind", "tpu", "kind"),
        ("ram_bytes", 0, "ram_bytes"),
        ("machine_id", "not-a-uuid", "machine_id"),
    ],
)
def test_invalid_fingerprint_bodies(
    fingerprint: dict[str, Any], path: str, value: object, match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        FingerprintBody.model_validate(_with(_body(fingerprint), path, value))


# --- Registration ------------------------------------------------------------------


def test_duplicate_capability_is_rejected() -> None:
    data = _load("agent-registration.json")
    data["capabilities"].append(dict(data["capabilities"][0], version="9.9"))
    with pytest.raises(ValidationError, match="repeat a \\(backend, device\\)"):
        AgentRegistration.model_validate(data)


@pytest.mark.parametrize(
    ("path", "value"),
    [("capabilities", []), ("max_concurrent_jobs", 0), ("max_concurrent_jobs", 65)],
)
def test_invalid_registrations(path: str, value: object) -> None:
    with pytest.raises(ValidationError):
        AgentRegistration.model_validate(_with(_load("agent-registration.json"), path, value))


def test_registration_accepted_limits() -> None:
    ok = {
        "schema_version": 1,
        "agent_id": "11111111-1111-4111-8111-111111111111",
        "device_id": "22222222-2222-4222-8222-222222222222",
        "long_poll_timeout_s": 30.0,
        "lease_renew_interval_s": 60.0,
    }
    assert RegistrationAccepted.model_validate(ok)
    with pytest.raises(ValidationError):
        RegistrationAccepted.model_validate({**ok, "long_poll_timeout_s": 301.0})


# --- Assignment --------------------------------------------------------------------


@pytest.fixture
def assignment() -> JobAssignment:
    return load_file(JobAssignment, V1 / "agent-job-assignment.json")


def test_assignment_must_include_the_model_artifact() -> None:
    data = _load("agent-job-assignment.json")
    data["artifacts"][0]["digest"] = "sha256:" + "9" * 64
    with pytest.raises(ValidationError, match="missing files the manifest needs"):
        JobAssignment.model_validate(data)


def test_assignment_must_include_the_dataset_artifact() -> None:
    data = _load("agent-job-assignment.json")
    dataset = "sha256:" + "d" * 64
    data["manifest"]["protocol"]["input"] = {
        "kind": "dataset",
        "artifact": dataset,
        "sample_count": 500,
    }
    with pytest.raises(ValidationError, match=dataset):
        JobAssignment.model_validate(data)
    data["artifacts"].append({"digest": dataset, "size_bytes": 1, "url": "https://x.example/d"})
    assert JobAssignment.model_validate(data)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("kind", "compile"),
        ("attempt", 0),
        ("lease_expires_at", "2026-12-15T09:00:00"),
        ("limits.timeout_s", 0),
        ("limits.timeout_s", 90000),
        ("artifacts.0.url", "file:///etc/passwd"),
        ("artifacts", []),
    ],
)
def test_invalid_assignments(path: str, value: object) -> None:
    with pytest.raises(ValidationError):
        JobAssignment.model_validate(_with(_load("agent-job-assignment.json"), path, value))


def test_artifact_url_may_be_left_out_for_local_mode() -> None:
    data = _load("agent-job-assignment.json")
    data["artifacts"][0].pop("url")
    assert JobAssignment.model_validate(data).artifacts[0].url is None
    data["artifacts"][0]["url"] = None
    assert JobAssignment.model_validate(data).artifacts[0].url is None


def test_duplicate_artifacts_are_rejected() -> None:
    data = _load("agent-job-assignment.json")
    data["artifacts"].append(data["artifacts"][0])
    with pytest.raises(ValidationError, match="must not repeat"):
        JobAssignment.model_validate(data)


# --- Leases ------------------------------------------------------------------------


def test_lease_messages() -> None:
    renewal = LeaseRenewal.model_validate(
        {
            "schema_version": 1,
            "job_id": "0b7e4c1a-5d2f-4a8b-9c3d-2e1f0a9b8c7d",
            "attempt": 1,
            "progress": 0.4,
            "message": "repeat 2 of 5",
        }
    )
    assert renewal.progress == 0.4
    with pytest.raises(ValidationError):
        LeaseRenewal.model_validate({**renewal.model_dump(mode="json"), "progress": 1.5})
    renewed = LeaseRenewed.model_validate(
        {"schema_version": 1, "cancel": False, "lease_expires_at": "2026-12-15T09:05:00Z"}
    )
    assert not renewed.cancel
    with pytest.raises(ValidationError):
        LeaseRenewed.model_validate({**renewed.model_dump(mode="json"), "cancel": "no"})


# --- Reports -----------------------------------------------------------------------


def test_reports_match_the_assignment(assignment: JobAssignment) -> None:
    for name in ("agent-job-report-succeeded.json", "agent-job-report-failed.json"):
        check_report_matches_assignment(load_file(JobReport, V1 / name), assignment)


def test_report_outcome_types() -> None:
    ok = load_file(JobReport, V1 / "agent-job-report-succeeded.json")
    bad = load_file(JobReport, V1 / "agent-job-report-failed.json")
    assert isinstance(ok.report, JobSucceeded)
    assert isinstance(bad.report, JobFailed)
    assert bad.report.failure is FailureCode.MEMORY_LIMIT


def test_report_for_another_job(assignment: JobAssignment) -> None:
    data = _with(
        _load("agent-job-report-failed.json"), "job_id", "11111111-1111-4111-8111-111111111111"
    )
    with pytest.raises(ReportMismatchError, match="not"):
        check_report_matches_assignment(JobReport.model_validate(data), assignment)


def test_stale_attempt_is_rejected(assignment: JobAssignment) -> None:
    data = _with(_load("agent-job-report-failed.json"), "attempt", 2)
    with pytest.raises(ReportMismatchError, match="stale"):
        check_report_matches_assignment(JobReport.model_validate(data), assignment)


def test_result_for_another_manifest_is_rejected(assignment: JobAssignment) -> None:
    data = _with(
        _load("agent-job-report-succeeded.json"),
        "report.result.manifest_hash",
        "sha256:" + "f" * 64,
    )
    with pytest.raises(ReportMismatchError, match="manifest"):
        check_report_matches_assignment(JobReport.model_validate(data), assignment)


def test_agents_cannot_report_predictions() -> None:
    data = _load("agent-job-report-succeeded.json")
    result = data["report"]["result"]
    result["kind"] = "predicted"
    result["estimator"] = {"name": "x", "version": "1"}
    result["metrics"] = {"latency_ms_p50": {"value": 1.0}}
    with pytest.raises(ValidationError, match="measured results only"):
        JobReport.model_validate(data)


@pytest.mark.parametrize("failure", sorted(NEVER_RETRYABLE))
def test_some_failures_are_never_retryable(failure: FailureCode) -> None:
    data = _with(_load("agent-job-report-failed.json"), "report.failure", failure.value)
    data = _with(data, "report.retryable", True)
    with pytest.raises(ValidationError, match="cannot be retryable"):
        JobReport.model_validate(data)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("report.outcome", "partial"),
        ("report.failure", "gremlins"),
        ("report.message", ""),
        ("report.retryable", "false"),
        ("report.duration_s", -1),
    ],
)
def test_invalid_failure_reports(path: str, value: object) -> None:
    with pytest.raises(ValidationError):
        JobReport.model_validate(_with(_load("agent-job-report-failed.json"), path, value))


# -- heartbeats ------------------------------------------------------------------------


def test_heartbeat_constants_give_offline_after_45_seconds() -> None:
    assert HEARTBEAT_INTERVAL_S * MISSED_HEARTBEATS_OFFLINE == 45


def test_idle_heartbeat_lists_no_jobs() -> None:
    data = _with(_load("agent-heartbeat.json"), "running", [])
    assert AgentHeartbeat.model_validate(data).running == ()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("schema_version", 2),
        ("device_id", "not-a-uuid"),
        ("sent_at", "2026-12-15T10:15:00"),  # no time zone
        ("running.0.attempt", 0),
        ("running.0.job_id", None),
        ("extra", 1),
    ],
)
def test_invalid_heartbeats(path: str, value: object) -> None:
    with pytest.raises(ValidationError):
        AgentHeartbeat.model_validate(_with(_load("agent-heartbeat.json"), path, value))


def test_heartbeat_rejects_repeated_job() -> None:
    data = _load("agent-heartbeat.json")
    data["running"] = [data["running"][0], {**data["running"][0], "attempt": 2}]
    with pytest.raises(ValidationError, match="only once"):
        AgentHeartbeat.model_validate(data)


def test_heartbeat_rejects_too_many_jobs() -> None:
    data = _load("agent-heartbeat.json")
    data["running"] = [{"job_id": str(uuid.uuid4()), "attempt": 1} for _ in range(65)]
    with pytest.raises(ValidationError):
        AgentHeartbeat.model_validate(data)


@pytest.mark.parametrize("interval", [0, -1, 301, float("nan"), float("inf")])
def test_heartbeat_ack_interval_is_bounded(interval: float) -> None:
    with pytest.raises(ValidationError):
        HeartbeatAck.model_validate({"schema_version": 1, "heartbeat_interval_s": interval})
