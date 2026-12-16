"""Hardware access checks: what EdgeForge can and cannot use on this machine (ADR 0027).

``edgeforge device check`` runs these on each lab machine (laptop, Raspberry Pi, RTX
5080 box, NPU hosts) before any experiment is planned there. Every check ends in one
of four statuses:

* ``ok``: usable now;
* ``warn``: usable with a limitation the results must state (no temperature sensor,
  a vendor tool missing);
* ``fail``: EdgeForge cannot run here until it is fixed (32-bit ARM, no ONNX Runtime);
* ``skip``: the check does not apply (no NVIDIA GPU present).

A check never raises: whatever goes wrong becomes its detail, so one broken driver
does not hide the rest of the report.
"""

from __future__ import annotations

import base64
import importlib
import platform
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Final

import numpy as np

from edgeforge.agent.fingerprint import (
    NVIDIA_SMI_QUERY,
    NVIDIA_VENDOR_ID,
    CommandError,
    CommandRunner,
    Discovery,
    PciDevice,
    parse_nvidia_smi,
)
from edgeforge.backends.base import Backend, BackendError
from edgeforge.backends.conformance import RELU_ONNX
from edgeforge.benchmark.thermal import ThermalSource

MIN_PYTHON: Final = (3, 11)
MIN_FREE_DISK_BYTES: Final = 2 * 1024**3
NVIDIA_SMI_TIMEOUT_S: Final = 20.0
VENDOR_TOOL_TIMEOUT_S: Final = 20.0

# A one-node ONNX model (Relu on a [1, 4] float input, opset 13), small enough to embed
# so the check needs neither the onnx package nor a download.
RELU_MODEL: Final = base64.b64decode(
    "CAcSCWVkZ2Vmb3JnZTpJCgwKAXgSAXkiBFJlbHUSD2VkZ2Vmb3JnZV9jaGVja1oTCgF4Eg4KDAgBEggKAg"
    "gBCgIIBGITCgF5Eg4KDAgBEggKAggBCgIIBEIECgAQDQ=="
)


@dataclass(frozen=True, slots=True)
class NpuVendor:
    """A PCIe NPU vendor: its PCI id, known device ids and its runtime's CLI tool."""

    name: str
    vendor_id: int
    devices: dict[int, str]
    tool: str
    sdk: str


NPU_VENDORS: Final = (
    NpuVendor("Hailo", 0x1E60, {0x2864: "Hailo-8", 0x45C4: "Hailo-10H"}, "hailortcli", "HailoRT"),
    NpuVendor(
        "Axelera AI",
        0x1F9D,
        {0x1100: "Metis AIPU", 0x11AA: "Metis AIPU (rev 01)"},
        "axdevice",
        "Voyager SDK",
    ),
    NpuVendor("DEEPX", 0x1FF4, {0x0100: "DX-M1"}, "dxrt-cli", "DX-RT"),
)
"""PCI ids from the pci.ids database (pciutils/pciids, checked 16 Dec 2026). EdgeCortix
has no entry there yet, so a SAKURA card shows up only as an unknown PCI device."""


class Status(StrEnum):
    """Outcome of one check."""

    OK = "ok"
    WARN = "warn"
    FAIL = "fail"
    SKIP = "skip"


@dataclass(frozen=True, slots=True)
class Check:
    """One line of the report."""

    name: str
    status: Status
    detail: str


Importer = Callable[[str], ModuleType]


def check_python(version: Sequence[int]) -> Check:
    """EdgeForge needs Python 3.11 or newer."""
    shown = ".".join(str(v) for v in version[:3])
    if tuple(version[:2]) >= MIN_PYTHON:
        return Check("python", Status.OK, f"Python {shown}")
    return Check(
        "python",
        Status.FAIL,
        f"Python {shown} is too old; EdgeForge needs 3.11+ (uv can install one: "
        "`uv python install 3.12`)",
    )


def check_architecture(machine: str, pointer_bytes: int) -> Check:
    """64-bit is required: ONNX Runtime publishes no 32-bit ARM wheels."""
    name = machine.lower()
    if pointer_bytes >= 8:  # noqa: PLR2004 - bytes in a 64-bit pointer
        return Check("architecture", Status.OK, f"{machine}, 64-bit")
    if name.startswith(("arm", "aarch")):
        return Check(
            "architecture",
            Status.FAIL,
            f"{machine} is a 32-bit ARM system; ONNX Runtime has no wheels for it. "
            "Install a 64-bit OS (Raspberry Pi OS 64-bit).",
        )
    return Check("architecture", Status.FAIL, f"{machine} is 32-bit; EdgeForge needs 64-bit")


def check_onnxruntime(importer: Importer = importlib.import_module) -> Check:
    """ONNX Runtime is importable and runs a model on the CPU."""
    try:
        ort = importer("onnxruntime")
    except ImportError:
        return Check(
            "onnxruntime",
            Status.FAIL,
            "not installed: install edgeforge[onnxruntime] to run benchmarks",
        )
    try:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        session = ort.InferenceSession(
            RELU_MODEL, sess_options=options, providers=["CPUExecutionProvider"]
        )
        x = np.array([[-1.0, 0.0, 2.0, -3.5]], dtype=np.float32)
        start = time.perf_counter()
        (y,) = session.run(None, {"x": x})
        elapsed_ms = (time.perf_counter() - start) * 1000
        if np.asarray(y).tolist() != [[0.0, 0.0, 2.0, 0.0]]:
            return Check("onnxruntime", Status.FAIL, f"wrong result from a test model: {y!r}")
        providers = ", ".join(ort.get_available_providers())
    except Exception as exc:  # any failure here is the finding
        return Check("onnxruntime", Status.FAIL, f"cannot run a test model: {exc}")
    return Check(
        "onnxruntime",
        Status.OK,
        f"{ort.__version__}, test model ran in {elapsed_ms:.2f} ms; providers: {providers}",
    )


def check_openvino(backend: Backend | None = None) -> list[Check]:
    """OpenVINO, when installed: one check per device, each running a test model."""
    if backend is None:
        from edgeforge.backends.openvino import OpenVinoBackend  # noqa: PLC0415

        backend = OpenVinoBackend()
    return check_backend(backend, "not installed (optional: edgeforge[openvino])")


def check_nvidia_backends(backends: Sequence[Backend] | None = None) -> list[Check]:
    """ONNX Runtime's CUDA and TensorRT providers (ADR 0035), when the GPU build is installed."""
    if backends is None:
        from edgeforge.backends.onnxruntime_gpu import (  # noqa: PLC0415
            OnnxRuntimeCudaBackend,
            OnnxRuntimeTensorRtBackend,
        )

        backends = (OnnxRuntimeCudaBackend(), OnnxRuntimeTensorRtBackend())
    hint = "not installed (replace onnxruntime with 'onnxruntime-gpu[cuda,cudnn]')"
    return [check for backend in backends for check in check_backend(backend, hint)]


def check_backend(backend: Backend, not_installed: str) -> list[Check]:
    """One check per device of an installed adapter, each running a test model."""
    version = backend.version()
    if version is None:
        return [Check(backend.name, Status.SKIP, not_installed)]
    devices = backend.devices()
    if not devices:
        reason = getattr(backend, "unavailable_reason", lambda: None)()
        detail = f"{version} installed but no device is usable"
        return [Check(backend.name, Status.FAIL, detail + (f": {reason}" if reason else ""))]
    name_prefix = backend.name
    checks = []
    x = np.linspace(-1, 1, 2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4)
    with tempfile.TemporaryDirectory(prefix="edgeforge-check-") as folder:
        model = Path(folder) / "relu.onnx"
        model.write_bytes(RELU_ONNX)
        for device in devices:
            name = f"{name_prefix} {device}"
            try:
                start = time.perf_counter()
                y = backend.infer(model, device, {"x": x})["y"]
                elapsed_ms = (time.perf_counter() - start) * 1000
                precisions = ", ".join(sorted(p.value for p in backend.precisions(device)))
            except BackendError as exc:
                checks.append(Check(name, Status.FAIL, f"cannot run a test model: {exc}"))
                continue
            if not np.allclose(y, np.maximum(x, 0), rtol=1e-5, atol=1e-5):
                checks.append(Check(name, Status.FAIL, "wrong result from a test model"))
                continue
            checks.append(
                Check(
                    name,
                    Status.OK,
                    f"{version}, test model compiled and ran in {elapsed_ms:.0f} ms; "
                    f"precisions: {precisions}",
                )
            )
    return checks


def check_eval_extra(importer: Importer = importlib.import_module) -> Check:
    """OpenCV is needed to evaluate accuracy on images."""
    try:
        cv2 = importer("cv2")
    except ImportError:
        return Check(
            "accuracy evaluation",
            Status.WARN,
            "OpenCV missing: install edgeforge[eval] to evaluate accuracy here",
        )
    return Check("accuracy evaluation", Status.OK, f"OpenCV {cv2.__version__}")


def check_thermal(source: ThermalSource, system: str) -> Check:
    """Temperature and throttling, which benchmark results report (ADR 0023)."""
    try:
        first = source.read()
        second = source.read()  # throttle counters need two reads to say anything
    except Exception as exc:  # a broken sensor is the finding
        return Check("thermal sensors", Status.WARN, f"reading failed: {exc}")
    parts = []
    if first.temperature_c is None:
        parts.append("no CPU temperature")
    else:
        parts.append(f"CPU {first.temperature_c:.1f} °C")
    if second.throttled is None:
        parts.append("throttling cannot be detected")
    else:
        parts.append("throttling detectable" + (" (throttling now)" if second.throttled else ""))
    if first.temperature_c is not None and second.throttled is not None:
        return Check("thermal sensors", Status.OK, "; ".join(parts))
    note = " (EdgeForge reads no sensors on Windows yet)" if system.startswith("win") else ""
    return Check(
        "thermal sensors",
        Status.WARN,
        "; ".join(parts) + f"{note}; results will record these as not measured",
    )


def check_nvidia(run: CommandRunner, *, has_nvidia_pci: bool) -> Check:
    """NVIDIA driver and GPUs, through nvidia-smi."""
    try:
        text = run(NVIDIA_SMI_QUERY, NVIDIA_SMI_TIMEOUT_S)
    except CommandError as exc:
        if has_nvidia_pci:
            return Check("nvidia gpu", Status.FAIL, f"NVIDIA GPU present but {exc}")
        return Check("nvidia gpu", Status.SKIP, "no NVIDIA GPU found")
    try:
        gpus = parse_nvidia_smi(text)
    except ValueError as exc:
        return Check("nvidia gpu", Status.WARN, f"cannot read nvidia-smi output: {exc}")
    if not gpus:
        return Check("nvidia gpu", Status.SKIP, "nvidia-smi lists no GPUs")
    shown = "; ".join(
        f"{g.name} (driver {g.driver_version or 'unknown'}, "
        f"{'?' if g.memory_bytes is None else g.memory_bytes // 1024**2} MiB)"
        for g in gpus
    )
    return Check("nvidia gpu", Status.OK, shown)


def check_npus(
    pci: Sequence[PciDevice], which: Callable[[str], str | None], system: str
) -> list[Check]:
    """PCIe NPUs by vendor id: is a device there, is a driver bound, is the tool installed."""
    if not system.startswith("linux"):
        return [
            Check(
                "npus",
                Status.SKIP,
                "NPU detection reads Linux sysfs; the NPU SDKs EdgeForge targets run on Linux",
            )
        ]
    checks = []
    for vendor in NPU_VENDORS:
        devices = [d for d in pci if d.vendor_id == vendor.vendor_id]
        name = f"npu {vendor.name}"
        if not devices:
            checks.append(Check(name, Status.SKIP, "no device on the PCI bus"))
            continue
        described = ", ".join(
            f"{vendor.devices.get(d.device_id, f'device {d.device_id:04x}')} at {d.address} "
            f"(driver {d.driver or 'none'}"
            + (f" {d.driver_version}" if d.driver_version else "")
            + ")"
            for d in devices
        )
        unbound = [d for d in devices if d.driver is None]
        tool = which(vendor.tool)
        if unbound:
            checks.append(
                Check(
                    name, Status.FAIL, f"{described}; no kernel driver bound: install {vendor.sdk}"
                )
            )
        elif tool is None:
            checks.append(
                Check(name, Status.WARN, f"{described}; `{vendor.tool}` not on PATH ({vendor.sdk})")
            )
        else:
            checks.append(Check(name, Status.OK, f"{described}; {vendor.sdk} tool at {tool}"))
    return checks


def check_disk(path: Path, usage: Callable[[Path], int] | None = None) -> Check:
    """Free space where models are cached."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = usage(probe) if usage is not None else shutil.disk_usage(probe).free
    except OSError as exc:
        return Check("disk space", Status.WARN, f"cannot read free space at {probe}: {exc}")
    shown = f"{free / 1024**3:.1f} GiB free at {probe}"
    if free < MIN_FREE_DISK_BYTES:
        return Check("disk space", Status.WARN, shown + "; models and datasets need at least 2 GiB")
    return Check("disk space", Status.OK, shown)


@dataclass(frozen=True, slots=True)
class AccessReport:
    """Discovery plus every check."""

    discovery: Discovery
    checks: tuple[Check, ...]

    @property
    def failed(self) -> bool:
        """True when any check failed."""
        return any(c.status is Status.FAIL for c in self.checks)

    def to_json(self) -> dict[str, object]:
        """JSON-ready view: the discovery report plus the checks."""
        return {
            **self.discovery.to_json(),
            "checks": [{**asdict(c), "status": c.status.value} for c in self.checks],
        }

    def lines(self) -> list[str]:
        """The checks as aligned text lines."""
        width = max(len(c.name) for c in self.checks)
        return [
            f"{c.status.value.upper():4}  {c.name.ljust(width)}  {c.detail}" for c in self.checks
        ]


def run_access_checks(
    discovery: Discovery,
    *,
    thermal: ThermalSource,
    cache_dir: Path,
    run: CommandRunner,
    system: str | None = None,
    importer: Importer = importlib.import_module,
    which: Callable[[str], str | None] = shutil.which,
    openvino: Backend | None = None,
    nvidia: Sequence[Backend] | None = None,
) -> AccessReport:
    """Every check, in report order."""
    current = sys.platform if system is None else system
    nvidia_pci = any(d.vendor_id == NVIDIA_VENDOR_ID for d in discovery.pci) or any(
        a.vendor == "NVIDIA" for a in discovery.fingerprint.accelerators
    )
    checks = [
        check_python(tuple(sys.version_info[:3])),
        check_architecture(platform.machine(), 8 if sys.maxsize > 2**32 else 4),
        check_onnxruntime(importer),
        *check_openvino(openvino),
        *check_nvidia_backends(nvidia),
        check_eval_extra(importer),
        check_thermal(thermal, current),
        check_nvidia(run, has_nvidia_pci=nvidia_pci),
        *check_npus(discovery.pci, which, current),
        check_disk(cache_dir),
    ]
    return AccessReport(discovery, tuple(checks))
