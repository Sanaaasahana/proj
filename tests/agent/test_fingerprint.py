from __future__ import annotations

import json
import platform
import struct
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path

import pytest

from edgeforge.agent.fingerprint import (
    INFERENCE_CPU_FLAGS,
    NVIDIA_SMI_QUERY,
    CommandError,
    CommandRunner,
    Discovery,
    DiscoveryError,
    LinuxPaths,
    NvidiaGpu,
    PciDevice,
    PciIds,
    WindowsAdapter,
    _Warnings,
    accelerator_kind,
    discover,
    inference_flags,
    installed_runtimes,
    linux_accelerators,
    linux_operating_system,
    normalize_architecture,
    normalize_pci_address,
    parse_cpuinfo,
    parse_nvidia_smi,
    parse_os_release,
    parse_video_controllers,
    run_command,
    scan_pci,
    scan_usb,
    windows_accelerators,
)
from edgeforge.contracts.agent import Accelerator, DeviceFingerprint, FingerprintBody

# Fake sysfs trees use symlinks and file names with ':' (0000:01:00.0, 1-1:1.0), which
# Windows does not allow. sysfs scanning only ever runs on Linux.
needs_symlinks = pytest.mark.skipif(
    sys.platform == "win32", reason="fake sysfs trees need POSIX file names and symlinks"
)
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux discovery")

MACHINE_ID = uuid.UUID("0b0c3a52-1f43-4c55-8f0e-5d4e0f6f9b21")

X86_CPUINFO = """\
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: 13th Gen Intel(R) Core(TM) i7-1355U
flags\t\t: fpu vme sse sse2 sse4_1 sse4_2 avx avx2 fma f16c md_clear avx_vnni

processor\t: 1
model name\t: 13th Gen Intel(R) Core(TM) i7-1355U
flags\t\t: fpu vme sse sse2 sse4_1 sse4_2 avx avx2 fma f16c md_clear avx_vnni
"""

PI5_CPUINFO = (
    "".join(
        f"processor\t: {i}\nBogoMIPS\t: 108.00\n"
        "Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid "
        "asimdrdm lrcpc dcpop asimddp\n"
        "CPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x4\n"
        "CPU part\t: 0xd0b\nCPU revision\t: 1\n\n"
        for i in range(4)
    )
    + "Revision\t: d04170\nModel\t\t: Raspberry Pi 5 Model B Rev 1.0\n"
)

PI4_32BIT_CPUINFO = """\
processor\t: 0
model name\t: ARMv7 Processor rev 3 (v7l)
Features\t: half thumb fastmult vfp edsp neon vfpv3 tls vfpv4 idiva idivt vfpd32 lpae evtstrm crc32
CPU implementer\t: 0x41
CPU part\t: 0xd08
"""

BIG_LITTLE_CPUINFO = """\
processor : 0
CPU implementer : 0x41
CPU part : 0xd05
processor : 1
CPU implementer : 0x41
CPU part : 0xd05
processor : 2
CPU implementer : 0x41
CPU part : 0xd0b
"""

PCI_IDS = """\
# comment
10de  NVIDIA Corporation
\t2c02  GB203 [GeForce RTX 5080]
\t\t10de 0001  Some subsystem
1e60  Hailo Technologies Ltd.
\t2864  Hailo-8 AI Processor

C 03  Display controller
\t00  VGA compatible controller
"""


# ------------------------------------------------------------------ architecture


@pytest.mark.parametrize(
    ("machine", "pointer", "expected"),
    [
        ("x86_64", 8, "x86_64"),
        ("AMD64", 8, "x86_64"),
        ("aarch64", 8, "aarch64"),
        ("ARM64", 8, "aarch64"),
        ("aarch64", 4, "armv7l"),  # 32-bit Raspberry Pi OS on a 64-bit kernel
        ("armv8l", 4, "armv7l"),
        ("armv7l", 4, "armv7l"),
    ],
)
def test_architecture_names(machine: str, pointer: int, expected: str) -> None:
    assert normalize_architecture(machine, pointer) == expected


@pytest.mark.parametrize(("machine", "pointer"), [("armv6l", 4), ("riscv64", 8), ("i686", 4)])
def test_unsupported_architecture_is_an_error(machine: str, pointer: int) -> None:
    with pytest.raises(DiscoveryError, match="unsupported CPU architecture"):
        normalize_architecture(machine, pointer)


def test_32_bit_python_on_x86_64_is_an_error() -> None:
    with pytest.raises(DiscoveryError, match="64-bit Python"):
        normalize_architecture("AMD64", 4)


# ----------------------------------------------------------------------- cpuinfo


def test_x86_cpuinfo() -> None:
    info = parse_cpuinfo(X86_CPUINFO)
    assert info.model == "13th Gen Intel(R) Core(TM) i7-1355U"
    assert inference_flags(info.flags) == (
        "avx",
        "avx2",
        "avx_vnni",
        "f16c",
        "fma",
        "sse4_1",
        "sse4_2",
    )


def test_pi5_cpuinfo_names_the_core() -> None:
    info = parse_cpuinfo(PI5_CPUINFO)
    assert info.model == "Cortex-A76"
    assert inference_flags(info.flags) == ("asimd", "asimddp", "asimdhp", "fphp")


def test_arm_core_name_wins_over_isa_model_name() -> None:
    info = parse_cpuinfo(PI4_32BIT_CPUINFO)
    assert info.model == "Cortex-A72"
    assert inference_flags(info.flags) == ("neon", "vfpv4")


def test_heterogeneous_cores_are_listed_once_in_order() -> None:
    assert parse_cpuinfo(BIG_LITTLE_CPUINFO).model == "Cortex-A55 + Cortex-A76"


def test_unknown_arm_core_keeps_its_ids() -> None:
    info = parse_cpuinfo("CPU implementer : 0x61\nCPU part : 0x022\n")
    assert info.model == "Arm core (implementer 0x61, part 0x022)"
    info = parse_cpuinfo("CPU part : 0xd0b\n")
    assert info.model == "Arm core (implementer unknown, part 0xd0b)"


def test_cpuinfo_without_a_model() -> None:
    info = parse_cpuinfo("processor : 0\nflags : avx2\n")
    assert info.model is None
    assert info.flags == frozenset({"avx2"})


def test_inference_flags_match_the_contract_pattern() -> None:
    body = _body(cpu_flags=tuple(sorted(INFERENCE_CPU_FLAGS)))
    assert set(body.cpu.flags) == INFERENCE_CPU_FLAGS


# ---------------------------------------------------------------------------- OS


def test_os_release_parsing() -> None:
    text = '# comment\nNAME="Ubuntu"\nVERSION_ID="24.04"\nID=ubuntu\nPRETTY_NAME=\'Ubuntu 24\'\n\n'
    assert parse_os_release(text) == {
        "NAME": "Ubuntu",
        "VERSION_ID": "24.04",
        "ID": "ubuntu",
        "PRETTY_NAME": "Ubuntu 24",
    }


def test_operating_system_from_os_release() -> None:
    warnings = _Warnings()
    system = linux_operating_system(
        {"NAME": "Debian GNU/Linux", "VERSION_ID": "12"}, "6.6.51+rpt-rpi-2712", warnings
    )
    assert (system.name, system.version, system.kernel) == (
        "Debian GNU/Linux",
        "12",
        "6.6.51+rpt-rpi-2712",
    )
    assert warnings.items == []


def test_rolling_release_without_version_warns() -> None:
    warnings = _Warnings()
    system = linux_operating_system({"NAME": "Arch Linux"}, "6.12", warnings)
    assert system.version == "unversioned"
    assert len(warnings.items) == 1
    assert "Arch Linux" in warnings.items[0]


# -------------------------------------------------------------------------- PCI


def test_pci_ids_parsing_stops_at_classes() -> None:
    ids = PciIds.parse(PCI_IDS)
    assert ids.vendors == {0x10DE: "NVIDIA Corporation", 0x1E60: "Hailo Technologies Ltd."}
    assert ids.devices == {
        (0x10DE, 0x2C02): "GB203 [GeForce RTX 5080]",
        (0x1E60, 0x2864): "Hailo-8 AI Processor",
    }


def test_pci_ids_load_uses_first_existing_file(tmp_path: Path) -> None:
    present = tmp_path / "pci.ids"
    present.write_text(PCI_IDS, encoding="utf-8")
    assert PciIds.load([tmp_path / "missing.ids"]) is None
    loaded = PciIds.load([tmp_path / "missing.ids", present])
    assert loaded is not None
    assert loaded.vendors[0x1E60] == "Hailo Technologies Ltd."


@pytest.mark.parametrize(
    ("class_code", "kind"),
    [
        (0x030000, "gpu"),  # VGA
        (0x030200, "gpu"),  # 3D controller (datacenter / headless NVIDIA)
        (0x038000, "gpu"),
        (0x120000, "npu"),  # processing accelerator (Intel NPU, Axelera)
        (0x0B4000, "npu"),  # co-processor (Hailo-8)
        (0x0B0000, None),
        (0x060000, None),
        (0x020000, None),
    ],
)
def test_accelerator_kind(class_code: int, kind: str | None) -> None:
    assert accelerator_kind(class_code) == kind


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _fake_pci_device(
    sys_root: Path,
    address: str,
    class_code: str,
    vendor: str,
    device: str,
    *,
    driver: str | None = None,
    module_version: str | None = None,
    vram: str | None = None,
) -> None:
    entry = sys_root / "bus" / "pci" / "devices" / address
    _write(entry / "class", f"{class_code}\n")
    _write(entry / "vendor", f"{vendor}\n")
    _write(entry / "device", f"{device}\n")
    if vram is not None:
        _write(entry / "mem_info_vram_total", f"{vram}\n")
    if driver is not None:
        driver_dir = sys_root / "bus" / "pci" / "drivers" / driver
        driver_dir.mkdir(parents=True, exist_ok=True)
        module_dir = sys_root / "module" / driver
        module_dir.mkdir(parents=True, exist_ok=True)
        if module_version is not None:
            _write(module_dir / "version", f"{module_version}\n")
        if not (driver_dir / "module").exists():
            (driver_dir / "module").symlink_to(module_dir)
        (entry / "driver").symlink_to(driver_dir)


@needs_symlinks
def test_scan_pci_reads_ids_driver_and_module_version(tmp_path: Path) -> None:
    _fake_pci_device(
        tmp_path,
        "0000:01:00.0",
        "0x030000",
        "0x10de",
        "0x2c02",
        driver="nvidia",
        module_version="580.95.05",
    )
    _fake_pci_device(tmp_path, "0000:00:02.0", "0x030000", "0x8086", "0xa7a0", driver="i915")
    _fake_pci_device(
        tmp_path,
        "0000:03:00.0",
        "0x030000",
        "0x1002",
        "0x744c",
        driver="amdgpu",
        vram="17163091968",
    )
    _fake_pci_device(tmp_path, "0000:04:00.0", "0x0b4000", "0x1e60", "0x2864")
    _write(tmp_path / "bus" / "pci" / "devices" / "0000:05:00.0" / "class", "garbage")
    devices = scan_pci(tmp_path / "bus" / "pci" / "devices")
    assert devices == (
        PciDevice("0000:00:02.0", 0x030000, 0x8086, 0xA7A0, "i915", None),
        PciDevice("0000:01:00.0", 0x030000, 0x10DE, 0x2C02, "nvidia", "580.95.05"),
        PciDevice("0000:03:00.0", 0x030000, 0x1002, 0x744C, "amdgpu", None, 17163091968),
        PciDevice("0000:04:00.0", 0x0B4000, 0x1E60, 0x2864),
    )


def test_scan_of_missing_bus_is_empty(tmp_path: Path) -> None:
    assert scan_pci(tmp_path / "nope") == ()
    assert scan_usb(tmp_path / "nope") == ()


@needs_symlinks
def test_scan_usb_skips_interfaces_and_root_hubs(tmp_path: Path) -> None:
    usb = tmp_path / "usb"
    _write(usb / "usb1" / "idVendor", "1d6b\n")
    _write(usb / "usb1" / "idProduct", "0002\n")
    _write(usb / "1-1" / "idVendor", "1a6e\n")
    _write(usb / "1-1" / "idProduct", "089a\n")
    _write(usb / "1-1:1.0" / "idVendor", "1a6e\n")
    _write(usb / "1-2" / "idVendor", "046d\n")
    _write(usb / "1-2" / "idProduct", "c52b\n")
    _write(usb / "1-2" / "manufacturer", "Logitech\n")
    _write(usb / "1-2" / "product", "USB Receiver\n")
    found = scan_usb(usb)
    assert [(d.vendor_id, d.product_id, d.manufacturer, d.product) for d in found] == [
        (0x1A6E, 0x089A, None, None),
        (0x046D, 0xC52B, "Logitech", "USB Receiver"),
    ]


# ---------------------------------------------------------------------- nvidia


def test_nvidia_smi_parsing() -> None:
    text = (
        "00000000:01:00.0, 0x2C0210DE, NVIDIA GeForce RTX 5080, 580.95.05, 16303\n"
        "00000000:02:00.0, 0x2C0210DE, NVIDIA GeForce RTX 5080, 580.95.05, [N/A]\n\n"
    )
    assert parse_nvidia_smi(text) == (
        NvidiaGpu(
            "0000:01:00.0",
            0x10DE,
            0x2C02,
            "NVIDIA GeForce RTX 5080",
            "580.95.05",
            16303 * 1024 * 1024,
        ),
        NvidiaGpu("0000:02:00.0", 0x10DE, 0x2C02, "NVIDIA GeForce RTX 5080", "580.95.05", None),
    )


def test_nvidia_smi_unexpected_output_is_an_error() -> None:
    with pytest.raises(ValueError, match="unexpected nvidia-smi line"):
        parse_nvidia_smi("No devices were found, really\n")


@pytest.mark.parametrize(
    ("address", "normal"),
    [
        ("00000000:01:00.0", "0000:01:00.0"),
        ("0000:01:00.0", "0000:01:00.0"),
        ("00000001:C1:00.0", "0001:c1:00.0"),
    ],
)
def test_pci_address_normalization(address: str, normal: str) -> None:
    assert normalize_pci_address(address) == normal


def test_pci_address_without_domain_is_rejected() -> None:
    with pytest.raises(ValueError, match="not a PCI address"):
        normalize_pci_address("01:00.0")


# --------------------------------------------------------------- accelerators


def test_linux_accelerators_merge_nvidia_smi_and_sort() -> None:
    pci = (
        PciDevice("0000:01:00.0", 0x030000, 0x10DE, 0x2C02, "nvidia", "580.95.05"),
        PciDevice("0000:04:00.0", 0x0B4000, 0x1E60, 0x2864, "hailo_pci", "4.20.0"),
        PciDevice("0000:00:02.0", 0x030000, 0x8086, 0xA7A0, "i915"),
        PciDevice("0000:00:1f.0", 0x060100, 0x8086, 0x7A06),  # ISA bridge: ignored
    )
    nvidia = (
        NvidiaGpu(
            "0000:01:00.0", 0x10DE, 0x2C02, "NVIDIA GeForce RTX 5080", "580.95.05", 16 * 1024**3
        ),
    )
    warnings = _Warnings()
    found = linux_accelerators(pci, pci_ids=PciIds.parse(PCI_IDS), nvidia=nvidia, warnings=warnings)
    assert found == (
        Accelerator(kind="gpu", vendor="Intel", model="PCI device 0x8086:0xa7a0"),
        Accelerator(
            kind="gpu",
            vendor="NVIDIA",
            model="NVIDIA GeForce RTX 5080",
            driver_version="580.95.05",
            memory_bytes=16 * 1024**3,
        ),
        Accelerator(
            kind="npu",
            vendor="Hailo Technologies Ltd.",
            model="Hailo-8 AI Processor",
            driver_version="4.20.0",
        ),
    )
    assert warnings.items == []


def test_nvidia_gpu_missing_from_nvidia_smi_warns() -> None:
    warnings = _Warnings()
    found = linux_accelerators(
        (PciDevice("0000:01:00.0", 0x030000, 0x10DE, 0x2C02, "nvidia", "580.95.05"),),
        pci_ids=None,
        nvidia=(),
        warnings=warnings,
    )
    assert found[0].model == "PCI device 0x10de:0x2c02"
    assert found[0].memory_bytes is None
    assert len(warnings.items) == 1
    assert "0000:01:00.0" in warnings.items[0]


def test_unknown_vendor_without_pci_ids_keeps_raw_ids() -> None:
    found = linux_accelerators(
        (PciDevice("0000:04:00.0", 0x120000, 0x1F9D, 0x1100),),
        pci_ids=None,
        nvidia=(),
        warnings=_Warnings(),
    )
    assert found == (
        Accelerator(kind="npu", vendor="PCI vendor 0x1f9d", model="PCI device 0x1f9d:0x1100"),
    )


def test_video_controller_parsing_keeps_pci_adapters() -> None:
    text = json.dumps(
        [
            {
                "Name": "NVIDIA GeForce RTX 5080",
                "AdapterCompatibility": "NVIDIA",
                "DriverVersion": "32.0.15.8095",
                "PNPDeviceID": "PCI\\VEN_10DE&DEV_2C02&SUBSYS_00000000&REV_A1\\4&1",
            },
            {
                "Name": "Microsoft Hyper-V Video",
                "AdapterCompatibility": "Microsoft",
                "DriverVersion": "10.0",
                "PNPDeviceID": "VMBUS\\{abc}",
            },
            {
                "Name": "Microsoft Basic Display Adapter",
                "AdapterCompatibility": None,
                "DriverVersion": None,
                "PNPDeviceID": "ROOT\\BasicDisplay\\0000",
            },
        ]
    )
    assert parse_video_controllers(text) == (
        WindowsAdapter("NVIDIA GeForce RTX 5080", 0x10DE, 0x2C02, "NVIDIA", "32.0.15.8095"),
    )


def test_single_video_controller_is_an_object_not_a_list() -> None:
    text = json.dumps(
        {
            "Name": "Intel(R) Iris(R) Xe Graphics",
            "AdapterCompatibility": "Intel Corporation",
            "DriverVersion": "31.0.101.5186",
            "PNPDeviceID": "PCI\\VEN_8086&DEV_A7A0&SUBSYS_1",
        }
    )
    assert len(parse_video_controllers(text)) == 1
    assert parse_video_controllers("  \n") == ()


def test_video_controller_output_of_wrong_shape_is_an_error() -> None:
    with pytest.raises(TypeError, match="Win32_VideoController"):
        parse_video_controllers("[1, 2]")


def test_windows_accelerators_match_identical_cards_in_order() -> None:
    adapters = (
        WindowsAdapter("NVIDIA GeForce RTX 5080", 0x10DE, 0x2C02, "NVIDIA", "32.0.15.8095"),
        WindowsAdapter("NVIDIA GeForce RTX 5080", 0x10DE, 0x2C02, "NVIDIA", "32.0.15.8095"),
        WindowsAdapter("Some GPU", 0x1234, 0x0001, None, None),
    )
    nvidia = (
        NvidiaGpu("0000:01:00.0", 0x10DE, 0x2C02, "RTX", "580.95", 16 * 1024**3),
        NvidiaGpu("0000:02:00.0", 0x10DE, 0x2C02, "RTX", "580.95", 8 * 1024**3),
    )
    found = windows_accelerators(adapters, nvidia=nvidia)
    assert [(a.vendor, a.driver_version, a.memory_bytes) for a in found] == [
        ("NVIDIA", "580.95", 8 * 1024**3),
        ("NVIDIA", "580.95", 16 * 1024**3),
        ("PCI vendor 0x1234", None, None),
    ]


# -------------------------------------------------------------------- identity


def _body(cpu_flags: Sequence[str] = ("avx2",), **changes: object) -> FingerprintBody:
    base: dict[str, object] = {
        "machine_id": str(MACHINE_ID),
        "hostname": "lab-pc",
        "os": {"name": "Ubuntu", "version": "24.04", "kernel": "6.8.0"},
        "cpu": {
            "model": "Intel Core i7",
            "architecture": "x86_64",
            "physical_cores": 4,
            "logical_cores": 8,
            "flags": list(cpu_flags),
        },
        "ram_bytes": 16 * 1024**3,
        "accelerators": [],
        "runtimes": {},
    }
    base.update(changes)
    return FingerprintBody.model_validate(base)


def test_bus_order_does_not_change_the_fingerprint() -> None:
    gpu = PciDevice("0000:01:00.0", 0x030000, 0x10DE, 1)
    npu = PciDevice("0000:04:00.0", 0x0B4000, 2, 3)
    ids = []
    for order in ((gpu, npu), (npu, gpu)):
        found = linux_accelerators(order, pci_ids=None, nvidia=(), warnings=_Warnings())
        body = _body(accelerators=[a.model_dump(mode="json") for a in found])
        ids.append(body.compute_fingerprint_id())
    assert ids[0] == ids[1]


def test_hostname_and_runtimes_do_not_change_the_fingerprint() -> None:
    base = _body().compute_fingerprint_id()
    assert (
        _body(hostname="renamed", runtimes={"onnxruntime": "1.23.2"}).compute_fingerprint_id()
        == base
    )
    assert _body(cpu_flags=("avx2", "fma")).compute_fingerprint_id() != base


# -------------------------------------------------------------------- commands


def test_run_command_returns_stdout() -> None:
    assert run_command([sys.executable, "-c", "print('ok')"], 30).strip() == "ok"


def test_run_command_missing_program() -> None:
    with pytest.raises(CommandError, match="not installed"):
        run_command(["edgeforge-no-such-program"], 5)


def test_run_command_failure_reports_last_stderr_line() -> None:
    script = "import sys; print('a', file=sys.stderr); print('boom', file=sys.stderr); sys.exit(3)"
    with pytest.raises(CommandError, match="status 3: boom"):
        run_command([sys.executable, "-c", script], 30)


def test_run_command_timeout() -> None:
    with pytest.raises(CommandError, match="did not finish"):
        run_command([sys.executable, "-c", "import time; time.sleep(30)"], 0.5)


def test_installed_runtimes_lists_only_installed_distributions() -> None:
    found = installed_runtimes(["numpy", "edgeforge-no-such-distribution"])
    assert list(found) == ["numpy"]


# ------------------------------------------------------------------- discovery


def _fake_linux(tmp_path: Path, cpuinfo: str = X86_CPUINFO) -> LinuxPaths:
    proc = tmp_path / "proc"
    _write(proc / "cpuinfo", cpuinfo)
    _write(proc / "device-tree" / "model", "Raspberry Pi 5 Model B Rev 1.0\x00")
    _write(tmp_path / "etc" / "os-release", 'NAME="Debian GNU/Linux"\nVERSION_ID="12"\n')
    _write(tmp_path / "pci.ids", PCI_IDS)
    return LinuxPaths(
        proc=proc,
        sys=tmp_path / "sys",
        os_release=(tmp_path / "etc" / "missing", tmp_path / "etc" / "os-release"),
        pci_ids=(tmp_path / "pci.ids",),
    )


def _fake_runner(outputs: dict[str, str]) -> tuple[list[Sequence[str]], CommandRunner]:
    calls: list[Sequence[str]] = []

    def run(argv: Sequence[str], timeout: float) -> str:
        calls.append(argv)
        assert timeout > 0
        if argv[0] not in outputs:
            msg = f"{argv[0]} is not installed"
            raise CommandError(msg)
        return outputs[argv[0]]

    return calls, run


@linux_only
@needs_symlinks
def test_linux_discovery_from_a_fake_tree(tmp_path: Path) -> None:
    paths = _fake_linux(tmp_path)
    _fake_pci_device(
        paths.sys,
        "0000:01:00.0",
        "0x030000",
        "0x10de",
        "0x2c02",
        driver="nvidia",
        module_version="580.95.05",
    )
    _fake_pci_device(paths.sys, "0000:04:00.0", "0x0b4000", "0x1e60", "0x2864")
    calls, run = _fake_runner(
        {"nvidia-smi": "00000000:01:00.0, 0x2C0210DE, NVIDIA GeForce RTX 5080, 580.95.05, 16303\n"}
    )
    found = discover(MACHINE_ID, run=run, linux_paths=paths, system="linux")
    fp = found.fingerprint
    assert calls == [NVIDIA_SMI_QUERY]
    assert fp.machine_id == MACHINE_ID
    assert (fp.os.name, fp.os.version) == ("Debian GNU/Linux", "12")
    assert fp.cpu.model == "13th Gen Intel(R) Core(TM) i7-1355U"
    assert fp.cpu.architecture == normalize_architecture(platform.machine(), struct.calcsize("P"))
    assert [a.model for a in fp.accelerators] == ["NVIDIA GeForce RTX 5080", "Hailo-8 AI Processor"]
    assert fp.accelerators[0].memory_bytes == 16303 * 1024 * 1024
    assert found.board == "Raspberry Pi 5 Model B Rev 1.0"
    assert found.warnings == ()
    assert DeviceFingerprint.model_validate(found.to_json()["fingerprint"]) == fp


@linux_only
@needs_symlinks
def test_failed_nvidia_smi_is_a_warning_not_an_error(tmp_path: Path) -> None:
    paths = _fake_linux(tmp_path)
    _fake_pci_device(paths.sys, "0000:01:00.0", "0x030000", "0x10de", "0x2c02", driver="nvidia")
    _, run = _fake_runner({})
    found = discover(MACHINE_ID, run=run, linux_paths=paths, system="linux")
    assert found.fingerprint.accelerators[0].memory_bytes is None
    assert any("nvidia-smi gave no details" in w for w in found.warnings)
    assert any("not listed by nvidia-smi" in w for w in found.warnings)


@linux_only
def test_no_nvidia_device_means_nvidia_smi_is_not_run(tmp_path: Path) -> None:
    calls, run = _fake_runner({})
    found = discover(MACHINE_ID, run=run, linux_paths=_fake_linux(tmp_path), system="linux")
    assert calls == []
    assert found.fingerprint.accelerators == ()


@linux_only
def test_missing_cpuinfo_is_an_error(tmp_path: Path) -> None:
    paths = LinuxPaths(proc=tmp_path / "proc", sys=tmp_path / "sys", os_release=(), pci_ids=())
    with pytest.raises(DiscoveryError, match="cpuinfo"):
        discover(MACHINE_ID, linux_paths=paths, system="linux")


@linux_only
def test_missing_os_release_and_cpu_model_warn(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    _write(proc / "cpuinfo", "processor : 0\nflags : avx2\n")
    paths = LinuxPaths(proc=proc, sys=tmp_path / "sys", os_release=(), pci_ids=())
    found = discover(MACHINE_ID, linux_paths=paths, system="linux")
    assert found.fingerprint.os.name == "Linux"
    assert found.board is None
    assert any("os-release" in w for w in found.warnings)
    assert any("names no CPU model" in w for w in found.warnings)


def test_unsupported_platform_is_an_error() -> None:
    with pytest.raises(DiscoveryError, match="darwin"):
        discover(MACHINE_ID, system="darwin")


def test_discovery_on_this_machine_is_stable() -> None:
    first = discover(MACHINE_ID)
    second = discover(MACHINE_ID)
    assert isinstance(first, Discovery)
    assert first.fingerprint.fingerprint_id == second.fingerprint.fingerprint_id
    assert first.fingerprint.ram_bytes > 0
    report = json.loads(json.dumps(first.to_json()))
    assert DeviceFingerprint.model_validate(report["fingerprint"]) == first.fingerprint
