"""Portable auto-scaling hardware sizing using pure Python stdlib (+ optional psutil).

Intentionally avoids importing numpy, cv2, PIL, rawpy, pyoidn, scipy, colour,
bromidelab.pipeline, or bromidelab.adapters so orchestrator/ can import it
while remaining pixel-blind.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
import platform
import subprocess
import sys
import threading
from typing import Any

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:
    psutil = None  # type: ignore[assignment]

_MIN_CPU_CORES = 4
_MIN_RAM_GB = 16.0
LOW_RAM_THRESHOLD_GB = 16.5
_BYTES_PER_GIB = 1024 ** 3

_profile_lock = threading.Lock()
_cached_profile: HardwareProfile | None = None
_gpu_profile_lock = threading.Lock()
_cached_gpu_profile: GpuProfile | None = None


@dataclass(frozen=True)
class GpuProfile:
    """Pure-stdlib GPU capability summary populated by worker process probes."""

    available: bool = False
    backend: str = "none"
    device_name: str = ""
    vendor: str = ""
    device_type: str = "cpu"
    max_storage_buffer_binding_size: int = 0
    max_buffer_size: int = 0
    oidn_devices: tuple[str, ...] = ()

    def to_runtime_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "backend": self.backend,
            "device_name": self.device_name,
            "vendor": self.vendor,
            "device_type": self.device_type,
            "max_storage_buffer_binding_size": self.max_storage_buffer_binding_size,
            "max_buffer_size": self.max_buffer_size,
            "oidn_devices": list(self.oidn_devices),
        }


def set_gpu_profile(profile: GpuProfile) -> None:
    """Register the process-wide GpuProfile (thread-safe)."""
    global _cached_gpu_profile
    with _gpu_profile_lock:
        _cached_gpu_profile = profile


def get_gpu_profile() -> GpuProfile:
    """Return the registered GpuProfile, or an unavailable default until probed."""
    with _gpu_profile_lock:
        if _cached_gpu_profile is None:
            return GpuProfile()
        return _cached_gpu_profile


def is_low_ram_host(total_ram_gb: float | None = None) -> bool:
    """Return True when total physical RAM is at or below LOW_RAM_THRESHOLD_GB."""
    ram_gb = (
        float(total_ram_gb)
        if total_ram_gb is not None
        else get_hardware_profile().total_ram_gb
    )
    return ram_gb <= LOW_RAM_THRESHOLD_GB


@dataclass(frozen=True)
class HardwareProfile:
    cpu_cores: int
    total_ram_gb: float
    tile_workers: int
    cv2_threads: int
    max_full_frames: int
    max_half_frames: int
    full_oidn_max_bytes: int
    oidn_tile_max_bytes: int
    dn_tile_max_bytes: int
    lin_core_max_bytes: int
    post_optics_max_bytes: int
    bh_max_entries: int
    clarity_max_entries: int
    level2_max_entries: int
    os_name: str = "unknown"
    arch: str = "unknown"
    cpu_name: str = "unknown"
    ipc_mode: str = "uds"
    single_gpu_host: bool = True
    has_posix_resource: bool = True
    use_binary_open: bool = False

    def to_runtime_dict(self) -> dict[str, Any]:
        return {
            "os_name": self.os_name,
            "arch": self.arch,
            "cpu_name": self.cpu_name,
            "cpu_cores": self.cpu_cores,
            "total_ram_gb": round(self.total_ram_gb, 1),
            "ipc_mode": self.ipc_mode,
            "single_gpu_host": self.single_gpu_host,
            "tile_workers": self.tile_workers,
            "cv2_threads": self.cv2_threads,
        }


def _detect_os_name() -> str:
    plat = sys.platform.lower()
    if plat == "darwin":
        return "macos"
    if plat == "win32":
        return "windows"
    if plat.startswith("linux"):
        return "linux"
    return plat


def _detect_cpu_name(os_name: str, arch: str) -> str:
    if os_name == "macos":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    elif os_name == "linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if line.startswith("model name") and ":" in line:
                        name = line.split(":", 1)[1].strip()
                        if name:
                            return name
        except Exception:
            pass
    elif os_name == "windows":
        name = os.environ.get("PROCESSOR_IDENTIFIER", "").strip()
        if name:
            return name
    return (platform.processor() or "").strip() or arch


def _detect_has_posix_resource() -> bool:
    try:
        import resource  # noqa: F401

        return True
    except ImportError:
        return False


def detect_total_ram_gb() -> float:
    """Detect total physical RAM in GiB, falling back to 16.0 on any error."""
    if psutil is not None:
        try:
            total = float(psutil.virtual_memory().total) / _BYTES_PER_GIB
            if math.isfinite(total) and total > 0.0:
                return total
        except Exception:
            pass

    if os.name == "posix":
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                total = float(page_size * phys_pages) / _BYTES_PER_GIB
                if math.isfinite(total) and total > 0.0:
                    return total
        except Exception:
            pass
    elif sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                total = float(stat.ullTotalPhys) / _BYTES_PER_GIB
                if math.isfinite(total) and total > 0.0:
                    return total
        except Exception:
            pass

    return _MIN_RAM_GB


def compute_hardware_profile(
    *,
    cpu_cores: int | None = None,
    total_ram_gb: float | None = None,
) -> HardwareProfile:
    """Compute a HardwareProfile floored at 4 CPU cores and 16.0 GB RAM."""
    cores = max(
        _MIN_CPU_CORES,
        int(cpu_cores if cpu_cores is not None else (os.cpu_count() or _MIN_CPU_CORES)),
    )
    ram_gb = max(
        _MIN_RAM_GB,
        float(total_ram_gb if total_ram_gb is not None else detect_total_ram_gb()),
    )
    tile_workers = min(8, max(2, cores))
    cv2_threads = max(1, cores // tile_workers)
    if ram_gb <= LOW_RAM_THRESHOLD_GB:
        # Keep total 16 GB CPU cache budget around ~5.8 GB (~7-8 GB combined with OS/UI/GPU pools).
        max_full_frames = 4
        max_half_frames = 8
        full_oidn_max_bytes = 1_800_000_000
        oidn_tile_max_bytes = 768_000_000
        dn_tile_max_bytes = 768_000_000
        lin_core_max_bytes = 384_000_000
        post_optics_max_bytes = 384_000_000
    else:
        max_full_frames = max(4, min(16, int(ram_gb * 0.25)))
        max_half_frames = max_full_frames * 2
        full_oidn_max_bytes = int(max(1.2, min(6.0, ram_gb * 0.12)) * 1_000_000_000)
        oidn_tile_max_bytes = int(max(0.8, min(3.0, ram_gb * 0.06)) * 1_000_000_000)
        dn_tile_max_bytes = int(max(0.6, min(2.5, ram_gb * 0.05)) * 1_000_000_000)
        lin_core_max_bytes = int(max(0.256, min(1.0, ram_gb * 0.016)) * 1_000_000_000)
        post_optics_max_bytes = int(max(0.256, min(1.0, ram_gb * 0.016)) * 1_000_000_000)
    bh_max_entries = max(16, min(48, int(ram_gb)))
    clarity_max_entries = max(16, min(48, int(ram_gb)))
    level2_max_entries = max(6, min(16, int(ram_gb * 0.4)))

    os_name = _detect_os_name()
    arch = (platform.machine() or "").strip().lower() or "unknown"
    cpu_name = _detect_cpu_name(os_name, arch)
    ipc_mode = "tcp_loopback" if os_name == "windows" else "uds"
    single_gpu_host = True if (os_name == "macos" and arch == "arm64") else True
    has_posix_resource = _detect_has_posix_resource()
    use_binary_open = os_name == "windows"

    return HardwareProfile(
        cpu_cores=cores,
        total_ram_gb=ram_gb,
        tile_workers=tile_workers,
        cv2_threads=cv2_threads,
        max_full_frames=max_full_frames,
        max_half_frames=max_half_frames,
        full_oidn_max_bytes=full_oidn_max_bytes,
        oidn_tile_max_bytes=oidn_tile_max_bytes,
        dn_tile_max_bytes=dn_tile_max_bytes,
        lin_core_max_bytes=lin_core_max_bytes,
        post_optics_max_bytes=post_optics_max_bytes,
        bh_max_entries=bh_max_entries,
        clarity_max_entries=clarity_max_entries,
        level2_max_entries=level2_max_entries,
        os_name=os_name,
        arch=arch,
        cpu_name=cpu_name,
        ipc_mode=ipc_mode,
        single_gpu_host=single_gpu_host,
        has_posix_resource=has_posix_resource,
        use_binary_open=use_binary_open,
    )


def get_hardware_profile() -> HardwareProfile:
    """Return the process-wide cached HardwareProfile (thread-safe)."""
    global _cached_profile
    if _cached_profile is None:
        with _profile_lock:
            if _cached_profile is None:
                _cached_profile = compute_hardware_profile()
    return _cached_profile
