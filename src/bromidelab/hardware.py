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
import sys
import threading

try:
    import psutil  # type: ignore[import-untyped]
except ImportError:
    psutil = None  # type: ignore[assignment]

_MIN_CPU_CORES = 4
_MIN_RAM_GB = 16.0
_BYTES_PER_GIB = 1024 ** 3

_profile_lock = threading.Lock()
_cached_profile: HardwareProfile | None = None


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
    )


def get_hardware_profile() -> HardwareProfile:
    """Return the process-wide cached HardwareProfile (thread-safe)."""
    global _cached_profile
    if _cached_profile is None:
        with _profile_lock:
            if _cached_profile is None:
                _cached_profile = compute_hardware_profile()
    return _cached_profile
