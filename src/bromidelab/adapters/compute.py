"""Compute thread-cap enforcement and device discovery for BromideLab v5."""

from __future__ import annotations

import os
import threading

import cv2

from bromidelab.contracts import ComputeProfile
from bromidelab.hardware import GpuProfile, set_gpu_profile

try:
    import pyoidn
except ImportError:  # pragma: no cover - optional dependency
    pyoidn = None

_THREAD_LOCK = threading.Lock()
_DEFAULT_CV2_THREADS: int = int(cv2.getNumThreads())
_PROCESS_DEFAULT_CV2_CAP: int | None = None
_APPLIED_CV2_THREADS: int | None = None
_ENV_THREAD_KEYS = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")
_INITIAL_ENV_THREADS: dict[str, str | None] | None = None


def set_default_cv2_threads(threads: int | None) -> None:
    """Set the process-level default OpenCV thread cap for max_threads=0 jobs."""
    global _PROCESS_DEFAULT_CV2_CAP, _APPLIED_CV2_THREADS
    with _THREAD_LOCK:
        _PROCESS_DEFAULT_CV2_CAP = None if threads is None else max(1, int(threads))
        desired = (
            _PROCESS_DEFAULT_CV2_CAP
            if _PROCESS_DEFAULT_CV2_CAP is not None
            else _DEFAULT_CV2_THREADS
        )
        target = 0 if desired <= 1 else desired
        if target != _APPLIED_CV2_THREADS:
            try:
                cv2.setNumThreads(target)
                _APPLIED_CV2_THREADS = target
            except Exception:
                pass


def apply_thread_cap(profile: ComputeProfile) -> None:
    """Apply per-job thread cap to OpenCV and common BLAS/OpenMP env vars."""
    global _APPLIED_CV2_THREADS, _INITIAL_ENV_THREADS
    n = int(profile.max_threads)
    with _THREAD_LOCK:
        if n > 0:
            if _INITIAL_ENV_THREADS is None:
                _INITIAL_ENV_THREADS = {k: os.environ.get(k) for k in _ENV_THREAD_KEYS}
            val = str(n)
            for key in _ENV_THREAD_KEYS:
                if os.environ.get(key) != val:
                    os.environ[key] = val
            target = 0 if n <= 1 else n
        else:
            if _INITIAL_ENV_THREADS is not None:
                for key, orig in _INITIAL_ENV_THREADS.items():
                    if orig is None:
                        os.environ.pop(key, None)
                    elif os.environ.get(key) != orig:
                        os.environ[key] = orig
            desired = (
                _PROCESS_DEFAULT_CV2_CAP
                if _PROCESS_DEFAULT_CV2_CAP is not None
                else _DEFAULT_CV2_THREADS
            )
            target = 0 if desired <= 1 else desired
        if target != _APPLIED_CV2_THREADS:
            try:
                cv2.setNumThreads(target)
                _APPLIED_CV2_THREADS = target
            except Exception:
                pass


def detect_devices() -> list[str]:
    """Probe available denoiser compute devices without retaining any persistent Metal lock."""
    devices: list[str] = []
    if pyoidn is not None:
        metal_dev = None
        try:
            metal_dev = pyoidn.Device(pyoidn.OIDN_DEVICE_TYPE_METAL)
            metal_dev.commit()
            if metal_dev.get_error() is None:
                devices.append("metal")
        except Exception:
            pass
        finally:
            if metal_dev is not None:
                try:
                    metal_dev.release()
                except Exception:
                    pass

        cpu_ok = False
        try:
            cpu_ok = bool(pyoidn.Device.is_cpu_available())
        except Exception:
            cpu_dev = None
            try:
                cpu_dev = pyoidn.Device(pyoidn.OIDN_DEVICE_TYPE_CPU)
                cpu_dev.commit()
                cpu_ok = cpu_dev.get_error() is None
            except Exception:
                cpu_ok = False
            finally:
                if cpu_dev is not None:
                    try:
                        cpu_dev.release()
                    except Exception:
                        pass
        if cpu_ok:
            devices.append("cpu")

    if "cpu" not in devices:
        devices.append("cpu")
    return devices


def probe_wgpu_adapter() -> str | None:
    """Safely probe for a usable WebGPU adapter without retaining a device."""
    try:
        import wgpu  # type: ignore[import-not-found]

        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None:
            return None
        info = dict(adapter.info) if getattr(adapter, "info", None) else {}
        return str(info.get("device") or info.get("backend_type") or "wgpu")
    except Exception:
        return None


def probe_gpu_profile(*, register: bool = True) -> GpuProfile:
    """Probe WGPU adapter capabilities and OIDN devices into a GpuProfile.

    Never raises if ``wgpu`` or a GPU adapter is unavailable.
    """
    oidn_devices = tuple(detect_devices())
    profile = GpuProfile(oidn_devices=oidn_devices)
    try:
        import wgpu  # type: ignore[import-not-found]

        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is not None:
            info = dict(adapter.info) if getattr(adapter, "info", None) else {}
            limits = dict(adapter.limits) if getattr(adapter, "limits", None) else {}
            profile = GpuProfile(
                available=True,
                backend=str(info.get("backend_type") or "wgpu"),
                device_name=str(info.get("device") or ""),
                vendor=str(info.get("vendor") or ""),
                device_type=str(info.get("adapter_type") or "unknown"),
                max_storage_buffer_binding_size=int(
                    limits.get("max-storage-buffer-binding-size")
                    or limits.get("max_storage_buffer_binding_size")
                    or 0
                ),
                max_buffer_size=int(
                    limits.get("max-buffer-size")
                    or limits.get("max_buffer_size")
                    or 0
                ),
                oidn_devices=oidn_devices,
            )
    except Exception:
        pass
    if register:
        set_gpu_profile(profile)
    return profile
