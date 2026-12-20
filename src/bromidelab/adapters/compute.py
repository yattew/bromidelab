"""Compute thread-cap enforcement and device discovery for BromideLab v5."""

from __future__ import annotations

import os
import threading

import cv2

from bromidelab.contracts import ComputeProfile

try:
    import pyoidn
except ImportError:  # pragma: no cover - optional dependency
    pyoidn = None

_THREAD_LOCK = threading.Lock()
_DEFAULT_CV2_THREADS: int = int(cv2.getNumThreads())


def apply_thread_cap(profile: ComputeProfile) -> None:
    """Apply per-job thread cap to OpenCV and common BLAS/OpenMP env vars."""
    n = int(profile.max_threads)
    with _THREAD_LOCK:
        if n > 0:
            val = str(n)
            os.environ["OMP_NUM_THREADS"] = val
            os.environ["VECLIB_MAXIMUM_THREADS"] = val
            os.environ["OPENBLAS_NUM_THREADS"] = val
            try:
                cv2.setNumThreads(n)
            except Exception:
                pass
        else:
            try:
                if _DEFAULT_CV2_THREADS > 0:
                    cv2.setNumThreads(_DEFAULT_CV2_THREADS)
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
