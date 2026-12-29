"""Shared stdlib helpers for WebGPU adapters in BromideLab."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import contextlib
import math
import threading
from typing import Any, Generic, TypeVar
import weakref

T = TypeVar("T")

_KERNEL_CACHE: dict[tuple[Any, ...], tuple[int, tuple[float, ...]]] = {}


def dispatch_dims(w: int, h: int, wg_size: int = 16) -> tuple[int, int]:
    """Return 2D compute workgroup dispatch counts covering (w, h)."""
    return ((w + wg_size - 1) // wg_size, (h + wg_size - 1) // wg_size)


def safe_destroy(buf: Any) -> None:
    """Destroy a GPU buffer if present, suppressing driver teardown errors."""
    if buf is None:
        return
    try:
        buf.destroy()
    except Exception:
        pass


def destroy_pool_slot(slot: dict[str, Any], keys: Sequence[str]) -> None:
    """Destroy every named buffer present in a pooled GPU slot dict."""
    for key in keys:
        safe_destroy(slot.get(key))


def gaussian_half_kernel(
    sigma: float,
    *,
    max_radius: int,
    kernel_slots: int,
    sigma_mult: float = 4.0,
    scipy_mode: bool = False,
) -> tuple[int, tuple[float, ...]] | None:
    """Compute a normalized Gaussian half-kernel padded to kernel_slots floats.

    When scipy_mode is True, matches scipy.ndimage.gaussian_filter(truncate=sigma_mult)
    and returns None for non-positive, non-finite, or oversized sigmas.
    """
    if scipy_mode:
        s = float(sigma)
        if not math.isfinite(s) or s <= 0.0:
            return None
        radius = int(sigma_mult * s + 0.5)
        if radius > max_radius:
            return None
        if radius <= 0:
            weights = [1.0] + [0.0] * (kernel_slots - 1)
            return (0, tuple(weights))
    else:
        s = max(float(sigma), 1e-4)
        radius = min(max_radius, max(1, int(math.ceil(sigma_mult * s))))

    key = (round(s, 5), max_radius, kernel_slots, sigma_mult, scipy_mode)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    inv_2s2 = 1.0 / (2.0 * s * s)
    raw = [math.exp(-(k * k) * inv_2s2) for k in range(radius + 1)]
    norm = raw[0] + 2.0 * sum(raw[1:])
    weights = [w / norm for w in raw]
    if len(weights) < kernel_slots:
        weights.extend([0.0] * (kernel_slots - len(weights)))
    result = (radius, tuple(weights[:kernel_slots]))
    _KERNEL_CACHE[key] = result
    return result


class BackendWeakCache(Generic[T]):
    """WeakKeyDictionary cache binding GPU runners to WgpuRenderBackend devices.

    Lock ordering always matches WgpuRenderBackend._release_locked():
    backend._lock -> self._lock.
    """

    def __init__(
        self,
        factory: Callable[..., T],
        *,
        check_recovery: bool = False,
        supports_singleton: bool = True,
    ) -> None:
        self._factory = factory
        self._check_recovery = check_recovery
        self._supports_singleton = supports_singleton
        self._lock = threading.Lock()
        self.backends: weakref.WeakKeyDictionary[Any, tuple[Any, T]] = weakref.WeakKeyDictionary()
        self.singleton: T | None = None

    def get(self, wgpu_backend: Any | None = None) -> T | None:
        """Return a cached runner for wgpu_backend (or the optional standalone singleton)."""
        if wgpu_backend is not None:
            backend_lock = getattr(wgpu_backend, "_lock", None)
            stale: T | None = None
            result: T | None = None
            lock_ctx = backend_lock if backend_lock is not None else contextlib.nullcontext()
            with lock_ctx:
                dev = getattr(wgpu_backend, "_device", None)
                wgpu_mod = getattr(wgpu_backend, "_wgpu", None)
                with self._lock:
                    cached = self.backends.get(wgpu_backend)
                    if dev is not None and wgpu_mod is not None:
                        if cached is not None and cached[0] is dev:
                            runner = cached[1]
                            if (
                                not self._check_recovery
                                or getattr(runner, "_disabled_reason", None) is None
                                or not runner._recovery_ready()
                            ):
                                return runner
                        if cached is not None:
                            stale = self.backends.pop(wgpu_backend)[1]
                        result = self._factory(
                            device=dev,
                            wgpu_mod=wgpu_mod,
                            shared_lock=backend_lock,
                        )
                        self.backends[wgpu_backend] = (dev, result)
                    elif cached is not None:
                        stale = self.backends.pop(wgpu_backend)[1]
            if stale is not None:
                stale.release()
            return result

        if not self._supports_singleton:
            return None
        with self._lock:
            if (
                self._check_recovery
                and self.singleton is not None
                and getattr(self.singleton, "_disabled_reason", None) is not None
                and self.singleton._recovery_ready()
            ):
                self.singleton = None
            if self.singleton is None:
                self.singleton = self._factory()
            return self.singleton

    def trim(self, wgpu_backend: Any | None = None) -> int:
        """Release pooled GPU buffers for wgpu_backend (or singleton if None) when idle."""
        inst: T | None = None
        with self._lock:
            if wgpu_backend is not None:
                entry = self.backends.get(wgpu_backend)
                if entry is not None:
                    inst = entry[1]
            elif self._supports_singleton:
                inst = self.singleton
        return 0 if inst is None else inst.trim_pool()

    def release(self, wgpu_backend: Any | None = None, *, locked: bool = False) -> None:
        """Pop and release the cached runner for wgpu_backend (or singleton if None)."""
        inst: T | None = None
        with self._lock:
            if wgpu_backend is not None:
                entry = self.backends.pop(wgpu_backend, None)
                if entry is not None:
                    inst = entry[1]
            elif self._supports_singleton and self.singleton is not None:
                inst = self.singleton
                self.singleton = None
        if inst is not None:
            inst.release(locked=locked)
