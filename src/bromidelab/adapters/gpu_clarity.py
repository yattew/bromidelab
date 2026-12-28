"""WebGPU WGSL compute accelerator for coarse Clarity separable Gaussian blur.

Clean-room 2-pass (sep_blur_h, sep_blur_v) f32 implementation matching
`scipy.ndimage.gaussian_filter(grid_f32, sigma=sigma, mode="reflect")`.
Shares `wgpu_backend._device` and `wgpu_backend._lock` via WeakKeyDictionary,
uses a bounded buffer pool and 3-error/30s circuit breaker, and returns `None`
cleanly on any unsupported sigma, GPU error, or non-finite output so callers
fall back to CPU seamlessly.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import logging
import math
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any
import weakref

import numpy as np

from bromidelab.pipeline.context import CancelledError, CancelToken

log = logging.getLogger("bromidelab.gpu_clarity")

_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "clarity_coarse.wgsl"
_WG_SIZE = 16
_MAX_RADIUS = 47
_KERNEL_SLOTS = 48  # 12 * vec4<f32>
_SCIPY_TRUNCATE = 4.0

# Uniform struct matching ClarityBlurParams in clarity_coarse.wgsl:
# vec4<u32> (w, h, radius, _pad) + 12x vec4<f32> weights = 208 bytes.
_PARAMS_STRUCT = struct.Struct("<4I48f")

_BREAKER_MAX_CONSECUTIVE = 3
_BREAKER_COOLDOWN_S = 30.0
_OOM_RE = re.compile(r"\b(?:out[\s_-]?of[\s_-]?memory|outofmemory|oom)\b", re.IGNORECASE)

_PASS_NAMES = ("sep_blur_h", "sep_blur_v")
_KERNEL_CACHE: dict[float, tuple[int, tuple[float, ...]]] = {}


def _dispatch_dims(w: int, h: int) -> tuple[int, int]:
    return ((w + _WG_SIZE - 1) // _WG_SIZE, (h + _WG_SIZE - 1) // _WG_SIZE)


def _safe_destroy(buf: Any) -> None:
    if buf is None:
        return
    try:
        buf.destroy()
    except Exception:
        pass


def _destroy_pool_slot(slot: dict[str, Any]) -> None:
    for key in ("b_in", "b_tmp", "b_out", "b_stage"):
        _safe_destroy(slot.get(key))


def _gaussian_half_kernel(sigma: float) -> tuple[int, tuple[float, ...]] | None:
    """Compute normalized half-kernel weights matching scipy truncate=4.0."""
    s = float(sigma)
    if not math.isfinite(s) or s <= 0.0:
        return None
    radius = int(_SCIPY_TRUNCATE * s + 0.5)
    if radius > _MAX_RADIUS:
        return None
    if radius <= 0:
        weights = [1.0] + [0.0] * (_KERNEL_SLOTS - 1)
        return (0, tuple(weights))
    key = round(s, 5)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    inv_2s2 = 1.0 / (2.0 * s * s)
    raw = [math.exp(-(k * k) * inv_2s2) for k in range(radius + 1)]
    norm = raw[0] + 2.0 * sum(raw[1:])
    weights = [w / norm for w in raw]
    if len(weights) < _KERNEL_SLOTS:
        weights.extend([0.0] * (_KERNEL_SLOTS - len(weights)))
    result = (radius, tuple(weights[:_KERNEL_SLOTS]))
    _KERNEL_CACHE[key] = result
    return result


class WgpuClarityBlur:
    """Pooled WebGPU compute runner for single-channel coarse Clarity Gaussian blur."""

    def __init__(
        self,
        *,
        device: Any = None,
        wgpu_mod: Any = None,
        shared_lock: threading.Lock | None = None,
    ) -> None:
        self._lock = shared_lock if shared_lock is not None else threading.Lock()
        self._wgpu = wgpu_mod
        self._device = device
        self._external_device = device is not None
        self._pipelines: dict[str, Any] = {}
        self._bgl: dict[str, Any] = {}
        self._params_buf: Any = None
        self._pool: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
        self._max_storage_bytes = 0
        self._max_buffer_bytes = 0
        self._inflight = 0
        self._disabled_reason: str | None = None
        self._consecutive_errors = 0
        self._last_error_time: float = 0.0
        self._retry_after_mono: float = 0.0
        self._cooldown_s = _BREAKER_COOLDOWN_S

    def _clear_pool_locked(self) -> int:
        count = len(self._pool)
        while self._pool:
            _, slot = self._pool.popitem(last=False)
            _destroy_pool_slot(slot)
        return count

    def trim_pool(self) -> int:
        """Release pooled clarity blur GPU buffers safely when idle."""
        with self._lock:
            if self._inflight > 0:
                return 0
            return self._clear_pool_locked()

    def _in_cooldown_locked(self) -> bool:
        return self._retry_after_mono > 0.0 and time.monotonic() < self._retry_after_mono

    def _reset_errors_locked(self) -> None:
        self._consecutive_errors = 0
        self._last_error_time = 0.0
        self._retry_after_mono = 0.0

    def _trip_breaker_locked(
        self,
        reason: str,
        exc: Exception | None = None,
        *,
        permanent: bool = False,
    ) -> None:
        detail = f"{reason} ({exc})" if exc is not None else reason
        if permanent:
            if self._disabled_reason is None:
                self._disabled_reason = reason
                log.warning("Disabling wgpu clarity blur (fallback to CPU): %s", detail)
            self._release_locked()
            return

        now = time.monotonic()
        self._consecutive_errors += 1
        self._last_error_time = now
        self._clear_pool_locked()

        if self._consecutive_errors >= _BREAKER_MAX_CONSECUTIVE:
            self._disabled_reason = reason
            log.warning(
                "Disabling wgpu clarity blur after %d consecutive failures: %s",
                self._consecutive_errors,
                detail,
            )
            self._release_locked()
        else:
            self._retry_after_mono = now + self._cooldown_s
            log.warning(
                "Transient wgpu clarity blur error (%d/%d), cooling down %.1fs (fallback to CPU): %s",
                self._consecutive_errors,
                _BREAKER_MAX_CONSECUTIVE,
                self._cooldown_s,
                detail,
            )

    def _release_locked(self) -> None:
        self._clear_pool_locked()
        _safe_destroy(self._params_buf)
        self._params_buf = None
        self._pipelines.clear()
        self._bgl.clear()
        self._device = None
        self._consecutive_errors = 0
        self._last_error_time = 0.0
        self._retry_after_mono = 0.0
        if self._external_device and self._disabled_reason is None:
            self._disabled_reason = "external_device_released"

    def release(self, *, locked: bool = False) -> None:
        """Destroy pooled buffers, uniform buffer, pipelines, and drop device reference."""
        if locked:
            self._release_locked()
            return
        with self._lock:
            self._release_locked()

    def _ensure_ready_locked(self) -> bool:
        if self._disabled_reason is not None or self._in_cooldown_locked():
            return False
        if self._pipelines:
            return True
        try:
            wgpu = self._wgpu
            if wgpu is None:
                try:
                    import wgpu as _wgpu  # type: ignore[import-not-found]
                except ImportError as exc:
                    self._trip_breaker_locked("wgpu module unavailable", exc, permanent=True)
                    return False
                wgpu = _wgpu
                self._wgpu = wgpu

            device = self._device
            if device is None:
                adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
                if adapter is None:
                    self._trip_breaker_locked("no WebGPU adapter available", permanent=True)
                    return False
                device = adapter.request_device_sync()
                self._device = device

            limits = getattr(device, "limits", {}) or {}
            self._max_storage_bytes = int(limits.get("max-storage-buffer-binding-size", 128_000_000))
            self._max_buffer_bytes = int(limits.get("max-buffer-size", 256_000_000))

            code = _SHADER_PATH.read_text(encoding="utf-8")
            shader = device.create_shader_module(code=code, label="bromidelab_clarity_coarse")
            pipelines: dict[str, Any] = {}
            for ep in _PASS_NAMES:
                pipelines[ep] = device.create_compute_pipeline(
                    layout="auto",
                    compute={"module": shader, "entry_point": ep},
                    label=ep,
                )
            self._pipelines = pipelines
            self._bgl = {ep: p.get_bind_group_layout(0) for ep, p in pipelines.items()}
            self._params_buf = device.create_buffer(
                size=_PARAMS_STRUCT.size,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                label="clarity_blur_params",
            )
            self._reset_errors_locked()
            return True
        except Exception as exc:
            self._trip_breaker_locked("shader/pipeline init failed", exc, permanent=False)
            return False

    def _get_or_create_slot_locked(self, w: int, h: int) -> dict[str, Any]:
        key = (w, h)
        slot = self._pool.get(key)
        if slot is not None:
            self._pool.move_to_end(key)
            return slot

        nbytes = w * h * 4
        while len(self._pool) >= 4:
            _, evicted = self._pool.popitem(last=False)
            _destroy_pool_slot(evicted)

        dev = self._device
        wgpu = self._wgpu
        usage_rw = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC
        usage_stage = wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST
        slot = {
            "nbytes": nbytes,
            "b_in": dev.create_buffer(size=nbytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST, label="clarity_in"),
            "b_tmp": dev.create_buffer(size=nbytes, usage=usage_rw, label="clarity_tmp"),
            "b_out": dev.create_buffer(size=nbytes, usage=usage_rw, label="clarity_out"),
            "b_stage": dev.create_buffer(size=nbytes, usage=usage_stage, label="clarity_stage"),
            "bg_h": None,
            "bg_v": None,
        }
        slot["bg_h"] = dev.create_bind_group(
            layout=self._bgl["sep_blur_h"],
            entries=[
                {"binding": 0, "resource": {"buffer": self._params_buf}},
                {"binding": 1, "resource": {"buffer": slot["b_in"]}},
                {"binding": 2, "resource": {"buffer": slot["b_tmp"]}},
            ],
        )
        slot["bg_v"] = dev.create_bind_group(
            layout=self._bgl["sep_blur_v"],
            entries=[
                {"binding": 0, "resource": {"buffer": self._params_buf}},
                {"binding": 1, "resource": {"buffer": slot["b_tmp"]}},
                {"binding": 2, "resource": {"buffer": slot["b_out"]}},
            ],
        )
        self._pool[key] = slot
        return slot

    def gaussian_blur(
        self,
        grid_f32: np.ndarray,
        sigma: float,
        *,
        cancel: CancelToken | None = None,
    ) -> np.ndarray | None:
        if grid_f32.ndim != 2 or grid_f32.size == 0:
            return None
        kernel = _gaussian_half_kernel(sigma)
        if kernel is None:
            return None
        radius, weights = kernel
        h, w = int(grid_f32.shape[0]), int(grid_f32.shape[1])
        if radius == 0:
            return np.ascontiguousarray(grid_f32, dtype=np.float32).copy()

        src = np.ascontiguousarray(grid_f32, dtype=np.float32)
        nbytes = int(src.nbytes)

        with self._lock:
            if cancel is not None:
                cancel.raise_if_cancelled("clarity_blur")
            if not self._ensure_ready_locked():
                return None
            if nbytes > self._max_storage_bytes or nbytes > self._max_buffer_bytes:
                return None
            self._inflight += 1
            try:
                slot = self._get_or_create_slot_locked(w, h)
                dev = self._device
                params_bytes = _PARAMS_STRUCT.pack(w, h, radius, 0, *weights)
                dev.queue.write_buffer(self._params_buf, 0, params_bytes)
                dev.queue.write_buffer(slot["b_in"], 0, src)

                gx, gy = _dispatch_dims(w, h)
                enc = dev.create_command_encoder(label="clarity_blur")
                cp = enc.begin_compute_pass(label="clarity_blur_pass")
                cp.set_pipeline(self._pipelines["sep_blur_h"])
                cp.set_bind_group(0, slot["bg_h"])
                cp.dispatch_workgroups(gx, gy, 1)
                cp.set_pipeline(self._pipelines["sep_blur_v"])
                cp.set_bind_group(0, slot["bg_v"])
                cp.dispatch_workgroups(gx, gy, 1)
                cp.end()
                enc.copy_buffer_to_buffer(slot["b_out"], 0, slot["b_stage"], 0, nbytes)
                dev.queue.submit([enc.finish()])

                b_stage = slot["b_stage"]
                b_stage.map_sync(self._wgpu.MapMode.READ, 0, nbytes)
                try:
                    raw = b_stage.read_mapped(0, nbytes)
                    result = np.frombuffer(raw, dtype=np.float32).reshape(h, w).copy()
                finally:
                    b_stage.unmap()

                if not np.isfinite(result).all():
                    log.warning("Non-finite GPU clarity blur output; falling back to CPU")
                    return None

                self._reset_errors_locked()
                return result
            except CancelledError:
                raise
            except Exception as exc:
                if _OOM_RE.search(str(exc)):
                    self._trip_breaker_locked("GPU OOM during clarity blur", exc, permanent=False)
                else:
                    self._trip_breaker_locked("clarity blur execution failed", exc, permanent=False)
                return None
            finally:
                self._inflight = max(0, self._inflight - 1)


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: WgpuClarityBlur | None = None
_BACKEND_CACHE: weakref.WeakKeyDictionary[Any, tuple[Any, WgpuClarityBlur]] = weakref.WeakKeyDictionary()


def trim_gpu_clarity_pool(wgpu_backend: Any | None = None) -> int:
    """Release pooled clarity blur buffers for wgpu_backend (or singleton if None) when idle."""
    inst: WgpuClarityBlur | None = None
    with _SINGLETON_LOCK:
        if wgpu_backend is not None:
            entry = _BACKEND_CACHE.get(wgpu_backend)
            if entry is not None:
                inst = entry[1]
        else:
            inst = _SINGLETON
    if inst is None:
        return 0
    return inst.trim_pool()


def release_gpu_clarity(wgpu_backend: Any | None = None, *, _locked: bool = False) -> None:
    """Pop and release cached WgpuClarityBlur for wgpu_backend (or singleton if None)."""
    global _SINGLETON
    inst: WgpuClarityBlur | None = None
    with _SINGLETON_LOCK:
        if wgpu_backend is not None:
            entry = _BACKEND_CACHE.pop(wgpu_backend, None)
            if entry is not None:
                inst = entry[1]
        elif _SINGLETON is not None:
            inst = _SINGLETON
            _SINGLETON = None
    if inst is not None:
        inst.release(locked=_locked)


def get_gpu_clarity(wgpu_backend: Any | None = None) -> WgpuClarityBlur | None:
    """Return a cached WgpuClarityBlur instance (reusing wgpu_backend device & lock safely)."""
    global _SINGLETON
    if wgpu_backend is not None:
        backend_lock = getattr(wgpu_backend, "_lock", None)
        stale: WgpuClarityBlur | None = None
        result: WgpuClarityBlur | None = None
        lock_ctx = backend_lock if backend_lock is not None else contextlib.nullcontext()
        with lock_ctx:
            dev = getattr(wgpu_backend, "_device", None)
            wgpu_mod = getattr(wgpu_backend, "_wgpu", None)
            with _SINGLETON_LOCK:
                cached = _BACKEND_CACHE.get(wgpu_backend)
                if dev is not None and wgpu_mod is not None:
                    if cached is not None and cached[0] is dev:
                        return cached[1]
                    if cached is not None:
                        stale = _BACKEND_CACHE.pop(wgpu_backend)[1]
                    result = WgpuClarityBlur(device=dev, wgpu_mod=wgpu_mod, shared_lock=backend_lock)
                    _BACKEND_CACHE[wgpu_backend] = (dev, result)
                elif cached is not None:
                    stale = _BACKEND_CACHE.pop(wgpu_backend)[1]
        if stale is not None:
            stale.release()
        return result
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            _SINGLETON = WgpuClarityBlur()
        return _SINGLETON


def try_clarity_gaussian_gpu(
    grid_f32: np.ndarray,
    sigma: float,
    *,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> np.ndarray | None:
    """Convenience entry point for GPU coarse Clarity Gaussian blur with CPU fallback."""
    if wgpu_backend is None:
        return None
    runner = get_gpu_clarity(wgpu_backend=wgpu_backend)
    if runner is None:
        return None
    return runner.gaussian_blur(grid_f32, sigma, cancel=cancel)
