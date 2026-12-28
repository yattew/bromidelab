"""WebGPU WGSL compute accelerator for IEC 61966-2-1 sRGB uint8 -> linear Rec.2020 float32.

Matches `PillowImageDecoder.decode` in `bromidelab.adapters.decoder`.
Supports strip tiling when input or output exceeds `max_storage_buffer_binding_size`.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import logging
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any
import weakref

import numpy as np

from bromidelab.pipeline.context import CancelledError, CancelToken

log = logging.getLogger("bromidelab.gpu_raster")

_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "raster_linearize.wgsl"
_WG_SIZE = 16
_PARAMS_STRUCT = struct.Struct("<4I")
_BREAKER_MAX_CONSECUTIVE = 3
_BREAKER_COOLDOWN_S = 30.0
_OOM_RE = re.compile(r"\b(?:out[\s_-]?of[\s_-]?memory|outofmemory|oom)\b", re.IGNORECASE)


def _dispatch_dims(w: int, h: int) -> tuple[int, int]:
    return ((w + _WG_SIZE - 1) // _WG_SIZE, (h + _WG_SIZE - 1) // _WG_SIZE)


def _align_up_4(n: int) -> int:
    return (n + 3) & ~3


def _safe_destroy(buf: Any) -> None:
    if buf is None:
        return
    try:
        buf.destroy()
    except Exception:
        pass


class WgpuRasterLinearize:
    """Pooled WebGPU compute runner for sRGB uint8 -> linear Rec.2020 float32."""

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
        self._pipeline: Any = None
        self._bgl: Any = None
        self._params_buf: Any = None
        self._pool: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
        self._max_storage_bytes = 0
        self._inflight = 0
        self._disabled_reason: str | None = None
        self._consecutive_errors = 0
        self._last_error_time: float = 0.0
        self._retry_after_mono: float = 0.0
        self._cooldown_s = _BREAKER_COOLDOWN_S

    def _in_cooldown_locked(self) -> bool:
        return self._retry_after_mono > 0.0 and time.monotonic() < self._retry_after_mono

    def _reset_errors_locked(self) -> None:
        self._consecutive_errors = 0
        self._last_error_time = 0.0
        self._retry_after_mono = 0.0

    def _trip_breaker_locked(self, msg: str, exc: Exception, *, permanent: bool = False) -> None:
        if permanent:
            self._disabled_reason = f"{msg}: {exc}"
            log.warning("Disabling GPU raster linearize permanently: %s", self._disabled_reason)
            return
        self._consecutive_errors += 1
        self._last_error_time = time.monotonic()
        if self._consecutive_errors >= _BREAKER_MAX_CONSECUTIVE:
            self._retry_after_mono = self._last_error_time + self._cooldown_s
            log.warning(
                "GPU raster linearize breaker tripped (%d errors); cooling down %.0fs: %s",
                self._consecutive_errors,
                self._cooldown_s,
                exc,
            )
        else:
            log.warning("GPU raster linearize error (%d/%d): %s", self._consecutive_errors, _BREAKER_MAX_CONSECUTIVE, exc)

    def _clear_pool_locked(self) -> int:
        count = len(self._pool)
        while self._pool:
            _, slot = self._pool.popitem(last=False)
            for k in ("b_src", "b_dst", "b_read"):
                _safe_destroy(slot.get(k))
        return count

    def trim_pool(self) -> int:
        with self._lock:
            if self._inflight > 0:
                return 0
            return self._clear_pool_locked()

    def release(self, *, locked: bool = False) -> None:
        def _do() -> None:
            self._clear_pool_locked()
            _safe_destroy(self._params_buf)
            self._params_buf = None
            self._pipeline = None
            self._bgl = None
            if not self._external_device:
                self._device = None

        if locked:
            _do()
        else:
            with self._lock:
                _do()

    def _ensure_ready_locked(self) -> bool:
        if self._disabled_reason is not None or self._in_cooldown_locked():
            return False
        if self._pipeline is not None and self._device is not None:
            return True
        try:
            if self._wgpu is None:
                import wgpu as wgpu_mod

                self._wgpu = wgpu_mod
            if self._device is None:
                adapter = self._wgpu.gpu.request_adapter_sync(power_preference="high-performance")
                if adapter is None:
                    self._disabled_reason = "no WebGPU adapter"
                    return False
                self._device = adapter.request_device_sync()
            wgpu = self._wgpu
            dev = self._device
            limits = getattr(dev, "limits", {}) or {}
            self._max_storage_bytes = int(limits.get("max-storage-buffer-binding-size", 128 * 1024 * 1024))
            code = _SHADER_PATH.read_text(encoding="utf-8")
            module = dev.create_shader_module(code=code, label="raster_linearize")
            self._bgl = dev.create_bind_group_layout(
                entries=[
                    {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.uniform}},
                    {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
                    {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
                ],
                label="raster_linearize_bgl",
            )
            pl = dev.create_pipeline_layout(bind_group_layouts=[self._bgl], label="raster_linearize_pl")
            self._pipeline = dev.create_compute_pipeline(
                layout=pl,
                compute={"module": module, "entry_point": "raster_linearize_main"},
                label="raster_linearize_pipeline",
            )
            self._params_buf = dev.create_buffer(
                size=_PARAMS_STRUCT.size,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                label="raster_linearize_params",
            )
            return True
        except Exception as exc:
            self._trip_breaker_locked("raster_linearize init failed", exc, permanent=True)
            return False

    def _get_slot_locked(self, w: int, h: int, src_nbytes_aligned: int, dst_nbytes: int) -> dict[str, Any]:
        key = (w, h)
        slot = self._pool.get(key)
        if slot is None:
            wgpu = self._wgpu
            dev = self._device
            slot = {
                "b_src": dev.create_buffer(
                    size=src_nbytes_aligned,
                    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                    label=f"rl_src_{w}x{h}",
                ),
                "b_dst": dev.create_buffer(
                    size=dst_nbytes,
                    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
                    label=f"rl_dst_{w}x{h}",
                ),
                "b_read": dev.create_buffer(
                    size=dst_nbytes,
                    usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
                    label=f"rl_read_{w}x{h}",
                ),
            }
            self._pool[key] = slot
            while len(self._pool) > 4:
                _, old = self._pool.popitem(last=False)
                for k in ("b_src", "b_dst", "b_read"):
                    _safe_destroy(old.get(k))
        else:
            self._pool.move_to_end(key)
        return slot

    def linearize(
        self,
        rgb_u8: np.ndarray,
        *,
        cancel: CancelToken | None = None,
    ) -> np.ndarray | None:
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3 or rgb_u8.dtype != np.uint8:
            return None
        h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
        if h <= 0 or w <= 0:
            return None
        if cancel is not None:
            cancel.raise_if_cancelled("gpu_raster_linearize")

        with self._lock:
            if not self._ensure_ready_locked():
                return None
            max_bytes = self._max_storage_bytes
            row_dst_bytes = w * 3 * 4
            if row_dst_bytes > max_bytes:
                return None
            max_strip_h = max(1, max_bytes // row_dst_bytes)
            strip_h = min(h, max_strip_h)
            out = np.empty((h, w, 3), dtype=np.float32)

            self._inflight += 1
            try:
                dev = self._device
                wgpu = self._wgpu
                rgb_c = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
                for y0 in range(0, h, strip_h):
                    if cancel is not None:
                        cancel.raise_if_cancelled("gpu_raster_linearize")
                    sh = min(strip_h, h - y0)
                    strip = rgb_c[y0 : y0 + sh]
                    raw_bytes = strip.tobytes()
                    src_nbytes_aligned = _align_up_4(len(raw_bytes))
                    if src_nbytes_aligned != len(raw_bytes):
                        raw_bytes = raw_bytes + b"\x00" * (src_nbytes_aligned - len(raw_bytes))
                    dst_nbytes = w * sh * 3 * 4

                    slot = self._get_slot_locked(w, sh, src_nbytes_aligned, dst_nbytes)
                    dev.queue.write_buffer(slot["b_src"], 0, raw_bytes)
                    dev.queue.write_buffer(self._params_buf, 0, _PARAMS_STRUCT.pack(w, sh, 0, 0))
                    bg = dev.create_bind_group(
                        layout=self._bgl,
                        entries=[
                            {"binding": 0, "resource": {"buffer": self._params_buf, "offset": 0, "size": _PARAMS_STRUCT.size}},
                            {"binding": 1, "resource": {"buffer": slot["b_src"], "offset": 0, "size": src_nbytes_aligned}},
                            {"binding": 2, "resource": {"buffer": slot["b_dst"], "offset": 0, "size": dst_nbytes}},
                        ],
                    )
                    enc = dev.create_command_encoder()
                    cp = enc.begin_compute_pass()
                    cp.set_pipeline(self._pipeline)
                    cp.set_bind_group(0, bg)
                    gx, gy = _dispatch_dims(w, sh)
                    cp.dispatch_workgroups(gx, gy, 1)
                    cp.end()
                    enc.copy_buffer_to_buffer(slot["b_dst"], 0, slot["b_read"], 0, dst_nbytes)
                    dev.queue.submit([enc.finish()])

                    rbuf = slot["b_read"]
                    rbuf.map_sync(wgpu.MapMode.READ)
                    try:
                        mv = rbuf.read_mapped()
                        out[y0 : y0 + sh] = np.frombuffer(mv, dtype=np.float32, count=w * sh * 3).reshape((sh, w, 3))
                    finally:
                        rbuf.unmap()

                if not np.isfinite(out).all():
                    log.warning("Non-finite GPU raster linearize output; falling back to CPU")
                    return None
                self._reset_errors_locked()
                return out
            except CancelledError:
                raise
            except Exception as exc:
                self._trip_breaker_locked(
                    "GPU OOM during raster linearize" if _OOM_RE.search(str(exc)) else "raster linearize execution failed",
                    exc,
                    permanent=False,
                )
                return None
            finally:
                self._inflight = max(0, self._inflight - 1)


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: WgpuRasterLinearize | None = None
_BACKEND_CACHE: weakref.WeakKeyDictionary[Any, tuple[Any, WgpuRasterLinearize]] = weakref.WeakKeyDictionary()


def trim_gpu_raster_pool(wgpu_backend: Any | None = None) -> int:
    inst: WgpuRasterLinearize | None = None
    with _SINGLETON_LOCK:
        if wgpu_backend is not None:
            entry = _BACKEND_CACHE.get(wgpu_backend)
            if entry is not None:
                inst = entry[1]
        else:
            inst = _SINGLETON
    return 0 if inst is None else inst.trim_pool()


def release_gpu_raster(wgpu_backend: Any | None = None, *, _locked: bool = False) -> None:
    global _SINGLETON
    inst: WgpuRasterLinearize | None = None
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


def get_gpu_raster(wgpu_backend: Any | None = None) -> WgpuRasterLinearize | None:
    global _SINGLETON
    if wgpu_backend is not None:
        backend_lock = getattr(wgpu_backend, "_lock", None)
        stale: WgpuRasterLinearize | None = None
        result: WgpuRasterLinearize | None = None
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
                    result = WgpuRasterLinearize(device=dev, wgpu_mod=wgpu_mod, shared_lock=backend_lock)
                    _BACKEND_CACHE[wgpu_backend] = (dev, result)
                elif cached is not None:
                    stale = _BACKEND_CACHE.pop(wgpu_backend)[1]
        if stale is not None:
            stale.release()
        return result
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            _SINGLETON = WgpuRasterLinearize()
        return _SINGLETON


def try_linearize_srgb_to_rec2020_gpu(
    rgb_u8: np.ndarray,
    *,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> np.ndarray | None:
    if wgpu_backend is None:
        return None
    runner = get_gpu_raster(wgpu_backend=wgpu_backend)
    if runner is None:
        return None
    return runner.linearize(rgb_u8, cancel=cancel)
