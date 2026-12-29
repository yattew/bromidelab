"""WebGPU WGSL compute accelerator for exact box/area-weighted RGB float32 downsample.

Matches `cv2.resize(..., interpolation=cv2.INTER_AREA)` closely for both integer
and non-integer ratios. Supports both numpy-in/numpy-out and VRAM-resident
`GPUBuffer`-to-`GPUBuffer` chaining (zero full-frame readback).
"""

from __future__ import annotations

from collections import OrderedDict
import logging
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any

import numpy as np

from bromidelab.adapters.gpu_common import (
    BackendWeakCache,
    destroy_pool_slot,
    dispatch_dims,
    safe_destroy as _safe_destroy,
)
from bromidelab.pipeline.context import CancelledError, CancelToken

log = logging.getLogger("bromidelab.gpu_downsample")

_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "area_downsample.wgsl"
_WG_SIZE = 16
_PARAMS_STRUCT = struct.Struct("<4I")
_BREAKER_MAX_CONSECUTIVE = 3
_BREAKER_COOLDOWN_S = 30.0
_OOM_RE = re.compile(r"\b(?:out[\s_-]?of[\s_-]?memory|outofmemory|oom)\b", re.IGNORECASE)


def _dispatch_dims(w: int, h: int) -> tuple[int, int]:
    return dispatch_dims(w, h, _WG_SIZE)


class WgpuAreaDownsample:
    """Pooled WebGPU compute runner for area-weighted RGB float32 downsampling."""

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
        self._pool: OrderedDict[tuple[int, int, int, int], dict[str, Any]] = OrderedDict()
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
        if permanent or _OOM_RE.search(str(exc)):
            self._clear_pool_locked()
        if permanent:
            self._disabled_reason = f"{msg}: {exc}"
            log.warning("Disabling GPU area downsample permanently: %s", self._disabled_reason)
            return
        self._consecutive_errors += 1
        self._last_error_time = time.monotonic()
        if self._consecutive_errors >= _BREAKER_MAX_CONSECUTIVE:
            self._retry_after_mono = self._last_error_time + self._cooldown_s
            log.warning(
                "GPU area downsample breaker tripped (%d errors); cooling down %.0fs: %s",
                self._consecutive_errors,
                self._cooldown_s,
                exc,
            )
        else:
            log.warning("GPU area downsample error (%d/%d): %s", self._consecutive_errors, _BREAKER_MAX_CONSECUTIVE, exc)

    def _clear_pool_locked(self) -> int:
        count = len(self._pool)
        while self._pool:
            _, slot = self._pool.popitem(last=False)
            destroy_pool_slot(slot, ("b_src", "b_dst", "b_read"))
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
            module = dev.create_shader_module(code=code, label="area_downsample")
            self._bgl = dev.create_bind_group_layout(
                entries=[
                    {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.uniform}},
                    {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage}},
                    {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage}},
                ],
                label="area_downsample_bgl",
            )
            pl = dev.create_pipeline_layout(bind_group_layouts=[self._bgl], label="area_downsample_pl")
            self._pipeline = dev.create_compute_pipeline(
                layout=pl,
                compute={"module": module, "entry_point": "area_downsample_main"},
                label="area_downsample_pipeline",
            )
            self._params_buf = dev.create_buffer(
                size=_PARAMS_STRUCT.size,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                label="area_downsample_params",
            )
            return True
        except Exception as exc:
            _safe_destroy(self._params_buf)
            self._params_buf = None
            self._pipeline = None
            self._bgl = None
            self._trip_breaker_locked("area_downsample init failed", exc, permanent=True)
            return False

    def _get_slot_locked(self, src_w: int, src_h: int, dst_w: int, dst_h: int, *, need_src: bool, need_dst: bool, need_read: bool) -> dict[str, Any]:
        key = (src_w, src_h, dst_w, dst_h)
        slot = self._pool.get(key)
        if slot is None:
            slot = {}
            self._pool[key] = slot
            while len(self._pool) > 4:
                _, old = self._pool.popitem(last=False)
                for k in ("b_src", "b_dst", "b_read"):
                    _safe_destroy(old.get(k))
        else:
            self._pool.move_to_end(key)
        wgpu = self._wgpu
        dev = self._device
        src_nbytes = src_w * src_h * 3 * 4
        dst_nbytes = dst_w * dst_h * 3 * 4
        if need_src and "b_src" not in slot:
            slot["b_src"] = dev.create_buffer(
                size=src_nbytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                label=f"ds_src_{src_w}x{src_h}",
            )
        if need_dst and "b_dst" not in slot:
            slot["b_dst"] = dev.create_buffer(
                size=dst_nbytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
                label=f"ds_dst_{dst_w}x{dst_h}",
            )
        if need_read and "b_read" not in slot:
            slot["b_read"] = dev.create_buffer(
                size=dst_nbytes,
                usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
                label=f"ds_read_{dst_w}x{dst_h}",
            )
        return slot

    def _dispatch_buf_locked(
        self,
        src_buf: Any,
        src_w: int,
        src_h: int,
        dst_w: int,
        dst_h: int,
        *,
        out_buf: Any | None = None,
        readback: bool = False,
    ) -> tuple[Any, np.ndarray | None] | None:
        src_nbytes = src_w * src_h * 3 * 4
        dst_nbytes = dst_w * dst_h * 3 * 4
        dev = self._device
        wgpu = self._wgpu
        need_dst = out_buf is None
        slot = self._get_slot_locked(src_w, src_h, dst_w, dst_h, need_src=False, need_dst=need_dst, need_read=readback)
        target_buf = out_buf if out_buf is not None else slot["b_dst"]

        dev.queue.write_buffer(self._params_buf, 0, _PARAMS_STRUCT.pack(src_w, src_h, dst_w, dst_h))
        bg = dev.create_bind_group(
            layout=self._bgl,
            entries=[
                {"binding": 0, "resource": {"buffer": self._params_buf, "offset": 0, "size": _PARAMS_STRUCT.size}},
                {"binding": 1, "resource": {"buffer": src_buf, "offset": 0, "size": src_nbytes}},
                {"binding": 2, "resource": {"buffer": target_buf, "offset": 0, "size": dst_nbytes}},
            ],
        )
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        cp.set_pipeline(self._pipeline)
        cp.set_bind_group(0, bg)
        gx, gy = _dispatch_dims(dst_w, dst_h)
        cp.dispatch_workgroups(gx, gy, 1)
        cp.end()
        if readback:
            enc.copy_buffer_to_buffer(target_buf, 0, slot["b_read"], 0, dst_nbytes)
        dev.queue.submit([enc.finish()])

        arr: np.ndarray | None = None
        if readback:
            rbuf = slot["b_read"]
            rbuf.map_sync(wgpu.MapMode.READ)
            try:
                mv = rbuf.read_mapped()
                arr = np.frombuffer(mv, dtype=np.float32, count=dst_w * dst_h * 3).reshape((dst_h, dst_w, 3)).copy()
            finally:
                rbuf.unmap()
            if not np.isfinite(arr).all():
                log.warning("Non-finite GPU area downsample output; falling back to CPU")
                return None

        self._reset_errors_locked()
        return target_buf, arr

    def dispatch_buf(
        self,
        src_buf: Any,
        src_w: int,
        src_h: int,
        dst_w: int,
        dst_h: int,
        *,
        out_buf: Any | None = None,
        readback: bool = False,
        cancel: CancelToken | None = None,
    ) -> tuple[Any, np.ndarray | None] | None:
        if src_buf is None or src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
            return None
        if cancel is not None:
            cancel.raise_if_cancelled("gpu_area_downsample")
        src_nbytes = src_w * src_h * 3 * 4
        dst_nbytes = dst_w * dst_h * 3 * 4
        with self._lock:
            if not self._ensure_ready_locked():
                return None
            if src_nbytes > self._max_storage_bytes or dst_nbytes > self._max_storage_bytes:
                return None
            self._inflight += 1
            try:
                return self._dispatch_buf_locked(
                    src_buf,
                    src_w,
                    src_h,
                    dst_w,
                    dst_h,
                    out_buf=out_buf,
                    readback=readback,
                )
            except CancelledError:
                raise
            except Exception as exc:
                self._trip_breaker_locked(
                    "GPU OOM during area downsample" if _OOM_RE.search(str(exc)) else "area downsample execution failed",
                    exc,
                    permanent=False,
                )
                return None
            finally:
                self._inflight = max(0, self._inflight - 1)

    def downsample(
        self,
        src: np.ndarray,
        dst_w: int,
        dst_h: int,
        *,
        cancel: CancelToken | None = None,
    ) -> np.ndarray | None:
        if src.ndim != 3 or src.shape[2] != 3 or dst_w <= 0 or dst_h <= 0:
            return None
        src_h, src_w = int(src.shape[0]), int(src.shape[1])
        if src_h <= 0 or src_w <= 0:
            return None
        if cancel is not None:
            cancel.raise_if_cancelled("gpu_area_downsample")
        src_nbytes = src_w * src_h * 3 * 4
        dst_nbytes = dst_w * dst_h * 3 * 4
        with self._lock:
            if not self._ensure_ready_locked():
                return None
            if src_nbytes > self._max_storage_bytes or dst_nbytes > self._max_storage_bytes:
                return None
            # Hold _lock and _inflight across upload + dispatch + readback so pooled
            # b_src/b_dst cannot be evicted or destroyed before create_bind_group.
            self._inflight += 1
            try:
                src_c = np.ascontiguousarray(src, dtype=np.float32)
                slot = self._get_slot_locked(src_w, src_h, dst_w, dst_h, need_src=True, need_dst=True, need_read=True)
                self._device.queue.write_buffer(slot["b_src"], 0, src_c)
                res = self._dispatch_buf_locked(
                    slot["b_src"],
                    src_w,
                    src_h,
                    dst_w,
                    dst_h,
                    out_buf=slot["b_dst"],
                    readback=True,
                )
                return None if res is None else res[1]
            except CancelledError:
                raise
            except Exception as exc:
                self._trip_breaker_locked(
                    "GPU OOM during area downsample" if _OOM_RE.search(str(exc)) else "area downsample execution failed",
                    exc,
                    permanent=False,
                )
                return None
            finally:
                self._inflight = max(0, self._inflight - 1)


_CACHE: BackendWeakCache[WgpuAreaDownsample] = BackendWeakCache(
    lambda **kw: WgpuAreaDownsample(**kw)
)
_BACKEND_CACHE = _CACHE.backends


def trim_gpu_downsample_pool(wgpu_backend: Any | None = None) -> int:
    return _CACHE.trim(wgpu_backend)


def release_gpu_downsample(wgpu_backend: Any | None = None, *, _locked: bool = False) -> None:
    _CACHE.release(wgpu_backend, locked=_locked)


def get_gpu_downsample(wgpu_backend: Any | None = None) -> WgpuAreaDownsample | None:
    return _CACHE.get(wgpu_backend)


def try_area_downsample_gpu(
    src: np.ndarray,
    dst_w: int,
    dst_h: int,
    *,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> np.ndarray | None:
    if wgpu_backend is None:
        return None
    runner = get_gpu_downsample(wgpu_backend=wgpu_backend)
    if runner is None:
        return None
    return runner.downsample(src, dst_w, dst_h, cancel=cancel)


def dispatch_area_downsample_buf(
    src_buf: Any,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    *,
    wgpu_backend: Any | None = None,
    out_buf: Any | None = None,
    readback: bool = False,
    cancel: CancelToken | None = None,
) -> tuple[Any, np.ndarray | None] | None:
    if wgpu_backend is None:
        return None
    runner = get_gpu_downsample(wgpu_backend=wgpu_backend)
    if runner is None:
        return None
    return runner.dispatch_buf(
        src_buf,
        src_w,
        src_h,
        dst_w,
        dst_h,
        out_buf=out_buf,
        readback=readback,
        cancel=cancel,
    )
