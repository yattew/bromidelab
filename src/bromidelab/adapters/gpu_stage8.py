"""WebGPU WGSL compute accelerator for Stage 8 (inverse affine warp + vignette).

Matches `cv2.warpAffine(..., INTER_CUBIC | WARP_INVERSE_MAP, BORDER_REPLICATE)`
and `bromidelab.pipeline.kernels.apply_vignette` directly on uint8 RGB buffers,
avoiding large temporary float32 CPU allocations. Falls back cleanly to None on
any error or when wgpu is unavailable.
"""

from __future__ import annotations

import contextlib
import logging
import math
from pathlib import Path
import struct
import threading
import time
from typing import Any
import weakref

import cv2
import numpy as np

from bromidelab.models import EditParams

log = logging.getLogger("bromidelab.gpu_stage8")

_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "stage8_post.wgsl"
_WG_SIZE = 16
# 8x u32 + 16x f32 = 96 bytes matching Stage8Params in stage8_post.wgsl.
_PARAMS_STRUCT = struct.Struct("<8I16f")

_BREAKER_MAX_CONSECUTIVE = 3
_BREAKER_COOLDOWN_S = 30.0


def _dispatch_dims(w: int, h: int) -> tuple[int, int]:
    return ((w + _WG_SIZE - 1) // _WG_SIZE, (h + _WG_SIZE - 1) // _WG_SIZE)


def _safe_destroy(buf: Any) -> None:
    if buf is None:
        return
    try:
        buf.destroy()
    except Exception:
        pass


class WgpuStage8:
    """Shared-device WebGPU runner for Stage 8 inverse affine warp + vignette."""

    def __init__(
        self,
        *,
        device: Any,
        wgpu_mod: Any,
        shared_lock: threading.RLock | threading.Lock | None = None,
    ) -> None:
        self._device = device
        self._wgpu = wgpu_mod
        self._lock = shared_lock if shared_lock is not None else threading.Lock()
        self._pipeline: Any = None
        self._bind_group_layout: Any = None
        self._uniform_buf: Any = None
        self._src_buf: Any = None
        self._src_cap: int = 0
        self._dst_buf: Any = None
        self._dst_cap: int = 0
        self._read_buf: Any = None
        self._read_cap: int = 0
        self._init_failed: bool = False
        self._consecutive_errors: int = 0
        self._breaker_until: float = 0.0
        self._max_storage_bytes: int = self._query_max_storage_bytes()

    def _query_max_storage_bytes(self) -> int:
        try:
            limits = getattr(self._device, "limits", None)
            if isinstance(limits, dict):
                val = int(limits.get("max-storage-buffer-binding-size", 128 * 1024 * 1024))
                if val > 0:
                    return val
        except Exception:
            pass
        return 128 * 1024 * 1024

    def _ensure_pipeline(self) -> bool:
        if self._pipeline is not None:
            return True
        if self._init_failed:
            return False
        if self._device is None or self._wgpu is None:
            self._init_failed = True
            return False
        try:
            wgsl = _SHADER_PATH.read_text(encoding="utf-8")
            shader = self._device.create_shader_module(code=wgsl)
            self._pipeline = self._device.create_compute_pipeline(
                layout="auto",
                compute={"module": shader, "entry_point": "stage8_main"},
            )
            self._bind_group_layout = self._pipeline.get_bind_group_layout(0)
            self._uniform_buf = self._device.create_buffer(
                size=_PARAMS_STRUCT.size,
                usage=self._wgpu.BufferUsage.UNIFORM | self._wgpu.BufferUsage.COPY_DST,
            )
            return True
        except Exception as exc:
            log.warning("gpu_stage8 pipeline init failed: %s", exc)
            self._init_failed = True
            return False

    def _ensure_buffers(self, src_bytes: int, dst_bytes: int) -> bool:
        bu = self._wgpu.BufferUsage
        if self._src_buf is None or self._src_cap < src_bytes:
            _safe_destroy(self._src_buf)
            self._src_cap = src_bytes
            self._src_buf = self._device.create_buffer(
                size=src_bytes,
                usage=bu.STORAGE | bu.COPY_DST,
            )
        if self._dst_buf is None or self._dst_cap < dst_bytes:
            _safe_destroy(self._dst_buf)
            self._dst_cap = dst_bytes
            self._dst_buf = self._device.create_buffer(
                size=dst_bytes,
                usage=bu.STORAGE | bu.COPY_SRC,
            )
        if self._read_buf is None or self._read_cap < dst_bytes:
            _safe_destroy(self._read_buf)
            self._read_cap = dst_bytes
            self._read_buf = self._device.create_buffer(
                size=dst_bytes,
                usage=bu.MAP_READ | bu.COPY_DST,
            )
        return True

    def trim_pool(self) -> int:
        freed = 0
        with self._lock:
            for attr, cap_attr in (
                ("_src_buf", "_src_cap"),
                ("_dst_buf", "_dst_cap"),
                ("_read_buf", "_read_cap"),
            ):
                buf = getattr(self, attr, None)
                if buf is not None:
                    freed += int(getattr(self, cap_attr, 0))
                    _safe_destroy(buf)
                    setattr(self, attr, None)
                    setattr(self, cap_attr, 0)
        return freed

    def release(self, *, locked: bool = False) -> None:
        ctx = contextlib.nullcontext() if locked else self._lock
        with ctx:
            for attr in ("_src_buf", "_dst_buf", "_read_buf", "_uniform_buf"):
                _safe_destroy(getattr(self, attr, None))
                setattr(self, attr, None)
            self._src_cap = 0
            self._dst_cap = 0
            self._read_cap = 0
            self._pipeline = None
            self._bind_group_layout = None
            self._init_failed = True

    def _compute_src_row_range(
        self,
        *,
        in_h: int,
        out_w: int,
        out_y0: int,
        strip_h: int,
        is_exact_slice: bool,
        m_inv: np.ndarray | None,
        crop_x0: float,
        crop_y0: float,
    ) -> tuple[int, int]:
        if is_exact_slice:
            sy_min = int(round(out_y0 + crop_y0))
            sy_max = int(round(out_y0 + strip_h - 1 + crop_y0))
        else:
            assert m_inv is not None
            m10 = float(m_inv[1, 0])
            m11 = float(m_inv[1, 1])
            m12 = float(m_inv[1, 2])
            corners = (
                m10 * 0.0 + m11 * float(out_y0) + m12,
                m10 * float(out_w - 1) + m11 * float(out_y0) + m12,
                m10 * 0.0 + m11 * float(out_y0 + strip_h - 1) + m12,
                m10 * float(out_w - 1) + m11 * float(out_y0 + strip_h - 1) + m12,
            )
            sy_min = int(math.floor(min(corners))) - 2
            sy_max = int(math.floor(max(corners))) + 3
        sy_min = max(0, min(in_h - 1, sy_min))
        sy_max = max(sy_min, min(in_h - 1, sy_max))
        return sy_min, sy_max + 1

    def apply(
        self,
        src_u8: np.ndarray,
        *,
        out_w: int,
        out_h: int,
        edits: EditParams,
        m_inv: np.ndarray | None = None,
        is_exact_slice: bool = False,
        crop_x0: float = 0.0,
        crop_y0: float = 0.0,
        uv_box: tuple[float, float, float, float] | None = None,
        max_strip_rows: int | None = None,
    ) -> np.ndarray | None:
        if src_u8.ndim != 3 or src_u8.shape[2] != 3 or src_u8.dtype != np.uint8:
            return None
        if out_w <= 0 or out_h <= 0:
            return None
        now = time.monotonic()
        if now < self._breaker_until:
            return None
        if not is_exact_slice and m_inv is None:
            return None

        in_h, in_w, _ = src_u8.shape
        has_vig = abs(float(edits.vignette)) >= 1e-3
        flags = (1 if is_exact_slice else 0) | (2 if has_vig else 0)
        if uv_box is not None:
            vx0, vy0, vx1, vy1 = (float(uv_box[0]), float(uv_box[1]), float(uv_box[2]), float(uv_box[3]))
        else:
            vx0, vy0, vx1, vy1 = 0.0, 0.0, 1.0, 1.0
        mid = float(edits.vignette_midpoint) / 100.0
        vig_amt = (float(edits.vignette) / 100.0) * 0.65
        vig_edge0 = mid * 0.45
        vig_edge1 = 1.05

        if m_inv is not None:
            m00, m01, m02 = float(m_inv[0, 0]), float(m_inv[0, 1]), float(m_inv[0, 2])
            m10, m11, m12 = float(m_inv[1, 0]), float(m_inv[1, 1]), float(m_inv[1, 2])
        else:
            m00 = m11 = 1.0
            m01 = m02 = m10 = m12 = 0.0

        # Choose strip height so both input slice and output RGBA fit in storage limits.
        max_bytes = self._max_storage_bytes
        bytes_per_out_row = out_w * 4
        strip_h = out_h
        if max_strip_rows is not None and max_strip_rows > 0:
            strip_h = min(strip_h, int(max_strip_rows))
        if strip_h * bytes_per_out_row > max_bytes:
            strip_h = max(1, max_bytes // max(1, bytes_per_out_row))
        # Conservative bound for input slice when full image exceeds max_storage_bytes.
        full_src_bytes = ((in_w * in_h * 3 + 3) // 4) * 4
        if full_src_bytes > max_bytes and max_strip_rows is None:
            bytes_per_in_row = in_w * 3
            est_rows = max(1, (max_bytes - 16 * bytes_per_in_row) // max(1, bytes_per_in_row))
            strip_h = min(strip_h, max(64, est_rows))

        out_rgb = np.empty((out_h, out_w, 3), dtype=np.uint8)

        with self._lock:
            if not self._ensure_pipeline():
                return None
            try:
                for y0 in range(0, out_h, strip_h):
                    sh = min(strip_h, out_h - y0)
                    sy0, sy1 = self._compute_src_row_range(
                        in_h=in_h,
                        out_w=out_w,
                        out_y0=y0,
                        strip_h=sh,
                        is_exact_slice=is_exact_slice,
                        m_inv=m_inv,
                        crop_x0=crop_x0,
                        crop_y0=crop_y0,
                    )
                    src_slice = np.ascontiguousarray(src_u8[sy0:sy1], dtype=np.uint8)
                    raw_len = int(src_slice.nbytes)
                    padded_len = ((raw_len + 3) // 4) * 4
                    if padded_len > max_bytes:
                        return None
                    if padded_len == raw_len:
                        src_upload = src_slice
                    else:
                        src_upload = np.zeros(padded_len, dtype=np.uint8)
                        src_upload[:raw_len] = src_slice.ravel()

                    dst_bytes = out_w * sh * 4
                    if dst_bytes > max_bytes:
                        return None
                    self._ensure_buffers(padded_len, dst_bytes)

                    queue = self._device.queue
                    queue.write_buffer(self._src_buf, 0, src_upload)
                    params_bytes = _PARAMS_STRUCT.pack(
                        in_w,
                        sy1 - sy0,
                        out_w,
                        out_h,
                        y0,
                        sh,
                        sy0,
                        flags,
                        m00,
                        m01,
                        m02,
                        m10,
                        m11,
                        m12,
                        float(crop_x0),
                        float(crop_y0),
                        vx0,
                        vy0,
                        vx1,
                        vy1,
                        vig_amt,
                        vig_edge0,
                        vig_edge1,
                        0.0,
                    )
                    queue.write_buffer(self._uniform_buf, 0, params_bytes)

                    bind_group = self._device.create_bind_group(
                        layout=self._bind_group_layout,
                        entries=[
                            {"binding": 0, "resource": {"buffer": self._uniform_buf}},
                            {"binding": 1, "resource": {"buffer": self._src_buf, "offset": 0, "size": padded_len}},
                            {"binding": 2, "resource": {"buffer": self._dst_buf, "offset": 0, "size": dst_bytes}},
                        ],
                    )
                    encoder = self._device.create_command_encoder()
                    pass_enc = encoder.begin_compute_pass()
                    pass_enc.set_pipeline(self._pipeline)
                    pass_enc.set_bind_group(0, bind_group)
                    gx, gy = _dispatch_dims(out_w, sh)
                    pass_enc.dispatch_workgroups(gx, gy, 1)
                    pass_enc.end()
                    encoder.copy_buffer_to_buffer(self._dst_buf, 0, self._read_buf, 0, dst_bytes)
                    queue.submit([encoder.finish()])

                    self._read_buf.map_sync(self._wgpu.MapMode.READ, 0, dst_bytes)
                    try:
                        mapped = self._read_buf.read_mapped(0, dst_bytes)
                        rgba = np.frombuffer(mapped, dtype=np.uint8).reshape(sh, out_w, 4)
                        out_rgb[y0 : y0 + sh] = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
                    finally:
                        self._read_buf.unmap()

                self._consecutive_errors = 0
                return out_rgb
            except Exception as exc:
                self._consecutive_errors += 1
                if self._consecutive_errors >= _BREAKER_MAX_CONSECUTIVE:
                    self._breaker_until = time.monotonic() + _BREAKER_COOLDOWN_S
                    log.warning("gpu_stage8 circuit breaker tripped for %.0fs: %s", _BREAKER_COOLDOWN_S, exc)
                else:
                    log.warning("gpu_stage8 failed (fallback to CPU): %s", exc)
                return None


_SINGLETON_LOCK = threading.Lock()
_BACKEND_CACHE: weakref.WeakKeyDictionary[Any, tuple[Any, WgpuStage8]] = weakref.WeakKeyDictionary()


def get_gpu_stage8(wgpu_backend: Any | None) -> WgpuStage8 | None:
    if wgpu_backend is None:
        return None
    backend_lock = getattr(wgpu_backend, "_lock", None)
    stale: WgpuStage8 | None = None
    result: WgpuStage8 | None = None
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
                result = WgpuStage8(device=dev, wgpu_mod=wgpu_mod, shared_lock=backend_lock)
                _BACKEND_CACHE[wgpu_backend] = (dev, result)
            elif cached is not None:
                stale = _BACKEND_CACHE.pop(wgpu_backend)[1]
    if stale is not None:
        stale.release()
    return result


def trim_gpu_stage8_pool(wgpu_backend: Any | None = None) -> int:
    inst: WgpuStage8 | None = None
    with _SINGLETON_LOCK:
        if wgpu_backend is not None:
            entry = _BACKEND_CACHE.get(wgpu_backend)
            if entry is not None:
                inst = entry[1]
    if inst is None:
        return 0
    return inst.trim_pool()


def release_gpu_stage8(wgpu_backend: Any | None = None, *, _locked: bool = False) -> None:
    inst: WgpuStage8 | None = None
    with _SINGLETON_LOCK:
        if wgpu_backend is not None:
            entry = _BACKEND_CACHE.pop(wgpu_backend, None)
            if entry is not None:
                inst = entry[1]
    if inst is not None:
        inst.release(locked=_locked)


def try_apply_stage8_gpu(
    src_u8: np.ndarray,
    *,
    out_w: int,
    out_h: int,
    edits: EditParams,
    wgpu_backend: Any | None = None,
    m_inv: np.ndarray | None = None,
    is_exact_slice: bool = False,
    crop_x0: float = 0.0,
    crop_y0: float = 0.0,
    uv_box: tuple[float, float, float, float] | None = None,
    max_strip_rows: int | None = None,
) -> np.ndarray | None:
    runner = get_gpu_stage8(wgpu_backend=wgpu_backend)
    if runner is None:
        return None
    return runner.apply(
        src_u8,
        out_w=out_w,
        out_h=out_h,
        edits=edits,
        m_inv=m_inv,
        is_exact_slice=is_exact_slice,
        crop_x0=crop_x0,
        crop_y0=crop_y0,
        uv_box=uv_box,
        max_strip_rows=max_strip_rows,
    )
