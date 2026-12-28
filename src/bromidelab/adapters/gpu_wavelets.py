"""WebGPU WGSL compute accelerator for 4-scale opponent-chroma Garrote wavelets.

Clean-room multi-pass GPU implementation matching CPU
`_apply_opponent_chroma_wavelets` in `bromidelab.adapters.denoiser`. Uses storage
buffers only (zero optional WebGPU features), bounded buffer pooling keyed by
frame shape, bind-group reuse, and clean fallback to CPU on any GPU error or
buffer limit exceedance.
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

import cv2
import numpy as np

from bromidelab.hardware import detect_total_ram_gb
from bromidelab.pipeline.context import CancelledError, CancelToken

log = logging.getLogger("bromidelab.gpu_wavelets")

_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "chroma_wavelets.wgsl"
_WG_SIZE = 16
_MAX_RADIUS = 18
_KERNEL_SLOTS = 20  # 5 * vec4<f32>

# Tiling constants for frames exceeding buffer or unified-memory limits.
_TILE_MAX_DIM = 4096
_TILE_MIN_STEP = 32
_TILE_ALIGN = 4  # matches max downsample factor (ds=4) for grid phase alignment
_BYTES_PER_PIXEL_AUX = 16
_BYTES_PER_PIXEL_SLOT = 78  # 3*12 (raw,oidn,stage) + 16 (aux) + 3*8 (cur,acc,tmp) + 2 (small_b)
_UNIFIED_MEM_THRESHOLD_GB = 16.5
_UNIFIED_MEM_SLOT_CAP_BYTES = 512_000_000
_DEFAULT_SLOT_CAP_BYTES = 2_000_000_000

# Bounded circuit breaker thresholds for transient execution errors.
_BREAKER_MAX_CONSECUTIVE = 3
_BREAKER_COOLDOWN_S = 30.0
_OOM_RE = re.compile(r"\b(?:out[\s_-]?of[\s_-]?memory|outofmemory|oom)\b", re.IGNORECASE)

# Uniform struct matching WaveletParams in chroma_wavelets.wgsl:
# 3x vec4<u32> + 2x vec4<f32> + 5x vec4<f32> = 160 bytes.
_PARAMS_STRUCT = struct.Struct("<12I28f")
_MAX_UNIFORM_SLOTS = 20  # prep + edge + 4 scales * 4 passes + recombine

_Y_WEIGHTS_MAT = np.array([[0.2627, 0.6780, 0.0593]], dtype=np.float32)

_PASS_NAMES = (
    "prep_pass",
    "edge_protect_pass",
    "blur_h_pass",
    "blur_v_pass",
    "downsample_area_pass",
    "blur_v_shrink_pass",
    "shrink_upsample_pass",
    "recombine_pass",
)

_FULL_SIGMAS = (1.6, 4.0, 9.5, 22.0)
_PROXY_SIGMAS = _FULL_SIGMAS
_MULTS = (2.0, 1.75, 1.50, 1.25)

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
    for key in (
        "b_raw",
        "b_oidn",
        "b_stage",
        "b_aux",
        "b_c_cur",
        "b_c_acc",
        "b_c_tmp",
        "b_small_b",
    ):
        _safe_destroy(slot.get(key))


def _gaussian_half_kernel(sigma: float) -> tuple[int, tuple[float, ...]]:
    key = round(float(sigma), 5)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    s = max(float(sigma), 1e-4)
    radius = min(_MAX_RADIUS, max(1, int(math.ceil(3.0 * s))))
    inv_2s2 = 1.0 / (2.0 * s * s)
    raw = [math.exp(-(k * k) * inv_2s2) for k in range(radius + 1)]
    norm = raw[0] + 2.0 * sum(raw[1:])
    weights = [w / norm for w in raw]
    if len(weights) < _KERNEL_SLOTS:
        weights.extend([0.0] * (_KERNEL_SLOTS - len(weights)))
    result = (radius, tuple(weights[:_KERNEL_SLOTS]))
    _KERNEL_CACHE[key] = result
    return result


def _wavelet_halo(is_proxy: bool) -> int:
    """Exact full-resolution spatial support halo for the 4-scale wavelet cascade."""
    sigmas = _PROXY_SIGMAS if is_proxy else _FULL_SIGMAS
    chain = 0
    for sigma_px in sigmas:
        if sigma_px >= 8.0:
            ds = 4 if sigma_px >= 16.0 else 2
            r_ds, _ = _gaussian_half_kernel(sigma_px / ds)
            # Covers area downsample + separable blur radius + bilinear upsample.
            chain += (r_ds + 1) * ds
        else:
            r, _ = _gaussian_half_kernel(sigma_px)
            chain += r
    # Edge-protect Sobel needs radius 1, always strictly dominated by scale 0 (>= 4).
    halo = max(1, chain)
    return ((halo + _TILE_ALIGN - 1) // _TILE_ALIGN) * _TILE_ALIGN


def _compute_tile_steps(
    w: int,
    h: int,
    max_tile_pixels: int,
    halo: int,
) -> tuple[int, int] | None:
    """Compute aligned interior tile steps (step_x, step_y) respecting pixel budget."""
    if max_tile_pixels < _TILE_MIN_STEP * _TILE_MIN_STEP:
        return None
    side = min(_TILE_MAX_DIM, int(math.isqrt(max_tile_pixels)))
    if w <= h:
        max_tw = min(w, side)
        if max_tw < w:
            max_tw &= ~(_TILE_ALIGN - 1)
        if max_tw < _TILE_MIN_STEP:
            return None
        max_th = min(h, _TILE_MAX_DIM, max_tile_pixels // max_tw)
        if max_th < h:
            max_th &= ~(_TILE_ALIGN - 1)
    else:
        max_th = min(h, side)
        if max_th < h:
            max_th &= ~(_TILE_ALIGN - 1)
        if max_th < _TILE_MIN_STEP:
            return None
        max_tw = min(w, _TILE_MAX_DIM, max_tile_pixels // max_th)
        if max_tw < w:
            max_tw &= ~(_TILE_ALIGN - 1)
    if max_tw < _TILE_MIN_STEP or max_th < _TILE_MIN_STEP:
        return None
    step_x = w if max_tw >= w else ((max_tw - 2 * halo) & ~(_TILE_ALIGN - 1))
    step_y = h if max_th >= h else ((max_th - 2 * halo) & ~(_TILE_ALIGN - 1))
    if step_x < _TILE_MIN_STEP or step_y < _TILE_MIN_STEP:
        return None
    return step_x, step_y


def _hh1_sigma(plane: np.ndarray) -> float:
    h2, w2 = (plane.shape[0] // 2) * 2, (plane.shape[1] // 2) * 2
    if h2 < 4 or w2 < 4:
        return 0.0025
    hh = (
        plane[:h2:2, :w2:2]
        - plane[:h2:2, 1:w2:2]
        - plane[1:h2:2, :w2:2]
        + plane[1:h2:2, 1:w2:2]
    ) * np.float32(0.5)
    return float(np.median(np.abs(hh)) / 0.6745)


def _estimate_chroma_sigmas(
    raw_f: np.ndarray,
    *,
    is_proxy: bool,
    noise_sigma: float,
) -> tuple[float, float]:
    """Fast host-side HH1 chroma noise sigma estimation using strided subsampling."""
    h, w, _ = raw_f.shape
    min_dim = min(h, w)
    if min_dim >= 2048:
        ds = 8
    elif min_dim >= 1024:
        ds = 4
    elif min_dim >= 256:
        ds = 2
    else:
        ds = 1

    # Ensure even dimensions for HH1 wavelet sub-band indexing.
    h_sub = ((h + ds - 1) // ds)
    w_sub = ((w + ds - 1) // ds)
    h_end = h if (h_sub % 2 == 0 or ds == 1) else max(2 * ds, h - ds)
    w_end = w if (w_sub % 2 == 0 or ds == 1) else max(2 * ds, w - ds)
    sub = np.asarray(raw_f[:h_end:ds, :w_end:ds], dtype=np.float32)
    p_raw = np.maximum(sub, np.float32(0.0))
    if not np.isfinite(p_raw).all():
        p_raw = np.nan_to_num(p_raw, nan=0.0, posinf=64.0, neginf=0.0)
    p_raw += np.float32(1e-4)
    cv2.pow(p_raw, 1.0 / 2.2, dst=p_raw)
    yp_raw = cv2.transform(p_raw, _Y_WEIGHTS_MAT).reshape(p_raw.shape[0], p_raw.shape[1])

    proxy_gain = 1.0
    sigma_in = float(noise_sigma) if math.isfinite(noise_sigma) else 0.0
    fallback_sig = max(0.0026, sigma_in * 0.65)
    fallback_sig2 = max(0.0032, fallback_sig)
    raw_s1 = _hh1_sigma(p_raw[..., 0] - yp_raw) * proxy_gain
    raw_s2 = _hh1_sigma(p_raw[..., 2] - yp_raw) * proxy_gain
    sig1 = max(fallback_sig, raw_s1) if math.isfinite(raw_s1) else fallback_sig
    sig2 = max(fallback_sig2, raw_s2) if math.isfinite(raw_s2) else fallback_sig2
    if math.isfinite(noise_sigma) and noise_sigma > 1e-5:
        cap1 = max(fallback_sig * 2.5, float(noise_sigma) * 1.6)
        cap2 = max(fallback_sig2 * 2.5, float(noise_sigma) * 1.6)
        sig1 = min(sig1, cap1)
        sig2 = min(sig2, cap2)
    return sig1, sig2


def estimate_chroma_sigmas(
    raw_f: np.ndarray,
    *,
    noise_sigma: float,
) -> tuple[float, float]:
    """Compute unified full-frame HH1 chroma noise sigmas shared across Fit, tiles, and Export."""
    return _estimate_chroma_sigmas(raw_f, is_proxy=False, noise_sigma=noise_sigma)


def _pack_params(
    full_w: int,
    full_h: int,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    radius: int,
    ds: int,
    chroma_s: float,
    luma_w: float,
    blend_w: float,
    thr_scale_1: float,
    thr_scale_2: float,
    weights: tuple[float, ...],
) -> bytes:
    return _PARAMS_STRUCT.pack(
        full_w,
        full_h,
        src_w,
        src_h,
        dst_w,
        dst_h,
        radius,
        ds,
        0,
        0,
        0,
        0,
        chroma_s,
        luma_w,
        blend_w,
        1.0 / 2.2,
        thr_scale_1,
        thr_scale_2,
        2.2,
        0.0,
        *weights,
    )


class WgpuChromaWavelets:
    """Pooled WebGPU compute runner for 4-scale opponent-chroma Garrote wavelets."""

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
        self._params_bufs: list[Any] = []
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
        """Release pooled wavelet GPU buffers safely when no wavelet call is in flight."""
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
                log.warning("Disabling wgpu chroma wavelets (fallback to CPU): %s", detail)
            self._release_locked()
            return

        now = time.monotonic()
        self._consecutive_errors += 1
        self._last_error_time = now
        self._clear_pool_locked()

        if self._consecutive_errors >= _BREAKER_MAX_CONSECUTIVE:
            self._disabled_reason = reason
            log.warning(
                "Disabling wgpu chroma wavelets after %d consecutive failures: %s",
                self._consecutive_errors,
                detail,
            )
            self._release_locked()
        else:
            self._retry_after_mono = now + self._cooldown_s
            log.warning(
                "Transient wgpu chroma wavelets error (%d/%d), cooling down %.1fs (fallback to CPU): %s",
                self._consecutive_errors,
                _BREAKER_MAX_CONSECUTIVE,
                self._cooldown_s,
                detail,
            )

    def _release_locked(self) -> None:
        self._clear_pool_locked()
        for buf in self._params_bufs:
            _safe_destroy(buf)
        self._params_bufs.clear()
        self._pipelines.clear()
        self._bgl.clear()
        self._device = None
        self._consecutive_errors = 0
        self._last_error_time = 0.0
        self._retry_after_mono = 0.0
        if self._external_device and self._disabled_reason is None:
            self._disabled_reason = "external_device_released"

    def release(self, *, locked: bool = False) -> None:
        """Destroy pooled buffers, uniform buffers, pipelines, and drop device reference."""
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
                alims = getattr(adapter, "limits", {}) or {}
                req_limits: dict[str, int] = {}
                for k, target in (
                    ("max-storage-buffer-binding-size", 1024 * 1024 * 1024),
                    ("max-buffer-size", 1024 * 1024 * 1024),
                ):
                    avail = int(alims.get(k, 0) or 0)
                    if avail > 0:
                        req_limits[k] = min(avail, target)
                try:
                    device = (
                        adapter.request_device_sync(required_limits=req_limits)
                        if req_limits
                        else adapter.request_device_sync()
                    )
                except Exception:
                    device = adapter.request_device_sync()
                self._device = device

            limits = getattr(device, "limits", {}) or {}
            self._max_storage_bytes = int(limits.get("max-storage-buffer-binding-size", 128_000_000))
            self._max_buffer_bytes = int(limits.get("max-buffer-size", 256_000_000))

            code = _SHADER_PATH.read_text(encoding="utf-8")
            shader = device.create_shader_module(code=code, label="bromidelab_chroma_wavelets")
            pipelines: dict[str, Any] = {}
            for ep in _PASS_NAMES:
                pipelines[ep] = device.create_compute_pipeline(
                    layout="auto",
                    compute={"module": shader, "entry_point": ep},
                    label=ep,
                )
            self._pipelines = pipelines
            self._bgl = {ep: p.get_bind_group_layout(0) for ep, p in pipelines.items()}
            self._params_bufs = [
                device.create_buffer(
                    size=_PARAMS_STRUCT.size,
                    usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                    label=f"wv_params_{i}",
                )
                for i in range(_MAX_UNIFORM_SLOTS)
            ]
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

        npix = w * h
        rgb_bytes = npix * 3 * 4
        aux_bytes = npix * 16
        vec2_bytes = npix * 8
        small_w = max(2, w // 2)
        small_h = max(2, h // 2)
        small_b_bytes = max(16, small_w * small_h * 8)

        # Reuse smallest pooled slot whose capacities fit this tile to avoid
        # thrashing on smaller edge tiles while preserving exact parity.
        best_key: tuple[int, int] | None = None
        best_slot: dict[str, Any] | None = None
        best_bytes = -1
        for k, cand in self._pool.items():
            if (
                cand.get("rgb_bytes", 0) >= rgb_bytes
                and cand.get("aux_bytes", 0) >= aux_bytes
                and cand.get("vec2_bytes", 0) >= vec2_bytes
                and cand.get("small_b_bytes", 0) >= small_b_bytes
            ):
                cb = int(cand.get("slot_bytes", 0))
                if best_slot is None or cb < best_bytes:
                    best_key = k
                    best_slot = cand
                    best_bytes = cb
        if best_slot is not None and best_key is not None:
            self._pool.move_to_end(best_key)
            return best_slot

        wgpu = self._wgpu
        device = self._device
        slot_bytes = 3 * rgb_bytes + aux_bytes + 3 * vec2_bytes + small_b_bytes
        max_slots = 1 if slot_bytes > 250_000_000 else 2

        while len(self._pool) >= max_slots:
            _, evicted = self._pool.popitem(last=False)
            _destroy_pool_slot(evicted)

        created: dict[str, Any] = {}
        try:
            b_raw = device.create_buffer(
                size=rgb_bytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                label="wv_raw",
            )
            created["b_raw"] = b_raw
            b_oidn = device.create_buffer(
                size=rgb_bytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC,
                label="wv_oidn",
            )
            created["b_oidn"] = b_oidn
            b_stage = device.create_buffer(
                size=rgb_bytes,
                usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
                label="wv_stage",
            )
            created["b_stage"] = b_stage
            b_aux = device.create_buffer(
                size=aux_bytes,
                usage=wgpu.BufferUsage.STORAGE,
                label="wv_aux",
            )
            created["b_aux"] = b_aux
            b_c_cur = device.create_buffer(
                size=vec2_bytes,
                usage=wgpu.BufferUsage.STORAGE,
                label="wv_c_cur",
            )
            created["b_c_cur"] = b_c_cur
            b_c_acc = device.create_buffer(
                size=vec2_bytes,
                usage=wgpu.BufferUsage.STORAGE,
                label="wv_c_acc",
            )
            created["b_c_acc"] = b_c_acc
            b_c_tmp = device.create_buffer(
                size=vec2_bytes,
                usage=wgpu.BufferUsage.STORAGE,
                label="wv_c_tmp",
            )
            created["b_c_tmp"] = b_c_tmp
            b_small_b = device.create_buffer(
                size=small_b_bytes,
                usage=wgpu.BufferUsage.STORAGE,
                label="wv_small_b",
            )
            created["b_small_b"] = b_small_b

            created["rgb_bytes"] = rgb_bytes
            created["aux_bytes"] = aux_bytes
            created["vec2_bytes"] = vec2_bytes
            created["small_b_bytes"] = small_b_bytes
            created["slot_bytes"] = slot_bytes
            created["bind_groups"] = {}
            self._pool[key] = created
            return created
        except Exception:
            _destroy_pool_slot(created)
            raise

    def _get_bg_locked(
        self,
        slot: dict[str, Any],
        cache_key: tuple[Any, ...],
        ep: str,
        p_idx: int,
        buffers: tuple[Any, ...],
    ) -> Any:
        bgs: dict[tuple[Any, ...], Any] = slot["bind_groups"]
        bg = bgs.get(cache_key)
        if bg is not None:
            return bg
        entries = [{"binding": 0, "resource": {"buffer": self._params_bufs[p_idx]}}]
        for bi, buf in enumerate(buffers, start=1):
            entries.append({"binding": bi, "resource": {"buffer": buf}})
        bg = self._device.create_bind_group(
            layout=self._bgl[ep],
            entries=entries,
            label=f"wv_bg_{ep}_{p_idx}",
        )
        bgs[cache_key] = bg
        return bg

    def _run_tile_locked(
        self,
        raw_tile: np.ndarray,
        oidn_tile: np.ndarray,
        *,
        chroma_s: float,
        luma_w: float,
        blend_w: float,
        sigmas: tuple[float, ...],
        sig1: float,
        sig2: float,
        out_dest: np.ndarray | None = None,
        crop_box: tuple[int, int, int, int] | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Execute all wavelet compute passes on one contiguous float32 tile.

        When out_dest and crop_box (lx0, ly0, lx1, ly1) are provided, copies only
        the valid interior directly from the mapped staging buffer into out_dest.
        """
        h, w, _ = raw_tile.shape
        rgb_bytes = w * h * 3 * 4
        slot = self._get_or_create_slot_locked(w, h)
        device = self._device
        queue = device.queue
        wgpu = self._wgpu
        zeros = (0.0,) * _KERNEL_SLOTS

        queue.write_buffer(slot["b_raw"], 0, raw_tile)
        queue.write_buffer(slot["b_oidn"], 0, oidn_tile)

        enc = device.create_command_encoder(label="wv_encoder")
        cpass = enc.begin_compute_pass(label="wv_pass")

        # Ramp shrinkage smoothly past legacy 1.0 ceiling while keeping 0-100 slider (0->0, 62->1.0, 100->2.0).
        chroma_eff = float(chroma_s * (1.0 + chroma_s))
        p_idx = 0
        full_gx, full_gy = _dispatch_dims(w, h)

        def emit(
            ep: str,
            params_bytes: bytes,
            gx: int,
            gy: int,
            bufs: tuple[Any, ...],
        ) -> None:
            nonlocal p_idx
            queue.write_buffer(self._params_bufs[p_idx], 0, params_bytes)
            bg = self._get_bg_locked(slot, (ep, p_idx), ep, p_idx, bufs)
            cpass.set_pipeline(self._pipelines[ep])
            cpass.set_bind_group(0, bg)
            cpass.dispatch_workgroups(gx, gy, 1)
            p_idx += 1

        # Pass 0: prep
        emit(
            "prep_pass",
            _pack_params(w, h, w, h, w, h, 0, 1, chroma_s, luma_w, blend_w, 0.0, 0.0, zeros),
            full_gx,
            full_gy,
            (
                slot["b_raw"],
                slot["b_oidn"],
                slot["b_aux"],
                slot["b_c_cur"],
                slot["b_c_acc"],
                slot["b_c_tmp"],
            ),
        )

        # Pass 1: edge protect (3x3 Sobel on b_c_tmp.x -> b_aux.w)
        emit(
            "edge_protect_pass",
            _pack_params(w, h, w, h, w, h, 0, 1, chroma_s, luma_w, blend_w, 0.0, 0.0, zeros),
            full_gx,
            full_gy,
            (slot["b_c_tmp"], slot["b_aux"]),
        )

        # 4-scale Garrote wavelet shrinkage
        for sigma_px, mult in zip(sigmas, _MULTS):
            thr_base = mult * (0.35 + 1.55 * chroma_eff)
            thr1 = float(sig1 * thr_base)
            thr2 = float(sig2 * thr_base)
            if sigma_px >= 8.0 and min(h, w) >= 32:
                ds = 4 if sigma_px >= 16.0 else 2
                sw = max(2, w // ds)
                sh = max(2, h // ds)
                sgx, sgy = _dispatch_dims(sw, sh)
                radius, weights = _gaussian_half_kernel(sigma_px / ds)

                emit(
                    "downsample_area_pass",
                    _pack_params(w, h, w, h, sw, sh, 0, ds, chroma_eff, luma_w, blend_w, thr1, thr2, zeros),
                    sgx,
                    sgy,
                    (slot["b_c_cur"], slot["b_c_tmp"]),
                )
                emit(
                    "blur_h_pass",
                    _pack_params(w, h, sw, sh, sw, sh, radius, ds, chroma_eff, luma_w, blend_w, thr1, thr2, weights),
                    sgx,
                    sgy,
                    (slot["b_c_tmp"], slot["b_small_b"]),
                )
                emit(
                    "blur_v_pass",
                    _pack_params(w, h, sw, sh, sw, sh, radius, ds, chroma_eff, luma_w, blend_w, thr1, thr2, weights),
                    sgx,
                    sgy,
                    (slot["b_small_b"], slot["b_c_tmp"]),
                )
                emit(
                    "shrink_upsample_pass",
                    _pack_params(w, h, sw, sh, w, h, radius, ds, chroma_eff, luma_w, blend_w, thr1, thr2, weights),
                    full_gx,
                    full_gy,
                    (slot["b_c_tmp"], slot["b_aux"], slot["b_c_cur"], slot["b_c_acc"]),
                )
            else:
                radius, weights = _gaussian_half_kernel(sigma_px)
                emit(
                    "blur_h_pass",
                    _pack_params(w, h, w, h, w, h, radius, 1, chroma_eff, luma_w, blend_w, thr1, thr2, weights),
                    full_gx,
                    full_gy,
                    (slot["b_c_cur"], slot["b_c_tmp"]),
                )
                emit(
                    "blur_v_shrink_pass",
                    _pack_params(w, h, w, h, w, h, radius, 1, chroma_eff, luma_w, blend_w, thr1, thr2, weights),
                    full_gx,
                    full_gy,
                    (slot["b_c_tmp"], slot["b_aux"], slot["b_c_cur"], slot["b_c_acc"]),
                )

        # Final pass: recombine into b_oidn in place
        emit(
            "recombine_pass",
            _pack_params(w, h, w, h, w, h, 0, 1, chroma_s, luma_w, blend_w, 0.0, 0.0, zeros),
            full_gx,
            full_gy,
            (slot["b_aux"], slot["b_c_cur"], slot["b_c_acc"], slot["b_oidn"]),
        )

        cpass.end()
        enc.copy_buffer_to_buffer(slot["b_oidn"], 0, slot["b_stage"], 0, rgb_bytes)
        t_pre_submit = time.perf_counter()
        queue.submit([enc.finish()])
        t_submit = time.perf_counter()

        slot["b_stage"].map_sync(wgpu.MapMode.READ, 0, rgb_bytes)
        try:
            mv = slot["b_stage"].read_mapped(0, rgb_bytes, copy=False)
            tile_view = np.frombuffer(mv, dtype=np.float32).reshape((h, w, 3))
            if out_dest is not None and crop_box is not None:
                lx0, ly0, lx1, ly1 = crop_box
                out_dest[:] = tile_view[ly0:ly1, lx0:lx1]
                result = out_dest
            else:
                result = tile_view.copy()
        finally:
            slot["b_stage"].unmap()
        t_done = time.perf_counter()
        return result, (t_submit - t_pre_submit) * 1000.0, (t_done - t_submit) * 1000.0

    def apply(
        self,
        raw_lin: np.ndarray,
        oidn_lin: np.ndarray,
        *,
        chroma_s: float,
        luma_s: float,
        is_proxy: bool,
        noise_sigma: float,
        chroma_sigmas: tuple[float, float] | None = None,
        cancel: CancelToken | None = None,
        return_timings: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, float]] | None:
        """Apply 4-scale opponent-chroma Garrote wavelet denoising on GPU.

        Uses overlapped halo tiling automatically when a full frame exceeds
        device buffer limits or unified-memory slot caps. Returns float32
        (H, W, 3) array, or None to fall back to CPU.
        """
        if raw_lin.ndim != 3 or oidn_lin.ndim != 3 or raw_lin.shape != oidn_lin.shape:
            return None
        if raw_lin.shape[2] != 3:
            return None
        h, w, _ = raw_lin.shape
        if min(h, w) < 32:
            return None

        t0 = time.perf_counter()
        # Stronger per-step luma curve across 0-100, clamped at 1.0 to avoid extrapolating past OIDN.
        luma_w = float(min(1.0, luma_s ** 0.72)) if luma_s > 0.0 else 0.0
        blend_w = float(min(1.0, chroma_s * 1.15))

        # Reuse precomputed full-frame chroma noise sigmas when provided so Fit,
        # all tile mip levels, and Export share identical Garrote thresholds.
        if chroma_sigmas is not None:
            sig1, sig2 = float(chroma_sigmas[0]), float(chroma_sigmas[1])
        else:
            try:
                sig1, sig2 = _estimate_chroma_sigmas(raw_lin, is_proxy=is_proxy, noise_sigma=noise_sigma)
            except Exception as exc:
                log.warning("GPU wavelet sigma estimation failed (fallback to CPU): %s", exc)
                return None
        t_sig = time.perf_counter()

        pad_w = ((w + _TILE_ALIGN - 1) // _TILE_ALIGN) * _TILE_ALIGN
        pad_h = ((h + _TILE_ALIGN - 1) // _TILE_ALIGN) * _TILE_ALIGN
        npix = pad_w * pad_h
        rgb_bytes = npix * 3 * 4
        aux_bytes = npix * _BYTES_PER_PIXEL_AUX
        est_slot_bytes = npix * _BYTES_PER_PIXEL_SLOT
        ram_gb = detect_total_ram_gb()
        slot_cap_bytes = (
            _UNIFIED_MEM_SLOT_CAP_BYTES if ram_gb <= _UNIFIED_MEM_THRESHOLD_GB else _DEFAULT_SLOT_CAP_BYTES
        )

        with self._lock:
            if cancel is not None:
                cancel.raise_if_cancelled("denoise")
            if not self._ensure_ready_locked():
                return None
            limit_bytes = min(self._max_storage_bytes, self._max_buffer_bytes)

        max_req = max(rgb_bytes, aux_bytes)
        need_tiling = max_req > limit_bytes or est_slot_bytes > slot_cap_bytes
        sigmas = _PROXY_SIGMAS if is_proxy else _FULL_SIGMAS

        if not need_tiling:
            raw_f = np.ascontiguousarray(raw_lin, dtype=np.float32)
            oidn_f = np.ascontiguousarray(oidn_lin, dtype=np.float32)
            padded = pad_w != w or pad_h != h
            if padded:
                raw_f = np.pad(raw_f, ((0, pad_h - h), (0, pad_w - w), (0, 0)), mode="edge")
                oidn_f = np.pad(oidn_f, ((0, pad_h - h), (0, pad_w - w), (0, 0)), mode="edge")
                out_arr = np.empty((h, w, 3), dtype=np.float32)
            with self._lock:
                if cancel is not None:
                    cancel.raise_if_cancelled("denoise")
                if not self._ensure_ready_locked():
                    return None
                self._inflight += 1
                try:
                    if padded:
                        _, submit_ms, readback_ms = self._run_tile_locked(
                            raw_f,
                            oidn_f,
                            chroma_s=chroma_s,
                            luma_w=luma_w,
                            blend_w=blend_w,
                            sigmas=sigmas,
                            sig1=sig1,
                            sig2=sig2,
                            out_dest=out_arr,
                            crop_box=(0, 0, w, h),
                        )
                    else:
                        out_arr, submit_ms, readback_ms = self._run_tile_locked(
                            raw_f,
                            oidn_f,
                            chroma_s=chroma_s,
                            luma_w=luma_w,
                            blend_w=blend_w,
                            sigmas=sigmas,
                            sig1=sig1,
                            sig2=sig2,
                        )
                    self._reset_errors_locked()
                    t_done = time.perf_counter()
                    if return_timings:
                        return out_arr, {
                            "sigma_ms": (t_sig - t0) * 1000.0,
                            "encode_submit_ms": (t_done - t_sig) * 1000.0 - readback_ms,
                            "readback_ms": readback_ms,
                            "total_ms": (t_done - t0) * 1000.0,
                        }
                    return out_arr
                except CancelledError:
                    raise
                except Exception as exc:
                    if _OOM_RE.search(str(exc)):
                        self._trip_breaker_locked("GPU OOM during chroma wavelets", exc, permanent=False)
                    else:
                        self._trip_breaker_locked("wavelets execution failed", exc, permanent=False)
                    return None
                finally:
                    self._inflight = max(0, self._inflight - 1)

        # Overlapped halo tiling for 50-200 MP frames or low-limit adapters.
        halo = _wavelet_halo(is_proxy)
        max_tile_pixels = min(
            limit_bytes // _BYTES_PER_PIXEL_AUX,
            slot_cap_bytes // _BYTES_PER_PIXEL_SLOT,
        )
        steps = _compute_tile_steps(pad_w, pad_h, max_tile_pixels, halo)
        if steps is None:
            log.warning(
                "Wavelet buffer limit (%d bytes, slot cap %d bytes) too small for tiling %dx%d (halo=%d); falling back to CPU.",
                limit_bytes,
                slot_cap_bytes,
                w,
                h,
                halo,
            )
            return None
        step_x, step_y = steps

        out_arr = np.empty((h, w, 3), dtype=np.float32)
        total_readback_ms = 0.0
        for cy0 in range(0, h, step_y):
            cy1 = min(h, cy0 + step_y)
            tile_y0 = max(0, (cy0 - halo) & ~(_TILE_ALIGN - 1))
            tile_y1 = min(h, cy1 + halo)
            for cx0 in range(0, w, step_x):
                if cancel is not None:
                    cancel.raise_if_cancelled("denoise")
                cx1 = min(w, cx0 + step_x)
                tile_x0 = max(0, (cx0 - halo) & ~(_TILE_ALIGN - 1))
                tile_x1 = min(w, cx1 + halo)

                raw_tile = np.ascontiguousarray(raw_lin[tile_y0:tile_y1, tile_x0:tile_x1], dtype=np.float32)
                oidn_tile = np.ascontiguousarray(oidn_lin[tile_y0:tile_y1, tile_x0:tile_x1], dtype=np.float32)
                th, tw = raw_tile.shape[:2]
                pad_x = (-tw) % _TILE_ALIGN
                pad_y = (-th) % _TILE_ALIGN
                if pad_x or pad_y:
                    raw_tile = np.pad(raw_tile, ((0, pad_y), (0, pad_x), (0, 0)), mode="edge")
                    oidn_tile = np.pad(oidn_tile, ((0, pad_y), (0, pad_x), (0, 0)), mode="edge")
                with self._lock:
                    if cancel is not None:
                        cancel.raise_if_cancelled("denoise")
                    if not self._ensure_ready_locked():
                        return None
                    self._inflight += 1
                    try:
                        _, _, rb_ms = self._run_tile_locked(
                            raw_tile,
                            oidn_tile,
                            chroma_s=chroma_s,
                            luma_w=luma_w,
                            blend_w=blend_w,
                            sigmas=sigmas,
                            sig1=sig1,
                            sig2=sig2,
                            out_dest=out_arr[cy0:cy1, cx0:cx1],
                            crop_box=(cx0 - tile_x0, cy0 - tile_y0, cx1 - tile_x0, cy1 - tile_y0),
                        )
                    except CancelledError:
                        raise
                    except Exception as exc:
                        if _OOM_RE.search(str(exc)):
                            self._trip_breaker_locked("GPU OOM during chroma wavelets", exc, permanent=False)
                        else:
                            self._trip_breaker_locked("wavelets execution failed", exc, permanent=False)
                        return None
                    finally:
                        self._inflight = max(0, self._inflight - 1)
                total_readback_ms += rb_ms

        with self._lock:
            self._reset_errors_locked()
        t_done = time.perf_counter()
        if return_timings:
            return out_arr, {
                "sigma_ms": (t_sig - t0) * 1000.0,
                "encode_submit_ms": (t_done - t_sig) * 1000.0 - total_readback_ms,
                "readback_ms": total_readback_ms,
                "total_ms": (t_done - t0) * 1000.0,
            }
        return out_arr


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: WgpuChromaWavelets | None = None
_BACKEND_CACHE: weakref.WeakKeyDictionary[Any, tuple[Any, WgpuChromaWavelets]] = weakref.WeakKeyDictionary()


def trim_gpu_wavelets_pool(wgpu_backend: Any | None = None) -> int:
    """Release pooled wavelet buffers for wgpu_backend (or singleton if None) when idle."""
    inst: WgpuChromaWavelets | None = None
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


def release_gpu_wavelets(wgpu_backend: Any | None = None, *, _locked: bool = False) -> None:
    """Pop and release cached WgpuChromaWavelets for wgpu_backend (or singleton if None)."""
    global _SINGLETON
    inst: WgpuChromaWavelets | None = None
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


def get_gpu_wavelets(wgpu_backend: Any | None = None) -> WgpuChromaWavelets | None:
    """Return a cached WgpuChromaWavelets instance (reusing wgpu_backend device & lock safely)."""
    global _SINGLETON
    if wgpu_backend is not None:
        backend_lock = getattr(wgpu_backend, "_lock", None)
        stale: WgpuChromaWavelets | None = None
        result: WgpuChromaWavelets | None = None
        lock_ctx = backend_lock if backend_lock is not None else contextlib.nullcontext()
        # Lock order must match WgpuRenderBackend._release_locked(): wb._lock -> _SINGLETON_LOCK.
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
                    result = WgpuChromaWavelets(device=dev, wgpu_mod=wgpu_mod, shared_lock=backend_lock)
                    _BACKEND_CACHE[wgpu_backend] = (dev, result)
                elif cached is not None:
                    stale = _BACKEND_CACHE.pop(wgpu_backend)[1]
        if stale is not None:
            stale.release()
        return result
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            _SINGLETON = WgpuChromaWavelets()
        return _SINGLETON


def try_apply_wavelets_gpu(
    raw_lin: np.ndarray,
    oidn_lin: np.ndarray,
    *,
    chroma_s: float,
    luma_s: float,
    is_proxy: bool,
    noise_sigma: float,
    chroma_sigmas: tuple[float, float] | None = None,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
    return_timings: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, float]] | None:
    """Convenience entry point for GPU chroma wavelets with safe CPU fallback."""
    runner = get_gpu_wavelets(wgpu_backend=wgpu_backend)
    if runner is None:
        return None
    return runner.apply(
        raw_lin,
        oidn_lin,
        chroma_s=chroma_s,
        luma_s=luma_s,
        is_proxy=is_proxy,
        noise_sigma=noise_sigma,
        chroma_sigmas=chroma_sigmas,
        cancel=cancel,
        return_timings=return_timings,
    )
