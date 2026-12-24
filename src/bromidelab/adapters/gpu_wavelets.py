"""WebGPU WGSL compute accelerator for 4-scale opponent-chroma Garrote wavelets.

Clean-room multi-pass GPU implementation matching CPU
`_apply_opponent_chroma_wavelets` in `bromidelab.adapters.denoiser`. Uses storage
buffers only (zero optional WebGPU features), bounded buffer pooling keyed by
frame shape, bind-group reuse, and clean fallback to CPU on any GPU error or
buffer limit exceedance.
"""

from __future__ import annotations

from collections import OrderedDict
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

from bromidelab.pipeline.context import CancelledError, CancelToken

log = logging.getLogger("bromidelab.gpu_wavelets")

_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "chroma_wavelets.wgsl"
_WG_SIZE = 16
_MAX_RADIUS = 18
_KERNEL_SLOTS = 20  # 5 * vec4<f32>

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

_PROXY_SIGMAS = (1.2, 2.8, 6.2, 13.5)
_FULL_SIGMAS = (1.6, 4.0, 9.5, 22.0)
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
    sub = raw_f[:h_end:ds, :w_end:ds]
    p_raw = np.maximum(sub, np.float32(0.0))
    if not np.isfinite(p_raw).all():
        p_raw = np.nan_to_num(p_raw, nan=0.0, posinf=64.0, neginf=0.0)
    p_raw += np.float32(1e-4)
    cv2.pow(p_raw, 1.0 / 2.2, dst=p_raw)
    yp_raw = cv2.transform(p_raw, _Y_WEIGHTS_MAT).reshape(p_raw.shape[0], p_raw.shape[1])

    proxy_gain = 1.35 if is_proxy else 1.0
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
        self._disabled_reason: str | None = None

    def _clear_pool_locked(self) -> None:
        while self._pool:
            _, slot = self._pool.popitem(last=False)
            _destroy_pool_slot(slot)

    def _trip_breaker_locked(self, reason: str, exc: Exception | None = None) -> None:
        if self._disabled_reason is None:
            self._disabled_reason = reason
            if exc is not None:
                log.warning("Disabling wgpu chroma wavelets (fallback to CPU): %s (%s)", reason, exc)
            else:
                log.warning("Disabling wgpu chroma wavelets (fallback to CPU): %s", reason)
        self._release_locked()

    def _release_locked(self) -> None:
        self._clear_pool_locked()
        for buf in self._params_bufs:
            _safe_destroy(buf)
        self._params_bufs.clear()
        self._pipelines.clear()
        self._bgl.clear()
        self._device = None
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
        if self._disabled_reason is not None:
            return False
        if self._pipelines:
            return True
        try:
            wgpu = self._wgpu
            if wgpu is None:
                import wgpu as _wgpu  # type: ignore[import-not-found]

                wgpu = _wgpu
                self._wgpu = wgpu

            device = self._device
            if device is None:
                adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
                if adapter is None:
                    self._trip_breaker_locked("no WebGPU adapter available")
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
            return True
        except Exception as exc:
            self._trip_breaker_locked("shader/pipeline init failed", exc)
            return False

    def _get_or_create_slot_locked(self, w: int, h: int) -> dict[str, Any]:
        key = (w, h)
        slot = self._pool.get(key)
        if slot is not None:
            self._pool.move_to_end(key)
            return slot

        wgpu = self._wgpu
        device = self._device
        npix = w * h
        rgb_bytes = npix * 3 * 4
        aux_bytes = npix * 16
        vec2_bytes = npix * 8
        small_w = max(2, w // 2)
        small_h = max(2, h // 2)
        small_b_bytes = max(16, small_w * small_h * 8)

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

    def apply(
        self,
        raw_lin: np.ndarray,
        oidn_lin: np.ndarray,
        *,
        chroma_s: float,
        luma_s: float,
        is_proxy: bool,
        noise_sigma: float,
        cancel: CancelToken | None = None,
        return_timings: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, float]] | None:
        """Apply 4-scale opponent-chroma Garrote wavelet denoising on GPU.

        Returns float32 (H, W, 3) array, or None to fall back to CPU.
        """
        if raw_lin.ndim != 3 or oidn_lin.ndim != 3 or raw_lin.shape != oidn_lin.shape:
            return None
        if raw_lin.shape[2] != 3:
            return None
        h, w, _ = raw_lin.shape
        if min(h, w) < 32:
            return None

        t0 = time.perf_counter()
        raw_f = np.ascontiguousarray(raw_lin, dtype=np.float32)
        oidn_f = np.ascontiguousarray(oidn_lin, dtype=np.float32)

        try:
            sig1, sig2 = _estimate_chroma_sigmas(raw_f, is_proxy=is_proxy, noise_sigma=noise_sigma)
        except Exception as exc:
            log.debug("GPU wavelet sigma estimation failed (fallback to CPU): %s", exc)
            return None
        t_sig = time.perf_counter()

        npix = w * h
        rgb_bytes = npix * 3 * 4
        aux_bytes = npix * 16

        with self._lock:
            if cancel is not None:
                cancel.raise_if_cancelled("denoise")
            if not self._ensure_ready_locked():
                return None

            max_req = max(rgb_bytes, aux_bytes)
            if max_req > self._max_storage_bytes or max_req > self._max_buffer_bytes:
                log.debug(
                    "Wavelet buffer (%d bytes) exceeds device limit (%d / %d); falling back to CPU.",
                    max_req,
                    self._max_storage_bytes,
                    self._max_buffer_bytes,
                )
                return None

            try:
                slot = self._get_or_create_slot_locked(w, h)
                device = self._device
                queue = device.queue
                wgpu = self._wgpu

                luma_w = float(0.90 * (luma_s ** 1.05))
                blend_w = float(min(1.0, chroma_s * 1.15))
                sigmas = _PROXY_SIGMAS if is_proxy else _FULL_SIGMAS
                zeros = (0.0,) * _KERNEL_SLOTS

                queue.write_buffer(slot["b_raw"], 0, raw_f)
                queue.write_buffer(slot["b_oidn"], 0, oidn_f)

                enc = device.create_command_encoder(label="wv_encoder")
                cpass = enc.begin_compute_pass(label="wv_pass")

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
                    thr_base = mult * (0.35 + 1.55 * chroma_s)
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
                            _pack_params(w, h, w, h, sw, sh, 0, ds, chroma_s, luma_w, blend_w, thr1, thr2, zeros),
                            sgx,
                            sgy,
                            (slot["b_c_cur"], slot["b_c_tmp"]),
                        )
                        emit(
                            "blur_h_pass",
                            _pack_params(w, h, sw, sh, sw, sh, radius, ds, chroma_s, luma_w, blend_w, thr1, thr2, weights),
                            sgx,
                            sgy,
                            (slot["b_c_tmp"], slot["b_small_b"]),
                        )
                        emit(
                            "blur_v_pass",
                            _pack_params(w, h, sw, sh, sw, sh, radius, ds, chroma_s, luma_w, blend_w, thr1, thr2, weights),
                            sgx,
                            sgy,
                            (slot["b_small_b"], slot["b_c_tmp"]),
                        )
                        emit(
                            "shrink_upsample_pass",
                            _pack_params(w, h, sw, sh, w, h, radius, ds, chroma_s, luma_w, blend_w, thr1, thr2, weights),
                            full_gx,
                            full_gy,
                            (slot["b_c_tmp"], slot["b_aux"], slot["b_c_cur"], slot["b_c_acc"]),
                        )
                    else:
                        radius, weights = _gaussian_half_kernel(sigma_px)
                        emit(
                            "blur_h_pass",
                            _pack_params(w, h, w, h, w, h, radius, 1, chroma_s, luma_w, blend_w, thr1, thr2, weights),
                            full_gx,
                            full_gy,
                            (slot["b_c_cur"], slot["b_c_tmp"]),
                        )
                        emit(
                            "blur_v_shrink_pass",
                            _pack_params(w, h, w, h, w, h, radius, 1, chroma_s, luma_w, blend_w, thr1, thr2, weights),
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
                queue.submit([enc.finish()])

                t_submit = time.perf_counter()
                slot["b_stage"].map_sync(wgpu.MapMode.READ, 0, rgb_bytes)
                try:
                    mv = slot["b_stage"].read_mapped(0, rgb_bytes, copy=False)
                    out_arr = np.frombuffer(mv, dtype=np.float32).copy().reshape((h, w, 3))
                finally:
                    slot["b_stage"].unmap()

                t_done = time.perf_counter()
                if return_timings:
                    return out_arr, {
                        "sigma_ms": (t_sig - t0) * 1000.0,
                        "encode_submit_ms": (t_submit - t_sig) * 1000.0,
                        "readback_ms": (t_done - t_submit) * 1000.0,
                        "total_ms": (t_done - t0) * 1000.0,
                    }
                return out_arr
            except CancelledError:
                raise
            except Exception as exc:
                msg = str(exc).lower()
                if any(tok in msg for tok in ("out of memory", "outofmemory", "out-of-memory", "oom")):
                    log.warning("Transient GPU OOM during chroma wavelets (%s); falling back to CPU.", exc)
                    self._clear_pool_locked()
                else:
                    self._trip_breaker_locked("wavelets execution failed", exc)
                return None


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: WgpuChromaWavelets | None = None
_BACKEND_CACHE: weakref.WeakKeyDictionary[Any, tuple[Any, WgpuChromaWavelets]] = weakref.WeakKeyDictionary()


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
        if backend_lock is not None:
            with backend_lock:
                dev = getattr(wgpu_backend, "_device", None)
                wgpu_mod = getattr(wgpu_backend, "_wgpu", None)
        else:
            dev = getattr(wgpu_backend, "_device", None)
            wgpu_mod = getattr(wgpu_backend, "_wgpu", None)
        stale: WgpuChromaWavelets | None = None
        result: WgpuChromaWavelets | None = None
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
        cancel=cancel,
        return_timings=return_timings,
    )
