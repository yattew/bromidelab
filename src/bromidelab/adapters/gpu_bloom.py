"""WebGPU WGSL compute accelerator for coarse bloom and halation delta blurs.

Clean-room multi-pass GPU implementation matching CPU
`apply_bloom_and_halation(coarse_toned, spec, edits, ref_width) - coarse_toned`
in `bromidelab.pipeline.kernels`. Uses storage buffers only (zero optional
WebGPU features), bounded buffer pooling keyed by frame shape, bind-group reuse,
circuit breaker with cooldown, and clean fallback to CPU on any GPU error or
non-finite output.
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

from bromidelab.models import EditParams, FilmStockSpec
from bromidelab.pipeline.context import CancelledError, CancelToken
from bromidelab.pipeline.kernels import bloom_halation_active

log = logging.getLogger("bromidelab.gpu_bloom")

_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "bloom_halation.wgsl"
_WG_SIZE = 16
_MAX_RADIUS = 23
_KERNEL_SLOTS = 24  # 6 * vec4<f32>
_MAX_SIGMA_SUPPORTED = _MAX_RADIUS / 4.0  # 5.75 px (exact 4-sigma OpenCV support)

# Uniform struct matching BloomParams in bloom_halation.wgsl:
# 2x vec4<u32> + 2x vec4<f32> + 6x vec4<f32> = 160 bytes.
_PARAMS_STRUCT = struct.Struct("<8I32f")
_MAX_UNIFORM_SLOTS = 32  # bloom(1+12+1) + halation(2+12+1) = 29 max

# Bounded circuit breaker thresholds for transient execution errors.
_BREAKER_MAX_CONSECUTIVE = 3
_BREAKER_COOLDOWN_S = 30.0
_OOM_RE = re.compile(r"\b(?:out[\s_-]?of[\s_-]?memory|outofmemory|oom)\b", re.IGNORECASE)

_PASS_NAMES = (
    "bloom_extract_pass",
    "add_direct_pass",
    "blur_h_pass",
    "blur_v_pass",
    "blur_v_accum_pass",
    "downsample_area_pass",
    "upsample_accum_pass",
    "bloom_finalize_pass",
    "hal_luma_pass",
    "hal_extract_pass",
    "hal_finalize_pass",
)

_BLOOM_SCALES: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (0.35, (0.42, 0.42, 0.42)),
    (1.15, (0.36, 0.36, 0.36)),
    (2.80, (0.22, 0.22, 0.22)),
)

_C_RED = (1.0, 0.12, 0.015)
_C_AMBER = (0.95, 0.38, 0.06)
_C_MID = (
    0.65 * _C_RED[0] + 0.35 * _C_AMBER[0],
    0.65 * _C_RED[1] + 0.35 * _C_AMBER[1],
    0.65 * _C_RED[2] + 0.35 * _C_AMBER[2],
)

_HAL_SCALES: tuple[tuple[float, tuple[float, float, float]], ...] = (
    (0.45, (_C_RED[0] * 0.55, _C_RED[1] * 0.55, _C_RED[2] * 0.55)),
    (1.40, (_C_MID[0] * 0.50, _C_MID[1] * 0.50, _C_MID[2] * 0.50)),
    (3.20, (_C_AMBER[0] * 0.30, _C_AMBER[1] * 0.30, _C_AMBER[2] * 0.30)),
)

_KERNEL_CACHE: dict[float, tuple[int, tuple[float, ...]]] = {}
_ZEROS_KERNEL = (0.0,) * _KERNEL_SLOTS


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
        "b_in",
        "b_out",
        "b_stage",
        "b_work",
        "b_tmp_a",
        "b_tmp_b",
        "b_acc",
        "b_y",
    ):
        _safe_destroy(slot.get(key))


def _gaussian_half_kernel(sigma: float) -> tuple[int, tuple[float, ...]]:
    key = round(float(sigma), 5)
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    s = max(float(sigma), 1e-4)
    radius = min(_MAX_RADIUS, max(1, int(math.ceil(4.0 * s))))
    inv_2s2 = 1.0 / (2.0 * s * s)
    raw = [math.exp(-(k * k) * inv_2s2) for k in range(radius + 1)]
    norm = raw[0] + 2.0 * sum(raw[1:])
    weights = [w / norm for w in raw]
    if len(weights) < _KERNEL_SLOTS:
        weights.extend([0.0] * (_KERNEL_SLOTS - len(weights)))
    result = (radius, tuple(weights[:_KERNEL_SLOTS]))
    _KERNEL_CACHE[key] = result
    return result


def _pack_params(
    full_w: int,
    full_h: int,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    radius: int,
    flags: int,
    bloom_amt_scaled: float,
    t_low: float,
    hal_amt_scaled: float,
    weight_rgb: tuple[float, float, float],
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
        flags,
        bloom_amt_scaled,
        t_low,
        hal_amt_scaled,
        0.0,
        weight_rgb[0],
        weight_rgb[1],
        weight_rgb[2],
        0.0,
        *weights,
    )


def _plan_blur_scales(
    w: int,
    h: int,
    base_sigma: float,
    scales: tuple[tuple[float, tuple[float, float, float]], ...],
) -> list[tuple[str, int, int, float, float, tuple[float, float, float]]] | None:
    """Pre-validate all blur scale sigmas and compute exact coarse dims.

    Returns None if any scale requires a Gaussian sigma larger than the shader
    supports (so caller falls back cleanly to CPU).
    """
    plan: list[tuple[str, int, int, float, float, tuple[float, float, float]]] = []
    for mult, weight_rgb in scales:
        sigma_px = float(base_sigma) * float(mult)
        if sigma_px <= 0.35:
            plan.append(("direct", w, h, 0.0, 0.0, weight_rgb))
            continue
        stride = max(1, int(sigma_px // 2.5))
        if stride <= 1:
            if sigma_px > _MAX_SIGMA_SUPPORTED:
                return None
            plan.append(("full", w, h, sigma_px, sigma_px, weight_rgb))
        else:
            cw = max(8, w // stride)
            ch = max(8, h // stride)
            if cw > w or ch > h:
                return None
            sx = sigma_px * (cw / float(w))
            sy = sigma_px * (ch / float(h))
            if sx > _MAX_SIGMA_SUPPORTED or sy > _MAX_SIGMA_SUPPORTED:
                return None
            plan.append(("coarse", cw, ch, sx, sy, weight_rgb))
    return plan


class WgpuBloomHalation:
    """Pooled WebGPU compute runner for coarse bloom and halation delta blurs."""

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
        """Release pooled bloom/halation GPU buffers safely when idle."""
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
                log.warning("Disabling wgpu bloom/halation (fallback to CPU): %s", detail)
            self._release_locked()
            return

        now = time.monotonic()
        self._consecutive_errors += 1
        self._last_error_time = now
        self._clear_pool_locked()

        if self._consecutive_errors >= _BREAKER_MAX_CONSECUTIVE:
            self._disabled_reason = reason
            log.warning(
                "Disabling wgpu bloom/halation after %d consecutive failures: %s",
                self._consecutive_errors,
                detail,
            )
            self._release_locked()
        else:
            self._retry_after_mono = now + self._cooldown_s
            log.warning(
                "Transient wgpu bloom/halation error (%d/%d), cooling down %.1fs (fallback to CPU): %s",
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
            shader = device.create_shader_module(code=code, label="bromidelab_bloom_halation")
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
                    label=f"bh_params_{i}",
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
        vec4_bytes = npix * 16
        y_bytes = npix * 4

        best_key: tuple[int, int] | None = None
        best_slot: dict[str, Any] | None = None
        best_bytes = -1
        for k, cand in self._pool.items():
            if (
                cand.get("rgb_bytes", 0) >= rgb_bytes
                and cand.get("vec4_bytes", 0) >= vec4_bytes
                and cand.get("y_bytes", 0) >= y_bytes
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
        slot_bytes = 3 * rgb_bytes + 4 * vec4_bytes + y_bytes
        max_slots = 1 if slot_bytes > 128_000_000 else 2

        while len(self._pool) >= max_slots:
            _, evicted = self._pool.popitem(last=False)
            _destroy_pool_slot(evicted)

        created: dict[str, Any] = {}
        try:
            created["b_in"] = device.create_buffer(
                size=rgb_bytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                label="bh_in",
            )
            created["b_out"] = device.create_buffer(
                size=rgb_bytes,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
                label="bh_out",
            )
            created["b_stage"] = device.create_buffer(
                size=rgb_bytes,
                usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
                label="bh_stage",
            )
            for name in ("b_work", "b_tmp_a", "b_tmp_b", "b_acc"):
                created[name] = device.create_buffer(
                    size=vec4_bytes,
                    usage=wgpu.BufferUsage.STORAGE,
                    label=f"bh_{name[2:]}",
                )
            created["b_y"] = device.create_buffer(
                size=y_bytes,
                usage=wgpu.BufferUsage.STORAGE,
                label="bh_y",
            )
            created["rgb_bytes"] = rgb_bytes
            created["vec4_bytes"] = vec4_bytes
            created["y_bytes"] = y_bytes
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
            label=f"bh_bg_{ep}_{p_idx}",
        )
        bgs[cache_key] = bg
        return bg

    def compute_delta(
        self,
        coarse_toned: np.ndarray,
        spec: FilmStockSpec,
        edits: EditParams,
        *,
        ref_width: int | None = None,
        cancel: CancelToken | None = None,
    ) -> np.ndarray | None:
        """Compute apply_bloom_and_halation(coarse_toned) - coarse_toned on GPU.

        Returns float32 (H, W, 3) delta array, or None to fall back cleanly to CPU.
        """
        del spec  # bloom/halation parameters come from edits; kept for API symmetry
        if coarse_toned.ndim != 3 or coarse_toned.shape[2] != 3:
            return None
        h, w = int(coarse_toned.shape[0]), int(coarse_toned.shape[1])
        if min(h, w) < 8:
            return None
        if not bloom_halation_active(edits):
            return np.zeros((h, w, 3), dtype=np.float32)

        bloom_amt = float(edits.bloom) / 100.0
        hal_amt = float(edits.halation) / 100.0
        do_bloom = bloom_amt > 1e-3
        do_hal = hal_amt > 1e-3
        if not do_bloom and not do_hal:
            return np.zeros((h, w, 3), dtype=np.float32)

        ref_w = int(ref_width) if ref_width else w
        bloom_plan = None
        hal_plan = None
        if do_bloom:
            r_norm = float(edits.bloom_radius) / 100.0
            base_r = max(1.0, (0.004 + 0.028 * r_norm) * ref_w)
            bloom_plan = _plan_blur_scales(w, h, base_r, _BLOOM_SCALES)
            if bloom_plan is None:
                return None
        if do_hal:
            sp_norm = float(edits.halation_spread) / 100.0
            s_base = max(1.2, (0.0022 + 0.014 * sp_norm) * ref_w)
            hal_plan = _plan_blur_scales(w, h, s_base, _HAL_SCALES)
            if hal_plan is None:
                return None

        src = (
            coarse_toned
            if (coarse_toned.dtype == np.float32 and coarse_toned.flags.c_contiguous)
            else np.ascontiguousarray(coarse_toned, dtype=np.float32)
        )
        npix = w * h
        rgb_bytes = npix * 3 * 4
        vec4_bytes = npix * 16
        bloom_amt_scaled = bloom_amt * 0.72
        hal_amt_scaled = hal_amt * 1.25
        t_low = 0.28 + (float(edits.halation_threshold) / 100.0) * 1.15

        with self._lock:
            if cancel is not None:
                cancel.raise_if_cancelled("optics")
            if not self._ensure_ready_locked():
                return None
            limit_bytes = min(self._max_storage_bytes, self._max_buffer_bytes)
            if max(rgb_bytes, vec4_bytes) > limit_bytes:
                return None

            self._inflight += 1
            try:
                slot = self._get_or_create_slot_locked(w, h)
                device = self._device
                queue = device.queue
                wgpu = self._wgpu

                queue.write_buffer(slot["b_in"], 0, src)

                enc = device.create_command_encoder(label="bh_encoder")
                cpass = enc.begin_compute_pass(label="bh_pass")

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
                    bg = self._get_bg_locked(slot, (ep, p_idx, *(id(b) for b in bufs)), ep, p_idx, bufs)
                    cpass.set_pipeline(self._pipelines[ep])
                    cpass.set_bind_group(0, bg)
                    cpass.dispatch_workgroups(gx, gy, 1)
                    p_idx += 1

                def emit_scales(
                    plan: list[tuple[str, int, int, float, float, tuple[float, float, float]]],
                ) -> None:
                    for mode, cw, ch, sx, sy, wt in plan:
                        if mode == "direct":
                            emit(
                                "add_direct_pass",
                                _pack_params(
                                    w, h, w, h, w, h, 0, 0,
                                    bloom_amt_scaled, t_low, hal_amt_scaled, wt, _ZEROS_KERNEL,
                                ),
                                full_gx,
                                full_gy,
                                (slot["b_work"], slot["b_acc"]),
                            )
                        elif mode == "full":
                            rx, wx = _gaussian_half_kernel(sx)
                            ry, wy = _gaussian_half_kernel(sy)
                            emit(
                                "blur_h_pass",
                                _pack_params(
                                    w, h, w, h, w, h, rx, 0,
                                    bloom_amt_scaled, t_low, hal_amt_scaled, wt, wx,
                                ),
                                full_gx,
                                full_gy,
                                (slot["b_work"], slot["b_tmp_b"]),
                            )
                            emit(
                                "blur_v_accum_pass",
                                _pack_params(
                                    w, h, w, h, w, h, ry, 0,
                                    bloom_amt_scaled, t_low, hal_amt_scaled, wt, wy,
                                ),
                                full_gx,
                                full_gy,
                                (slot["b_tmp_b"], slot["b_acc"]),
                            )
                        else:
                            cgx, cgy = _dispatch_dims(cw, ch)
                            rx, wx = _gaussian_half_kernel(sx)
                            ry, wy = _gaussian_half_kernel(sy)
                            emit(
                                "downsample_area_pass",
                                _pack_params(
                                    w, h, w, h, cw, ch, 0, 0,
                                    bloom_amt_scaled, t_low, hal_amt_scaled, wt, _ZEROS_KERNEL,
                                ),
                                cgx,
                                cgy,
                                (slot["b_work"], slot["b_tmp_a"]),
                            )
                            emit(
                                "blur_h_pass",
                                _pack_params(
                                    w, h, cw, ch, cw, ch, rx, 0,
                                    bloom_amt_scaled, t_low, hal_amt_scaled, wt, wx,
                                ),
                                cgx,
                                cgy,
                                (slot["b_tmp_a"], slot["b_tmp_b"]),
                            )
                            emit(
                                "blur_v_pass",
                                _pack_params(
                                    w, h, cw, ch, cw, ch, ry, 0,
                                    bloom_amt_scaled, t_low, hal_amt_scaled, wt, wy,
                                ),
                                cgx,
                                cgy,
                                (slot["b_tmp_b"], slot["b_tmp_a"]),
                            )
                            emit(
                                "upsample_accum_pass",
                                _pack_params(
                                    w, h, cw, ch, w, h, 0, 0,
                                    bloom_amt_scaled, t_low, hal_amt_scaled, wt, _ZEROS_KERNEL,
                                ),
                                full_gx,
                                full_gy,
                                (slot["b_tmp_a"], slot["b_acc"]),
                            )

                if do_bloom and bloom_plan is not None:
                    emit(
                        "bloom_extract_pass",
                        _pack_params(
                            w, h, w, h, w, h, 0, 0,
                            bloom_amt_scaled, t_low, hal_amt_scaled, (0.0, 0.0, 0.0), _ZEROS_KERNEL,
                        ),
                        full_gx,
                        full_gy,
                        (slot["b_in"], slot["b_work"], slot["b_acc"], slot["b_out"]),
                    )
                    emit_scales(bloom_plan)
                    emit(
                        "bloom_finalize_pass",
                        _pack_params(
                            w, h, w, h, w, h, 0, 0,
                            bloom_amt_scaled, t_low, hal_amt_scaled, (0.0, 0.0, 0.0), _ZEROS_KERNEL,
                        ),
                        full_gx,
                        full_gy,
                        (slot["b_in"], slot["b_acc"], slot["b_out"]),
                    )

                if do_hal and hal_plan is not None:
                    clear_out_flag = 0 if do_bloom else 1
                    emit(
                        "hal_luma_pass",
                        _pack_params(
                            w, h, w, h, w, h, 0, clear_out_flag,
                            bloom_amt_scaled, t_low, hal_amt_scaled, (0.0, 0.0, 0.0), _ZEROS_KERNEL,
                        ),
                        full_gx,
                        full_gy,
                        (slot["b_in"], slot["b_out"], slot["b_y"]),
                    )
                    emit(
                        "hal_extract_pass",
                        _pack_params(
                            w, h, w, h, w, h, 0, 0,
                            bloom_amt_scaled, t_low, hal_amt_scaled, (0.0, 0.0, 0.0), _ZEROS_KERNEL,
                        ),
                        full_gx,
                        full_gy,
                        (slot["b_in"], slot["b_out"], slot["b_y"], slot["b_work"], slot["b_acc"]),
                    )
                    emit_scales(hal_plan)
                    emit(
                        "hal_finalize_pass",
                        _pack_params(
                            w, h, w, h, w, h, 0, 0,
                            bloom_amt_scaled, t_low, hal_amt_scaled, (0.0, 0.0, 0.0), _ZEROS_KERNEL,
                        ),
                        full_gx,
                        full_gy,
                        (slot["b_acc"], slot["b_out"]),
                    )

                cpass.end()
                enc.copy_buffer_to_buffer(slot["b_out"], 0, slot["b_stage"], 0, rgb_bytes)
                queue.submit([enc.finish()])

                slot["b_stage"].map_sync(wgpu.MapMode.READ, 0, rgb_bytes)
                try:
                    mv = slot["b_stage"].read_mapped(0, rgb_bytes, copy=False)
                    result = np.frombuffer(mv, dtype=np.float32).reshape((h, w, 3)).copy()
                finally:
                    slot["b_stage"].unmap()

                if not np.isfinite(result).all():
                    log.warning("Non-finite GPU bloom/halation delta; falling back to CPU")
                    return None

                self._reset_errors_locked()
                return result
            except CancelledError:
                raise
            except Exception as exc:
                if _OOM_RE.search(str(exc)):
                    self._trip_breaker_locked("GPU OOM during bloom/halation", exc, permanent=False)
                else:
                    self._trip_breaker_locked("bloom/halation execution failed", exc, permanent=False)
                return None
            finally:
                self._inflight = max(0, self._inflight - 1)


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: WgpuBloomHalation | None = None
_BACKEND_CACHE: weakref.WeakKeyDictionary[Any, tuple[Any, WgpuBloomHalation]] = weakref.WeakKeyDictionary()


def trim_gpu_bloom_pool(wgpu_backend: Any | None = None) -> int:
    """Release pooled bloom/halation buffers for wgpu_backend (or singleton if None) when idle."""
    inst: WgpuBloomHalation | None = None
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


def release_gpu_bloom(wgpu_backend: Any | None = None, *, _locked: bool = False) -> None:
    """Pop and release cached WgpuBloomHalation for wgpu_backend (or singleton if None)."""
    global _SINGLETON
    inst: WgpuBloomHalation | None = None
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


def get_gpu_bloom(wgpu_backend: Any | None = None) -> WgpuBloomHalation | None:
    """Return a cached WgpuBloomHalation instance (reusing wgpu_backend device & lock safely)."""
    global _SINGLETON
    if wgpu_backend is not None:
        backend_lock = getattr(wgpu_backend, "_lock", None)
        stale: WgpuBloomHalation | None = None
        result: WgpuBloomHalation | None = None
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
                    result = WgpuBloomHalation(device=dev, wgpu_mod=wgpu_mod, shared_lock=backend_lock)
                    _BACKEND_CACHE[wgpu_backend] = (dev, result)
                elif cached is not None:
                    stale = _BACKEND_CACHE.pop(wgpu_backend)[1]
        if stale is not None:
            stale.release()
        return result
    with _SINGLETON_LOCK:
        if _SINGLETON is None:
            _SINGLETON = WgpuBloomHalation()
        return _SINGLETON


def try_compute_bloom_halation_delta_gpu(
    coarse_toned: np.ndarray,
    spec: FilmStockSpec,
    edits: EditParams,
    *,
    ref_width: int | None = None,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> np.ndarray | None:
    """Convenience entry point for GPU coarse bloom/halation delta with safe CPU fallback."""
    if not bloom_halation_active(edits):
        if coarse_toned.ndim != 3 or coarse_toned.shape[2] != 3:
            return None
        return np.zeros(coarse_toned.shape, dtype=np.float32)
    runner = get_gpu_bloom(wgpu_backend=wgpu_backend)
    if runner is None:
        return None
    return runner.compute_delta(
        coarse_toned,
        spec,
        edits,
        ref_width=ref_width,
        cancel=cancel,
    )
