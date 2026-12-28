"""Headless cross-platform WebGPU (wgpu-native) compute backend for fused tile Island C.

Uses storage buffers with explicit bilinear/trilinear interpolation so no optional
GPU features (e.g. float32-filterable) are needed across Metal, Vulkan, and DX12.
Pipelined with pooled execution slots so queue.submit() and map_sync() overlap across
worker threads while JPEG encoding runs outside all GPU locks.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import queue
import re
import struct
import threading
import time
from typing import Any

import cv2
import numpy as np

from bromidelab.hardware import LOW_RAM_THRESHOLD_GB, get_hardware_profile, is_low_ram_host
from bromidelab.models import EditParams, FilmStockSpec
from bromidelab.pipeline.context import CancelledError
from bromidelab.pipeline.fast_lut import _make_cache_key as _make_lut_cache_key
from bromidelab.pipeline.fast_lut import get_float_luts
from bromidelab.pipeline.kernels import (
    bloom_halation_active,
    compute_film_base_gpu_params,
    effective_clarity,
)

log = logging.getLogger("bromidelab.wgpu")

_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "tile_film_island.wgsl"
_WG_SIZE = 16
_MAX_BLUR_RADIUS = 15
_DEFAULT_SLOT_COUNT = 2
_MAX_VRAM_LOW_RAM = 256_000_000
_MAX_VRAM_HIGH_RAM = 512_000_000
_MAX_CONSECUTIVE_ERRORS = 3
_RETRY_COOLDOWN_S = 30.0
_MAX_PREP_ATTEMPTS = 10
_BATCH_MAX_TILES = 24
_BATCH_STAGING_ALIGN = 256
_BATCH_STAGING_MAX_LOW_RAM = 32_000_000
_BATCH_STAGING_MAX_HIGH_RAM = 64_000_000
_BATCH_SCRATCH_MAX_LOW_RAM = 96_000_000
_BATCH_SCRATCH_MAX_HIGH_RAM = 192_000_000
_OOM_RE = re.compile(r"\b(?:out[\s_-]?of[\s_-]?memory|outofmemory|oom)\b", re.IGNORECASE)

_TONE_STRUCT = struct.Struct("<12f12I")
_BLUR_STRUCT = struct.Struct("<4I16f")
_SHARP_STRUCT = struct.Struct("<4f8I")
_OPTICS_STRUCT = struct.Struct("<8I")
_FILM_STRUCT = struct.Struct("<12f4I4f8I4f")

_UNIFORM_SIZES: tuple[tuple[str, int], ...] = (
    ("tone", _TONE_STRUCT.size),
    ("sharp_i", _SHARP_STRUCT.size),
    ("sharp_m", _SHARP_STRUCT.size),
    ("sharp_r", _SHARP_STRUCT.size),
    ("sharp_u", _SHARP_STRUCT.size),
    ("sharp_s", _SHARP_STRUCT.size),
    ("sharp_f", _SHARP_STRUCT.size),
    ("opt", _OPTICS_STRUCT.size),
    ("film", _FILM_STRUCT.size),
    ("blur_psf", _BLUR_STRUCT.size),
    ("blur_b1", _BLUR_STRUCT.size),
    ("blur_b2", _BLUR_STRUCT.size),
    ("blur_mask", _BLUR_STRUCT.size),
    ("blur_estg", _BLUR_STRUCT.size),
)


def _dispatch_dims(w: int, h: int) -> tuple[int, int]:
    return ((w + _WG_SIZE - 1) // _WG_SIZE, (h + _WG_SIZE - 1) // _WG_SIZE)


def _dispatch_dims_h(w: int, h: int) -> tuple[int, int]:
    return ((w + 63) // 64, h)


def _pack_gaussian_weights(sigma: float) -> tuple[int, tuple[float, ...]]:
    """Build half-kernel Gaussian weights matching OpenCV CV_32F default ksize."""
    sig = max(0.05, float(sigma))
    ksize = int(round(sig * 6.0 + 1.0)) | 1
    ksize = max(3, min(2 * _MAX_BLUR_RADIUS + 1, ksize))
    radius = ksize // 2
    k = cv2.getGaussianKernel(ksize, sig, ktype=cv2.CV_32F).ravel()
    w = [0.0] * 16
    w[0] = float(k[radius])
    for i in range(1, radius + 1):
        w[i] = float(k[radius + i])
    return radius, tuple(w)


def _pack_fixed_gaussian_weights(ksize: int, sigma: float) -> tuple[int, tuple[float, ...]]:
    ksize = max(3, min(2 * _MAX_BLUR_RADIUS + 1, int(ksize) | 1))
    radius = ksize // 2
    k = cv2.getGaussianKernel(ksize, float(sigma), ktype=cv2.CV_32F).ravel()
    w = [0.0] * 16
    w[0] = float(k[radius])
    for i in range(1, radius + 1):
        w[i] = float(k[radius + i])
    return radius, tuple(w)


def _default_max_vram_bytes() -> int:
    try:
        from bromidelab.hardware import detect_total_ram_gb

        if is_low_ram_host(detect_total_ram_gb()):
            return _MAX_VRAM_LOW_RAM
    except Exception:
        return _MAX_VRAM_LOW_RAM
    return _MAX_VRAM_HIGH_RAM


def _align_up(value: int, align: int = _BATCH_STAGING_ALIGN) -> int:
    if align <= 1:
        return int(value)
    rem = int(value) % align
    return int(value) if rem == 0 else int(value) + (align - rem)


def _default_batch_budgets() -> tuple[int, int]:
    try:
        from bromidelab.hardware import detect_total_ram_gb

        if is_low_ram_host(detect_total_ram_gb()):
            return _BATCH_STAGING_MAX_LOW_RAM, _BATCH_SCRATCH_MAX_LOW_RAM
    except Exception:
        return _BATCH_STAGING_MAX_LOW_RAM, _BATCH_SCRATCH_MAX_LOW_RAM
    return _BATCH_STAGING_MAX_HIGH_RAM, _BATCH_SCRATCH_MAX_HIGH_RAM


def _safe_destroy(buf: Any) -> None:
    if buf is None:
        return
    try:
        buf.destroy()
    except Exception:
        pass


class _GpuBufferLRU:
    """Bounded byte-accounting LRU of wgpu GPUBuffer objects keyed by tuple."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.used_bytes = 0
        self._items: OrderedDict[tuple[Any, ...], tuple[Any, int]] = OrderedDict()

    def get(self, key: tuple[Any, ...]) -> Any | None:
        entry = self._items.get(key)
        if entry is None:
            return None
        self._items.move_to_end(key)
        return entry[0]

    def put(
        self,
        key: tuple[Any, ...],
        buf: Any,
        nbytes: int,
        *,
        on_evict: Callable[[Any], None] | None = None,
    ) -> tuple[bool, list[tuple[Any, ...]]]:
        destroy = on_evict or _safe_destroy
        evicted_keys: list[tuple[Any, ...]] = []
        old = self._items.pop(key, None)
        if old is not None:
            self.used_bytes -= old[1]
            destroy(old[0])
            if nbytes > self.max_bytes:
                evicted_keys.append(key)
        if nbytes > self.max_bytes:
            return False, evicted_keys
        self._items[key] = (buf, int(nbytes))
        self._items.move_to_end(key)
        self.used_bytes += int(nbytes)
        while self.used_bytes > self.max_bytes and self._items:
            ev_key, (ev_buf, ev_sz) = self._items.popitem(last=False)
            self.used_bytes -= ev_sz
            evicted_keys.append(ev_key)
            destroy(ev_buf)
        return True, evicted_keys

    def invalidate_photo(
        self,
        photo_id: str,
        *,
        on_evict: Callable[[Any], None] | None = None,
    ) -> int:
        destroy = on_evict or _safe_destroy
        removed = 0
        for k in [k for k in self._items if k and k[0] == photo_id]:
            buf, sz = self._items.pop(k)
            self.used_bytes -= sz
            destroy(buf)
            removed += 1
        return removed

    def trim_other_photos(
        self,
        keep_photo_ids: set[str] | frozenset[str],
        *,
        protected_photo_ids: set[str] | frozenset[str] = frozenset(),
        on_evict: Callable[[Any], None] | None = None,
    ) -> int:
        destroy = on_evict or _safe_destroy
        removed = 0
        for k in [
            k
            for k in self._items
            if k and k[0] not in keep_photo_ids and k[0] not in protected_photo_ids
        ]:
            buf, sz = self._items.pop(k)
            self.used_bytes -= sz
            destroy(buf)
            removed += 1
        return removed

    def clear(self, *, on_evict: Callable[[Any], None] | None = None) -> None:
        destroy = on_evict or _safe_destroy
        while self._items:
            _, (buf, _) = self._items.popitem(last=False)
            destroy(buf)
        self.used_bytes = 0


class _TileSlot:
    """Per-flight GPU scratch, uniform, bind-group, and MAP_READ staging buffers."""

    def __init__(self, device: Any, wgpu: Any, slot_id: int) -> None:
        self.slot_id = slot_id
        self.scratch: dict[str, tuple[Any, int]] = {}
        self.uniforms: dict[str, Any] = {
            name: device.create_buffer(
                size=sz,
                usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
                label=f"s{slot_id}_u_{name}",
            )
            for name, sz in _UNIFORM_SIZES
        }
        self.rl_bgs: tuple[tuple[int, int], dict[str, Any]] | None = None
        self.staging_read: tuple[Any, int] | None = None
        self._batch_slots: list[_TileSlot] = []

    def get_batch_slot(self, device: Any, wgpu: Any, idx: int) -> _TileSlot:
        while len(self._batch_slots) <= idx:
            child_id = self.slot_id * 1000 + len(self._batch_slots) + 1
            self._batch_slots.append(_TileSlot(device, wgpu, child_id))
        return self._batch_slots[idx]

    def get_scratch(self, device: Any, wgpu: Any, name: str, min_bytes: int) -> Any:
        req = max(16, (int(min_bytes) + 15) & ~15)
        cur = self.scratch.get(name)
        if cur is not None and cur[1] >= req:
            return cur[0]
        if cur is not None:
            _safe_destroy(cur[0])
        buf = device.create_buffer(
            size=req,
            usage=(
                wgpu.BufferUsage.STORAGE
                | wgpu.BufferUsage.COPY_DST
                | wgpu.BufferUsage.COPY_SRC
            ),
            label=f"s{self.slot_id}_scratch_{name}",
        )
        self.scratch[name] = (buf, req)
        self.rl_bgs = None
        return buf

    def get_staging_read(self, device: Any, wgpu: Any, min_bytes: int) -> Any:
        req = max(256, (int(min_bytes) + 255) & ~255)
        if self.staging_read is not None and self.staging_read[1] >= req:
            return self.staging_read[0]
        if self.staging_read is not None:
            _safe_destroy(self.staging_read[0])
        buf = device.create_buffer(
            size=req,
            usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST,
            label=f"s{self.slot_id}_staging_read",
        )
        self.staging_read = (buf, req)
        return buf

    def trim_batch_slots(self) -> int:
        """Destroy cached child batch slots and return how many were released."""
        count = len(self._batch_slots)
        for child in self._batch_slots:
            child.destroy()
        self._batch_slots.clear()
        return count

    def destroy(self) -> None:
        for buf, _ in self.scratch.values():
            _safe_destroy(buf)
        self.scratch.clear()
        for buf in self.uniforms.values():
            _safe_destroy(buf)
        self.uniforms.clear()
        self.rl_bgs = None
        if self.staging_read is not None:
            _safe_destroy(self.staging_read[0])
            self.staging_read = None
        self.trim_batch_slots()


@dataclass
class _CoalesceEntry:
    request: dict[str, Any]
    est_bytes: int
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None


@dataclass(frozen=True)
class GpuCapabilities:
    available: bool
    adapter_name: str = ""
    vendor: str = ""
    backend: str = ""
    device_type: str = ""
    slot_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "adapter_name": self.adapter_name,
            "vendor": self.vendor,
            "backend": self.backend,
            "device_type": self.device_type,
            "slot_count": self.slot_count,
        }


class WgpuRenderBackend:
    """Headless wgpu-native renderer fusing Island C (Tone/Dehaze/Sharpen/Optics/LUT/Pack)."""

    name = "wgpu"
    is_gpu = True

    def __init__(
        self,
        *,
        max_vram_bytes: int | None = None,
        slot_count: int = _DEFAULT_SLOT_COUNT,
    ) -> None:
        self._lock = threading.Lock()
        resolved_vram = _default_max_vram_bytes() if max_vram_bytes is None else int(max_vram_bytes)
        self._max_vram_bytes = max(64_000_000, resolved_vram)
        self._slot_count = max(1, int(slot_count))
        self._disabled_reason: str | None = None
        self._consecutive_errors = 0
        self._retry_after_mono = 0.0
        self._max_consecutive_errors = _MAX_CONSECUTIVE_ERRORS
        self._cooldown_s = _RETRY_COOLDOWN_S
        self._inflight_photos: dict[str, int] = {}
        self._inflight_count = 0
        self._pinned_photos: dict[str, int] = {}
        self._deferred_release = False
        self._deferred_destroy: list[Any] = []
        self._deferred_photo_destroy: dict[str, list[Any]] = {}
        self._wgpu: Any = None
        self._device: Any = None
        self._adapter_name: str = ""
        self._gpu_caps: GpuCapabilities | None = None
        self._pipelines: dict[str, Any] = {}
        self._bgls: dict[str, Any] = {}
        self._warmed = False
        self._gen = 0

        half_vram = max(32_000_000, self._max_vram_bytes // 2)
        aux_scale = max(0.25, min(1.0, self._max_vram_bytes / float(_MAX_VRAM_HIGH_RAM)))
        self._lin_core = _GpuBufferLRU(half_vram)
        self._post_optics = _GpuBufferLRU(half_vram)
        self._bh_bufs = _GpuBufferLRU(int(64_000_000 * aux_scale))
        self._dehaze_bufs = _GpuBufferLRU(int(32_000_000 * aux_scale))
        self._clarity_bufs = _GpuBufferLRU(int(16_000_000 * aux_scale))
        self._bh_shapes: dict[tuple[Any, ...], tuple[int, int]] = {}
        self._clarity_shapes: dict[tuple[Any, ...], tuple[int, int]] = {}
        self._lut_pairs: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()

        self._dummy_f32: Any = None
        self._dummy_clarity_buf: Any = None
        self._all_slots: list[_TileSlot] = []
        self._free_slots: queue.Queue[_TileSlot] = queue.Queue()
        self._coalesce_lock = threading.Lock()
        self._coalesce_cv = threading.Condition(self._coalesce_lock)
        self._coalesce_queue: list[_CoalesceEntry] = []
        self._coalesce_flushing = False

    @property
    def adapter_name(self) -> str:
        return self._adapter_name

    def get_gpu_capabilities(self) -> GpuCapabilities:
        """Return cached GPU capabilities, probing once if not yet initialized."""
        with self._lock:
            if self._gpu_caps is not None:
                return self._gpu_caps
            if (
                self._disabled_reason is not None
                or self._deferred_release
                or self._in_cooldown_locked()
            ):
                return GpuCapabilities(available=False)
            ok = self._ensure_device_locked()
            if ok and self._gpu_caps is not None:
                return self._gpu_caps
            return GpuCapabilities(available=False)

    def _in_cooldown_locked(self) -> bool:
        return self._retry_after_mono > 0.0 and time.monotonic() < self._retry_after_mono

    def is_available(self) -> bool:
        with self._lock:
            if self._disabled_reason is not None or self._deferred_release or self._in_cooldown_locked():
                return False
            return self._ensure_device_locked()

    def has_checkpoint(
        self,
        lin_core_key: tuple[Any, ...],
        post_optics_key: tuple[Any, ...],
        *,
        has_bh: bool,
    ) -> bool:
        with self._lock:
            if (
                self._device is None
                or self._disabled_reason is not None
                or self._deferred_release
                or self._in_cooldown_locked()
            ):
                return False
            if has_bh and self._post_optics.get(post_optics_key) is not None:
                return True
            return self._lin_core.get(lin_core_key) is not None

    def _destroy_or_defer_locked(self, buf: Any) -> None:
        if buf is None:
            return
        if self._inflight_count > 0:
            self._deferred_destroy.append(buf)
        else:
            _safe_destroy(buf)

    def _drain_deferred_destroy_locked(self) -> None:
        if self._deferred_destroy:
            to_destroy = self._deferred_destroy
            self._deferred_destroy = []
            for buf in to_destroy:
                _safe_destroy(buf)

    def _drain_deferred_photo_destroy_locked(self, photo_id: str) -> None:
        bufs = self._deferred_photo_destroy.pop(photo_id, None)
        if bufs:
            for buf in bufs:
                _safe_destroy(buf)

    def _put_lru_locked(
        self,
        lru: _GpuBufferLRU,
        key: tuple[Any, ...],
        buf: Any,
        nbytes: int,
        *,
        shapes: dict[tuple[Any, ...], tuple[int, int]] | None = None,
    ) -> bool:
        cached, evicted_keys = lru.put(key, buf, nbytes, on_evict=self._destroy_or_defer_locked)
        if shapes is not None:
            for ev_key in evicted_keys:
                shapes.pop(ev_key, None)
        return cached

    def _trip_breaker_locked(self, reason: str, exc: Exception | None = None) -> None:
        if self._disabled_reason is None:
            self._disabled_reason = reason
            log.warning("Disabling wgpu backend (falling back to CPU): %s (%s)", reason, exc)
        self._release_locked()

    def _record_transient_error_locked(self, reason: str, exc: Exception | None = None) -> None:
        self._consecutive_errors += 1
        msg = str(exc).lower() if exc is not None else ""
        if _OOM_RE.search(msg):
            self._lin_core.clear(on_evict=self._destroy_or_defer_locked)
            self._post_optics.clear(on_evict=self._destroy_or_defer_locked)
            self._bh_bufs.clear(on_evict=self._destroy_or_defer_locked)
            self._dehaze_bufs.clear(on_evict=self._destroy_or_defer_locked)
            self._clarity_bufs.clear(on_evict=self._destroy_or_defer_locked)
            self._bh_shapes.clear()
            self._clarity_shapes.clear()
        if self._consecutive_errors >= self._max_consecutive_errors:
            self._trip_breaker_locked(
                f"{reason} ({self._consecutive_errors} consecutive failures)", exc
            )
            return
        self._retry_after_mono = time.monotonic() + self._cooldown_s
        log.warning(
            "Transient wgpu error (%d/%d), cooling down %.1fs (falling back to CPU): %s (%s)",
            self._consecutive_errors,
            self._max_consecutive_errors,
            self._cooldown_s,
            reason,
            exc,
        )

    def _ensure_device_locked(self) -> bool:
        if self._disabled_reason is not None or self._deferred_release or self._in_cooldown_locked():
            return False
        if self._device is not None:
            return True
        try:
            import wgpu  # type: ignore[import-not-found]
        except Exception as exc:
            self._trip_breaker_locked("wgpu import failed", exc)
            return False

        try:
            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            if adapter is None:
                self._trip_breaker_locked("no WebGPU adapter available")
                return False
            info = dict(adapter.info) if getattr(adapter, "info", None) else {}
            adapter_name = str(info.get("device") or info.get("description") or "")
            vendor = str(info.get("vendor") or "")
            backend_label = str(info.get("backend_type") or "")
            device_type = str(info.get("adapter_type") or "")
            dev_label = adapter_name or "unknown"
            self._adapter_name = f"{dev_label} ({backend_label or 'wgpu'})"
            hw = get_hardware_profile()
            caps_slot_count = (
                1
                if (
                    hw.os_name == "macos"
                    or hw.total_ram_gb <= _LOW_RAM_THRESHOLD_GB
                    or "integrated" in device_type.lower()
                )
                else 2
            )
            pending_gpu_caps = GpuCapabilities(
                available=True,
                adapter_name=adapter_name,
                vendor=vendor,
                backend=backend_label,
                device_type=device_type,
                slot_count=caps_slot_count,
            )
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
            code = _SHADER_PATH.read_text(encoding="utf-8")
            shader = device.create_shader_module(code=code, label="bromidelab_tile_island")

            entries = [
                "tone_dehaze_pass",
                "sharp_init_pass",
                "sep_blur_h_pass",
                "sep_blur_v_pass",
                "sharp_mask_pass",
                "rl_v_ratio_pass",
                "rl_v_update_pass",
                "sharp_est_sqrt_pass",
                "sharp_finish_pass",
                "optics_apply_pass",
                "film_lut_pack_pass",
            ]
            pipelines: dict[str, Any] = {}
            bgls: dict[str, Any] = {}
            for ep in entries:
                pipe = device.create_compute_pipeline(
                    layout="auto",
                    compute={"module": shader, "entry_point": ep},
                    label=ep,
                )
                pipelines[ep] = pipe
                bgls[ep] = pipe.get_bind_group_layout(0)

            self._wgpu = wgpu
            self._device = device
            self._pipelines = pipelines
            self._bgls = bgls
            self._gen += 1

            self._dummy_f32 = device.create_buffer(
                size=16,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                label="dummy_f32",
            )
            device.queue.write_buffer(self._dummy_f32, 0, b"\x00" * 16)
            self._dummy_clarity_buf = device.create_buffer(
                size=16,
                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                label="dummy_clarity_buf",
            )
            device.queue.write_buffer(self._dummy_clarity_buf, 0, b"\x00" * 16)

            self._all_slots = [
                _TileSlot(device, wgpu, i) for i in range(self._slot_count)
            ]
            self._free_slots = queue.Queue()
            for slot in self._all_slots:
                self._free_slots.put(slot)
            self._gpu_caps = pending_gpu_caps

            log.info(
                "Initialized headless wgpu backend on %s (%d slots)",
                self._adapter_name,
                self._slot_count,
            )
            return True
        except Exception as exc:
            self._trip_breaker_locked("wgpu device/shader init failed", exc)
            return False

    def warmup(self) -> bool:
        """JIT-compile Metal/Vulkan pipelines with a tiny 64x64 pass ahead of first zoom tile."""
        with self._lock:
            if self._warmed:
                return True
            if not self._ensure_device_locked():
                return False
        try:
            from bromidelab.models import get_stock_spec

            spec = get_stock_spec("neutral")
            edits = EditParams(
                stock_id="neutral", sharpening=25.0, bloom=10.0, dehaze=10.0
            )
            dummy = np.zeros((76, 76, 3), dtype=np.float32)
            bh_d = np.zeros((16, 16, 3), dtype=np.float32)
            veil = np.zeros((16, 16), dtype=np.float32)
            res = self._render_tile_impl(
                consume_fn=None,
                photo_id="__warmup__",
                dn_s=dummy,
                lin_core_key=("__warmup_lc__",),
                post_optics_key=("__warmup_po__",),
                spec=spec,
                edits=edits,
                mod_w=0.0,
                noise_sigma=0.002,
                is_proxy=False,
                wb_gains=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                veil_oriented=veil,
                t_oriented=veil,
                veil_scale=1.0,
                bh_key=("__warmup_bh__",),
                bh_delta_fn=lambda: bh_d,
                full_w=128,
                full_h=128,
                sx0=0,
                sy0=0,
                sx1=76,
                sy1=76,
                x0=6,
                y0=6,
                cx0=6,
                cy0=6,
                tw=64,
                th=64,
                src_fp_token="warmup",
                flip_h=False,
                norm_rot90=0,
            )
            self.invalidate_photo("__warmup__")
            if res is not None:
                with self._lock:
                    self._warmed = True
                return True
            return False
        except Exception:
            try:
                self.invalidate_photo("__warmup__")
            except Exception:
                pass
            return False

    def _get_lut_pair_locked(
        self,
        spec: FilmStockSpec,
        edits: EditParams,
        film_base_w: float,
        *,
        key: tuple[Any, ...] | None = None,
        luts: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[Any, Any]:
        lut_key = _make_lut_cache_key(spec, edits, film_base_w) if key is None else key
        cached = self._lut_pairs.get(lut_key)
        if cached is not None:
            self._lut_pairs.move_to_end(lut_key)
            return cached
        if luts is None:
            lut1d_f32, lut3d_f32 = get_float_luts(spec, edits, film_base_w, wgpu_backend=self)
        else:
            lut1d_f32, lut3d_f32 = luts
        wgpu = self._wgpu
        dev = self._device
        b1 = dev.create_buffer_with_data(
            data=lut1d_f32,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
        )
        b3 = dev.create_buffer_with_data(
            data=lut3d_f32,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
        )
        self._lut_pairs[lut_key] = (b1, b3)
        self._lut_pairs.move_to_end(lut_key)
        while len(self._lut_pairs) > 24:
            _, (ob1, ob3) = self._lut_pairs.popitem(last=False)
            self._destroy_or_defer_locked(ob1)
            self._destroy_or_defer_locked(ob3)
        return b1, b3

    def _get_or_upload_f32_locked(
        self,
        lru: _GpuBufferLRU,
        key: tuple[Any, ...],
        arr: np.ndarray,
        *,
        already_contiguous: bool = False,
        shapes: dict[tuple[Any, ...], tuple[int, int]] | None = None,
        temp_bufs: list[Any] | None = None,
    ) -> tuple[Any, bool]:
        cached = lru.get(key)
        if cached is not None:
            return cached, True
        src = arr if already_contiguous else np.ascontiguousarray(arr, dtype=np.float32)
        buf = self._device.create_buffer_with_data(
            data=src,
            usage=self._wgpu.BufferUsage.STORAGE | self._wgpu.BufferUsage.COPY_DST,
        )
        stored = self._put_lru_locked(lru, key, buf, int(src.nbytes), shapes=shapes)
        if not stored and temp_bufs is not None:
            temp_bufs.append(buf)
        return buf, stored

    def _bg(self, ep: str, buffers: list[Any]) -> Any:
        return self._device.create_bind_group(
            layout=self._bgls[ep],
            entries=[
                {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                for i, b in enumerate(buffers)
            ],
        )

    def _encode_sep_blur_locked(
        self,
        slot: _TileSlot,
        pass_enc: Any,
        uniform_name: str,
        src: Any,
        tmp: Any,
        dst: Any,
        w: int,
        h: int,
        radius: int,
        weights: tuple[float, ...],
    ) -> None:
        self._device.queue.write_buffer(
            slot.uniforms[uniform_name],
            0,
            _BLUR_STRUCT.pack(w, h, radius, 0, *weights),
        )
        hx, hy = _dispatch_dims_h(w, h)
        vx, vy = _dispatch_dims(w, h)
        u = slot.uniforms[uniform_name]
        pass_enc.set_pipeline(self._pipelines["sep_blur_h_pass"])
        pass_enc.set_bind_group(0, self._bg("sep_blur_h_pass", [u, src, tmp]))
        pass_enc.dispatch_workgroups(hx, hy, 1)
        pass_enc.set_pipeline(self._pipelines["sep_blur_v_pass"])
        pass_enc.set_bind_group(0, self._bg("sep_blur_v_pass", [u, tmp, dst]))
        pass_enc.dispatch_workgroups(vx, vy, 1)

    def render_tile_bgra(
        self,
        *,
        consume_fn: Any = None,
        cache_checkpoints: bool = True,
        dn_s_fn: Callable[[], np.ndarray | None] | None = None,
        batch_coalesce: bool = False,
        batch_window_ms: float = 2.0,
        **kwargs: Any,
    ) -> Any:
        """Execute fused Island C outputting BGRA8; calls consume_fn(bgra_view) if given."""
        if batch_coalesce:
            req = dict(kwargs)
            req["consume_fn"] = consume_fn
            req["cache_checkpoints"] = cache_checkpoints
            req["dn_s_fn"] = dn_s_fn
            return self._enqueue_coalesced_tile(req, batch_window_ms=batch_window_ms)
        return self._render_tile_impl(
            consume_fn=consume_fn,
            cache_checkpoints=cache_checkpoints,
            dn_s_fn=dn_s_fn,
            **kwargs,
        )

    def _enqueue_coalesced_tile(
        self,
        request: dict[str, Any],
        *,
        batch_window_ms: float = 2.0,
    ) -> Any:
        tw = int(request.get("tw", 0) or 0)
        th = int(request.get("th", 0) or 0)
        if tw <= 0 or th <= 0:
            return None
        staging_budget, _ = _default_batch_budgets()
        est_bytes = _align_up(tw * th * 4)
        entry = _CoalesceEntry(request=request, est_bytes=est_bytes)
        with self._coalesce_lock:
            self._coalesce_queue.append(entry)
            queued_bytes = sum(e.est_bytes for e in self._coalesce_queue)
            is_leader = not self._coalesce_flushing
            if is_leader:
                self._coalesce_flushing = True
            if len(self._coalesce_queue) >= _BATCH_MAX_TILES or queued_bytes >= staging_budget:
                self._coalesce_cv.notify_all()

        if not is_leader:
            entry.done.wait()
            if entry.error is not None:
                raise entry.error
            return entry.result

        try:
            deadline = time.monotonic() + max(0.0, float(batch_window_ms)) / 1000.0
            while True:
                batch: list[_CoalesceEntry] = []
                batch_exc: BaseException | None = None
                try:
                    with self._coalesce_lock:
                        while True:
                            queued_bytes = sum(e.est_bytes for e in self._coalesce_queue)
                            if (
                                len(self._coalesce_queue) >= _BATCH_MAX_TILES
                                or queued_bytes >= staging_budget
                            ):
                                break
                            rem = deadline - time.monotonic()
                            if rem <= 0.0:
                                break
                            self._coalesce_cv.wait(timeout=rem)
                        if not self._coalesce_queue:
                            self._coalesce_flushing = False
                            break
                        total = 0
                        while self._coalesce_queue and len(batch) < _BATCH_MAX_TILES:
                            nxt = self._coalesce_queue[0]
                            if batch and total + nxt.est_bytes > staging_budget:
                                break
                            batch.append(self._coalesce_queue.pop(0))
                            total += nxt.est_bytes
                    results, errors = self._render_tiles_batch_internal(
                        [e.request for e in batch],
                        default_cache_checkpoints=True,
                    )
                    for e, res, err in zip(batch, results, errors):
                        e.result = res
                        e.error = err
                        e.done.set()
                except BaseException as exc:
                    batch_exc = exc
                finally:
                    if batch:
                        fallback_exc = batch_exc or RuntimeError("coalesced batch exited without result")
                        for e in batch:
                            if not e.done.is_set():
                                e.result = None
                                e.error = fallback_exc
                                e.done.set()
                deadline = time.monotonic()
        except BaseException as exc:
            with self._coalesce_lock:
                leftover = self._coalesce_queue[:]
                self._coalesce_queue.clear()
                self._coalesce_flushing = False
            for e in leftover:
                e.result = None
                e.error = exc
                e.done.set()
            if not entry.done.is_set():
                entry.error = exc
                entry.done.set()

        if entry.error is not None:
            raise entry.error
        return entry.result

    def render_tiles_batch(
        self,
        requests: Sequence[dict[str, Any]],
        *,
        cache_checkpoints: bool = True,
    ) -> list[Any | None]:
        """Execute multiple tiles in 1 CommandEncoder, 1 queue.submit, and 1 map_sync."""
        if not requests:
            return []
        results, errors = self._render_tiles_batch_internal(
            requests,
            default_cache_checkpoints=cache_checkpoints,
        )
        for err in errors:
            if err is not None:
                raise err
        return results

    def _fallback_batch_per_tile(
        self,
        requests: Sequence[dict[str, Any]],
        default_cache_checkpoints: bool,
    ) -> tuple[list[Any | None], list[BaseException | None]]:
        results: list[Any | None] = [None] * len(requests)
        errors: list[BaseException | None] = [None] * len(requests)
        for idx, req in enumerate(requests):
            try:
                tw = int(req.get("tw", 0) or 0)
                th = int(req.get("th", 0) or 0)
                if tw <= 0 or th <= 0:
                    results[idx] = None
                    continue
                rk = dict(req)
                rk.setdefault("cache_checkpoints", default_cache_checkpoints)
                rk.pop("batch_coalesce", None)
                rk.pop("batch_window_ms", None)
                results[idx] = self.render_tile_bgra(**rk)
            except BaseException as exc:
                errors[idx] = exc
        return results, errors

    def _prepare_batch_item(
        self,
        idx: int,
        req: dict[str, Any],
        default_cache_checkpoints: bool,
    ) -> dict[str, Any] | None:
        try:
            tw = int(req["tw"])
            th = int(req["th"])
            if tw <= 0 or th <= 0:
                return None
            sx0 = int(req["sx0"])
            sy0 = int(req["sy0"])
            sx1 = int(req["sx1"])
            sy1 = int(req["sy1"])
            sw, sh = sx1 - sx0, sy1 - sy0
            if sw <= 0 or sh <= 0:
                return None
            spec = req["spec"]
            edits = req["edits"]
            mod_w = float(req["mod_w"])
            photo_id = str(req["photo_id"])
            src_fp_token = str(req["src_fp_token"])
            flip_h = bool(req["flip_h"])
            norm_rot90 = int(req["norm_rot90"])
            noise_sigma = float(req["noise_sigma"])
            wb_gains = req["wb_gains"]
            veil_oriented = req.get("veil_oriented")
            t_oriented = req.get("t_oriented")
            has_bh = bloom_halation_active(edits)
            has_sharp = (float(edits.sharpening) / 100.0) > 1e-3
            has_dehaze = abs(edits.dehaze) > 1e-3
            eff_clar = effective_clarity(edits, spec)
            core_bytes = tw * th * 16
            halo_bytes = sw * sh * 16
            out_rgba_bytes = tw * th * 4
            est_scratch = (
                out_rgba_bytes
                + halo_bytes
                + sw * sh * 12
                + core_bytes * 2
                + (sw * sh * 4 * 12 if has_sharp else 0)
            )
            return {
                "idx": idx,
                "req": req,
                "photo_id": photo_id,
                "dn_s": req.get("dn_s"),
                "dn_s_fn": req.get("dn_s_fn"),
                "consume_fn": req.get("consume_fn"),
                "cache_checkpoints": bool(req.get("cache_checkpoints", default_cache_checkpoints)),
                "lin_core_key": req["lin_core_key"],
                "post_optics_key": req["post_optics_key"],
                "spec": spec,
                "edits": edits,
                "mod_w": mod_w,
                "noise_sigma": noise_sigma,
                "is_proxy": bool(req["is_proxy"]),
                "wb_gains": wb_gains,
                "veil_oriented": veil_oriented,
                "t_oriented": t_oriented,
                "veil_scale": float(req["veil_scale"]),
                "bh_key": req.get("bh_key"),
                "bh_delta_fn": req.get("bh_delta_fn"),
                "full_w": int(req["full_w"]),
                "full_h": int(req["full_h"]),
                "sx0": sx0,
                "sy0": sy0,
                "sx1": sx1,
                "sy1": sy1,
                "sw": sw,
                "sh": sh,
                "x0": int(req["x0"]),
                "y0": int(req["y0"]),
                "cx0": int(req["cx0"]),
                "cy0": int(req["cy0"]),
                "tw": tw,
                "th": th,
                "out_rgba_bytes": out_rgba_bytes,
                "core_bytes": core_bytes,
                "halo_bytes": halo_bytes,
                "est_scratch": est_scratch,
                "has_bh": has_bh,
                "has_sharp": has_sharp,
                "has_dehaze": has_dehaze,
                "eff_clar": eff_clar,
                "clarity_key": req.get("clarity_key"),
                "clarity_grid_fn": req.get("clarity_grid_fn"),
                "lut_key": _make_lut_cache_key(spec, edits, mod_w),
                "orient_key": (photo_id, src_fp_token, flip_h, norm_rot90, "veil"),
                "t_key": (photo_id, src_fp_token, flip_h, norm_rot90, "tmap"),
                # Mutable prep state
                "cached_in_src": None,
                "dn_s_fetched": False,
                "cached_veil_src": None,
                "cached_tmap_src": None,
                "cached_bh_delta": None,
                "bh_computed": False,
                "cached_luts": None,
                "cached_clarity_arr": None,
                "clarity_computed": False,
                "disabled": False,
            }
        except Exception:
            return None

    def _encode_tile_passes_locked(
        self,
        dev: Any,
        wgpu: Any,
        q: Any,
        tile_slot: _TileSlot,
        pass_enc: Any,
        item: dict[str, Any],
        *,
        post_opt_buf: Any,
        lin_core_buf: Any,
        need_tone: bool,
        need_optics: bool,
        need_dehaze_upload: bool,
        temp_bufs: list[Any],
        batch_lin_core: dict[tuple[Any, ...], Any],
        batch_post_opt: dict[tuple[Any, ...], Any],
    ) -> tuple[Any, Any | None, Any | None]:
        """Encode one tile's Island C compute passes into pass_enc using tile_slot's own buffers."""
        tw = item["tw"]
        th = item["th"]
        sw = item["sw"]
        sh = item["sh"]
        sx0 = item["sx0"]
        sy0 = item["sy0"]
        x0 = item["x0"]
        y0 = item["y0"]
        cx0 = item["cx0"]
        cy0 = item["cy0"]
        full_w = item["full_w"]
        full_h = item["full_h"]
        core_bytes = item["core_bytes"]
        halo_bytes = item["halo_bytes"]
        out_rgba_bytes = item["out_rgba_bytes"]
        has_bh = item["has_bh"]
        has_sharp = item["has_sharp"]
        has_dehaze = item["has_dehaze"]
        eff_clar = item["eff_clar"]
        spec = item["spec"]
        edits = item["edits"]
        mod_w = item["mod_w"]
        noise_sigma = item["noise_sigma"]
        is_proxy = item["is_proxy"]
        wb_gains = item["wb_gains"]
        veil_oriented = item["veil_oriented"]
        t_oriented = item["t_oriented"]
        veil_scale = item["veil_scale"]
        bh_key = item["bh_key"]
        clarity_key = item["clarity_key"]
        clarity_grid_fn = item["clarity_grid_fn"]
        cache_checkpoints = item["cache_checkpoints"]
        cached_in_src = item["cached_in_src"]
        cached_veil_src = item["cached_veil_src"]
        cached_tmap_src = item["cached_tmap_src"]
        cached_bh_delta = item["cached_bh_delta"]
        cached_luts = item["cached_luts"]
        cached_clarity_arr = item["cached_clarity_arr"]

        veil_buf = self._dummy_f32
        tmap_buf = self._dummy_f32
        vw = vh = 1
        if need_dehaze_upload and veil_oriented is not None and t_oriented is not None:
            vh, vw = int(veil_oriented.shape[0]), int(veil_oriented.shape[1])
            veil_buf, _ = self._get_or_upload_f32_locked(
                self._dehaze_bufs,
                item["orient_key"],
                cached_veil_src if cached_veil_src is not None else veil_oriented,
                already_contiguous=cached_veil_src is not None,
                temp_bufs=temp_bufs,
            )
            tmap_buf, _ = self._get_or_upload_f32_locked(
                self._dehaze_bufs,
                item["t_key"],
                cached_tmap_src if cached_tmap_src is not None else t_oriented,
                already_contiguous=cached_tmap_src is not None,
                temp_bufs=temp_bufs,
            )

        bh_buf = self._dummy_f32
        bh_w = bh_h = 1
        if need_optics and bh_key is not None:
            existing_bh = self._bh_bufs.get(bh_key)
            if existing_bh is not None:
                meta_bh = self._bh_shapes.get(bh_key)
                if meta_bh is not None:
                    bh_buf = existing_bh
                    bh_h, bh_w = meta_bh
                elif cached_bh_delta is not None and getattr(cached_bh_delta, "size", 0) > 0:
                    bh_buf = existing_bh
                    bh_h, bh_w = int(cached_bh_delta.shape[0]), int(cached_bh_delta.shape[1])
                    self._bh_shapes[bh_key] = (bh_h, bh_w)
            elif cached_bh_delta is not None and getattr(cached_bh_delta, "size", 0) > 0:
                bh_h, bh_w = int(cached_bh_delta.shape[0]), int(cached_bh_delta.shape[1])
                if cache_checkpoints:
                    bh_buf, bh_cached = self._get_or_upload_f32_locked(
                        self._bh_bufs,
                        bh_key,
                        cached_bh_delta,
                        already_contiguous=True,
                        shapes=self._bh_shapes,
                        temp_bufs=temp_bufs,
                    )
                    if bh_cached:
                        self._bh_shapes[bh_key] = (bh_h, bh_w)
                else:
                    bh_buf = dev.create_buffer_with_data(
                        data=cached_bh_delta,
                        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                    )
                    temp_bufs.append(bh_buf)

        lut1d_buf, lut3d_buf = self._get_lut_pair_locked(
            spec, edits, mod_w, key=item["lut_key"], luts=cached_luts
        )
        out_rgba_buf = tile_slot.get_scratch(dev, wgpu, "out_rgba", out_rgba_bytes)

        created_lin_core: Any = None
        created_post_opt: Any = None

        fb_params = compute_film_base_gpu_params(
            spec, edits, film_base_w=mod_w, noise_sigma=noise_sigma
        )
        if need_tone and cached_in_src is not None:
            in_rgb_buf = tile_slot.get_scratch(dev, wgpu, "in_rgb", int(cached_in_src.nbytes))
            q.write_buffer(in_rgb_buf, 0, cached_in_src)

            eff_hi = fb_params["eff_hi"]
            eff_sh = fb_params["eff_sh"]
            eff_wh = fb_params["eff_wh"]
            sh_upper = fb_params["sh_upper"]
            flags = 0
            if abs(eff_hi) > 1e-3:
                flags |= 1
            if abs(eff_sh) > 1e-3:
                flags |= 2
            if abs(eff_wh) > 1e-3:
                flags |= 4
            d_val = float(edits.dehaze) / 100.0
            d_coeff = 0.0
            if has_dehaze and (
                d_val <= 0.0 or (veil_oriented is not None and t_oriented is not None)
            ):
                flags |= 8
                d_coeff = min(0.82, 0.72 * d_val) if d_val > 0.0 else (-d_val * 0.16)

            out_tone_w, out_tone_h = (sw, sh) if has_sharp else (tw, th)
            trim_x, trim_y = (0, 0) if has_sharp else (cx0, cy0)
            q.write_buffer(
                tile_slot.uniforms["tone"],
                0,
                _TONE_STRUCT.pack(
                    float(wb_gains[0]), float(wb_gains[1]), float(wb_gains[2]), float(veil_scale),
                    eff_hi / 100.0 * 1.40, eff_sh / 100.0 * 1.25, eff_wh / 100.0 * 0.95, sh_upper,
                    d_val, d_coeff, float(flags), 0.0,
                    out_tone_w, out_tone_h, sw, sh,
                    trim_x, trim_y, sx0, sy0,
                    full_w, full_h, vw, vh,
                ),
            )
            if has_sharp:
                tone_out_buf = tile_slot.get_scratch(dev, wgpu, "tone_halo", halo_bytes)
            else:
                lin_core_buf = dev.create_buffer(
                    size=core_bytes,
                    usage=(
                        wgpu.BufferUsage.STORAGE
                        | wgpu.BufferUsage.COPY_DST
                        | wgpu.BufferUsage.COPY_SRC
                    ),
                )
                created_lin_core = lin_core_buf
                batch_lin_core[item["lin_core_key"]] = lin_core_buf
                tone_out_buf = lin_core_buf

            gx, gy = _dispatch_dims(out_tone_w, out_tone_h)
            pass_enc.set_pipeline(self._pipelines["tone_dehaze_pass"])
            pass_enc.set_bind_group(
                0,
                self._bg(
                    "tone_dehaze_pass",
                    [tile_slot.uniforms["tone"], in_rgb_buf, veil_buf, tmap_buf, tone_out_buf],
                ),
            )
            pass_enc.dispatch_workgroups(gx, gy, 1)

        if need_tone and has_sharp:
            thr = fb_params["thr"]
            damp_f = fb_params["damp_f"]
            acuity_scale = fb_params["acuity_scale"]
            out_blend = fb_params["out_blend"]
            sp = _SHARP_STRUCT.pack(
                thr, damp_f, acuity_scale, out_blend, sw, sh, tw, th, cx0, cy0, 0, 0
            )
            for nm in ("sharp_i", "sharp_m", "sharp_r", "sharp_u", "sharp_s", "sharp_f"):
                q.write_buffer(tile_slot.uniforms[nm], 0, sp)
            lin_core_buf = dev.create_buffer(
                size=core_bytes,
                usage=(
                    wgpu.BufferUsage.STORAGE
                    | wgpu.BufferUsage.COPY_DST
                    | wgpu.BufferUsage.COPY_SRC
                ),
            )
            created_lin_core = lin_core_buf
            batch_lin_core[item["lin_core_key"]] = lin_core_buf

            f32_bytes = sw * sh * 4
            b_y = tile_slot.get_scratch(dev, wgpu, "sh_y", f32_bytes)
            b_guide = tile_slot.get_scratch(dev, wgpu, "sh_guide", f32_bytes)
            b_tmp = tile_slot.get_scratch(dev, wgpu, "sh_tmp", f32_bytes)
            b_b1 = tile_slot.get_scratch(dev, wgpu, "sh_b1", f32_bytes)
            b_b2 = tile_slot.get_scratch(dev, wgpu, "sh_b2", f32_bytes)
            b_mask = tile_slot.get_scratch(dev, wgpu, "sh_mask", f32_bytes)
            b_mask2 = tile_slot.get_scratch(dev, wgpu, "sh_mask2", f32_bytes)
            b_est = tile_slot.get_scratch(dev, wgpu, "sh_est", f32_bytes)
            b_rel = tile_slot.get_scratch(dev, wgpu, "sh_rel", f32_bytes)
            b_estg = tile_slot.get_scratch(dev, wgpu, "sh_estg", f32_bytes)
            b_estgb = tile_slot.get_scratch(dev, wgpu, "sh_estgb", f32_bytes)

            sgx, sgy = _dispatch_dims(sw, sh)
            shx, shy = _dispatch_dims_h(sw, sh)
            pass_enc.set_pipeline(self._pipelines["sharp_init_pass"])
            pass_enc.set_bind_group(
                0,
                self._bg(
                    "sharp_init_pass",
                    [tile_slot.uniforms["sharp_i"], tone_out_buf, b_y, b_guide, b_est],
                ),
            )
            pass_enc.dispatch_workgroups(sgx, sgy, 1)

            r1, w1 = _pack_gaussian_weights(1.0 if is_proxy else 1.4)
            r2, w2 = _pack_gaussian_weights(2.5 if is_proxy else 3.6)
            rm, wm = _pack_gaussian_weights(0.9)
            rp, wp = _pack_fixed_gaussian_weights(5, 0.60 if is_proxy else 0.85)
            re, we = _pack_gaussian_weights(1.05 if is_proxy else 1.45)

            self._encode_sep_blur_locked(tile_slot, pass_enc, "blur_b1", b_guide, b_tmp, b_b1, sw, sh, r1, w1)
            self._encode_sep_blur_locked(tile_slot, pass_enc, "blur_b2", b_guide, b_tmp, b_b2, sw, sh, r2, w2)

            pass_enc.set_pipeline(self._pipelines["sharp_mask_pass"])
            pass_enc.set_bind_group(
                0,
                self._bg("sharp_mask_pass", [tile_slot.uniforms["sharp_m"], b_b1, b_b2, b_mask]),
            )
            pass_enc.dispatch_workgroups(sgx, sgy, 1)
            self._encode_sep_blur_locked(tile_slot, pass_enc, "blur_mask", b_mask, b_tmp, b_mask2, sw, sh, rm, wm)

            q.write_buffer(tile_slot.uniforms["blur_psf"], 0, _BLUR_STRUCT.pack(sw, sh, rp, 0, *wp))
            if tile_slot.rl_bgs is None or tile_slot.rl_bgs[0] != (sw, sh):
                tile_slot.rl_bgs = (
                    (sw, sh),
                    {
                        "psf_h": self._bg("sep_blur_h_pass", [tile_slot.uniforms["blur_psf"], b_est, b_tmp]),
                        "v_ratio": self._bg("rl_v_ratio_pass", [tile_slot.uniforms["blur_psf"], b_tmp, b_y, b_rel, tile_slot.uniforms["sharp_r"]]),
                        "rel_h": self._bg("sep_blur_h_pass", [tile_slot.uniforms["blur_psf"], b_rel, b_tmp]),
                        "v_update": self._bg("rl_v_update_pass", [tile_slot.uniforms["blur_psf"], b_tmp, b_mask2, b_est]),
                    },
                )
            rbg = tile_slot.rl_bgs[1]
            for _ in range(4):
                pass_enc.set_pipeline(self._pipelines["sep_blur_h_pass"])
                pass_enc.set_bind_group(0, rbg["psf_h"])
                pass_enc.dispatch_workgroups(shx, shy, 1)
                pass_enc.set_pipeline(self._pipelines["rl_v_ratio_pass"])
                pass_enc.set_bind_group(0, rbg["v_ratio"])
                pass_enc.dispatch_workgroups(sgx, sgy, 1)
                pass_enc.set_pipeline(self._pipelines["sep_blur_h_pass"])
                pass_enc.set_bind_group(0, rbg["rel_h"])
                pass_enc.dispatch_workgroups(shx, shy, 1)
                pass_enc.set_pipeline(self._pipelines["rl_v_update_pass"])
                pass_enc.set_bind_group(0, rbg["v_update"])
                pass_enc.dispatch_workgroups(sgx, sgy, 1)

            pass_enc.set_pipeline(self._pipelines["sharp_est_sqrt_pass"])
            pass_enc.set_bind_group(
                0,
                self._bg("sharp_est_sqrt_pass", [tile_slot.uniforms["sharp_s"], b_est, b_estg]),
            )
            pass_enc.dispatch_workgroups(sgx, sgy, 1)
            self._encode_sep_blur_locked(tile_slot, pass_enc, "blur_estg", b_estg, b_tmp, b_estgb, sw, sh, re, we)

            cgx, cgy = _dispatch_dims(tw, th)
            pass_enc.set_pipeline(self._pipelines["sharp_finish_pass"])
            pass_enc.set_bind_group(
                0,
                self._bg(
                    "sharp_finish_pass",
                    [tile_slot.uniforms["sharp_f"], tone_out_buf, b_y, b_mask2, b_estg, b_estgb, lin_core_buf],
                ),
            )
            pass_enc.dispatch_workgroups(cgx, cgy, 1)

        cgx, cgy = _dispatch_dims(tw, th)
        if need_optics:
            q.write_buffer(
                tile_slot.uniforms["opt"],
                0,
                _OPTICS_STRUCT.pack(tw, th, x0, y0, full_w, full_h, bh_w, bh_h),
            )
            post_opt_buf = dev.create_buffer(
                size=core_bytes,
                usage=(
                    wgpu.BufferUsage.STORAGE
                    | wgpu.BufferUsage.COPY_DST
                    | wgpu.BufferUsage.COPY_SRC
                ),
            )
            created_post_opt = post_opt_buf
            batch_post_opt[item["post_optics_key"]] = post_opt_buf
            pass_enc.set_pipeline(self._pipelines["optics_apply_pass"])
            pass_enc.set_bind_group(
                0,
                self._bg("optics_apply_pass", [tile_slot.uniforms["opt"], lin_core_buf, bh_buf, post_opt_buf]),
            )
            pass_enc.dispatch_workgroups(cgx, cgy, 1)

        has_mix = 1 if (spec.channel_mix_matrix is not None and edits.stock_strength > 1e-4) else 0
        if has_mix:
            w_m = min(float(edits.stock_strength), 1.0)
            target = np.array(spec.channel_mix_matrix, dtype=np.float32)
            mat = np.eye(3, dtype=np.float32) * np.float32(1.0 - w_m) + target * np.float32(w_m)
            mr, mg, mb = mat[0], mat[1], mat[2]
        else:
            mr = (1.0, 0.0, 0.0)
            mg = (0.0, 1.0, 0.0)
            mb = (0.0, 0.0, 1.0)
        clarity_buf = self._dummy_clarity_buf
        clarity_amt = 0.0
        clarity_cw = clarity_ch = 1
        if abs(eff_clar) > 1e-3 and clarity_key is not None and callable(clarity_grid_fn):
            existing_clar = self._clarity_bufs.get(clarity_key)
            if existing_clar is not None:
                clarity_buf = existing_clar
                if cached_clarity_arr is not None:
                    clarity_ch, clarity_cw = (
                        int(cached_clarity_arr.shape[0]),
                        int(cached_clarity_arr.shape[1]),
                    )
                    clarity_amt = eff_clar / 100.0 * 0.55
                else:
                    meta = self._clarity_shapes.get(clarity_key)
                    if meta is not None:
                        clarity_ch, clarity_cw = meta
                        clarity_amt = eff_clar / 100.0 * 0.55
            elif cached_clarity_arr is not None:
                clarity_ch, clarity_cw = (
                    int(cached_clarity_arr.shape[0]),
                    int(cached_clarity_arr.shape[1]),
                )
                if cache_checkpoints:
                    clarity_buf, clarity_cached = self._get_or_upload_f32_locked(
                        self._clarity_bufs,
                        clarity_key,
                        cached_clarity_arr,
                        already_contiguous=True,
                        shapes=self._clarity_shapes,
                        temp_bufs=temp_bufs,
                    )
                    if clarity_cached:
                        self._clarity_shapes[clarity_key] = (clarity_ch, clarity_cw)
                else:
                    clarity_buf = dev.create_buffer_with_data(
                        data=cached_clarity_arr,
                        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                    )
                    temp_bufs.append(clarity_buf)
                clarity_amt = eff_clar / 100.0 * 0.55
        is_phys = getattr(spec, "engine", "legacy") == "physics"
        lut3d_size = 33 if is_phys else 17
        direct_rec_flag = 1.0 if is_phys else 0.0
        q.write_buffer(
            tile_slot.uniforms["film"],
            0,
            _FILM_STRUCT.pack(
                float(mr[0]), float(mr[1]), float(mr[2]), 0.0,
                float(mg[0]), float(mg[1]), float(mg[2]), 0.0,
                float(mb[0]), float(mb[1]), float(mb[2]), 0.0,
                tw, th, has_mix, lut3d_size,
                float(clarity_amt), float(mod_w), 1.0 if edits.clarity >= 0.0 else 0.0, direct_rec_flag,
                int(x0), int(y0), int(full_w), int(full_h),
                int(clarity_cw), int(clarity_ch), 0, 0,
                float(fb_params["clarity_shadow_edge0"]), float(fb_params["clarity_shadow_edge1"]), 0.0, 0.0,
            ),
        )
        film_in_buf = post_opt_buf if has_bh else lin_core_buf
        pass_enc.set_pipeline(self._pipelines["film_lut_pack_pass"])
        pass_enc.set_bind_group(
            0,
            self._bg(
                "film_lut_pack_pass",
                [tile_slot.uniforms["film"], film_in_buf, lut1d_buf, lut3d_buf, out_rgba_buf, clarity_buf],
            ),
        )
        pass_enc.dispatch_workgroups(cgx, cgy, 1)
        return out_rgba_buf, created_lin_core, created_post_opt

    def _render_tiles_batch_internal(
        self,
        requests: Sequence[dict[str, Any]],
        *,
        default_cache_checkpoints: bool = True,
    ) -> tuple[list[Any | None], list[BaseException | None]]:
        n = len(requests)
        if n == 0:
            return [], []
        if n == 1:
            return self._fallback_batch_per_tile(requests, default_cache_checkpoints)

        results: list[Any | None] = [None] * n
        errors: list[BaseException | None] = [None] * n
        staging_budget, scratch_budget = _default_batch_budgets()

        items: list[dict[str, Any]] = []
        total_staging_est = 0
        total_scratch_est = 0
        for idx, req in enumerate(requests):
            item = self._prepare_batch_item(idx, req, default_cache_checkpoints)
            if item is None:
                continue
            item["staging_offset"] = total_staging_est
            total_staging_est += _align_up(item["out_rgba_bytes"])
            total_scratch_est += item["est_scratch"]
            items.append(item)

        if not items:
            return results, errors
        if (
            len(items) > _BATCH_MAX_TILES
            or total_staging_est > staging_budget
            or total_scratch_est > scratch_budget
        ):
            return self._fallback_batch_per_tile(requests, default_cache_checkpoints)

        exceeded_limit = False
        with self._lock:
            if not self._ensure_device_locked():
                return results, errors
            dev_limits = getattr(self._device, "limits", None)
            if isinstance(dev_limits, dict):
                max_buf = int(dev_limits.get("max-buffer-size", 0) or 0)
                if max_buf > 0 and total_staging_est > max_buf:
                    exceeded_limit = True
            slot_pool = self._free_slots
            my_gen = self._gen
        if exceeded_limit:
            return self._fallback_batch_per_tile(requests, default_cache_checkpoints)

        slot: _TileSlot | None = None
        while slot is None:
            try:
                slot = slot_pool.get(timeout=0.25)
            except queue.Empty:
                with self._lock:
                    if self._gen != my_gen or not self._ensure_device_locked():
                        return results, errors

        staging_buf: Any = None
        wgpu: Any = None
        inflight_photos_added: list[str] = []
        inflight_count_added = False
        in_map_sync = False
        needs_unmap = False
        submitted = False
        fallback_needed = False
        any_consumed = False
        temp_bufs: list[Any] = []
        pending_bufs: list[Any] = []
        ready_layout: list[tuple[dict[str, Any], int, int]] = []
        total_staging_bytes = 0

        try:
            for _attempt in range(_MAX_PREP_ATTEMPTS):
                cpu_work: list[tuple[dict[str, Any], bool, bool, bool, bool, bool, bool, bool]] = []
                with self._lock:
                    if self._gen != my_gen or not self._ensure_device_locked():
                        return results, errors
                    dev = self._device
                    wgpu = self._wgpu
                    q = dev.queue

                    active_items = [it for it in items if not it["disabled"]]
                    if not active_items:
                        return results, errors

                    for it in active_items:
                        post_opt_buf = self._post_optics.get(it["post_optics_key"]) if it["has_bh"] else None
                        lin_core_buf = self._lin_core.get(it["lin_core_key"]) if post_opt_buf is None else None
                        need_tone = post_opt_buf is None and lin_core_buf is None
                        need_optics = it["has_bh"] and post_opt_buf is None

                        need_dn_s_cpu = False
                        if need_tone and it["dn_s"] is None:
                            if it["dn_s_fn"] is None or it["dn_s_fetched"]:
                                it["disabled"] = True
                                continue
                            need_dn_s_cpu = True

                        need_dehaze_upload = (
                            need_tone
                            and it["has_dehaze"]
                            and it["edits"].dehaze > 0.0
                            and it["veil_oriented"] is not None
                            and it["t_oriented"] is not None
                        )
                        need_in_src = need_tone and it["dn_s"] is not None and it["cached_in_src"] is None
                        need_veil_src = (
                            need_dehaze_upload
                            and self._dehaze_bufs.get(it["orient_key"]) is None
                            and it["cached_veil_src"] is None
                        )
                        need_tmap_src = (
                            need_dehaze_upload
                            and self._dehaze_bufs.get(it["t_key"]) is None
                            and it["cached_tmap_src"] is None
                        )
                        need_bh_cpu = (
                            need_optics
                            and it["bh_key"] is not None
                            and self._bh_bufs.get(it["bh_key"]) is None
                            and not it["bh_computed"]
                        )
                        need_lut_cpu = self._lut_pairs.get(it["lut_key"]) is None and it["cached_luts"] is None
                        need_clarity_cpu = (
                            abs(it["eff_clar"]) > 1e-3
                            and it["clarity_key"] is not None
                            and callable(it["clarity_grid_fn"])
                            and self._clarity_bufs.get(it["clarity_key"]) is None
                            and not it["clarity_computed"]
                        )
                        if (
                            need_dn_s_cpu
                            or need_in_src
                            or need_veil_src
                            or need_tmap_src
                            or need_bh_cpu
                            or need_lut_cpu
                            or need_clarity_cpu
                        ):
                            cpu_work.append(
                                (
                                    it,
                                    need_dn_s_cpu,
                                    need_in_src,
                                    need_veil_src,
                                    need_tmap_src,
                                    need_bh_cpu,
                                    need_lut_cpu,
                                    need_clarity_cpu,
                                )
                            )

                    if not cpu_work:
                        active_items = [it for it in items if not it["disabled"]]
                        if not active_items:
                            return results, errors

                        self._inflight_count += 1
                        inflight_count_added = True

                        total_staging_bytes = 0
                        for it in active_items:
                            off = total_staging_bytes
                            sz = it["out_rgba_bytes"]
                            ready_layout.append((it, off, sz))
                            total_staging_bytes += _align_up(sz)

                        staging_buf = slot.get_staging_read(dev, wgpu, total_staging_bytes)
                        enc = dev.create_command_encoder(label=f"tile_batch_{len(ready_layout)}")
                        p = enc.begin_compute_pass(label="island_c_batch")

                        batch_lin_core: dict[tuple[Any, ...], Any] = {}
                        batch_post_opt: dict[tuple[Any, ...], Any] = {}
                        copies: list[tuple[Any, int, int]] = []
                        checkpoints_to_store: list[tuple[dict[str, Any], Any | None, Any | None]] = []

                        for bi, (it, off, sz) in enumerate(ready_layout):
                            tile_slot = slot if bi == 0 else slot.get_batch_slot(dev, wgpu, bi - 1)
                            post_opt_buf = (
                                batch_post_opt.get(it["post_optics_key"])
                                or self._post_optics.get(it["post_optics_key"])
                                if it["has_bh"]
                                else None
                            )
                            lin_core_buf = (
                                batch_lin_core.get(it["lin_core_key"])
                                or self._lin_core.get(it["lin_core_key"])
                                if post_opt_buf is None
                                else None
                            )
                            need_tone = post_opt_buf is None and lin_core_buf is None
                            need_optics = it["has_bh"] and post_opt_buf is None
                            need_dehaze_upload = (
                                need_tone
                                and it["has_dehaze"]
                                and it["edits"].dehaze > 0.0
                                and it["veil_oriented"] is not None
                                and it["t_oriented"] is not None
                            )
                            out_rgba_buf, created_lc, created_po = self._encode_tile_passes_locked(
                                dev,
                                wgpu,
                                q,
                                tile_slot,
                                p,
                                it,
                                post_opt_buf=post_opt_buf,
                                lin_core_buf=lin_core_buf,
                                need_tone=need_tone,
                                need_optics=need_optics,
                                need_dehaze_upload=need_dehaze_upload,
                                temp_bufs=temp_bufs,
                                batch_lin_core=batch_lin_core,
                                batch_post_opt=batch_post_opt,
                            )
                            if created_lc is not None:
                                pending_bufs.append(created_lc)
                            if created_po is not None:
                                pending_bufs.append(created_po)
                            if created_lc is not None or created_po is not None:
                                checkpoints_to_store.append((it, created_lc, created_po))
                            copies.append((out_rgba_buf, off, sz))

                        p.end()
                        for out_rgba_buf, off, sz in copies:
                            enc.copy_buffer_to_buffer(out_rgba_buf, 0, staging_buf, off, sz)
                        q.submit([enc.finish()])
                        submitted = True

                        pending_bufs.clear()
                        for it, created_lc, created_po in checkpoints_to_store:
                            if created_lc is not None:
                                if not it["cache_checkpoints"] or not self._put_lru_locked(
                                    self._lin_core, it["lin_core_key"], created_lc, it["core_bytes"]
                                ):
                                    temp_bufs.append(created_lc)
                            if created_po is not None:
                                if not it["cache_checkpoints"] or not self._put_lru_locked(
                                    self._post_optics, it["post_optics_key"], created_po, it["core_bytes"]
                                ):
                                    temp_bufs.append(created_po)
                        for it, _, _ in ready_layout:
                            pid = it["photo_id"]
                            self._inflight_photos[pid] = self._inflight_photos.get(pid, 0) + 1
                            inflight_photos_added.append(pid)
                        break

                # Compute all missing CPU inputs for the batch outside self._lock.
                for (
                    it,
                    need_dn_s_cpu,
                    need_in_src,
                    need_veil_src,
                    need_tmap_src,
                    need_bh_cpu,
                    need_lut_cpu,
                    need_clarity_cpu,
                ) in cpu_work:
                    try:
                        if need_dn_s_cpu and callable(it["dn_s_fn"]):
                            it["dn_s"] = it["dn_s_fn"]()
                            it["dn_s_fetched"] = True
                            if it["dn_s"] is not None and it["cached_in_src"] is None:
                                it["cached_in_src"] = np.ascontiguousarray(it["dn_s"], dtype=np.float32)
                            if it["dn_s"] is None:
                                it["disabled"] = True
                                continue
                        if need_in_src and it["dn_s"] is not None:
                            it["cached_in_src"] = np.ascontiguousarray(it["dn_s"], dtype=np.float32)
                        if need_veil_src and it["veil_oriented"] is not None:
                            it["cached_veil_src"] = np.ascontiguousarray(it["veil_oriented"], dtype=np.float32)
                        if need_tmap_src and it["t_oriented"] is not None:
                            it["cached_tmap_src"] = np.ascontiguousarray(it["t_oriented"], dtype=np.float32)
                        if need_bh_cpu:
                            bh_raw = it["bh_delta_fn"]()
                            if bh_raw is not None and getattr(bh_raw, "size", 0) > 0:
                                it["cached_bh_delta"] = np.ascontiguousarray(bh_raw, dtype=np.float32)
                            it["bh_computed"] = True
                        if need_lut_cpu:
                            it["cached_luts"] = get_float_luts(
                                it["spec"], it["edits"], it["mod_w"], wgpu_backend=self
                            )
                        if need_clarity_cpu and callable(it["clarity_grid_fn"]):
                            c_grid = it["clarity_grid_fn"]()
                            c_arr = c_grid[0] if isinstance(c_grid, tuple) else c_grid
                            if c_arr is not None and getattr(c_arr, "size", 0) > 0:
                                it["cached_clarity_arr"] = np.ascontiguousarray(c_arr, dtype=np.float32)
                            it["clarity_computed"] = True
                    except BaseException as exc:
                        errors[it["idx"]] = exc
                        it["disabled"] = True

            if not submitted:
                return results, errors

            in_map_sync = True
            staging_buf.map_sync(wgpu.MapMode.READ, 0, total_staging_bytes)
            in_map_sync = False
            needs_unmap = True
            try:
                for it, off, sz in ready_layout:
                    orig_idx = it["idx"]
                    consume_fn = it["consume_fn"]
                    try:
                        if consume_fn is not None:
                            mv = staging_buf.read_mapped(off, sz, copy=False)
                            bgra_view = np.frombuffer(mv, dtype=np.uint8).reshape(it["th"], it["tw"], 4)
                            any_consumed = True
                            results[orig_idx] = consume_fn(bgra_view)
                        else:
                            mv = staging_buf.read_mapped(off, sz, copy=True)
                            results[orig_idx] = np.frombuffer(mv, dtype=np.uint8).reshape(it["th"], it["tw"], 4)
                    except BaseException as exc:
                        errors[orig_idx] = exc
            finally:
                staging_buf.unmap()
                needs_unmap = False

            with self._lock:
                self._consecutive_errors = 0
                self._retry_after_mono = 0.0
            return results, errors
        except CancelledError:
            raise
        except Exception as exc:
            if any_consumed:
                log.warning(
                    "Batched wgpu tile render failed after consume_fn ran; skipping per-tile fallback: %s",
                    exc,
                )
            else:
                log.warning("Batched wgpu tile render failed, falling back per-tile: %s", exc)
            with self._lock:
                if (in_map_sync or needs_unmap) and slot is not None and slot.staging_read is not None:
                    _safe_destroy(slot.staging_read[0])
                    slot.staging_read = None
                    needs_unmap = False
            fallback_needed = not any_consumed
        finally:
            for buf in temp_bufs:
                _safe_destroy(buf)
            for buf in pending_bufs:
                _safe_destroy(buf)
            with self._lock:
                if needs_unmap and slot is not None and slot.staging_read is not None:
                    _safe_destroy(slot.staging_read[0])
                    slot.staging_read = None
                for pid in inflight_photos_added:
                    rem = self._inflight_photos.get(pid, 1) - 1
                    if rem <= 0:
                        self._inflight_photos.pop(pid, None)
                        self._drain_deferred_photo_destroy_locked(pid)
                    else:
                        self._inflight_photos[pid] = rem
                if inflight_count_added:
                    self._inflight_count = max(0, self._inflight_count - 1)
                if self._inflight_count == 0:
                    self._drain_deferred_destroy_locked()
                    if self._deferred_release:
                        self._release_locked()
                same_gen = self._gen == my_gen
            if slot is not None and same_gen:
                slot_pool.put(slot)

        if fallback_needed:
            return self._fallback_batch_per_tile(requests, default_cache_checkpoints)
        return results, errors

    def render_tile_u8(
        self,
        *,
        cache_checkpoints: bool = True,
        dn_s_fn: Callable[[], np.ndarray | None] | None = None,
        **kwargs: Any,
    ) -> np.ndarray | None:
        """Execute fused Island C on wgpu; returns C-contiguous RGB uint8 (th, tw, 3) or None."""
        bgra = self._render_tile_impl(
            consume_fn=None,
            cache_checkpoints=cache_checkpoints,
            dn_s_fn=dn_s_fn,
            **kwargs,
        )
        if bgra is None:
            return None
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)

    def _render_tile_impl(
        self,
        *,
        consume_fn: Any = None,
        photo_id: str,
        dn_s: np.ndarray | None,
        lin_core_key: tuple[Any, ...],
        post_optics_key: tuple[Any, ...],
        spec: FilmStockSpec,
        edits: EditParams,
        mod_w: float,
        noise_sigma: float,
        is_proxy: bool,
        wb_gains: np.ndarray,
        veil_oriented: np.ndarray | None,
        t_oriented: np.ndarray | None,
        veil_scale: float,
        bh_key: tuple[Any, ...] | None,
        bh_delta_fn: Any,
        full_w: int,
        full_h: int,
        sx0: int,
        sy0: int,
        sx1: int,
        sy1: int,
        x0: int,
        y0: int,
        cx0: int,
        cy0: int,
        tw: int,
        th: int,
        src_fp_token: str,
        flip_h: bool,
        norm_rot90: int,
        clarity_key: tuple[Any, ...] | None = None,
        clarity_grid_fn: Any = None,
        cache_checkpoints: bool = True,
        dn_s_fn: Callable[[], np.ndarray | None] | None = None,
    ) -> Any:
        if tw <= 0 or th <= 0:
            return None
        has_bh = bloom_halation_active(edits)
        has_sharp = (float(edits.sharpening) / 100.0) > 1e-3
        has_dehaze = abs(edits.dehaze) > 1e-3
        eff_clar = effective_clarity(edits, spec)
        sw, sh = sx1 - sx0, sy1 - sy0
        lut_key = _make_lut_cache_key(spec, edits, mod_w)
        orient_key = (photo_id, src_fp_token, bool(flip_h), int(norm_rot90), "veil")
        t_key = (photo_id, src_fp_token, bool(flip_h), int(norm_rot90), "tmap")

        with self._lock:
            if not self._ensure_device_locked():
                return None
            slot_pool = self._free_slots
            my_gen = self._gen

        # Acquire a dedicated execution slot so queue.submit() and map_sync() pipeline across threads.
        slot: _TileSlot | None = None
        while slot is None:
            try:
                slot = slot_pool.get(timeout=0.25)
            except queue.Empty:
                with self._lock:
                    if self._gen != my_gen or not self._ensure_device_locked():
                        return None

        staging_buf: Any = None
        wgpu: Any = None
        out_rgba_bytes = tw * th * 4
        inflight_added = False
        inflight_count_added = False
        in_consume = False
        in_cpu_cb = False
        in_map_sync = False
        needs_unmap = False
        temp_bufs: list[Any] = []
        pending_lin_core: Any = None
        pending_post_opt: Any = None

        # CPU-computed inputs prepared strictly outside self._lock.
        cached_in_src: np.ndarray | None = None
        dn_s_fetched = False
        cached_veil_src: np.ndarray | None = None
        cached_tmap_src: np.ndarray | None = None
        cached_bh_delta: np.ndarray | None = None
        bh_computed = False
        cached_luts: tuple[np.ndarray, np.ndarray] | None = None
        cached_clarity_arr: np.ndarray | None = None
        clarity_computed = False

        try:
            # Stage 1: pre-check under lock, compute CPU misses outside lock, then submit under short lock.
            for _attempt in range(_MAX_PREP_ATTEMPTS):
                need_dn_s_cpu = False
                need_in_src = False
                need_veil_src = False
                need_tmap_src = False
                need_bh_cpu = False
                need_lut_cpu = False
                need_clarity_cpu = False

                with self._lock:
                    if self._gen != my_gen or not self._ensure_device_locked():
                        return None
                    dev = self._device
                    wgpu = self._wgpu
                    q = dev.queue

                    post_opt_buf = self._post_optics.get(post_optics_key) if has_bh else None
                    lin_core_buf = self._lin_core.get(lin_core_key) if post_opt_buf is None else None
                    need_tone = post_opt_buf is None and lin_core_buf is None
                    need_optics = has_bh and post_opt_buf is None

                    if need_tone and dn_s is None:
                        if dn_s_fn is None or dn_s_fetched:
                            return None
                        need_dn_s_cpu = True

                    need_dehaze_upload = (
                        need_tone
                        and has_dehaze
                        and edits.dehaze > 0.0
                        and veil_oriented is not None
                        and t_oriented is not None
                    )
                    need_in_src = need_tone and dn_s is not None and cached_in_src is None
                    need_veil_src = (
                        need_dehaze_upload
                        and self._dehaze_bufs.get(orient_key) is None
                        and cached_veil_src is None
                    )
                    need_tmap_src = (
                        need_dehaze_upload
                        and self._dehaze_bufs.get(t_key) is None
                        and cached_tmap_src is None
                    )
                    need_bh_cpu = (
                        need_optics
                        and bh_key is not None
                        and self._bh_bufs.get(bh_key) is None
                        and not bh_computed
                    )
                    need_lut_cpu = self._lut_pairs.get(lut_key) is None and cached_luts is None
                    need_clarity_cpu = (
                        abs(eff_clar) > 1e-3
                        and clarity_key is not None
                        and callable(clarity_grid_fn)
                        and self._clarity_bufs.get(clarity_key) is None
                        and not clarity_computed
                    )

                    if not (
                        need_dn_s_cpu
                        or need_in_src
                        or need_veil_src
                        or need_tmap_src
                        or need_bh_cpu
                        or need_lut_cpu
                        or need_clarity_cpu
                    ):
                        # Protect buffers from sibling LRU/LUT eviction throughout upload, submit, and map_sync.
                        self._inflight_count += 1
                        inflight_count_added = True
                        core_bytes = tw * th * 16
                        halo_bytes = sw * sh * 16

                        veil_buf = self._dummy_f32
                        tmap_buf = self._dummy_f32
                        vw = vh = 1
                        if need_dehaze_upload and veil_oriented is not None and t_oriented is not None:
                            vh, vw = int(veil_oriented.shape[0]), int(veil_oriented.shape[1])
                            veil_buf, _ = self._get_or_upload_f32_locked(
                                self._dehaze_bufs,
                                orient_key,
                                cached_veil_src if cached_veil_src is not None else veil_oriented,
                                already_contiguous=cached_veil_src is not None,
                                temp_bufs=temp_bufs,
                            )
                            tmap_buf, _ = self._get_or_upload_f32_locked(
                                self._dehaze_bufs,
                                t_key,
                                cached_tmap_src if cached_tmap_src is not None else t_oriented,
                                already_contiguous=cached_tmap_src is not None,
                                temp_bufs=temp_bufs,
                            )

                        bh_buf = self._dummy_f32
                        bh_w = bh_h = 1
                        if need_optics and bh_key is not None:
                            existing_bh = self._bh_bufs.get(bh_key)
                            if existing_bh is not None:
                                meta_bh = self._bh_shapes.get(bh_key)
                                if meta_bh is not None:
                                    bh_buf = existing_bh
                                    bh_h, bh_w = meta_bh
                                elif cached_bh_delta is not None and getattr(cached_bh_delta, "size", 0) > 0:
                                    bh_buf = existing_bh
                                    bh_h, bh_w = int(cached_bh_delta.shape[0]), int(cached_bh_delta.shape[1])
                                    self._bh_shapes[bh_key] = (bh_h, bh_w)
                            elif cached_bh_delta is not None and getattr(cached_bh_delta, "size", 0) > 0:
                                bh_h, bh_w = int(cached_bh_delta.shape[0]), int(cached_bh_delta.shape[1])
                                if cache_checkpoints:
                                    bh_buf, bh_cached = self._get_or_upload_f32_locked(
                                        self._bh_bufs,
                                        bh_key,
                                        cached_bh_delta,
                                        already_contiguous=True,
                                        shapes=self._bh_shapes,
                                        temp_bufs=temp_bufs,
                                    )
                                    if bh_cached:
                                        self._bh_shapes[bh_key] = (bh_h, bh_w)
                                else:
                                    bh_buf = dev.create_buffer_with_data(
                                        data=cached_bh_delta,
                                        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                                    )
                                    temp_bufs.append(bh_buf)

                        lut1d_buf, lut3d_buf = self._get_lut_pair_locked(
                            spec, edits, mod_w, key=lut_key, luts=cached_luts
                        )
                        out_rgba_buf = slot.get_scratch(dev, wgpu, "out_rgba", out_rgba_bytes)
                        staging_buf = slot.get_staging_read(dev, wgpu, out_rgba_bytes)

                        fb_params = compute_film_base_gpu_params(
                            spec, edits, film_base_w=mod_w, noise_sigma=noise_sigma
                        )
                        if need_tone and cached_in_src is not None:
                            in_rgb_buf = slot.get_scratch(dev, wgpu, "in_rgb", int(cached_in_src.nbytes))
                            q.write_buffer(in_rgb_buf, 0, cached_in_src)

                            eff_hi = fb_params["eff_hi"]
                            eff_sh = fb_params["eff_sh"]
                            eff_wh = fb_params["eff_wh"]
                            sh_upper = fb_params["sh_upper"]
                            flags = 0
                            if abs(eff_hi) > 1e-3:
                                flags |= 1
                            if abs(eff_sh) > 1e-3:
                                flags |= 2
                            if abs(eff_wh) > 1e-3:
                                flags |= 4
                            d_val = float(edits.dehaze) / 100.0
                            d_coeff = 0.0
                            if has_dehaze and (
                                d_val <= 0.0
                                or (veil_oriented is not None and t_oriented is not None)
                            ):
                                flags |= 8
                                d_coeff = min(0.82, 0.72 * d_val) if d_val > 0.0 else (-d_val * 0.16)

                            out_tone_w, out_tone_h = (sw, sh) if has_sharp else (tw, th)
                            trim_x, trim_y = (0, 0) if has_sharp else (cx0, cy0)
                            q.write_buffer(
                                slot.uniforms["tone"],
                                0,
                                _TONE_STRUCT.pack(
                                    float(wb_gains[0]), float(wb_gains[1]), float(wb_gains[2]), float(veil_scale),
                                    eff_hi / 100.0 * 1.40, eff_sh / 100.0 * 1.25, eff_wh / 100.0 * 0.95, sh_upper,
                                    d_val, d_coeff, float(flags), 0.0,
                                    out_tone_w, out_tone_h, sw, sh,
                                    trim_x, trim_y, sx0, sy0,
                                    full_w, full_h, vw, vh,
                                ),
                            )
                            if has_sharp:
                                tone_out_buf = slot.get_scratch(dev, wgpu, "tone_halo", halo_bytes)
                            else:
                                lin_core_buf = dev.create_buffer(
                                    size=core_bytes,
                                    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC,
                                )
                                pending_lin_core = lin_core_buf
                                tone_out_buf = lin_core_buf

                        if need_tone and has_sharp:
                            thr = fb_params["thr"]
                            damp_f = fb_params["damp_f"]
                            acuity_scale = fb_params["acuity_scale"]
                            out_blend = fb_params["out_blend"]
                            sp = _SHARP_STRUCT.pack(thr, damp_f, acuity_scale, out_blend, sw, sh, tw, th, cx0, cy0, 0, 0)
                            for nm in ("sharp_i", "sharp_m", "sharp_r", "sharp_u", "sharp_s", "sharp_f"):
                                q.write_buffer(slot.uniforms[nm], 0, sp)
                            lin_core_buf = dev.create_buffer(
                                size=core_bytes,
                                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC,
                            )
                            pending_lin_core = lin_core_buf

                        if need_optics:
                            q.write_buffer(
                                slot.uniforms["opt"],
                                0,
                                _OPTICS_STRUCT.pack(tw, th, x0, y0, full_w, full_h, bh_w, bh_h),
                            )
                            post_opt_buf = dev.create_buffer(
                                size=core_bytes,
                                usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC,
                            )
                            pending_post_opt = post_opt_buf

                        has_mix = 1 if (spec.channel_mix_matrix is not None and edits.stock_strength > 1e-4) else 0
                        if has_mix:
                            w_m = min(float(edits.stock_strength), 1.0)
                            target = np.array(spec.channel_mix_matrix, dtype=np.float32)
                            mat = np.eye(3, dtype=np.float32) * np.float32(1.0 - w_m) + target * np.float32(w_m)
                            mr, mg, mb = mat[0], mat[1], mat[2]
                        else:
                            mr = (1.0, 0.0, 0.0)
                            mg = (0.0, 1.0, 0.0)
                            mb = (0.0, 0.0, 1.0)
                        clarity_buf = self._dummy_clarity_buf
                        clarity_amt = 0.0
                        clarity_cw = clarity_ch = 1
                        if abs(eff_clar) > 1e-3 and clarity_key is not None and callable(clarity_grid_fn):
                            existing_clar = self._clarity_bufs.get(clarity_key)
                            if existing_clar is not None:
                                clarity_buf = existing_clar
                                if cached_clarity_arr is not None:
                                    clarity_ch, clarity_cw = (
                                        int(cached_clarity_arr.shape[0]),
                                        int(cached_clarity_arr.shape[1]),
                                    )
                                    clarity_amt = eff_clar / 100.0 * 0.55
                                else:
                                    meta = self._clarity_shapes.get(clarity_key)
                                    if meta is not None:
                                        clarity_ch, clarity_cw = meta
                                        clarity_amt = eff_clar / 100.0 * 0.55
                            elif cached_clarity_arr is not None:
                                clarity_ch, clarity_cw = (
                                    int(cached_clarity_arr.shape[0]),
                                    int(cached_clarity_arr.shape[1]),
                                )
                                if cache_checkpoints:
                                    clarity_buf, clarity_cached = self._get_or_upload_f32_locked(
                                        self._clarity_bufs,
                                        clarity_key,
                                        cached_clarity_arr,
                                        already_contiguous=True,
                                        shapes=self._clarity_shapes,
                                        temp_bufs=temp_bufs,
                                    )
                                    if clarity_cached:
                                        self._clarity_shapes[clarity_key] = (clarity_ch, clarity_cw)
                                else:
                                    clarity_buf = dev.create_buffer_with_data(
                                        data=cached_clarity_arr,
                                        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
                                    )
                                    temp_bufs.append(clarity_buf)
                                clarity_amt = eff_clar / 100.0 * 0.55
                        is_phys = getattr(spec, "engine", "legacy") == "physics"
                        lut3d_size = 33 if is_phys else 17
                        direct_rec_flag = 1.0 if is_phys else 0.0
                        q.write_buffer(
                            slot.uniforms["film"],
                            0,
                            _FILM_STRUCT.pack(
                                float(mr[0]), float(mr[1]), float(mr[2]), 0.0,
                                float(mg[0]), float(mg[1]), float(mg[2]), 0.0,
                                float(mb[0]), float(mb[1]), float(mb[2]), 0.0,
                                tw, th, has_mix, lut3d_size,
                                float(clarity_amt), float(mod_w), 1.0 if edits.clarity >= 0.0 else 0.0, direct_rec_flag,
                                int(x0), int(y0), int(full_w), int(full_h),
                                int(clarity_cw), int(clarity_ch), 0, 0,
                                float(fb_params["clarity_shadow_edge0"]), float(fb_params["clarity_shadow_edge1"]), 0.0, 0.0,
                            ),
                        )

                        enc = dev.create_command_encoder(label="tile_island_c")
                        p = enc.begin_compute_pass(label="island_c")

                        if need_tone:
                            gx, gy = _dispatch_dims(out_tone_w, out_tone_h)
                            p.set_pipeline(self._pipelines["tone_dehaze_pass"])
                            p.set_bind_group(
                                0,
                                self._bg(
                                    "tone_dehaze_pass",
                                    [slot.uniforms["tone"], in_rgb_buf, veil_buf, tmap_buf, tone_out_buf],
                                ),
                            )
                            p.dispatch_workgroups(gx, gy, 1)

                        if need_tone and has_sharp:
                            f32_bytes = sw * sh * 4
                            b_y = slot.get_scratch(dev, wgpu, "sh_y", f32_bytes)
                            b_guide = slot.get_scratch(dev, wgpu, "sh_guide", f32_bytes)
                            b_tmp = slot.get_scratch(dev, wgpu, "sh_tmp", f32_bytes)
                            b_b1 = slot.get_scratch(dev, wgpu, "sh_b1", f32_bytes)
                            b_b2 = slot.get_scratch(dev, wgpu, "sh_b2", f32_bytes)
                            b_mask = slot.get_scratch(dev, wgpu, "sh_mask", f32_bytes)
                            b_mask2 = slot.get_scratch(dev, wgpu, "sh_mask2", f32_bytes)
                            b_est = slot.get_scratch(dev, wgpu, "sh_est", f32_bytes)
                            b_rel = slot.get_scratch(dev, wgpu, "sh_rel", f32_bytes)
                            b_estg = slot.get_scratch(dev, wgpu, "sh_estg", f32_bytes)
                            b_estgb = slot.get_scratch(dev, wgpu, "sh_estgb", f32_bytes)

                            sgx, sgy = _dispatch_dims(sw, sh)
                            shx, shy = _dispatch_dims_h(sw, sh)
                            p.set_pipeline(self._pipelines["sharp_init_pass"])
                            p.set_bind_group(
                                0,
                                self._bg("sharp_init_pass", [slot.uniforms["sharp_i"], tone_out_buf, b_y, b_guide, b_est]),
                            )
                            p.dispatch_workgroups(sgx, sgy, 1)

                            r1, w1 = _pack_gaussian_weights(1.0 if is_proxy else 1.4)
                            r2, w2 = _pack_gaussian_weights(2.5 if is_proxy else 3.6)
                            rm, wm = _pack_gaussian_weights(0.9)
                            rp, wp = _pack_fixed_gaussian_weights(5, 0.60 if is_proxy else 0.85)
                            re, we = _pack_gaussian_weights(1.05 if is_proxy else 1.45)

                            self._encode_sep_blur_locked(slot, p, "blur_b1", b_guide, b_tmp, b_b1, sw, sh, r1, w1)
                            self._encode_sep_blur_locked(slot, p, "blur_b2", b_guide, b_tmp, b_b2, sw, sh, r2, w2)

                            p.set_pipeline(self._pipelines["sharp_mask_pass"])
                            p.set_bind_group(0, self._bg("sharp_mask_pass", [slot.uniforms["sharp_m"], b_b1, b_b2, b_mask]))
                            p.dispatch_workgroups(sgx, sgy, 1)
                            self._encode_sep_blur_locked(slot, p, "blur_mask", b_mask, b_tmp, b_mask2, sw, sh, rm, wm)

                            q.write_buffer(slot.uniforms["blur_psf"], 0, _BLUR_STRUCT.pack(sw, sh, rp, 0, *wp))
                            if slot.rl_bgs is None or slot.rl_bgs[0] != (sw, sh):
                                slot.rl_bgs = (
                                    (sw, sh),
                                    {
                                        "psf_h": self._bg("sep_blur_h_pass", [slot.uniforms["blur_psf"], b_est, b_tmp]),
                                        "v_ratio": self._bg("rl_v_ratio_pass", [slot.uniforms["blur_psf"], b_tmp, b_y, b_rel, slot.uniforms["sharp_r"]]),
                                        "rel_h": self._bg("sep_blur_h_pass", [slot.uniforms["blur_psf"], b_rel, b_tmp]),
                                        "v_update": self._bg("rl_v_update_pass", [slot.uniforms["blur_psf"], b_tmp, b_mask2, b_est]),
                                    },
                                )
                            rbg = slot.rl_bgs[1]

                            for _ in range(4):
                                p.set_pipeline(self._pipelines["sep_blur_h_pass"])
                                p.set_bind_group(0, rbg["psf_h"])
                                p.dispatch_workgroups(shx, shy, 1)
                                p.set_pipeline(self._pipelines["rl_v_ratio_pass"])
                                p.set_bind_group(0, rbg["v_ratio"])
                                p.dispatch_workgroups(sgx, sgy, 1)
                                p.set_pipeline(self._pipelines["sep_blur_h_pass"])
                                p.set_bind_group(0, rbg["rel_h"])
                                p.dispatch_workgroups(shx, shy, 1)
                                p.set_pipeline(self._pipelines["rl_v_update_pass"])
                                p.set_bind_group(0, rbg["v_update"])
                                p.dispatch_workgroups(sgx, sgy, 1)

                            p.set_pipeline(self._pipelines["sharp_est_sqrt_pass"])
                            p.set_bind_group(0, self._bg("sharp_est_sqrt_pass", [slot.uniforms["sharp_s"], b_est, b_estg]))
                            p.dispatch_workgroups(sgx, sgy, 1)
                            self._encode_sep_blur_locked(slot, p, "blur_estg", b_estg, b_tmp, b_estgb, sw, sh, re, we)

                            cgx, cgy = _dispatch_dims(tw, th)
                            p.set_pipeline(self._pipelines["sharp_finish_pass"])
                            p.set_bind_group(
                                0,
                                self._bg("sharp_finish_pass", [slot.uniforms["sharp_f"], tone_out_buf, b_y, b_mask2, b_estg, b_estgb, lin_core_buf]),
                            )
                            p.dispatch_workgroups(cgx, cgy, 1)

                        cgx, cgy = _dispatch_dims(tw, th)
                        if need_optics:
                            p.set_pipeline(self._pipelines["optics_apply_pass"])
                            p.set_bind_group(0, self._bg("optics_apply_pass", [slot.uniforms["opt"], lin_core_buf, bh_buf, post_opt_buf]))
                            p.dispatch_workgroups(cgx, cgy, 1)

                        film_in_buf = post_opt_buf if has_bh else lin_core_buf
                        p.set_pipeline(self._pipelines["film_lut_pack_pass"])
                        p.set_bind_group(
                            0,
                            self._bg(
                                "film_lut_pack_pass",
                                [slot.uniforms["film"], film_in_buf, lut1d_buf, lut3d_buf, out_rgba_buf, clarity_buf],
                            ),
                        )
                        p.dispatch_workgroups(cgx, cgy, 1)
                        p.end()

                        enc.copy_buffer_to_buffer(out_rgba_buf, 0, staging_buf, 0, out_rgba_bytes)
                        q.submit([enc.finish()])

                        if need_tone and lin_core_buf is not None:
                            if not cache_checkpoints or not self._put_lru_locked(
                                self._lin_core, lin_core_key, lin_core_buf, core_bytes
                            ):
                                temp_bufs.append(lin_core_buf)
                            pending_lin_core = None
                        if need_optics and post_opt_buf is not None:
                            if not cache_checkpoints or not self._put_lru_locked(
                                self._post_optics, post_optics_key, post_opt_buf, core_bytes
                            ):
                                temp_bufs.append(post_opt_buf)
                            pending_post_opt = None
                        self._inflight_photos[photo_id] = self._inflight_photos.get(photo_id, 0) + 1
                        inflight_added = True
                        break

                # Compute missing CPU arrays strictly outside self._lock.
                if need_dn_s_cpu and callable(dn_s_fn):
                    in_cpu_cb = True
                    dn_s = dn_s_fn()
                    in_cpu_cb = False
                    dn_s_fetched = True
                    if dn_s is not None and cached_in_src is None:
                        cached_in_src = np.ascontiguousarray(dn_s, dtype=np.float32)
                    if dn_s is None:
                        continue
                if need_in_src and dn_s is not None:
                    cached_in_src = np.ascontiguousarray(dn_s, dtype=np.float32)
                if need_veil_src and veil_oriented is not None:
                    cached_veil_src = np.ascontiguousarray(veil_oriented, dtype=np.float32)
                if need_tmap_src and t_oriented is not None:
                    cached_tmap_src = np.ascontiguousarray(t_oriented, dtype=np.float32)
                if need_bh_cpu:
                    bh_raw = bh_delta_fn()
                    if bh_raw is not None and getattr(bh_raw, "size", 0) > 0:
                        cached_bh_delta = np.ascontiguousarray(bh_raw, dtype=np.float32)
                    bh_computed = True
                if need_lut_cpu:
                    cached_luts = get_float_luts(spec, edits, mod_w, wgpu_backend=self)
                if need_clarity_cpu and callable(clarity_grid_fn):
                    c_grid = clarity_grid_fn()
                    c_arr = c_grid[0] if isinstance(c_grid, tuple) else c_grid
                    if c_arr is not None and getattr(c_arr, "size", 0) > 0:
                        cached_clarity_arr = np.ascontiguousarray(c_arr, dtype=np.float32)
                    clarity_computed = True

            if not inflight_added:
                return None

            # Stage 2: wait for THIS slot's fence OUTSIDE self._lock so Metal pipelines N tiles!
            in_map_sync = True
            staging_buf.map_sync(wgpu.MapMode.READ, 0, out_rgba_bytes)
            in_map_sync = False
            needs_unmap = True
            try:
                if consume_fn is not None:
                    mv = staging_buf.read_mapped(0, out_rgba_bytes, copy=False)
                    bgra_view = np.frombuffer(mv, dtype=np.uint8).reshape(th, tw, 4)
                    in_consume = True
                    out = consume_fn(bgra_view)
                    in_consume = False
                else:
                    mv = staging_buf.read_mapped(0, out_rgba_bytes, copy=True)
                    out = np.frombuffer(mv, dtype=np.uint8).reshape(th, tw, 4)
            finally:
                staging_buf.unmap()
                needs_unmap = False
            with self._lock:
                self._consecutive_errors = 0
                self._retry_after_mono = 0.0
            return out
        except CancelledError:
            raise
        except Exception as exc:
            if in_consume or in_cpu_cb:
                raise
            with self._lock:
                if (in_map_sync or needs_unmap) and slot is not None and slot.staging_read is not None:
                    _safe_destroy(slot.staging_read[0])
                    slot.staging_read = None
                    needs_unmap = False
                self._record_transient_error_locked("runtime error during tile render", exc)
            return None
        finally:
            for buf in temp_bufs:
                _safe_destroy(buf)
            _safe_destroy(pending_lin_core)
            _safe_destroy(pending_post_opt)
            with self._lock:
                if needs_unmap and slot is not None and slot.staging_read is not None:
                    _safe_destroy(slot.staging_read[0])
                    slot.staging_read = None
                if inflight_added:
                    rem = self._inflight_photos.get(photo_id, 1) - 1
                    if rem <= 0:
                        self._inflight_photos.pop(photo_id, None)
                        self._drain_deferred_photo_destroy_locked(photo_id)
                    else:
                        self._inflight_photos[photo_id] = rem
                if inflight_count_added:
                    self._inflight_count = max(0, self._inflight_count - 1)
                if self._inflight_count == 0:
                    self._drain_deferred_destroy_locked()
                    if self._deferred_release:
                        self._release_locked()
                same_gen = self._gen == my_gen
            if slot is not None and same_gen:
                slot_pool.put(slot)

    def pin_photo(self, photo_id: str) -> None:
        """Protect photo_id's cached GPU buffers from trim_other_photos() until unpinned."""
        with self._lock:
            self._pinned_photos[photo_id] = self._pinned_photos.get(photo_id, 0) + 1

    def unpin_photo(self, photo_id: str) -> None:
        """Release a pin previously acquired via pin_photo()."""
        with self._lock:
            rem = self._pinned_photos.get(photo_id, 0) - 1
            if rem <= 0:
                self._pinned_photos.pop(photo_id, None)
            else:
                self._pinned_photos[photo_id] = rem

    def invalidate_photo(self, photo_id: str) -> None:
        with self._lock:
            photo_inflight = self._inflight_photos.get(photo_id, 0) > 0
            if photo_inflight:
                bucket = self._deferred_photo_destroy.setdefault(photo_id, [])

                def _on_evict(buf: Any) -> None:
                    if buf is not None:
                        bucket.append(buf)
            else:
                _on_evict = self._destroy_or_defer_locked
            self._lin_core.invalidate_photo(photo_id, on_evict=_on_evict)
            self._post_optics.invalidate_photo(photo_id, on_evict=_on_evict)
            self._bh_bufs.invalidate_photo(photo_id, on_evict=_on_evict)
            self._dehaze_bufs.invalidate_photo(photo_id, on_evict=_on_evict)
            self._clarity_bufs.invalidate_photo(photo_id, on_evict=_on_evict)
            for k in [k for k in self._bh_shapes if k and k[0] == photo_id]:
                self._bh_shapes.pop(k, None)
            for k in [k for k in self._clarity_shapes if k and k[0] == photo_id]:
                self._clarity_shapes.pop(k, None)
            if photo_inflight and not bucket:
                self._deferred_photo_destroy.pop(photo_id, None)

    def trim_other_photos(self, keep_photo_ids: set[str] | frozenset[str]) -> int:
        """Evict cached GPU buffers for photos not in keep_photo_ids (skipping in-flight/pinned photos)."""
        keep = keep_photo_ids if isinstance(keep_photo_ids, (set, frozenset)) else frozenset(keep_photo_ids)
        with self._lock:
            protected = frozenset(self._inflight_photos.keys()) | frozenset(self._pinned_photos.keys())
            removed = 0
            removed += self._lin_core.trim_other_photos(
                keep, protected_photo_ids=protected, on_evict=self._destroy_or_defer_locked
            )
            removed += self._post_optics.trim_other_photos(
                keep, protected_photo_ids=protected, on_evict=self._destroy_or_defer_locked
            )
            removed += self._bh_bufs.trim_other_photos(
                keep, protected_photo_ids=protected, on_evict=self._destroy_or_defer_locked
            )
            removed += self._dehaze_bufs.trim_other_photos(
                keep, protected_photo_ids=protected, on_evict=self._destroy_or_defer_locked
            )
            removed += self._clarity_bufs.trim_other_photos(
                keep, protected_photo_ids=protected, on_evict=self._destroy_or_defer_locked
            )
            for k in [
                k
                for k in self._bh_shapes
                if k and k[0] not in keep and k[0] not in protected
            ]:
                self._bh_shapes.pop(k, None)
            for k in [
                k
                for k in self._clarity_shapes
                if k and k[0] not in keep and k[0] not in protected
            ]:
                self._clarity_shapes.pop(k, None)
            is_idle = self._inflight_count == 0
            if is_idle:
                for slot in self._all_slots:
                    removed += slot.trim_batch_slots()
        if is_idle:
            try:
                from bromidelab.adapters.gpu_bloom import trim_gpu_bloom_pool

                removed += trim_gpu_bloom_pool(self)
            except Exception:
                pass
            try:
                from bromidelab.adapters.gpu_stage8 import trim_gpu_stage8_pool

                removed += trim_gpu_stage8_pool(self)
            except Exception:
                pass
            try:
                from bromidelab.adapters.gpu_downsample import trim_gpu_downsample_pool

                removed += trim_gpu_downsample_pool(self)
            except Exception:
                pass
            try:
                from bromidelab.adapters.gpu_raster import trim_gpu_raster_pool

                removed += trim_gpu_raster_pool(self)
            except Exception:
                pass
            try:
                from bromidelab.adapters.gpu_clarity import trim_gpu_clarity_pool

                removed += trim_gpu_clarity_pool(self)
            except Exception:
                pass
        return removed

    def _release_locked(self) -> None:
        self._gen += 1
        self._warmed = False
        if self._inflight_count > 0:
            self._deferred_release = True
            return
        self._deferred_release = False
        try:
            from bromidelab.adapters.gpu_demosaic import release_gpu_demosaic

            release_gpu_demosaic(self, _locked=True)
        except Exception:
            pass
        try:
            from bromidelab.adapters.gpu_wavelets import release_gpu_wavelets

            release_gpu_wavelets(self, _locked=True)
        except Exception:
            pass
        try:
            from bromidelab.adapters.gpu_bloom import release_gpu_bloom

            release_gpu_bloom(self, _locked=True)
        except Exception:
            pass
        try:
            from bromidelab.adapters.gpu_stage8 import release_gpu_stage8

            release_gpu_stage8(self, _locked=True)
        except Exception:
            pass
        try:
            from bromidelab.adapters.gpu_downsample import release_gpu_downsample

            release_gpu_downsample(self, _locked=True)
        except Exception:
            pass
        try:
            from bromidelab.adapters.gpu_raster import release_gpu_raster

            release_gpu_raster(self, _locked=True)
        except Exception:
            pass
        try:
            from bromidelab.adapters.gpu_clarity import release_gpu_clarity

            release_gpu_clarity(self, _locked=True)
        except Exception:
            pass
        self._drain_deferred_destroy_locked()
        for bufs in self._deferred_photo_destroy.values():
            for buf in bufs:
                _safe_destroy(buf)
        self._deferred_photo_destroy.clear()
        self._lin_core.clear()
        self._post_optics.clear()
        self._bh_bufs.clear()
        self._dehaze_bufs.clear()
        self._clarity_bufs.clear()
        self._bh_shapes.clear()
        self._clarity_shapes.clear()
        while self._lut_pairs:
            _, (b1, b3) = self._lut_pairs.popitem(last=False)
            _safe_destroy(b1)
            _safe_destroy(b3)
        for slot in self._all_slots:
            slot.destroy()
        self._all_slots.clear()
        while not self._free_slots.empty():
            try:
                self._free_slots.get_nowait()
            except queue.Empty:
                break
        _safe_destroy(self._dummy_f32)
        self._dummy_f32 = None
        _safe_destroy(self._dummy_clarity_buf)
        self._dummy_clarity_buf = None
        self._pipelines.clear()
        self._bgls.clear()
        self._device = None
        self._wgpu = None
        self._consecutive_errors = 0
        self._retry_after_mono = 0.0

    def release_device(self) -> None:
        with self._lock:
            self._release_locked()
