"""Headless cross-platform WebGPU (wgpu-native) compute backend for fused tile Island C.

Uses storage buffers with explicit bilinear/trilinear interpolation so no optional
GPU features (e.g. float32-filterable) are needed across Metal, Vulkan, and DX12.
Pipelined with pooled execution slots so queue.submit() and map_sync() overlap across
worker threads while JPEG encoding runs outside all GPU locks.
"""

from __future__ import annotations

from collections import OrderedDict
import logging
import math
from pathlib import Path
import queue
import struct
import threading
from typing import Any

import cv2
import numpy as np

from bromidelab.models import EditParams, FilmStockSpec
from bromidelab.pipeline.fast_lut import _make_cache_key as _make_lut_cache_key
from bromidelab.pipeline.fast_lut import get_float_luts
from bromidelab.pipeline.kernels import effective_clarity

log = logging.getLogger("bromidelab.wgpu")

_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "tile_film_island.wgsl"
_WG_SIZE = 16
_MAX_BLUR_RADIUS = 15
_DEFAULT_SLOT_COUNT = 2

_TONE_STRUCT = struct.Struct("<12f12I")
_BLUR_STRUCT = struct.Struct("<4I16f")
_SHARP_STRUCT = struct.Struct("<4f8I")
_OPTICS_STRUCT = struct.Struct("<8I")
_FILM_STRUCT = struct.Struct("<12f4I4f8I")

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

    def put(self, key: tuple[Any, ...], buf: Any, nbytes: int) -> None:
        old = self._items.pop(key, None)
        if old is not None:
            self.used_bytes -= old[1]
            _safe_destroy(old[0])
        if nbytes > self.max_bytes:
            _safe_destroy(buf)
            return
        self._items[key] = (buf, int(nbytes))
        self._items.move_to_end(key)
        self.used_bytes += int(nbytes)
        while self.used_bytes > self.max_bytes and self._items:
            _, (ev_buf, ev_sz) = self._items.popitem(last=False)
            self.used_bytes -= ev_sz
            _safe_destroy(ev_buf)

    def invalidate_photo(self, photo_id: str) -> None:
        for k in [k for k in self._items if k and k[0] == photo_id]:
            buf, sz = self._items.pop(k)
            self.used_bytes -= sz
            _safe_destroy(buf)

    def clear(self) -> None:
        while self._items:
            _, (buf, _) = self._items.popitem(last=False)
            _safe_destroy(buf)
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


class WgpuRenderBackend:
    """Headless wgpu-native renderer fusing Island C (Tone/Dehaze/Sharpen/Optics/LUT/Pack)."""

    name = "wgpu"
    is_gpu = True

    def __init__(
        self,
        *,
        max_vram_bytes: int = 512_000_000,
        slot_count: int = _DEFAULT_SLOT_COUNT,
    ) -> None:
        self._lock = threading.Lock()
        self._max_vram_bytes = max(64_000_000, int(max_vram_bytes))
        self._slot_count = max(1, int(slot_count))
        self._disabled_reason: str | None = None
        self._wgpu: Any = None
        self._device: Any = None
        self._adapter_name: str = ""
        self._pipelines: dict[str, Any] = {}
        self._bgls: dict[str, Any] = {}
        self._warmed = False
        self._gen = 0

        half_vram = max(32_000_000, self._max_vram_bytes // 2)
        self._lin_core = _GpuBufferLRU(half_vram)
        self._post_optics = _GpuBufferLRU(half_vram)
        self._bh_bufs = _GpuBufferLRU(64_000_000)
        self._dehaze_bufs = _GpuBufferLRU(32_000_000)
        self._clarity_bufs = _GpuBufferLRU(16_000_000)
        self._lut_pairs: OrderedDict[tuple[Any, ...], tuple[Any, Any]] = OrderedDict()

        self._dummy_f32: Any = None
        self._dummy_clarity_buf: Any = None
        self._all_slots: list[_TileSlot] = []
        self._free_slots: queue.Queue[_TileSlot] = queue.Queue()

    @property
    def adapter_name(self) -> str:
        return self._adapter_name

    def is_available(self) -> bool:
        with self._lock:
            if self._disabled_reason is not None:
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
            if self._device is None or self._disabled_reason is not None:
                return False
            if has_bh and self._post_optics.get(post_optics_key) is not None:
                return True
            return self._lin_core.get(lin_core_key) is not None

    def _trip_breaker_locked(self, reason: str, exc: Exception | None = None) -> None:
        if self._disabled_reason is None:
            self._disabled_reason = reason
            log.warning("Disabling wgpu backend (falling back to CPU): %s (%s)", reason, exc)
        self._release_locked()

    def _ensure_device_locked(self) -> bool:
        if self._device is not None:
            return True
        if self._disabled_reason is not None:
            return False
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
            dev_label = str(info.get("device") or "unknown")
            backend_label = str(info.get("backend_type") or "wgpu")
            self._adapter_name = f"{dev_label} ({backend_label})"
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
            self._warmed = True
        try:
            from bromidelab.models import get_stock_spec

            spec = get_stock_spec("neutral")
            edits = EditParams(
                stock_id="neutral", sharpening=25.0, bloom=10.0, dehaze=10.0
            )
            dummy = np.zeros((76, 76, 3), dtype=np.float32)
            bh_d = np.zeros((16, 16, 3), dtype=np.float32)
            veil = np.zeros((16, 16), dtype=np.float32)
            self._render_tile_impl(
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
            return True
        except Exception:
            return False

    def _get_lut_pair_locked(
        self, spec: FilmStockSpec, edits: EditParams, modern_w: float
    ) -> tuple[Any, Any]:
        key = _make_lut_cache_key(spec, edits, modern_w)
        cached = self._lut_pairs.get(key)
        if cached is not None:
            self._lut_pairs.move_to_end(key)
            return cached
        lut1d_f32, lut3d_f32 = get_float_luts(spec, edits, modern_w)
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
        self._lut_pairs[key] = (b1, b3)
        self._lut_pairs.move_to_end(key)
        while len(self._lut_pairs) > 24:
            _, (ob1, ob3) = self._lut_pairs.popitem(last=False)
            _safe_destroy(ob1)
            _safe_destroy(ob3)
        return b1, b3

    def _get_or_upload_f32_locked(
        self, lru: _GpuBufferLRU, key: tuple[Any, ...], arr: np.ndarray
    ) -> Any:
        cached = lru.get(key)
        if cached is not None:
            return cached
        src = np.ascontiguousarray(arr, dtype=np.float32)
        buf = self._device.create_buffer_with_data(
            data=src,
            usage=self._wgpu.BufferUsage.STORAGE | self._wgpu.BufferUsage.COPY_DST,
        )
        lru.put(key, buf, int(src.nbytes))
        return buf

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
        **kwargs: Any,
    ) -> Any:
        """Execute fused Island C outputting BGRA8; calls consume_fn(bgra_view) if given."""
        return self._render_tile_impl(consume_fn=consume_fn, **kwargs)

    def render_tile_u8(self, **kwargs: Any) -> np.ndarray | None:
        """Execute fused Island C on wgpu; returns C-contiguous RGB uint8 (th, tw, 3) or None."""
        bgra = self._render_tile_impl(consume_fn=None, **kwargs)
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
    ) -> Any:
        if tw <= 0 or th <= 0:
            return None
        has_bh = edits.bloom > 1e-3 or edits.halation > 1e-3
        has_sharp = (float(edits.sharpening) / 100.0) > 1e-3
        sw, sh = sx1 - sx0, sy1 - sy0

        with self._lock:
            if not self._ensure_device_locked():
                return None
            slot_pool = self._free_slots
            my_gen = self._gen

        # Acquire a dedicated execution slot so queue.submit() and map_sync() pipeline across threads.
        slot = slot_pool.get()
        staging_buf: Any = None
        wgpu: Any = None
        out_rgba_bytes = tw * th * 4

        try:
            # Stage 1: short lock for cache lookups, uniform writes, CommandEncoder, and queue.submit().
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
                    return None

                core_bytes = tw * th * 16
                halo_bytes = sw * sh * 16

                veil_buf = self._dummy_f32
                tmap_buf = self._dummy_f32
                vw = vh = 1
                has_dehaze = abs(edits.dehaze) > 1e-3
                if (
                    need_tone
                    and has_dehaze
                    and edits.dehaze > 0.0
                    and veil_oriented is not None
                    and t_oriented is not None
                ):
                    orient_key = (photo_id, src_fp_token, bool(flip_h), int(norm_rot90), "veil")
                    t_key = (photo_id, src_fp_token, bool(flip_h), int(norm_rot90), "tmap")
                    vh, vw = int(veil_oriented.shape[0]), int(veil_oriented.shape[1])
                    veil_buf = self._get_or_upload_f32_locked(self._dehaze_bufs, orient_key, veil_oriented)
                    tmap_buf = self._get_or_upload_f32_locked(self._dehaze_bufs, t_key, t_oriented)

                bh_buf = self._dummy_f32
                bh_w = bh_h = 1
                if need_optics and bh_key is not None:
                    bh_delta = bh_delta_fn()
                    bh_h, bh_w = int(bh_delta.shape[0]), int(bh_delta.shape[1])
                    bh_buf = self._get_or_upload_f32_locked(self._bh_bufs, bh_key, bh_delta)

                lut1d_buf, lut3d_buf = self._get_lut_pair_locked(spec, edits, mod_w)
                out_rgba_buf = slot.get_scratch(dev, wgpu, "out_rgba", out_rgba_bytes)
                staging_buf = slot.get_staging_read(dev, wgpu, out_rgba_bytes)

                if need_tone:
                    in_src = np.ascontiguousarray(dn_s, dtype=np.float32)
                    in_rgb_buf = slot.get_scratch(dev, wgpu, "in_rgb", int(in_src.nbytes))
                    q.write_buffer(in_rgb_buf, 0, in_src)

                    eff_hi = float(edits.highlights)
                    eff_sh = float(edits.shadows) + 32.0 * mod_w
                    eff_wh = float(edits.whites) - 14.0 * mod_w
                    sh_upper = (0.28 - 0.14 * mod_w) if abs(edits.shadows) < 1e-3 else 0.28
                    flags = 0
                    if abs(eff_hi) > 1e-3:
                        flags |= 1
                    if abs(eff_sh) > 1e-3:
                        flags |= 2
                    if abs(eff_wh) > 1e-3:
                        flags |= 4
                    d_val = float(edits.dehaze) / 100.0
                    d_coeff = 0.0
                    if has_dehaze:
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
                        tone_out_buf = lin_core_buf

                if need_tone and has_sharp:
                    base_s = float(edits.sharpening) / 100.0
                    sharp_s = min(1.0, base_s * (1.0 + 0.48 * mod_w) + 0.22 * mod_w)
                    sig_ans = float(noise_sigma)
                    if not math.isfinite(sig_ans) or sig_ans < 0.0:
                        sig_ans = 0.002
                    damp_f = max(0.008, sig_ans * 1.6)
                    noise_mult = 1.40 + 0.42 * mod_w
                    thr = max(0.0055 + 0.0018 * mod_w, sig_ans * noise_mult)
                    iso_clean = 1.0 / (1.0 + (sig_ans / 0.008) ** 2)
                    acuity_scale = sharp_s * (0.55 + 0.16 * mod_w) * (0.35 + 0.65 * iso_clean)
                    out_blend = min(1.5, sharp_s * 1.32)
                    sp = _SHARP_STRUCT.pack(thr, damp_f, acuity_scale, out_blend, sw, sh, tw, th, cx0, cy0, 0, 0)
                    for nm in ("sharp_i", "sharp_m", "sharp_r", "sharp_u", "sharp_s", "sharp_f"):
                        q.write_buffer(slot.uniforms[nm], 0, sp)
                    lin_core_buf = dev.create_buffer(
                        size=core_bytes,
                        usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.COPY_SRC,
                    )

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
                eff_clar = effective_clarity(edits)
                clarity_buf = self._dummy_clarity_buf
                clarity_amt = 0.0
                clarity_cw = clarity_ch = 1
                if abs(eff_clar) > 1e-3 and clarity_key is not None and callable(clarity_grid_fn):
                    c_grid = clarity_grid_fn()
                    c_arr = c_grid[0] if isinstance(c_grid, tuple) else c_grid
                    if c_arr is not None and getattr(c_arr, "size", 0) > 0:
                        clarity_ch, clarity_cw = int(c_arr.shape[0]), int(c_arr.shape[1])
                        clarity_buf = self._get_or_upload_f32_locked(self._clarity_bufs, clarity_key, c_arr)
                        clarity_amt = eff_clar / 100.0 * 0.55
                q.write_buffer(
                    slot.uniforms["film"],
                    0,
                    _FILM_STRUCT.pack(
                        float(mr[0]), float(mr[1]), float(mr[2]), 0.0,
                        float(mg[0]), float(mg[1]), float(mg[2]), 0.0,
                        float(mb[0]), float(mb[1]), float(mb[2]), 0.0,
                        tw, th, has_mix, 0,
                        float(clarity_amt), float(mod_w), 1.0 if edits.clarity >= 0.0 else 0.0, 0.0,
                        int(x0), int(y0), int(full_w), int(full_h),
                        int(clarity_cw), int(clarity_ch), 0, 0,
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
                    self._lin_core.put(lin_core_key, lin_core_buf, core_bytes)
                if need_optics and post_opt_buf is not None:
                    self._post_optics.put(post_optics_key, post_opt_buf, core_bytes)

            # Stage 2: wait for THIS slot's fence OUTSIDE self._lock so Metal pipelines N tiles!
            staging_buf.map_sync(wgpu.MapMode.READ, 0, out_rgba_bytes)
            try:
                if consume_fn is not None:
                    mv = staging_buf.read_mapped(0, out_rgba_bytes, copy=False)
                    bgra_view = np.frombuffer(mv, dtype=np.uint8).reshape(th, tw, 4)
                    return consume_fn(bgra_view)
                mv = staging_buf.read_mapped(0, out_rgba_bytes, copy=True)
            finally:
                staging_buf.unmap()
            return np.frombuffer(mv, dtype=np.uint8).reshape(th, tw, 4)
        except Exception as exc:
            with self._lock:
                self._trip_breaker_locked("runtime error during tile render", exc)
            return None
        finally:
            with self._lock:
                same_gen = self._gen == my_gen
            if same_gen:
                slot_pool.put(slot)

    def invalidate_photo(self, photo_id: str) -> None:
        with self._lock:
            self._lin_core.invalidate_photo(photo_id)
            self._post_optics.invalidate_photo(photo_id)
            self._bh_bufs.invalidate_photo(photo_id)
            self._dehaze_bufs.invalidate_photo(photo_id)
            self._clarity_bufs.invalidate_photo(photo_id)

    def _release_locked(self) -> None:
        self._gen += 1
        self._warmed = False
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
        self._lin_core.clear()
        self._post_optics.clear()
        self._bh_bufs.clear()
        self._dehaze_bufs.clear()
        self._clarity_bufs.clear()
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

    def release_device(self) -> None:
        with self._lock:
            self._release_locked()
