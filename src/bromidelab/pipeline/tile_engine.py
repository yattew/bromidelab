"""World-space uncropped mipmap tile renderer with byte-bounded intermediate caches."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from bromidelab.adapters.codec import CodecPort, PillowCodec
from bromidelab.adapters.compute import apply_thread_cap
from bromidelab.adapters.denoiser import DenoiserPort, make_denoiser
from bromidelab.contracts import JobSpec, oriented_dimensions
from bromidelab.hardware import get_hardware_profile
from bromidelab.models import get_stock_spec
from bromidelab.pipeline.context import (
    CancelToken,
    DecodedSource,
    FullFrameAnalysis,
    StageOutput,
)
from bromidelab.pipeline.fast_lut import fast_film_sim
from bromidelab.pipeline.kernels import (
    apply_bloom_and_halation,
    apply_color_and_grading,
    apply_display_tone_presence,
    apply_hd_tone_curve,
    apply_linear_capture_sharpen,
    apply_linear_tone_recovery_and_dehaze,
    apply_stock_channel_mix,
    compute_wb_exposure_gains,
    effective_clarity,
    modern_weight,
    rec2020_to_soft_srgb_linear,
)
from bromidelab.pipeline.runner import _orient_2d_or_3d, _sample_coarse_extent

__all__ = [
    "OIDN_TILE_HALO",
    "SHARP_HALO",
    "COARSE_BH_SCALE",
    "TileIntermediateCache",
    "compute_tile_bounds",
    "render_tile",
]

OIDN_TILE_HALO = 24
SHARP_HALO = 6
COARSE_BH_SCALE = 8

_DEFAULT_FULL_OIDN_MAX = 4

_DEFAULT_DENOISER: DenoiserPort | None = None
_DEFAULT_CODEC = PillowCodec()


def _norm_rot90(rotate_90: int | float) -> int:
    return (int(round(float(rotate_90) / 90.0)) * 90) % 360


def _get_default_denoiser() -> DenoiserPort:
    global _DEFAULT_DENOISER
    if _DEFAULT_DENOISER is None:
        _DEFAULT_DENOISER = make_denoiser("oidn_subgrid")
    return _DEFAULT_DENOISER


def _check_cancel(cancel: CancelToken | None, stage: str) -> None:
    if cancel is not None:
        cancel.raise_if_cancelled(stage)


def _emit_progress(
    on_progress: Callable[[float, str], None] | None, pct: float, stage: str
) -> None:
    if on_progress is not None:
        try:
            on_progress(float(pct), stage)
        except Exception:
            pass


def _make_readonly_f32(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if out.flags.writeable:
        out = out.view()
        out.setflags(write=False)
    return out


class TileIntermediateCache:
    """Thread-safe byte-bounded LRU caches for tile OIDN, wavelet DN, coarse BH, and mip downsamples."""

    def __init__(
        self,
        *,
        oidn_max_bytes: int | None = None,
        dn_max_bytes: int | None = None,
        bh_max_entries: int | None = None,
        clarity_max_entries: int | None = None,
        level2_max_entries: int | None = None,
        full_oidn_max_entries: int = _DEFAULT_FULL_OIDN_MAX,
        full_oidn_max_bytes: int | None = None,
    ) -> None:
        hw = (
            get_hardware_profile()
            if (
                oidn_max_bytes is None
                or dn_max_bytes is None
                or bh_max_entries is None
                or clarity_max_entries is None
                or level2_max_entries is None
                or full_oidn_max_bytes is None
            )
            else None
        )
        self._lock = threading.Lock()
        self._oidn_max_bytes = int(
            hw.oidn_tile_max_bytes if oidn_max_bytes is None else oidn_max_bytes
        )
        self._dn_max_bytes = int(
            hw.dn_tile_max_bytes if dn_max_bytes is None else dn_max_bytes
        )
        self._bh_max_entries = int(
            hw.bh_max_entries if bh_max_entries is None else bh_max_entries
        )
        self._clarity_max_entries = int(
            hw.clarity_max_entries if clarity_max_entries is None else clarity_max_entries
        )
        self._level2_max_entries = int(
            hw.level2_max_entries if level2_max_entries is None else level2_max_entries
        )
        self._full_oidn_max_entries = max(0, int(full_oidn_max_entries))
        self._full_oidn_max_bytes = max(
            0,
            int(
                hw.full_oidn_max_bytes
                if full_oidn_max_bytes is None
                else full_oidn_max_bytes
            ),
        )

        self._oidn: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._oidn_bytes = 0

        self._dn: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._dn_bytes = 0

        self._bh: OrderedDict[tuple[Any, ...], tuple[np.ndarray, int]] = OrderedDict()
        self._clarity: OrderedDict[tuple[Any, ...], tuple[np.ndarray, int, int]] = OrderedDict()
        self._inflight_bh: dict[tuple[Any, ...], threading.Event] = {}
        self._inflight_clarity: dict[tuple[Any, ...], threading.Event] = {}
        self._level2: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._full_oidn: OrderedDict[tuple[str, str, int], np.ndarray] = OrderedDict()
        self._full_oidn_bytes = 0

    def _get_bytes_lru(
        self,
        store: OrderedDict[tuple[Any, ...], np.ndarray],
        key: tuple[Any, ...],
        expected_shape: tuple[int, ...] | None = None,
    ) -> np.ndarray | None:
        with self._lock:
            val = store.get(key)
            if val is None:
                return None
            if expected_shape is not None and val.shape != expected_shape:
                return None
            store.move_to_end(key)
            return val

    def _put_bytes_lru(
        self,
        store: OrderedDict[tuple[Any, ...], np.ndarray],
        used_attr: str,
        max_bytes: int,
        key: tuple[Any, ...],
        arr: np.ndarray,
    ) -> np.ndarray:
        ro = _make_readonly_f32(arr)
        nbytes = int(ro.nbytes)
        if nbytes > max_bytes:
            return ro
        with self._lock:
            used = int(getattr(self, used_attr))
            old = store.pop(key, None)
            if old is not None:
                used -= int(old.nbytes)
            store[key] = ro
            store.move_to_end(key)
            used += nbytes
            while used > max_bytes and store:
                _, evicted = store.popitem(last=False)
                used -= int(evicted.nbytes)
            setattr(self, used_attr, used)
        return ro

    def get_oidn(
        self, key: tuple[Any, ...], *, expected_shape: tuple[int, ...] | None = None
    ) -> np.ndarray | None:
        return self._get_bytes_lru(self._oidn, key, expected_shape=expected_shape)

    def put_oidn(self, key: tuple[Any, ...], arr: np.ndarray) -> np.ndarray:
        return self._put_bytes_lru(
            self._oidn, "_oidn_bytes", self._oidn_max_bytes, key, arr
        )

    def get_dn(
        self, key: tuple[Any, ...], *, expected_shape: tuple[int, ...] | None = None
    ) -> np.ndarray | None:
        return self._get_bytes_lru(self._dn, key, expected_shape=expected_shape)

    def put_dn(self, key: tuple[Any, ...], arr: np.ndarray) -> np.ndarray:
        return self._put_bytes_lru(self._dn, "_dn_bytes", self._dn_max_bytes, key, arr)

    def _get_or_compute_entry(
        self,
        store: OrderedDict[tuple[Any, ...], Any],
        inflight: dict[tuple[Any, ...], threading.Event],
        max_entries: int,
        key: tuple[Any, ...],
        compute_fn: Callable[[], Any],
        pack_fn: Callable[[Any], Any],
    ) -> Any:
        while True:
            with self._lock:
                val = store.get(key)
                if val is not None:
                    store.move_to_end(key)
                    return val
                evt = inflight.get(key)
                if evt is None:
                    evt = threading.Event()
                    inflight[key] = evt
                    is_leader = True
                else:
                    is_leader = False
            if not is_leader:
                evt.wait()
                continue
            try:
                raw = compute_fn()
                entry = pack_fn(raw)
                with self._lock:
                    store[key] = entry
                    store.move_to_end(key)
                    while len(store) > max_entries:
                        store.popitem(last=False)
                return entry
            finally:
                with self._lock:
                    inflight.pop(key, None)
                    evt.set()

    def get_bh(self, key: tuple[Any, ...]) -> tuple[np.ndarray, int] | None:
        with self._lock:
            val = self._bh.get(key)
            if val is not None:
                self._bh.move_to_end(key)
            return val

    def put_bh(
        self, key: tuple[Any, ...], bh_delta: np.ndarray, coarse_scale: int
    ) -> tuple[np.ndarray, int]:
        entry = (_make_readonly_f32(bh_delta), int(coarse_scale))
        with self._lock:
            self._bh[key] = entry
            self._bh.move_to_end(key)
            while len(self._bh) > self._bh_max_entries:
                self._bh.popitem(last=False)
        return entry

    def get_or_compute_bh(
        self,
        key: tuple[Any, ...],
        compute_fn: Callable[[], tuple[np.ndarray, int]],
    ) -> tuple[np.ndarray, int]:
        return self._get_or_compute_entry(
            self._bh,
            self._inflight_bh,
            self._bh_max_entries,
            key,
            compute_fn,
            lambda raw: (_make_readonly_f32(raw[0]), int(raw[1])),
        )

    def get_clarity(self, key: tuple[Any, ...]) -> tuple[np.ndarray, int, int] | None:
        with self._lock:
            val = self._clarity.get(key)
            if val is not None:
                self._clarity.move_to_end(key)
            return val

    def put_clarity(
        self, key: tuple[Any, ...], luma_blur_c: np.ndarray, full_h: int, full_w: int
    ) -> tuple[np.ndarray, int, int]:
        entry = (_make_readonly_f32(luma_blur_c), int(full_h), int(full_w))
        with self._lock:
            self._clarity[key] = entry
            self._clarity.move_to_end(key)
            while len(self._clarity) > self._clarity_max_entries:
                self._clarity.popitem(last=False)
        return entry

    def get_or_compute_clarity(
        self,
        key: tuple[Any, ...],
        compute_fn: Callable[[], tuple[np.ndarray, int, int]],
    ) -> tuple[np.ndarray, int, int]:
        return self._get_or_compute_entry(
            self._clarity,
            self._inflight_clarity,
            self._clarity_max_entries,
            key,
            compute_fn,
            lambda raw: (_make_readonly_f32(raw[0]), int(raw[1]), int(raw[2])),
        )

    def get_level2(self, key: tuple[Any, ...]) -> np.ndarray | None:
        with self._lock:
            val = self._level2.get(key)
            if val is not None:
                self._level2.move_to_end(key)
            return val

    def put_level2(self, key: tuple[Any, ...], arr: np.ndarray) -> np.ndarray:
        ro = _make_readonly_f32(arr)
        with self._lock:
            self._level2[key] = ro
            self._level2.move_to_end(key)
            while len(self._level2) > self._level2_max_entries:
                self._level2.popitem(last=False)
        return ro

    def get_full_oidn(self, photo_id: str, src_fp_token: str, level: int) -> np.ndarray | None:
        key = (photo_id, src_fp_token, int(level))
        with self._lock:
            val = self._full_oidn.get(key)
            if val is not None:
                self._full_oidn.move_to_end(key)
            return val

    def put_full_oidn(
        self, photo_id: str, src_fp_token: str, level: int, arr: np.ndarray
    ) -> None:
        if self._full_oidn_max_entries <= 0 or self._full_oidn_max_bytes <= 0:
            return
        key = (photo_id, src_fp_token, int(level))
        ro = _make_readonly_f32(arr)
        nbytes = int(ro.nbytes)
        if nbytes > self._full_oidn_max_bytes:
            return
        with self._lock:
            old = self._full_oidn.pop(key, None)
            if old is not None:
                self._full_oidn_bytes -= int(old.nbytes)
            self._full_oidn[key] = ro
            self._full_oidn.move_to_end(key)
            self._full_oidn_bytes += nbytes
            while (
                len(self._full_oidn) > self._full_oidn_max_entries
                or self._full_oidn_bytes > self._full_oidn_max_bytes
            ) and self._full_oidn:
                _, evicted = self._full_oidn.popitem(last=False)
                self._full_oidn_bytes -= int(evicted.nbytes)

    def clear(self) -> None:
        """Evict all cached entries across all caches and reset byte counters."""
        with self._lock:
            self._oidn.clear()
            self._oidn_bytes = 0
            self._dn.clear()
            self._dn_bytes = 0
            self._bh.clear()
            self._clarity.clear()
            self._level2.clear()
            self._full_oidn.clear()
            self._full_oidn_bytes = 0

    def invalidate_photo(self, photo_id: str) -> None:
        """Evict all cached entries across all caches belonging to photo_id."""
        with self._lock:
            for k in [k for k in self._oidn if k[0] == photo_id]:
                evicted = self._oidn.pop(k)
                self._oidn_bytes -= int(evicted.nbytes)
            for k in [k for k in self._dn if k[0] == photo_id]:
                evicted = self._dn.pop(k)
                self._dn_bytes -= int(evicted.nbytes)
            for k in [k for k in self._bh if k[0] == photo_id]:
                del self._bh[k]
            for k in [k for k in self._clarity if k[0] == photo_id]:
                del self._clarity[k]
            for k in [k for k in self._level2 if k[0] == photo_id]:
                del self._level2[k]
            for k in [k for k in self._full_oidn if k[0] == photo_id]:
                evicted = self._full_oidn.pop(k)
                self._full_oidn_bytes -= int(evicted.nbytes)


def compute_tile_bounds(
    ow: int, oh: int, tx: int, ty: int, tile_size: int
) -> tuple[int, int, int, int]:
    """Compute exact clamped pixel bounds (x0, y0, x1, y1) for tile (tx, ty)."""
    if ow <= 0 or oh <= 0 or tile_size <= 0:
        raise ValueError(f"Invalid dimensions or tile_size: ow={ow}, oh={oh}, tile_size={tile_size}")
    if tx < 0 or ty < 0:
        raise ValueError(f"Tile indices must be non-negative: tx={tx}, ty={ty}")
    x0 = int(tx) * int(tile_size)
    y0 = int(ty) * int(tile_size)
    if x0 >= ow or y0 >= oh:
        raise ValueError(
            f"Tile ({tx}, {ty}) with size {tile_size} is out of bounds for frame ({ow}, {oh})"
        )
    x1 = min(int(ow), x0 + int(tile_size))
    y1 = min(int(oh), y0 + int(tile_size))
    return x0, y0, x1, y1


def _make_bh_key(
    *,
    photo_id: str,
    src_fp_token: str,
    level: int,
    flip_h: bool,
    rotate_90: int,
    edits: Any,
) -> tuple[Any, ...]:
    q = lambda v: round(float(v), 4)
    return (
        photo_id,
        src_fp_token,
        int(level),
        bool(flip_h),
        _norm_rot90(rotate_90),
        q(edits.wb_temp_k),
        q(edits.wb_tint),
        q(edits.exposure_ev),
        edits.stock_id,
        q(edits.stock_strength),
        bool(edits.modern_film),
        q(edits.highlights),
        q(edits.shadows),
        q(edits.whites),
        q(edits.blacks),
        q(edits.dehaze),
        q(edits.bloom),
        q(edits.bloom_radius),
        q(edits.halation),
        q(edits.halation_threshold),
        q(edits.halation_spread),
    )


def _make_clarity_key(
    *,
    photo_id: str,
    src_fp_token: str,
    level: int,
    flip_h: bool,
    rotate_90: int,
    edits: Any,
) -> tuple[Any, ...]:
    q = lambda v: round(float(v), 4)
    curve_key = tuple((q(x), q(y)) for x, y in edits.curve_points)
    return _make_bh_key(
        photo_id=photo_id,
        src_fp_token=src_fp_token,
        level=level,
        flip_h=flip_h,
        rotate_90=rotate_90,
        edits=edits,
    ) + (q(edits.contrast), curve_key)


def _get_level_frame(
    decoded: DecodedSource,
    *,
    photo_id: str,
    src_fp_token: str,
    level: int,
    flip_h: bool,
    rotate_90: int,
    native_w: int,
    native_h: int,
    tile_cache: TileIntermediateCache | None,
) -> tuple[np.ndarray, bool]:
    """Return (oriented_level_frame, is_proxy) at exact (native_w >> level, native_h >> level)."""
    norm_rot90 = _norm_rot90(rotate_90)
    lv = int(level)
    is_proxy = lv > 0
    lw = max(1, int(native_w) >> lv)
    lh = max(1, int(native_h) >> lv)

    lkey = (photo_id, src_fp_token, lv, bool(flip_h), norm_rot90)
    if lv >= 1 and tile_cache is not None:
        cached = tile_cache.get_level2(lkey)
        if cached is not None and cached.shape[1] == lw and cached.shape[0] == lh:
            return cached, is_proxy

    oriented = _orient_2d_or_3d(decoded.linear_rec2020, flip_h, norm_rot90)
    if oriented.shape[1] == lw and oriented.shape[0] == lh:
        return oriented, is_proxy

    down = np.ascontiguousarray(
        cv2.resize(
            np.ascontiguousarray(oriented, dtype=np.float32),
            (lw, lh),
            interpolation=cv2.INTER_AREA,
        ),
        dtype=np.float32,
    )
    if lv >= 1 and tile_cache is not None:
        down = tile_cache.put_level2(lkey, down)
    return down, is_proxy


def _get_or_compute_bh_delta(
    frame: np.ndarray,
    *,
    photo_id: str,
    src_fp_token: str,
    level: int,
    edits: Any,
    spec: Any,
    wb_gains: np.ndarray,
    veil_oriented: np.ndarray | None,
    t_oriented: np.ndarray | None,
    veil_scale: float,
    tile_cache: TileIntermediateCache | None,
) -> np.ndarray:
    """Compute or retrieve 1/COARSE_BH_SCALE global bloom/halation delta for the level frame."""
    h, w = int(frame.shape[0]), int(frame.shape[1])
    bh_key = _make_bh_key(
        photo_id=photo_id,
        src_fp_token=src_fp_token,
        level=level,
        flip_h=edits.flip_h,
        rotate_90=edits.rotate_90,
        edits=edits,
    )

    def _compute_bh() -> tuple[np.ndarray, int]:
        long_edge = max(w, h)
        scale = 8 if long_edge >= 3500 else (4 if long_edge >= 1800 else (2 if long_edge >= 900 else 1))
        cw = max(1, min(w, max(16, w // scale)))
        ch = max(1, min(h, max(16, h // scale)))
        if scale == 1:
            coarse = frame if (frame.flags.c_contiguous and frame.dtype == np.float32) else np.ascontiguousarray(frame, dtype=np.float32)
        else:
            src = (
                frame
                if (frame.flags.c_contiguous and frame.dtype == np.float32)
                else np.ascontiguousarray(frame[::2, ::2], dtype=np.float32)
            )
            coarse = cv2.resize(src, (cw, ch), interpolation=cv2.INTER_AREA)
            if coarse.dtype != np.float32 or not coarse.flags.c_contiguous:
                coarse = np.ascontiguousarray(coarse, dtype=np.float32)
        ch, cw = int(coarse.shape[0]), int(coarse.shape[1])
        coarse_wb = coarse * wb_gains
        full_box = (0.0, 0.0, 1.0, 1.0)
        veil_c = _sample_coarse_extent(
            veil_oriented, norm_box=full_box, target_h=ch, target_w=cw
        )
        t_c = _sample_coarse_extent(
            t_oriented, norm_box=full_box, target_h=ch, target_w=cw
        )
        coarse_toned = apply_linear_tone_recovery_and_dehaze(
            coarse_wb,
            edits,
            veil_patch=veil_c,
            t_patch=t_c,
            veil_scale=veil_scale,
        )
        bh_out = apply_bloom_and_halation(coarse_toned, spec, edits, ref_width=cw)
        bh_delta = np.ascontiguousarray(bh_out - coarse_toned, dtype=np.float32)
        return bh_delta, scale

    if tile_cache is not None:
        bh_delta, _ = tile_cache.get_or_compute_bh(bh_key, _compute_bh)
    else:
        bh_delta, _ = _compute_bh()
    return bh_delta


def _sample_bh_delta(
    frame: np.ndarray,
    *,
    photo_id: str,
    src_fp_token: str,
    level: int,
    edits: Any,
    spec: Any,
    wb_gains: np.ndarray,
    veil_oriented: np.ndarray | None,
    t_oriented: np.ndarray | None,
    veil_scale: float,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    tile_cache: TileIntermediateCache | None,
) -> np.ndarray:
    """Remap global coarse bloom/halation delta onto core tile [x0:x1, y0:y1]."""
    h, w = int(frame.shape[0]), int(frame.shape[1])
    bh_delta = _get_or_compute_bh_delta(
        frame,
        photo_id=photo_id,
        src_fp_token=src_fp_token,
        level=level,
        edits=edits,
        spec=spec,
        wb_gains=wb_gains,
        veil_oriented=veil_oriented,
        t_oriented=t_oriented,
        veil_scale=veil_scale,
        tile_cache=tile_cache,
    )
    ch, cw = int(bh_delta.shape[0]), int(bh_delta.shape[1])
    scale_x = np.float32(float(cw) / float(w))
    scale_y = np.float32(float(ch) / float(h))
    xs = (np.arange(x0, x1, dtype=np.float32) + np.float32(0.5)) * scale_x - np.float32(0.5)
    ys = (np.arange(y0, y1, dtype=np.float32) + np.float32(0.5)) * scale_y - np.float32(0.5)
    map_x, map_y = np.meshgrid(xs, ys)
    return cv2.remap(
        bh_delta,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _sample_clarity_coarse_tile(
    frame: np.ndarray,
    *,
    photo_id: str,
    src_fp_token: str,
    level: int,
    edits: Any,
    spec: Any,
    mod_w: float,
    wb_gains: np.ndarray,
    veil_oriented: np.ndarray | None,
    t_oriented: np.ndarray | None,
    veil_scale: float,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    tile_cache: TileIntermediateCache | None,
) -> tuple[np.ndarray, int, int]:
    """Compute or retrieve full-frame coarse clarity blur grid and sample tile [x0:x1, y0:y1]."""
    h, w = int(frame.shape[0]), int(frame.shape[1])
    clar_key = _make_clarity_key(
        photo_id=photo_id,
        src_fp_token=src_fp_token,
        level=level,
        flip_h=edits.flip_h,
        rotate_90=edits.rotate_90,
        edits=edits,
    )

    def _compute_clarity() -> tuple[np.ndarray, int, int]:
        # Match kernels.precompute_clarity_coarse exactly on full-frame oriented level data.
        sigma_clar = max(3.5, 0.016 * float(w))
        step = max(1, int(sigma_clar // 2.5))
        coarse_frame = np.ascontiguousarray(frame[::step, ::step], dtype=np.float32)
        ch_s, cw_s = int(coarse_frame.shape[0]), int(coarse_frame.shape[1])
        full_box = (0.0, 0.0, 1.0, 1.0)
        veil_c = _sample_coarse_extent(
            veil_oriented, norm_box=full_box, target_h=ch_s, target_w=cw_s
        )
        t_c = _sample_coarse_extent(
            t_oriented, norm_box=full_box, target_h=ch_s, target_w=cw_s
        )
        coarse_lin_in = apply_linear_tone_recovery_and_dehaze(
            coarse_frame * wb_gains,
            edits,
            veil_patch=veil_c,
            t_patch=t_c,
            veil_scale=veil_scale,
        )
        if edits.bloom > 1e-3 or edits.halation > 1e-3:
            bh_delta = _get_or_compute_bh_delta(
                frame,
                photo_id=photo_id,
                src_fp_token=src_fp_token,
                level=level,
                edits=edits,
                spec=spec,
                wb_gains=wb_gains,
                veil_oriented=veil_oriented,
                t_oriented=t_oriented,
                veil_scale=veil_scale,
                tile_cache=tile_cache,
            )
            bh_c = cv2.resize(bh_delta, (cw_s, ch_s), interpolation=cv2.INTER_LINEAR)
            coarse_lin_in = np.maximum(coarse_lin_in + bh_c, np.float32(0.0))

        coarse_lin = apply_stock_channel_mix(
            rec2020_to_soft_srgb_linear(coarse_lin_in), spec, edits.stock_strength
        )
        coarse_curve = apply_hd_tone_curve(coarse_lin, spec, edits.stock_strength, modern_w=mod_w)
        coarse_toned = apply_display_tone_presence(
            coarse_curve,
            edits,
            clarity_coarse=None,
            skip_clarity=True,
        )
        luma_c = (
            np.float32(0.2126) * coarse_toned[..., 0]
            + np.float32(0.7152) * coarse_toned[..., 1]
            + np.float32(0.0722) * coarse_toned[..., 2]
        )
        luma_blur_c = gaussian_filter(luma_c, sigma=sigma_clar / float(step), mode="reflect").astype(
            np.float32
        )
        return luma_blur_c, h, w

    if tile_cache is not None:
        luma_blur_c, full_h, full_w = tile_cache.get_or_compute_clarity(
            clar_key, _compute_clarity
        )
    else:
        luma_blur_c, full_h, full_w = _compute_clarity()

    ch, cw = luma_blur_c.shape
    scale_x = float(cw) / float(full_w)
    scale_y = float(ch) / float(full_h)
    tw, th = x1 - x0, y1 - y0
    c_im = Image.fromarray(np.ascontiguousarray(luma_blur_c, dtype=np.float32), mode="F")
    try:
        luma_blur_tile = np.asarray(
            c_im.transform(
                (tw, th),
                Image.Transform.EXTENT,
                (x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y),
                resample=Image.Resampling.BILINEAR,
            ),
            dtype=np.float32,
        )
    finally:
        c_im.close()
    return np.ascontiguousarray(luma_blur_tile, dtype=np.float32), th, tw


def render_tile(
    job: JobSpec,
    *,
    decoded: DecodedSource,
    analysis: FullFrameAnalysis,
    denoiser: DenoiserPort | None = None,
    codec: CodecPort | None = None,
    tile_cache: TileIntermediateCache | None = None,
    cancel: CancelToken | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> StageOutput:
    """Render one uncropped world-space mipmap tile (no vignette, crop, or rotate_deg)."""
    if job.tile is None:
        raise ValueError("render_tile requires job.tile to be set")

    apply_thread_cap(job.compute)
    active_denoiser = denoiser or _get_default_denoiser()
    active_codec = codec or _DEFAULT_CODEC
    edits = job.edits
    tile = job.tile
    spec = get_stock_spec(edits.stock_id)
    mod_w = modern_weight(edits)
    noise_sigma = float(analysis.noise_sigma)
    src_fp_token = job.source_fp.token()
    stage_ms: dict[str, float] = {}

    norm_rot90 = _norm_rot90(edits.rotate_90)
    orig_w = int(analysis.orig_w or decoded.native_width or decoded.width)
    orig_h = int(analysis.orig_h or decoded.native_height or decoded.height)
    native_w, native_h = oriented_dimensions(orig_w, orig_h, norm_rot90)

    # ---- Stage 3: level frame & exact tile bounds ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "roi_quality")
    _emit_progress(on_progress, 0.12, "roi_quality")
    frame, is_proxy = _get_level_frame(
        decoded,
        photo_id=job.photo_id,
        src_fp_token=src_fp_token,
        level=tile.level,
        flip_h=edits.flip_h,
        rotate_90=norm_rot90,
        native_w=native_w,
        native_h=native_h,
        tile_cache=tile_cache,
    )
    h, w = int(frame.shape[0]), int(frame.shape[1])
    x0, y0, x1, y1 = compute_tile_bounds(w, h, tile.tx, tile.ty, tile.tile_size)
    tw, th = x1 - x0, y1 - y0
    sx0 = max(0, x0 - SHARP_HALO)
    sy0 = max(0, y0 - SHARP_HALO)
    sx1 = min(w, x1 + SHARP_HALO)
    sy1 = min(h, y1 + SHARP_HALO)
    expected_s_shape = (sy1 - sy0, sx1 - sx0, 3)
    actual_roi_box = (
        float(x0) / float(w),
        float(y0) / float(h),
        float(x1) / float(w),
        float(y1) / float(h),
    )
    stage_ms["roi_quality"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 4: denoise (dn_cache -> oidn_cache + wavelets -> full OIDN + wavelets) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "denoise")
    _emit_progress(on_progress, 0.30, "denoise")
    has_nr = edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3
    if not has_nr:
        dn_s = np.ascontiguousarray(frame[sy0:sy1, sx0:sx1], dtype=np.float32)
    else:
        ox0 = max(0, sx0 - OIDN_TILE_HALO)
        oy0 = max(0, sy0 - OIDN_TILE_HALO)
        ox1 = min(w, sx1 + OIDN_TILE_HALO)
        oy1 = min(h, sy1 + OIDN_TILE_HALO)
        expected_o_shape = (oy1 - oy0, ox1 - ox0, 3)

        oidn_key = (
            job.photo_id,
            src_fp_token,
            int(tile.level),
            bool(edits.flip_h),
            norm_rot90,
            int(tile.tile_size),
            int(tile.tx),
            int(tile.ty),
        )
        dn_key = oidn_key + (round(float(edits.chroma_nr), 2), round(float(edits.luma_nr), 2))

        dn_cached = (
            tile_cache.get_dn(dn_key, expected_shape=expected_s_shape)
            if tile_cache is not None
            else None
        )
        if dn_cached is not None:
            dn_s = dn_cached
        else:
            run_oidn_only = getattr(active_denoiser, "run_oidn_only", None)
            apply_wavelets = getattr(active_denoiser, "apply_wavelets", None)
            can_split = callable(run_oidn_only) and callable(apply_wavelets)

            oidn_pad = (
                tile_cache.get_oidn(oidn_key, expected_shape=expected_o_shape)
                if (tile_cache is not None and can_split)
                else None
            )
            if oidn_pad is None and tile_cache is not None and can_split:
                full_oidn = tile_cache.get_full_oidn(
                    job.photo_id, src_fp_token, int(tile.level)
                )
                if full_oidn is not None:
                    oriented_oidn = _orient_2d_or_3d(full_oidn, edits.flip_h, norm_rot90)
                    if oriented_oidn.shape == (h, w, 3):
                        oidn_pad = np.ascontiguousarray(
                            oriented_oidn[oy0:oy1, ox0:ox1], dtype=np.float32
                        )
            pad_patch = np.ascontiguousarray(frame[oy0:oy1, ox0:ox1], dtype=np.float32)

            if can_split and oidn_pad is not None:
                dn_pad = apply_wavelets(
                    pad_patch,
                    oidn_pad,
                    chroma_nr=edits.chroma_nr,
                    luma_nr=edits.luma_nr,
                    noise_sigma=noise_sigma,
                    is_proxy=is_proxy,
                    cancel=cancel,
                )
            else:
                if can_split:
                    oidn_pad = run_oidn_only(
                        pad_patch,
                        is_proxy=is_proxy,
                        compute=job.compute,
                        cancel=cancel,
                    )

                if can_split and oidn_pad is not None:
                    if tile_cache is not None:
                        oidn_pad = tile_cache.put_oidn(oidn_key, oidn_pad)
                    dn_pad = apply_wavelets(
                        pad_patch,
                        oidn_pad,
                        chroma_nr=edits.chroma_nr,
                        luma_nr=edits.luma_nr,
                        noise_sigma=noise_sigma,
                        is_proxy=is_proxy,
                        cancel=cancel,
                    )
                else:
                    dn_pad = active_denoiser.denoise(
                        pad_patch,
                        chroma_nr=edits.chroma_nr,
                        luma_nr=edits.luma_nr,
                        noise_sigma=noise_sigma,
                        is_proxy=is_proxy,
                        compute=job.compute,
                        cancel=cancel,
                    )

            dn_s = np.ascontiguousarray(
                dn_pad[sy0 - oy0 : sy1 - oy0, sx0 - ox0 : sx1 - ox0],
                dtype=np.float32,
            )
            if tile_cache is not None:
                dn_s = tile_cache.put_dn(dn_key, dn_s)
    stage_ms["denoise"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 5: tone_color (WB/exposure + linear tone recovery + dehaze) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "tone_color")
    _emit_progress(on_progress, 0.48, "tone_color")
    wb_gains = compute_wb_exposure_gains(spec, edits)
    patch = dn_s * wb_gains
    veil_scale = float(np.min(wb_gains))
    veil_oriented = (
        _orient_2d_or_3d(analysis.dehaze_veil, edits.flip_h, edits.rotate_90)
        if analysis.dehaze_veil is not None
        else None
    )
    t_oriented = (
        _orient_2d_or_3d(analysis.dehaze_t_coarse, edits.flip_h, edits.rotate_90)
        if analysis.dehaze_t_coarse is not None
        else None
    )
    norm_box = (
        float(sx0) / float(w),
        float(sy0) / float(h),
        float(sx1) / float(w),
        float(sy1) / float(h),
    )
    veil_patch = _sample_coarse_extent(
        veil_oriented, norm_box=norm_box, target_h=sy1 - sy0, target_w=sx1 - sx0
    )
    t_patch = _sample_coarse_extent(
        t_oriented, norm_box=norm_box, target_h=sy1 - sy0, target_w=sx1 - sx0
    )
    patch = apply_linear_tone_recovery_and_dehaze(
        patch,
        edits,
        veil_patch=veil_patch,
        t_patch=t_patch,
        veil_scale=veil_scale,
    )
    del veil_patch, t_patch
    stage_ms["tone_color"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 7: linear capture sharpen + trim SHARP_HALO + coarse global bloom/halation ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "optics")
    _emit_progress(on_progress, 0.62, "optics")
    patch = apply_linear_capture_sharpen(
        patch,
        edits.sharpening,
        is_proxy=is_proxy,
        modern_w=mod_w,
        noise_sigma=noise_sigma,
        fast_mode=True,
    )
    cy0 = y0 - sy0
    cx0 = x0 - sx0
    lin_core = np.ascontiguousarray(patch[cy0 : cy0 + th, cx0 : cx0 + tw], dtype=np.float32)
    del patch

    if edits.bloom > 1e-3 or edits.halation > 1e-3:
        delta_tile = _sample_bh_delta(
            frame,
            photo_id=job.photo_id,
            src_fp_token=src_fp_token,
            level=tile.level,
            edits=edits,
            spec=spec,
            wb_gains=wb_gains,
            veil_oriented=veil_oriented,
            t_oriented=t_oriented,
            veil_scale=veil_scale,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            tile_cache=tile_cache,
        )
        lin_core = np.maximum(lin_core + delta_tile, np.float32(0.0))
    stage_ms["optics"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 6: film_sim (fast LUT when |effective_clarity| < 1e-3, else exact float32) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "film_sim")
    _emit_progress(on_progress, 0.78, "film_sim")
    if abs(effective_clarity(edits)) < 1e-3:
        tile_u8 = fast_film_sim(lin_core, spec, edits, modern_w=mod_w)
    else:
        clarity_coarse = _sample_clarity_coarse_tile(
            frame,
            photo_id=job.photo_id,
            src_fp_token=src_fp_token,
            level=tile.level,
            edits=edits,
            spec=spec,
            mod_w=mod_w,
            wb_gains=wb_gains,
            veil_oriented=veil_oriented,
            t_oriented=t_oriented,
            veil_scale=veil_scale,
            x0=x0,
            y0=y0,
            x1=x1,
            y1=y1,
            tile_cache=tile_cache,
        )
        srgb_lin = apply_stock_channel_mix(
            rec2020_to_soft_srgb_linear(lin_core), spec, edits.stock_strength
        )
        srgb_curve = apply_hd_tone_curve(srgb_lin, spec, edits.stock_strength, modern_w=mod_w)
        srgb_toned = apply_display_tone_presence(
            srgb_curve,
            edits,
            clarity_coarse=clarity_coarse,
            strip_y0=0,
        )
        srgb_graded = apply_color_and_grading(srgb_toned, spec, edits)
        tile_u8 = np.clip(
            srgb_graded * np.float32(255.0) + np.float32(0.5),
            0.0,
            255.0,
        ).astype(np.uint8)
    del lin_core
    stage_ms["film_sim"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 9: encode (no EXIF, no vignette/crop/rotate_deg on tiles) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "encode")
    _emit_progress(on_progress, 0.94, "encode")
    encoded_bytes, mime, enc_w, enc_h = active_codec.encode(
        tile_u8,
        fmt=job.fmt,
        quality=job.fmt_quality,
        exif_bytes=None,
        max_edge=None,
    )
    stage_ms["encode"] = round((time.perf_counter() - t0) * 1000.0, 2)
    _emit_progress(on_progress, 1.0, "done")

    return StageOutput(
        encoded_bytes=encoded_bytes,
        mime=mime,
        width=enc_w,
        height=enc_h,
        actual_roi_box=actual_roi_box,
        full_crop_w=native_w,
        full_crop_h=native_h,
        native_dims=(orig_w, orig_h),
        telemetry=analysis.telemetry,
        stage_ms=stage_ms,
    )
