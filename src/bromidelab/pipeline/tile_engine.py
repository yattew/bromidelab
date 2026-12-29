"""World-space uncropped mipmap tile renderer with byte-bounded intermediate caches."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import inspect
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from bromidelab.adapters.codec import CodecPort, PillowCodec
from bromidelab.adapters.compute import apply_thread_cap
from bromidelab.adapters.denoiser import DenoiserPort
from bromidelab.adapters.gpu_bloom import try_compute_bloom_halation_delta_gpu
from bromidelab.contracts import JobSpec, oriented_dimensions
from bromidelab.hardware import get_hardware_profile
from bromidelab.models import get_stock_spec, get_stocks_content_hash
from bromidelab.pipeline.context import (
    CancelToken,
    DecodedSource,
    FullFrameAnalysis,
    StageOutput,
    check_cancel as _check_cancel,
    emit_progress as _emit_progress,
    get_default_denoiser as _get_default_denoiser,
    norm_rot90 as _norm_rot90,
)
from bromidelab.pipeline.dag import CheckpointName, FrameRef, GraphCompiler, TileCtx
from bromidelab.pipeline.engines import build_tile_dag
from bromidelab.pipeline.kernels import (
    apply_bloom_and_halation,
    apply_film_grain,
    apply_linear_tone_recovery_and_dehaze,
    bloom_halation_active,
    compute_wb_exposure_gains,
    effective_clarity,
    film_base_weight,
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
SHARP_HALO = 16
COARSE_BH_SCALE = 8

_DEFAULT_FULL_OIDN_MAX = 4

_DEFAULT_CODEC = PillowCodec()
_TILE_COMPILER = GraphCompiler(build_tile_dag())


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
        lin_core_max_bytes: int | None = None,
        post_optics_max_bytes: int | None = None,
        bh_max_entries: int | None = None,
        clarity_max_entries: int | None = None,
        level2_max_entries: int | None = None,
        level2_max_bytes: int | None = None,
        full_oidn_max_entries: int = _DEFAULT_FULL_OIDN_MAX,
        full_oidn_max_bytes: int | None = None,
    ) -> None:
        hw = (
            get_hardware_profile()
            if (
                oidn_max_bytes is None
                or dn_max_bytes is None
                or lin_core_max_bytes is None
                or post_optics_max_bytes is None
                or bh_max_entries is None
                or clarity_max_entries is None
                or level2_max_entries is None
                or level2_max_bytes is None
                or full_oidn_max_bytes is None
            )
            else None
        )
        self._lock = threading.Lock()
        self._clear_epoch = 0
        self._photo_gen: dict[str, int] = {}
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
        self._level2_max_bytes = max(
            0,
            int(
                min(1024 * 1024 * 1024, hw.dn_tile_max_bytes)
                if level2_max_bytes is None
                else level2_max_bytes
            ),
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

        self._lin_core_max_bytes = max(
            0,
            int(
                hw.lin_core_max_bytes
                if lin_core_max_bytes is None
                else lin_core_max_bytes
            ),
        )
        self._lin_core: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._lin_core_bytes = 0

        self._post_optics_max_bytes = max(
            0,
            int(
                hw.post_optics_max_bytes
                if post_optics_max_bytes is None
                else post_optics_max_bytes
            ),
        )
        self._post_optics: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._post_optics_bytes = 0

        self._bh: OrderedDict[tuple[Any, ...], tuple[np.ndarray, int]] = OrderedDict()
        self._clarity: OrderedDict[tuple[Any, ...], tuple[np.ndarray, int, int]] = OrderedDict()
        self._inflight_bh: dict[tuple[Any, ...], threading.Event] = {}
        self._inflight_clarity: dict[tuple[Any, ...], threading.Event] = {}
        self._level2: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._level2_bytes = 0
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
        with self._lock:
            used = int(getattr(self, used_attr))
            old = store.pop(key, None)
            if old is not None:
                used -= int(old.nbytes)
            if nbytes > max_bytes:
                setattr(self, used_attr, used)
                return ro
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

    def get_lin_core(
        self, key: tuple[Any, ...], *, expected_shape: tuple[int, ...] | None = None
    ) -> np.ndarray | None:
        return self._get_bytes_lru(self._lin_core, key, expected_shape=expected_shape)

    def put_lin_core(self, key: tuple[Any, ...], arr: np.ndarray) -> np.ndarray:
        return self._put_bytes_lru(
            self._lin_core, "_lin_core_bytes", self._lin_core_max_bytes, key, arr
        )

    def get_post_optics(
        self, key: tuple[Any, ...], *, expected_shape: tuple[int, ...] | None = None
    ) -> np.ndarray | None:
        return self._get_bytes_lru(self._post_optics, key, expected_shape=expected_shape)

    def put_post_optics(self, key: tuple[Any, ...], arr: np.ndarray) -> np.ndarray:
        return self._put_bytes_lru(
            self._post_optics,
            "_post_optics_bytes",
            self._post_optics_max_bytes,
            key,
            arr,
        )

    def _get_or_compute_entry(
        self,
        store: OrderedDict[tuple[Any, ...], Any],
        inflight: dict[tuple[Any, ...], threading.Event],
        max_entries: int,
        key: tuple[Any, ...],
        compute_fn: Callable[[], Any],
        pack_fn: Callable[[Any], Any],
    ) -> Any:
        photo_id = key[0] if key else None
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
                    epoch_snap = self._clear_epoch
                    pgen_snap = self._photo_gen.get(photo_id, 0) if photo_id is not None else 0
                else:
                    is_leader = False
            if not is_leader:
                evt.wait()
                continue
            try:
                raw = compute_fn()
                entry = pack_fn(raw)
                with self._lock:
                    cur_pgen = self._photo_gen.get(photo_id, 0) if photo_id is not None else 0
                    if self._clear_epoch == epoch_snap and cur_pgen == pgen_snap and max_entries > 0:
                        store[key] = entry
                        store.move_to_end(key)
                        while len(store) > max_entries:
                            store.popitem(last=False)
                return entry
            finally:
                with self._lock:
                    inflight.pop(key, None)
                    evt.set()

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

    def get_level2(
        self, key: tuple[Any, ...], *, expected_shape: tuple[int, ...] | None = None
    ) -> np.ndarray | None:
        return self._get_bytes_lru(self._level2, key, expected_shape=expected_shape)

    def put_level2(self, key: tuple[Any, ...], arr: np.ndarray) -> np.ndarray:
        ro = self._put_bytes_lru(
            self._level2, "_level2_bytes", self._level2_max_bytes, key, arr
        )
        if self._level2_max_entries <= 0:
            with self._lock:
                self._level2.clear()
                self._level2_bytes = 0
            return ro
        with self._lock:
            while len(self._level2) > self._level2_max_entries:
                _, evicted = self._level2.popitem(last=False)
                self._level2_bytes -= int(evicted.nbytes)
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
            self._clear_epoch += 1
            self._photo_gen.clear()
            self._oidn.clear()
            self._oidn_bytes = 0
            self._dn.clear()
            self._dn_bytes = 0
            self._lin_core.clear()
            self._lin_core_bytes = 0
            self._post_optics.clear()
            self._post_optics_bytes = 0
            self._bh.clear()
            self._clarity.clear()
            self._level2.clear()
            self._level2_bytes = 0
            self._full_oidn.clear()
            self._full_oidn_bytes = 0

    def invalidate_photo(self, photo_id: str) -> None:
        """Evict all cached entries across all caches belonging to photo_id."""
        with self._lock:
            self._photo_gen[photo_id] = self._photo_gen.get(photo_id, 0) + 1
            for k in [k for k in self._oidn if k[0] == photo_id]:
                evicted = self._oidn.pop(k)
                self._oidn_bytes -= int(evicted.nbytes)
            for k in [k for k in self._dn if k[0] == photo_id]:
                evicted = self._dn.pop(k)
                self._dn_bytes -= int(evicted.nbytes)
            for k in [k for k in self._lin_core if k[0] == photo_id]:
                evicted = self._lin_core.pop(k)
                self._lin_core_bytes -= int(evicted.nbytes)
            for k in [k for k in self._post_optics if k[0] == photo_id]:
                evicted = self._post_optics.pop(k)
                self._post_optics_bytes -= int(evicted.nbytes)
            for k in [k for k in self._bh if k[0] == photo_id]:
                del self._bh[k]
            for k in [k for k in self._clarity if k[0] == photo_id]:
                del self._clarity[k]
            for k in [k for k in self._level2 if k[0] == photo_id]:
                evicted = self._level2.pop(k)
                self._level2_bytes -= int(evicted.nbytes)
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
        get_stocks_content_hash(),
        str(edits.stock_id),
        str(edits.scanner_id or ""),
        int(level),
        bool(flip_h),
        _norm_rot90(rotate_90),
        q(edits.wb_temp_k),
        q(edits.wb_tint),
        q(edits.exposure_ev),
        edits.stock_id,
        str(edits.scanner_id or ""),
        q(edits.stock_strength),
        str(edits.film_mode),
        q(edits.highlights),
        q(edits.shadows),
        q(edits.whites),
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
    curve_key = tuple(
        tuple((q(x), q(y)) for x, y in pts)
        for pts in (
            edits.curve_points,
            edits.curve_points_r,
            edits.curve_points_g,
            edits.curve_points_b,
        )
    )
    return _make_bh_key(
        photo_id=photo_id,
        src_fp_token=src_fp_token,
        level=level,
        flip_h=flip_h,
        rotate_90=rotate_90,
        edits=edits,
    ) + (q(edits.blacks), q(edits.contrast), curve_key)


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
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> tuple[np.ndarray, bool]:
    """Return (oriented_level_frame, is_proxy) at exact (native_w >> level, native_h >> level)."""
    norm_rot90 = _norm_rot90(rotate_90)
    lv = int(level)
    is_proxy = lv > 0
    lw = max(1, int(native_w) >> lv)
    lh = max(1, int(native_h) >> lv)
    uw, uh = oriented_dimensions(lw, lh, norm_rot90)

    lkey = (photo_id, src_fp_token, lv)
    if lv >= 1 and tile_cache is not None:
        cached = tile_cache.get_level2(lkey, expected_shape=(uh, uw, 3))
        if cached is not None:
            oriented_cached = _orient_2d_or_3d(cached, flip_h, norm_rot90)
            if oriented_cached.shape[1] == lw and oriented_cached.shape[0] == lh:
                return oriented_cached, is_proxy

    src_unoriented = decoded.linear_rec2020
    if src_unoriented.shape[1] == uw and src_unoriented.shape[0] == uh:
        return _orient_2d_or_3d(src_unoriented, flip_h, norm_rot90), is_proxy

    down: np.ndarray | None = None
    if wgpu_backend is not None:
        from bromidelab.adapters.gpu_downsample import try_area_downsample_gpu

        down = try_area_downsample_gpu(
            src_unoriented, uw, uh, wgpu_backend=wgpu_backend, cancel=cancel
        )
    if down is None:
        down = np.ascontiguousarray(
            cv2.resize(
                np.ascontiguousarray(src_unoriented, dtype=np.float32),
                (uw, uh),
                interpolation=cv2.INTER_AREA,
            ),
            dtype=np.float32,
        )
    if lv >= 1 and tile_cache is not None:
        down = tile_cache.put_level2(lkey, down)
    return _orient_2d_or_3d(down, flip_h, norm_rot90), is_proxy


_BH_TARGET_LONG_EDGE = 720


def _compute_coarse_bh_dims(
    w: int,
    h: int,
    target_long_edge: int = _BH_TARGET_LONG_EDGE,
) -> tuple[int, int, int]:
    """Compute continuous coarse bloom/halation dimensions and effective scale."""
    long_edge = max(w, h)
    if long_edge <= target_long_edge:
        return w, h, 1
    ratio = float(target_long_edge) / float(long_edge)
    cw = max(1, min(w, max(16, int(round(float(w) * ratio)))))
    ch = max(1, min(h, max(16, int(round(float(h) * ratio)))))
    scale = max(1, int(round(float(long_edge) / float(max(cw, ch)))))
    return cw, ch, scale


def compute_coarse_bh_delta(
    frame: np.ndarray,
    *,
    edits: Any,
    spec: Any,
    wb_gains: np.ndarray,
    veil_oriented: np.ndarray | None,
    t_oriented: np.ndarray | None,
    veil_scale: float,
    ref_width: int | None = None,
    sample_coarse_fn: Callable[..., np.ndarray | None] = _sample_coarse_extent,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> tuple[np.ndarray, int]:
    """Compute coarse bloom/halation delta and effective scale for a frame or patch."""
    h, w = int(frame.shape[0]), int(frame.shape[1])
    cw, ch, scale = _compute_coarse_bh_dims(w, h)
    src = (
        frame
        if (frame.flags.c_contiguous and frame.dtype == np.float32)
        else np.ascontiguousarray(frame, dtype=np.float32)
    )
    if cw == w and ch == h:
        coarse = src
    else:
        coarse_gpu: np.ndarray | None = None
        if wgpu_backend is not None:
            from bromidelab.adapters.gpu_downsample import try_area_downsample_gpu

            coarse_gpu = try_area_downsample_gpu(
                src, cw, ch, wgpu_backend=wgpu_backend, cancel=cancel
            )
        coarse = (
            coarse_gpu
            if coarse_gpu is not None
            else cv2.resize(src, (cw, ch), interpolation=cv2.INTER_AREA)
        )
        if coarse.dtype != np.float32 or not coarse.flags.c_contiguous:
            coarse = np.ascontiguousarray(coarse, dtype=np.float32)
    ch, cw = int(coarse.shape[0]), int(coarse.shape[1])
    coarse_wb = coarse * wb_gains
    full_box = (0.0, 0.0, 1.0, 1.0)
    veil_c = sample_coarse_fn(veil_oriented, norm_box=full_box, target_h=ch, target_w=cw)
    t_c = sample_coarse_fn(t_oriented, norm_box=full_box, target_h=ch, target_w=cw)
    coarse_toned = apply_linear_tone_recovery_and_dehaze(
        coarse_wb,
        edits,
        spec=spec,
        veil_patch=veil_c,
        t_patch=t_c,
        veil_scale=veil_scale,
    )
    bh_ref_width = (
        cw
        if ref_width is None
        else max(1, int(round(float(ref_width) * float(cw) / float(max(1, w)))))
    )
    bh_delta: np.ndarray | None = None
    if wgpu_backend is not None and bloom_halation_active(edits):
        bh_delta = try_compute_bloom_halation_delta_gpu(
            coarse_toned,
            spec,
            edits,
            ref_width=bh_ref_width,
            wgpu_backend=wgpu_backend,
            cancel=cancel,
        )
    if bh_delta is None:
        bh_out = apply_bloom_and_halation(
            coarse_toned, spec, edits, ref_width=bh_ref_width
        )
        bh_delta = np.ascontiguousarray(bh_out - coarse_toned, dtype=np.float32)
    return bh_delta, scale


def compute_coarse_clarity_grid(
    frame: np.ndarray,
    *,
    edits: Any,
    spec: Any,
    mod_w: float,
    wb_gains: np.ndarray,
    veil_oriented: np.ndarray | None,
    t_oriented: np.ndarray | None,
    veil_scale: float,
    ref_width: int | None = None,
    downsample_mode: str = "stride",
    sample_coarse_fn: Callable[..., np.ndarray | None] = _sample_coarse_extent,
    bh_delta: np.ndarray | None = None,
    bh_delta_fn: Callable[[], np.ndarray] | None = None,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> np.ndarray:
    """Compute coarse low-pass luminance blur grid for midtone Clarity."""
    h, w = int(frame.shape[0]), int(frame.shape[1])
    ref_w = float(ref_width) if ref_width else float(w)
    sigma_clar = max(3.5, 0.016 * ref_w)
    step = max(1, int(sigma_clar // 2.5))
    if downsample_mode == "area":
        cw = max(1, w // step)
        ch = max(1, h // step)
        if cw == w and ch == h:
            coarse_frame = (
                frame
                if (frame.flags.c_contiguous and frame.dtype == np.float32)
                else np.ascontiguousarray(frame, dtype=np.float32)
            )
        else:
            coarse_frame = np.ascontiguousarray(
                cv2.resize(frame, (cw, ch), interpolation=cv2.INTER_AREA),
                dtype=np.float32,
            )
        ch_s, cw_s = int(coarse_frame.shape[0]), int(coarse_frame.shape[1])
        sigma_eff = sigma_clar * (float(cw_s) / float(max(1, w)))
    else:
        coarse_frame = np.ascontiguousarray(frame[::step, ::step], dtype=np.float32)
        ch_s, cw_s = int(coarse_frame.shape[0]), int(coarse_frame.shape[1])
        sigma_eff = sigma_clar / float(step)

    full_box = (0.0, 0.0, 1.0, 1.0)
    veil_c = sample_coarse_fn(veil_oriented, norm_box=full_box, target_h=ch_s, target_w=cw_s)
    t_c = sample_coarse_fn(t_oriented, norm_box=full_box, target_h=ch_s, target_w=cw_s)
    coarse_lin_in = apply_linear_tone_recovery_and_dehaze(
        coarse_frame * wb_gains,
        edits,
        spec=spec,
        veil_patch=veil_c,
        t_patch=t_c,
        veil_scale=veil_scale,
    )
    resolved_bh = bh_delta
    if resolved_bh is None and bh_delta_fn is not None and bloom_halation_active(edits):
        resolved_bh = bh_delta_fn()
    if resolved_bh is not None:
        bh_c = cv2.resize(resolved_bh, (cw_s, ch_s), interpolation=cv2.INTER_LINEAR)
        coarse_lin_in = np.maximum(coarse_lin_in + bh_c, np.float32(0.0))

    from bromidelab.pipeline.fast_lut import compute_clarity_coarse_luma

    luma_c = compute_clarity_coarse_luma(
        coarse_lin_in,
        spec,
        edits,
        mod_w,
        wgpu_backend=wgpu_backend,
    )
    luma_blur_c = None
    if wgpu_backend is not None:
        from bromidelab.adapters.gpu_clarity import try_clarity_gaussian_gpu

        luma_blur_c = try_clarity_gaussian_gpu(
            luma_c,
            sigma_eff,
            wgpu_backend=wgpu_backend,
            cancel=cancel,
        )
    if luma_blur_c is None:
        luma_blur_c = gaussian_filter(luma_c, sigma=sigma_eff, mode="reflect")
    return np.ascontiguousarray(luma_blur_c, dtype=np.float32)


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
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> np.ndarray:
    """Compute or retrieve 1/COARSE_BH_SCALE global bloom/halation delta for the level frame."""
    bh_key = _make_bh_key(
        photo_id=photo_id,
        src_fp_token=src_fp_token,
        level=level,
        flip_h=edits.flip_h,
        rotate_90=edits.rotate_90,
        edits=edits,
    )

    def _compute_bh() -> tuple[np.ndarray, int]:
        return compute_coarse_bh_delta(
            frame,
            edits=edits,
            spec=spec,
            wb_gains=wb_gains,
            veil_oriented=veil_oriented,
            t_oriented=t_oriented,
            veil_scale=veil_scale,
            ref_width=None,
            sample_coarse_fn=_sample_coarse_extent,
            wgpu_backend=wgpu_backend,
            cancel=cancel,
        )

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
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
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
        wgpu_backend=wgpu_backend,
        cancel=cancel,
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


def _get_or_compute_clarity_grid(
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
    tile_cache: TileIntermediateCache | None,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> tuple[np.ndarray, int, int]:
    """Compute or retrieve full-frame coarse clarity blur grid for the oriented level frame."""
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
        luma_blur_c = compute_coarse_clarity_grid(
            frame,
            edits=edits,
            spec=spec,
            mod_w=mod_w,
            wb_gains=wb_gains,
            veil_oriented=veil_oriented,
            t_oriented=t_oriented,
            veil_scale=veil_scale,
            ref_width=None,
            downsample_mode="stride",
            sample_coarse_fn=_sample_coarse_extent,
            bh_delta_fn=lambda: _get_or_compute_bh_delta(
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
                wgpu_backend=wgpu_backend,
                cancel=cancel,
            ),
            wgpu_backend=wgpu_backend,
            cancel=cancel,
        )
        return luma_blur_c, h, w

    if tile_cache is not None:
        return tile_cache.get_or_compute_clarity(clar_key, _compute_clarity)
    return _compute_clarity()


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
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> tuple[np.ndarray, int, int]:
    """Compute or retrieve full-frame coarse clarity blur grid and sample tile [x0:x1, y0:y1]."""
    luma_blur_c, full_h, full_w = _get_or_compute_clarity_grid(
        frame,
        photo_id=photo_id,
        src_fp_token=src_fp_token,
        level=level,
        edits=edits,
        spec=spec,
        mod_w=mod_w,
        wb_gains=wb_gains,
        veil_oriented=veil_oriented,
        t_oriented=t_oriented,
        veil_scale=veil_scale,
        tile_cache=tile_cache,
        wgpu_backend=wgpu_backend,
        cancel=cancel,
    )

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


def _make_lin_core_key(
    *,
    photo_id: str,
    src_fp_token: str,
    level: int,
    flip_h: bool,
    norm_rot90: int,
    tile_size: int,
    tx: int,
    ty: int,
    wb_gains: np.ndarray,
    mod_w: float,
    edits: Any,
) -> tuple[Any, ...]:
    """Checkpoint key for trimmed linear core tile after NR/EV/WB/tone/dehaze/sharpen."""
    return (
        photo_id,
        src_fp_token,
        get_stocks_content_hash(),
        str(edits.stock_id),
        str(edits.scanner_id or ""),
        int(level),
        bool(flip_h),
        int(norm_rot90),
        int(tile_size),
        int(tx),
        int(ty),
        round(float(edits.chroma_nr), 4),
        round(float(edits.luma_nr), 4),
        (
            round(float(wb_gains[0]), 6),
            round(float(wb_gains[1]), 6),
            round(float(wb_gains[2]), 6),
        ),
        round(float(edits.highlights), 4),
        round(float(edits.shadows), 4),
        round(float(edits.whites), 4),
        round(float(mod_w), 4),
        round(float(edits.dehaze), 4),
        round(float(edits.sharpening), 4),
    )


def _make_post_optics_key(lin_core_key: tuple[Any, ...], edits: Any) -> tuple[Any, ...]:
    """Checkpoint key for linear core tile after global bloom/halation delta."""
    return lin_core_key + (
        round(float(edits.bloom), 4),
        round(float(edits.bloom_radius), 4),
        round(float(edits.halation), 4),
        round(float(edits.halation_threshold), 4),
        round(float(edits.halation_spread), 4),
    )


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
    render_backend: Any = None,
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
    mod_w = film_base_weight(edits, spec)
    noise_sigma = float(analysis.noise_sigma)
    src_fp_token = job.source_fp.token()
    stage_ms: dict[str, float] = {
        "roi_quality": 0.0,
        "denoise": 0.0,
        "tone_color": 0.0,
        "optics": 0.0,
        "film_sim": 0.0,
        "encode": 0.0,
    }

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
        wgpu_backend=render_backend,
        cancel=cancel,
    )
    h, w = int(frame.shape[0]), int(frame.shape[1])
    x0, y0, x1, y1 = compute_tile_bounds(w, h, tile.tx, tile.ty, tile.tile_size)
    tw, th = x1 - x0, y1 - y0
    sx0 = max(0, x0 - SHARP_HALO)
    sy0 = max(0, y0 - SHARP_HALO)
    sx1 = min(w, x1 + SHARP_HALO)
    sy1 = min(h, y1 + SHARP_HALO)
    cy0 = y0 - sy0
    cx0 = x0 - sx0
    actual_roi_box = (
        float(x0) / float(w),
        float(y0) / float(h),
        float(x1) / float(w),
        float(y1) / float(h),
    )

    wb_gains = compute_wb_exposure_gains(spec, edits)
    veil_scale = float(np.min(wb_gains))
    has_bh = bloom_halation_active(edits)
    lin_core_key = _make_lin_core_key(
        photo_id=job.photo_id,
        src_fp_token=src_fp_token,
        level=tile.level,
        flip_h=edits.flip_h,
        norm_rot90=norm_rot90,
        tile_size=tile.tile_size,
        tx=tile.tx,
        ty=tile.ty,
        wb_gains=wb_gains,
        mod_w=mod_w,
        edits=edits,
    )
    post_optics_key = _make_post_optics_key(lin_core_key, edits)

    needs_dehaze_maps = (
        abs(edits.dehaze) > 1e-3 or has_bh or abs(effective_clarity(edits, spec)) >= 1e-3
    )
    veil_oriented = (
        _orient_2d_or_3d(analysis.dehaze_veil, edits.flip_h, edits.rotate_90)
        if (needs_dehaze_maps and analysis.dehaze_veil is not None)
        else None
    )
    t_oriented = (
        _orient_2d_or_3d(analysis.dehaze_t_coarse, edits.flip_h, edits.rotate_90)
        if (needs_dehaze_maps and analysis.dehaze_t_coarse is not None)
        else None
    )
    stage_ms["roi_quality"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Optional fused WebGPU (wgpu) Island C path ----
    has_clarity = abs(effective_clarity(edits, spec)) > 1e-3
    chroma_sigmas: tuple[float, float] | None = None

    def _get_chroma_sigmas() -> tuple[float, float] | None:
        nonlocal chroma_sigmas
        if chroma_sigmas is None and edits.chroma_nr > 1e-3:
            from bromidelab.adapters.gpu_wavelets import estimate_chroma_sigmas

            chroma_sigmas = estimate_chroma_sigmas(
                decoded.linear_rec2020, noise_sigma=noise_sigma
            )
        return chroma_sigmas

    dn_s: np.ndarray | None = None
    if (
        render_backend is not None
        and job.compute.render_backend != "cpu"
        and getattr(render_backend, "is_available", lambda: False)()
    ):
        has_nr = edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3
        vram_hit = bool(
            getattr(render_backend, "has_checkpoint", lambda *a, **kw: False)(
                lin_core_key, post_optics_key, has_bh=has_bh
            )
        )

        def _compute_dn_s() -> np.ndarray:
            nonlocal dn_s
            if dn_s is not None:
                return dn_s
            if has_nr:
                dn_ref = _TILE_COMPILER.engines[0].run(
                    FrameRef(location="cpu", data=frame, shape=frame.shape, stage="input"),
                    edits,
                    TileCtx(
                        job=job,
                        spec=spec,
                        mod_w=mod_w,
                        noise_sigma=noise_sigma,
                        is_proxy=is_proxy,
                        frame=frame,
                        h=h,
                        w=w,
                        x0=x0,
                        y0=y0,
                        x1=x1,
                        y1=y1,
                        sx0=sx0,
                        sy0=sy0,
                        sx1=sx1,
                        sy1=sy1,
                        cx0=cx0,
                        cy0=cy0,
                        th=th,
                        tw=tw,
                        norm_rot90=norm_rot90,
                        src_fp_token=src_fp_token,
                        wb_gains=wb_gains,
                        veil_oriented=veil_oriented,
                        t_oriented=t_oriented,
                        veil_scale=veil_scale,
                        tile_cache=tile_cache,
                        denoiser=active_denoiser,
                        codec=active_codec,
                        cancel=cancel,
                        on_progress=on_progress,
                        stage_ms=stage_ms,
                        render_backend=render_backend,
                        lin_core_key=lin_core_key,
                        post_optics_key=post_optics_key,
                        chroma_sigmas=_get_chroma_sigmas(),
                    ),
                )
                dn_s = dn_ref.data
            else:
                t_dn = time.perf_counter()
                _check_cancel(cancel, "denoise")
                _emit_progress(on_progress, 0.30, "denoise")
                dn_s = np.ascontiguousarray(frame[sy0:sy1, sx0:sx1], dtype=np.float32)
                stage_ms["denoise"] = (time.perf_counter() - t_dn) * 1000.0
            return dn_s

        if not vram_hit:
            dn_s = _compute_dn_s()

        _check_cancel(cancel, "film_sim")
        _emit_progress(on_progress, 0.78, "film_sim")
        bh_key = (
            _make_bh_key(
                photo_id=job.photo_id,
                src_fp_token=src_fp_token,
                level=tile.level,
                flip_h=edits.flip_h,
                rotate_90=norm_rot90,
                edits=edits,
            )
            if has_bh
            else None
        )
        clarity_key = (
            _make_clarity_key(
                photo_id=job.photo_id,
                src_fp_token=src_fp_token,
                level=tile.level,
                flip_h=edits.flip_h,
                rotate_90=norm_rot90,
                edits=edits,
            )
            if has_clarity
            else None
        )
        clarity_grid_fn = (
            (
                lambda: _get_or_compute_clarity_grid(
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
                    tile_cache=tile_cache,
                    wgpu_backend=render_backend,
                    cancel=cancel,
                )
            )
            if has_clarity
            else None
        )
        t_gpu = time.perf_counter()
        bgra_kwargs = dict(
            photo_id=job.photo_id,
            dn_s=dn_s,
            dn_s_fn=_compute_dn_s if vram_hit else None,
            lin_core_key=lin_core_key,
            post_optics_key=post_optics_key,
            spec=spec,
            edits=edits,
            mod_w=mod_w,
            noise_sigma=noise_sigma * max(1.0, float(np.mean(wb_gains))),
            is_proxy=is_proxy,
            wb_gains=wb_gains,
            veil_oriented=veil_oriented,
            t_oriented=t_oriented,
            veil_scale=veil_scale,
            bh_key=bh_key,
            bh_delta_fn=lambda: _get_or_compute_bh_delta(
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
                tile_cache=tile_cache,
                wgpu_backend=render_backend,
                cancel=cancel,
            ),
            full_w=w,
            full_h=h,
            sx0=sx0,
            sy0=sy0,
            sx1=sx1,
            sy1=sy1,
            x0=x0,
            y0=y0,
            cx0=cx0,
            cy0=cy0,
            tw=tw,
            th=th,
            src_fp_token=src_fp_token,
            flip_h=bool(edits.flip_h),
            norm_rot90=norm_rot90,
            clarity_key=clarity_key,
            clarity_grid_fn=clarity_grid_fn,
        )
        encode_bgra_fn = (
            getattr(active_codec, "encode_bgra_jpeg", None)
            if job.fmt.lower() in ("jpg", "jpeg")
            else None
        )
        render_bgra_fn = getattr(render_backend, "render_tile_bgra", None)
        if callable(encode_bgra_fn) and callable(render_bgra_fn):
            supports_coalesce = False
            try:
                supports_coalesce = "batch_coalesce" in inspect.signature(render_bgra_fn).parameters
            except (TypeError, ValueError):
                supports_coalesce = False
            if supports_coalesce:
                bgra = render_bgra_fn(consume_fn=None, batch_coalesce=True, **bgra_kwargs)
            else:
                bgra = render_bgra_fn(consume_fn=None, **bgra_kwargs)
            if bgra is not None:
                stage_ms["film_sim"] = (time.perf_counter() - t_gpu) * 1000.0
                t_enc = time.perf_counter()
                _check_cancel(cancel, "encode")
                _emit_progress(on_progress, 0.94, "encode")
                enc_res = None if float(getattr(edits, "grain_density", 0.0) or 0.0) > 1e-4 else encode_bgra_fn(bgra, quality=job.fmt_quality)
                if enc_res is not None:
                    encoded_bytes, mime, enc_w, enc_h = enc_res
                else:
                    tile_rgb = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
                    if float(getattr(edits, "grain_density", 0.0) or 0.0) > 1e-4:
                        tile_rgb = apply_film_grain(tile_rgb, edits, uv_box=actual_roi_box, full_dims=(native_w, native_h))
                    encoded_bytes, mime, enc_w, enc_h = active_codec.encode(
                        tile_rgb,
                        fmt=job.fmt,
                        quality=job.fmt_quality,
                        exif_bytes=None,
                        max_edge=None,
                    )
                stage_ms["encode"] = (time.perf_counter() - t_enc) * 1000.0
                stage_ms = {k: round(float(v), 2) for k, v in stage_ms.items()}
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
        else:
            tile_u8 = render_backend.render_tile_u8(**bgra_kwargs)
            if tile_u8 is not None:
                stage_ms["film_sim"] = (time.perf_counter() - t_gpu) * 1000.0
                t_enc = time.perf_counter()
                _check_cancel(cancel, "encode")
                _emit_progress(on_progress, 0.94, "encode")
                if float(getattr(edits, "grain_density", 0.0) or 0.0) > 1e-4:
                    tile_u8 = apply_film_grain(tile_u8, edits, uv_box=actual_roi_box, full_dims=(native_w, native_h))
                encoded_bytes, mime, enc_w, enc_h = active_codec.encode(
                    tile_u8,
                    fmt=job.fmt,
                    quality=job.fmt_quality,
                    exif_bytes=None,
                    max_edge=None,
                )
                stage_ms["encode"] = (time.perf_counter() - t_enc) * 1000.0
                stage_ms = {k: round(float(v), 2) for k, v in stage_ms.items()}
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

    # ---- Selective ROI checkpoint resume (deepest-first: post_optics -> lin_core -> start) ----
    expected_core_shape = (th, tw, 3)
    resume_from: CheckpointName = "none"
    initial_frame: FrameRef | None = None

    if tile_cache is not None:
        if has_bh:
            cached_po = tile_cache.get_post_optics(
                post_optics_key, expected_shape=expected_core_shape
            )
            if cached_po is not None:
                resume_from = "post_optics"
                initial_frame = FrameRef(
                    location="cpu",
                    data=cached_po,
                    shape=cached_po.shape,
                    stage="optics_apply",
                )
        if initial_frame is None:
            cached_lc = tile_cache.get_lin_core(
                lin_core_key, expected_shape=expected_core_shape
            )
            if cached_lc is not None:
                resume_from = "lin_core"
                initial_frame = FrameRef(
                    location="cpu",
                    data=cached_lc,
                    shape=cached_lc.shape,
                    stage="sharpen",
                )

    if initial_frame is None:
        has_nr = edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3
        if has_nr and dn_s is not None and tile_cache is None:
            resume_from = "post_dn"
            initial_frame = FrameRef(
                location="cpu", data=dn_s, shape=dn_s.shape, stage="wavelet_nr"
            )
        elif has_nr:
            initial_frame = FrameRef(
                location="cpu", data=frame, shape=frame.shape, stage="input"
            )
        else:
            t_dn = time.perf_counter()
            _check_cancel(cancel, "denoise")
            _emit_progress(on_progress, 0.30, "denoise")
            dn_s = np.ascontiguousarray(frame[sy0:sy1, sx0:sx1], dtype=np.float32)
            stage_ms["denoise"] = (time.perf_counter() - t_dn) * 1000.0
            initial_frame = FrameRef(
                location="cpu", data=dn_s, shape=dn_s.shape, stage="wavelet_nr"
            )

    ctx = TileCtx(
        job=job,
        spec=spec,
        mod_w=mod_w,
        noise_sigma=noise_sigma,
        is_proxy=is_proxy,
        frame=frame,
        h=h,
        w=w,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        sx0=sx0,
        sy0=sy0,
        sx1=sx1,
        sy1=sy1,
        cx0=cx0,
        cy0=cy0,
        th=th,
        tw=tw,
        norm_rot90=norm_rot90,
        src_fp_token=src_fp_token,
        wb_gains=wb_gains,
        veil_oriented=veil_oriented,
        t_oriented=t_oriented,
        veil_scale=veil_scale,
        tile_cache=tile_cache,
        denoiser=active_denoiser,
        codec=active_codec,
        cancel=cancel,
        on_progress=on_progress,
        stage_ms=stage_ms,
        render_backend=render_backend,
        lin_core_key=lin_core_key,
        post_optics_key=post_optics_key,
        chroma_sigmas=_get_chroma_sigmas() if (resume_from == "none" and has_nr) else None,
    )

    out_ref = _TILE_COMPILER.execute(
        initial_frame, edits, ctx, resume_from=resume_from
    )
    encoded_bytes, mime, enc_w, enc_h = out_ref.data
    stage_ms = {k: round(float(v), 2) for k, v in ctx.stage_ms.items()}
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
