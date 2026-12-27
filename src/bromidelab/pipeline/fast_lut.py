"""Fused 1D sqrt-shaper + 17^3 Pillow Color3DLUT film simulation fast path."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from bromidelab.models import HSL_BANDS, EditParams, FilmStockSpec
from bromidelab.pipeline.kernels import (
    apply_color_and_grading,
    apply_display_tone_presence,
    apply_hd_tone_curve,
    rec2020_to_srgb_with_mix,
)

__all__ = ["fast_film_sim", "get_float_luts"]

_LUT1D_SIZE = 4096
_LUT3D_SIZE = 17
_LUT_MAX_LIN = np.float32(32.0)
_SHAPER_HALF = np.float32(0.5)
_CACHE_MAX = 16

_CACHE_LOCK = threading.Lock()
_LUT_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, ImageFilter.Color3DLUT]] = OrderedDict()
_FLOAT_LUT_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = OrderedDict()


def _q4(val: float) -> float:
    return round(float(val), 4)


def _make_cache_key(
    spec: FilmStockSpec, edits: EditParams, film_base_w: float
) -> tuple[Any, ...]:
    """Build cache key covering parameters affecting hd_curve, tone_presence (no clarity), and grading.

    Excludes highlights, shadows, and whites because they apply in the linear recovery stage.
    """
    curve_key = tuple(
        tuple((_q4(x), _q4(y)) for x, y in pts)
        for pts in (
            edits.curve_points,
            edits.curve_points_r,
            edits.curve_points_g,
            edits.curve_points_b,
        )
    )
    hsl_key = tuple(
        (_q4(edits.hsl[b].hue), _q4(edits.hsl[b].sat), _q4(edits.hsl[b].lum))
        for b in HSL_BANDS
    )
    return (
        spec.stock_id,
        _q4(edits.stock_strength),
        str(edits.film_mode),
        _q4(film_base_w),
        _q4(edits.contrast),
        _q4(edits.blacks),
        curve_key,
        _q4(edits.vibrance),
        _q4(edits.saturation),
        hsl_key,
        _q4(edits.grade_shadows_hue),
        _q4(edits.grade_shadows_sat),
        _q4(edits.grade_midtones_hue),
        _q4(edits.grade_midtones_sat),
        _q4(edits.grade_highlights_hue),
        _q4(edits.grade_highlights_sat),
        _q4(edits.grade_balance),
        bool(spec.is_monochrome),
    )


def _bake_float_luts(
    spec: FilmStockSpec, edits: EditParams, film_base_w: float
) -> tuple[np.ndarray, np.ndarray]:
    """Bake read-only float32 vec4-aligned 1D (4096, 4) and 3D (17, 17, 17, 4) LUTs.

    The 3D LUT uses Pillow Color3DLUT ordering: B-major, G-mid, R-inner (axis order B, G, R, C).
    """
    # 1D sqrt shaper: u = sqrt(x / (x + 0.5)), inverse x = 0.5 * u^2 / (1 - u^2) capped at 32.0.
    u = np.linspace(0.0, 1.0, _LUT1D_SIZE, dtype=np.float32)
    u2 = u * u
    denom = np.maximum(np.float32(1.0) - u2, np.float32(1e-7))
    x = np.minimum(_SHAPER_HALF * u2 / denom, _LUT_MAX_LIN)
    grid_lin = np.repeat(x[:, None, None], 3, axis=2)  # (4096, 1, 3)

    hd_out = apply_hd_tone_curve(grid_lin, spec, edits.stock_strength, film_base_w=film_base_w)
    toned_out = apply_display_tone_presence(
        hd_out,
        edits,
        clarity_coarse=None,
        strip_y0=0,
    )
    lut1d_rgb = np.clip(
        np.nan_to_num(toned_out[:, 0, :], nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    ).astype(np.float32)
    lut1d_f32 = np.zeros((_LUT1D_SIZE, 4), dtype=np.float32)
    lut1d_f32[:, :3] = lut1d_rgb
    lut1d_f32.setflags(write=False)

    # 3D LUT on 17^3 grid (Pillow expects B-major, G-mid, R-inner ordering).
    ax = np.linspace(0.0, 1.0, _LUT3D_SIZE, dtype=np.float32)
    r_g, g_g, b_g = np.meshgrid(ax, ax, ax, indexing="ij")
    grid_3d = np.stack([r_g, g_g, b_g], axis=-1).astype(np.float32)
    graded = apply_color_and_grading(
        grid_3d.reshape(_LUT3D_SIZE, _LUT3D_SIZE * _LUT3D_SIZE, 3),
        spec,
        edits,
    ).reshape(_LUT3D_SIZE, _LUT3D_SIZE, _LUT3D_SIZE, 3)
    graded = np.clip(
        np.nan_to_num(graded, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0
    ).astype(np.float32)
    graded_bgr = np.transpose(graded, (2, 1, 0, 3))
    lut3d_f32 = np.zeros((_LUT3D_SIZE, _LUT3D_SIZE, _LUT3D_SIZE, 4), dtype=np.float32)
    lut3d_f32[..., :3] = graded_bgr
    lut3d_f32.setflags(write=False)
    return lut1d_f32, lut3d_f32


def get_float_luts(
    spec: FilmStockSpec, edits: EditParams, film_base_w: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached read-only float32 (lut1d_4096x4, lut3d_17x17x17x4) LUTs for GPU shaders."""
    key = _make_cache_key(spec, edits, film_base_w)
    with _CACHE_LOCK:
        cached = _FLOAT_LUT_CACHE.get(key)
        if cached is not None:
            _FLOAT_LUT_CACHE.move_to_end(key)
            return cached
    pair = _bake_float_luts(spec, edits, film_base_w)
    with _CACHE_LOCK:
        _FLOAT_LUT_CACHE[key] = pair
        _FLOAT_LUT_CACHE.move_to_end(key)
        while len(_FLOAT_LUT_CACHE) > _CACHE_MAX:
            _FLOAT_LUT_CACHE.popitem(last=False)
    return pair


def _bake_luts(
    spec: FilmStockSpec, edits: EditParams, film_base_w: float
) -> tuple[np.ndarray, ImageFilter.Color3DLUT]:
    """Bake 4096-entry uint8 per-channel 1D LUT + 17^3 Pillow Color3DLUT."""
    lut1d_f32, lut3d_f32 = _bake_float_luts(spec, edits, film_base_w)
    lut1d_u8 = np.ascontiguousarray(
        np.clip(lut1d_f32[:, :3] * np.float32(255.0) + np.float32(0.5), 0.0, 255.0),
        dtype=np.uint8,
    )
    lut1d_u8.setflags(write=False)
    table = lut3d_f32[..., :3].reshape(-1).tolist()
    pil_lut3d = ImageFilter.Color3DLUT(_LUT3D_SIZE, table, channels=3, target_mode="RGB")
    return lut1d_u8, pil_lut3d


def _get_luts(
    spec: FilmStockSpec, edits: EditParams, film_base_w: float
) -> tuple[np.ndarray, ImageFilter.Color3DLUT]:
    key = _make_cache_key(spec, edits, film_base_w)
    with _CACHE_LOCK:
        cached = _LUT_CACHE.get(key)
        if cached is not None:
            _LUT_CACHE.move_to_end(key)
            return cached
    pair = _bake_luts(spec, edits, film_base_w)
    with _CACHE_LOCK:
        _LUT_CACHE[key] = pair
        _LUT_CACHE.move_to_end(key)
        while len(_LUT_CACHE) > _CACHE_MAX:
            _LUT_CACHE.popitem(last=False)
    return pair


def fast_film_sim(
    patch_lin: np.ndarray,
    spec: FilmStockSpec,
    edits: EditParams,
    *,
    film_base_w: float,
) -> np.ndarray:
    """Fast LUT-fused Stage 6 photochemical pass returning C-contiguous uint8 (H, W, 3).

    Only call when ``abs(edits.clarity) < 1e-3`` (clarity is spatial and not representable
    in a pointwise 1D/3D LUT). Highlights above 32.0 clamp gracefully without NaN/Inf.
    """
    lut1d_u8, pil_lut3d = _get_luts(spec, edits, film_base_w)
    srgb_lin = rec2020_to_srgb_with_mix(patch_lin, spec, edits.stock_strength)

    pos = np.maximum(
        np.nan_to_num(srgb_lin, nan=0.0, posinf=32.0, neginf=0.0),
        np.float32(0.0),
    )
    u = pos / (pos + _SHAPER_HALF)
    np.sqrt(u, out=u)
    idx = np.rint(u * np.float32(4095.0)).astype(np.int32)
    np.minimum(idx, 4095, out=idx)
    u8 = np.empty(pos.shape, dtype=np.uint8)
    u8[..., 0] = lut1d_u8[idx[..., 0], 0]
    u8[..., 1] = lut1d_u8[idx[..., 1], 1]
    u8[..., 2] = lut1d_u8[idx[..., 2], 2]

    im = Image.fromarray(u8, mode="RGB")
    graded_im: Image.Image | None = None
    try:
        graded_im = im.filter(pil_lut3d)
        return np.ascontiguousarray(np.asarray(graded_im, dtype=np.uint8))
    finally:
        if graded_im is not None:
            graded_im.close()
        im.close()
