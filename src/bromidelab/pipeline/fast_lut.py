"""Fused 1D sqrt-shaper + 33^3 Pillow Color3DLUT film simulation fast path."""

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
    apply_stock_channel_mix,
    rec2020_to_soft_srgb_linear,
)

__all__ = ["fast_film_sim"]

_LUT1D_SIZE = 4096
_LUT3D_SIZE = 33
_LUT_MAX_LIN = np.float32(32.0)
_SHAPER_HALF = np.float32(0.5)
_CACHE_MAX = 16

_CACHE_LOCK = threading.Lock()
_LUT_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, ImageFilter.Color3DLUT]] = OrderedDict()


def _q4(val: float) -> float:
    return round(float(val), 4)


def _make_cache_key(
    spec: FilmStockSpec, edits: EditParams, modern_w: float
) -> tuple[Any, ...]:
    """Build cache key covering every parameter affecting hd_curve, tone_presence (no clarity), and grading."""
    curve_key = tuple((_q4(x), _q4(y)) for x, y in edits.curve_points)
    hsl_key = tuple(
        (_q4(edits.hsl[b].hue), _q4(edits.hsl[b].sat), _q4(edits.hsl[b].lum))
        for b in HSL_BANDS
    )
    return (
        spec.stock_id,
        _q4(edits.stock_strength),
        bool(edits.modern_film),
        _q4(modern_w),
        _q4(edits.contrast),
        _q4(edits.highlights),
        _q4(edits.shadows),
        _q4(edits.whites),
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


def _bake_luts(
    spec: FilmStockSpec, edits: EditParams, modern_w: float
) -> tuple[np.ndarray, ImageFilter.Color3DLUT]:
    """Bake 4096-entry float32 per-channel 1D LUT + 33^3 Pillow Color3DLUT."""
    # 1D sqrt shaper: u = sqrt(x / (x + 0.5)), inverse x = 0.5 * u^2 / (1 - u^2) capped at 32.0.
    u = np.linspace(0.0, 1.0, _LUT1D_SIZE, dtype=np.float32)
    u2 = u * u
    denom = np.maximum(np.float32(1.0) - u2, np.float32(1e-7))
    x = np.minimum(_SHAPER_HALF * u2 / denom, _LUT_MAX_LIN)
    grid_lin = np.repeat(x[:, None, None], 3, axis=2)  # (4096, 1, 3)

    hd_out = apply_hd_tone_curve(grid_lin, spec, edits.stock_strength, modern_w=modern_w)
    toned_out = apply_display_tone_presence(
        hd_out,
        edits,
        clarity_coarse=None,
        strip_y0=0,
    )
    lut1d = np.ascontiguousarray(
        np.clip(np.nan_to_num(toned_out[:, 0, :], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0),
        dtype=np.float32,
    )
    lut1d.setflags(write=False)

    # 3D Color3DLUT on 33^3 grid (Pillow expects B-major, G-mid, R-inner ordering).
    ax = np.linspace(0.0, 1.0, _LUT3D_SIZE, dtype=np.float32)
    r_g, g_g, b_g = np.meshgrid(ax, ax, ax, indexing="ij")
    grid_3d = np.stack([r_g, g_g, b_g], axis=-1).astype(np.float32)
    graded = apply_color_and_grading(
        grid_3d.reshape(_LUT3D_SIZE, _LUT3D_SIZE * _LUT3D_SIZE, 3),
        spec,
        edits,
    ).reshape(_LUT3D_SIZE, _LUT3D_SIZE, _LUT3D_SIZE, 3)
    graded = np.clip(np.nan_to_num(graded, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    table = np.transpose(graded, (2, 1, 0, 3)).reshape(-1).tolist()
    pil_lut3d = ImageFilter.Color3DLUT(_LUT3D_SIZE, table, channels=3, target_mode="RGB")
    return lut1d, pil_lut3d


def _get_luts(
    spec: FilmStockSpec, edits: EditParams, modern_w: float
) -> tuple[np.ndarray, ImageFilter.Color3DLUT]:
    key = _make_cache_key(spec, edits, modern_w)
    with _CACHE_LOCK:
        cached = _LUT_CACHE.get(key)
        if cached is not None:
            _LUT_CACHE.move_to_end(key)
            return cached
    pair = _bake_luts(spec, edits, modern_w)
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
    modern_w: float,
) -> np.ndarray:
    """Fast LUT-fused Stage 6 photochemical pass returning C-contiguous uint8 (H, W, 3).

    Only call when ``abs(edits.clarity) < 1e-3`` (clarity is spatial and not representable
    in a pointwise 1D/3D LUT). Highlights above 32.0 clamp gracefully without NaN/Inf.
    """
    lut1d, pil_lut3d = _get_luts(spec, edits, modern_w)
    srgb_lin = apply_stock_channel_mix(
        rec2020_to_soft_srgb_linear(patch_lin), spec, edits.stock_strength
    )

    h, w, _ = srgb_lin.shape
    toned_u8 = np.empty((h, w, 3), dtype=np.uint8)
    max_idx_f = np.float32(_LUT1D_SIZE - 1)
    max_idx_i = _LUT1D_SIZE - 1

    for c in range(3):
        pos_c = np.clip(
            np.nan_to_num(srgb_lin[..., c], nan=0.0, posinf=32.0, neginf=0.0),
            np.float32(0.0),
            _LUT_MAX_LIN,
        )
        u_c = np.sqrt(pos_c / (pos_c + _SHAPER_HALF))
        idx_f = u_c * max_idx_f
        idx0 = idx_f.astype(np.int32)
        idx1 = np.minimum(idx0 + 1, max_idx_i)
        frac = idx_f - idx0
        lut_c = lut1d[:, c]
        val = lut_c[idx0] * (np.float32(1.0) - frac) + lut_c[idx1] * frac
        toned_u8[..., c] = np.clip(
            val * np.float32(255.0) + np.float32(0.5),
            0.0,
            255.0,
        ).astype(np.uint8)

    im = Image.fromarray(toned_u8, mode="RGB")
    graded_im: Image.Image | None = None
    try:
        graded_im = im.filter(pil_lut3d)
        return np.ascontiguousarray(np.asarray(graded_im, dtype=np.uint8))
    finally:
        if graded_im is not None:
            graded_im.close()
        im.close()
