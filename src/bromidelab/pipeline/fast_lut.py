"""Fused 1D sqrt-shaper + 17^3 Pillow Color3DLUT film simulation fast path."""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from bromidelab.models import (
    HSL_BANDS,
    EditParams,
    FilmStockSpec,
    ScannerSpec,
    get_curve_domain,
    get_film_base_profile,
    get_scanner_spec,
    get_stock_spec,
    get_stocks_content_hash,
    register_reload_hook,
    resolve_scanner_id,
)
from bromidelab.pipeline.kernels import (
    _oklab_to_srgb_display,
    _smoothstep,
    _srgb_display_to_oklab,
    apply_color_and_grading,
    apply_display_tone_presence,
    apply_hd_tone_curve,
    apply_stock_channel_mix,
    effective_clarity,
    film_base_weight,
    rec2020_to_soft_srgb_linear,
    rec2020_to_srgb_with_mix,
)

__all__ = [
    "apply_clarity_luma_blend",
    "clear_lut_caches",
    "compute_clarity_coarse_luma",
    "fast_film_sim",
    "get_float_luts",
    "sample_physics_lut3d",
]

_LUT1D_SIZE = 4096
_LUT3D_SIZE = 17
_PHYSICS_LUT3D_SIZE = 33
_LUT_MAX_LIN = np.float32(32.0)
_SHAPER_HALF = np.float32(0.5)
_CACHE_MAX = 16

_CACHE_LOCK = threading.Lock()
_LUT_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, ImageFilter.Color3DLUT]] = OrderedDict()
_FLOAT_LUT_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = OrderedDict()
_PHYSICS_BASE_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = OrderedDict()
_NEUTRAL_PHYSICS_CACHE: dict[tuple[str, str], np.ndarray] = {}


def clear_lut_caches() -> None:
    """Clear cached 1D/3D film simulation LUTs (called on stock reload)."""
    with _CACHE_LOCK:
        _LUT_CACHE.clear()
        _FLOAT_LUT_CACHE.clear()
        _PHYSICS_BASE_CACHE.clear()
        _NEUTRAL_PHYSICS_CACHE.clear()


register_reload_hook(clear_lut_caches)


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
    resolved_sc = resolve_scanner_id(spec, edits.scanner_id)
    return (
        get_stocks_content_hash(),
        spec.stock_id,
        spec.engine,
        resolved_sc,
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
        _q4(edits.grade_shadows_lum),
        _q4(edits.grade_midtones_hue),
        _q4(edits.grade_midtones_sat),
        _q4(edits.grade_midtones_lum),
        _q4(edits.grade_highlights_hue),
        _q4(edits.grade_highlights_sat),
        _q4(edits.grade_highlights_lum),
        _q4(edits.grade_balance),
        _q4(edits.grade_blending),
        bool(spec.is_monochrome),
    )


def _linear_to_srgb_oetf(lin: np.ndarray) -> np.ndarray:
    x = np.clip(np.nan_to_num(lin, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def _linear_to_srgb_oetf_extended(lin: np.ndarray) -> np.ndarray:
    x = np.maximum(np.nan_to_num(lin, nan=0.0, posinf=16.0, neginf=0.0), 0.0)
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def _apply_film_base_shoulder(srgb: np.ndarray, knee: float) -> np.ndarray:
    """Smoothly compress extended HDR sRGB values above knee into [0, 1] without hard clipping."""
    k = np.float32(np.clip(knee, 0.25, 0.98))
    span = np.float32(max(1.0 - float(k), 1e-4))
    s = np.maximum(np.nan_to_num(srgb, nan=0.0, posinf=16.0, neginf=0.0), np.float32(0.0))
    d = np.maximum(s - k, np.float32(0.0))
    out = np.where(s > k, k + span * (d / (d + span)), s)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _physics_rec2020_grid(n: int = _PHYSICS_LUT3D_SIZE) -> np.ndarray:
    u = np.linspace(0.0, 1.0, n, dtype=np.float32)
    u2 = u * u
    denom = np.maximum(np.float32(1.0) - u2, np.float32(1e-7))
    ax = np.minimum(_SHAPER_HALF * u2 / denom, _LUT_MAX_LIN)
    r_g, g_g, b_g = np.meshgrid(ax, ax, ax, indexing="ij")
    return np.stack([r_g, g_g, b_g], axis=-1).astype(np.float32)


def _get_neutral_physics_grid(film_mode: str) -> np.ndarray:
    """Return cached 33^3 neutral Rec.2020 -> sRGB grid (with smooth shoulder in film_base)."""
    stocks_hash = get_stocks_content_hash()
    key = (stocks_hash, film_mode)
    with _CACHE_LOCK:
        cached = _NEUTRAL_PHYSICS_CACHE.get(key)
        if cached is not None:
            return cached

    n = _PHYSICS_LUT3D_SIZE
    grid_rec = _physics_rec2020_grid(n)
    neutral_spec = get_stock_spec("neutral")
    neutral_lin = rec2020_to_srgb_with_mix(grid_rec.reshape(n, n * n, 3), neutral_spec, 0.0)
    if film_mode == "film_base":
        neutral_srgb = _apply_film_base_shoulder(
            _linear_to_srgb_oetf_extended(neutral_lin),
            get_curve_domain().fb_knee_srgb,
        ).reshape(n, n, n, 3)
    else:
        neutral_srgb = _linear_to_srgb_oetf(neutral_lin).reshape(n, n, n, 3)
    neutral_srgb.setflags(write=False)
    with _CACHE_LOCK:
        _NEUTRAL_PHYSICS_CACHE[key] = neutral_srgb
    return neutral_srgb


def _apply_scanner_finish(
    srgb01: np.ndarray,
    sc: ScannerSpec,
    *,
    process: str,
    is_monochrome: bool,
) -> np.ndarray:
    """Apply scanner tonal curve (toe, mid-contrast, shoulder) and OKLab split-tint on display sRGB [0, 1]."""
    if sc.mode == "direct":
        return srgb01
    s = np.clip(np.nan_to_num(srgb01, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)

    toe_depth = float(sc.toe_depth)
    if toe_depth > 1e-6:
        s = np.clip(
            s - np.float32(toe_depth) * np.power(np.float32(1.0) - s, np.float32(2.6)) * (s * np.float32(3.5)),
            0.0,
            1.0,
        )
    elif toe_depth < -1e-6:
        lift = np.float32(-toe_depth)
        s = np.clip(lift + (np.float32(1.0) - lift) * s, 0.0, 1.0)

    mid_contrast = float((sc.tone_shift_for_non_neg or {}).get("contrast", 0.0))
    if abs(mid_contrast) > 1e-6 and (
        process in ("c41_negative", "cinema_negative", "neutral")
        or (sc.mode == "film_base" and process not in ("e6_reversal", "bw_panchromatic"))
    ):
        k = np.float32(2.0 ** (mid_contrast * 1.4))
        s_c = np.clip(s, np.float32(1e-5), np.float32(1.0 - 1e-5))
        sk = np.power(s_c, k)
        ok = np.power(np.float32(1.0) - s_c, k)
        s = np.clip(sk / np.maximum(sk + ok, np.float32(1e-6)), 0.0, 1.0)

    shoulder_soft = float(sc.shoulder_soft)
    if shoulder_soft > 1e-6:
        knee = np.float32(max(0.55, 1.0 - shoulder_soft * 1.4))
        denom = np.float32(max(1.0 - float(knee), 1e-4))
        s = np.clip(np.where(s > knee, knee + denom * np.tanh((s - knee) / denom), s), 0.0, 1.0)

    sh_a, sh_b = float(sc.shadow_tint_ab[0]), float(sc.shadow_tint_ab[1])
    hi_a, hi_b = float(sc.highlight_tint_ab[0]), float(sc.highlight_tint_ab[1])
    if is_monochrome:
        sh_a *= 0.35
        sh_b *= 0.35
        hi_a *= 0.35
        hi_b *= 0.35
    if abs(sh_a) > 1e-6 or abs(sh_b) > 1e-6 or abs(hi_a) > 1e-6 or abs(hi_b) > 1e-6:
        ok = _srgb_display_to_oklab(s)
        luma = np.clip(ok[..., 0], 0.0, 1.0)
        sh_w = np.power(np.clip(np.float32(1.0) - luma, 0.0, 1.0), np.float32(1.8))
        hi_w = np.power(luma, np.float32(1.8))
        ok[..., 1] = ok[..., 1] + np.float32(sh_a) * sh_w + np.float32(hi_a) * hi_w
        ok[..., 2] = ok[..., 2] + np.float32(sh_b) * sh_w + np.float32(hi_b) * hi_w
        s = _oklab_to_srgb_display(ok)

    return np.clip(np.nan_to_num(s, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


def _get_physics_base_grid(
    spec: FilmStockSpec,
    scanner_id: str | None,
    film_mode: str,
    *,
    wgpu_backend: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached (physics_srgb_33, neutral_srgb_33) both shaped (33, 33, 33, 3) float32 in R,G,B order."""
    cache_key = (get_stocks_content_hash(), spec.stock_id, scanner_id, film_mode)
    with _CACHE_LOCK:
        cached = _PHYSICS_BASE_CACHE.get(cache_key)
        if cached is not None:
            _PHYSICS_BASE_CACHE.move_to_end(cache_key)
            return cached

    n = _PHYSICS_LUT3D_SIZE
    grid_rec = _physics_rec2020_grid(n)
    neutral_srgb = _get_neutral_physics_grid(film_mode)

    proc = spec.process or "c41_negative"
    sc = get_scanner_spec(scanner_id)
    pp = spec.physics_params or {}

    is_direct = sc is not None and sc.mode in ("direct", "direct_scan")
    if is_direct:
        paper_blend = 0.0
    elif sc is not None and sc.mode == "film_base":
        paper_blend = float(sc.default_paper_blend)
    elif scanner_id == spec.default_scanner and "paper_blend" in pp:
        paper_blend = float(pp["paper_blend"])
    elif sc is not None:
        paper_blend = float(sc.default_paper_blend)
    else:
        paper_blend = float(pp.get("paper_blend", 0.0))

    gamma_mult = float(sc.gamma_mult) if sc is not None else 1.0
    shadow_add = float(sc.shadow_floor_add) if sc is not None else 0.0
    paper_gamma = float(pp.get("paper_gamma", 1.0)) * gamma_mult
    dmin_floor = float(pp.get("dmin_shadow_floor", 0.008)) + shadow_add

    tone_contrast = float(pp.get("tone_contrast", 0.0))
    black_lift = float(pp.get("black_lift", 0.0))
    warmth_b = float(pp.get("warmth_b", 0.0))
    if proc in ("e6_reversal", "bw_panchromatic") and sc is not None:
        ts = sc.tone_shift_for_non_neg or {}
        tone_contrast += float(ts.get("contrast", 0.0))
        black_lift += float(ts.get("black_lift", 0.0))
        warmth_b += float(ts.get("warmth_b", 0.0))

    from bromidelab.pipeline.physics_emulsion import EmulsionModel, PhysicsParams

    params = PhysicsParams(
        ev_offset=float(pp.get("ev_offset", 0.0)),
        wb_shift_r_log=float(pp.get("wb_shift_r_log", 0.0)),
        wb_shift_b_log=float(pp.get("wb_shift_b_log", 0.0)),
        dir_strength=float(pp.get("dir_strength", 0.0)),
        dir_green_to_red=float(pp.get("dir_green_to_red", 0.0)),
        paper_blend=paper_blend,
        paper_gamma=paper_gamma,
        neg_gamma_scale=float(pp.get("neg_gamma_scale", 1.0)),
        dmin_shadow_floor=dmin_floor,
        paper_name=scanner_id or "flat",
        tone_contrast=tone_contrast,
        black_lift=black_lift,
        warmth_b=warmth_b,
    )

    model = EmulsionModel.from_runtime_optics(
        spec.stock_id,
        scanner_id=scanner_id,
        process=proc,  # type: ignore[arg-type]
        bw_config=spec.bw_config,
    )
    use_film_base = film_mode == "film_base"
    phys_srgb = model.apply_linear_rec2020(
        grid_rec.reshape(n, n * n, 3),
        params,
        film_base=use_film_base,
        return_linear=False,
        backend="auto",
        wgpu_backend=wgpu_backend,
    )
    if use_film_base:
        phys_srgb = _apply_film_base_shoulder(
            phys_srgb, get_curve_domain().fb_knee_srgb
        ).reshape(n, n, n, 3)
    else:
        phys_srgb = np.clip(
            np.nan_to_num(phys_srgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0
        ).astype(np.float32).reshape(n, n, n, 3)
    if sc is not None:
        phys_srgb = _apply_scanner_finish(
            phys_srgb, sc, process=proc, is_monochrome=bool(spec.is_monochrome)
        )

    phys_srgb.setflags(write=False)
    pair = (phys_srgb, neutral_srgb)
    with _CACHE_LOCK:
        _PHYSICS_BASE_CACHE[cache_key] = pair
        _PHYSICS_BASE_CACHE.move_to_end(cache_key)
        while len(_PHYSICS_BASE_CACHE) > _CACHE_MAX:
            _PHYSICS_BASE_CACHE.popitem(last=False)
    return pair


def _bake_physics_float_luts(
    spec: FilmStockSpec,
    edits: EditParams,
    film_base_w: float,
    *,
    wgpu_backend: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bake 33^3 direct Rec.2020 -> sRGB float32 LUT (BGR-major) for physics emulsions."""
    del film_base_w
    from bromidelab.pipeline.physics_emulsion import EmulsionModel, PhysicsParams

    n = _PHYSICS_LUT3D_SIZE
    strength = np.float32(np.clip(edits.stock_strength, 0.0, 1.0))
    film_mode = str(edits.film_mode)
    if float(strength) <= 1e-6:
        mixed = _get_neutral_physics_grid(film_mode)
    else:
        scanner_id = resolve_scanner_id(spec, edits.scanner_id)
        phys_srgb, neutral_srgb = _get_physics_base_grid(
            spec, scanner_id, film_mode, wgpu_backend=wgpu_backend
        )
        mixed = neutral_srgb + (phys_srgb - neutral_srgb) * strength

    # Compose user edits ONLY using neutral_spec (avoid double-grading with legacy stock curves).
    neutral_spec = get_stock_spec("neutral")
    flat = mixed.reshape(n, n * n, 3)
    toned = apply_display_tone_presence(
        flat,
        edits,
        clarity_coarse=None,
        strip_y0=0,
        spec=neutral_spec,
    )
    graded = apply_color_and_grading(toned, neutral_spec, edits)
    graded = np.clip(
        np.nan_to_num(graded, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0
    ).astype(np.float32).reshape(n, n, n, 3)

    graded_bgr = np.transpose(graded, (2, 1, 0, 3))
    lut3d_f32 = np.zeros((n, n, n, 4), dtype=np.float32)
    lut3d_f32[..., :3] = graded_bgr
    lut3d_f32.setflags(write=False)

    # Identity 1D stub (WGSL skips 1D sampling when direct_rec2020_lut flag is 1.0).
    lut1d_f32 = np.zeros((_LUT1D_SIZE, 4), dtype=np.float32)
    lut1d_f32.setflags(write=False)
    return lut1d_f32, lut3d_f32


def apply_legacy_scanner_curve(
    grid_lin: np.ndarray,
    spec: FilmStockSpec,
    edits: EditParams,
    film_base_w: float,
    sc: Any | None,
) -> np.ndarray:
    """Apply legacy/neutral scanner linear pre-transform and H&D tone curve."""
    if sc is not None and sc.mode == "film_base":
        return apply_hd_tone_curve(grid_lin, spec, edits.stock_strength, film_base_w=1.0)
    if sc is not None and sc.mode == "optical_print":
        ts = sc.tone_shift_for_non_neg or {}
        tc = float(ts.get("contrast", 0.0))
        bl = float(ts.get("black_lift", 0.0))
        wb = float(ts.get("warmth_b", 0.0))
        x = np.maximum(grid_lin, np.float32(0.0))
        if tc != 0.0:
            g = np.float32(max(1.0 + tc, 0.05))
            x = np.float32(0.18) * np.power(np.maximum(x / np.float32(0.18), np.float32(0.0)), g)
        if bl != 0.0:
            blf = np.float32(np.clip(bl, 0.0, 0.5))
            x = blf + (np.float32(1.0) - blf) * x
        if wb != 0.0:
            x = np.maximum(
                x * np.array([1.0 + wb, 1.0, 1.0 - wb], dtype=np.float32)[None, None, :],
                np.float32(0.0),
            )
        return apply_hd_tone_curve(x, spec, edits.stock_strength, film_base_w=film_base_w)
    return apply_hd_tone_curve(grid_lin, spec, edits.stock_strength, film_base_w=film_base_w)


def apply_legacy_scanner_tone(arr: np.ndarray, sc: Any | None) -> np.ndarray:
    """Apply legacy/neutral scanner toe lift/depth and shoulder rolloff in display domain."""
    if sc is None or sc.mode == "direct":
        return arr
    out = arr
    toe_depth = float(sc.toe_depth)
    if toe_depth > 1e-6:
        out = np.clip(
            out
            - np.float32(toe_depth)
            * np.power(np.float32(1.0) - out, np.float32(2.6))
            * (out * np.float32(3.5)),
            0.0,
            1.0,
        )
    elif toe_depth < -1e-6:
        lift = np.float32(-toe_depth)
        out = np.clip(lift + (np.float32(1.0) - lift) * out, 0.0, 1.0)
    shoulder_soft = float(sc.shoulder_soft)
    if shoulder_soft > 1e-6:
        knee = np.float32(max(0.55, 1.0 - shoulder_soft * 1.4))
        denom = np.float32(max(1.0 - float(knee), 1e-4))
        out = np.clip(
            np.where(out > knee, knee + denom * np.tanh((out - knee) / denom), out),
            0.0,
            1.0,
        )
    return out


def apply_legacy_scanner_tint(arr: np.ndarray, sc: Any | None, is_monochrome: bool) -> np.ndarray:
    """Apply legacy/neutral scanner shadow/highlight OKLab tints."""
    if sc is None or sc.mode == "direct":
        return arr
    sh_a, sh_b = float(sc.shadow_tint_ab[0]), float(sc.shadow_tint_ab[1])
    hi_a, hi_b = float(sc.highlight_tint_ab[0]), float(sc.highlight_tint_ab[1])
    if is_monochrome:
        sh_a *= 0.35
        sh_b *= 0.35
        hi_a *= 0.35
        hi_b *= 0.35
    if abs(sh_a) <= 1e-6 and abs(sh_b) <= 1e-6 and abs(hi_a) <= 1e-6 and abs(hi_b) <= 1e-6:
        return arr
    ok = _srgb_display_to_oklab(arr)
    luma = np.clip(ok[..., 0], 0.0, 1.0)
    sh_w = np.power(np.clip(np.float32(1.0) - luma, 0.0, 1.0), np.float32(1.8))
    hi_w = np.power(luma, np.float32(1.8))
    ok[..., 1] = ok[..., 1] + np.float32(sh_a) * sh_w + np.float32(hi_a) * hi_w
    ok[..., 2] = ok[..., 2] + np.float32(sh_b) * sh_w + np.float32(hi_b) * hi_w
    return _oklab_to_srgb_display(ok)


def _bake_float_luts(
    spec: FilmStockSpec,
    edits: EditParams,
    film_base_w: float,
    *,
    wgpu_backend: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Bake read-only float32 vec4-aligned 1D (4096, 4) and 3D (N, N, N, 4) LUTs.

    Physics emulsions bake directly on a 33^3 Rec.2020 grid; legacy/neutral stay on 17^3.
    """
    if spec.engine == "physics":
        return _bake_physics_float_luts(spec, edits, film_base_w, wgpu_backend=wgpu_backend)
    # 1D sqrt shaper: u = sqrt(x / (x + 0.5)), inverse x = 0.5 * u^2 / (1 - u^2) capped at 32.0.
    u = np.linspace(0.0, 1.0, _LUT1D_SIZE, dtype=np.float32)
    u2 = u * u
    denom = np.maximum(np.float32(1.0) - u2, np.float32(1e-7))
    x = np.minimum(_SHAPER_HALF * u2 / denom, _LUT_MAX_LIN)
    grid_lin = np.repeat(x[:, None, None], 3, axis=2)  # (4096, 1, 3)

    resolved_sc = resolve_scanner_id(spec, edits.scanner_id)
    sc = get_scanner_spec(resolved_sc)
    hd_out = apply_legacy_scanner_curve(grid_lin, spec, edits, film_base_w, sc)
    toned_out = apply_display_tone_presence(
        hd_out,
        edits,
        clarity_coarse=None,
        strip_y0=0,
        spec=spec,
    )
    lut1d_rgb = np.clip(
        np.nan_to_num(toned_out[:, 0, :], nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    ).astype(np.float32)
    lut1d_rgb = apply_legacy_scanner_tone(lut1d_rgb, sc)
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
    graded = apply_legacy_scanner_tint(graded, sc, spec.is_monochrome)
    graded_bgr = np.transpose(graded, (2, 1, 0, 3))
    lut3d_f32 = np.zeros((_LUT3D_SIZE, _LUT3D_SIZE, _LUT3D_SIZE, 4), dtype=np.float32)
    lut3d_f32[..., :3] = graded_bgr
    lut3d_f32.setflags(write=False)
    return lut1d_f32, lut3d_f32


def get_float_luts(
    spec: FilmStockSpec,
    edits: EditParams,
    film_base_w: float,
    *,
    wgpu_backend: Any | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached read-only float32 (lut1d_4096x4, lut3d_17x17x17x4) LUTs for GPU shaders."""
    key = _make_cache_key(spec, edits, film_base_w)
    with _CACHE_LOCK:
        cached = _FLOAT_LUT_CACHE.get(key)
        if cached is not None:
            _FLOAT_LUT_CACHE.move_to_end(key)
            return cached
    pair = _bake_float_luts(spec, edits, film_base_w, wgpu_backend=wgpu_backend)
    with _CACHE_LOCK:
        _FLOAT_LUT_CACHE[key] = pair
        _FLOAT_LUT_CACHE.move_to_end(key)
        while len(_FLOAT_LUT_CACHE) > _CACHE_MAX:
            _FLOAT_LUT_CACHE.popitem(last=False)
    return pair


def _bake_luts(
    spec: FilmStockSpec, edits: EditParams, film_base_w: float
) -> tuple[np.ndarray, ImageFilter.Color3DLUT]:
    """Bake 4096-entry uint8 per-channel 1D LUT + Pillow Color3DLUT (17^3 legacy, 33^3 physics)."""
    lut1d_f32, lut3d_f32 = _bake_float_luts(spec, edits, film_base_w)
    lut_size = int(lut3d_f32.shape[0])
    lut1d_u8 = np.ascontiguousarray(
        np.clip(lut1d_f32[:, :3] * np.float32(255.0) + np.float32(0.5), 0.0, 255.0),
        dtype=np.uint8,
    )
    lut1d_u8.setflags(write=False)
    table = lut3d_f32[..., :3].reshape(-1).tolist()
    pil_lut3d = ImageFilter.Color3DLUT(lut_size, table, channels=3, target_mode="RGB")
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


def _trilinear_sample_bgr(lut3d_bgr: np.ndarray, u_rgb: np.ndarray) -> np.ndarray:
    """Trilinear sample a (N, N, N, 3/4) B-major/G-mid/R-inner LUT with u_rgb in [0, 1]."""
    n = lut3d_bgr.shape[0]
    c = np.clip(u_rgb, 0.0, 1.0) * np.float32(n - 1)
    i0 = np.minimum(np.floor(c).astype(np.int32), n - 2)
    i1 = i0 + 1
    f = c - i0.astype(np.float32)
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]
    c000 = lut3d_bgr[i0[..., 2], i0[..., 1], i0[..., 0], :3]
    c100 = lut3d_bgr[i0[..., 2], i0[..., 1], i1[..., 0], :3]
    c010 = lut3d_bgr[i0[..., 2], i1[..., 1], i0[..., 0], :3]
    c110 = lut3d_bgr[i0[..., 2], i1[..., 1], i1[..., 0], :3]
    c001 = lut3d_bgr[i1[..., 2], i0[..., 1], i0[..., 0], :3]
    c101 = lut3d_bgr[i1[..., 2], i0[..., 1], i1[..., 0], :3]
    c011 = lut3d_bgr[i1[..., 2], i1[..., 1], i0[..., 0], :3]
    c111 = lut3d_bgr[i1[..., 2], i1[..., 1], i1[..., 0], :3]
    c00 = c000 + (c100 - c000) * fr
    c10 = c010 + (c110 - c010) * fr
    c01 = c001 + (c101 - c001) * fr
    c11 = c011 + (c111 - c011) * fr
    c0 = c00 + (c10 - c00) * fg
    c1 = c01 + (c11 - c01) * fg
    return c0 + (c1 - c0) * fb


def sample_physics_lut3d(lin_rec2020: np.ndarray, lut3d_f32: np.ndarray) -> np.ndarray:
    """Apply sqrt-shaper and trilinear sample a BGR-major 3D LUT on linear Rec.2020."""
    pos = np.clip(
        np.nan_to_num(lin_rec2020, nan=0.0, posinf=32.0, neginf=0.0),
        np.float32(0.0),
        _LUT_MAX_LIN,
    )
    u = np.sqrt(pos / (pos + _SHAPER_HALF))
    return _trilinear_sample_bgr(lut3d_f32, u)


def compute_clarity_coarse_luma(
    coarse_lin_in: np.ndarray,
    spec: FilmStockSpec,
    edits: EditParams,
    film_base_w: float,
    *,
    wgpu_backend: Any | None = None,
) -> np.ndarray:
    """Compute pre-clarity coarse display luminance matching the active stock engine."""
    if spec.engine == "physics":
        _, lut3d_f32 = get_float_luts(spec, edits, film_base_w, wgpu_backend=wgpu_backend)
        coarse_toned = sample_physics_lut3d(coarse_lin_in, lut3d_f32)
    else:
        sc = get_scanner_spec(resolve_scanner_id(spec, edits.scanner_id))
        coarse_lin = apply_stock_channel_mix(
            rec2020_to_soft_srgb_linear(coarse_lin_in), spec, edits.stock_strength
        )
        coarse_curve = apply_legacy_scanner_curve(coarse_lin, spec, edits, film_base_w, sc)
        coarse_toned = apply_display_tone_presence(
            coarse_curve,
            edits,
            clarity_coarse=None,
            skip_clarity=True,
            spec=spec,
        )
        coarse_toned = apply_legacy_scanner_tone(coarse_toned, sc)
    return (
        np.float32(0.2126) * coarse_toned[..., 0]
        + np.float32(0.7152) * coarse_toned[..., 1]
        + np.float32(0.0722) * coarse_toned[..., 2]
    ).astype(np.float32)


def apply_clarity_luma_blend(
    img_srgb: np.ndarray,
    luma_blur: np.ndarray,
    edits: EditParams,
    spec: FilmStockSpec,
    *,
    film_base_w: float | None = None,
) -> np.ndarray:
    """Apply display-domain midtone Clarity using a pre-sampled low-pass luma grid."""
    eff_clar = effective_clarity(edits, spec)
    if abs(eff_clar) < 1e-3:
        return img_srgb
    fb_w = float(film_base_weight(edits, spec) if film_base_w is None else film_base_w)
    luma = (
        np.float32(0.2126) * img_srgb[..., 0]
        + np.float32(0.7152) * img_srgb[..., 1]
        + np.float32(0.0722) * img_srgb[..., 2]
    )
    w_mid = np.float32(4.0) * luma * (np.float32(1.0) - luma)
    if fb_w > 1e-4 and edits.clarity >= 0.0:
        fb = get_film_base_profile(spec)
        w_mid = w_mid * (
            np.float32(1.0 - fb_w)
            + np.float32(fb_w)
            * _smoothstep(fb.clarity_shadow_edge0, fb.clarity_shadow_edge1, luma)
        )
    clarity_amt = np.float32(eff_clar / 100.0 * 0.55)
    luma_out = np.clip(luma + clarity_amt * w_mid * (luma - luma_blur), 0.0, 1.0)
    ratio = luma_out / np.maximum(luma, np.float32(1e-4))
    return np.clip(img_srgb * ratio[..., None], 0.0, 1.0)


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
    if spec.engine == "physics":
        _, lut3d_f32 = get_float_luts(spec, edits, film_base_w)
        out = sample_physics_lut3d(patch_lin, lut3d_f32)
        return np.ascontiguousarray(
            np.clip(out * np.float32(255.0) + np.float32(0.5), 0.0, 255.0),
            dtype=np.uint8,
        )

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
