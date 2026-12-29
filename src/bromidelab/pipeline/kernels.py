"""Pure, thread-safe, grain-free photochemical kernels for BromideLab v5."""

from __future__ import annotations

from collections import OrderedDict
import math
import threading

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, minimum_filter

from bromidelab.models import (
    HSL_BANDS,
    STOCK_SPECS,
    EditParams,
    FilmStockSpec,
    SceneTelemetry,
    get_curve_domain,
    get_film_base_profile,
    get_stocks_content_hash,
    register_reload_hook,
)

# Matches RawPyDecoder scaling so 0.18 = midgray and sensor saturation sits ~+3.32 EV above.
SCENE_LINEAR_SCALE = 1.80

# Exact BT.2020 -> XYZ (D65) matrix (matches colour-science).
_BT2020_TO_XYZ = np.array(
    [
        [0.63695806, 0.14461690, 0.16888097],
        [0.26270020, 0.67799807, 0.05930172],
        [0.0, 0.02807269, 1.06098510],
    ],
    dtype=np.float32,
)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)

# Linear Rec.2020 -> Linear sRGB matrix (D65)
_REC2020_TO_SRGB = np.array(
    [
        [1.6604910, -0.5876411, -0.0728499],
        [-0.1245505, 1.1328999, -0.0083494],
        [-0.0181508, -0.1005789, 1.1187297],
    ],
    dtype=np.float32,
)

# Linear sRGB -> LMS -> OKLab matrices (Bjorn Ottosson exact formulation)
_SRGB_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float32,
)
_LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float32,
)
_OKLAB_TO_LMS = np.array(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ],
    dtype=np.float32,
)
_LMS_TO_SRGB = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ],
    dtype=np.float32,
)

# OKLab hue centers (radians) aligned with perceptual primaries for 8-band HSL mixer
_HSL_CENTER_RAD: dict[str, tuple[float, float]] = {
    "red": (0.47, 0.55),
    "orange": (0.90, 0.52),
    "yellow": (1.62, 0.62),
    "green": (2.44, 0.68),
    "aqua": (-2.95, 0.62),
    "blue": (-1.78, 0.65),
    "purple": (-1.08, 0.58),
    "magenta": (-0.32, 0.58),
}

# Thread-safe LRU LUT caches (fixes legacy unguarded dict mutation races).
_LUT_LOCK = threading.Lock()
_STOCK_CURVE_MAX = 64
_USER_CURVE_MAX = 128
_STOCK_CURVE_CACHE: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
_USER_CURVE_CACHE: OrderedDict[tuple[tuple[float, float], ...], np.ndarray] = OrderedDict()


def clear_stock_curve_cache() -> None:
    """Clear cached stock H&D tone curve LUTs (called on stock reload)."""
    with _LUT_LOCK:
        _STOCK_CURVE_CACHE.clear()


register_reload_hook(clear_stock_curve_cache)


def _get_stock_curve_lut(spec: FilmStockSpec) -> np.ndarray:
    """Build and cache a read-only 4096-entry monotonic PCHIP tone curve LUT for a film stock."""
    key = (get_stocks_content_hash(), spec.stock_id)
    with _LUT_LOCK:
        cached = _STOCK_CURVE_CACHE.get(key)
        if cached is not None:
            _STOCK_CURVE_CACHE.move_to_end(key)
            return cached
    nodes_x = np.array([n[0] for n in spec.tone_curve_nodes], dtype=np.float64)
    nodes_y = np.array([n[1] for n in spec.tone_curve_nodes], dtype=np.float64)
    pchip = PchipInterpolator(nodes_x, nodes_y)
    grid_x = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    lut = np.clip(pchip(grid_x), 0.0, 1.0).astype(np.float32)
    lut.setflags(write=False)
    with _LUT_LOCK:
        _STOCK_CURVE_CACHE[key] = lut
        _STOCK_CURVE_CACHE.move_to_end(key)
        while len(_STOCK_CURVE_CACHE) > _STOCK_CURVE_MAX:
            _STOCK_CURVE_CACHE.popitem(last=False)
    return lut


def _get_user_curve_lut(points: list[tuple[float, float]]) -> np.ndarray | None:
    """Return a read-only 4096-entry PCHIP LUT for custom curve points, or None if identity."""
    if len(points) < 2:
        return None
    if all(abs(x - y) < 1e-3 for x, y in points):
        return None
    key = tuple((round(float(x), 4), round(float(y), 4)) for x, y in points)
    with _LUT_LOCK:
        cached = _USER_CURVE_CACHE.get(key)
        if cached is not None:
            _USER_CURVE_CACHE.move_to_end(key)
            return cached
    xs = np.array([p[0] for p in key], dtype=np.float64)
    ys = np.array([p[1] for p in key], dtype=np.float64)
    pchip = PchipInterpolator(xs, ys)
    grid_x = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    lut = np.clip(pchip(grid_x), 0.0, 1.0).astype(np.float32)
    lut.setflags(write=False)
    with _LUT_LOCK:
        _USER_CURVE_CACHE[key] = lut
        _USER_CURVE_CACHE.move_to_end(key)
        while len(_USER_CURVE_CACHE) > _USER_CURVE_MAX:
            _USER_CURVE_CACHE.popitem(last=False)
    return lut


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - np.float32(edge0)) / np.float32(max(edge1 - edge0, 1e-6)), 0.0, 1.0)
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def hh1_sigma(plane: np.ndarray) -> float:
    """Estimate high-frequency noise std of a 2D plane via Haar HH1 wavelet MAD."""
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


def effective_chroma_strength(chroma_s: float) -> float:
    """Ramp normalized chroma NR smoothly past 1.0 (0->0, 0.62->1.0, 1.0->2.0)."""
    return float(chroma_s * (1.0 + chroma_s))


def _resize_float_2d(arr: np.ndarray, target_h: int, target_w: int, *, down: bool = False) -> np.ndarray:
    interp = cv2.INTER_AREA if down else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(arr, (target_w, target_h), interpolation=interp), dtype=np.float32)


def _resize_float_rgb(arr: np.ndarray, target_h: int, target_w: int, *, down: bool = False) -> np.ndarray:
    src_h, src_w, _ = arr.shape
    if src_h == target_h and src_w == target_w:
        return arr
    interp = cv2.INTER_AREA if down else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(arr, (target_w, target_h), interpolation=interp), dtype=np.float32)


def _fast_blur_2d(arr: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0.35:
        return arr.copy()
    h, w = arr.shape
    stride = max(1, int(sigma_px // 2.5))
    if stride <= 1:
        return cv2.GaussianBlur(arr, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
    coarse_h = max(8, h // stride)
    coarse_w = max(8, w // stride)
    coarse = _resize_float_2d(arr, coarse_h, coarse_w, down=True)
    blurred_coarse = cv2.GaussianBlur(
        coarse,
        (0, 0),
        sigmaX=sigma_px * (coarse_w / float(w)),
        sigmaY=sigma_px * (coarse_h / float(h)),
        borderType=cv2.BORDER_REFLECT,
    )
    return _resize_float_2d(blurred_coarse, h, w, down=False)


def _fast_blur_rgb(arr: np.ndarray, sigma_px: float) -> np.ndarray:
    if sigma_px <= 0.35:
        return arr.copy()
    h, w, _ = arr.shape
    stride = max(1, int(sigma_px // 2.5))
    if stride <= 1:
        return cv2.GaussianBlur(arr, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
    coarse_h = max(8, h // stride)
    coarse_w = max(8, w // stride)
    coarse = _resize_float_rgb(arr, coarse_h, coarse_w, down=True)
    blurred_coarse = cv2.GaussianBlur(
        coarse,
        (0, 0),
        sigmaX=sigma_px * (coarse_w / float(w)),
        sigmaY=sigma_px * (coarse_h / float(h)),
        borderType=cv2.BORDER_REFLECT,
    )
    return _resize_float_rgb(blurred_coarse, h, w, down=False)


def downsample_proxy(img: np.ndarray, max_edge: int = 1024) -> np.ndarray:
    """High-precision area-averaged downsample preserving edge fidelity without aliasing."""
    h, w, _ = img.shape
    longest = max(h, w)
    if longest <= max_edge:
        return np.ascontiguousarray(img, dtype=np.float32)
    scale = max_edge / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return np.ascontiguousarray(
        cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )


def estimate_noise_sigma(img: np.ndarray) -> float:
    """Measure Anscombe noise std via Haar HH1 wavelet MAD cleanly without striding pixels."""
    h, w, _ = img.shape
    if h > 1400 or w > 1400:
        cy, cx = h // 2, w // 2
        hy, hx = min(512, h // 2), min(512, w // 2)
        sample = img[cy - hy : cy + hy, cx - hx : cx + hx]
    else:
        sample = img
    if sample.shape[0] < 4 or sample.shape[1] < 4:
        return 0.002
    y_s = np.maximum(
        np.float32(0.2627) * sample[..., 0]
        + np.float32(0.6780) * sample[..., 1]
        + np.float32(0.0593) * sample[..., 2],
        np.float32(0.0),
    )
    guide = np.sqrt(y_s + np.float32(0.002))
    hh = (
        guide[0:-1:2, 0:-1:2]
        - guide[0:-1:2, 1::2]
        - guide[1::2, 0:-1:2]
        + guide[1::2, 1::2]
    ) * np.float32(0.5)
    hh = hh[np.isfinite(hh)]
    if hh.size == 0:
        return 0.002
    sig = float(np.median(np.abs(hh - np.median(hh)))) / 0.6745
    return sig if math.isfinite(sig) else 0.002


def _xyz_to_lab_d65(xyz: np.ndarray) -> np.ndarray:
    """Convert normalized D65 XYZ (Y=1 white) to CIELab float32."""
    ref = xyz / _D65_WHITE
    delta = np.float32(6.0 / 29.0)
    delta3 = np.float32(delta * delta * delta)
    factor = np.float32(1.0 / (3.0 * delta * delta))
    offset = np.float32(4.0 / 29.0)
    f = np.where(ref > delta3, np.cbrt(np.maximum(ref, np.float32(0.0))), factor * ref + offset)
    L = np.float32(116.0) * f[..., 1] - np.float32(16.0)
    a = np.float32(500.0) * (f[..., 0] - f[..., 1])
    b = np.float32(200.0) * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def compute_dehaze_maps(linear_rec2020: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute coarse unrotated full-frame dark-channel veil and transmission guide."""
    h, w, _ = linear_rec2020.shape
    coarse_w = min(128, max(24, w // 8))
    coarse_h = max(16, int(round(h * (coarse_w / max(1, w)))))
    coarse = _resize_float_rgb(linear_rec2020, coarse_h, coarse_w, down=True)
    dark_c = minimum_filter(np.min(coarse, axis=-1), size=5, mode="reflect")
    veil_c = np.ascontiguousarray(_fast_blur_2d(dark_c, max(1.5, coarse_w * 0.04)), dtype=np.float32)
    t_coarse = np.ascontiguousarray(np.clip(veil_c * np.float32(2.2), 0.0, 1.0), dtype=np.float32)
    veil_c.setflags(write=False)
    t_coarse.setflags(write=False)
    return veil_c, t_coarse


def compute_scene_telemetry(
    linear_rec2020: np.ndarray,
    *,
    orig_w: int,
    orig_h: int,
    exif_summary: str = "unavailable",
    proxy: np.ndarray | None = None,
    noise_sigma: float | None = None,
    as_shot_kelvin: int | None = None,
    capture_timestamp: str = "",
    location_label: str = "",
) -> SceneTelemetry:
    """Compute linear tonal percentiles, clipping, noise floor, and CIELab color stats."""
    work_proxy = proxy if proxy is not None else downsample_proxy(linear_rec2020, max_edge=1024)
    sig = float(noise_sigma) if noise_sigma is not None else estimate_noise_sigma(work_proxy)
    sample = downsample_proxy(work_proxy, max_edge=512)
    luma = (
        np.float32(0.2627) * sample[..., 0]
        + np.float32(0.6780) * sample[..., 1]
        + np.float32(0.0593) * sample[..., 2]
    )
    p5, p50, p95, p99 = [float(x) for x in np.percentile(luma, [5, 50, 95, 99])]
    mean_luma = float(np.mean(luma))
    est_ev = float(np.log2(max(p50, 1e-4) / 0.18))
    clipped_pct = float(np.mean(luma >= (SCENE_LINEAR_SCALE * 0.96)) * 100.0)
    crushed_pct = float(np.mean(luma <= 0.004) * 100.0)

    xyz = np.clip(sample / np.float32(SCENE_LINEAR_SCALE), 0.0, 2.0) @ _BT2020_TO_XYZ.T
    lab = _xyz_to_lab_d65(xyz)
    return SceneTelemetry(
        width=int(orig_w),
        height=int(orig_h),
        p5_luma=round(p5, 4),
        p50_luma=round(p50, 4),
        p95_luma=round(p95, 4),
        p99_luma=round(p99, 4),
        mean_luma=round(mean_luma, 4),
        estimated_ev_from_midgray=round(est_ev, 2),
        clipped_highlight_pct=round(clipped_pct, 2),
        crushed_shadow_pct=round(crushed_pct, 2),
        mean_a_star=round(float(np.mean(lab[..., 1])), 2),
        mean_b_star=round(float(np.mean(lab[..., 2])), 2),
        noise_sigma=round(sig, 5),
        exif_summary=exif_summary or "unavailable",
        as_shot_kelvin=int(as_shot_kelvin) if as_shot_kelvin is not None and as_shot_kelvin > 0 else None,
        capture_timestamp=str(capture_timestamp or ""),
        location_label=str(location_label or ""),
    )


def film_base_weight(edits: EditParams, spec: FilmStockSpec | None = None) -> float:
    """Normalized Film-Base strength (0.0 in film_sim mode; floor..1.0 in film_base mode)."""
    if edits.film_mode != "film_base":
        return 0.0
    fb = get_film_base_profile(spec)
    return fb.weight_floor + fb.weight_span * min(1.0, max(0.0, float(edits.stock_strength)))


def bloom_halation_active(edits: EditParams) -> bool:
    """Return True when physical Bloom or Halation should run (always False in film_base mode)."""
    if edits.film_mode == "film_base":
        return False
    return edits.bloom > 1e-3 or edits.halation > 1e-3


def compute_film_base_gpu_params(
    spec: FilmStockSpec | None,
    edits: EditParams,
    *,
    film_base_w: float | None = None,
    noise_sigma: float = 0.002,
) -> dict[str, float]:
    """Compute shared Film-Base tone-recovery and sharpening parameters for CPU and GPU."""
    fb = get_film_base_profile(spec)
    fb_w = float(film_base_weight(edits, spec) if film_base_w is None else film_base_w)

    eff_hi = float(edits.highlights)
    eff_sh = float(edits.shadows) + fb.shadow_lift_pts * fb_w
    eff_wh = float(edits.whites) - fb.white_pull_pts * fb_w
    sh_upper = (
        (0.28 - fb.shadow_upper_delta * fb_w) if abs(edits.shadows) < 1e-3 else 0.28
    )

    base_s = float(edits.sharpening) / 100.0
    sharp_s = min(1.0, base_s * (1.0 + fb.sharp_gain_mult * fb_w) + fb.sharp_gain_add * fb_w)
    sig_ans = float(noise_sigma)
    if not math.isfinite(sig_ans) or sig_ans < 0.0:
        sig_ans = 0.002
    damp_f = max(0.008, sig_ans * 1.6)
    noise_mult = 2.40 + fb.sharp_noise_mult_add * fb_w
    thr = max(0.0055 + fb.sharp_thr_add * fb_w, sig_ans * noise_mult)
    iso_clean = 1.0 / (1.0 + (sig_ans / 0.008) ** 2)
    acuity_scale = sharp_s * (0.55 + fb.sharp_acuity_add * fb_w) * iso_clean
    out_blend = min(1.5, sharp_s * 1.32)

    return {
        "eff_hi": eff_hi,
        "eff_sh": eff_sh,
        "eff_wh": eff_wh,
        "sh_upper": sh_upper,
        "sharp_s": sharp_s,
        "thr": thr,
        "damp_f": damp_f,
        "acuity_scale": acuity_scale,
        "out_blend": out_blend,
        "clarity_shadow_edge0": fb.clarity_shadow_edge0,
        "clarity_shadow_edge1": fb.clarity_shadow_edge1,
    }


def compute_wb_exposure_gains(spec: FilmStockSpec, edits: EditParams) -> np.ndarray:
    """Compute multiplicative RGB gains for EV exposure and luminance-preserving WB/tint."""
    fb = get_film_base_profile(spec)
    strength = edits.stock_strength
    fb_w = film_base_weight(edits, spec)
    wb_damp = 1.0 - fb_w * (
        fb.wb_damp_strong if abs(spec.native_wb_shift_k) > fb.wb_strong_threshold_k else fb.wb_damp_mild
    )
    tint_damp = 1.0 - fb_w * fb.tint_damp
    ev_gain = np.float32(2.0 ** edits.exposure_ev)
    t_norm = (spec.native_wb_shift_k * wb_damp * strength + edits.wb_temp_k) / 1000.0
    tint_norm = (spec.native_tint_shift * tint_damp * strength + edits.wb_tint) / 15.0

    r_g = float(np.exp(0.16 * t_norm + 0.04 * tint_norm))
    g_g = float(np.exp(-0.10 * tint_norm))
    b_g = float(np.exp(-0.18 * t_norm + 0.04 * tint_norm))
    luma_norm = 0.2627 * r_g + 0.6780 * g_g + 0.0593 * b_g
    return np.array([r_g, g_g, b_g], dtype=np.float32) * (ev_gain / np.float32(luma_norm))


def apply_precurve_wb_exposure(
    img: np.ndarray, spec: FilmStockSpec, edits: EditParams
) -> np.ndarray:
    """Apply multiplicative EV exposure bias and luminance-preserving WB/tint in linear Rec.2020."""
    return img * compute_wb_exposure_gains(spec, edits)


def apply_linear_tone_recovery_and_dehaze(
    img: np.ndarray,
    edits: EditParams,
    *,
    spec: FilmStockSpec | None = None,
    veil_patch: np.ndarray | None = None,
    t_patch: np.ndarray | None = None,
    veil_scale: float = 1.0,
    apply_recovery: bool = True,
    apply_dehaze: bool = True,
) -> np.ndarray:
    """Scene-referred Highlights/Shadows/Whites recovery & atmospheric Dehaze.

    When full-frame veil_patch/t_patch are provided (already oriented & sampled to img.shape[:2]),
    dehaze uses them directly so ROI tiles match full-frame renders seamlessly.
    """
    fb = get_film_base_profile(spec)
    fb_w = film_base_weight(edits, spec) if apply_recovery else 0.0
    eff_hi = edits.highlights if apply_recovery else 0.0
    eff_sh = (edits.shadows + fb.shadow_lift_pts * fb_w) if apply_recovery else 0.0
    eff_wh = (edits.whites - fb.white_pull_pts * fb_w) if apply_recovery else 0.0
    has_recovery = apply_recovery and (
        abs(eff_hi) > 1e-3 or abs(eff_sh) > 1e-3 or abs(eff_wh) > 1e-3
    )

    out = img
    if has_recovery:
        y_lin = (
            np.float32(0.2627) * out[..., 0]
            + np.float32(0.6780) * out[..., 1]
            + np.float32(0.0593) * out[..., 2]
        )
        scale_log = np.zeros_like(y_lin)
        if abs(eff_hi) > 1e-3:
            w_hi = _smoothstep(0.14, 0.90, y_lin)
            scale_log += np.float32(eff_hi / 100.0 * 1.40) * w_hi
        if abs(eff_sh) > 1e-3:
            sh_upper = 0.28 - fb.shadow_upper_delta * fb_w if abs(edits.shadows) < 1e-3 else 0.28
            w_sh = np.float32(1.0) - _smoothstep(0.008, sh_upper, y_lin)
            scale_log += np.float32(eff_sh / 100.0 * 1.25) * w_sh
        if abs(eff_wh) > 1e-3:
            w_wh = _smoothstep(0.38, 1.45, y_lin)
            scale_log += np.float32(eff_wh / 100.0 * 0.95) * w_wh
        out = out * (np.float32(2.0) ** scale_log[..., None])

    if apply_dehaze and abs(edits.dehaze) > 1e-3:
        d = edits.dehaze / 100.0
        if d > 0:
            h, w, _ = out.shape
            if veil_patch is not None:
                veil = veil_patch * np.float32(max(0.0, veil_scale))
            else:
                coarse_w = min(128, max(24, w // 8))
                coarse_h = max(16, int(round(h * (coarse_w / max(1, w)))))
                coarse = _resize_float_rgb(out, coarse_h, coarse_w, down=True)
                dark_c = minimum_filter(np.min(coarse, axis=-1), size=5, mode="reflect")
                veil_c = _fast_blur_2d(dark_c, max(1.5, coarse_w * 0.04))
                veil = _resize_float_2d(veil_c, h, w, down=False)
            if t_patch is not None:
                t_guide = np.clip(t_patch * np.float32(max(0.0, veil_scale)), 0.0, 1.0)
            else:
                t_guide = np.clip(veil * np.float32(2.2), 0.0, 1.0)

            strength = np.float32(min(0.82, 0.72 * d))
            airlight = np.clip(veil * np.float32(0.85), 0.0, np.float32(0.45))[..., None]
            t = np.maximum(np.float32(0.28), np.float32(1.0) - strength * t_guide)[..., None]
            out = np.maximum(np.float32(0.0), (out - strength * airlight) / t)
        else:
            mist = np.float32(-d * 0.16)
            out = out * (np.float32(1.0) - mist * np.float32(0.45)) + mist * np.float32(0.25)

    return out


_Y_WEIGHTS_MAT_2020 = np.array([[0.2627, 0.6780, 0.0593]], dtype=np.float32)


def _luma_2020(arr: np.ndarray) -> np.ndarray:
    return cv2.transform(arr, _Y_WEIGHTS_MAT_2020).reshape(arr.shape[0], arr.shape[1])


def apply_linear_capture_sharpen(
    img: np.ndarray,
    sharpen_pct: float,
    *,
    is_proxy: bool = False,
    film_base_w: float = 0.0,
    noise_sigma: float | None = None,
    fast_mode: bool = False,
    spec: FilmStockSpec | None = None,
) -> np.ndarray:
    """Noise-masked damped Richardson-Lucy capture deconvolution + micro-acutance."""
    base_s = float(sharpen_pct) / 100.0
    if base_s <= 1e-3:
        return img
    fb = get_film_base_profile(spec)
    sharp_s = min(1.0, base_s * (1.0 + fb.sharp_gain_mult * film_base_w) + fb.sharp_gain_add * film_base_w)

    sig_ans = float(noise_sigma) if noise_sigma is not None else estimate_noise_sigma(img)
    if not math.isfinite(sig_ans) or sig_ans < 0.0:
        sig_ans = 0.002
    h, w, _ = img.shape
    out = np.empty_like(img)
    strip_rows = 1024
    pad = 0 if h <= strip_rows else 32
    sigma_psf = 0.60 if is_proxy else 0.85
    damp_f = np.float32(max(0.008, sig_ans * 1.6))
    k = cv2.getGaussianKernel(5, sigma_psf, ktype=cv2.CV_32F)
    n_iters = 4 if fast_mode else (5 if is_proxy else 7)

    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        sy0 = max(0, y0 - pad)
        sy1 = min(h, y1 + pad)
        strip = np.ascontiguousarray(img[sy0:sy1], dtype=np.float32)
        if not np.isfinite(strip).all():
            strip = np.nan_to_num(strip, nan=0.0, posinf=64.0, neginf=0.0)

        y_lin = _luma_2020(strip)
        np.maximum(y_lin, np.float32(1e-5), out=y_lin)

        guide_s = np.sqrt(y_lin + np.float32(0.0018))
        b1 = cv2.GaussianBlur(guide_s, (0, 0), 1.0 if is_proxy else 1.4, borderType=cv2.BORDER_REFLECT)
        b2 = cv2.GaussianBlur(guide_s, (0, 0), 2.5 if is_proxy else 3.6, borderType=cv2.BORDER_REFLECT)
        struct = np.abs(b1 - b2)
        noise_mult = 2.40 + fb.sharp_noise_mult_add * film_base_w
        thr = max(0.0055 + fb.sharp_thr_add * film_base_w, sig_ans * noise_mult)
        mask = np.clip((struct - np.float32(thr)) / np.float32(thr * 1.5), 0.0, 1.0)
        mask = cv2.GaussianBlur(mask, (0, 0), 0.9, borderType=cv2.BORDER_REFLECT)

        est = y_lin.copy()
        conv = np.empty_like(est)
        rel = np.empty_like(est)
        err = np.empty_like(est)
        for _ in range(n_iters):
            cv2.sepFilter2D(est, cv2.CV_32F, k, k, dst=conv, borderType=cv2.BORDER_REFLECT)
            np.maximum(conv, damp_f, out=conv)
            np.divide(y_lin, conv, out=rel)
            cv2.sepFilter2D(rel, cv2.CV_32F, k, k, dst=err, borderType=cv2.BORDER_REFLECT)
            np.clip(err, np.float32(0.86), np.float32(1.16), out=err)
            err -= np.float32(1.0)
            err *= mask
            err += np.float32(1.0)
            est *= err
            np.maximum(est, np.float32(1e-5), out=est)

        iso_clean = 1.0 / (1.0 + (sig_ans / 0.008) ** 2)
        est_g = np.sqrt(est + np.float32(0.0018))
        fine = est_g - cv2.GaussianBlur(est_g, (0, 0), 1.05 if is_proxy else 1.45, borderType=cv2.BORDER_REFLECT)
        acuity = np.clip(
            fine * mask * np.float32(sharp_s * (0.55 + fb.sharp_acuity_add * film_base_w) * iso_clean),
            np.float32(-0.07),
            np.float32(0.065),
        )
        y_acuity = np.maximum((est_g + acuity) ** 2 - np.float32(0.0018), np.float32(1e-5))
        y_out = y_lin + np.float32(min(1.5, sharp_s * 1.32)) * mask * (y_acuity - y_lin)
        y_final = np.clip(y_out, y_lin * np.float32(0.55), y_lin * np.float32(1.55))

        dy = y_final - y_lin
        top_crop = y0 - sy0
        bot_crop = top_crop + (y1 - y0)
        out[y0:y1] = np.maximum(
            strip[top_crop:bot_crop] + dy[top_crop:bot_crop, :, None],
            np.float32(0.0),
        )

    return out


def apply_bloom_and_halation(
    img: np.ndarray,
    spec: FilmStockSpec,
    edits: EditParams,
    *,
    ref_width: int | None = None,
) -> np.ndarray:
    """Physical Triple-Scale MTF Highlight Bloom + Dual-Stage Emulsion Backscatter Halation."""
    if edits.film_mode == "film_base":
        return img
    _, w, _ = img.shape
    ref_w = int(ref_width) if ref_width else w
    out = img

    bloom_amt = edits.bloom / 100.0
    if bloom_amt > 1e-3:
        out_pos = np.maximum(out, np.float32(0.0))
        y = (
            np.float32(0.2627) * out_pos[..., 0]
            + np.float32(0.6780) * out_pos[..., 1]
            + np.float32(0.0593) * out_pos[..., 2]
        )
        w_bloom = np.clip((y - np.float32(0.26)) / np.float32(0.75), 0.0, 1.0)
        w_bloom = w_bloom * w_bloom * (np.float32(3.0) - np.float32(2.0) * w_bloom)
        src_b = out_pos * w_bloom[..., None]

        r_norm = edits.bloom_radius / 100.0
        base_r = max(1.0, (0.004 + 0.028 * r_norm) * ref_w)
        veil = _fast_blur_rgb(src_b, base_r * 0.35)
        veil *= np.float32(0.42)
        b_tmp = _fast_blur_rgb(src_b, base_r * 1.15)
        b_tmp *= np.float32(0.36)
        veil += b_tmp
        del b_tmp
        b_tmp = _fast_blur_rgb(src_b, base_r * 2.80)
        b_tmp *= np.float32(0.22)
        veil += b_tmp
        del b_tmp
        roll = np.float32(1.0) / np.maximum(np.float32(1.0) + np.float32(0.35) * out_pos, np.float32(1e-4))
        out = out + veil * np.float32(bloom_amt * 0.72) * roll

    hal_amt = edits.halation / 100.0
    if hal_amt > 1e-3:
        out_pos = np.maximum(out, np.float32(0.0))
        y2 = (
            np.float32(0.2627) * out_pos[..., 0]
            + np.float32(0.6780) * out_pos[..., 1]
            + np.float32(0.0593) * out_pos[..., 2]
        )
        t_norm = edits.halation_threshold / 100.0
        t_low = 0.28 + t_norm * 1.15
        excess = np.maximum(np.float32(0.0), y2 - np.float32(t_low))
        if float(np.max(excess)) > 1e-4:
            gx = cv2.Sobel(y2, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.125)
            gy = cv2.Sobel(y2, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.125)
            edge_boost = np.float32(1.0) + np.float32(1.5) * np.clip(
                np.sqrt(gx * gx + gy * gy) * np.float32(1.8), 0.0, 1.0
            )
            energy = (excess * edge_boost)[..., None] * (
                out_pos / np.maximum(y2[..., None], np.float32(0.05))
            )

            sp_norm = edits.halation_spread / 100.0
            s_base = max(1.2, (0.0022 + 0.014 * sp_norm) * ref_w)
            c_red = np.array([1.0, 0.12, 0.015], dtype=np.float32)
            c_amber = np.array([0.95, 0.38, 0.06], dtype=np.float32)
            c_mid = np.float32(0.65) * c_red + np.float32(0.35) * c_amber

            halo = _fast_blur_rgb(energy, s_base * 0.45)
            halo *= c_red * np.float32(0.55)
            h_tmp = _fast_blur_rgb(energy, s_base * 1.40)
            h_tmp *= c_mid * np.float32(0.50)
            halo += h_tmp
            del h_tmp
            h_tmp = _fast_blur_rgb(energy, s_base * 3.20)
            h_tmp *= c_amber * np.float32(0.30)
            halo += h_tmp
            del h_tmp
            halo *= np.float32(hal_amt * 1.25)
            out = out + halo

    return out


def rec2020_to_soft_srgb_linear(rec2020: np.ndarray) -> np.ndarray:
    """Convert linear Rec.2020 to linear sRGB with gentle out-of-gamut saturation rolloff."""
    src = rec2020 if np.isfinite(rec2020).all() else np.nan_to_num(rec2020, nan=0.0, posinf=64.0, neginf=0.0)
    srgb = src @ _REC2020_TO_SRGB.T
    neg = np.min(srgb, axis=-1, keepdims=True)
    if float(np.min(neg)) < 0.0:
        luma = 0.2126 * srgb[..., 0:1] + 0.7152 * srgb[..., 1:2] + 0.0722 * srgb[..., 2:3]
        luma_pos = np.maximum(luma, np.float32(0.0))
        denom = np.maximum(luma_pos - neg, np.float32(1e-6))
        t = np.where(neg < 0.0, luma_pos / denom, np.float32(1.0))
        t = np.clip(t, 0.0, 1.0)
        srgb = luma_pos + t * (srgb - luma_pos)
    return np.maximum(srgb, np.float32(0.0))


def apply_stock_channel_mix(
    srgb_lin: np.ndarray, spec: FilmStockSpec, stock_strength: float
) -> np.ndarray:
    """Apply optional spectral coupler cross-routing matrix in linear sRGB."""
    if spec.channel_mix_matrix is None or stock_strength <= 1e-4:
        return srgb_lin
    w = min(float(stock_strength), 1.0)
    target = np.array(spec.channel_mix_matrix, dtype=np.float32)
    mat = np.eye(3, dtype=np.float32) * np.float32(1.0 - w) + target * np.float32(w)
    return np.maximum(srgb_lin @ mat.T, np.float32(0.0))


def rec2020_to_srgb_with_mix(
    rec2020: np.ndarray, spec: FilmStockSpec, stock_strength: float
) -> np.ndarray:
    """Convert linear Rec.2020 -> sRGB (+ optional stock channel mix) via cv2.transform.

    Preserves exact out-of-gamut soft-clip rolloff when negative values occur.
    """
    src = np.ascontiguousarray(rec2020, dtype=np.float32)
    if not np.isfinite(src).all():
        src = np.nan_to_num(src, nan=0.0, posinf=64.0, neginf=0.0)
    srgb = cv2.transform(src, _REC2020_TO_SRGB)
    if bool((srgb < np.float32(0.0)).any()):
        neg = np.min(srgb, axis=-1, keepdims=True)
        luma = 0.2126 * srgb[..., 0:1] + 0.7152 * srgb[..., 1:2] + 0.0722 * srgb[..., 2:3]
        luma_pos = np.maximum(luma, np.float32(0.0))
        denom = np.maximum(luma_pos - neg, np.float32(1e-6))
        t = np.where(neg < 0.0, luma_pos / denom, np.float32(1.0))
        t = np.clip(t, 0.0, 1.0)
        srgb = luma_pos + t * (srgb - luma_pos)
    np.maximum(srgb, np.float32(0.0), out=srgb)
    if spec.channel_mix_matrix is not None and stock_strength > 1e-4:
        w = min(float(stock_strength), 1.0)
        target = np.array(spec.channel_mix_matrix, dtype=np.float32)
        mix_mat = np.eye(3, dtype=np.float32) * np.float32(1.0 - w) + target * np.float32(w)
        srgb = np.maximum(cv2.transform(srgb, mix_mat), np.float32(0.0))
    return srgb


def apply_hd_tone_curve(
    srgb_lin: np.ndarray,
    spec: FilmStockSpec,
    stock_strength: float,
    *,
    film_base_w: float = 0.0,
) -> np.ndarray:
    """Map scene-linear RGB through blended neutral-to-stock H&D tone curve."""
    neutral = STOCK_SPECS["neutral"]
    cd = get_curve_domain()
    fb = get_film_base_profile(spec)
    if not np.isfinite(srgb_lin).all():
        srgb_lin = np.nan_to_num(srgb_lin, nan=0.0, posinf=64.0, neginf=0.0)

    if cd.domain_mode == "srgb_oetf":
        x = np.maximum(srgb_lin, np.float32(0.0))
        s = np.where(
            x <= np.float32(0.0031308),
            np.float32(12.92) * x,
            np.float32(1.055)
            * np.power(np.maximum(x, np.float32(1e-12)), np.float32(1.0 / 2.4))
            - np.float32(0.055),
        )
        if film_base_w > 1e-4:
            knee = np.float32(1.0 - (1.0 - cd.fb_knee_srgb) * film_base_w)
            h = np.float32(max(1e-4, 1.0 - float(knee)))
            u = np.where(s <= knee, s, knee + h * np.tanh((s - knee) / h))
            u = np.clip(u, 0.0, 1.0)
        else:
            u = np.clip(s, 0.0, 1.0)
    elif cd.domain_mode == "ev_midgray_pw":
        ev = np.log2(np.maximum(srgb_lin, np.float32(1e-5)) / np.float32(cd.midgray_lin))
        base_onset = neutral.shoulder_onset_ev + stock_strength * (
            spec.shoulder_onset_ev - neutral.shoulder_onset_ev
        )
        if film_base_w > 1e-4:
            base_onset = (
                base_onset
                + fb.shoulder_blend * max(0.0, fb.shoulder_target_ev - base_onset) * film_base_w
            )
        onset = np.float32(base_onset)
        max_ev = np.float32(cd.max_ev + (0.85 * film_base_w if film_base_w > 1e-4 else 0.0))
        headroom = np.maximum(max_ev - onset, np.float32(cd.shoulder_headroom_min_ev))
        ev_compressed = np.where(
            ev <= onset,
            ev,
            onset + headroom * np.tanh((ev - onset) / headroom),
        )
        min_ev = np.float32(cd.min_ev)
        u = np.where(
            ev_compressed <= np.float32(0.0),
            np.float32(0.5) * (ev_compressed - min_ev) / np.float32(max(-float(min_ev), 1e-5)),
            np.float32(0.5)
            + np.float32(0.5) * ev_compressed / np.float32(max(float(max_ev), 1e-5)),
        )
        u = np.clip(u, 0.0, 1.0)
    else:
        ev = np.log2(np.maximum(srgb_lin, np.float32(1e-5)) / np.float32(cd.midgray_lin))
        base_onset = neutral.shoulder_onset_ev + stock_strength * (
            spec.shoulder_onset_ev - neutral.shoulder_onset_ev
        )
        if film_base_w > 1e-4:
            base_onset = (
                base_onset
                + fb.shoulder_blend * max(0.0, fb.shoulder_target_ev - base_onset) * film_base_w
            )
        onset = np.float32(base_onset)
        max_ev = np.float32(cd.max_ev + (0.85 * film_base_w if film_base_w > 1e-4 else 0.0))
        headroom = np.maximum(max_ev - onset, np.float32(cd.shoulder_headroom_min_ev))
        ev_compressed = np.where(
            ev <= onset,
            ev,
            onset + headroom * np.tanh((ev - onset) / headroom),
        )
        ev_span = np.float32(max(float(max_ev) - cd.min_ev, 1e-5))
        u = np.clip((ev_compressed - np.float32(cd.min_ev)) / ev_span, 0.0, 1.0)

    mean_g = sum(spec.gamma_rgb) / 3.0
    rel_stock = np.array([g / mean_g for g in spec.gamma_rgb], dtype=np.float32)
    rel_stock = np.float32(1.0) + np.float32(1.0 - fb.gamma_rel_damp * film_base_w) * (rel_stock - np.float32(1.0))
    rel_g = np.float32(1.0) + np.float32(stock_strength) * (rel_stock - np.float32(1.0))
    u = np.clip(np.float32(0.5) + rel_g * (u - np.float32(0.5)), 0.0, 1.0)

    n_lut = _get_stock_curve_lut(neutral)
    s_lut = _get_stock_curve_lut(spec)
    if film_base_w > 1e-4:
        toe_w = np.float32(fb.toe_lift_gain * film_base_w) * (
            np.linspace(1.0, 0.0, len(n_lut), dtype=np.float32) ** np.float32(fb.toe_lift_power)
        )
        s_lut = np.where(s_lut < n_lut, s_lut + toe_w * (n_lut - s_lut), s_lut)
    blended_lut = np.clip(n_lut + np.float32(stock_strength) * (s_lut - n_lut), 0.0, 1.0)
    if film_base_w > 1e-4:
        blended_lut = np.clip(
            blended_lut
            + np.float32(fb.mid_lift_gain * film_base_w)
            * blended_lut
            * ((np.float32(1.0) - blended_lut) ** np.float32(fb.mid_lift_power)),
            0.0,
            1.0,
        )

    idx_f = u * np.float32(len(blended_lut) - 1)
    idx0 = np.floor(idx_f).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, len(blended_lut) - 1)
    frac = idx_f - idx0
    return blended_lut[idx0] * (np.float32(1.0) - frac) + blended_lut[idx1] * frac


def effective_clarity(edits: EditParams, spec: FilmStockSpec | None = None) -> float:
    fb = get_film_base_profile(spec)
    return max(-100.0, min(100.0, float(edits.clarity) + fb.clarity_boost_pts * film_base_weight(edits, spec)))


def precompute_clarity_coarse(
    img: np.ndarray,
    spec: FilmStockSpec,
    edits: EditParams,
    *,
    ref_width: int | None = None,
) -> tuple[np.ndarray, int, int] | None:
    """Compute seam-free low-pass luminance grid for midtone Clarity across the image."""
    if abs(effective_clarity(edits, spec)) <= 1e-3:
        return None
    h, w, _ = img.shape
    ref_w = int(ref_width) if ref_width else w
    fb_w = film_base_weight(edits, spec)
    sigma_clar = max(3.5, 0.016 * ref_w)
    step = max(1, int(sigma_clar // 2.5))
    cw = max(1, w // step)
    ch = max(1, h // step)
    coarse_src = (
        img
        if step == 1
        else cv2.resize(np.ascontiguousarray(img, dtype=np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
    )
    coarse_lin = apply_stock_channel_mix(
        rec2020_to_soft_srgb_linear(coarse_src), spec, edits.stock_strength
    )
    coarse_curve = apply_hd_tone_curve(coarse_lin, spec, edits.stock_strength, film_base_w=fb_w)
    coarse_toned = apply_display_tone_presence(
        coarse_curve,
        edits,
        clarity_coarse=None,
        skip_clarity=True,
        spec=spec,
    )
    luma_c = (
        np.float32(0.2126) * coarse_toned[..., 0]
        + np.float32(0.7152) * coarse_toned[..., 1]
        + np.float32(0.0722) * coarse_toned[..., 2]
    )
    luma_blur_c = gaussian_filter(luma_c, sigma=sigma_clar / float(step), mode="reflect")
    return luma_blur_c.astype(np.float32), h, w


def apply_display_tone_presence(
    srgb_curve: np.ndarray,
    edits: EditParams,
    *,
    clarity_coarse: tuple[np.ndarray, int, int] | None = None,
    strip_y0: int = 0,
    skip_clarity: bool = False,
    spec: FilmStockSpec | None = None,
) -> np.ndarray:
    """Apply Contrast, Blacks, interactive Point Curve, and seam-free midtone Clarity."""
    img = np.clip(srgb_curve, 1e-5, 1.0 - 1e-5)

    if abs(edits.contrast) > 1e-3:
        k = np.float32(2.0 ** (edits.contrast / 100.0 * 0.45))
        xk = img ** k
        ok = (np.float32(1.0) - img) ** k
        img = xk / np.maximum(xk + ok, np.float32(1e-6))

    if abs(edits.blacks) > 1e-3:
        lift = np.float32((edits.blacks / 100.0) * 0.075)
        if lift > 0.0:
            img = img + lift * ((np.float32(1.0) - img) ** np.float32(2.8))
        else:
            img = np.maximum(
                np.float32(0.0),
                img + lift * ((np.float32(1.0) - img) ** np.float32(3.2)),
            )

    def _apply_1d_lut(arr: np.ndarray, lut: np.ndarray) -> np.ndarray:
        idx_f = np.clip(arr, 0.0, 1.0) * np.float32(len(lut) - 1)
        idx0 = np.floor(idx_f).astype(np.int32)
        idx1 = np.minimum(idx0 + 1, len(lut) - 1)
        frac = idx_f - idx0
        return lut[idx0] * (np.float32(1.0) - frac) + lut[idx1] * frac

    user_lut = _get_user_curve_lut(edits.curve_points)
    if user_lut is not None:
        img = _apply_1d_lut(img, user_lut)
    for ch_idx, ch_pts in (
        (0, edits.curve_points_r),
        (1, edits.curve_points_g),
        (2, edits.curve_points_b),
    ):
        ch_lut = _get_user_curve_lut(ch_pts)
        if ch_lut is not None:
            img[..., ch_idx] = _apply_1d_lut(img[..., ch_idx], ch_lut)

    if skip_clarity:
        return img

    eff_clar = effective_clarity(edits, spec)
    if clarity_coarse is not None and abs(eff_clar) > 1e-3:
        sh, sw, _ = img.shape
        luma = (
            np.float32(0.2126) * img[..., 0]
            + np.float32(0.7152) * img[..., 1]
            + np.float32(0.0722) * img[..., 2]
        )
        luma_blur_c, full_h, _ = clarity_coarse
        ch, cw = luma_blur_c.shape
        scale_y = ch / float(full_h)
        c_im = Image.fromarray(np.ascontiguousarray(luma_blur_c), mode="F")
        try:
            luma_blur_strip = np.asarray(
                c_im.transform(
                    (sw, sh),
                    Image.Transform.EXTENT,
                    (0.0, strip_y0 * scale_y, float(cw), (strip_y0 + sh) * scale_y),
                    resample=Image.Resampling.BILINEAR,
                ),
                dtype=np.float32,
            )
        finally:
            c_im.close()
        w_mid = np.float32(4.0) * luma * (np.float32(1.0) - luma)
        fb = get_film_base_profile(spec)
        fb_w = film_base_weight(edits, spec)
        if fb_w > 1e-4 and edits.clarity >= 0.0:
            w_mid = w_mid * (
                np.float32(1.0 - fb_w)
                + np.float32(fb_w) * _smoothstep(fb.clarity_shadow_edge0, fb.clarity_shadow_edge1, luma)
            )
        amt = np.float32(eff_clar / 100.0 * 0.55)
        luma_out = np.clip(luma + amt * w_mid * (luma - luma_blur_strip), 0.0, 1.0)
        ratio = luma_out / np.maximum(luma, np.float32(1e-4))
        img = np.clip(img * ratio[..., None], 0.0, 1.0)

    return img


def _srgb_display_to_oklab(srgb: np.ndarray) -> np.ndarray:
    srgb_c = np.clip(srgb, 0.0, 1.0)
    lin = np.where(
        srgb_c <= 0.04045,
        srgb_c / np.float32(12.92),
        ((srgb_c + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4),
    )
    lms = np.maximum(lin @ _SRGB_TO_LMS.T, np.float32(0.0))
    return np.cbrt(lms) @ _LMS_TO_OKLAB.T


def _oklab_to_srgb_display(oklab: np.ndarray) -> np.ndarray:
    lms_cbrt = oklab @ _OKLAB_TO_LMS.T
    lms = lms_cbrt * lms_cbrt * lms_cbrt
    lin = np.clip(lms @ _LMS_TO_SRGB.T, 0.0, 1.0)
    srgb = np.where(
        lin <= 0.0031308,
        np.float32(12.92) * lin,
        np.float32(1.055) * (lin ** np.float32(1.0 / 2.4)) - np.float32(0.055),
    )
    return np.clip(srgb, 0.0, 1.0)


def _hue_weight(hue_rad: np.ndarray, center_rad: float, half_width_rad: float) -> np.ndarray:
    two_pi = np.float32(2.0 * np.pi)
    pi = np.float32(np.pi)
    diff = (hue_rad - np.float32(center_rad) + pi) % two_pi - pi
    t = np.clip(np.abs(diff) / np.float32(half_width_rad), 0.0, 1.0)
    return np.float32(0.5) * (np.float32(1.0) + np.cos(pi * t))


def _hue_deg_to_ab(hue_deg: float, strength: float) -> tuple[np.float32, np.float32]:
    rad = np.deg2rad(hue_deg)
    mag = float(strength) * 0.45
    return np.float32(mag * np.cos(rad)), np.float32(mag * np.sin(rad))


def apply_color_and_grading(
    srgb_in: np.ndarray, spec: FilmStockSpec, edits: EditParams
) -> np.ndarray:
    """Apply film stock hue geometry, 8-band HSL mixer, vibrance/sat, mono, and 3-way grading."""
    fb = get_film_base_profile(spec)
    strength = edits.stock_strength
    fb_w = film_base_weight(edits, spec)
    oklab = _srgb_display_to_oklab(srgb_in)
    L = oklab[..., 0]
    a = oklab[..., 1]
    b = oklab[..., 2]

    C = np.sqrt(a * a + b * b + np.float32(1e-10))
    hue = np.arctan2(b, a)

    rot_scale = strength * (1.0 - fb.hue_rot_damp * fb_w)
    rot = np.float32(rot_scale) * (
        np.float32(spec.hue_rot_red_rad) * _hue_weight(hue, 0.48, 0.70)
        + np.float32(spec.hue_rot_green_rad) * _hue_weight(hue, 2.45, 0.75)
        + np.float32(spec.hue_rot_blue_rad) * _hue_weight(hue, -1.75, 0.70)
    )

    hsl_sat_mult = np.ones_like(C)
    hsl_lum_shift = np.zeros_like(L)
    chroma_gate = np.clip(C / np.float32(0.025), 0.0, 1.0)
    for band in HSL_BANDS:
        adj = edits.hsl[band]
        band_scale = spec.chroma_band_scale.get(band, 1.0)
        if fb_w > 1e-4 and band_scale < 1.0:
            band_scale = band_scale + fb.desat_band_recover * fb_w * (1.0 - band_scale)
        stock_chroma_delta = (band_scale - 1.0) * strength
        if (
            abs(adj.hue) < 1e-3
            and abs(adj.sat) < 1e-3
            and abs(adj.lum) < 1e-3
            and abs(stock_chroma_delta) < 1e-3
        ):
            continue
        center_rad, half_w = _HSL_CENTER_RAD[band]
        w_band = _hue_weight(hue, center_rad, half_w) * chroma_gate
        if abs(adj.hue) >= 1e-3:
            rot = rot + np.float32(math.radians(adj.hue)) * w_band
        if abs(adj.sat) >= 1e-3 or abs(stock_chroma_delta) >= 1e-3:
            band_sat_delta = float(adj.sat) / 100.0 + stock_chroma_delta
            hsl_sat_mult = hsl_sat_mult + np.float32(band_sat_delta) * w_band
        if abs(adj.lum) >= 1e-3:
            hsl_lum_shift = hsl_lum_shift + np.float32(adj.lum / 100.0 * 0.14) * w_band

    hue_new = hue + rot
    hsl_sat_mult = np.maximum(hsl_sat_mult, np.float32(0.0))
    L = np.clip(L + hsl_lum_shift, 0.0, 1.0)

    stock_sat = 1.0 + strength * (spec.saturation_boost - 1.0)
    user_sat = max(0.0, 1.0 + edits.saturation / 100.0)
    base_sat = np.float32(stock_sat * user_sat)

    skin_mask = _hue_weight(hue, 0.75, 0.42) * np.clip(
        np.float32(1.0) - np.abs(C - np.float32(0.06)) / np.float32(0.08), 0.0, 1.0
    )
    effective_sat = base_sat * (np.float32(1.0) - np.float32(0.28) * skin_mask) + np.float32(
        0.28
    ) * skin_mask * np.float32(stock_sat)

    if abs(edits.vibrance) > 1e-3:
        vib = np.float32(edits.vibrance / 100.0)
        low_chroma = np.exp(-C / np.float32(0.095))
        skin_damp = np.float32(1.0) - np.float32(0.55) * skin_mask
        vib_mult = np.maximum(
            np.float32(0.0), np.float32(1.0) + vib * np.float32(0.85) * low_chroma * skin_damp
        )
        effective_sat = effective_sat * vib_mult

    if fb_w > 1e-4 and not spec.is_monochrome:
        fb_vib = fb.vib_gain * fb_w * min(1.0, max(0.25, spec.saturation_boost))
        clean_low_c = np.exp(-C / np.float32(fb.vib_chroma_decay))
        fb_skin_damp = np.float32(1.0) - np.float32(fb.vib_skin_damp) * skin_mask
        effective_sat = effective_sat * (
            np.float32(1.0 + fb.sat_micro_gain * fb_w * min(1.0, spec.saturation_boost))
            + np.float32(fb_vib) * clean_low_c * fb_skin_damp
        )

    C_new = C * effective_sat * hsl_sat_mult
    if fb_w > 1e-4 and not spec.is_monochrome:
        knee = np.float32(fb.chroma_knee)
        C_new = np.where(
            C_new > knee,
            knee + (C_new - knee) * np.float32(1.0 - fb.chroma_knee_damp * fb_w),
            C_new,
        )
    a = C_new * np.cos(hue_new)
    b = C_new * np.sin(hue_new)

    if spec.is_monochrome and strength > 1e-4:
        mono_w = np.clip(strength, 0.0, 1.0)
        a = a * np.float32(1.0 - mono_w)
        b = b * np.float32(1.0 - mono_w)
        rw, gw, bw = spec.mono_weights
        lin_rgb = srgb_in ** np.float32(2.2)
        pan_luma = (
            np.float32(rw) * lin_rgb[..., 0]
            + np.float32(gw) * lin_rgb[..., 1]
            + np.float32(bw) * lin_rgb[..., 2]
        )
        std_luma = (
            np.float32(0.2126) * lin_rgb[..., 0]
            + np.float32(0.7152) * lin_rgb[..., 1]
            + np.float32(0.0722) * lin_rgb[..., 2]
        )
        l_shift = np.clip((pan_luma - std_luma) * np.float32(0.28 * mono_w), -0.08, 0.08)
        L = np.clip(L + l_shift, 0.0, 1.0)

    bal = np.float32(edits.grade_balance / 100.0 * 0.22)
    L_bal = np.clip(L + bal * np.float32(4.0) * L * (np.float32(1.0) - L), 0.0, 1.0)
    # Blending (default 50 -> exact exponent 2.2 preserving legacy parity)
    blend_exp = np.float32(max(0.7, min(4.2, 2.2 + (50.0 - float(edits.grade_blending)) * 0.028)))
    w_shad = (np.float32(1.0) - L_bal) ** blend_exp
    w_mid = np.float32(4.0) * L_bal * (np.float32(1.0) - L_bal)
    w_high = L_bal ** blend_exp

    sh_tint_scale = strength * (1.0 - fb.tint_damp_shadows * fb_w)
    mid_tint_scale = strength * (1.0 - fb.tint_damp_midtones * fb_w)
    hi_tint_scale = strength * (1.0 - fb.tint_damp_highlights * fb_w)

    sa, sb = _hue_deg_to_ab(spec.shadows_hue_deg, spec.shadows_strength * sh_tint_scale)
    ma, mb = _hue_deg_to_ab(spec.midtones_hue_deg, spec.midtones_strength * mid_tint_scale)
    ha, hb = _hue_deg_to_ab(spec.highlights_hue_deg, spec.highlights_strength * hi_tint_scale)

    usa, usb = _hue_deg_to_ab(edits.grade_shadows_hue, (edits.grade_shadows_sat / 100.0) * 0.14)
    uma, umb = _hue_deg_to_ab(edits.grade_midtones_hue, (edits.grade_midtones_sat / 100.0) * 0.12)
    uha, uhb = _hue_deg_to_ab(edits.grade_highlights_hue, (edits.grade_highlights_sat / 100.0) * 0.14)

    a = a + w_shad * (sa + usa) + w_mid * (ma + uma) + w_high * (ha + uha)
    b = b + w_shad * (sb + usb) + w_mid * (mb + umb) + w_high * (hb + uhb)
    sh_lum = np.float32(edits.grade_shadows_lum / 100.0 * 0.14)
    mid_lum = np.float32(edits.grade_midtones_lum / 100.0 * 0.14)
    hi_lum = np.float32(edits.grade_highlights_lum / 100.0 * 0.14)
    if abs(float(sh_lum)) > 1e-5 or abs(float(mid_lum)) > 1e-5 or abs(float(hi_lum)) > 1e-5:
        L = np.clip(L + w_shad * sh_lum + w_mid * mid_lum + w_high * hi_lum, 0.0, 1.0)

    return _oklab_to_srgb_display(np.stack([L, a, b], axis=-1))


def apply_vignette(
    img: np.ndarray,
    edits: EditParams,
    *,
    uv_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Apply smooth radial optical vignette in final cropped display sRGB space."""
    if abs(edits.vignette) < 1e-3:
        return img
    h, w, _ = img.shape
    if uv_box is not None:
        vx0, vy0, vx1, vy1 = uv_box
        ys = np.linspace(vy0 * 2.0 - 1.0, vy1 * 2.0 - 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(vx0 * 2.0 - 1.0, vx1 * 2.0 - 1.0, w, dtype=np.float32)[None, :]
    else:
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r = np.sqrt(xs * xs + ys * ys) * np.float32(0.70710678)
    mid = np.float32(edits.vignette_midpoint / 100.0)
    mask = _smoothstep(float(mid * 0.45), 1.05, r)
    amt = np.float32((edits.vignette / 100.0) * 0.65)
    if amt < 0.0:
        gain = np.maximum(np.float32(0.08), np.float32(1.0) + amt * mask)
        return np.clip(img * gain[..., None], 0.0, 1.0)
    return np.clip(img + amt * mask[..., None] * (np.float32(1.0) - img), 0.0, 1.0)


def _hash2d_signed(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic uint32 splitmix-style 2D hash returning float32 in [-1, 1]."""
    with np.errstate(over="ignore"):
        h = (ix.astype(np.uint32) * np.uint32(0x9E3779B1)) ^ (iy.astype(np.uint32) * np.uint32(0x85EBCA77)) ^ np.uint32(seed)
        h ^= h >> np.uint32(16)
        h *= np.uint32(0x7FEB352D)
        h ^= h >> np.uint32(15)
        h *= np.uint32(0x846CA68B)
        h ^= h >> np.uint32(16)
    return (h.astype(np.float32) * np.float32(1.0 / 2147483647.5)) - np.float32(1.0)


def _sample_value_noise(gx: np.ndarray, gy: np.ndarray, seed: int) -> np.ndarray:
    ix0 = np.floor(gx).astype(np.int32)
    iy0 = np.floor(gy).astype(np.int32)
    fx = (gx - ix0.astype(np.float32))
    fy = (gy - iy0.astype(np.float32))
    ux = fx * fx * (np.float32(3.0) - np.float32(2.0) * fx)
    uy = fy * fy * (np.float32(3.0) - np.float32(2.0) * fy)
    v00 = _hash2d_signed(ix0, iy0, seed)
    v10 = _hash2d_signed(ix0 + 1, iy0, seed)
    v01 = _hash2d_signed(ix0, iy0 + 1, seed)
    v11 = _hash2d_signed(ix0 + 1, iy0 + 1, seed)
    a = v00 + (v10 - v00) * ux
    b = v01 + (v11 - v01) * ux
    return a + (b - a) * uy


def _eval_monotone_curve(pts: list[tuple[float, float]] | tuple[tuple[float, float], ...], xs: np.ndarray) -> np.ndarray:
    """Evaluate monotone cubic Hermite curve matching frontend evaluateMonotoneCurve()."""
    if not pts:
        return np.full_like(xs, 0.5, dtype=np.float32)
    if len(pts) == 1:
        return np.full_like(xs, float(pts[0][1]), dtype=np.float32)
    n = len(pts)
    px = [float(p[0]) for p in pts]
    py = [float(p[1]) for p in pts]
    slopes = [0.0] * n
    slopes[0] = (py[1] - py[0]) / max(1e-5, px[1] - px[0])
    slopes[n - 1] = (py[n - 1] - py[n - 2]) / max(1e-5, px[n - 1] - px[n - 2])
    for i in range(1, n - 1):
        s_l = (py[i] - py[i - 1]) / max(1e-5, px[i] - px[i - 1])
        s_r = (py[i + 1] - py[i]) / max(1e-5, px[i + 1] - px[i])
        slopes[i] = 0.0 if (s_l * s_r <= 0.0) else (s_l + s_r) * 0.5

    out = np.empty_like(xs, dtype=np.float32)
    out[xs <= px[0]] = py[0]
    out[xs >= px[-1]] = py[-1]
    for i in range(n - 1):
        x0, y0 = px[i], py[i]
        x1, y1 = px[i + 1], py[i + 1]
        h = max(1e-5, x1 - x0)
        mask = (xs >= x0) & (xs <= x1)
        if not np.any(mask):
            continue
        t = (xs[mask] - np.float32(x0)) / np.float32(h)
        t2 = t * t
        t3 = t2 * t
        m0 = np.float32(slopes[i])
        m1 = np.float32(slopes[i + 1])
        val = (
            (np.float32(2.0) * t3 - np.float32(3.0) * t2 + np.float32(1.0)) * np.float32(y0)
            + (t3 - np.float32(2.0) * t2 + t) * np.float32(h) * m0
            + (np.float32(-2.0) * t3 + np.float32(3.0) * t2) * np.float32(y1)
            + (t3 - t2) * np.float32(h) * m1
        )
        out[mask] = np.clip(val, 0.0, 1.0)
    return out


def apply_film_grain(
    rgb_u8: np.ndarray,
    edits: EditParams,
    *,
    uv_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    full_dims: tuple[int, int] | None = None,
) -> np.ndarray:
    """Apply coordinate-seeded, tile-invariant, resolution-independent film grain.

    Every sample is keyed strictly by normalized full-image coordinates (u, v) in [0, 1]
    mapped onto a canonical grain lattice so Fit preview, 512x512 tiles, and full-res
    Export match seamlessly with zero boundary artifacts.
    """
    density = float(getattr(edits, "grain_density", 0.0) or 0.0)
    if density <= 1e-4:
        return rgb_u8
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    if h <= 0 or w <= 0:
        return rgb_u8

    raw_size = getattr(edits, "grain_size", 35.0)
    size = max(0.0, min(100.0, 35.0 if raw_size is None else float(raw_size)))
    raw_rough = getattr(edits, "grain_roughness", 50.0)
    rough = max(0.0, min(100.0, 50.0 if raw_rough is None else float(raw_rough))) / 100.0

    # Canonical lattice sized relative to normalized image short side so grain size
    # stays physically constant across preview, tile, and full-res export resolutions.
    if full_dims is not None and full_dims[0] > 0 and full_dims[1] > 0:
        fw, fh = float(full_dims[0]), float(full_dims[1])
        short_aspect = min(fw, fh)
        lat_w = (fw / short_aspect)
        lat_h = (fh / short_aspect)
    else:
        lat_w, lat_h = (float(w) / max(1.0, min(w, h))), (float(h) / max(1.0, min(w, h)))

    # Base frequency in lattice cells per image short edge:
    # At size=35, fine=1.45x (~1.1px crisp sand on 853px preview short edge),
    # coarse=0.38x (~4px organic clumps) so roughness visibly changes grain structure.
    base_freq = 900.0 / (0.65 + (size / 100.0) * 2.8)
    vx0, vy0, vx1, vy1 = uv_box
    du = (vx1 - vx0) / float(w)
    dv = (vy1 - vy0) / float(h)
    us = (vx0 + (np.arange(w, dtype=np.float32) + np.float32(0.5)) * np.float32(du))[None, :]
    vs = (vy0 + (np.arange(h, dtype=np.float32) + np.float32(0.5)) * np.float32(dv))[:, None]

    gx = us * np.float32(lat_w * base_freq)
    gy = vs * np.float32(lat_h * base_freq)
    # Higher roughness mixes irregular low-frequency clumping into uniform fine crystal grain.
    # RMS-normalize weights so changing roughness alters texture/clumpiness, not perceived strength.
    fine = _sample_value_noise(gx * np.float32(1.45), gy * np.float32(1.45), 0xC8013EA4)
    coarse = _sample_value_noise(gx * np.float32(0.38), gy * np.float32(0.38), 0xA341316C)
    w_fine = 1.0 - 0.65 * rough
    w_coarse = 0.85 * rough
    rms_inv = 1.0 / math.sqrt(w_fine * w_fine + w_coarse * w_coarse)
    raw_noise = (fine * np.float32(w_fine) + coarse * np.float32(w_coarse)) * np.float32(rms_inv)

    # Exposure-mapped grain weight curve (default flat = 1.0 everywhere)
    rgb_f = rgb_u8.astype(np.float32)
    luma = (
        np.float32(0.2126) * rgb_f[..., 0]
        + np.float32(0.7152) * rgb_f[..., 1]
        + np.float32(0.0722) * rgb_f[..., 2]
    ) * np.float32(1.0 / 255.0)
    pts = list(getattr(edits, "grain_curve", ()) or ((0.0, 0.5), (0.5, 0.5), (1.0, 0.5)))
    lut_x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut_y = _eval_monotone_curve(pts, lut_x)
    luma_idx = np.clip((luma * np.float32(255.0) + np.float32(0.5)).astype(np.int32), 0, 255)
    # 0.5 on the Grain Exposure Map represents 1.0x nominal density (0.0=off, 1.0=2.0x boost)
    curve_w = lut_y[luma_idx] * np.float32(2.0)
    amp = np.float32((density / 100.0) * 42.0)
    delta = raw_noise * curve_w * amp
    return np.clip(rgb_f + delta[..., None], 0.0, 255.0).astype(np.uint8)
