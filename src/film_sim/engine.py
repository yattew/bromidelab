"""Lightroom-grade linear-to-display RAW processing engine with grain-free film simulations."""

import math

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, minimum_filter

from film_sim.denoise import (
    apply_multiscale_denoise,
    estimate_noise_sigma,
    run_oidn_subgrid,
)
from film_sim.models import (
    DEFAULT_CURVE_POINTS,
    HSL_BANDS,
    EditParams,
    FilmStockSpec,
    STOCK_SPECS,
    get_stock_spec,
)

# Linear Rec.2020 -> Linear sRGB matrix (D65)
_REC2020_TO_SRGB = np.array(
    [
        [1.6604910, -0.5876411, -0.0728499],
        [-0.1245505, 1.1328999, -0.0083494],
        [-0.0181508, -0.1005789, 1.1187297],
    ],
    dtype=np.float32,
)

# Linear sRGB -> LMS -> OKLab matrices (Björn Ottosson exact formulation)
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

_STOCK_CURVE_CACHE: dict[str, np.ndarray] = {}
_USER_CURVE_CACHE: dict[tuple[tuple[float, float], ...], np.ndarray] = {}


def _get_stock_curve_lut(spec: FilmStockSpec) -> np.ndarray:
    """Build and cache a 4096-entry monotonic PCHIP tone curve LUT for a film stock."""
    if spec.stock_id not in _STOCK_CURVE_CACHE:
        nodes_x = np.array([n[0] for n in spec.tone_curve_nodes], dtype=np.float64)
        nodes_y = np.array([n[1] for n in spec.tone_curve_nodes], dtype=np.float64)
        pchip = PchipInterpolator(nodes_x, nodes_y)
        grid_x = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
        _STOCK_CURVE_CACHE[spec.stock_id] = np.clip(pchip(grid_x), 0.0, 1.0).astype(np.float32)
    return _STOCK_CURVE_CACHE[spec.stock_id]


def _get_user_curve_lut(points: list[tuple[float, float]]) -> np.ndarray | None:
    """Return a 4096-entry PCHIP LUT for custom curve points, or None if effectively identity."""
    if len(points) < 2:
        return None
    if all(abs(x - y) < 1e-3 for x, y in points):
        return None
    key = tuple((round(x, 4), round(y, 4)) for x, y in points)
    if key not in _USER_CURVE_CACHE:
        if len(_USER_CURVE_CACHE) > 64:
            _USER_CURVE_CACHE.clear()
        xs = np.array([p[0] for p in key], dtype=np.float64)
        ys = np.array([p[1] for p in key], dtype=np.float64)
        pchip = PchipInterpolator(xs, ys)
        grid_x = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
        _USER_CURVE_CACHE[key] = np.clip(pchip(grid_x), 0.0, 1.0).astype(np.float32)
    return _USER_CURVE_CACHE[key]


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - np.float32(edge0)) / np.float32(edge1 - edge0), 0.0, 1.0)
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def _resize_float_2d(arr: np.ndarray, target_h: int, target_w: int, *, down: bool = False) -> np.ndarray:
    interp = cv2.INTER_AREA if down else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(arr, (target_w, target_h), interpolation=interp), dtype=np.float32)


def _resize_float_rgb(arr: np.ndarray, target_h: int, target_w: int, *, down: bool = False) -> np.ndarray:
    """Resize unbounded float32 (H, W, 3) using fast OpenCV SIMD area/bilinear interpolation."""
    src_h, src_w, _ = arr.shape
    if src_h == target_h and src_w == target_w:
        return arr
    interp = cv2.INTER_AREA if down else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(arr, (target_w, target_h), interpolation=interp), dtype=np.float32)


def _fast_blur_2d(arr: np.ndarray, sigma_px: float) -> np.ndarray:
    """Fast area-downsampled OpenCV Gaussian blur for a single 2D float32 plane."""
    if sigma_px <= 0.35:
        return arr.copy()
    h, w = arr.shape
    stride = max(1, int(sigma_px // 2.5))
    if stride <= 1:
        return cv2.GaussianBlur(arr, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
    coarse_h = max(8, h // stride)
    coarse_w = max(8, w // stride)
    coarse = _resize_float_2d(arr, coarse_h, coarse_w, down=True)
    blurred_coarse = cv2.GaussianBlur(coarse, (0, 0), sigma_px / float(stride), borderType=cv2.BORDER_REFLECT)
    return _resize_float_2d(blurred_coarse, h, w, down=False)


def _fast_blur_rgb(arr: np.ndarray, sigma_px: float) -> np.ndarray:
    """Fast area-downsampled OpenCV Gaussian blur preserving point highlights and HDR tails."""
    if sigma_px <= 0.35:
        return arr.copy()
    h, w, _ = arr.shape
    stride = max(1, int(sigma_px // 2.5))
    if stride <= 1:
        return cv2.GaussianBlur(arr, (0, 0), sigma_px, borderType=cv2.BORDER_REFLECT)
    coarse_h = max(8, h // stride)
    coarse_w = max(8, w // stride)
    coarse = _resize_float_rgb(arr, coarse_h, coarse_w, down=True)
    sigma_c = sigma_px / float(stride)
    blurred_coarse = cv2.GaussianBlur(coarse, (0, 0), sigma_c, borderType=cv2.BORDER_REFLECT)
    return _resize_float_rgb(blurred_coarse, h, w, down=False)


def _modern_weight(edits: EditParams) -> float:
    """Normalized Modern Film strength (0.0 in Accurate mode; 0.35..1.0 in Modern mode)."""
    if not edits.modern_film:
        return 0.0
    return 0.35 + 0.65 * min(1.0, max(0.0, float(edits.stock_strength)))


def _apply_precurve_wb_exposure(
    img: np.ndarray, spec: FilmStockSpec, edits: EditParams
) -> np.ndarray:
    """Apply multiplicative EV exposure bias and luminance-preserving WB/tint in linear Rec.2020."""
    strength = edits.stock_strength
    mod_w = _modern_weight(edits)
    wb_damp = 1.0 - mod_w * (0.28 if abs(spec.native_wb_shift_k) > 200.0 else 0.15)
    tint_damp = 1.0 - mod_w * 0.35
    ev_gain = np.float32(2.0 ** edits.exposure_ev)
    t_norm = (spec.native_wb_shift_k * wb_damp * strength + edits.wb_temp_k) / 1000.0
    tint_norm = (spec.native_tint_shift * tint_damp * strength + edits.wb_tint) / 15.0

    r_g = float(np.exp(0.16 * t_norm + 0.04 * tint_norm))
    g_g = float(np.exp(-0.10 * tint_norm))
    b_g = float(np.exp(-0.18 * t_norm + 0.04 * tint_norm))
    luma_norm = 0.2627 * r_g + 0.6780 * g_g + 0.0593 * b_g
    gains = np.array([r_g, g_g, b_g], dtype=np.float32) * (ev_gain / np.float32(luma_norm))
    return img * gains


def _apply_linear_capture_sharpen(
    img: np.ndarray,
    sharpen_pct: float,
    *,
    is_proxy: bool = False,
    modern_w: float = 0.0,
    noise_sigma: float | None = None,
) -> np.ndarray:
    """Noise-masked damped Richardson-Lucy capture deconvolution + micro-acutance."""
    base_s = float(sharpen_pct) / 100.0
    if base_s <= 1e-3:
        return img
    sharp_s = min(1.0, base_s * (1.0 + 0.48 * modern_w) + 0.22 * modern_w)

    sig_ans = float(noise_sigma) if noise_sigma is not None else estimate_noise_sigma(img)
    h, w, _ = img.shape
    out = np.empty_like(img)
    strip_rows = 1024
    pad = 0 if h <= strip_rows else 32

    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        sy0 = max(0, y0 - pad)
        sy1 = min(h, y1 + pad)
        strip = img[sy0:sy1]

        r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
        y_lin = np.maximum(
            np.float32(0.2627) * r + np.float32(0.6780) * g + np.float32(0.0593) * b,
            np.float32(1e-5),
        )
        cr = r - y_lin
        cb = b - y_lin

        guide_s = np.sqrt(y_lin + np.float32(0.0018))
        b1 = cv2.GaussianBlur(guide_s, (0, 0), 1.0 if is_proxy else 1.4, borderType=cv2.BORDER_REFLECT)
        b2 = cv2.GaussianBlur(guide_s, (0, 0), 2.5 if is_proxy else 3.6, borderType=cv2.BORDER_REFLECT)
        struct = np.abs(b1 - b2)
        noise_mult = 1.40 + 0.42 * modern_w
        thr = max(0.0055 + 0.0018 * modern_w, sig_ans * noise_mult)
        mask = np.clip((struct - np.float32(thr)) / np.float32(thr * 1.5), 0.0, 1.0)
        mask = cv2.GaussianBlur(mask, (0, 0), 0.9, borderType=cv2.BORDER_REFLECT)

        sigma_psf = 0.60 if is_proxy else 0.85
        damp = max(0.008, sig_ans * 1.6)
        est = y_lin.copy()
        for _ in range(5 if is_proxy else 7):
            conv = cv2.GaussianBlur(est, (5, 5), sigma_psf, borderType=cv2.BORDER_REFLECT)
            rel = y_lin / np.maximum(conv, np.float32(damp))
            err = cv2.GaussianBlur(rel, (5, 5), sigma_psf, borderType=cv2.BORDER_REFLECT)
            step_upd = np.clip(err, np.float32(0.86), np.float32(1.16))
            est = np.clip(est * (np.float32(1.0) + mask * (step_upd - np.float32(1.0))), np.float32(1e-5), None)

        iso_clean = 1.0 / (1.0 + (sig_ans / 0.008) ** 2)
        est_g = np.sqrt(est + np.float32(0.0018))
        fine = est_g - cv2.GaussianBlur(est_g, (0, 0), 1.05 if is_proxy else 1.45, borderType=cv2.BORDER_REFLECT)
        acuity = np.clip(
            fine * mask * np.float32(sharp_s * (0.55 + 0.16 * modern_w) * (0.35 + 0.65 * iso_clean)),
            np.float32(-0.07),
            np.float32(0.065),
        )
        y_acuity = np.maximum((est_g + acuity) ** 2 - np.float32(0.0018), np.float32(1e-5))
        y_out = y_lin + np.float32(min(1.5, sharp_s * 1.32)) * mask * (y_acuity - y_lin)
        y_final = np.clip(y_out, y_lin * np.float32(0.55), y_lin * np.float32(1.55))

        r_out = y_final + cr
        b_out = y_final + cb
        g_out = (y_final - np.float32(0.2627) * r_out - np.float32(0.0593) * b_out) / np.float32(0.6780)

        top_crop = y0 - sy0
        bot_crop = top_crop + (y1 - y0)
        out[y0:y1, :, 0] = np.maximum(r_out[top_crop:bot_crop], np.float32(0.0))
        out[y0:y1, :, 1] = np.maximum(g_out[top_crop:bot_crop], np.float32(0.0))
        out[y0:y1, :, 2] = np.maximum(b_out[top_crop:bot_crop], np.float32(0.0))

    return out


def _apply_linear_tone_recovery_and_dehaze(
    img: np.ndarray, edits: EditParams
) -> np.ndarray:
    """Scene-referred Highlights/Shadows/Whites recovery & atmospheric Dehaze."""
    mod_w = _modern_weight(edits)
    eff_hi = edits.highlights
    eff_sh = edits.shadows + 32.0 * mod_w
    eff_wh = edits.whites - 14.0 * mod_w
    has_recovery = (
        abs(eff_hi) > 1e-3
        or abs(eff_sh) > 1e-3
        or abs(eff_wh) > 1e-3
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
            sh_upper = 0.28 - 0.14 * mod_w if abs(edits.shadows) < 1e-3 else 0.28
            w_sh = np.float32(1.0) - _smoothstep(0.008, sh_upper, y_lin)
            scale_log += np.float32(eff_sh / 100.0 * 1.25) * w_sh
        if abs(eff_wh) > 1e-3:
            w_wh = _smoothstep(0.38, 1.45, y_lin)
            scale_log += np.float32(eff_wh / 100.0 * 0.95) * w_wh
        out = out * (np.float32(2.0) ** scale_log[..., None])

    if abs(edits.dehaze) > 1e-3:
        d = edits.dehaze / 100.0
        h, w, _ = out.shape
        # Coarse dark-channel transmission on ~128px map for fast halo-free veil removal
        coarse_w = min(128, max(24, w // 8))
        coarse_h = max(16, int(round(h * (coarse_w / w))))
        coarse = _resize_float_rgb(out, coarse_h, coarse_w, down=True)
        dark_c = minimum_filter(np.min(coarse, axis=-1), size=5, mode="reflect")
        veil_c = _fast_blur_2d(dark_c, max(1.5, coarse_w * 0.04))
        veil = _resize_float_2d(veil_c, h, w, down=False)
        if d > 0:
            strength = np.float32(min(0.82, 0.72 * d))
            airlight = np.clip(veil * np.float32(0.85), 0.0, np.float32(0.45))[..., None]
            t = np.maximum(np.float32(0.28), np.float32(1.0) - strength * np.clip(veil * np.float32(2.2), 0.0, 1.0))[..., None]
            out = np.maximum(np.float32(0.0), (out - strength * airlight) / t)
        else:
            mist = np.float32(-d * 0.16)
            out = out * (np.float32(1.0) - mist * np.float32(0.45)) + mist * np.float32(0.25)

    return out


def _apply_bloom_and_halation(
    img: np.ndarray,
    spec: FilmStockSpec,
    edits: EditParams,
    *,
    ref_width: int | None = None,
) -> np.ndarray:
    """Physical Triple-Scale MTF Highlight Bloom + Dual-Stage Emulsion Backscatter Halation."""
    _, w, _ = img.shape
    ref_w = int(ref_width) if ref_width else w
    out = img

    # 1) MTF Highlight Bloom (clean shadows stay deep black while bright regions glow silky)
    bloom_amt = edits.bloom / 100.0
    if bloom_amt > 1e-3:
        y = (
            np.float32(0.2627) * out[..., 0]
            + np.float32(0.6780) * out[..., 1]
            + np.float32(0.0593) * out[..., 2]
        )
        w_bloom = np.clip((y - np.float32(0.26)) / np.float32(0.75), 0.0, 1.0)
        w_bloom = w_bloom * w_bloom * (np.float32(3.0) - np.float32(2.0) * w_bloom)
        src_b = out * w_bloom[..., None]

        r_norm = edits.bloom_radius / 100.0
        base_r = max(1.0, (0.004 + 0.028 * r_norm) * ref_w)
        veil = (
            np.float32(0.42) * _fast_blur_rgb(src_b, base_r * 0.35)
            + np.float32(0.36) * _fast_blur_rgb(src_b, base_r * 1.15)
            + np.float32(0.22) * _fast_blur_rgb(src_b, base_r * 2.80)
        )
        roll = np.float32(1.0) / (np.float32(1.0) + np.float32(0.35) * out)
        out = out + veil * np.float32(bloom_amt * 0.72) * roll

    # 2) Physical Emulsion Backscatter Halation (Tight Crimson Rim -> Exponential Amber-Orange Aura)
    hal_amt = edits.halation / 100.0
    if hal_amt > 1e-3:
        y2 = (
            np.float32(0.2627) * out[..., 0]
            + np.float32(0.6780) * out[..., 1]
            + np.float32(0.0593) * out[..., 2]
        )
        t_norm = edits.halation_threshold / 100.0
        t_low = 0.28 + t_norm * 1.15
        excess = np.maximum(np.float32(0.0), y2 - np.float32(t_low))
        if float(np.max(excess)) > 1e-4:
            # High-contrast highlight edges amplify internal emulsion scatter
            gx = cv2.Sobel(y2, cv2.CV_32F, 1, 0, ksize=3) * np.float32(0.125)
            gy = cv2.Sobel(y2, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.125)
            edge_boost = np.float32(1.0) + np.float32(1.5) * np.clip(
                np.sqrt(gx * gx + gy * gy) * np.float32(1.8), 0.0, 1.0
            )
            energy = (excess * edge_boost)[..., None] * (
                out / np.maximum(y2[..., None], np.float32(0.05))
            )

            sp_norm = edits.halation_spread / 100.0
            s_base = max(1.2, (0.0022 + 0.014 * sp_norm) * ref_w)
            h_core = _fast_blur_rgb(energy, s_base * 0.45)
            h_mid = _fast_blur_rgb(energy, s_base * 1.40)
            h_wide = _fast_blur_rgb(energy, s_base * 3.20)

            c_red = np.array([1.0, 0.12, 0.015], dtype=np.float32)
            c_amber = np.array([0.95, 0.38, 0.06], dtype=np.float32)
            halo = (
                h_core * c_red * np.float32(0.55)
                + h_mid * (np.float32(0.65) * c_red + np.float32(0.35) * c_amber) * np.float32(0.50)
                + h_wide * c_amber * np.float32(0.30)
            ) * np.float32(hal_amt * 1.25)
            out = out + halo

    return out


def _rec2020_to_soft_srgb_linear(rec2020: np.ndarray) -> np.ndarray:
    """Convert linear Rec.2020 to linear sRGB with gentle out-of-gamut saturation rolloff."""
    srgb = rec2020 @ _REC2020_TO_SRGB.T
    neg = np.min(srgb, axis=-1, keepdims=True)
    if float(np.min(neg)) < 0.0:
        luma = 0.2126 * srgb[..., 0:1] + 0.7152 * srgb[..., 1:2] + 0.0722 * srgb[..., 2:3]
        luma_pos = np.maximum(luma, np.float32(0.0))
        denom = np.maximum(luma_pos - neg, np.float32(1e-6))
        t = np.where(neg < 0.0, luma_pos / denom, np.float32(1.0))
        t = np.clip(t, 0.0, 1.0)
        srgb = luma_pos + t * (srgb - luma_pos)
    return np.maximum(srgb, np.float32(0.0))


def _apply_stock_channel_mix(
    srgb_lin: np.ndarray, spec: FilmStockSpec, stock_strength: float
) -> np.ndarray:
    """Apply optional spectral coupler cross-routing matrix in linear sRGB."""
    if spec.channel_mix_matrix is None or stock_strength <= 1e-4:
        return srgb_lin
    w = min(float(stock_strength), 1.0)
    target = np.array(spec.channel_mix_matrix, dtype=np.float32)
    mat = np.eye(3, dtype=np.float32) * np.float32(1.0 - w) + target * np.float32(w)
    return np.maximum(srgb_lin @ mat.T, np.float32(0.0))


def _apply_hd_tone_curve(
    srgb_lin: np.ndarray,
    spec: FilmStockSpec,
    stock_strength: float,
    *,
    modern_w: float = 0.0,
) -> np.ndarray:
    """Map scene-linear RGB through blended neutral-to-stock H&D tone curve."""
    neutral = STOCK_SPECS["neutral"]
    ev = np.log2(np.maximum(srgb_lin, np.float32(1e-5)) / np.float32(0.18))

    base_onset = neutral.shoulder_onset_ev + stock_strength * (spec.shoulder_onset_ev - neutral.shoulder_onset_ev)
    if modern_w > 1e-4:
        base_onset = base_onset + 0.55 * max(0.0, 5.8 - base_onset) * modern_w
    onset = np.float32(base_onset)
    max_ev = np.float32(4.5)
    headroom = np.maximum(max_ev - onset, np.float32(0.5))
    ev_compressed = np.where(
        ev <= onset,
        ev,
        onset + headroom * np.tanh((ev - onset) / headroom),
    )
    u = np.clip((ev_compressed + np.float32(4.5)) / np.float32(9.0), 0.0, 1.0)

    mean_g = sum(spec.gamma_rgb) / 3.0
    rel_stock = np.array([g / mean_g for g in spec.gamma_rgb], dtype=np.float32)
    rel_stock = np.float32(1.0) + np.float32(1.0 - 0.32 * modern_w) * (rel_stock - np.float32(1.0))
    rel_g = np.float32(1.0) + np.float32(stock_strength) * (rel_stock - np.float32(1.0))
    u = np.clip(np.float32(0.5) + rel_g * (u - np.float32(0.5)), 0.0, 1.0)

    n_lut = _get_stock_curve_lut(neutral)
    s_lut = _get_stock_curve_lut(spec)
    if modern_w > 1e-4:
        # Gently open severely crushed analog toes (e.g. Velvia/Kodachrome) without graying black point
        toe_w = np.float32(0.58 * modern_w) * (np.linspace(1.0, 0.0, len(n_lut), dtype=np.float32) ** np.float32(1.8))
        s_lut = np.where(s_lut < n_lut, s_lut + toe_w * (n_lut - s_lut), s_lut)
    blended_lut = np.clip(
        n_lut + np.float32(stock_strength) * (s_lut - n_lut), 0.0, 1.0
    )
    if modern_w > 1e-4:
        blended_lut = np.clip(
            blended_lut + np.float32(0.032 * modern_w) * blended_lut * ((np.float32(1.0) - blended_lut) ** np.float32(2.6)),
            0.0,
            1.0,
        )

    idx_f = u * np.float32(len(blended_lut) - 1)
    idx0 = np.floor(idx_f).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, len(blended_lut) - 1)
    frac = idx_f - idx0
    return blended_lut[idx0] * (np.float32(1.0) - frac) + blended_lut[idx1] * frac


def _effective_clarity(edits: EditParams) -> float:
    return max(-100.0, min(100.0, float(edits.clarity) + 14.0 * _modern_weight(edits)))


def _precompute_clarity_coarse(
    img: np.ndarray,
    spec: FilmStockSpec,
    edits: EditParams,
    *,
    ref_width: int | None = None,
) -> tuple[np.ndarray, int, int] | None:
    """Compute seam-free low-pass luminance grid for midtone Clarity across full image."""
    if abs(_effective_clarity(edits)) <= 1e-3:
        return None
    h, w, _ = img.shape
    ref_w = int(ref_width) if ref_width else w
    mod_w = _modern_weight(edits)
    sigma_clar = max(3.5, 0.016 * ref_w)
    step = max(1, int(sigma_clar // 2.5))
    coarse_lin = _apply_stock_channel_mix(
        _rec2020_to_soft_srgb_linear(img[::step, ::step]), spec, edits.stock_strength
    )
    coarse_curve = _apply_hd_tone_curve(coarse_lin, spec, edits.stock_strength, modern_w=mod_w)
    coarse_toned = _apply_display_tone_presence(coarse_curve, edits, is_proxy=True, clarity_coarse=None, skip_clarity_and_sharp=True)
    ch, cw, _ = coarse_toned.shape
    luma_c = (
        np.float32(0.2126) * coarse_toned[..., 0]
        + np.float32(0.7152) * coarse_toned[..., 1]
        + np.float32(0.0722) * coarse_toned[..., 2]
    )
    luma_blur_c = gaussian_filter(luma_c, sigma=sigma_clar / float(step), mode="reflect")
    return luma_blur_c.astype(np.float32), h, w


def _apply_display_tone_presence(
    srgb_curve: np.ndarray,
    edits: EditParams,
    *,
    is_proxy: bool = False,
    clarity_coarse: tuple[np.ndarray, int, int] | None = None,
    strip_y0: int = 0,
    skip_clarity_and_sharp: bool = False,
) -> np.ndarray:
    """Apply Contrast, Blacks, interactive Point Curve, seam-free Clarity, and Luma Sharpening."""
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

    user_lut = _get_user_curve_lut(edits.curve_points)
    if user_lut is not None:
        idx_f = np.clip(img, 0.0, 1.0) * np.float32(len(user_lut) - 1)
        idx0 = np.floor(idx_f).astype(np.int32)
        idx1 = np.minimum(idx0 + 1, len(user_lut) - 1)
        frac = idx_f - idx0
        img = user_lut[idx0] * (np.float32(1.0) - frac) + user_lut[idx1] * frac

    if skip_clarity_and_sharp:
        return img

    eff_clar = _effective_clarity(edits)
    has_clarity = clarity_coarse is not None and abs(eff_clar) > 1e-3
    if has_clarity and clarity_coarse is not None:
        sh, sw, _ = img.shape
        luma = (
            np.float32(0.2126) * img[..., 0]
            + np.float32(0.7152) * img[..., 1]
            + np.float32(0.0722) * img[..., 2]
        )
        luma_blur_c, full_h, full_w = clarity_coarse
        ch, cw = luma_blur_c.shape
        scale_y = ch / float(full_h)
        c_im = Image.fromarray(np.ascontiguousarray(luma_blur_c), mode="F")
        # Sample exact strip extent [strip_y0, strip_y0 + sh] so full-res strips are 100% seamless
        luma_blur_strip = np.asarray(
            c_im.transform(
                (sw, sh),
                Image.Transform.EXTENT,
                (0.0, strip_y0 * scale_y, float(cw), (strip_y0 + sh) * scale_y),
                resample=Image.Resampling.BILINEAR,
            ),
            dtype=np.float32,
        )
        w_mid = np.float32(4.0) * luma * (np.float32(1.0) - luma)
        mod_w = _modern_weight(edits)
        if mod_w > 1e-4 and edits.clarity >= 0.0:
            # Gate subtle clarity punch above dark shadow noise in Modern Film
            w_mid = w_mid * (np.float32(1.0 - mod_w) + np.float32(mod_w) * _smoothstep(0.06, 0.22, luma))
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


def _apply_color_and_grading(
    srgb_in: np.ndarray, spec: FilmStockSpec, edits: EditParams
) -> np.ndarray:
    """Apply film stock hue geometry, 8-band HSL mixer, vibrance/saturation, and 3-way grading."""
    strength = edits.stock_strength
    mod_w = _modern_weight(edits)
    oklab = _srgb_display_to_oklab(srgb_in)
    L = oklab[..., 0]
    a = oklab[..., 1]
    b = oklab[..., 2]

    C = np.sqrt(a * a + b * b + np.float32(1e-10))
    hue = np.arctan2(b, a)

    # 1) Film stock hue rotations (moderated slightly in Modern Film for cleaner hue purity)
    rot_scale = strength * (1.0 - 0.22 * mod_w)
    rot = np.float32(rot_scale) * (
        np.float32(spec.hue_rot_red_rad) * _hue_weight(hue, 0.48, 0.70)
        + np.float32(spec.hue_rot_green_rad) * _hue_weight(hue, 2.45, 0.75)
        + np.float32(spec.hue_rot_blue_rad) * _hue_weight(hue, -1.75, 0.70)
    )

    # 2) Per-band Stock Chroma + 8-Band HSL Color Mixer (hue rotation, chroma multiplier, luminance shift)
    hsl_sat_mult = np.ones_like(C)
    hsl_lum_shift = np.zeros_like(L)
    chroma_gate = np.clip(C / np.float32(0.025), 0.0, 1.0)
    for band in HSL_BANDS:
        adj = edits.hsl[band]
        band_scale = spec.chroma_band_scale.get(band, 1.0)
        if mod_w > 1e-4 and band_scale < 1.0:
            band_scale = band_scale + 0.48 * mod_w * (1.0 - band_scale)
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

    # 3) Stock saturation + global Saturation + skin-protected Vibrance (+ Modern Chroma Polish)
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
        vib_mult = np.maximum(np.float32(0.0), np.float32(1.0) + vib * np.float32(0.85) * low_chroma * skin_damp)
        effective_sat = effective_sat * vib_mult

    if mod_w > 1e-4 and not spec.is_monochrome:
        # Clean modern low-mid chroma separation while protecting portraits & bleach-bypass moods
        mod_vib = 0.25 * mod_w * min(1.0, max(0.25, spec.saturation_boost))
        clean_low_c = np.exp(-C / np.float32(0.115))
        mod_skin_damp = np.float32(1.0) - np.float32(0.76) * skin_mask
        effective_sat = effective_sat * (
            np.float32(1.0 + 0.03 * mod_w * min(1.0, spec.saturation_boost))
            + np.float32(mod_vib) * clean_low_c * mod_skin_damp
        )

    C_new = C * effective_sat * hsl_sat_mult
    if mod_w > 1e-4 and not spec.is_monochrome:
        # Soft shoulder knee above high chroma prevents harsh neon clipping in refined color emulsions
        knee = np.float32(0.22)
        C_new = np.where(
            C_new > knee,
            knee + (C_new - knee) * np.float32(1.0 - 0.35 * mod_w),
            C_new,
        )
    a = C_new * np.cos(hue_new)
    b = C_new * np.sin(hue_new)

    # Optional Monochrome silver film conversion (preserves user color grading toners below!)
    if spec.is_monochrome and strength > 1e-4:
        mono_w = np.clip(strength, 0.0, 1.0)
        a = a * np.float32(1.0 - mono_w)
        b = b * np.float32(1.0 - mono_w)
        # Panchromatic channel sensitivity nuance when RGB filter weights differ from neutral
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

    # 4) 3-Zone Color Grading (stock signature tempered cleaner in Modern Film + user 3-way wheels)
    bal = np.float32(edits.grade_balance / 100.0 * 0.22)
    L_bal = np.clip(L + bal * np.float32(4.0) * L * (np.float32(1.0) - L), 0.0, 1.0)
    w_shad = (np.float32(1.0) - L_bal) ** np.float32(2.2)
    w_mid = np.float32(4.0) * L_bal * (np.float32(1.0) - L_bal)
    w_high = L_bal ** np.float32(2.2)

    sh_tint_scale = strength * (1.0 - 0.65 * mod_w)
    mid_tint_scale = strength * (1.0 - 0.50 * mod_w)
    hi_tint_scale = strength * (1.0 - 0.45 * mod_w)

    sa, sb = _hue_deg_to_ab(spec.shadows_hue_deg, spec.shadows_strength * sh_tint_scale)
    ma, mb = _hue_deg_to_ab(spec.midtones_hue_deg, spec.midtones_strength * mid_tint_scale)
    ha, hb = _hue_deg_to_ab(spec.highlights_hue_deg, spec.highlights_strength * hi_tint_scale)

    usa, usb = _hue_deg_to_ab(edits.grade_shadows_hue, (edits.grade_shadows_sat / 100.0) * 0.14)
    uma, umb = _hue_deg_to_ab(edits.grade_midtones_hue, (edits.grade_midtones_sat / 100.0) * 0.12)
    uha, uhb = _hue_deg_to_ab(edits.grade_highlights_hue, (edits.grade_highlights_sat / 100.0) * 0.14)

    a = a + w_shad * (sa + usa) + w_mid * (ma + uma) + w_high * (ha + uha)
    b = b + w_shad * (sb + usb) + w_mid * (mb + umb) + w_high * (hb + uhb)

    return _oklab_to_srgb_display(np.stack([L, a, b], axis=-1))


def _apply_vignette(
    img: np.ndarray,
    edits: EditParams,
    *,
    uv_box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Apply smooth radial optical vignette in display sRGB space."""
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


def apply_geometry(arr_u8: np.ndarray, edits: EditParams, *, crop_box: bool = True) -> np.ndarray:
    """Apply 90-degree orientation, horizontal flip, straighten rotation (no black corners), and optional crop."""
    img = arr_u8
    if edits.flip_h:
        img = np.fliplr(img)
    steps90 = (edits.rotate_90 // 90) % 4
    if steps90:
        # CW steps in screen coords match np.rot90 k = -steps90
        img = np.rot90(img, k=-steps90)

    has_angle = abs(edits.rotate_deg) > 0.05
    has_crop = crop_box and (
        edits.crop_x > 1e-4
        or edits.crop_y > 1e-4
        or edits.crop_w < 1.0 - 1e-4
        or edits.crop_h < 1.0 - 1e-4
    )
    if not has_angle and not has_crop:
        return np.ascontiguousarray(img)

    pil_im = Image.fromarray(img)
    W, H = pil_im.size
    if has_angle:
        theta = abs(math.radians(edits.rotate_deg))
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        # Largest axis-aligned scale keeping rotated image strictly inside original frame
        k = min(W / (W * cos_t + H * sin_t), H / (W * sin_t + H * cos_t))
        pil_im = pil_im.rotate(-edits.rotate_deg, resample=Image.Resampling.BICUBIC, expand=False)
        in_w = max(8, int(round(W * k)))
        in_h = max(8, int(round(H * k)))
        left_in = (W - in_w) // 2
        top_in = (H - in_h) // 2
        pil_im = pil_im.crop((left_in, top_in, left_in + in_w, top_in + in_h))
        W, H = pil_im.size

    if has_crop:
        x0 = max(0, min(W - 8, int(round(edits.crop_x * W))))
        y0 = max(0, min(H - 8, int(round(edits.crop_y * H))))
        x1 = max(x0 + 8, min(W, int(round((edits.crop_x + edits.crop_w) * W))))
        y1 = max(y0 + 8, min(H, int(round((edits.crop_y + edits.crop_h) * H))))
        pil_im = pil_im.crop((x0, y0, x1, y1))

    return np.ascontiguousarray(np.asarray(pil_im, dtype=np.uint8))


def render_photo(
    linear_rec2020: np.ndarray,
    edits: EditParams | None = None,
    *,
    is_proxy: bool = False,
    apply_crop: bool = True,
    oidn_linear: np.ndarray | None = None,
    ref_width: int | None = None,
    uv_box: tuple[float, float, float, float] | None = None,
    noise_sigma: float | None = None,
) -> np.ndarray:
    """Execute the full grain-free Lightroom + Film Simulation DAG -> uint8 RGB."""
    edits = edits or EditParams()
    spec = get_stock_spec(edits.stock_id)
    mod_w = _modern_weight(edits)

    img = _apply_precurve_wb_exposure(linear_rec2020, spec, edits)
    if edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3:
        oidn_base = (
            oidn_linear
            if oidn_linear is not None
            else run_oidn_subgrid(linear_rec2020, is_proxy=is_proxy)
        )
        oidn_wb = _apply_precurve_wb_exposure(oidn_base, spec, edits)
        del oidn_base
        img = apply_multiscale_denoise(
            img,
            oidn_wb,
            chroma_nr=edits.chroma_nr,
            luma_nr=edits.luma_nr,
            is_proxy=is_proxy,
        )
        del oidn_wb
    img = _apply_linear_capture_sharpen(
        img,
        edits.sharpening,
        is_proxy=is_proxy,
        modern_w=mod_w,
        noise_sigma=noise_sigma,
    )
    img = _apply_linear_tone_recovery_and_dehaze(img, edits)
    img = _apply_bloom_and_halation(img, spec, edits, ref_width=ref_width)

    clarity_coarse = _precompute_clarity_coarse(img, spec, edits, ref_width=ref_width)

    h, w, _ = img.shape
    out_u8 = np.empty((h, w, 3), dtype=np.uint8)
    strip_rows = 1024
    pad = 8

    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)
        sy0 = max(0, y0 - pad)
        sy1 = min(h, y1 + pad)

        srgb_lin = _apply_stock_channel_mix(
            _rec2020_to_soft_srgb_linear(img[sy0:sy1]), spec, edits.stock_strength
        )
        srgb_curve = _apply_hd_tone_curve(srgb_lin, spec, edits.stock_strength, modern_w=mod_w)
        srgb_toned = _apply_display_tone_presence(
            srgb_curve,
            edits,
            is_proxy=is_proxy,
            clarity_coarse=clarity_coarse,
            strip_y0=sy0,
        )
        srgb_graded = _apply_color_and_grading(srgb_toned, spec, edits)

        top_crop = y0 - sy0
        bot_crop = top_crop + (y1 - y0)
        out_u8[y0:y1] = np.clip(
            srgb_graded[top_crop:bot_crop] * np.float32(255.0) + np.float32(0.5),
            0.0,
            255.0,
        ).astype(np.uint8)

    if abs(edits.vignette) >= 1e-3:
        out_f = out_u8.astype(np.float32) / np.float32(255.0)
        out_u8 = np.clip(
            _apply_vignette(out_f, edits, uv_box=uv_box) * np.float32(255.0) + np.float32(0.5),
            0.0,
            255.0,
        ).astype(np.uint8)

    return apply_geometry(out_u8, edits, crop_box=apply_crop)
