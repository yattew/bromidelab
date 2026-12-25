"""Tier 0–3 OSI open-source image fidelity metrics for benchmark runs.

Uses ONLY OSI open-source packages (numpy, scipy, cv2, PIL, colour-science 0.4.7)
plus graceful optional auto-detection of OSI Tier 3 metrics (skimage, flip_evaluator,
piq, ssimulacra2, butteraugli_main, DISTS_pytorch, lpips).
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import math
import shutil
from typing import Any
import warnings

import numpy as np
from PIL import Image
from scipy.stats import wasserstein_distance

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def detect_optional_metrics() -> dict[str, bool]:
    """Detect installed optional OSI Tier 3 metric packages/binaries."""
    return {
        "skimage": _has_module("skimage"),
        "flip": _has_module("flip_evaluator"),
        "piq": _has_module("piq"),
        "ssimulacra2": _has_module("ssimulacra2") or shutil.which("ssimulacra2") is not None,
        "libjxl": shutil.which("butteraugli_main") is not None or shutil.which("cjxl") is not None,
        "dists": _has_module("DISTS_pytorch"),
        "lpips": _has_module("lpips"),
    }


def _to_f32_01(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0
    return arr.astype(np.float32)


def _to_u8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    f = _to_f32_01(arr)
    return np.clip(np.round(f * 255.0), 0, 255).astype(np.uint8)


def _rgb_to_bt709_ycbcr(rgb_01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = rgb_01[..., 0]
    g = rgb_01[..., 1]
    b = rgb_01[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    return y, cb, cr


def _psnr_from_mse(mse: float, peak: float = 1.0) -> float:
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((peak * peak) / mse))


def compute_sanity(arr: np.ndarray, *, tile_size: int = 512) -> dict[str, Any]:
    """Tier 0 sanity checks: NaN/Inf, out-of-gamut, clipping, flat tiles, SHA-256 prefix."""
    a = np.asarray(arr)
    is_float = np.issubdtype(a.dtype, np.floating)
    if is_float:
        nan_count = int(np.isnan(a).sum())
        inf_count = int(np.isinf(a).sum())
        finite = np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=-1.0)
        neg_frac = float((finite < 0.0).mean())
        clip_hi_frac = float((finite >= 0.999).mean())
        oog_frac = float(((finite < 0.0) | (finite > 1.0)).mean())
        f32 = finite.astype(np.float32)
    else:
        nan_count = 0
        inf_count = 0
        neg_frac = 0.0
        max_val = float(np.iinfo(a.dtype).max)
        clip_hi_frac = float((a >= max_val).mean())
        oog_frac = 0.0
        f32 = a.astype(np.float32) / max_val

    h, w = f32.shape[:2]
    flat_tile_count = 0
    ts = max(int(tile_size), 16)
    for y0 in range(0, h, ts):
        for x0 in range(0, w, ts):
            tile = f32[y0 : min(h, y0 + ts), x0 : min(w, x0 + ts)]
            if tile.size > 0 and float(tile.std()) < 1e-5:
                flat_tile_count += 1

    # Hash a bounded sample if huge to keep overhead negligible on 45 MP.
    view = np.ascontiguousarray(a)
    if view.nbytes > 8 * 1024 * 1024:
        step = max(1, view.shape[0] // 256)
        view = np.ascontiguousarray(view[::step, ::step])
    sha256_prefix = hashlib.sha256(view.tobytes()).hexdigest()[:16]

    return {
        "nan_count": nan_count,
        "inf_count": inf_count,
        "neg_frac": round(neg_frac, 6),
        "clip_hi_frac": round(clip_hi_frac, 6),
        "oog_frac": round(oog_frac, 6),
        "flat_tile_count": flat_tile_count,
        "sha256_prefix": sha256_prefix,
    }


def compute_tier1_signal(
    ref_rgb: np.ndarray,
    test_rgb: np.ndarray,
    *,
    is_linear: bool = False,
) -> dict[str, Any]:
    """Tier 1 signal fidelity: PSNR (RGB/Y/Cb/Cr), MAE/RMSE/Max, EMD, p-norms, 64x64 tails, idiff."""
    ref_f = _to_f32_01(ref_rgb)
    test_f = _to_f32_01(test_rgb)
    h = min(ref_f.shape[0], test_f.shape[0])
    w = min(ref_f.shape[1], test_f.shape[1])
    ref_f = ref_f[:h, :w, :3]
    test_f = test_f[:h, :w, :3]

    diff = test_f - ref_f
    abs_diff = np.abs(diff)
    sq_diff = diff * diff

    mse_rgb = float(sq_diff.mean())
    mae = float(abs_diff.mean())
    rmse = float(math.sqrt(max(mse_rgb, 0.0)))
    max_abs = float(abs_diff.max()) if abs_diff.size else 0.0

    ry, rcb, rcr = _rgb_to_bt709_ycbcr(ref_f)
    ty, tcb, tcr = _rgb_to_bt709_ycbcr(test_f)
    psnr_rgb = _psnr_from_mse(mse_rgb)
    psnr_y = _psnr_from_mse(float(((ty - ry) ** 2).mean()))
    psnr_cb = _psnr_from_mse(float(((tcb - rcb) ** 2).mean()))
    psnr_cr = _psnr_from_mse(float(((tcr - rcr) ** 2).mean()))

    # Uint8 LSB exactness & OIIO idiff-style threshold fractions.
    ref_u8 = _to_u8(ref_rgb[:h, :w, :3])
    test_u8 = _to_u8(test_rgb[:h, :w, :3])
    du8 = np.abs(test_u8.astype(np.int16) - ref_u8.astype(np.int16))
    du8_pix = du8.max(axis=-1)
    exact_1lsb_pct = float((du8_pix <= 1).mean() * 100.0)
    pct_gt_1lsb = float((du8_pix > 1).mean() * 100.0)
    pct_gt_2lsb = float((du8_pix > 2).mean() * 100.0)
    pct_gt_8lsb = float((du8_pix > 8).mean() * 100.0)

    # CDF Wasserstein EMD on subsampled luma.
    n_pix = h * w
    stride = max(1, int(math.sqrt(max(n_pix, 1) / 50000.0)))
    emd_y = float(wasserstein_distance(ry[::stride, ::stride].ravel(), ty[::stride, ::stride].ravel()))

    # Spatial p-norms on pixel L1/3 error.
    err_pix = abs_diff.mean(axis=-1).astype(np.float64)
    p2 = float(np.mean(err_pix ** 2) ** (1.0 / 2.0))
    p6 = float(np.mean(err_pix ** 6) ** (1.0 / 6.0))
    p12 = float(np.mean(err_pix ** 12) ** (1.0 / 12.0))
    p_inf = float(err_pix.max()) if err_pix.size else 0.0

    # 64x64 patch PSNR tails.
    ps = 64
    patch_psnrs: list[float] = []
    if h >= ps and w >= ps:
        hp = (h // ps) * ps
        wp = (w // ps) * ps
        blocks = sq_diff[:hp, :wp].reshape(hp // ps, ps, wp // ps, ps, 3)
        mses = blocks.mean(axis=(1, 3, 4)).ravel()
        patch_psnrs = [_psnr_from_mse(float(m)) for m in mses]
    else:
        patch_psnrs = [psnr_rgb]
    p_arr = np.asarray(patch_psnrs, dtype=np.float64)

    return {
        "is_linear": bool(is_linear),
        "psnr_rgb_db": round(psnr_rgb, 3),
        "psnr_y_db": round(psnr_y, 3),
        "psnr_cb_db": round(psnr_cb, 3),
        "psnr_cr_db": round(psnr_cr, 3),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "max_abs_diff": round(max_abs, 6),
        "exact_1lsb_pct": round(exact_1lsb_pct, 3),
        "pct_gt_1lsb": round(pct_gt_1lsb, 4),
        "pct_gt_2lsb": round(pct_gt_2lsb, 4),
        "pct_gt_8lsb": round(pct_gt_8lsb, 4),
        "emd_y": round(emd_y, 6),
        "p_norm_2": round(p2, 6),
        "p_norm_6": round(p6, 6),
        "p_norm_12": round(p12, 6),
        "p_norm_inf": round(p_inf, 6),
        "patch_psnr_mean_db": round(float(p_arr.mean()), 3),
        "patch_psnr_p5_db": round(float(np.percentile(p_arr, 5)), 3),
        "patch_psnr_p1_db": round(float(np.percentile(p_arr, 1)), 3),
        "patch_psnr_min_db": round(float(p_arr.min()), 3),
    }


def _stats_summary(arr: np.ndarray) -> dict[str, float]:
    if arr.size == 0:
        return {"mean": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "mean": round(float(arr.mean()), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(arr.max()), 4),
    }


def compute_tier2_color(
    ref_srgb_u8: np.ndarray,
    test_srgb_u8: np.ndarray,
    *,
    downsample_de00: int = 2,
) -> dict[str, Any]:
    """Tier 2 perceptual color metrics via colour-science 0.4.7."""
    h = min(ref_srgb_u8.shape[0], test_srgb_u8.shape[0])
    w = min(ref_srgb_u8.shape[1], test_srgb_u8.shape[1])
    n_pix = h * w
    # Keep memory bounded on 24–45 MP images.
    ds = max(1, int(downsample_de00))
    if n_pix > 6_000_000:
        auto_ds = int(math.ceil(math.sqrt(n_pix / 1_500_000.0)))
        ds = max(ds, auto_ds)

    r_sub = ref_srgb_u8[:h:ds, :w:ds, :3].astype(np.float32) / 255.0
    t_sub = test_srgb_u8[:h:ds, :w:ds, :3].astype(np.float32) / 255.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_xyz = colour.models.sRGB_to_XYZ(r_sub)
        t_xyz = colour.models.sRGB_to_XYZ(t_sub)

        r_lab = colour.models.XYZ_to_Lab(r_xyz)
        t_lab = colour.models.XYZ_to_Lab(t_xyz)
        de00 = colour.delta_E(r_lab, t_lab, method="CIE 2000").astype(np.float32)

        r_ok = colour.models.XYZ_to_Oklab(r_xyz)
        t_ok = colour.models.XYZ_to_Oklab(t_xyz)
        ok_de = np.linalg.norm(t_ok - r_ok, axis=-1).astype(np.float32)

        r_lch = colour.models.Oklab_to_Oklch(r_ok)
        t_lch = colour.models.Oklab_to_Oklch(t_ok)
        dL = np.abs(t_lch[..., 0] - r_lch[..., 0])
        dC = np.abs(t_lch[..., 1] - r_lch[..., 1])
        chroma_mask = r_lch[..., 1] > 0.02
        dh_raw = np.abs(t_lch[..., 2] - r_lch[..., 2])
        dh_wrap = np.minimum(dh_raw, 360.0 - dh_raw)
        dh_mean = float(dh_wrap[chroma_mask].mean()) if np.any(chroma_mask) else 0.0

        skin_mask = (r_lch[..., 2] >= 20.0) & (r_lch[..., 2] <= 40.0) & (r_lch[..., 1] > 0.02)
        if np.any(skin_mask):
            skin_de00_mean = float(de00[skin_mask].mean())
            skin_dh_mean = float(dh_wrap[skin_mask].mean())
            skin_frac = float(skin_mask.mean())
        else:
            skin_de00_mean = None
            skin_dh_mean = None
            skin_frac = 0.0

        # Highlight-masked JzAzBz and ICtCp (scaled to 100 nits reference white).
        hi_mask = r_ok[..., 0] > 0.85
        r_jz = colour.models.XYZ_to_Jzazbz(r_xyz * 100.0)
        t_jz = colour.models.XYZ_to_Jzazbz(t_xyz * 100.0)
        jz_de = np.linalg.norm(t_jz - r_jz, axis=-1).astype(np.float32)
        jz_hi = jz_de[hi_mask] if np.any(hi_mask) else np.empty((0,), dtype=np.float32)

        r_ictcp = colour.models.XYZ_to_ICtCp(r_xyz * 100.0)
        t_ictcp = colour.models.XYZ_to_ICtCp(t_xyz * 100.0)
        ictcp_de = np.linalg.norm(t_ictcp - r_ictcp, axis=-1).astype(np.float32)
        ictcp_hi = ictcp_de[hi_mask] if np.any(hi_mask) else np.empty((0,), dtype=np.float32)

    return {
        "downsample_factor": ds,
        "de00": {
            **_stats_summary(de00),
            "pct_gt_0_5": round(float((de00 > 0.5).mean() * 100.0), 4),
            "pct_gt_1_0": round(float((de00 > 1.0).mean() * 100.0), 4),
            "pct_gt_4_0": round(float((de00 > 4.0).mean() * 100.0), 4),
        },
        "oklab_de": _stats_summary(ok_de),
        "oklch": {
            "delta_L_mean": round(float(dL.mean()), 5),
            "delta_C_mean": round(float(dC.mean()), 5),
            "delta_h_abs_deg_mean": round(dh_mean, 4),
            "skin_frac": round(skin_frac, 5),
            "skin_de00_mean": round(skin_de00_mean, 4) if skin_de00_mean is not None else None,
            "skin_dh_abs_deg_mean": round(skin_dh_mean, 4) if skin_dh_mean is not None else None,
        },
        "jzazbz_de_hi": _stats_summary(jz_hi),
        "ictcp_de_hi": _stats_summary(ictcp_hi),
        "highlight_mask_frac": round(float(hi_mask.mean()), 5),
    }


def compute_tier3_optional(ref_srgb_u8: np.ndarray, test_srgb_u8: np.ndarray) -> dict[str, Any]:
    """Compute any installed optional OSI Tier 3 metrics; skip gracefully with None."""
    avail = detect_optional_metrics()
    out: dict[str, Any] = {
        "available": avail,
        "ssim": None,
        "ldr_flip": None,
        "ssimulacra2": None,
        "butteraugli": None,
        "dists": None,
        "lpips": None,
    }
    h = min(ref_srgb_u8.shape[0], test_srgb_u8.shape[0])
    w = min(ref_srgb_u8.shape[1], test_srgb_u8.shape[1])
    ref = ref_srgb_u8[:h, :w, :3]
    test = test_srgb_u8[:h, :w, :3]

    if avail["skimage"]:
        try:
            from skimage.metrics import structural_similarity

            out["ssim"] = round(float(structural_similarity(ref, test, channel_axis=2, data_range=255)), 5)
        except Exception:
            out["ssim"] = None

    if avail["flip"]:
        try:
            import flip_evaluator as flip

            _, mean_err, _ = flip.evaluate(
                ref.astype(np.float32) / 255.0,
                test.astype(np.float32) / 255.0,
                "LDR",
            )
            out["ldr_flip"] = round(float(mean_err), 5)
        except Exception:
            out["ldr_flip"] = None

    if avail["ssimulacra2"]:
        try:
            import ssimulacra2

            if hasattr(ssimulacra2, "compute_ssimulacra2"):
                out["ssimulacra2"] = round(float(ssimulacra2.compute_ssimulacra2(ref, test)), 4)
        except Exception:
            out["ssimulacra2"] = None

    return out


def extract_worst_patch_boxes(
    ref_srgb_u8: np.ndarray,
    test_srgb_u8: np.ndarray,
    *,
    patch_size: int = 128,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return top-k non-overlapping patch boxes sorted by mean abs error descending."""
    h = min(ref_srgb_u8.shape[0], test_srgb_u8.shape[0])
    w = min(ref_srgb_u8.shape[1], test_srgb_u8.shape[1])
    ps = max(16, min(int(patch_size), h, w))
    err = np.abs(test_srgb_u8[:h, :w, :3].astype(np.float32) - ref_srgb_u8[:h, :w, :3].astype(np.float32)).mean(axis=-1)

    candidates: list[tuple[float, int, int, int, int]] = []
    for y0 in range(0, h - ps + 1, ps):
        for x0 in range(0, w - ps + 1, ps):
            y1 = y0 + ps
            x1 = x0 + ps
            score = float(err[y0:y1, x0:x1].mean())
            candidates.append((score, x0, y0, x1, y1))
    candidates.sort(key=lambda t: t[0], reverse=True)

    selected: list[dict[str, Any]] = []
    for score, x0, y0, x1, y1 in candidates:
        overlaps = any(
            not (x1 <= b["x0"] or x0 >= b["x1"] or y1 <= b["y0"] or y0 >= b["y1"])
            for b in selected
        )
        if overlaps:
            continue
        selected.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "mae_u8": round(score, 4)})
        if len(selected) >= top_k:
            break
    return selected


def encode_patch_png_b64(
    rgb_u8: np.ndarray,
    box: tuple[int, int, int, int],
    max_size: int = 256,
) -> str:
    """Crop ``box=(x0, y0, x1, y1)`` from ``rgb_u8`` and encode as PNG base64 string."""
    x0, y0, x1, y1 = box
    h, w = rgb_u8.shape[:2]
    crop = rgb_u8[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1), :3]
    img = Image.fromarray(crop, mode="RGB")
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def compute_pair_fidelity(
    ref_srgb_u8: np.ndarray,
    test_srgb_u8: np.ndarray,
    *,
    ref_linear: np.ndarray | None = None,
    test_linear: np.ndarray | None = None,
    mode: str = "gpu_vs_cpu",
) -> dict[str, Any]:
    """Run full Tier 0–3 fidelity suite on a reference/test image pair."""
    result: dict[str, Any] = {
        "mode": mode,
        "shape": [int(test_srgb_u8.shape[0]), int(test_srgb_u8.shape[1])],
        "sanity_ref": compute_sanity(ref_srgb_u8),
        "sanity_test": compute_sanity(test_srgb_u8),
        "tier1_srgb": compute_tier1_signal(ref_srgb_u8, test_srgb_u8, is_linear=False),
        "tier2_color": compute_tier2_color(ref_srgb_u8, test_srgb_u8),
        "tier3_optional": compute_tier3_optional(ref_srgb_u8, test_srgb_u8),
        "worst_patches": extract_worst_patch_boxes(ref_srgb_u8, test_srgb_u8),
    }
    if ref_linear is not None and test_linear is not None:
        result["tier1_linear"] = compute_tier1_signal(ref_linear, test_linear, is_linear=True)
        result["sanity_test_linear"] = compute_sanity(test_linear)
    return result
