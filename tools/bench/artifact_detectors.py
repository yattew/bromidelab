"""12 domain-specific computational artifact detectors (NumPy / SciPy / OpenCV).

Strictly OSI open-source dependencies. Each detector returns a compact float dict
and is safe on both small 512px synthetic targets and 45 MP full-resolution renders.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter


def _luma_bt709(rgb_f32: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb_f32[..., 0]
        + 0.7152 * rgb_f32[..., 1]
        + 0.0722 * rgb_f32[..., 2]
    ).astype(np.float32)


def _ensure_f32(rgb: np.ndarray) -> np.ndarray:
    if rgb.dtype == np.uint8:
        return rgb.astype(np.float32) / 255.0
    if rgb.dtype == np.uint16:
        return rgb.astype(np.float32) / 65535.0
    return np.clip(rgb.astype(np.float32), 0.0, 1.0)


def _ensure_u8(rgb: np.ndarray) -> np.ndarray:
    if rgb.dtype == np.uint8:
        return rgb
    return np.clip(np.round(_ensure_f32(rgb) * 255.0), 0, 255).astype(np.uint8)


def _downsample_max_dim(arr: np.ndarray, max_dim: int = 2048) -> np.ndarray:
    h, w = arr.shape[:2]
    m = max(h, w)
    if m <= max_dim:
        return arr
    step = int(math.ceil(m / float(max_dim)))
    return arr[::step, ::step]


def _rgb_to_hsv_deg(rgb_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized HSV with hue in [0, 360)."""
    r, g, b = rgb_f32[..., 0], rgb_f32[..., 1], rgb_f32[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    sat = np.where(mx > 1e-6, d / np.maximum(mx, 1e-6), 0.0)
    hue = np.zeros_like(mx)
    nz = d > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g) & ~rm
    bm = nz & ~rm & ~gm
    hue[rm] = (60.0 * ((g[rm] - b[rm]) / d[rm])) % 360.0
    hue[gm] = (60.0 * ((b[gm] - r[gm]) / d[gm]) + 120.0) % 360.0
    hue[bm] = (60.0 * ((r[bm] - g[bm]) / d[bm]) + 240.0) % 360.0
    return hue, sat, mx


def detect_zippering(rgb_f32: np.ndarray) -> dict[str, float]:
    """1. Lu & Tan 2003 orthogonal [1,-2,1] energy & sign-flip rate on high-gradient edges."""
    img = _downsample_max_dim(_ensure_f32(rgb_f32), 2048)
    y = _luma_bt709(img)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    thr = float(np.percentile(mag, 90))
    edge = mag > max(thr, 1e-4)
    if not np.any(edge):
        return {"zipper_energy": 0.0, "zipper_sign_flip_rate": 0.0, "edge_frac": 0.0}

    # Orthogonal 2nd differences (along edge normal ~ stronger axis).
    lap_x = np.zeros_like(y)
    lap_y = np.zeros_like(y)
    lap_x[:, 1:-1] = y[:, :-2] - 2.0 * y[:, 1:-1] + y[:, 2:]
    lap_y[1:-1, :] = y[:-2, :] - 2.0 * y[1:-1, :] + y[2:, :]
    horiz_grad = np.abs(gx) >= np.abs(gy)
    d2 = np.where(horiz_grad, lap_x, lap_y)
    d2_next = np.where(
        horiz_grad,
        np.roll(lap_x, -1, axis=1),
        np.roll(lap_y, -1, axis=0),
    )
    vals = d2[edge]
    energy = float(np.mean(np.abs(vals)))
    sign_flip = float(np.mean((vals * d2_next[edge]) < -1e-6))
    return {
        "zipper_energy": round(energy, 6),
        "zipper_sign_flip_rate": round(sign_flip, 5),
        "edge_frac": round(float(edge.mean()), 5),
    }


def detect_false_color(rgb_f32: np.ndarray) -> dict[str, float]:
    """2. std_3x3(R-G) + std_3x3(B-G) on neutral edges + gradient decorrelation 1-cos(gradR, gradG)."""
    img = _downsample_max_dim(_ensure_f32(rgb_f32), 2048)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = _luma_bt709(img)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    rg = r - g
    bg = b - g

    # Neutral edge mask: low local chroma diff mean + strong luma edge.
    neutral = (np.abs(uniform_filter(rg, 3)) < 0.08) & (np.abs(uniform_filter(bg, 3)) < 0.08)
    edge = (mag > max(float(np.percentile(mag, 85)), 1e-4)) & neutral

    def _local_std(a: np.ndarray) -> np.ndarray:
        m = uniform_filter(a, 3)
        m2 = uniform_filter(a * a, 3)
        return np.sqrt(np.maximum(m2 - m * m, 0.0))

    std_sum = _local_std(rg) + _local_std(bg)
    fc_edge = float(std_sum[edge].mean()) if np.any(edge) else 0.0

    # Gradient decorrelation between R and G on strong edges.
    grx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3)
    gry = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
    ggx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    ggy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    dot = grx * ggx + gry * ggy
    nrm = np.hypot(grx, gry) * np.hypot(ggx, ggy)
    valid = edge & (nrm > 1e-6)
    decorr = float(np.mean(1.0 - np.clip(dot[valid] / nrm[valid], -1.0, 1.0))) if np.any(valid) else 0.0
    return {
        "false_color_std_sum": round(fc_edge, 6),
        "grad_decorr_rg": round(decorr, 6),
        "neutral_edge_frac": round(float(edge.mean()), 5),
    }


def detect_mazing(rgb_f32: np.ndarray) -> dict[str, float]:
    """3. Flat-zone 2D FFT Nyquist corner vs mid-band energy ratio + G1-G2 parity estimate."""
    img = _ensure_f32(rgb_f32)
    h, w = img.shape[:2]
    # Center crop up to 512x512 without stride to preserve Nyquist checkerboard energy.
    ch = min(h, 512) & ~1
    cw = min(w, 512) & ~1
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    patch = img[y0 : y0 + ch, x0 : x0 + cw]
    y = _luma_bt709(patch)
    y_zm = y - float(y.mean())
    win = np.outer(np.hanning(ch), np.hanning(cw)).astype(np.float32)
    fft = np.abs(np.fft.fftshift(np.fft.fft2(y_zm * win))) ** 2

    yy, xx = np.mgrid[0:ch, 0:cw]
    fy = np.abs((yy - ch * 0.5) / max(ch * 0.5, 1.0))
    fx = np.abs((xx - cw * 0.5) / max(cw * 0.5, 1.0))
    fr = np.hypot(fx, fy)
    corner = (fx > 0.75) & (fy > 0.75)
    mid = (fr >= 0.25) & (fr <= 0.55)
    e_corner = float(fft[corner].mean()) if np.any(corner) else 0.0
    e_mid = float(fft[mid].mean()) if np.any(mid) else 1e-12
    ratio = e_corner / max(e_mid, 1e-12)

    g = patch[..., 1]
    g_parity = float(np.abs(g[0::2, 1::2].mean() - g[1::2, 0::2].mean()))
    return {
        "nyquist_mid_ratio": round(ratio, 5),
        "g_parity_diff": round(g_parity, 6),
    }


def detect_purple_fringing(rgb_f32: np.ndarray) -> dict[str, float]:
    """4. ECAS purple hue window (285-315 deg, sigma=25) * sat * edge * EDT<=5px to clipped highlights."""
    img = _downsample_max_dim(_ensure_f32(rgb_f32), 2048)
    hue, sat, mx = _rgb_to_hsv_deg(img)
    y = _luma_bt709(img)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    clipped = mx >= 0.95
    if not np.any(clipped):
        return {"purple_fringe_score": 0.0, "purple_fringe_frac": 0.0, "clipped_frac": 0.0}
    dist = distance_transform_edt(~clipped)
    near_clip = (dist <= 5.0) & (~clipped)

    # Angular distance to 300 deg center (covers 285-315 deg window with sigma=25).
    dh = np.abs(hue - 300.0)
    dh = np.minimum(dh, 360.0 - dh)
    hue_w = np.exp(-0.5 * (dh / 25.0) ** 2)
    score_map = hue_w * sat * grad * near_clip.astype(np.float32)
    pf_frac = float(((hue >= 270.0) & (hue <= 330.0) & (sat > 0.25) & near_clip).mean())
    return {
        "purple_fringe_score": round(float(score_map.mean()), 6),
        "purple_fringe_frac": round(pf_frac, 6),
        "clipped_frac": round(float(clipped.mean()), 5),
    }


def detect_highlight_hue_shift(rgb_f32: np.ndarray) -> dict[str, float]:
    """5. Chroma P95/P99 on near-clipped mask (Y>=0.95) + hue shift vs 0.7..0.9 ring."""
    img = _downsample_max_dim(_ensure_f32(rgb_f32), 2048)
    y = _luma_bt709(img)
    hi = y >= 0.95
    ring = (y >= 0.70) & (y < 0.90)
    if not np.any(hi):
        return {"hi_chroma_p95": 0.0, "hi_chroma_p99": 0.0, "hi_hue_shift_deg": 0.0, "hi_frac": 0.0}
    hue, sat, mx = _rgb_to_hsv_deg(img)
    chroma = mx * sat
    c_hi = chroma[hi]
    p95 = float(np.percentile(c_hi, 95))
    p99 = float(np.percentile(c_hi, 99))
    if np.any(ring):
        h_hi = float(np.median(hue[hi]))
        h_ring = float(np.median(hue[ring]))
        dh = abs(h_hi - h_ring)
        dh = min(dh, 360.0 - dh)
    else:
        dh = 0.0
    return {
        "hi_chroma_p95": round(p95, 5),
        "hi_chroma_p99": round(p99, 5),
        "hi_hue_shift_deg": round(dh, 3),
        "hi_frac": round(float(hi.mean()), 5),
    }


def _edge_centroid(profile: np.ndarray) -> float:
    grad = np.abs(np.diff(profile.astype(np.float64)))
    s = float(grad.sum())
    if s < 1e-6:
        return -1.0
    idx = np.arange(grad.size, dtype=np.float64) + 0.5
    return float((grad * idx).sum() / s)


def detect_lateral_ca(rgb_f32: np.ndarray) -> dict[str, float | None]:
    """6. Radial corner edge R-G / B-G centroid shift (px) on tangential edges."""
    img = _ensure_f32(rgb_f32)
    h, w = img.shape[:2]
    qs = max(min(h, w) // 5, 32)
    corners = [
        img[:qs, :qs],
        img[:qs, w - qs :],
        img[h - qs :, :qs],
        img[h - qs :, w - qs :],
    ]
    rg_shifts: list[float] = []
    bg_shifts: list[float] = []
    for c in corners:
        y = _luma_bt709(c)
        # Check strong horizontal or vertical step profile across corner center row/col.
        mid = qs // 2
        row_span = float(y[mid].max() - y[mid].min())
        col_span = float(y[:, mid].max() - y[:, mid].min())
        if row_span < 0.25 and col_span < 0.25:
            continue
        if row_span >= col_span:
            pr, pg, pb = c[mid, :, 0], c[mid, :, 1], c[mid, :, 2]
        else:
            pr, pg, pb = c[:, mid, 0], c[:, mid, 1], c[:, mid, 2]
        cr, cg, cb = _edge_centroid(pr), _edge_centroid(pg), _edge_centroid(pb)
        if min(cr, cg, cb) >= 0.0:
            rg_shifts.append(cr - cg)
            bg_shifts.append(cb - cg)
    if not rg_shifts:
        return {"lca_rg_px": None, "lca_bg_px": None, "lca_max_abs_px": None}
    rg_m = float(np.mean(np.abs(rg_shifts)))
    bg_m = float(np.mean(np.abs(bg_shifts)))
    return {
        "lca_rg_px": round(rg_m, 4),
        "lca_bg_px": round(bg_m, 4),
        "lca_max_abs_px": round(max(rg_m, bg_m), 4),
    }


def _compute_mtf50_from_esf(esf: np.ndarray) -> tuple[float, float]:
    lsf = np.abs(np.diff(esf.astype(np.float64)))
    if lsf.sum() < 1e-8 or lsf.size < 8:
        return 0.0, 0.0
    lsf = lsf * np.hanning(lsf.size)
    mtf = np.abs(np.fft.rfft(lsf, n=256))
    mtf = mtf / max(float(mtf[0]), 1e-9)
    freqs = np.linspace(0.0, 0.5, mtf.size)  # cycles / pixel
    peak = float(mtf.max())

    def _cross(level: float) -> float:
        idx = np.where(mtf <= level)[0]
        if idx.size == 0:
            return 0.5
        i = int(idx[0])
        if i == 0:
            return float(freqs[0])
        y0, y1 = float(mtf[i - 1]), float(mtf[i])
        t = (y0 - level) / max(y0 - y1, 1e-9)
        return float(freqs[i - 1] + t * (freqs[i] - freqs[i - 1]))

    return _cross(0.5), _cross(0.5 * peak)


def detect_haloing_mtf(rgb_f32: np.ndarray) -> dict[str, float]:
    """7. ESF overshoot (O+), dark-halo undershoot (O-), MTF50, MTF50P, and MTF50/MTF50P."""
    img = _downsample_max_dim(_ensure_f32(rgb_f32), 2048)
    y = _luma_bt709(img)
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    if float(mag.max()) < 0.05:
        return {
            "overshoot_pos": 0.0,
            "undershoot_neg": 0.0,
            "mtf50_cpp": 0.0,
            "mtf50p_cpp": 0.0,
            "mtf50_ratio": 1.0,
        }
    # Locate strongest interior edge pixel with +-40px margin when possible.
    h, w = y.shape
    pad = min(40, max(4, min(h, w) // 8))
    interior = mag[pad : h - pad, pad : w - pad]
    iy, ix = np.unravel_index(int(np.argmax(interior)), interior.shape)
    py, px = iy + pad, ix + pad
    if abs(float(gx[py, px])) >= abs(float(gy[py, px])):
        prof = y[py, max(0, px - pad) : min(w, px + pad + 1)]
    else:
        prof = y[max(0, py - pad) : min(h, py + pad + 1), px]

    if prof.size < 10:
        return {
            "overshoot_pos": 0.0,
            "undershoot_neg": 0.0,
            "mtf50_cpp": 0.0,
            "mtf50p_cpp": 0.0,
            "mtf50_ratio": 1.0,
        }
    if prof[-1] < prof[0]:
        prof = prof[::-1]
    lo = float(np.median(prof[: max(3, prof.size // 6)]))
    hi = float(np.median(prof[-max(3, prof.size // 6) :]))
    span = max(abs(hi - lo), 1e-4)
    norm = (prof - lo) / span
    o_pos = max(0.0, float(norm.max() - 1.0))
    o_neg = max(0.0, float(-norm.min()))
    mtf50, mtf50p = _compute_mtf50_from_esf(norm)
    return {
        "overshoot_pos": round(o_pos, 5),
        "undershoot_neg": round(o_neg, 5),
        "mtf50_cpp": round(mtf50, 5),
        "mtf50p_cpp": round(mtf50p, 5),
        "mtf50_ratio": round(mtf50 / max(mtf50p, 1e-6), 4),
    }


def detect_tile_seams(rgb_f32: np.ndarray, tile_size: int = 512) -> dict[str, float]:
    """8. Vertical+horizontal seam gradient ratio S vs interior d in [3,8] + signed step bias."""
    img = _ensure_f32(rgb_f32)
    y = _luma_bt709(img)
    h, w = y.shape
    ts = max(int(tile_size), 16)
    seam_grads: list[np.ndarray] = []
    int_grads: list[np.ndarray] = []
    signed_steps: list[np.ndarray] = []

    for x in range(ts, w - 9, ts):
        seam_grads.append(np.abs(y[:, x] - y[:, x - 1]))
        signed_steps.append(y[:, x] - y[:, x - 1])
        for d in range(3, 9):
            int_grads.append(np.abs(y[:, x + d] - y[:, x + d - 1]))
    for r in range(ts, h - 9, ts):
        seam_grads.append(np.abs(y[r, :] - y[r - 1, :]))
        signed_steps.append(y[r, :] - y[r - 1, :])
        for d in range(3, 9):
            int_grads.append(np.abs(y[r + d, :] - y[r + d - 1, :]))

    if not seam_grads or not int_grads:
        return {"seam_ratio": 1.0, "seam_signed_bias": 0.0, "seam_count": 0.0}
    s_mean = float(np.concatenate(seam_grads).mean())
    i_mean = float(np.concatenate(int_grads).mean())
    bias = float(np.concatenate(signed_steps).mean())
    return {
        "seam_ratio": round(s_mean / max(i_mean, 1e-6), 4),
        "seam_signed_bias": round(bias, 6),
        "seam_count": float(len(seam_grads)),
    }


def detect_banding(rgb_u8: np.ndarray) -> dict[str, float]:
    """9. Flat-gradient zero-run% + 8-bit comb-gap ratio inside smooth nonzero gradients."""
    img = _downsample_max_dim(_ensure_u8(rgb_u8), 1024)
    y = np.round(0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.int16)
    dx = np.abs(np.diff(y, axis=1))
    # Smooth gradient region: small nonzero local variation.
    smooth = dx <= 2
    zero_run_pct = float((dx[smooth] == 0).mean() * 100.0) if np.any(smooth) else 0.0

    # 8-bit comb-gap ratio: histogram empty bins inside active [p5, p95] range.
    lo = int(np.percentile(y, 5))
    hi = int(np.percentile(y, 95))
    if hi - lo >= 16:
        hist = np.bincount(y.ravel(), minlength=256)[lo : hi + 1]
        comb_gap_ratio = float((hist == 0).mean())
    else:
        comb_gap_ratio = 0.0
    return {
        "flat_zero_run_pct": round(zero_run_pct, 3),
        "comb_gap_ratio": round(comb_gap_ratio, 4),
    }


def _immerkaer_sigma(plane: np.ndarray) -> float:
    p = plane.astype(np.float64)
    h, w = p.shape
    if h < 4 or w < 4:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    resp = cv2.filter2D(p, cv2.CV_64F, k)[1:-1, 1:-1]
    return float(np.sum(np.abs(resp)) * math.sqrt(0.5 * math.pi) / (6.0 * (w - 2) * (h - 2)))


def detect_noise_and_texture(
    rgb_f32: np.ndarray,
    ref_rgb_f32: np.ndarray | None = None,
) -> dict[str, float | None]:
    """10. Immerkaer Laplacian sigma_Y/Cb/Cr, 2D Hann NPS low-vs-high mottling, texture MTF50 ratio."""
    img = _downsample_max_dim(_ensure_f32(rgb_f32), 2048)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = _luma_bt709(img)
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748

    sig_y = _immerkaer_sigma(y)
    sig_cb = _immerkaer_sigma(cb)
    sig_cr = _immerkaer_sigma(cr)

    # 2D Hann NPS on center patch (max 256x256).
    h, w = y.shape
    ph, pw = min(h, 256), min(w, 256)
    patch = y[(h - ph) // 2 : (h + ph) // 2, (w - pw) // 2 : (w + pw) // 2]
    win = np.outer(np.hanning(ph), np.hanning(pw))
    nps = np.abs(np.fft.fftshift(np.fft.fft2((patch - patch.mean()) * win))) ** 2
    yy, xx = np.mgrid[0:ph, 0:pw]
    fr = np.hypot((xx - pw * 0.5) / max(pw * 0.5, 1.0), (yy - ph * 0.5) / max(ph * 0.5, 1.0))
    e_lo = float(nps[(fr >= 0.05) & (fr < 0.25)].mean()) if np.any((fr >= 0.05) & (fr < 0.25)) else 0.0
    e_hi = float(nps[(fr >= 0.50) & (fr <= 0.90)].mean()) if np.any((fr >= 0.50) & (fr <= 0.90)) else 1e-12
    mottling = e_lo / max(e_hi, 1e-12)

    tex_ratio: float | None = None
    if ref_rgb_f32 is not None:
        ref = _downsample_max_dim(_ensure_f32(ref_rgb_f32), 2048)
        ry = _luma_bt709(ref)
        t_mtf = detect_haloing_mtf(img)["mtf50_cpp"]
        r_mtf = detect_haloing_mtf(ref)["mtf50_cpp"]
        del ry
        if r_mtf > 1e-6:
            tex_ratio = round(t_mtf / r_mtf, 4)

    return {
        "sigma_y": round(sig_y, 6),
        "sigma_cb": round(sig_cb, 6),
        "sigma_cr": round(sig_cr, 6),
        "nps_mottling_ratio": round(mottling, 4),
        "texture_mtf50_ratio": tex_ratio,
    }


def detect_pdaf_fpn(rgb_f32: np.ndarray) -> dict[str, float]:
    """11. Detrended row/col mean Hann 1D FFT peak/median ratio."""
    img = _ensure_f32(rgb_f32)
    y = _luma_bt709(img)

    def _peak_ratio(vec: np.ndarray) -> float:
        if vec.size < 32:
            return 1.0
        v = vec.astype(np.float64) - np.median(vec)
        # Linear detrend.
        t = np.linspace(-1.0, 1.0, v.size)
        slope = float(np.dot(v, t) / max(np.dot(t, t), 1e-9))
        v = v - slope * t
        spec = np.abs(np.fft.rfft(v * np.hanning(v.size)))[2:]  # skip DC/near-DC
        if spec.size == 0:
            return 1.0
        med = float(np.median(spec))
        return float(spec.max() / max(med, 1e-9))

    return {
        "row_fpn_ratio": round(_peak_ratio(y.mean(axis=1)), 4),
        "col_fpn_ratio": round(_peak_ratio(y.mean(axis=0)), 4),
    }


def detect_jpeg_block_chroma_bleed(rgb_u8: np.ndarray) -> dict[str, float]:
    """12. Wang-Bovik k/8 FFT harmonic ratio + chroma/luma edge FWHM ratio."""
    img = _downsample_max_dim(_ensure_u8(rgb_u8), 1024).astype(np.float32) / 255.0
    y = _luma_bt709(img)
    dy = np.abs(np.diff(y, axis=1))
    row_sig = dy.mean(axis=0)
    if row_sig.size >= 32:
        spec = np.abs(np.fft.rfft(row_sig - row_sig.mean()))
        freqs = np.fft.rfftfreq(row_sig.size)  # cycles/pixel
        k8_mask = np.zeros_like(freqs, dtype=bool)
        for k in (1, 2, 3, 4):
            k8_mask |= np.abs(freqs - (k / 8.0)) < 0.015
        bg = float(np.median(spec[1:])) if spec.size > 1 else 1e-9
        harmonic_ratio = float(spec[k8_mask].max() / max(bg, 1e-9)) if np.any(k8_mask) else 1.0
    else:
        harmonic_ratio = 1.0

    # Chroma/luma edge FWHM proxy via gradient energy ratio on strong chromatic edges.
    cb = (img[..., 2] - y) / 1.8556
    cr = (img[..., 0] - y) / 1.5748
    gy = np.hypot(cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3))
    gc = np.hypot(cv2.Sobel(cb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(cb, cv2.CV_32F, 0, 1, ksize=3)) + np.hypot(
        cv2.Sobel(cr, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(cr, cv2.CV_32F, 0, 1, ksize=3)
    )
    strong = gc > max(float(np.percentile(gc, 92)), 1e-4)
    if np.any(strong):
        c_mean = float(gc[strong].mean())
        y_mean = float(gy[strong].mean())
        bleed_ratio = y_mean / max(c_mean, 1e-6)
    else:
        bleed_ratio = 1.0

    return {
        "jpeg_k8_harmonic_ratio": round(harmonic_ratio, 4),
        "chroma_luma_edge_ratio": round(bleed_ratio, 4),
    }


def run_all_detectors(
    rgb_u8: np.ndarray,
    *,
    rgb_f32: np.ndarray | None = None,
    ref_f32: np.ndarray | None = None,
    tile_size: int = 512,
) -> dict[str, Any]:
    """Run all 12 domain-specific artifact detectors and return a unified dict."""
    f32 = _ensure_f32(rgb_f32 if rgb_f32 is not None else rgb_u8)
    u8 = _ensure_u8(rgb_u8)
    return {
        "zippering": detect_zippering(f32),
        "false_color": detect_false_color(f32),
        "mazing": detect_mazing(f32),
        "purple_fringing": detect_purple_fringing(f32),
        "highlight_hue_shift": detect_highlight_hue_shift(f32),
        "lateral_ca": detect_lateral_ca(f32),
        "haloing_mtf": detect_haloing_mtf(f32),
        "tile_seams": detect_tile_seams(f32, tile_size=tile_size),
        "banding": detect_banding(u8),
        "noise_and_texture": detect_noise_and_texture(f32, ref_rgb_f32=ref_f32),
        "pdaf_fpn": detect_pdaf_fpn(f32),
        "jpeg_block_chroma_bleed": detect_jpeg_block_chroma_bleed(u8),
    }
