"""Deterministic synthetic ground-truth RGB targets and Bayer RGGB helpers.

Strictly OSI open-source dependencies: numpy, scipy (optional), opencv-python (optional).
"""

from __future__ import annotations

import numpy as np


# Approximate sRGB values for the 24 Macbeth ColorChecker Classic patches (D65).
_COLORCHECKER_SRGB: tuple[tuple[float, float, float], ...] = (
    (0.451, 0.322, 0.267),  # 1. Dark Skin
    (0.761, 0.588, 0.510),  # 2. Light Skin
    (0.384, 0.478, 0.616),  # 3. Blue Sky
    (0.341, 0.424, 0.263),  # 4. Foliage
    (0.522, 0.502, 0.694),  # 5. Blue Flower
    (0.404, 0.741, 0.667),  # 6. Bluish Green
    (0.839, 0.494, 0.173),  # 7. Orange
    (0.314, 0.357, 0.651),  # 8. Purplish Blue
    (0.757, 0.353, 0.388),  # 9. Moderate Red
    (0.369, 0.235, 0.424),  # 10. Purple
    (0.616, 0.737, 0.251),  # 11. Yellow Green
    (0.878, 0.639, 0.180),  # 12. Orange Yellow
    (0.220, 0.239, 0.588),  # 13. Blue
    (0.275, 0.580, 0.286),  # 14. Green
    (0.686, 0.212, 0.235),  # 15. Red
    (0.906, 0.780, 0.122),  # 16. Yellow
    (0.733, 0.337, 0.584),  # 17. Magenta
    (0.031, 0.522, 0.631),  # 18. Cyan
    (0.953, 0.953, 0.949),  # 19. White
    (0.784, 0.784, 0.784),  # 20. Neutral 8
    (0.627, 0.627, 0.627),  # 21. Neutral 6.5
    (0.478, 0.478, 0.475),  # 22. Neutral 5
    (0.333, 0.333, 0.333),  # 23. Neutral 3.5
    (0.204, 0.204, 0.204),  # 24. Black
)


def rgb_to_bayer_rggb(
    rgb: np.ndarray,
    *,
    black_level: int = 512,
    white_level: int = 16380,
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Simulate a 14-bit RGGB Bayer mosaic from linear/display RGB float32 [0..1].

    Divides channels by ``wb_gains`` so applying ``wb_gains`` during raw decode
    recovers the input balance.
    """
    arr = np.asarray(rgb, dtype=np.float32)
    h = arr.shape[0] & ~1
    w = arr.shape[1] & ~1
    arr = np.clip(arr[:h, :w, :3], 0.0, 1.0)
    r_g, g_g, b_g = (max(float(g), 1e-6) for g in wb_gains)
    scaled = np.empty_like(arr)
    scaled[..., 0] = arr[..., 0] / r_g
    scaled[..., 1] = arr[..., 1] / g_g
    scaled[..., 2] = arr[..., 2] / b_g
    scaled = np.clip(scaled, 0.0, 1.0)

    mosaic = np.empty((h, w), dtype=np.float32)
    mosaic[0::2, 0::2] = scaled[0::2, 0::2, 0]  # R
    mosaic[0::2, 1::2] = scaled[0::2, 1::2, 1]  # G1
    mosaic[1::2, 0::2] = scaled[1::2, 0::2, 1]  # G2
    mosaic[1::2, 1::2] = scaled[1::2, 1::2, 2]  # B

    span = float(white_level - black_level)
    raw = np.round(black_level + mosaic * span)
    return np.clip(raw, 0, 65535).astype(np.uint16)


def bayer_simple_bilinear(
    bayer: np.ndarray,
    *,
    black_level: int = 512,
    white_level: int = 16380,
    wb_gains: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Fast exact RGGB bilinear demosaic returning float32 RGB [0..1]."""
    raw = np.asarray(bayer, dtype=np.float32)
    h = raw.shape[0] & ~1
    w = raw.shape[1] & ~1
    span = max(float(white_level - black_level), 1.0)
    norm = np.clip((raw[:h, :w] - float(black_level)) / span, 0.0, 1.0)

    pad = np.pad(norm, 1, mode="reflect")
    r_mask = np.zeros((h, w), dtype=np.float32)
    g_mask = np.zeros((h, w), dtype=np.float32)
    b_mask = np.zeros((h, w), dtype=np.float32)
    r_mask[0::2, 0::2] = 1.0
    g_mask[0::2, 1::2] = 1.0
    g_mask[1::2, 0::2] = 1.0
    b_mask[1::2, 1::2] = 1.0

    def _box3(img: np.ndarray, msk: np.ndarray) -> np.ndarray:
        p = np.pad(img * msk, 1, mode="reflect")
        pm = np.pad(msk, 1, mode="reflect")
        num = (
            p[0:h, 0:w] + p[0:h, 1 : w + 1] + p[0:h, 2 : w + 2]
            + p[1 : h + 1, 0:w] + p[1 : h + 1, 1 : w + 1] + p[1 : h + 1, 2 : w + 2]
            + p[2 : h + 2, 0:w] + p[2 : h + 2, 1 : w + 1] + p[2 : h + 2, 2 : w + 2]
        )
        den = (
            pm[0:h, 0:w] + pm[0:h, 1 : w + 1] + pm[0:h, 2 : w + 2]
            + pm[1 : h + 1, 0:w] + pm[1 : h + 1, 1 : w + 1] + pm[1 : h + 1, 2 : w + 2]
            + pm[2 : h + 2, 0:w] + pm[2 : h + 2, 1 : w + 1] + pm[2 : h + 2, 2 : w + 2]
        )
        return num / np.maximum(den, 1e-6)

    del pad  # unused
    r_out = np.where(r_mask > 0.5, norm, _box3(norm, r_mask))
    g_out = np.where(g_mask > 0.5, norm, _box3(norm, g_mask))
    b_out = np.where(b_mask > 0.5, norm, _box3(norm, b_mask))

    rgb = np.stack([r_out * wb_gains[0], g_out * wb_gains[1], b_out * wb_gains[2]], axis=-1)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def make_zone_plate(size: int = 512) -> np.ndarray:
    """Circular Fresnel zone plate sweeping spatial frequency 0 -> f_Nyquist."""
    s = int(size)
    half = (s - 1) * 0.5
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    r2 = (xx - half) ** 2 + (yy - half) ** 2
    # Local frequency df/dr = pi * r / (s - 1) -> hits pi rad/px (Nyquist) at edge.
    phase = (np.pi / max(float(s - 1), 1.0)) * r2
    pat = 0.5 + 0.45 * np.cos(phase)
    # Slight neutral vignette guard so corners don't clip.
    return np.repeat(pat[..., None], 3, axis=-1).astype(np.float32)


def _tilted_step_patch(h: int, w: int, angle_deg: float = 5.0, vertical: bool = True, lo: float = 0.1, hi: float = 0.9) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.deg2rad(angle_deg)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    if vertical:
        d = (xx - cx) * np.cos(rad) + (yy - cy) * np.sin(rad)
    else:
        d = (yy - cy) * np.cos(rad) + (xx - cx) * np.sin(rad)
    # Analytic anti-aliased 1-px erf-like sigmoid transition for clean ESF.
    t = 1.0 / (1.0 + np.exp(-np.clip(d * 6.0, -40.0, 40.0)))
    return (lo + (hi - lo) * t).astype(np.float32)


def inject_lateral_ca(rgb: np.ndarray, *, r_shift_px: float = 1.5, b_shift_px: float = -1.5) -> np.ndarray:
    """Inject known radial lateral chromatic aberration into R and B channels."""
    from scipy.ndimage import map_coordinates

    arr = np.asarray(rgb, dtype=np.float32)
    h, w = arr.shape[:2]
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    max_r = max(float(np.hypot(cy, cx)), 1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dy = yy - cy
    dx = xx - cx
    rr = np.hypot(dy, dx)
    ux = np.where(rr > 1e-5, dx / np.maximum(rr, 1e-5), 0.0)
    uy = np.where(rr > 1e-5, dy / np.maximum(rr, 1e-5), 0.0)
    scale = rr / max_r

    out = arr.copy()
    if r_shift_px != 0.0:
        out[..., 0] = map_coordinates(
            arr[..., 0], [yy - uy * r_shift_px * scale, xx - ux * r_shift_px * scale], order=3, mode="nearest"
        )
    if b_shift_px != 0.0:
        out[..., 2] = map_coordinates(
            arr[..., 2], [yy - uy * b_shift_px * scale, xx - ux * b_shift_px * scale], order=3, mode="nearest"
        )
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def make_slanted_edge_grid(size: int = 512, *, angle_deg: float = 5.0) -> np.ndarray:
    """5-deg tilted step edges (center + 4 corners, tangential/radial) for MTF50/ESF/LCA."""
    s = int(size)
    canvas = np.full((s, s), 0.25, dtype=np.float32)
    ps = max(s // 4, 32)
    positions = [
        (s // 2 - ps // 2, s // 2 - ps // 2, True, 0.08, 0.92),  # center vertical
        (s // 16, s // 16, True, 0.08, 0.92),  # TL
        (s // 16, s - s // 16 - ps, False, 0.08, 0.92),  # TR
        (s - s // 16 - ps, s // 16, False, 0.08, 0.92),  # BL
        (s - s // 16 - ps, s - s // 16 - ps, True, 0.08, 0.92),  # BR
    ]
    for y0, x0, vert, lo, hi in positions:
        y1 = min(s, y0 + ps)
        x1 = min(s, x0 + ps)
        canvas[y0:y1, x0:x1] = _tilted_step_patch(y1 - y0, x1 - x0, angle_deg=angle_deg, vertical=vert, lo=lo, hi=hi)
    # Add two subtle mid-contrast inner squares for MTF50P / haloing checks.
    mp = max(s // 6, 24)
    cy = s // 2 - mp // 2
    canvas[cy : cy + mp, s // 16 : s // 16 + mp] = _tilted_step_patch(mp, mp, angle_deg=-angle_deg, vertical=True, lo=0.35, hi=0.65)
    canvas[cy : cy + mp, s - s // 16 - mp : s - s // 16] = _tilted_step_patch(mp, mp, angle_deg=angle_deg, vertical=True, lo=0.35, hi=0.65)
    return np.repeat(canvas[..., None], 3, axis=-1).astype(np.float32)


def make_dead_leaves(size: int = 512, seed: int = 42) -> np.ndarray:
    """Stochastic overlapping disks (~1/f radius distribution, low+mid contrast)."""
    s = int(size)
    rng = np.random.default_rng(seed)
    canvas = np.full((s, s), 0.5, dtype=np.float32)
    r_min = 1.5
    r_max = max(s * 0.14, 16.0)
    # Approximate 1/r^3 draw count weighting -> P(r) ~ 1/r^2 gives ~1/f power spectrum.
    n_disks = max(800, int(1200 * (s / 512.0) ** 1.4))
    u = rng.uniform(0.0, 1.0, size=n_disks)
    radii = 1.0 / (u * (1.0 / r_min - 1.0 / r_max) + 1.0 / r_max)
    cx_all = rng.uniform(0.0, float(s), size=n_disks)
    cy_all = rng.uniform(0.0, float(s), size=n_disks)
    # Alternate low and mid contrast neutral tones.
    vals = rng.uniform(0.18, 0.82, size=n_disks).astype(np.float32)

    for cx, cy, r, val in zip(cx_all, cy_all, radii, vals):
        ri = int(np.ceil(r))
        x0 = max(0, int(np.floor(cx - ri)))
        x1 = min(s, int(np.ceil(cx + ri)) + 1)
        y0 = max(0, int(np.floor(cy - ri)))
        y1 = min(s, int(np.ceil(cy + ri)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
        canvas[y0:y1, x0:x1][mask] = val

    return np.repeat(canvas[..., None], 3, axis=-1).astype(np.float32)


def make_colorchecker_and_ramps(size: int = 512) -> np.ndarray:
    """Macbeth ColorChecker 24 approximate sRGB patches + smooth gray/chroma ramps."""
    s = int(size)
    out = np.full((s, s, 3), 0.12, dtype=np.float32)
    grid_h = int(s * 0.62)
    rows, cols = 4, 6
    margin = max(s // 48, 4)
    cell_w = (s - margin * (cols + 1)) // cols
    cell_h = (grid_h - margin * (rows + 1)) // rows
    for idx, rgb in enumerate(_COLORCHECKER_SRGB):
        r = idx // cols
        c = idx % cols
        y0 = margin + r * (cell_h + margin)
        x0 = margin + c * (cell_w + margin)
        out[y0 : y0 + cell_h, x0 : x0 + cell_w] = rgb

    # Bottom section: smooth gray + R/G/B/skin-tone gradient ramps for banding/ΔE.
    ramp_y0 = grid_h + margin
    ramp_total_h = s - ramp_y0 - margin
    n_ramps = 4
    rh = max(ramp_total_h // n_ramps, 8)
    t = np.linspace(0.0, 1.0, s - 2 * margin, dtype=np.float32)
    ramp_specs = [
        np.stack([t, t, t], axis=-1),  # neutral gray
        np.stack([t, 0.25 * (1.0 - t), 0.25 * (1.0 - t)], axis=-1),  # red-neutral
        np.stack([0.2 + 0.6 * t, 0.5 + 0.35 * t, 0.85 - 0.1 * t], axis=-1),  # sky ramp
        np.stack([0.35 + 0.55 * t, 0.22 + 0.45 * t, 0.16 + 0.35 * t], axis=-1),  # skin ramp
    ]
    for i, r_arr in enumerate(ramp_specs):
        y0 = ramp_y0 + i * rh
        y1 = min(s - margin, y0 + rh - 2)
        if y1 > y0:
            out[y0:y1, margin : margin + r_arr.shape[0]] = r_arr[None, :, :]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def make_clipped_specular_grid(size: int = 512) -> np.ndarray:
    """High-contrast clipped disks with asymmetric R/G/B clipping & simulated WB gain."""
    s = int(size)
    # Dark neutral gradient backdrop (0.04..0.18).
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    bg = 0.05 + 0.12 * (yy / max(float(s - 1), 1.0))
    out = np.repeat(bg[..., None], 3, axis=-1).astype(np.float32)

    centers = [
        (0.22, 0.25, 0.075, (1.0, 1.0, 1.0)),
        (0.50, 0.25, 0.075, (1.0, 0.82, 0.72)),  # warm clipped
        (0.78, 0.25, 0.075, (0.72, 0.86, 1.0)),  # cool clipped
        (0.22, 0.55, 0.060, (1.0, 0.96, 0.90)),  # WB-skewed highlight
        (0.50, 0.55, 0.060, (1.0, 1.0, 1.0)),    # hard neutral spec
        (0.78, 0.55, 0.060, (0.95, 0.95, 1.0)),  # purple-fringe bait
        (0.35, 0.82, 0.050, (1.0, 0.78, 0.96)),  # pink-highlight bait
        (0.65, 0.82, 0.050, (0.85, 1.0, 0.85)),  # green-channel lead
    ]
    for fx, fy, fr, color in centers:
        cx, cy, rad = fx * s, fy * s, fr * s
        dist = np.hypot(xx - cx, yy - cy)
        # Soft shoulder from 0.7..0.95 surrounding a hard clipped core.
        core = np.clip((rad * 1.35 - dist) / max(rad * 0.45, 1.0), 0.0, 1.0)
        hard = (dist <= rad * 0.72).astype(np.float32)
        amt = np.maximum(core * 0.88, hard)
        col = np.array(color, dtype=np.float32)
        for c in range(3):
            out[..., c] = np.maximum(out[..., c], amt * col[c])
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def make_chroma_bars_and_checker(size: int = 512) -> np.ndarray:
    """1-px saturated R/G/B bars on neutral/black + checkerboard crossing tile boundary."""
    s = int(size)
    out = np.full((s, s, 3), 0.04, dtype=np.float32)
    mid = s // 2

    # Top-left: 1-px vertical R/G/B bars on black.
    for x in range(16, mid - 16, 6):
        out[16 : mid - 16, x] = (1.0, 0.0, 0.0)
        out[16 : mid - 16, x + 2] = (0.0, 1.0, 0.0)
        out[16 : mid - 16, x + 4] = (0.0, 0.0, 1.0)

    # Top-right: 1-px horizontal R/G/B bars on neutral 0.5 gray.
    out[16 : mid - 16, mid + 16 : s - 16] = 0.5
    for y in range(16, mid - 16, 6):
        out[y, mid + 16 : s - 16] = (1.0, 0.0, 0.0)
        out[y + 2, mid + 16 : s - 16] = (0.0, 1.0, 0.0)
        out[y + 4, mid + 16 : s - 16] = (0.0, 0.0, 1.0)

    # Bottom: 8x8 and 1x1 checkerboards straddling center seam (x = mid).
    yy, xx = np.mgrid[mid:s, 0:s]
    chk_8 = (((xx // 8) + (yy // 8)) % 2).astype(np.float32)
    chk_1 = ((xx + yy) % 2).astype(np.float32)
    out[mid:s, 0:mid] = np.repeat(chk_8[:, 0:mid, None], 3, axis=-1) * 0.92 + 0.04
    out[mid:s, mid:s] = np.repeat(chk_1[:, mid:s, None], 3, axis=-1) * 0.92 + 0.04

    # Saturated chroma step edge crossing tile seam vertically.
    band_y0 = max(mid - 20, 0)
    band_y1 = min(mid + 20, s)
    out[band_y0:band_y1, mid - 48 : mid] = (0.95, 0.1, 0.1)
    out[band_y0:band_y1, mid : mid + 48] = (0.1, 0.95, 0.95)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def make_flat_dark_with_defects(
    size: int = 512,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, int | str]]]:
    """Flat dark/mid patch with hot/cold/dead pixels, 16-row Sony PDAF stripes, and read noise.

    Returns ``(clean_rgb, noisy_rgb, defect_coords)``.
    """
    s = int(size)
    rng = np.random.default_rng(seed)
    clean = np.full((s, s, 3), 0.12, dtype=np.float32)
    # Right half slightly lighter mid-gray flat patch.
    clean[:, s // 2 :] = 0.42
    noisy = clean.copy()

    # Gaussian read noise.
    noisy += rng.normal(0.0, 0.008, size=noisy.shape).astype(np.float32)

    # 16-row Sony-pitch PDAF banding stripes.
    for row in range(8, s, 16):
        noisy[row, :, :] += 0.018

    defect_coords: list[dict[str, int | str]] = []
    # Inner 1-px border hot/cold defects explicitly at x=1 and x=w-2.
    border_defects = [
        (s // 4, 1, "hot"),
        (s // 2, 1, "cold"),
        (3 * s // 4, s - 2, "hot"),
        (s // 3, s - 2, "dead"),
    ]
    for y, x, kind in border_defects:
        if 0 <= y < s and 0 <= x < s:
            val = 0.99 if kind == "hot" else 0.0
            noisy[y, x] = val
            defect_coords.append({"y": int(y), "x": int(x), "kind": kind})

    # Interior hot/cold/dead pixels.
    for _ in range(36):
        y = int(rng.integers(4, s - 4))
        x = int(rng.integers(4, s - 4))
        kind = str(rng.choice(["hot", "cold", "dead"]))
        val = 0.99 if kind == "hot" else 0.0
        noisy[y, x] = val
        defect_coords.append({"y": y, "x": x, "kind": kind})

    return clean, np.clip(noisy, 0.0, 1.0).astype(np.float32), defect_coords


def generate_all_targets(size: int = 512) -> dict[str, dict]:
    """Generate all 7 deterministic synthetic ground-truth targets."""
    clean_flat, noisy_flat, defect_coords = make_flat_dark_with_defects(size=size)
    return {
        "zone_plate": {
            "name": "zone_plate",
            "description": "Circular Fresnel zone plate (0 -> Nyquist) for aliasing, moire, zippering",
            "rgb": make_zone_plate(size=size),
        },
        "slanted_edge_grid": {
            "name": "slanted_edge_grid",
            "description": "5-deg tilted step edges (center + corners) for MTF50/MTF50P/ESF/LCA",
            "rgb": make_slanted_edge_grid(size=size),
        },
        "dead_leaves": {
            "name": "dead_leaves",
            "description": "Stochastic ~1/f overlapping disks for Noise-vs-Detail Pareto",
            "rgb": make_dead_leaves(size=size, seed=42),
        },
        "colorchecker_and_ramps": {
            "name": "colorchecker_and_ramps",
            "description": "Macbeth ColorChecker 24 patches + smooth gradient ramps for dE00/Oklab/banding",
            "rgb": make_colorchecker_and_ramps(size=size),
        },
        "clipped_specular_grid": {
            "name": "clipped_specular_grid",
            "description": "High-contrast asymmetrically clipped disks for pink-highlight & purple-fringe",
            "rgb": make_clipped_specular_grid(size=size),
        },
        "chroma_bars_and_checker": {
            "name": "chroma_bars_and_checker",
            "description": "1-px saturated R/G/B bars + checkerboard crossing seam for bleed/blocking/seams",
            "rgb": make_chroma_bars_and_checker(size=size),
        },
        "flat_dark_with_defects": {
            "name": "flat_dark_with_defects",
            "description": "Flat dark/mid patch with border+interior defects, 16-row PDAF stripes, read noise",
            "rgb": noisy_flat,
            "clean_rgb": clean_flat,
            "defect_coords": defect_coords,
        },
    }
