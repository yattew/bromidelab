#!/usr/bin/env python3
"""Suite 4 (manual): Digital-vs-Film Stock Accuracy Benchmark.

Downloads ONLY reference-listed digital + real film scan pairs from
`tools/bench/film_ref_manifest.json` into gitignored `.bench/corpus/film_ref/`
(never commits copyrighted binaries), runs every digital image through
BromideLab's real GPU render engine with the stock's `film_sim` defaults,
measures paired luminance-zone CIE Delta E 2000, bounded linear EV-aligned
Delta E 2000, chroma-only Delta E, and legacy 11-quantile Delta E 2000 vs the
real film scan AND vs the unmodified digital baseline. Emits an offline HTML
report with per-stock closest/worst pairs, per-scene_bucket summary, -6..+4 EV
Film-Base DR wedge check, and a dedicated Diagnostic / Caveat Pairs section
for `double_simmed`, `lr_autotone_baseline`, and `quarantined_pairs`.

Usage:
  uv run python tools/bench/suite_film_sim.py --open
  uv run python tools/bench/suite_film_sim.py --stock kodak_portra_400 --open
  uv run python tools/bench/suite_film_sim.py --stocks-dir .bench/candidates/latest
  uv run python tools/bench/suite_film_sim.py --verify-only
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from bromidelab import models
from bromidelab.adapters.codec import PillowCodec
from bromidelab.adapters.decoder import decode_image
from bromidelab.adapters.denoiser import make_denoiser
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.contracts import ComputeProfile, JobSpec, make_source_fp
from bromidelab.models import EditParams, get_stock_spec
from bromidelab.pipeline.kernels import apply_hd_tone_curve
from bromidelab.pipeline.runner import analyze_full_frame, render_job
from suite_color_deviation import delta_e_2000, srgb_u8_to_lab

DEFAULT_MANIFEST = BENCH_DIR / "film_ref_manifest.json"
DEFAULT_STOCKS_DIR = REPO_ROOT / "src" / "bromidelab" / "data" / "film_stocks"
CACHE_ROOT = REPO_ROOT / ".bench" / "corpus" / "film_ref"
QUANTILES = np.array([2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 98], dtype=np.float32)
RAW_EXTENSIONS = {".cr3", ".cr2", ".arw", ".nef", ".dng", ".raf", ".orf", ".rw2"}
PAIRED_ZONE_COUNT = 10
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Linear Rec.2020 -> linear sRGB/Rec.709 matrix
_REC2020_TO_SRGB = np.array(
    [
        [1.6605, -0.5876, -0.0728],
        [-0.1246, 1.1329, -0.0083],
        [-0.0182, -0.1006, 1.1187],
    ],
    dtype=np.float32,
)


def _open_html(path: Path) -> None:
    try:
        if sys.platform == "darwin":
            res = subprocess.run(["open", "-a", "Google Chrome", str(path)], check=False)
            if res.returncode == 0:
                return
        webbrowser.open(path.resolve().as_uri())
    except OSError as exc:
        print(f"[WARN] Could not open {path}: {exc}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_preset_version(stocks_dir: Path | None) -> str:
    base = stocks_dir or getattr(models, "STOCKS_DIR", DEFAULT_STOCKS_DIR)
    defaults_path = Path(base) / "_defaults.json"
    if defaults_path.is_file():
        try:
            return str(json.loads(defaults_path.read_text(encoding="utf-8")).get("preset_version", "unknown"))
        except Exception:
            return "unknown"
    return "unknown"


def _get_stocks_hash(stocks_dir: Path | None) -> str:
    if hasattr(models, "get_stocks_content_hash"):
        try:
            return str(models.get_stocks_content_hash())
        except Exception:
            pass
    base = Path(stocks_dir or DEFAULT_STOCKS_DIR)
    h = hashlib.sha256()
    for p in sorted(base.glob("*.json")):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _ext_from_url_or_bytes(url: str, data: bytes) -> str:
    clean = url.split("?", 1)[0].lower()
    for ext in (
        ".cr3", ".cr2", ".arw", ".nef", ".dng", ".raf", ".orf", ".rw2",
        ".webp", ".png", ".tif", ".tiff", ".jpeg", ".jpg",
    ):
        if clean.endswith(ext):
            return ".jpg" if ext == ".jpeg" else ext
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    return ".jpg"


def fetch_asset(
    pair_id: str,
    role: str,
    url: str,
    *,
    expected_sha256: str | None = None,
    referer: str | None = None,
    verify_only: bool = False,
) -> Path | None:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    existing = sorted(CACHE_ROOT.glob(f"{pair_id}_{role}.*"))
    if existing:
        p = existing[0]
        if expected_sha256:
            got = _sha256_file(p)
            if got.lower() == expected_sha256.lower():
                return p
            if verify_only:
                print(f"  [SHA MISMATCH] {p.name}: expected {expected_sha256[:12]} got {got[:12]}")
                return None
            p.unlink(missing_ok=True)
        elif p.stat().st_size > 1024:
            return p

    if verify_only:
        print(f"  [MISSING] {pair_id}_{role}")
        return None

    headers = {"User-Agent": USER_AGENT, "Accept": "image/avif,image/webp,image/*,*/*;q=0.8"}
    if referer:
        headers["Referer"] = referer
    req = urllib.request.Request(url, headers=headers)
    data = urllib.request.urlopen(req, timeout=25).read()
    ext = _ext_from_url_or_bytes(url, data)
    dest = CACHE_ROOT / f"{pair_id}_{role}{ext}"
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    if expected_sha256:
        got = _sha256_file(tmp)
        if got.lower() != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256} got {got}")
    tmp.replace(dest)
    return dest


def _apply_norm_crop(rgb: Image.Image, crop: list[float] | None) -> Image.Image:
    if not crop or len(crop) != 4:
        return rgb
    l, t, r, b = crop
    w, h = rgb.size
    box = (
        max(0, min(w - 1, int(round(l * w)))),
        max(0, min(h - 1, int(round(t * h)))),
        max(1, min(w, int(round(r * w)))),
        max(1, min(h, int(round(b * h)))),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        return rgb
    return rgb.crop(box)


def _linear_to_srgb_u8(lin_rgb: np.ndarray) -> np.ndarray:
    c = np.clip(np.nan_to_num(lin_rgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _srgb_u8_to_linear(rgb_u8: np.ndarray) -> np.ndarray:
    s = rgb_u8.astype(np.float32) / np.float32(255.0)
    return np.where(s <= 0.04045, s / 12.92, np.power((s + 0.055) / 1.055, 2.4)).astype(np.float32)


def _rec2020_lin_to_srgb_u8(lin_rec2020: np.ndarray, *, max_edge: int = 1280) -> np.ndarray:
    srgb_lin = lin_rec2020 @ _REC2020_TO_SRGB.T
    u8 = _linear_to_srgb_u8(srgb_lin)
    h, w = u8.shape[:2]
    if max(w, h) > max_edge:
        s = max_edge / float(max(w, h))
        u8 = cv2.resize(u8, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    return u8


def load_rgb_u8(
    path: Path,
    *,
    max_edge: int = 1280,
    crop: list[float] | None = None,
    decoded_rec2020: np.ndarray | None = None,
) -> np.ndarray:
    if path.suffix.lower() in RAW_EXTENSIONS:
        if decoded_rec2020 is not None:
            rgb_u8 = _rec2020_lin_to_srgb_u8(decoded_rec2020, max_edge=max_edge)
        else:
            dec = decode_image(str(path), half_size=False, fast_demosaic=True, use_gpu_demosaic=False)
            rgb_u8 = _rec2020_lin_to_srgb_u8(dec.linear_rec2020, max_edge=max_edge)
        if crop and len(crop) == 4:
            im = _apply_norm_crop(Image.fromarray(rgb_u8), crop)
            return np.asarray(im, dtype=np.uint8)
        return rgb_u8

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        rgb = _apply_norm_crop(im.convert("RGB"), crop)
        w, h = rgb.size
        if max(w, h) > max_edge:
            s = max_edge / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
        return np.asarray(rgb, dtype=np.uint8)


def materialize_cropped_digital(path: Path, pair_id: str, crop: list[float] | None) -> Path:
    if not crop:
        return path
    crop_dir = CACHE_ROOT / "_cropped"
    crop_dir.mkdir(parents=True, exist_ok=True)
    out_path = crop_dir / f"{pair_id}_digital.png"
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        rgb = _apply_norm_crop(im.convert("RGB"), crop)
        rgb.save(out_path, format="PNG")
    return out_path


def center_crop_match_aspect(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    ra, rb = wa / max(1.0, float(ha)), wb / max(1.0, float(hb))
    aspect_diff = abs(ra - rb) / max(ra, rb)

    def _crop(img: np.ndarray, target_r: float) -> np.ndarray:
        h, w = img.shape[:2]
        r = w / max(1.0, float(h))
        if r > target_r:
            nw = max(1, int(round(h * target_r)))
            x0 = (w - nw) // 2
            return img[:, x0 : x0 + nw]
        nh = max(1, int(round(w / target_r)))
        y0 = (h - nh) // 2
        return img[y0 : y0 + nh, :]

    target = 0.5 * (ra + rb)
    return _crop(a, target), _crop(b, target), float(aspect_diff)


def paired_zone_lab(lab: np.ndarray, n_bins: int = PAIRED_ZONE_COUNT) -> np.ndarray:
    """Compute n_bins equal-frequency luminance strata returning coupled median (L*, a*, b*)."""
    flat = lab.reshape(-1, 3)
    order = np.argsort(flat[:, 0], kind="mergesort")
    sorted_lab = flat[order]
    n = sorted_lab.shape[0]
    zones = np.empty((n_bins, 3), dtype=np.float32)
    for i in range(n_bins):
        lo = (i * n) // n_bins
        hi = max(lo + 1, ((i + 1) * n) // n_bins)
        zones[i] = np.median(sorted_lab[lo:hi], axis=0)
    return zones


def _paired_zone_loss_for_ev(t_lin: np.ndarray, f_zones: np.ndarray, ev: float) -> tuple[float, float, np.ndarray]:
    gain = np.float32(2.0 ** ev)
    scaled_u8 = _linear_to_srgb_u8(t_lin * gain)
    t_lab = srgb_u8_to_lab(scaled_u8)
    t_zones = paired_zone_lab(t_lab)
    de = float(delta_e_2000(f_zones, t_zones).mean())
    chroma = float(np.hypot(t_zones[:, 1] - f_zones[:, 1], t_zones[:, 2] - f_zones[:, 2]).mean())
    return de, chroma, t_zones


def optimize_linear_ev_alignment(
    t_lin: np.ndarray,
    f_zones: np.ndarray,
    *,
    lo: float = -2.5,
    hi: float = 2.5,
) -> tuple[float, float, float]:
    """Bounded linear-light EV optimization in [lo, hi] minimizing paired_zone_de.

    Returns (best_ev_aligned_de, best_ev_shift_stops, best_chroma_de).
    Always evaluates ev=0.0 so alignment can never worsen the score.
    """
    grid = np.linspace(lo, hi, 21, dtype=np.float64)
    if 0.0 not in grid:
        grid = np.sort(np.append(grid, 0.0))
    best_ev = 0.0
    best_de, best_chroma, _ = _paired_zone_loss_for_ev(t_lin, f_zones, 0.0)
    for ev in grid:
        ev_f = float(ev)
        if ev_f == 0.0:
            continue
        de, ch, _ = _paired_zone_loss_for_ev(t_lin, f_zones, ev_f)
        if de < best_de:
            best_de, best_ev, best_chroma = de, ev_f, ch

    # Golden-section refinement around best grid point
    step = (hi - lo) / 20.0
    a = max(lo, best_ev - step)
    b = min(hi, best_ev + step)
    phi = (5.0 ** 0.5 - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, chc, _ = _paired_zone_loss_for_ev(t_lin, f_zones, c)
    fd, chd, _ = _paired_zone_loss_for_ev(t_lin, f_zones, d)
    for _ in range(10):
        if fc < fd:
            if fc < best_de:
                best_de, best_ev, best_chroma = fc, c, chc
            b, d, fd, chd = d, c, fc, chc
            c = b - phi * (b - a)
            fc, chc, _ = _paired_zone_loss_for_ev(t_lin, f_zones, c)
        else:
            if fd < best_de:
                best_de, best_ev, best_chroma = fd, d, chd
            a, c, fc, chc = c, d, fd, chd
            d = a + phi * (b - a)
            fd, chd, _ = _paired_zone_loss_for_ev(t_lin, f_zones, d)
    return best_de, best_ev, best_chroma


def compute_film_metrics(test_rgb: np.ndarray, film_rgb: np.ndarray) -> dict[str, Any]:
    """Compare test_rgb (digital or BromideLab sim) against real film_rgb.

    Primary metric (`paired_zone_de`): 10 equal-frequency luminance bins sorted
    by pixel L*, taking coupled median (L*, a*, b*) tuples per bin.
    Also reports bounded linear EV-aligned `ev_aligned_de`, `chroma_de`, and
    legacy 11-quantile `color_dist_de` for backward comparability.
    """
    t_c, f_c, aspect_diff = center_crop_match_aspect(test_rgb, film_rgb)
    th, tw = t_c.shape[:2]
    sc = min(1.0, 256.0 / max(tw, th))
    gw, gh = max(24, int(round(tw * sc))), max(24, int(round(th * sc)))
    t_small = cv2.resize(t_c, (gw, gh), interpolation=cv2.INTER_AREA)
    f_small = cv2.resize(f_c, (gw, gh), interpolation=cv2.INTER_AREA)
    t_lab = srgb_u8_to_lab(t_small)
    f_lab = srgb_u8_to_lab(f_small)

    # 1. Primary: paired luminance-stratified median Lab zone CIE Delta E 2000
    t_pzones = paired_zone_lab(t_lab)
    f_pzones = paired_zone_lab(f_lab)
    paired_zone_de = float(delta_e_2000(f_pzones, t_pzones).mean())
    chroma_de = float(np.hypot(t_pzones[:, 1] - f_pzones[:, 1], t_pzones[:, 2] - f_pzones[:, 2]).mean())

    # 2. Bounded linear-light EV alignment in [-2.5, +2.5] EV
    t_lin = _srgb_u8_to_linear(t_small)
    ev_aligned_de, ev_shift_stops, _ = optimize_linear_ev_alignment(t_lin, f_pzones, lo=-2.5, hi=2.5)
    l_shift = float(np.median(f_lab[..., 0]) - np.median(t_lab[..., 0]))

    # 3. Legacy 11-point marginal quantile Delta E 2000 (for backward comparability)
    tq = np.stack([np.percentile(t_lab[..., ch], QUANTILES) for ch in range(3)], axis=-1).astype(np.float32)
    fq = np.stack([np.percentile(f_lab[..., ch], QUANTILES) for ch in range(3)], axis=-1).astype(np.float32)
    color_dist_de = float(delta_e_2000(fq, tq).mean())

    # 4. Tone-zone signed deltas (test - film) using luminance quartiles
    def _zone_stats(lab: np.ndarray) -> dict[str, tuple[float, float, float, float]]:
        L = lab[..., 0]
        p25, p75 = float(np.percentile(L, 25)), float(np.percentile(L, 75))
        masks = {
            "sh": L <= p25,
            "mid": (L > p25) & (L < p75),
            "hi": L >= p75,
        }
        out = {}
        for z, m in masks.items():
            if not m.any():
                out[z] = (0.0, 0.0, 0.0, 0.0)
                continue
            Lv = float(lab[..., 0][m].mean())
            av = float(lab[..., 1][m].mean())
            bv = float(lab[..., 2][m].mean())
            cv_m = float(np.hypot(lab[..., 1][m], lab[..., 2][m]).mean())
            out[z] = (Lv, av, bv, cv_m)
        return out

    tz, fz = _zone_stats(t_lab), _zone_stats(f_lab)
    zones = {
        z: {
            "dL": round(tz[z][0] - fz[z][0], 2),
            "da": round(tz[z][1] - fz[z][1], 2),
            "db": round(tz[z][2] - fz[z][2], 2),
            "dC": round(tz[z][3] - fz[z][3], 2),
        }
        for z in ("sh", "mid", "hi")
    }

    t_con = float(np.percentile(t_lab[..., 0], 90) - np.percentile(t_lab[..., 0], 10))
    f_con = float(np.percentile(f_lab[..., 0], 90) - np.percentile(f_lab[..., 0], 10))
    d_contrast = t_con - f_con

    dL = float(t_lab[..., 0].mean() - f_lab[..., 0].mean())
    da = float(t_lab[..., 1].mean() - f_lab[..., 1].mean())
    db = float(t_lab[..., 2].mean() - f_lab[..., 2].mean())
    dC = float(np.hypot(t_lab[..., 1], t_lab[..., 2]).mean() - np.hypot(f_lab[..., 1], f_lab[..., 2]).mean())

    sb = min(1.0, 64.0 / max(tw, th))
    sw, sh = max(12, int(round(tw * sb))), max(12, int(round(th * sb)))
    de_sp = delta_e_2000(
        srgb_u8_to_lab(cv2.resize(f_c, (sw, sh), interpolation=cv2.INTER_AREA)),
        srgb_u8_to_lab(cv2.resize(t_c, (sw, sh), interpolation=cv2.INTER_AREA)),
    )

    return {
        "paired_zone_de": round(paired_zone_de, 3),
        "ev_aligned_de": round(ev_aligned_de, 3),
        "ev_shift_stops": round(ev_shift_stops, 3),
        "chroma_de": round(chroma_de, 3),
        "color_dist_de": round(color_dist_de, 3),
        "luma_shift_applied": round(l_shift, 2),
        "spatial_de_mean": round(float(de_sp.mean()), 3),
        "spatial_de_p95": round(float(np.percentile(de_sp, 95)), 3),
        "dL": round(dL, 2),
        "da": round(da, 2),
        "db": round(db, 2),
        "dC": round(dC, 2),
        "d_contrast": round(d_contrast, 2),
        "aspect_diff": round(aspect_diff, 3),
        "zones": zones,
    }


def evaluate_film_base_dr_wedge(stock_ids: list[str]) -> list[dict[str, Any]]:
    """Evaluate -6..+4 EV step wedge comparing film_base_w=1.0 vs film_sim (0.0)."""
    evs = np.linspace(-6.0, 4.0, 101, dtype=np.float32)
    lin = (np.float32(0.18) * np.power(np.float32(2.0), evs)).astype(np.float32)
    patch = np.repeat(lin[:, None, None], 3, axis=2)

    def _stats(y: np.ndarray) -> tuple[float, float, float, float]:
        # Effective DR stops where output spans [0.02, 0.98]
        in_range = np.where((y >= 0.02) & (y <= 0.98))[0]
        dr_stops = float(evs[in_range[-1]] - evs[in_range[0]]) if len(in_range) >= 2 else 0.0
        # Highlight slope (+1..+4 EV) and shadow slope (-6..-3 EV)
        hi_mask = evs >= 1.0
        sh_mask = evs <= -3.0
        hi_slope = float((y[hi_mask][-1] - y[hi_mask][0]) / max(1e-5, evs[hi_mask][-1] - evs[hi_mask][0]))
        sh_slope = float((y[sh_mask][-1] - y[sh_mask][0]) / max(1e-5, evs[sh_mask][-1] - evs[sh_mask][0]))
        superwhite_span = float(np.interp(3.32, evs, y) - np.interp(2.47, evs, y))
        return dr_stops, hi_slope, sh_slope, superwhite_span

    results = []
    for sid in stock_ids:
        spec = get_stock_spec(sid)
        sim_out = apply_hd_tone_curve(patch, spec, 1.0, film_base_w=0.0)
        base_out = apply_hd_tone_curve(patch, spec, 1.0, film_base_w=1.0)
        sim_y = np.asarray(sim_out[:, 0, :], dtype=np.float32).mean(axis=1)
        base_y = np.asarray(base_out[:, 0, :], dtype=np.float32).mean(axis=1)
        sim_dr, sim_hi, sim_sh, sim_sw = _stats(sim_y)
        base_dr, base_hi, base_sh, base_sw = _stats(base_y)
        passed = (
            base_dr >= sim_dr - 0.05
            and base_hi > 0.0
            and base_sh >= sim_sh - 1e-4
        )
        results.append({
            "stock_id": sid,
            "display_name": spec.display_name,
            "sim_dr_stops": round(sim_dr, 2),
            "base_dr_stops": round(base_dr, 2),
            "sim_hi_slope": round(sim_hi, 5),
            "base_hi_slope": round(base_hi, 5),
            "sim_sh_slope": round(sim_sh, 5),
            "base_sh_slope": round(base_sh, 5),
            "sim_superwhite_span": round(sim_sw, 5),
            "base_superwhite_span": round(base_sw, 5),
            "passed": bool(passed),
        })
    return results


def make_triptych_b64(dig_rgb: np.ndarray, sim_rgb: np.ndarray, film_rgb: np.ndarray, panel_h: int = 240) -> str:
    panels = []
    for label, img in (("Digital Input", dig_rgb), ("BromideLab Sim", sim_rgb), ("Real Film Scan", film_rgb)):
        h, w = img.shape[:2]
        pw = max(64, int(round(w * (panel_h / max(1, h)))))
        rs = cv2.resize(img, (pw, panel_h), interpolation=cv2.INTER_AREA if h > panel_h else cv2.INTER_LINEAR)
        bar = np.full((26, pw, 3), (24, 24, 28), dtype=np.uint8)
        cv2.putText(bar, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (238, 238, 242), 1, cv2.LINE_AA)
        panels.append(np.vstack([bar, rs]))
    sep = np.full((panel_h + 26, 4, 3), (62, 62, 70), dtype=np.uint8)
    joined = np.hstack([panels[0], sep, panels[1], sep, panels[2]])
    buf = io.BytesIO()
    Image.fromarray(joined).save(buf, format="JPEG", quality=86, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def render_digital_with_stock(
    dig_path: Path,
    stock_id: str,
    *,
    dec: Any,
    an: Any,
    backend: WgpuRenderBackend | None,
    denoiser: Any,
    codec: PillowCodec,
    tmp_dir: Path,
    max_edge: int = 1280,
) -> np.ndarray:
    spec = get_stock_spec(stock_id)
    use_gpu = backend is not None and backend.is_available()
    compute = ComputeProfile(
        device="auto" if use_gpu else "cpu",
        render_backend="wgpu" if use_gpu else "cpu",
        max_threads=0,
    )
    edits = EditParams(
        stock_id=stock_id,
        stock_strength=1.0,
        film_mode="film_sim",
        sharpening=0.0,
        chroma_nr=0.0,
        luma_nr=0.0,
        halation=spec.default_halation,
        halation_threshold=spec.default_halation_thresh,
        halation_spread=spec.default_halation_spread,
        bloom=0.0,
        vignette=0.0,
    )
    artifact = tmp_dir / f"bromidelab_fs_{stock_id}_{dig_path.stem}.jpg"
    job = JobSpec(
        job_id=f"filmsim_{stock_id}_{dig_path.stem}",
        kind="preview",
        lane="interactive",
        project_id="film_sim_bench",
        photo_id=f"p_{dig_path.stem}",
        photo_name=dig_path.name,
        source_path=str(dig_path),
        source_fp=make_source_fp(dig_path),
        cache_key=f"fs_{stock_id}_{dig_path.stem}",
        artifact_path=str(artifact),
        worker_epoch=1,
        session_epoch=1,
        photo_rev=1,
        edits=edits,
        quality_edge=max_edge,
        apply_crop=True,
        fmt="jpeg",
        fmt_quality=94,
        compute=compute,
    )
    out = render_job(
        job,
        decoded=dec,
        analysis=an,
        denoiser=denoiser,
        codec=codec,
        wgpu_backend=backend if use_gpu else None,
    )
    with Image.open(io.BytesIO(out.encoded_bytes)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _caveat_tags(p: dict[str, Any], *, is_quarantined: bool = False) -> list[str]:
    tags: list[str] = []
    if is_quarantined:
        tags.append("quarantined")
    if p.get("double_simmed"):
        tags.append("double_simmed")
    if p.get("lr_autotone_baseline"):
        tags.append("lr_autotone_baseline")
    return tags


def _badge(de: float) -> str:
    if de < 4.0:
        return f'<span class="badge b-ok">✓ {de:.2f}</span>'
    if de < 8.0:
        return f'<span class="badge b-mild">• {de:.2f}</span>'
    if de < 14.0:
        return f'<span class="badge b-warn">▲ {de:.2f}</span>'
    return f'<span class="badge b-crit">✕ {de:.2f}</span>'


def _delta_badge(imp: float) -> str:
    if imp > 0.5:
        return f'<span class="badge b-ok">✓ {imp:+.2f} closer</span>'
    if imp >= -0.5:
        return f'<span class="badge b-mild">• {imp:+.2f} flat</span>'
    return f'<span class="badge b-crit">✕ {imp:+.2f} worse</span>'


def _render_pair_card(title: str, pr: dict[str, Any], cls: str, stock_name: str) -> str:
    sm = pr["sim"]
    dm = pr["digital"]
    imp = dm["paired_zone_de"] - sm["paired_zone_de"]
    z = sm["zones"]
    aspect_note = " · ⚠ aspect differs >10%" if sm["aspect_diff"] > 0.10 else ""
    caveat_note = ""
    if pr.get("caveat_tags"):
        caveat_note = " · " + " ".join(f'<span class="badge b-warn">{html.escape(t)}</span>' for t in pr["caveat_tags"])
    src_link = (
        f'<a href="{html.escape(pr["source_page"])}" target="_blank" rel="noopener noreferrer">{html.escape(pr["credit"])}</a>'
        if pr.get("source_page")
        else html.escape(pr.get("credit", ""))
    )
    return f"""<figure class="pair-card {cls}">
      <figcaption>
        <div class="pair-head">
          <strong>{html.escape(title)} — {html.escape(pr["scene"])}</strong>
          <span>{_badge(sm["paired_zone_de"])} {_delta_badge(imp)}{caveat_note}</span>
        </div>
        <div class="pair-meta">
          Paired ΔE00 <strong>{sm["paired_zone_de"]:.2f}</strong> · RawDig {dm["paired_zone_de"]:.2f} · EV-aligned <strong>{sm["ev_aligned_de"]:.2f}</strong> (shift {sm["ev_shift_stops"]:+.2f} EV) · Chroma ΔE {sm["chroma_de"]:.2f} · Quantile ΔE00 {sm["color_dist_de"]:.2f} · Spatial {sm["spatial_de_mean"]:.2f}{aspect_note}
        </div>
        <div class="pair-meta mono">
          Zones (sim−film): Sh({z["sh"]["dL"]:+.1f}, {z["sh"]["da"]:+.1f}, {z["sh"]["db"]:+.1f}) · Mid({z["mid"]["dL"]:+.1f}, {z["mid"]["da"]:+.1f}, {z["mid"]["db"]:+.1f}) · Hi({z["hi"]["dL"]:+.1f}, {z["hi"]["da"]:+.1f}, {z["hi"]["db"]:+.1f}) · {src_link}
        </div>
      </figcaption>
      <img src="{pr["triptych_b64"]}" alt="{html.escape(stock_name)} {html.escape(title)}: Digital Input, BromideLab Sim, Real Film Scan" loading="lazy">
    </figure>"""


def build_html_report(report: dict[str, Any], out_html: Path) -> None:
    stocks = report["stocks"]
    gaps = report["coverage_gaps"]
    s_tot = report["summary"]
    bucket_rows = report.get("scene_buckets", [])
    dr_rows = report.get("film_base_dr_wedge", [])
    diag_pairs = report.get("diagnostic_pairs", [])

    # Diverging SVG showing mean Δa* and Δb* per stock
    row_h = 34
    svg_h = max(120, 44 + len(stocks) * row_h)
    cx = 420.0
    scale = 10.0
    bar_rows = []
    for i, st in enumerate(stocks):
        y = 32 + i * row_h
        da = float(st["mean_da"])
        db = float(st["mean_db"])
        wa, wb = min(220.0, abs(da) * scale), min(220.0, abs(db) * scale)
        xa = cx if da >= 0 else cx - wa
        xb = cx if db >= 0 else cx - wb
        bar_rows.append(
            f'<text x="12" y="{y + 15}" class="svg-label">{html.escape(st["display_name"])}</text>'
            f'<rect x="{xa:.1f}" y="{y + 1}" width="{wa:.1f}" height="9" rx="2" class="bar-a"/>'
            f'<rect x="{xb:.1f}" y="{y + 12}" width="{wb:.1f}" height="9" rx="2" class="bar-b"/>'
            f'<text x="{cx + 235:.0f}" y="{y + 14}" class="svg-val">a*{da:+.1f} / b*{db:+.1f}</text>'
        )
    cast_svg = f"""<svg viewBox="0 0 760 {svg_h}" class="cast-svg" role="img" aria-label="Per-stock mean CIE a* and b* color cast bias relative to real film scans">
      <line x1="{cx}" y1="18" x2="{cx}" y2="{svg_h - 8}" class="svg-axis"/>
      <text x="{cx - 10}" y="14" text-anchor="end" class="svg-hint">← Greener (−a*) / Bluer (−b*)</text>
      <text x="{cx + 10}" y="14" text-anchor="start" class="svg-hint">Redder (+a*) / Warmer (+b*) →</text>
      {"".join(bar_rows)}
    </svg>"""

    tbl_rows = []
    stock_sections = []
    for st in stocks:
        tbl_rows.append(
            f"""<tr>
              <th scope="row"><div class="row-title">{html.escape(st["display_name"])}</div><div class="row-sub">{html.escape(st["stock_id"])} · {st["pair_count"]} clean pair(s)</div></th>
              <td>{_badge(st["mean_paired_zone_de"])}</td>
              <td>{_badge(st["mean_dig_paired_zone_de"])}</td>
              <td>{_delta_badge(st["mean_improvement"])}</td>
              <td class="num">{st["mean_ev_aligned_de"]:.2f}</td>
              <td class="num">{st["mean_chroma_de"]:.2f}</td>
              <td class="num muted">{st["mean_sim_de"]:.2f}</td>
              <td class="num mono">{st["mean_dL"]:+.1f}, {st["mean_da"]:+.1f}, {st["mean_db"]:+.1f}</td>
              <td class="num">{st["best"]["sim"]["paired_zone_de"]:.2f} / {st["worst"]["sim"]["paired_zone_de"]:.2f}</td>
            </tr>"""
        )

        cards = []
        if st["worst"]["pair_id"] != st["best"]["pair_id"]:
            cards.append(_render_pair_card("Closest Recreation", st["best"], "is-best", st["display_name"]))
            cards.append(_render_pair_card("Worst Performing Pair", st["worst"], "is-worst", st["display_name"]))
        else:
            cards.append(_render_pair_card("Only Clean Pair", st["best"], "is-single", st["display_name"]))

        stock_sections.append(
            f"""<section class="stock-sec" id="stock-{html.escape(st['stock_id'])}">
              <h3>{html.escape(st["display_name"])} <span class="muted small">({st["pair_count"]} clean pair{"s" if st["pair_count"] != 1 else ""} · Paired ΔE00 {st["mean_paired_zone_de"]:.2f} · EV-aligned {st["mean_ev_aligned_de"]:.2f} · RawDig {st["mean_dig_paired_zone_de"]:.2f})</span></h3>
              <div class="pair-grid">{"".join(cards)}</div>
            </section>"""
        )

    bucket_html = ""
    if bucket_rows:
        b_trs = "".join(
            f"""<tr>
              <th scope="row"><code>{html.escape(b["bucket"])}</code></th>
              <td class="num">{b["pair_count"]}</td>
              <td>{_badge(b["mean_paired_zone_de"])}</td>
              <td class="num">{b["mean_ev_aligned_de"]:.2f}</td>
              <td class="num">{b["mean_chroma_de"]:.2f}</td>
              <td class="num">{b["mean_dig_paired_zone_de"]:.2f}</td>
              <td>{_delta_badge(b["mean_improvement"])}</td>
            </tr>"""
            for b in bucket_rows
        )
        bucket_html = f"""<h2>Per-Scene-Bucket Summary (Clean Pairs)</h2>
        <div tabindex="0" role="region" aria-label="Scene bucket metrics" class="table-wrapper">
          <table>
            <thead><tr><th>Scene Bucket</th><th>Pairs</th><th>Sim Paired ΔE00</th><th>EV-aligned</th><th>Chroma ΔE</th><th>RawDig Paired</th><th>vs Digital</th></tr></thead>
            <tbody>{b_trs}</tbody>
          </table>
        </div>"""

    dr_html = ""
    if dr_rows:
        d_trs = "".join(
            f"""<tr>
              <th scope="row">{html.escape(r["display_name"])} <span class="row-sub">({html.escape(r["stock_id"])})</span></th>
              <td class="num">{r["base_dr_stops"]:.2f}</td>
              <td class="num">{r["sim_dr_stops"]:.2f}</td>
              <td class="num mono">{r["base_hi_slope"]:.4f} / {r["sim_hi_slope"]:.4f}</td>
              <td class="num mono">{r["base_sh_slope"]:.4f} / {r["sim_sh_slope"]:.4f}</td>
              <td class="num mono">{r.get("base_superwhite_span", 0.0):.4f}</td>
              <td>{'<span class="badge b-ok">✓ PASS</span>' if r["passed"] else '<span class="badge b-crit">✕ FAIL</span>'}</td>
            </tr>"""
            for r in dr_rows
        )
        dr_html = f"""<h2>Film-Base Dynamic Range Wedge Check (−6..+4 EV)</h2>
        <div tabindex="0" role="region" aria-label="Film-Base DR wedge check" class="table-wrapper">
          <table>
            <thead><tr><th>Stock</th><th>Base DR (EV)</th><th>Sim DR (EV)</th><th>Hi Slope (Base/Sim)</th><th>Sh Slope (Base/Sim)</th><th>Base SW (+2.47..+3.32)</th><th>Invariant</th></tr></thead>
            <tbody>{d_trs}</tbody>
          </table>
        </div>"""

    diag_html = ""
    if diag_pairs:
        d_cards = "".join(
            _render_pair_card(f"Diagnostic · {p['stock_id']}", p, "is-diag", p["stock_id"])
            for p in diag_pairs
        )
        diag_html = f"""<h2>Diagnostic / Caveat Pairs ({len(diag_pairs)} excluded from headline means)</h2>
        <p class="lead">Pairs flagged <code>double_simmed</code>, <code>lr_autotone_baseline</code>, or listed in <code>quarantined_pairs</code> are rendered honestly below but excluded from stock/global headline averages.</p>
        <div class="pair-grid">{d_cards}</div>"""

    gap_items = "".join(f'<li><code>{html.escape(g["stock_id"])}</code> — {html.escape(g["display_name"])}</li>' for g in gaps)

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>BromideLab — Suite 4 Film Simulation Accuracy Report</title>
<style>
  :root {{
    --bg-light:#f6f6f4;--bg-dark:#141518;--surf-light:#fff;--surf-dark:#1c1e23;
    --surf2-light:#efefe9;--surf2-dark:#252830;--text-light:#17181c;--text-dark:#eceef2;
    --muted-light:#595e69;--muted-dark:#a2a8b5;--border-light:#d4d6dc;--border-dark:#383d47;
    --ok-light:#166534;--ok-dark:#75d999;--mild-light:#1e40af;--mild-dark:#8ab4ff;
    --warn-light:#92400e;--warn-dark:#fbbf24;--crit-light:#991b1b;--crit-dark:#f87171;
    --bara-light:#b91c1c;--bara-dark:#f87171;--barb-light:#1d4ed8;--barb-dark:#60a5fa;
    --bg:var(--bg-light);--surf:var(--surf-light);--surf2:var(--surf2-light);
    --text:var(--text-light);--muted:var(--muted-light);--border:var(--border-light);
    --ok:var(--ok-light);--mild:var(--mild-light);--warn:var(--warn-light);--crit:var(--crit-light);
    --bara:var(--bara-light);--barb:var(--barb-light);
    @media (prefers-color-scheme: dark) {{
      --bg:var(--bg-dark);--surf:var(--surf-dark);--surf2:var(--surf2-dark);
      --text:var(--text-dark);--muted:var(--muted-dark);--border:var(--border-dark);
      --ok:var(--ok-dark);--mild:var(--mild-dark);--warn:var(--warn-dark);--crit:var(--crit-dark);
      --bara:var(--bara-dark);--barb:var(--barb-dark);
    }}
    color-scheme:light dark;scrollbar-color:var(--muted) var(--surf2);
  }}
  *{{box-sizing:border-box}}
  body{{margin:0;padding:1.5rem clamp(1rem,3vw,2.25rem) 3rem;font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text);line-height:1.5}}
  header,main{{max-inline-size:1320px;margin-inline:auto}}
  h1{{font-size:clamp(1.35rem,2.6vw,1.9rem);margin:0 0 .35rem}}
  h2{{font-size:1.15rem;margin:2rem 0 .75rem}}
  h3{{font-size:1rem;margin:0 0 .65rem}}
  p.lead{{margin:0 0 1.2rem;color:var(--muted);max-inline-size:82ch;font-size:.94rem}}
  .meta-bar{{display:flex;flex-wrap:wrap;gap:.45rem 1.2rem;font-size:.82rem;color:var(--muted);padding:.65rem .9rem;background:var(--surf);border:1px solid var(--border);border-radius:8px;margin-block-end:1.25rem}}
  .meta-bar strong{{color:var(--text)}}
  .kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:.85rem;margin-block-end:1.4rem}}
  .kpi{{background:var(--surf);border:1px solid var(--border);border-radius:10px;padding:.9rem 1rem}}
  .kpi .k-label{{font-size:.76rem;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
  .kpi .k-val{{font-size:1.45rem;font-weight:700;margin:.2rem 0;font-variant-numeric:tabular-nums}}
  .kpi .k-sub{{font-size:.78rem;color:var(--muted)}}
  .panel{{background:var(--surf);border:1px solid var(--border);border-radius:10px;padding:1rem 1.15rem;margin-block-end:1.25rem}}
  .cast-svg{{display:block;inline-size:100%;max-inline-size:780px;block-size:auto}}
  .svg-axis{{stroke:var(--border);stroke-width:1}}
  .svg-label{{fill:var(--text);font-size:12px}}
  .svg-hint{{fill:var(--muted);font-size:11px}}
  .svg-val{{fill:var(--muted);font-size:11px;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}}
  .bar-a{{fill:var(--bara)}}.bar-b{{fill:var(--barb)}}
  .legend{{display:flex;gap:1.2rem;font-size:.8rem;color:var(--muted);margin-top:.5rem}}
  .legend i{{display:inline-block;inline-size:12px;block-size:8px;border-radius:2px;margin-inline-end:.35rem;vertical-align:middle}}
  .table-wrapper{{overflow:auto;max-inline-size:100%;max-block-size:min(540px,76vh);border:1px solid var(--border);border-radius:10px;background:var(--surf)}}
  table{{border-collapse:separate;border-spacing:0;inline-size:100%;font-size:.82rem}}
  caption{{text-align:start;padding:.75rem .9rem .35rem;font-weight:600;font-size:.9rem}}
  thead{{position:sticky;inset-block-start:0;z-index:2}}
  thead th{{background:var(--surf2);text-align:start;padding:.55rem .65rem;border-block-end:1px solid var(--border);white-space:nowrap}}
  tbody th{{position:sticky;inset-inline-start:0;z-index:1;background:var(--surf);text-align:start;padding:.55rem .65rem;border-block-end:1px solid var(--border);min-inline-size:190px}}
  tbody td{{padding:.55rem .65rem;border-block-end:1px solid var(--border);white-space:nowrap}}
  .row-title{{font-weight:600}}.row-sub{{font-size:.74rem;color:var(--muted);font-weight:400}}
  .num{{font-variant-numeric:tabular-nums}}.mono{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.75rem}}.muted{{color:var(--muted)}}.small{{font-size:.8rem;font-weight:400}}
  .badge{{display:inline-block;padding:.1rem .4rem;border-radius:5px;font-weight:600;font-size:.76rem;border:1px solid currentColor;font-variant-numeric:tabular-nums}}
  .b-ok{{color:var(--ok);background:color-mix(in oklab,var(--ok) 12%,transparent)}}
  .b-mild{{color:var(--mild);background:color-mix(in oklab,var(--mild) 12%,transparent)}}
  .b-warn{{color:var(--warn);background:color-mix(in oklab,var(--warn) 14%,transparent)}}
  .b-crit{{color:var(--crit);background:color-mix(in oklab,var(--crit) 14%,transparent)}}
  .stock-sec{{margin:1.75rem 0}}
  .pair-grid{{display:flex;flex-direction:column;gap:1rem}}
  .pair-card{{margin:0;background:var(--surf);border:1px solid var(--border);border-radius:10px;overflow:hidden}}
  .pair-card.is-best{{border-inline-start:4px solid var(--ok)}}
  .pair-card.is-worst{{border-inline-start:4px solid var(--crit)}}
  .pair-card.is-diag{{border-inline-start:4px solid var(--warn)}}
  .pair-card figcaption{{padding:.7rem .9rem;border-block-end:1px solid var(--border)}}
  .pair-head{{display:flex;flex-wrap:wrap;justify-content:space-between;gap:.4rem;align-items:center}}
  .pair-meta{{font-size:.77rem;color:var(--muted);margin-top:.2rem}}
  .pair-meta a{{color:inherit}}
  .pair-card img{{display:block;inline-size:100%;block-size:auto}}
  ul.gap-list{{columns:repeat(auto-fit,minmax(240px,1fr));font-size:.84rem;color:var(--muted);margin:.25rem 0 0;padding-inline-start:1.2rem}}
</style>
</head>
<body>
<header>
  <h1>BromideLab — Film Simulation Accuracy Report (Suite 4)</h1>
  <p class="lead">
    Real-world digital captures run through BromideLab's <code>film_sim</code> engine vs genuine analog film scans. Ranked by 10-bin luminance-stratified <strong>paired</strong> Lab CIE ΔE2000 (<code>paired_zone_de</code>) with bounded linear EV alignment (<code>[-2.5, +2.5]</code> EV), chroma-only ΔE, and legacy 11-quantile ΔE2000. Caveat/quarantined pairs are excluded from headline averages.
  </p>
  <div class="meta-bar">
    <span><strong>Manifest:</strong> {html.escape(report["manifest"])}</span>
    <span><strong>Preset version:</strong> <code>{html.escape(report["preset_version"])}</code></span>
    <span><strong>Stocks hash:</strong> <code>{html.escape(report["stocks_hash"])}</code></span>
    <span><strong>Stocks covered:</strong> {s_tot["stocks_covered"]} / {s_tot["stocks_total"]}</span>
    <span><strong>Clean pairs:</strong> {s_tot["pairs_evaluated"]} · <strong>Diagnostic:</strong> {s_tot["diagnostic_pairs"]} · <strong>Skipped:</strong> {s_tot["pairs_skipped"]}</span>
    <span><strong>Runtime:</strong> {report["elapsed_s"]}s</span>
  </div>
</header>
<main>
  <section class="kpi-grid" aria-label="Summary KPIs">
    <div class="kpi"><div class="k-label">Mean Paired ΔE00</div><div class="k-val">{s_tot["mean_paired_zone_de"]:.2f}</div><div class="k-sub">10-bin coupled Lab median (lower better)</div></div>
    <div class="kpi"><div class="k-label">Mean EV-Aligned ΔE00</div><div class="k-val">{s_tot["mean_ev_aligned_de"]:.2f}</div><div class="k-sub">Bounded linear EV in [−2.5, +2.5]</div></div>
    <div class="kpi"><div class="k-label">Mean Raw Digital→Film</div><div class="k-val">{s_tot["mean_dig_paired_zone_de"]:.2f}</div><div class="k-sub">Baseline before applying any stock</div></div>
    <div class="kpi"><div class="k-label">Net Improvement</div><div class="k-val">{s_tot["mean_improvement"]:+.2f}</div><div class="k-sub">{s_tot["stocks_improved"]} improved · {s_tot["stocks_regressed"]} regressed</div></div>
  </section>

  <div tabindex="0" role="region" aria-labelledby="fs-caption" class="table-wrapper">
    <table class="fs-tbl">
      <caption id="fs-caption">Per-stock deviation summary (clean non-flagged pairs; signed deltas = Sim − Real Film Scan)</caption>
      <thead><tr><th scope="col">Stock</th><th scope="col">Sim Paired ΔE00</th><th scope="col">RawDig Paired</th><th scope="col">vs Digital</th><th scope="col">EV-aligned</th><th scope="col">Chroma ΔE</th><th scope="col">Legacy Q11</th><th scope="col">ΔL*, Δa*, Δb*</th><th scope="col">Best / Worst</th></tr></thead>
      <tbody>{"".join(tbl_rows)}</tbody>
    </table>
  </div>

  {bucket_html}
  {dr_html}

  <h2>Mean Color Cast Bias (Sim − Real Film Scan)</h2>
  <div class="panel">
    {cast_svg}
    <div class="legend"><span><i style="background:var(--bara)"></i>Δa* (green ↔ magenta/red)</span><span><i style="background:var(--barb)"></i>Δb* (blue ↔ yellow/warm)</span></div>
  </div>

  <h2>Per-Stock Closest &amp; Worst Clean Examples</h2>
  {"".join(stock_sections)}

  {diag_html}

  <h2>Coverage Gaps ({len(gaps)} stocks with 0 clean pairs)</h2>
  <div class="panel">
    <p class="lead" style="margin-bottom:.5rem">Add verified same-scene digital-vs-film URLs to <code>tools/bench/film_ref_manifest.json</code> (never commit copyrighted images).</p>
    <ul class="gap-list">{gap_items}</ul>
  </div>
</main>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Suite 4 digital-vs-film stock accuracy benchmark.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--stocks-dir", type=Path, default=None, help="Override film stock JSON directory.")
    ap.add_argument("--stock", action="append", default=[], help="Restrict to specific stock_id(s).")
    ap.add_argument("--verify-only", action="store_true", help="Verify local cache without downloading.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / ".bench" / "film_sim_accuracy.json")
    ap.add_argument("--html", type=Path, default=REPO_ROOT / ".bench" / "film_sim_report.html")
    ap.add_argument("--baseline-json", type=Path, default=None, help="Optional baseline JSON report for stdout delta comparison.")
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    if args.stocks_dir is not None:
        sdir = args.stocks_dir.resolve()
        os.environ["BROMIDELAB_STOCKS_DIR"] = str(sdir)
        if hasattr(models, "reload_stock_specs"):
            models.reload_stock_specs(sdir)

    preset_version = _load_preset_version(args.stocks_dir)
    stocks_hash = _get_stocks_hash(args.stocks_dir)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    main_pairs = manifest.get("pairs", [])
    quarantined_pairs = manifest.get("quarantined_pairs", [])
    all_work: list[tuple[dict[str, Any], bool]] = [(p, False) for p in main_pairs] + [
        (p, True) for p in quarantined_pairs
    ]
    if args.stock:
        wanted = set(args.stock)
        all_work = [(p, q) for p, q in all_work if p["stock_id"] in wanted]

    if args.verify_only:
        ok = 0
        for p, _ in all_work:
            dp = fetch_asset(p["pair_id"], "digital", p["digital_url"], expected_sha256=p.get("digital_sha256"), verify_only=True)
            fp = fetch_asset(p["pair_id"], "film", p["film_url"], expected_sha256=p.get("film_sha256"), verify_only=True)
            if dp and fp:
                ok += 1
        print(f"Verified {ok}/{len(all_work)} cached pairs.")
        return 0 if ok == len(all_work) else 1

    t0 = time.perf_counter()
    backend = WgpuRenderBackend(slot_count=2)
    use_gpu = backend is not None and backend.is_available()
    denoiser = make_denoiser("oidn_subgrid")
    codec = PillowCodec()

    # Pre-decode & analyze each unique (digital_path, digital_crop) ONCE per run
    decode_cache: dict[tuple[str, tuple[float, ...] | None], tuple[Path, Any, Any, np.ndarray]] = {}
    by_stock: dict[str, list[dict[str, Any]]] = {}
    diagnostic_pairs: list[dict[str, Any]] = []
    skipped = 0

    with tempfile.TemporaryDirectory(prefix="bromidelab_suite4_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for p, is_quarantined in all_work:
            pid, sid = p["pair_id"], p["stock_id"]
            if sid not in models.STOCK_SPECS:
                print(f"[SKIP] unknown stock_id {sid} ({pid})")
                skipped += 1
                continue
            try:
                dig_path = fetch_asset(pid, "digital", p["digital_url"], expected_sha256=p.get("digital_sha256"), referer=p.get("source_page"))
                film_path = fetch_asset(pid, "film", p["film_url"], expected_sha256=p.get("film_sha256"), referer=p.get("source_page"))
                if not dig_path or not film_path:
                    skipped += 1
                    continue
                dig_crop = p.get("digital_crop")
                film_crop = p.get("film_crop")
                crop_key = tuple(round(float(x), 4) for x in dig_crop) if dig_crop else None
                cache_key = (str(dig_path.resolve()), crop_key)

                if cache_key not in decode_cache:
                    dig_render_path = materialize_cropped_digital(dig_path, pid, dig_crop)
                    dec = decode_image(
                        str(dig_render_path),
                        half_size=False,
                        fast_demosaic=True,
                        use_gpu_demosaic=use_gpu,
                        wgpu_backend=backend,
                    )
                    an = analyze_full_frame(
                        dec.linear_rec2020,
                        exif_summary=dec.exif_summary,
                        orig_w=dec.native_width,
                        orig_h=dec.native_height,
                    )
                    dig_rgb = load_rgb_u8(
                        dig_path,
                        max_edge=1280,
                        crop=dig_crop,
                        decoded_rec2020=dec.linear_rec2020 if dig_path.suffix.lower() in RAW_EXTENSIONS else None,
                    )
                    decode_cache[cache_key] = (dig_render_path, dec, an, dig_rgb)
                else:
                    dig_render_path, dec, an, dig_rgb = decode_cache[cache_key]

                film_rgb = load_rgb_u8(film_path, max_edge=1280, crop=film_crop)
                sim_rgb = render_digital_with_stock(
                    dig_render_path,
                    sid,
                    dec=dec,
                    an=an,
                    backend=backend,
                    denoiser=denoiser,
                    codec=codec,
                    tmp_dir=tmp_dir,
                    max_edge=1280,
                )
                m_dig = compute_film_metrics(dig_rgb, film_rgb)
                m_sim = compute_film_metrics(sim_rgb, film_rgb)
                tags = _caveat_tags(p, is_quarantined=is_quarantined)
                entry = {
                    "pair_id": pid,
                    "stock_id": sid,
                    "scene": p.get("scene", pid),
                    "scene_bucket": list(p.get("scene_bucket", [])),
                    "source_page": p.get("source_page", ""),
                    "credit": p.get("credit", ""),
                    "license_note": p.get("license_note", "reference-only URL"),
                    "digital_sha256": _sha256_file(dig_path),
                    "film_sha256": _sha256_file(film_path),
                    "caveat_tags": tags,
                    "digital": m_dig,
                    "sim": m_sim,
                    "improvement": round(m_dig["paired_zone_de"] - m_sim["paired_zone_de"], 3),
                    "triptych_b64": make_triptych_b64(dig_rgb, sim_rgb, film_rgb),
                }
                tag_s = f" [{','.join(tags)}]" if tags else ""
                print(
                    f"[{sid:22s}] {pid:28s} pΔE={m_sim['paired_zone_de']:5.2f} "
                    f"evΔE={m_sim['ev_aligned_de']:5.2f} ({m_sim['ev_shift_stops']:+.2f}EV) "
                    f"dig={m_dig['paired_zone_de']:5.2f} Δ={entry['improvement']:+5.2f}{tag_s}"
                )
                if tags:
                    diagnostic_pairs.append(entry)
                else:
                    by_stock.setdefault(sid, []).append(entry)
            except Exception as exc:
                print(f"[SKIP] {pid}: {exc}")
                skipped += 1

    stock_rows = []
    bucket_agg: dict[str, list[dict[str, Any]]] = {}
    for sid, items in sorted(by_stock.items(), key=lambda kv: float(np.mean([x["sim"]["paired_zone_de"] for x in kv[1]]))):
        spec = get_stock_spec(sid)
        best = min(items, key=lambda x: x["sim"]["paired_zone_de"])
        worst = max(items, key=lambda x: x["sim"]["paired_zone_de"])
        for x in items:
            for b in x.get("scene_bucket", []):
                bucket_agg.setdefault(b, []).append(x)
        stock_rows.append({
            "stock_id": sid,
            "display_name": spec.display_name,
            "family": spec.family,
            "pair_count": len(items),
            "mean_paired_zone_de": round(float(np.mean([x["sim"]["paired_zone_de"] for x in items])), 3),
            "mean_dig_paired_zone_de": round(float(np.mean([x["digital"]["paired_zone_de"] for x in items])), 3),
            "mean_sim_de": round(float(np.mean([x["sim"]["color_dist_de"] for x in items])), 3),
            "mean_dig_de": round(float(np.mean([x["digital"]["color_dist_de"] for x in items])), 3),
            "mean_improvement": round(float(np.mean([x["improvement"] for x in items])), 3),
            "mean_ev_aligned_de": round(float(np.mean([x["sim"]["ev_aligned_de"] for x in items])), 3),
            "mean_chroma_de": round(float(np.mean([x["sim"]["chroma_de"] for x in items])), 3),
            "mean_dL": round(float(np.mean([x["sim"]["dL"] for x in items])), 2),
            "mean_da": round(float(np.mean([x["sim"]["da"] for x in items])), 2),
            "mean_db": round(float(np.mean([x["sim"]["db"] for x in items])), 2),
            "mean_dC": round(float(np.mean([x["sim"]["dC"] for x in items])), 2),
            "mean_d_contrast": round(float(np.mean([x["sim"]["d_contrast"] for x in items])), 2),
            "best": best,
            "worst": worst,
            "pairs": [{k: v for k, v in x.items() if k != "triptych_b64"} for x in items],
        })

    scene_buckets = [
        {
            "bucket": b,
            "pair_count": len(xs),
            "mean_paired_zone_de": round(float(np.mean([x["sim"]["paired_zone_de"] for x in xs])), 3),
            "mean_ev_aligned_de": round(float(np.mean([x["sim"]["ev_aligned_de"] for x in xs])), 3),
            "mean_chroma_de": round(float(np.mean([x["sim"]["chroma_de"] for x in xs])), 3),
            "mean_dig_paired_zone_de": round(float(np.mean([x["digital"]["paired_zone_de"] for x in xs])), 3),
            "mean_improvement": round(float(np.mean([x["improvement"] for x in xs])), 3),
        }
        for b, xs in sorted(bucket_agg.items(), key=lambda kv: -len(kv[1]))
    ]

    all_non_neutral = [k for k in models.STOCK_SPECS if k != "neutral"]
    wedge_ids = [s["stock_id"] for s in stock_rows] or (args.stock if args.stock else all_non_neutral)
    dr_wedge = evaluate_film_base_dr_wedge(wedge_ids)

    gaps = [
        {"stock_id": sid, "display_name": models.STOCK_SPECS[sid].display_name, "family": models.STOCK_SPECS[sid].family}
        for sid in all_non_neutral
        if sid not in by_stock
    ]
    total_pairs = sum(s["pair_count"] for s in stock_rows)
    summary = {
        "stocks_total": len(all_non_neutral),
        "stocks_covered": len(stock_rows),
        "pairs_evaluated": total_pairs,
        "diagnostic_pairs": len(diagnostic_pairs),
        "pairs_skipped": skipped,
        "mean_paired_zone_de": round(float(np.mean([s["mean_paired_zone_de"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "mean_dig_paired_zone_de": round(float(np.mean([s["mean_dig_paired_zone_de"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "mean_ev_aligned_de": round(float(np.mean([s["mean_ev_aligned_de"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "mean_chroma_de": round(float(np.mean([s["mean_chroma_de"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "mean_sim_de": round(float(np.mean([s["mean_sim_de"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "mean_dig_de": round(float(np.mean([s["mean_dig_de"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "mean_improvement": round(float(np.mean([s["mean_improvement"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "stocks_improved": sum(1 for s in stock_rows if s["mean_improvement"] > 0.5),
        "stocks_regressed": sum(1 for s in stock_rows if s["mean_improvement"] < -0.5),
        "dr_wedge_passed": sum(1 for r in dr_wedge if r["passed"]),
        "dr_wedge_total": len(dr_wedge),
    }

    full_report = {
        "manifest": str(args.manifest.name),
        "preset_version": preset_version,
        "stocks_hash": stocks_hash,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "stocks": stock_rows,
        "scene_buckets": scene_buckets,
        "film_base_dr_wedge": dr_wedge,
        "diagnostic_pairs": diagnostic_pairs,
        "coverage_gaps": gaps,
    }
    build_html_report(full_report, args.html)
    json_report = {
        **full_report,
        "stocks": [
            {
                **s,
                "best": {k: v for k, v in s["best"].items() if k != "triptych_b64"},
                "worst": {k: v for k, v in s["worst"].items() if k != "triptych_b64"},
            }
            for s in stock_rows
        ],
        "diagnostic_pairs": [{k: v for k, v in x.items() if k != "triptych_b64"} for x in diagnostic_pairs],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(json_report, indent=2), encoding="utf-8")
    print(
        f"\nSummary: preset_version={preset_version} stocks_hash={stocks_hash} "
        f"mean_paired_zone_de={summary['mean_paired_zone_de']:.3f} "
        f"mean_ev_aligned_de={summary['mean_ev_aligned_de']:.3f} "
        f"mean_dig_paired_zone_de={summary['mean_dig_paired_zone_de']:.3f} "
        f"dr_wedge_passed={summary['dr_wedge_passed']}/{summary['dr_wedge_total']}"
    )
    if args.baseline_json is not None and args.baseline_json.is_file():
        try:
            base_rep = json.loads(args.baseline_json.read_text(encoding="utf-8"))
            bs = base_rep.get("summary", {})
            print(
                f"vs baseline ({args.baseline_json.name}): "
                f"paired={summary['mean_paired_zone_de'] - float(bs.get('mean_paired_zone_de', 0.0)):+.3f} "
                f"ev_aligned={summary['mean_ev_aligned_de'] - float(bs.get('mean_ev_aligned_de', 0.0)):+.3f} "
                f"dig={summary['mean_dig_paired_zone_de'] - float(bs.get('mean_dig_paired_zone_de', 0.0)):+.3f}"
            )
        except Exception as exc:
            print(f"[WARN] Failed reading --baseline-json {args.baseline_json}: {exc}")
    print(
        f"Saved {args.out} and {args.html} ({args.html.stat().st_size / 1024:.1f} KB) "
        f"in {full_report['elapsed_s']}s [preset={preset_version}, hash={stocks_hash}]"
    )
    if args.open:
        _open_html(args.html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
