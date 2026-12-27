#!/usr/bin/env python3
"""Suite 4 (manual): Digital-vs-Film Stock Accuracy Benchmark.

Downloads ONLY reference-listed digital + real film scan pairs from
`tools/bench/film_ref_manifest.json` into gitignored `.bench/corpus/film_ref/`
(never commits copyrighted binaries), runs every digital image through
BromideLab's real GPU render engine with the stock's `film_sim` defaults,
measures distribution + tone-zone + spatial CIE Delta E 2000 vs the real film
scan AND vs the unmodified digital baseline, and emits an offline HTML report
showing both the CLOSEST recreation and WORST performing pair per stock.

Usage:
  uv run python tools/bench/suite_film_sim.py --open
  uv run python tools/bench/suite_film_sim.py --stock kodak_portra_400 --open
  uv run python tools/bench/suite_film_sim.py --verify-only
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import sys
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

from bromidelab.adapters.codec import PillowCodec
from bromidelab.adapters.decoder import decode_image
from bromidelab.adapters.denoiser import make_denoiser
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.contracts import ComputeProfile, JobSpec, make_source_fp
from bromidelab.models import STOCK_SPECS, EditParams, get_stock_spec
from bromidelab.pipeline.runner import analyze_full_frame, render_job
from suite_color_deviation import delta_e_2000, srgb_u8_to_lab

DEFAULT_MANIFEST = BENCH_DIR / "film_ref_manifest.json"
CACHE_ROOT = REPO_ROOT / ".bench" / "corpus" / "film_ref"
QUANTILES = np.array([2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 98], dtype=np.float32)
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ext_from_url_or_bytes(url: str, data: bytes) -> str:
    clean = url.split("?", 1)[0].lower()
    for ext in (".cr3", ".cr2", ".arw", ".nef", ".dng", ".raf", ".orf", ".rw2", ".webp", ".png", ".tif", ".tiff", ".jpeg", ".jpg"):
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


def load_rgb_u8(path: Path, *, max_edge: int = 1280, crop: list[float] | None = None) -> np.ndarray:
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


def compute_film_metrics(test_rgb: np.ndarray, film_rgb: np.ndarray) -> dict[str, Any]:
    """Compare test_rgb (digital or BromideLab sim) against real film_rgb.

    Primary metric (`color_dist_de`) is alignment-invariant CIE Delta E 2000
    across 11 matched tone quantiles per zone so slight focal/parallax differences
    between real dual-camera shots do not corrupt rankings.
    """
    t_c, f_c, aspect_diff = center_crop_match_aspect(test_rgb, film_rgb)
    # Match working grid for distribution quantiles (~256 px long edge)
    th, tw = t_c.shape[:2]
    sc = min(1.0, 256.0 / max(tw, th))
    gw, gh = max(24, int(round(tw * sc))), max(24, int(round(th * sc)))
    t_lab = srgb_u8_to_lab(cv2.resize(t_c, (gw, gh), interpolation=cv2.INTER_AREA))
    f_lab = srgb_u8_to_lab(cv2.resize(f_c, (gw, gh), interpolation=cv2.INTER_AREA))

    # 1. Global 11-point quantile Delta E 2000 (channel-matched Lab curve + cast)
    tq = np.stack([np.percentile(t_lab[..., ch], QUANTILES) for ch in range(3)], axis=-1).astype(np.float32)
    fq = np.stack([np.percentile(f_lab[..., ch], QUANTILES) for ch in range(3)], axis=-1).astype(np.float32)
    de_q = delta_e_2000(fq, tq)
    color_dist_de = float(de_q.mean())

    # 2. EV/exposure-normalized quantile Delta E 2000 (shifts L* median only)
    l_shift = float(np.median(f_lab[..., 0]) - np.median(t_lab[..., 0]))
    t_lab_ev = t_lab.copy()
    t_lab_ev[..., 0] = np.clip(t_lab_ev[..., 0] + l_shift, 0.0, 100.0)
    tq_ev = np.stack([np.percentile(t_lab_ev[..., ch], QUANTILES) for ch in range(3)], axis=-1).astype(np.float32)
    ev_aligned_de = float(delta_e_2000(fq, tq_ev).mean())

    # 3. Tone-zone signed deltas (test - film) using luminance tertiles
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

    # Global contrast delta (p90 - p10 L*)
    t_con = float(np.percentile(t_lab[..., 0], 90) - np.percentile(t_lab[..., 0], 10))
    f_con = float(np.percentile(f_lab[..., 0], 90) - np.percentile(f_lab[..., 0], 10))
    d_contrast = t_con - f_con

    # Global mean signed deltas
    dL = float(t_lab[..., 0].mean() - f_lab[..., 0].mean())
    da = float(t_lab[..., 1].mean() - f_lab[..., 1].mean())
    db = float(t_lab[..., 2].mean() - f_lab[..., 2].mean())
    dC = float(np.hypot(t_lab[..., 1], t_lab[..., 2]).mean() - np.hypot(f_lab[..., 1], f_lab[..., 2]).mean())

    # 4. Spatial grid Delta E 2000 (informational; flagged if dual-camera parallax/aspect mismatch)
    sb = min(1.0, 64.0 / max(tw, th))
    sw, sh = max(12, int(round(tw * sb))), max(12, int(round(th * sb)))
    de_sp = delta_e_2000(
        srgb_u8_to_lab(cv2.resize(f_c, (sw, sh), interpolation=cv2.INTER_AREA)),
        srgb_u8_to_lab(cv2.resize(t_c, (sw, sh), interpolation=cv2.INTER_AREA)),
    )

    return {
        "color_dist_de": round(color_dist_de, 3),
        "ev_aligned_de": round(ev_aligned_de, 3),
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
    backend: WgpuRenderBackend | None,
    denoiser: Any,
    codec: PillowCodec,
    max_edge: int = 1280,
) -> np.ndarray:
    spec = get_stock_spec(stock_id)
    use_gpu = backend is not None and backend.is_available()
    compute = ComputeProfile(
        device="auto" if use_gpu else "cpu",
        render_backend="wgpu" if use_gpu else "cpu",
        max_threads=0,
    )
    dec = decode_image(
        str(dig_path),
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
        artifact_path=f"/tmp/bromidelab_fs_{stock_id}.jpg",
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


def build_html_report(report: dict[str, Any], out_html: Path) -> None:
    stocks = report["stocks"]
    gaps = report["coverage_gaps"]
    s_tot = report["summary"]

    # Diverging SVG showing mean Δa* and Δb* per stock
    row_h = 34
    svg_h = max(120, 44 + len(stocks) * row_h)
    cx = 420.0
    scale = 10.0  # px per Lab unit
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
              <th scope="row"><div class="row-title">{html.escape(st["display_name"])}</div><div class="row-sub">{html.escape(st["stock_id"])} · {st["pair_count"]} pair(s)</div></th>
              <td>{_badge(st["mean_sim_de"])}</td>
              <td>{_badge(st["mean_dig_de"])}</td>
              <td>{_delta_badge(st["mean_improvement"])}</td>
              <td class="num">{st["mean_ev_aligned_de"]:.2f}</td>
              <td class="num mono">{st["mean_dL"]:+.1f}, {st["mean_da"]:+.1f}, {st["mean_db"]:+.1f}</td>
              <td class="num mono">{st["mean_d_contrast"]:+.1f} / {st["mean_dC"]:+.1f}</td>
              <td class="num">{st["best"]["sim"]["color_dist_de"]:.2f} / {st["worst"]["sim"]["color_dist_de"]:.2f}</td>
            </tr>"""
        )

        # Two examples per stock: Closest recreation & Worst performing pair
        cards = []
        examples = [("Closest Recreation", st["best"], "is-best")]
        if st["worst"]["pair_id"] != st["best"]["pair_id"]:
            examples.append(("Worst Performing Pair", st["worst"], "is-worst"))
        else:
            examples[0] = ("Only Verified Pair (Closest = Worst)", st["best"], "is-single")

        for title, pr, cls in examples:
            sm = pr["sim"]
            dm = pr["digital"]
            imp = dm["color_dist_de"] - sm["color_dist_de"]
            z = sm["zones"]
            aspect_note = " · ⚠ aspect differs >10%" if sm["aspect_diff"] > 0.10 else ""
            src_link = f'<a href="{html.escape(pr["source_page"])}" target="_blank" rel="noopener noreferrer">{html.escape(pr["credit"])}</a>' if pr.get("source_page") else html.escape(pr.get("credit", ""))
            cards.append(
                f"""<figure class="pair-card {cls}">
                  <figcaption>
                    <div class="pair-head">
                      <strong>{html.escape(title)} — {html.escape(pr["scene"])}</strong>
                      <span>{_badge(sm["color_dist_de"])} {_delta_badge(imp)}</span>
                    </div>
                    <div class="pair-meta">
                      Sim→Film <strong>{sm["color_dist_de"]:.2f}</strong> · Digital→Film {dm["color_dist_de"]:.2f} · EV-aligned {sm["ev_aligned_de"]:.2f} (L* shift {sm["luma_shift_applied"]:+.1f}) · Spatial {sm["spatial_de_mean"]:.2f} · Contrast {sm["d_contrast"]:+.1f} · Chroma {sm["dC"]:+.1f}{aspect_note}
                    </div>
                    <div class="pair-meta mono">
                      Zones (sim−film): Sh({z["sh"]["dL"]:+.1f}, {z["sh"]["da"]:+.1f}, {z["sh"]["db"]:+.1f}) · Mid({z["mid"]["dL"]:+.1f}, {z["mid"]["da"]:+.1f}, {z["mid"]["db"]:+.1f}) · Hi({z["hi"]["dL"]:+.1f}, {z["hi"]["da"]:+.1f}, {z["hi"]["db"]:+.1f}) · {src_link}
                    </div>
                  </figcaption>
                  <img src="{pr["triptych_b64"]}" alt="{html.escape(st['display_name'])} {html.escape(title)}: Digital Input, BromideLab Sim, Real Film Scan" loading="lazy">
                </figure>"""
            )
        stock_sections.append(
            f"""<section class="stock-sec" id="stock-{html.escape(st['stock_id'])}">
              <h3>{html.escape(st["display_name"])} <span class="muted small">({st["pair_count"]} verified pair{"s" if st["pair_count"] != 1 else ""} · mean ΔE00 {st["mean_sim_de"]:.2f} vs raw digital {st["mean_dig_de"]:.2f})</span></h3>
              <div class="pair-grid">{"".join(cards)}</div>
            </section>"""
        )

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
    @supports (color: light-dark(white, black)) {{
      --bg:light-dark(var(--bg-light),var(--bg-dark));--surf:light-dark(var(--surf-light),var(--surf-dark));
      --surf2:light-dark(var(--surf2-light),var(--surf2-dark));--text:light-dark(var(--text-light),var(--text-dark));
      --muted:light-dark(var(--muted-light),var(--muted-dark));--border:light-dark(var(--border-light),var(--border-dark));
      --ok:light-dark(var(--ok-light),var(--ok-dark));--mild:light-dark(var(--mild-light),var(--mild-dark));
      --warn:light-dark(var(--warn-light),var(--warn-dark));--crit:light-dark(var(--crit-light),var(--crit-dark));
      --bara:light-dark(var(--bara-light),var(--bara-dark));--barb:light-dark(var(--barb-light),var(--barb-dark));
    }}
    color-scheme:light dark;scrollbar-color:var(--muted) var(--surf2);
  }}
  @supports not (scrollbar-color: auto) {{
    html,.table-wrapper{{scrollbar-width:auto}}
    ::-webkit-scrollbar{{width:10px;height:10px}}
    ::-webkit-scrollbar-thumb{{background:var(--muted);border-radius:5px}}
    ::-webkit-scrollbar-track{{background:var(--surf2)}}
  }}
  *{{box-sizing:border-box}}
  body{{margin:0;padding:1.5rem clamp(1rem,3vw,2.25rem) 3rem;font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text);line-height:1.5}}
  header,main{{max-inline-size:1320px;margin-inline:auto}}
  h1{{font-size:clamp(1.35rem,2.6vw,1.9rem);margin:0 0 .35rem}}
  h2{{font-size:1.15rem;margin:2rem 0 .75rem}}
  h3{{font-size:1rem;margin:0 0 .65rem}}
  p.lead{{margin:0 0 1.2rem;color:var(--muted);max-inline-size:78ch;font-size:.94rem}}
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
  .table-wrapper{{overflow:auto;max-inline-size:100%;max-block-size:min(540px,76vh);container-type:inline-size;border:1px solid var(--border);border-radius:10px;background:var(--surf)}}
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
  .pair-card figcaption{{padding:.7rem .9rem;border-block-end:1px solid var(--border)}}
  .pair-head{{display:flex;flex-wrap:wrap;justify-content:space-between;gap:.4rem;align-items:center}}
  .pair-meta{{font-size:.77rem;color:var(--muted);margin-top:.2rem}}
  .pair-meta a{{color:inherit}}
  .pair-card img{{display:block;inline-size:100%;block-size:auto}}
  ul.gap-list{{columns:repeat(auto-fit,minmax(240px,1fr));font-size:.84rem;color:var(--muted);margin:.25rem 0 0;padding-inline-start:1.2rem}}
  @container (width < 680px) {{
    table,thead,tbody,tr,th,td{{display:block}}thead{{display:none}}
    tr{{margin:.7rem;border:1px solid var(--border);border-radius:8px;overflow:hidden}}
    tbody th{{position:sticky;inset-block-start:0;background:var(--surf2);z-index:2}}
    tbody td{{white-space:normal}}
    table.fs-tbl{{--l2:"Sim→Film";--l3:"RawDig→Film";--l4:"vs Digital";--l5:"EV-aligned";--l6:"ΔL,a,b";--l7:"ΔCon/ΔChr";--l8:"Best/Worst"}}
    table.fs-tbl td:nth-child(2)::before{{content:var(--l2) ": ";font-weight:600}}
    table.fs-tbl td:nth-child(3)::before{{content:var(--l3) ": ";font-weight:600}}
    table.fs-tbl td:nth-child(4)::before{{content:var(--l4) ": ";font-weight:600}}
    table.fs-tbl td:nth-child(5)::before{{content:var(--l5) ": ";font-weight:600}}
    table.fs-tbl td:nth-child(6)::before{{content:var(--l6) ": ";font-weight:600}}
    table.fs-tbl td:nth-child(7)::before{{content:var(--l7) ": ";font-weight:600}}
    table.fs-tbl td:nth-child(8)::before{{content:var(--l8) ": ";font-weight:600}}
  }}
  @media (forced-colors: active) {{
    .badge,.kpi,.panel,.pair-card,.table-wrapper{{border:1px solid CanvasText}}
  }}
</style>
</head>
<body>
<header>
  <h1>BromideLab — Film Simulation Accuracy Baseline (Suite 4)</h1>
  <p class="lead">
    Real-world digital captures run through BromideLab's unmodified <code>film_sim</code> engine vs genuine analog film scans of the same scene. Ranked by alignment-invariant 11-quantile CIE ΔE2000 (<code>Sim→Film</code>) alongside the unmodified <code>Digital→Film</code> baseline to show whether each stock moves closer to real film before tuning.
  </p>
  <div class="meta-bar">
    <span><strong>Manifest:</strong> {html.escape(report["manifest"])}</span>
    <span><strong>Stocks covered:</strong> {s_tot["stocks_covered"]} / {s_tot["stocks_total"]}</span>
    <span><strong>Pairs evaluated:</strong> {s_tot["pairs_evaluated"]} (skipped {s_tot["pairs_skipped"]})</span>
    <span><strong>Runtime:</strong> {report["elapsed_s"]}s</span>
  </div>
</header>
<main>
  <section class="kpi-grid" aria-label="Summary KPIs">
    <div class="kpi"><div class="k-label">Stocks Covered</div><div class="k-val">{s_tot["stocks_covered"]} / {s_tot["stocks_total"]}</div><div class="k-sub">{s_tot["pairs_evaluated"]} verified same-scene pairs</div></div>
    <div class="kpi"><div class="k-label">Mean Sim→Film ΔE00</div><div class="k-val">{s_tot["mean_sim_de"]:.2f}</div><div class="k-sub">Quantile CIE ΔE2000 (lower is better)</div></div>
    <div class="kpi"><div class="k-label">Mean Raw Digital→Film</div><div class="k-val">{s_tot["mean_dig_de"]:.2f}</div><div class="k-sub">Baseline before applying any stock</div></div>
    <div class="kpi"><div class="k-label">Net Improvement</div><div class="k-val">{s_tot["mean_improvement"]:+.2f}</div><div class="k-sub">{s_tot["stocks_improved"]} improved · {s_tot["stocks_regressed"]} regressed</div></div>
  </section>

  <div tabindex="0" role="region" aria-labelledby="fs-caption" class="table-wrapper">
    <table class="fs-tbl">
      <caption id="fs-caption">Per-stock deviation summary (signed deltas = BromideLab Sim − Real Film Scan)</caption>
      <thead><tr><th scope="col">Stock</th><th scope="col">Sim→Film</th><th scope="col">RawDig→Film</th><th scope="col">vs Digital</th><th scope="col">EV-aligned</th><th scope="col">ΔL*, Δa*, Δb*</th><th scope="col">ΔCon / ΔChr</th><th scope="col">Best / Worst</th></tr></thead>
      <tbody>{"".join(tbl_rows)}</tbody>
    </table>
  </div>

  <h2>Mean Color Cast Bias (Sim − Real Film Scan)</h2>
  <div class="panel">
    {cast_svg}
    <div class="legend"><span><i style="background:var(--bara)"></i>Δa* (green ↔ magenta/red)</span><span><i style="background:var(--barb)"></i>Δb* (blue ↔ yellow/warm)</span></div>
  </div>

  <h2>Per-Stock Closest &amp; Worst Examples</h2>
  {"".join(stock_sections)}

  <h2>Coverage Gaps ({len(gaps)} stocks with 0 verified pairs)</h2>
  <div class="panel">
    <p class="lead" style="margin-bottom:.5rem">No verified, freely fetchable same-scene digital-vs-film pair added yet. Add entries to <code>tools/bench/film_ref_manifest.json</code> (URLs only, never commit copyrighted images).</p>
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
    ap.add_argument("--stock", action="append", default=[], help="Restrict to specific stock_id(s).")
    ap.add_argument("--verify-only", action="store_true", help="Verify local cache without downloading.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / ".bench" / "film_sim_accuracy.json")
    ap.add_argument("--html", type=Path, default=REPO_ROOT / ".bench" / "film_sim_report.html")
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    pairs = manifest.get("pairs", [])
    if args.stock:
        wanted = set(args.stock)
        pairs = [p for p in pairs if p["stock_id"] in wanted]

    if args.verify_only:
        ok = 0
        for p in pairs:
            dp = fetch_asset(p["pair_id"], "digital", p["digital_url"], expected_sha256=p.get("digital_sha256"), verify_only=True)
            fp = fetch_asset(p["pair_id"], "film", p["film_url"], expected_sha256=p.get("film_sha256"), verify_only=True)
            if dp and fp:
                ok += 1
        print(f"Verified {ok}/{len(pairs)} cached pairs.")
        return 0 if ok == len(pairs) else 1

    t0 = time.perf_counter()
    backend = WgpuRenderBackend(slot_count=2)
    denoiser = make_denoiser("oidn_subgrid")
    codec = PillowCodec()

    by_stock: dict[str, list[dict[str, Any]]] = {}
    skipped = 0
    for p in pairs:
        pid, sid = p["pair_id"], p["stock_id"]
        if sid not in STOCK_SPECS:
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
            dig_render_path = materialize_cropped_digital(dig_path, pid, dig_crop)
            dig_rgb = load_rgb_u8(dig_path, max_edge=1280, crop=dig_crop)
            film_rgb = load_rgb_u8(film_path, max_edge=1280, crop=film_crop)
            sim_rgb = render_digital_with_stock(dig_render_path, sid, backend=backend, denoiser=denoiser, codec=codec, max_edge=1280)
            m_dig = compute_film_metrics(dig_rgb, film_rgb)
            m_sim = compute_film_metrics(sim_rgb, film_rgb)
            entry = {
                "pair_id": pid,
                "stock_id": sid,
                "scene": p.get("scene", pid),
                "source_page": p.get("source_page", ""),
                "credit": p.get("credit", ""),
                "license_note": p.get("license_note", "reference-only URL"),
                "digital_sha256": _sha256_file(dig_path),
                "film_sha256": _sha256_file(film_path),
                "digital": m_dig,
                "sim": m_sim,
                "improvement": round(m_dig["color_dist_de"] - m_sim["color_dist_de"], 3),
                "triptych_b64": make_triptych_b64(dig_rgb, sim_rgb, film_rgb),
            }
            by_stock.setdefault(sid, []).append(entry)
            print(f"[{sid:22s}] {pid:28s} sim={m_sim['color_dist_de']:5.2f} dig={m_dig['color_dist_de']:5.2f} Δ={entry['improvement']:+5.2f} (L{m_sim['dL']:+.1f} a{m_sim['da']:+.1f} b{m_sim['db']:+.1f})")
        except Exception as exc:
            print(f"[SKIP] {pid}: {exc}")
            skipped += 1

    stock_rows = []
    for sid, items in sorted(by_stock.items(), key=lambda kv: float(np.mean([x["sim"]["color_dist_de"] for x in kv[1]]))):
        spec = get_stock_spec(sid)
        best = min(items, key=lambda x: x["sim"]["color_dist_de"])
        worst = max(items, key=lambda x: x["sim"]["color_dist_de"])
        stock_rows.append({
            "stock_id": sid,
            "display_name": spec.display_name,
            "family": spec.family,
            "pair_count": len(items),
            "mean_sim_de": round(float(np.mean([x["sim"]["color_dist_de"] for x in items])), 3),
            "mean_dig_de": round(float(np.mean([x["digital"]["color_dist_de"] for x in items])), 3),
            "mean_improvement": round(float(np.mean([x["improvement"] for x in items])), 3),
            "mean_ev_aligned_de": round(float(np.mean([x["sim"]["ev_aligned_de"] for x in items])), 3),
            "mean_dL": round(float(np.mean([x["sim"]["dL"] for x in items])), 2),
            "mean_da": round(float(np.mean([x["sim"]["da"] for x in items])), 2),
            "mean_db": round(float(np.mean([x["sim"]["db"] for x in items])), 2),
            "mean_dC": round(float(np.mean([x["sim"]["dC"] for x in items])), 2),
            "mean_d_contrast": round(float(np.mean([x["sim"]["d_contrast"] for x in items])), 2),
            "best": best,
            "worst": worst,
            "pairs": [{k: v for k, v in x.items() if k != "triptych_b64"} for x in items],
        })

    all_non_neutral = [k for k in STOCK_SPECS if k != "neutral"]
    gaps = [
        {"stock_id": sid, "display_name": STOCK_SPECS[sid].display_name, "family": STOCK_SPECS[sid].family}
        for sid in all_non_neutral
        if sid not in by_stock
    ]
    total_pairs = sum(s["pair_count"] for s in stock_rows)
    summary = {
        "stocks_total": len(all_non_neutral),
        "stocks_covered": len(stock_rows),
        "pairs_evaluated": total_pairs,
        "pairs_skipped": skipped,
        "mean_sim_de": round(float(np.mean([s["mean_sim_de"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "mean_dig_de": round(float(np.mean([s["mean_dig_de"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "mean_improvement": round(float(np.mean([s["mean_improvement"] for s in stock_rows])), 3) if stock_rows else 0.0,
        "stocks_improved": sum(1 for s in stock_rows if s["mean_improvement"] > 0.5),
        "stocks_regressed": sum(1 for s in stock_rows if s["mean_improvement"] < -0.5),
    }

    full_report = {
        "manifest": str(args.manifest.name),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "stocks": stock_rows,
        "coverage_gaps": gaps,
    }
    build_html_report(full_report, args.html)
    # Strip base64 triptychs from JSON so committed/saved JSON stays tiny and diffable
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
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(json_report, indent=2), encoding="utf-8")
    print(f"\nSaved {args.out} and {args.html} ({args.html.stat().st_size / 1024:.1f} KB) in {full_report['elapsed_s']}s")
    if args.open:
        webbrowser.open(args.html.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
