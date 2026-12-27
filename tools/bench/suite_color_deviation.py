#!/usr/bin/env python3
"""Suite 5 (manual): Zoom & Viewport Color Deviation Audit.

Measures block-mean CIE Delta E 2000 (cancelling pixel noise) and signed
Delta L*/a*/b* across Fit (100%), every 10% zoom step up to 600%, and Export
for a representative set of images from the local benchmark corpus (or custom
paths via --image). Never modifies repo files or app disk caches.

Usage:
  uv run python tools/bench/suite_color_deviation.py --open
  uv run python tools/bench/suite_color_deviation.py --image /path/to/photo.ARW --out .bench/color_dev.json
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from bromidelab.adapters.codec import PillowCodec
from bromidelab.adapters.decoder import decode_image
from bromidelab.adapters.denoiser import make_denoiser
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.contracts import ComputeProfile, JobSpec, TileSpec, make_source_fp
from bromidelab.models import EditParams
from bromidelab.pipeline.runner import analyze_full_frame, render_job
from bromidelab.pipeline.tile_engine import TileIntermediateCache, render_tile

TILE_SIZE = 512
QUALITY_EDGE = 1920
FMT_QUALITY = 92
ZOOM_STOPS = list(range(100, 601, 10))
COMPUTE = ComputeProfile(device="auto", render_backend="wgpu", max_threads=0)


def srgb_u8_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert HxWx3 sRGB uint8/float [0..255] to CIE Lab (D65)."""
    s = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    lin = np.where(s <= 0.04045, s / 12.92, ((np.clip(s, 0.04045, 1.0) + 0.055) / 1.055) ** 2.4)
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(x / 0.95047), _f(y), _f(z / 1.08883)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1).astype(np.float32)


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Vectorized CIEDE2000 (Sharma, Wu, Dalal 2005)."""
    L1, a1, b1 = lab1[..., 0].astype(np.float64), lab1[..., 1].astype(np.float64), lab1[..., 2].astype(np.float64)
    L2, a2, b2 = lab2[..., 0].astype(np.float64), lab2[..., 1].astype(np.float64), lab2[..., 2].astype(np.float64)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    C_bar7 = (0.5 * (C1 + C2)) ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360.0, np.degrees(np.arctan2(b2, a2p)) % 360.0
    zero_c = (C1p * C2p) == 0.0
    dLp, dCp = L2 - L1, C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where(zero_c, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(0.5 * dhp))
    L_bar_p, C_bar_p = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    hsum, hdiff = h1p + h2p, np.abs(h1p - h2p)
    h_bar_p = np.where(
        zero_c,
        hsum,
        np.where(hdiff <= 180.0, 0.5 * hsum, np.where(hsum < 360.0, 0.5 * (hsum + 360.0), 0.5 * (hsum - 360.0))),
    )
    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    RC = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    L50_2 = (L_bar_p - 50.0) ** 2
    SL = 1.0 + (0.015 * L50_2) / np.sqrt(20.0 + L50_2)
    SC = 1.0 + 0.045 * C_bar_p
    SH = 1.0 + 0.015 * C_bar_p * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    de2 = (dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)
    return np.sqrt(np.maximum(de2, 0.0)).astype(np.float32)


def decode_jpeg_rgb(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def resize_to(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == tw and h == th:
        return img
    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA if (tw < w or th < h) else cv2.INTER_LINEAR)


def compare_pair(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> dict[str, Any]:
    """Compare test_rgb relative to ref_rgb (signed = test - ref)."""
    rh, rw = ref_rgb.shape[:2]
    sb = min(1.0, 96.0 / max(rw, rh))
    bw, bh = max(8, int(round(rw * sb))), max(8, int(round(rh * sb)))
    ref_lab = srgb_u8_to_lab(resize_to(ref_rgb, bw, bh))
    tst_lab = srgb_u8_to_lab(resize_to(test_rgb, bw, bh))
    de = delta_e_2000(ref_lab, tst_lab)
    dlab = tst_lab - ref_lab
    L_ref = ref_lab[..., 0]
    sh_mask = L_ref <= float(np.percentile(L_ref, 25))
    hi_mask = L_ref >= float(np.percentile(L_ref, 90))
    return {
        "de_blk_mean": round(float(de.mean()), 3),
        "de_blk_p95": round(float(np.percentile(de, 95)), 3),
        "de_blk_max": round(float(de.max()), 3),
        "dL": round(float(dlab[..., 0].mean()), 3),
        "da": round(float(dlab[..., 1].mean()), 3),
        "db": round(float(dlab[..., 2].mean()), 3),
        "sh_de_mean": round(float(de[sh_mask].mean()), 3) if sh_mask.any() else 0.0,
        "hi_de_mean": round(float(de[hi_mask].mean()), 3) if hi_mask.any() else 0.0,
    }


def apply_css_vignette_17(img_rgb: np.ndarray, vig: float, mid_pct: float = 50.0, uv_box: tuple[float, float, float, float] | None = None) -> np.ndarray:
    h, w, _ = img_rgb.shape
    if uv_box is not None:
        vx0, vy0, vx1, vy1 = uv_box
        ys = np.linspace(vy0 * 2.0 - 1.0, vy1 * 2.0 - 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(vx0 * 2.0 - 1.0, vx1 * 2.0 - 1.0, w, dtype=np.float32)[None, :]
    else:
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r = np.sqrt(xs * xs + ys * ys) * np.float32(0.70710678)
    mid = max(0.15, min(0.85, mid_pct / 100.0))
    amt = min(0.92 if vig < 0 else 0.65, abs(vig / 100.0) * 0.65)
    us = np.linspace(0.0, 1.0, 17)
    rs = mid * 0.45 + us * (1.05 - mid * 0.45)
    ms = us * us * (3.0 - 2.0 * us)
    alpha = (amt * np.interp(r, rs, ms, left=0.0, right=1.0)).astype(np.float32)[..., None]
    f = img_rgb.astype(np.float32) / 255.0
    out = f * (1.0 - alpha) if vig < 0 else f + alpha * (1.0 - f)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _visible_rect(fit_w: float, fit_h: float, stage_w: float, stage_h: float, zoom_pct: int, anchor: tuple[float, float]) -> tuple[float, float, float, float]:
    z = zoom_pct / 100.0
    frac_w = min(1.0, stage_w / (fit_w * z))
    frac_h = min(1.0, stage_h / (fit_h * z))
    ux0 = max(0.0, min(1.0 - frac_w, anchor[0] - 0.5 * frac_w))
    uy0 = max(0.0, min(1.0 - frac_h, anchor[1] - 0.5 * frac_h))
    return ux0, uy0, ux0 + frac_w, uy0 + frac_h


def _crop_norm(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = max(0, min(w - 1, int(round(box[0] * w))))
    y0 = max(0, min(h - 1, int(round(box[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(box[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(box[3] * h))))
    return img[y0:y1, x0:x1]


def _make_job(job_id: str, kind: str, photo_id: str, source_path: str, source_fp: Any, edits: EditParams, tile: TileSpec | None = None) -> JobSpec:
    return JobSpec(
        job_id=job_id,
        kind=kind,  # type: ignore[arg-type]
        lane="interactive",
        project_id="color_dev",
        photo_id=photo_id,
        photo_name=Path(source_path).name,
        source_path=source_path,
        source_fp=source_fp,
        cache_key=job_id,
        artifact_path=f"/tmp/bromidelab_color_dev_{job_id}.jpg",
        worker_epoch=1,
        session_epoch=1,
        photo_rev=1,
        edits=edits,
        quality_edge=TILE_SIZE if tile is not None else QUALITY_EDGE,
        tile=tile,
        apply_crop=True,
        fmt="jpeg",
        fmt_quality=FMT_QUALITY,
        compute=COMPUTE,
    )


def _render_mosaic(photo_id: str, path: str, src_fp: Any, edits: EditParams, decoded: Any, analysis: Any, level: int, nw: int, nh: int, bbox: tuple[float, float, float, float], denoiser: Any, codec: Any, tile_cache: TileIntermediateCache, backend: Any) -> tuple[np.ndarray, dict[str, int]]:
    lw, lh = max(1, nw >> level), max(1, nh >> level)
    tx0 = max(0, int(math.floor(bbox[0] * lw / TILE_SIZE)))
    ty0 = max(0, int(math.floor(bbox[1] * lh / TILE_SIZE)))
    tx1 = min(int(math.ceil(lw / TILE_SIZE)) - 1, int(math.floor((bbox[2] * lw - 1e-6) / TILE_SIZE)))
    ty1 = min(int(math.ceil(lh / TILE_SIZE)) - 1, int(math.floor((bbox[3] * lh - 1e-6) / TILE_SIZE)))
    px0, py0 = tx0 * TILE_SIZE, ty0 * TILE_SIZE
    px1, py1 = min(lw, (tx1 + 1) * TILE_SIZE), min(lh, (ty1 + 1) * TILE_SIZE)
    mos = np.zeros((py1 - py0, px1 - px0, 3), dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            out = render_tile(
                _make_job(f"{photo_id}_L{level}_{tx}_{ty}", "tile", photo_id, path, src_fp, edits, TileSpec(level=level, tx=tx, ty=ty, tile_size=TILE_SIZE)),
                decoded=decoded,
                analysis=analysis,
                denoiser=denoiser,
                codec=codec,
                tile_cache=tile_cache,
                render_backend=backend,
            )
            rgb = decode_jpeg_rgb(out.encoded_bytes)
            ox, oy = tx * TILE_SIZE - px0, ty * TILE_SIZE - py0
            mos[oy : oy + rgb.shape[0], ox : ox + rgb.shape[1]] = rgb
    return mos, {"lw": lw, "lh": lh, "px0": px0, "py0": py0}


def _crop_mosaic(mos: np.ndarray, meta: dict[str, int], box: tuple[float, float, float, float]) -> np.ndarray:
    mh, mw = mos.shape[:2]
    x0 = max(0, min(mw - 1, int(round(box[0] * meta["lw"])) - meta["px0"]))
    y0 = max(0, min(mh - 1, int(round(box[1] * meta["lh"])) - meta["py0"]))
    x1 = max(x0 + 1, min(mw, int(round(box[2] * meta["lw"])) - meta["px0"]))
    y1 = max(y0 + 1, min(mh, int(round(box[3] * meta["lh"])) - meta["py0"]))
    return mos[y0:y1, x0:x1]


def _default_scenarios() -> list[dict[str, Any]]:
    core = REPO_ROOT / ".bench" / "corpus" / "core"
    presets = [
        ("nikon_z6_low_noise", "08_nikon_z6_24mp.NEF", "Low Noise / Balanced", dict(stock_id="kodak_gold_200", sharpening=25.0, halation=12.0), (0.5, 0.5)),
        ("leica_m10_highlights", "07_leica_m10_24mp.dng", "Highlight-Driven (6% Clip)", dict(stock_id="kodak_gold_200", highlights=-35.0, bloom=25.0, halation=30.0, chroma_nr=40.0, luma_nr=40.0), (0.5, 0.5)),
        ("olympus_colorchecker", "06_olympus_em1mk2_colorchecker_20mp.ORF", "ColorChecker Underexposed", dict(stock_id="kodak_gold_200", exposure_ev=1.5, chroma_nr=20.0, luma_nr=20.0), (0.5, 0.5)),
        ("fuji_xt3_xtrans", "10_fujifilm_xt3_xtrans_26mp.RAF", "X-Trans Daylight", dict(stock_id="kodak_portra_400", sharpening=25.0), (0.5, 0.5)),
        ("sony_a7rm2_42mp", "11_sony_a7rm2_42mp.ARW", "42 MP High-Res", dict(stock_id="kodak_gold_200", chroma_nr=25.0, luma_nr=25.0), (0.5, 0.5)),
        ("iphone15_jpeg", "09_apple_iphone15_24mp.jpg", "Non-RAW JPEG Control", dict(stock_id="kodak_gold_200", sharpening=25.0), (0.5, 0.5)),
        ("nikon_z6_vignette", "08_nikon_z6_24mp.NEF", "Vignette -60 Corner (17-stop CSS)", dict(stock_id="kodak_gold_200", vignette=-60.0), (0.15, 0.15)),
    ]
    return [
        {"id": sid, "path": str(core / fname), "category": cat, "edits": ed, "anchor": anc}
        for sid, fname, cat, ed, anc in presets
        if (core / fname).exists()
    ]


def _build_html(payload: dict[str, Any], out_html: Path) -> None:
    rows = []
    for s in payload["scenarios"]:
        ls = s["level_summary"]
        rows.append(
            f"<tr><th>{html.escape(s['id'])}<br><small>{html.escape(s['category'])}</small></th>"
            f"<td>{ls['export_vs_fit_full']['de_blk_mean']:.3f}</td>"
            f"<td>{ls['export_vs_L2_rep']['de_blk_mean']:.3f}</td>"
            f"<td>{ls['export_vs_L1_rep']['de_blk_mean']:.3f}</td>"
            f"<td>{ls['export_vs_L0_rep']['de_blk_mean']:.3f}</td>"
            f"<td>{s['max_export_vs_zoom']['de_blk_mean']:.3f} @{s['max_export_vs_zoom']['zoom']}%</td>"
            f"<td>{s['max_fit_vs_zoom']['de_blk_mean']:.3f} @{s['max_fit_vs_zoom']['zoom']}%</td></tr>"
        )
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="color-scheme" content="light dark">
<title>BromideLab Color Deviation Report</title>
<style>
:root{{color-scheme:light dark;font-family:system-ui,sans-serif}}body{{max-width:1100px;margin:2rem auto;padding:0 1rem}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}th,td{{padding:.5rem .7rem;border:1px solid color-mix(in oklab,currentColor 20%,transparent);text-align:left}}
td{{font-variant-numeric:tabular-nums}}small{{opacity:.7;font-weight:400}}
</style></head><body>
<h1>BromideLab Zoom Color Deviation Audit</h1>
<p>Stage {payload['config']['stage_w']}×{payload['config']['stage_h']} CSS px · DPR {payload['config']['dpr']} · 100%–600% (10% steps) · Block-mean CIE ΔE2000 (runtime {payload['total_elapsed_s']}s).</p>
<table><thead><tr><th>Scenario</th><th>Exp–Fit</th><th>Exp–L2</th><th>Exp–L1</th><th>Exp–L0</th><th>Peak Exp–Z</th><th>Peak Fit–Z</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></body></html>"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure Fit vs 100%-600% zoom vs Export color deviation.")
    ap.add_argument("--image", action="append", default=[], help="Extra image path(s) to evaluate (repeatable).")
    ap.add_argument("--stock", default="kodak_gold_200", help="Film stock for --image inputs.")
    ap.add_argument("--chroma-nr", type=float, default=0.0, help="Chroma NR for --image inputs.")
    ap.add_argument("--luma-nr", type=float, default=0.0, help="Luma NR for --image inputs.")
    ap.add_argument("--stage-w", type=float, default=900.0)
    ap.add_argument("--stage-h", type=float, default=620.0)
    ap.add_argument("--dpr", type=float, default=2.0)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / ".bench" / "color_deviation.json")
    ap.add_argument("--html", type=Path, default=REPO_ROOT / ".bench" / "color_deviation.html")
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    scenarios = _default_scenarios()
    for i, img_p in enumerate(args.image):
        scenarios.append({
            "id": f"custom_{i}_{Path(img_p).stem}",
            "path": img_p,
            "category": "Custom Image",
            "edits": dict(stock_id=args.stock, chroma_nr=args.chroma_nr, luma_nr=args.luma_nr, sharpening=25.0),
            "anchor": (0.5, 0.5),
        })
    if not scenarios:
        print("No input images found. Run `uv run python tools/bench/fetch_corpus.py --tier core` or pass --image.", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    backend = WgpuRenderBackend(slot_count=2)
    denoiser = make_denoiser("oidn_subgrid")
    codec = PillowCodec()
    decoded_cache: dict[str, tuple[Any, Any, Any, list[Any]]] = {}
    results = []

    for sc in scenarios:
        path = sc["path"]
        edits = EditParams(**sc["edits"])
        if path not in decoded_cache:
            fp = make_source_fp(path)
            dec = decode_image(path, half_size=False, fast_demosaic=True, use_gpu_demosaic=True, wgpu_backend=backend)
            an = analyze_full_frame(dec.linear_rec2020, exif_summary=dec.exif_summary, orig_w=dec.native_width, orig_h=dec.native_height)
            decoded_cache[path] = (fp, dec, an, [None, None, None])
        src_fp, dec, an, oidn_mips = decoded_cache[path]
        nw, nh = int(an.orig_w or dec.native_width or dec.width), int(an.orig_h or dec.native_height or dec.height)
        fit_scale = min(args.stage_w / max(1, nw), args.stage_h / max(1, nh))
        fit_w, fit_h = nw * fit_scale, nh * fit_scale
        rep_box = _visible_rect(fit_w, fit_h, args.stage_w, args.stage_h, 250, sc["anchor"])

        tile_cache = TileIntermediateCache()
        if edits.luma_nr > 1e-3 or edits.chroma_nr > 1e-3:
            if oidn_mips[0] is None:
                o0 = denoiser.run_oidn_only(dec.linear_rec2020, is_proxy=False, compute=COMPUTE)
                o1 = cv2.resize(o0, (max(1, o0.shape[1] >> 1), max(1, o0.shape[0] >> 1)), interpolation=cv2.INTER_AREA)
                o2 = cv2.resize(o1, (max(1, o0.shape[1] >> 2), max(1, o0.shape[0] >> 2)), interpolation=cv2.INTER_AREA)
                oidn_mips[:] = [o0, o1, o2]
            for lv in (2, 1, 0):
                tile_cache.put_full_oidn(sc["id"], src_fp.token(), lv, oidn_mips[lv])

        fit_rgb = decode_jpeg_rgb(render_job(_make_job(f"{sc['id']}_fit", "preview", sc["id"], path, src_fp, edits), decoded=dec, analysis=an, denoiser=denoiser, codec=codec, wgpu_backend=backend).encoded_bytes)
        exp_rgb = decode_jpeg_rgb(render_job(_make_job(f"{sc['id']}_exp", "export", sc["id"], path, src_fp, edits), decoded=dec, analysis=an, denoiser=denoiser, codec=codec, wgpu_backend=backend).encoded_bytes)

        stops_meta = []
        boxes_by_lvl: dict[int, list[tuple[float, float, float, float]]] = {0: [rep_box], 1: [rep_box], 2: [rep_box]}
        for z in ZOOM_STOPS:
            eff = ((fit_w * (z / 100.0)) / max(1.0, float(nw))) * args.dpr
            lvl = None if z < 115 else (2 if eff <= 0.28 else 1 if eff <= 0.56 else 0)
            box = _visible_rect(fit_w, fit_h, args.stage_w, args.stage_h, z, sc["anchor"])
            stops_meta.append((z, eff, "FIT" if lvl is None else f"L{lvl}", lvl, box))
            if lvl is not None:
                boxes_by_lvl[lvl].append(box)

        mosaics = {}
        for lv in (2, 1, 0):
            bs = boxes_by_lvl[lv]
            bbox = (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
            mosaics[lv] = _render_mosaic(sc["id"], path, src_fp, edits, dec, an, lv, nw, nh, bbox, denoiser, codec, tile_cache, backend)

        fit_rep, exp_rep = _crop_norm(fit_rgb, rep_box), _crop_norm(exp_rgb, rep_box)
        ls: dict[str, Any] = {"export_vs_fit_full": compare_pair(exp_rgb, fit_rgb)}
        for lv in (2, 1, 0):
            c = _crop_mosaic(mosaics[lv][0], mosaics[lv][1], rep_box)
            if abs(edits.vignette) >= 1e-3:
                c = apply_css_vignette_17(c, edits.vignette, edits.vignette_midpoint, uv_box=rep_box)
            ls[f"export_vs_L{lv}_rep"] = compare_pair(exp_rep, c)

        zrows = []
        for z, eff, pname, lv, box in stops_meta:
            fc, ec = _crop_norm(fit_rgb, box), _crop_norm(exp_rgb, box)
            zc = fc if lv is None else _crop_mosaic(mosaics[lv][0], mosaics[lv][1], box)
            if lv is not None and abs(edits.vignette) >= 1e-3:
                zc = apply_css_vignette_17(zc, edits.vignette, edits.vignette_midpoint, uv_box=box)
            zrows.append({"zoom": z, "eff_scale": round(eff, 4), "path": pname, "fit_vs_zoom": compare_pair(fc, zc), "export_vs_zoom": compare_pair(ec, zc)})

        max_fz = max(zrows, key=lambda r: r["fit_vs_zoom"]["de_blk_mean"])
        max_ez = max(zrows, key=lambda r: r["export_vs_zoom"]["de_blk_mean"])
        results.append({
            "id": sc["id"],
            "category": sc["category"],
            "level_summary": ls,
            "max_fit_vs_zoom": {"zoom": max_fz["zoom"], **max_fz["fit_vs_zoom"]},
            "max_export_vs_zoom": {"zoom": max_ez["zoom"], **max_ez["export_vs_zoom"]},
            "zoom_rows": zrows,
        })
        print(f"[{sc['id']}] E-F={ls['export_vs_fit_full']['de_blk_mean']:.3f} L2={ls['export_vs_L2_rep']['de_blk_mean']:.3f} L1={ls['export_vs_L1_rep']['de_blk_mean']:.3f} L0={ls['export_vs_L0_rep']['de_blk_mean']:.3f}")

    payload = {
        "config": {"stage_w": args.stage_w, "stage_h": args.stage_h, "dpr": args.dpr, "quality_edge": QUALITY_EDGE, "tile_size": TILE_SIZE, "fmt_quality": FMT_QUALITY},
        "scenarios": results,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _build_html(payload, args.html)
    print(f"Saved {args.out} and {args.html}")
    if args.open:
        webbrowser.open(args.html.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
