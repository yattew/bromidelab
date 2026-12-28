#!/usr/bin/env python3
"""Reusable per-stock emulsion calibration, scanner A/B, contact-sheet & QA CLI.

Reads emulsion definitions from `src/bromidelab/data/emulsions/<stock_id>.json`
and scanner profiles from `src/bromidelab/data/scanners/*.json` (zero hardcoded
looks in Python).

Modes:
  --cache-only   Decode paired library digital/film + v5.6.0 baseline, compute
                 per-pair QA/anomaly stats (aspect, border, single-channel,
                 inverted, daylight-vs-tungsten color balance hint), write
                 `baseline_summary.json` + `baseline_v560.json`, and render QA
                 contact sheets (`Digital | Real Film`). Does NOT import
                 `physics_emulsion.py`.
  --paper-ab     Evaluate all compatible scanner JSONs at seed/override params
                 and render `scanner_ab_strip.jpg`.
  --fit          Run grouped-by-source weighted bounded fit + LOOCV + contact
                 sheets + `<tag>_results.json`. Optionally persist approved
                 params to the emulsion JSON via `--write-json`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

EMULSIONS_DIR = REPO_ROOT / "src" / "bromidelab" / "data" / "emulsions"
SCANNERS_DIR = REPO_ROOT / "src" / "bromidelab" / "data" / "scanners"
PAIRED_LIB_DIR = REPO_ROOT / ".bench" / "corpus" / "paired_library"
SOURCES_PATH = BENCH_DIR / "calibration_sources.json"

DEFAULT_QA_OVERRIDES = REPO_ROOT / ".bench" / "tier1_qa" / "qa_overrides_all.json"

NEG_PARAM_NAMES = [
    "ev_offset",
    "wb_shift_r_log",
    "wb_shift_b_log",
    "dir_strength",
    "dir_green_to_red",
    "paper_blend",
    "paper_gamma",
    "neg_gamma_scale",
    "dmin_shadow_floor",
]
E6_PARAM_NAMES = [
    "ev_offset",
    "wb_shift_r_log",
    "wb_shift_b_log",
    "neg_gamma_scale",
    "dmin_shadow_floor",
    "tone_contrast",
    "black_lift",
    "warmth_b",
]
BW_PARAM_NAMES = [
    "ev_offset",
    "neg_gamma_scale",
    "dmin_shadow_floor",
    "tone_contrast",
    "black_lift",
    "warmth_b",
]
ALL_PARAM_NAMES = list(dict.fromkeys(NEG_PARAM_NAMES + E6_PARAM_NAMES + BW_PARAM_NAMES))
PARAM_NAMES = NEG_PARAM_NAMES

_DEFAULT_BOUNDS: dict[str, tuple[float, float, float]] = {
    "ev_offset": (-0.35, 0.35, 0.18),
    "wb_shift_r_log": (-0.08, 0.08, 0.04),
    "wb_shift_b_log": (-0.08, 0.08, 0.04),
    "dir_strength": (0.0, 0.50, 0.15),
    "dir_green_to_red": (-0.05, 0.30, 0.10),
    "paper_blend": (0.0, 0.85, 0.25),
    "paper_gamma": (0.82, 1.18, 0.12),
    "neg_gamma_scale": (0.88, 1.15, 0.10),
    "dmin_shadow_floor": (0.0, 0.025, 0.010),
    "tone_contrast": (-0.25, 0.25, 0.12),
    "black_lift": (-0.04, 0.06, 0.025),
    "warmth_b": (-0.06, 0.06, 0.03),
}
_LUMA_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_EV_GRID = np.linspace(-2.5, 2.5, 21, dtype=np.float32)
L2_WEIGHT = 0.20


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _load_sources() -> dict[str, Any]:
    return _load_json(SOURCES_PATH)


def _resolve_emulsion_id(emulsion_id: str | None, stock_id: str | None) -> tuple[str, dict[str, Any]]:
    """Resolve generic emulsion_id and its offline calibration_sources entry."""
    sources = _load_sources()
    em_map = sources.get("emulsions", {})
    if emulsion_id:
        if emulsion_id not in em_map:
            raise KeyError(f"emulsion_id '{emulsion_id}' not found in {SOURCES_PATH}")
        return emulsion_id, em_map[emulsion_id]
    if stock_id:
        if stock_id in em_map:
            return stock_id, em_map[stock_id]
        for eid, info in em_map.items():
            if info.get("corpus_stock_id") == stock_id:
                return eid, info
        raise KeyError(f"stock_id '{stock_id}' not mapped in {SOURCES_PATH}")
    raise ValueError("Provide --emulsion-id (or --stock-id alias)")


def _active_param_names(process: str) -> list[str]:
    if process == "e6_reversal":
        return list(E6_PARAM_NAMES)
    if process == "bw_panchromatic":
        return list(BW_PARAM_NAMES)
    return list(NEG_PARAM_NAMES)


def _load_qa_overrides_for_stock(
    qa_overrides_path: Path | None,
    emulsion_id: str,
    corpus_stock_id: str,
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Load per-pair QA overrides from global file (keyed by emulsion_id or corpus_stock_id) or local qa_overrides.json."""
    merged: dict[str, dict[str, Any]] = {}
    cand = qa_overrides_path if qa_overrides_path is not None else (DEFAULT_QA_OVERRIDES if DEFAULT_QA_OVERRIDES.is_file() else None)
    if cand and cand.is_file():
        data = _load_json(cand)
        stocks_block = data.get("stocks", data)
        if isinstance(stocks_block, dict):
            for key in (corpus_stock_id, emulsion_id):
                entry = stocks_block.get(key)
                if isinstance(entry, dict):
                    pairs_block = entry.get("pairs", entry)
                    if isinstance(pairs_block, dict):
                        for pid, ov in pairs_block.items():
                            if isinstance(ov, dict):
                                merged[pid] = dict(ov)
    local_ov = out_dir / "qa_overrides.json"
    if local_ov.is_file():
        local_data = _load_json(local_ov)
        if isinstance(local_data, dict):
            for pid, ov in local_data.items():
                if isinstance(ov, dict):
                    merged[pid] = dict(ov)
    return merged


def _ov_is_excluded(ov: dict[str, Any]) -> bool:
    return bool(ov.get("exclude") or ov.get("excluded"))


def _ov_crops(ov: dict[str, Any], meta: dict[str, Any]) -> tuple[list[float] | None, list[float] | None]:
    shared = ov.get("crop")
    dig_crop = ov.get("digital_crop", shared if shared is not None else meta.get("digital_crop"))
    film_crop = ov.get("film_crop", shared if shared is not None else meta.get("film_crop"))
    return dig_crop, film_crop


def _resolve_out_dir(explicit: str | None, emulsion_id: str, corpus_stock_id: str) -> Path:
    if explicit:
        return Path(explicit)
    em_dir = REPO_ROOT / ".bench" / f"{emulsion_id}_cal"
    corp_dir = REPO_ROOT / ".bench" / f"{corpus_stock_id}_cal"
    if em_dir.exists() or not corp_dir.exists():
        return em_dir
    return corp_dir


def _load_emulsion(emulsion_id: str) -> dict[str, Any]:
    p = EMULSIONS_DIR / f"{emulsion_id}.json"
    if not p.is_file():
        raise FileNotFoundError(f"Emulsion JSON not found: {p}")
    return _load_json(p)


def _load_compatible_scanners(process: str) -> list[dict[str, Any]]:
    scanners: list[dict[str, Any]] = []
    for p in sorted(SCANNERS_DIR.glob("*.json")):
        sc = _load_json(p)
        if process in sc.get("compatible_processes", []):
            scanners.append(sc)
    return scanners


def _resize_max_edge_rgb(img: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(w, h)
    if m <= max_edge:
        return img
    s = max_edge / float(m)
    return cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)


def _resize_max_edge_float(arr: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = arr.shape[:2]
    m = max(w, h)
    if m <= max_edge:
        return arr.astype(np.float32, copy=False)
    s = max_edge / float(m)
    return cv2.resize(arr, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA).astype(np.float32, copy=False)


def _save_jpg(rgb: np.ndarray, path: Path, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="JPEG", quality=quality, subsampling=0)


def _save_png(rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="PNG")


def _load_png(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _fit_tile(rgb: np.ndarray, tw: int, th: int, label: str = "") -> np.ndarray:
    canvas = np.full((th, tw, 3), (24, 26, 30), dtype=np.uint8)
    h, w = rgb.shape[:2]
    bar_h = 20 if label else 0
    s = min(tw / max(1.0, float(w)), (th - bar_h) / max(1.0, float(h)))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    rs = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if max(w, h) > max(nw, nh) else cv2.INTER_LINEAR)
    y0 = bar_h + (th - bar_h - nh) // 2
    x0 = (tw - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = rs
    if label:
        pil = Image.fromarray(canvas)
        dr = ImageDraw.Draw(pil)
        dr.text((6, 4), label[:58], fill=(235, 238, 244))
        canvas = np.asarray(pil, dtype=np.uint8)
    return canvas


def _color_balance_hint(dig_rgb: np.ndarray, film_rgb: np.ndarray) -> dict[str, Any]:
    """Heuristic daylight vs tungsten/night balance hint from RGB means and luminance."""
    d_f = dig_rgb.astype(np.float32) / 255.0
    f_f = film_rgb.astype(np.float32) / 255.0
    d_lum = d_f @ _LUMA_W
    f_lum = f_f @ _LUMA_W
    d_p02, d_p50, d_p98 = [float(x) for x in np.percentile(d_lum, [2, 50, 98])]
    f_p02, f_p50, f_p98 = [float(x) for x in np.percentile(f_lum, [2, 50, 98])]

    d_rb = float(np.mean(d_f[..., 0]) / max(np.mean(d_f[..., 2]), 1e-4))
    f_rb = float(np.mean(f_f[..., 0]) / max(np.mean(f_f[..., 2]), 1e-4))
    d_rg = float(np.mean(d_f[..., 0]) / max(np.mean(d_f[..., 1]), 1e-4))
    d_bg = float(np.mean(d_f[..., 2]) / max(np.mean(d_f[..., 1]), 1e-4))

    # Classify scene lighting heuristically for QA triage
    if d_p50 < 0.24:
        lighting_hint = "night_or_dark"
    elif d_rb > 1.22:
        lighting_hint = "warm_tungsten_like"
    elif d_rb < 0.88:
        lighting_hint = "cool_blue_or_shade"
    else:
        lighting_hint = "neutral_or_daylight"

    # Relative shift from digital -> film: film cooler (lower R/B) typical of daylight on tungsten stock
    rb_ratio_film_vs_dig = f_rb / max(d_rb, 1e-4)
    return {
        "dig_lum_p02_p50_p98": [round(d_p02, 3), round(d_p50, 3), round(d_p98, 3)],
        "film_lum_p02_p50_p98": [round(f_p02, 3), round(f_p50, 3), round(f_p98, 3)],
        "dig_r_over_b": round(d_rb, 3),
        "film_r_over_b": round(f_rb, 3),
        "dig_r_over_g": round(d_rg, 3),
        "dig_b_over_g": round(d_bg, 3),
        "film_vs_dig_rb_ratio": round(rb_ratio_film_vs_dig, 3),
        "lighting_hint": lighting_hint,
    }


def _detect_anomalies(
    dig_rgb: np.ndarray,
    film_rgb: np.ndarray,
    dig_lin: np.ndarray,
) -> tuple[list[str], dict[str, Any]]:
    anomalies: list[str] = []
    dh, dw = dig_rgb.shape[:2]
    fh, fw = film_rgb.shape[:2]
    dr = dw / max(1.0, float(dh))
    fr = fw / max(1.0, float(fh))
    aspect_diff = abs(dr - fr) / max(dr, fr)
    orient_mismatch = bool((dw > dh) != (fw > fh))
    if orient_mismatch:
        anomalies.append("orient_mismatch")
    if aspect_diff > 0.15:
        anomalies.append(f"aspect_diff_{aspect_diff:.2f}")

    # Border check on film scan (scanner rebate / thick white or black frame)
    fg = cv2.cvtColor(film_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = fg.shape
    t, b, l, r = fg[: max(2, h // 40)], fg[-max(2, h // 40) :], fg[:, : max(2, w // 40)], fg[:, -max(2, w // 40) :]
    center = float(fg[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean())
    edges = [float(t.mean()), float(b.mean()), float(l.mean()), float(r.mean())]
    edge_stds = [float(t.std()), float(b.std()), float(l.std()), float(r.std())]
    # Dark solid border or bright solid border relative to center
    dark_borders = sum(1 for m, s in zip(edges, edge_stds) if m < 12.0 and s < 8.0 and center > 30.0)
    bright_borders = sum(1 for m, s in zip(edges, edge_stds) if m > 243.0 and s < 8.0 and center < 220.0)
    if dark_borders >= 2:
        anomalies.append("dark_border")
    if bright_borders >= 2:
        anomalies.append("white_border")

    # Single-channel / narrowband negative check (like dhaliwal ARW)
    f_ch_p95 = [float(np.percentile(film_rgb[..., c], 95)) for c in range(3)]
    f_ch_p50 = [float(np.percentile(film_rgb[..., c], 50)) for c in range(3)]
    max_p95 = max(f_ch_p95)
    min_p95 = min(f_ch_p95)
    if max_p95 > 40.0 and min_p95 < 0.28 * max_p95:
        anomalies.append("single_channel_dominant")

    # Possible inverted negative check: negative correlation between resized grayscale images
    ag = cv2.resize(cv2.cvtColor(dig_rgb, cv2.COLOR_RGB2GRAY), (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg = cv2.resize(fg, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32)
    ag -= ag.mean()
    bg -= bg.mean()
    denom = float(np.linalg.norm(ag) * np.linalg.norm(bg))
    luma_corr = float((ag * bg).sum() / denom) if denom > 1e-8 else 0.0
    if luma_corr < -0.25:
        anomalies.append("possible_inverted")

    # Check extreme low-res
    if min(dw, dh) < 350 or min(fw, fh) < 350:
        anomalies.append("low_res_lt350")

    checks = {
        "dig_wh": [int(dw), int(dh)],
        "film_wh": [int(fw), int(fh)],
        "aspect_diff": round(float(aspect_diff), 3),
        "orient_mismatch": orient_mismatch,
        "luma_corr": round(luma_corr, 3),
        "film_border_means_tblr": [round(x, 1) for x in edges],
        "film_center_mean": round(center, 1),
        "film_ch_p50_rgb": [round(x, 1) for x in f_ch_p50],
        "film_ch_p95_rgb": [round(x, 1) for x in f_ch_p95],
        "dig_lin_p99": round(float(np.percentile(dig_lin[::4, ::4], 99)), 4),
    }
    return anomalies, checks


def _qa_group_from_status(qa_status: str) -> str:
    if qa_status in ("approved", "pass", "base_manifest"):
        return "clean"
    return "flagged"


def _build_qa_contact_sheets(
    records: list[dict[str, Any]],
    cache_dir: Path,
    qa_dir: Path,
    *,
    per_sheet: int = 8,
    include_v560: bool = False,
) -> list[str]:
    qa_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    tw, th = (340, 230) if include_v560 else (380, 260)
    ncols = 3 if include_v560 else 2
    for s_idx in range(0, len(records), per_sheet):
        chunk = records[s_idx : s_idx + per_sheet]
        rows = []
        for rec in chunk:
            pid = rec["pair_id"]
            cdir = cache_dir / pid
            dig_rgb = np.asarray(Image.open(cdir / "digital_disp.jpg").convert("RGB"), dtype=np.uint8)
            film_rgb = np.asarray(Image.open(cdir / "film_disp.jpg").convert("RGB"), dtype=np.uint8)
            cb = rec["color_balance"]
            anom = ",".join(rec["anomalies"]) if rec["anomalies"] else "ok"
            p_dig = _fit_tile(
                dig_rgb,
                tw,
                th,
                f"#{rec['idx']:02d} DIG {cb['lighting_hint']} R/B={cb['dig_r_over_b']:.2f}",
            )
            p_film = _fit_tile(
                film_rgb,
                tw,
                th,
                f"FILM R/B={cb['film_r_over_b']:.2f} r={rec['checks']['luma_corr']:+.2f} [{anom[:18]}]",
            )
            sep = np.full((th, 4, 3), (58, 62, 70), dtype=np.uint8)
            if include_v560:
                v560_rgb = np.asarray(Image.open(cdir / "v560_disp.jpg").convert("RGB"), dtype=np.uint8)
                de_s = f"pDE={rec['sim']['paired_zone_de']:.2f}" if rec.get("sim") else "UNSCORED"
                p_v5 = _fit_tile(v560_rgb, tw, th, f"v5.6.0 {de_s}")
                body = np.hstack([p_dig, sep, p_v5, sep, p_film])
            else:
                body = np.hstack([p_dig, sep, p_film])
            strip = np.full((18, body.shape[1], 3), (18, 20, 24), dtype=np.uint8)
            pil = Image.fromarray(strip)
            dr = ImageDraw.Draw(pil)
            note = (
                f"{rec['idx']:02d}. {pid} | qa={rec['qa_status']} | bucket={','.join(rec['scene_bucket'][:2])} "
                f"| flags={','.join(rec['flags'][:3])} | anom={anom}"
            )
            dr.text((6, 3), note[:165], fill=(215, 220, 230))
            rows.append(np.vstack([np.asarray(pil, dtype=np.uint8), body]))
        pad = np.full((5, rows[0].shape[1], 3), (10, 12, 16), dtype=np.uint8)
        stacked = []
        for i, r in enumerate(rows):
            if i > 0:
                stacked.append(pad)
            stacked.append(r)
        sheet = np.vstack(stacked)
        prefix = "qa_3col" if include_v560 else "qa_dig_film"
        out_p = qa_dir / f"{prefix}_{s_idx // per_sheet + 1:02d}_{s_idx + 1:02d}_{s_idx + len(chunk):02d}.jpg"
        _save_jpg(sheet, out_p, quality=86)
        paths.append(str(out_p))
    return paths


def run_cache_only(
    stock_id: str,
    out_dir: Path,
    *,
    emulsion_id: str = "",
    qa_overrides_path: Path | None = None,
    max_edge_cal: int = 640,
    max_edge_disp: int = 960,
) -> int:
    """Cache digital_lin_rec2020.npy, film_srgb_u8.png, v560_srgb_u8.png, summaries & QA sheets."""
    import suite_film_sim as s4
    from bromidelab.adapters.codec import PillowCodec
    from bromidelab.adapters.decoder import decode_image
    from bromidelab.adapters.denoiser import make_denoiser
    from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
    from bromidelab.models import EditParams, get_stock_spec
    from bromidelab.pipeline.runner import analyze_full_frame

    t0 = time.perf_counter()
    dataset_dir = PAIRED_LIB_DIR / stock_id
    if not (dataset_dir / "_index.json").is_file():
        raise FileNotFoundError(f"Paired library index missing: {dataset_dir / '_index.json'}")

    cache_dir = out_dir / "cache"
    qa_dir = out_dir / "qa_sheets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    index = _load_json(dataset_dir / "_index.json")
    pairs_meta = index["pairs"]
    spec = get_stock_spec(stock_id)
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
    preset_version = s4._load_preset_version(None)
    stocks_hash = s4._get_stocks_hash(None)
    backend = WgpuRenderBackend(slot_count=2)
    use_gpu = backend is not None and backend.is_available()
    denoiser = make_denoiser("oidn_subgrid")
    codec = PillowCodec()

    print(f"[cache-only] {stock_id}: pairs={len(pairs_meta)} preset={preset_version} hash={stocks_hash} wgpu={use_gpu}")

    overrides = _load_qa_overrides_for_stock(qa_overrides_path, emulsion_id or stock_id, stock_id, out_dir)
    if overrides:
        excl_n = sum(1 for v in overrides.values() if _ov_is_excluded(v))
        print(f"[cache-only] Loaded {len(overrides)} QA override(s) ({excl_n} excluded)")

    records: list[dict[str, Any]] = []
    anomaly_counts: dict[str, int] = defaultdict(int)
    lighting_counts: dict[str, int] = defaultdict(int)

    with tempfile.TemporaryDirectory(prefix=f"{stock_id}_base_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for idx, idx_entry in enumerate(pairs_meta, start=1):
            pid = idx_entry["pair_id"]
            pdir = dataset_dir / Path(idx_entry["local_dir"]).name
            meta = _load_json(pdir / "meta.json")
            ov = overrides.get(pid, {})
            if _ov_is_excluded(ov):
                print(f"  [{idx:02d}/{len(pairs_meta)}] SKIP excluded via QA override: {pid}")
                continue

            dig_path = pdir / meta["digital_file"]
            film_path = pdir / meta["film_file"]
            dig_crop, film_crop = _ov_crops(ov, meta)

            cdir = cache_dir / pid
            cdir.mkdir(parents=True, exist_ok=True)

            dig_render_path = dig_path
            if dig_crop:
                dig_render_path = s4.materialize_cropped_digital(dig_path, pid, dig_crop)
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

            dig_lin_640 = _resize_max_edge_float(dec.linear_rec2020, max_edge_cal)
            npy_path = cdir / "digital_lin_rec2020.npy"
            np.save(npy_path, dig_lin_640)

            dig_srgb_1280 = s4.load_rgb_u8(
                dig_path,
                max_edge=1280,
                crop=dig_crop,
                decoded_rec2020=dec.linear_rec2020 if dig_path.suffix.lower() in s4.RAW_EXTENSIONS else None,
            )
            dig_disp = _resize_max_edge_rgb(dig_srgb_1280, max_edge_disp)
            dig_disp_path = cdir / "digital_disp.jpg"
            _save_jpg(dig_disp, dig_disp_path, quality=90)

            if film_path.suffix.lower() in s4.RAW_EXTENSIONS:
                film_dec = decode_image(
                    str(film_path),
                    half_size=False,
                    fast_demosaic=True,
                    use_gpu_demosaic=False,
                )
                film_srgb_1280 = s4.load_rgb_u8(
                    film_path,
                    max_edge=1280,
                    crop=film_crop,
                    decoded_rec2020=film_dec.linear_rec2020,
                )
            else:
                film_srgb_1280 = s4.load_rgb_u8(film_path, max_edge=1280, crop=film_crop)

            film_640 = _resize_max_edge_rgb(film_srgb_1280, max_edge_cal)
            film_disp = _resize_max_edge_rgb(film_srgb_1280, max_edge_disp)
            film_640_path = cdir / "film_srgb_u8.png"
            film_disp_path = cdir / "film_disp.jpg"
            _save_png(film_640, film_640_path)
            _save_jpg(film_disp, film_disp_path, quality=90)

            sim_srgb_1280 = s4.render_digital_with_stock(
                dig_render_path,
                stock_id,
                dec=dec,
                an=an,
                backend=backend,
                denoiser=denoiser,
                codec=codec,
                tmp_dir=tmp_dir,
                max_edge=1280,
            )
            sim_640 = _resize_max_edge_rgb(sim_srgb_1280, max_edge_cal)
            sim_disp = _resize_max_edge_rgb(sim_srgb_1280, max_edge_disp)
            sim_640_path = cdir / "v560_srgb_u8.png"
            sim_disp_path = cdir / "v560_disp.jpg"
            _save_png(sim_640, sim_640_path)
            _save_jpg(sim_disp, sim_disp_path, quality=90)

            anomalies, checks = _detect_anomalies(dig_srgb_1280, film_srgb_1280, dig_lin_640)
            cb = _color_balance_hint(dig_srgb_1280, film_srgb_1280)
            for a in anomalies:
                anomaly_counts[a] += 1
            lighting_counts[cb["lighting_hint"]] += 1

            dig_m = s4.compute_film_metrics(dig_srgb_1280, film_srgb_1280)
            sim_m = s4.compute_film_metrics(sim_srgb_1280, film_srgb_1280)
            improvement = round(float(dig_m["paired_zone_de"]) - float(sim_m["paired_zone_de"]), 3)

            qa_status = ov.get("qa_status", meta.get("qa_status", "base_manifest"))
            excluded = bool(ov.get("excluded", False))
            usable = not excluded and ("single_channel_dominant" not in anomalies) and ("possible_inverted" not in anomalies)
            unusable_reason = ov.get("unusable_reason")
            if not usable and not unusable_reason:
                unusable_reason = "auto_flagged:" + ",".join(a for a in anomalies if a in ("single_channel_dominant", "possible_inverted"))

            rec: dict[str, Any] = {
                "idx": idx,
                "pair_id": pid,
                "scene": meta.get("scene", ""),
                "scene_bucket": meta.get("scene_bucket", []),
                "alignment": meta.get("alignment", "exact"),
                "source_page": meta.get("source_page", ""),
                "credit": meta.get("credit", ""),
                "qa_status": qa_status,
                "qa_group": _qa_group_from_status(qa_status),
                "flags": meta.get("flags", []),
                "notes": meta.get("notes", ""),
                "usable_for_scoring": usable,
                "unusable_reason": unusable_reason,
                "anomalies": anomalies,
                "checks": checks,
                "color_balance": cb,
                "improvement": improvement,
                "cache": {
                    "digital_lin_rec2020_npy": str(npy_path),
                    "digital_disp_jpg": str(dig_disp_path),
                    "film_srgb_u8_png": str(film_640_path),
                    "film_disp_jpg": str(film_disp_path),
                    "v560_srgb_u8_png": str(sim_640_path),
                    "v560_disp_jpg": str(sim_disp_path),
                },
            }
            if usable:
                rec["digital"] = dig_m
                rec["sim"] = sim_m
            else:
                rec["diagnostic_raw_metrics_if_unusable"] = {"digital": dig_m, "sim": sim_m}
            records.append(rec)
            flag_str = f" ANOM={anomalies}" if anomalies else ""
            print(
                f"  [{idx:02d}/{len(pairs_meta)}] {pid[:42]:42s} | {cb['lighting_hint']:18s} "
                f"R/B={cb['dig_r_over_b']:.2f}->{cb['film_r_over_b']:.2f} | "
                f"pDE={sim_m['paired_zone_de']:5.2f} (dig {dig_m['paired_zone_de']:5.2f}){flag_str}"
            )

    qa_dig_film = _build_qa_contact_sheets(records, cache_dir, qa_dir, per_sheet=8, include_v560=False)
    qa_3col = _build_qa_contact_sheets(records, cache_dir, qa_dir, per_sheet=6, include_v560=True)

    scorable = [r for r in records if r["usable_for_scoring"]]
    runtime_s = round(time.perf_counter() - t0, 2)
    base_payload = {
        "schema_version": 2,
        "stock_id": stock_id,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preset_version": preset_version,
        "stocks_hash": stocks_hash,
        "runtime_s": runtime_s,
        "counts": {
            "total_pairs": len(records),
            "scorable_pairs": len(scorable),
            "excluded_pairs": len(records) - len(scorable),
            "unique_source_pages": len({r["source_page"] for r in records}),
            "lighting_hint_counts": dict(sorted(lighting_counts.items())),
            "anomaly_counts": dict(sorted(anomaly_counts.items())),
        },
        "v560_summary": {
            "mean_paired_zone_de": round(float(np.mean([r["sim"]["paired_zone_de"] for r in scorable])), 3) if scorable else None,
            "mean_ev_aligned_de": round(float(np.mean([r["sim"]["ev_aligned_de"] for r in scorable])), 3) if scorable else None,
            "mean_chroma_de": round(float(np.mean([r["sim"]["chroma_de"] for r in scorable])), 3) if scorable else None,
            "mean_raw_dig_paired_zone_de": round(float(np.mean([r["digital"]["paired_zone_de"] for r in scorable])), 3) if scorable else None,
        },
        "qa_sheets_dig_film": qa_dig_film,
        "qa_sheets_3col": qa_3col,
        "pairs": records,
    }
    _save_json(base_payload, out_dir / "baseline_v560.json")
    # Compact summary without full per-pair cached metrics noise
    summary_payload = dict(base_payload)
    summary_payload["pairs"] = [
        {
            "idx": r["idx"],
            "pair_id": r["pair_id"],
            "source_page": r["source_page"],
            "qa_status": r["qa_status"],
            "flags": r["flags"],
            "scene_bucket": r["scene_bucket"],
            "usable_for_scoring": r["usable_for_scoring"],
            "anomalies": r["anomalies"],
            "aspect_diff": r["checks"]["aspect_diff"],
            "dig_wh": r["checks"]["dig_wh"],
            "film_wh": r["checks"]["film_wh"],
            "luma_corr": r["checks"]["luma_corr"],
            "color_balance": r["color_balance"],
            "v560_paired_zone_de": (r["sim"]["paired_zone_de"] if r.get("sim") else r["diagnostic_raw_metrics_if_unusable"]["sim"]["paired_zone_de"]),
        }
        for r in records
    ]
    _save_json(summary_payload, out_dir / "baseline_summary.json")
    print(f"[cache-only] Done in {runtime_s:.1f}s -> {out_dir / 'baseline_summary.json'}")
    print(f"             lighting={dict(lighting_counts)} anomalies={dict(anomaly_counts)}")
    print(f"             QA sheets (dig|film): {len(qa_dig_film)} under {qa_dir}")
    return 0


def _build_param_specs(
    emulsion: dict[str, Any],
    param_names: list[str],
    floors_json: Path | None,
    params_override: dict[str, float] | None,
) -> tuple[list[tuple[str, float, float, float, float]], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pp = dict(emulsion.get("physics_params", {}))
    if params_override:
        pp.update(params_override)
    floors = _load_json(floors_json) if floors_json else {}
    specs: list[tuple[str, float, float, float, float]] = []
    for name in param_names:
        seed = float(pp.get(name, 0.0))
        if name in floors:
            entry = floors[name]
            lo, hi = float(entry[0]), float(entry[1])
            s = float(entry[2]) if len(entry) > 2 else seed
            sig = float(entry[3]) if len(entry) > 3 else _DEFAULT_BOUNDS[name][2]
        else:
            dlo, dhi, sig = _DEFAULT_BOUNDS[name]
            if name in ("dir_strength", "dir_green_to_red", "paper_blend", "paper_gamma", "neg_gamma_scale", "dmin_shadow_floor"):
                lo, hi = dlo, dhi
            else:
                lo, hi = seed + dlo, seed + dhi
            s = float(np.clip(seed, lo, hi))
        specs.append((name, lo, hi, s, sig))
    lo_a = np.array([x[1] for x in specs], dtype=np.float64)
    hi_a = np.array([x[2] for x in specs], dtype=np.float64)
    sd_a = np.array([x[3] for x in specs], dtype=np.float64)
    sg_a = np.array([x[4] for x in specs], dtype=np.float64)
    return specs, lo_a, hi_a, sd_a, sg_a


def _load_model_for_emulsion(emulsion_id: str, emulsion: dict[str, Any], src_entry: dict[str, Any]) -> Any:
    from bromidelab.pipeline.physics_emulsion import EmulsionModel

    process = emulsion.get("process", "c41_negative")
    if process == "bw_panchromatic" or emulsion.get("is_monochrome"):
        bw_cfg = emulsion.get("bw_config") or {}
        return EmulsionModel.from_bw(stock_name=emulsion_id, bw_config=bw_cfg)
    ds_name = src_entry.get("datasheet_stock_name")
    if not ds_name:
        raise ValueError(f"Missing datasheet_stock_name in calibration_sources.json for '{emulsion_id}'")
    return EmulsionModel.cached(
        ds_name,
        process=process,
        curves_name=src_entry.get("curves_name"),
        ssf_fallback=src_entry.get("ssf_fallback"),
    )


def _scanner_to_paper_name(scanner: dict[str, Any], scanner_sources: dict[str, Any]) -> str:
    sid = str(scanner["scanner_id"])
    return str(scanner_sources.get(sid, {}).get("paper_key") or sid)


def run_fit_and_ab(args: argparse.Namespace) -> int:
    """Run scanner A/B matrix and/or grouped-by-source bounded fit + LOOCV."""
    import fit_physics_stock as fps
    from bromidelab.pipeline.physics_emulsion import PhysicsParams
    from suite_color_deviation import delta_e_2000, srgb_u8_to_lab
    from suite_film_sim import center_crop_match_aspect, paired_zone_lab

    t_start = time.perf_counter()
    emulsion_id = args.emulsion_id
    src_entry = args.src_entry
    corpus_stock_id = src_entry["corpus_stock_id"]
    scanner_sources = _load_sources().get("scanners", {})
    out_dir = _resolve_out_dir(args.out_dir, emulsion_id, corpus_stock_id)
    baseline_path = out_dir / "baseline_v560.json"
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Baseline missing: {baseline_path}. Run with --cache-only first.")

    emulsion = _load_emulsion(emulsion_id)
    process = emulsion.get("process", "c41_negative")
    is_non_neg = process in ("e6_reversal", "bw_panchromatic")
    param_names = _active_param_names(process)
    scanners = _load_compatible_scanners(process)
    default_scanner_id = emulsion.get("default_scanner", scanners[0]["scanner_id"] if scanners else "neutral_scan")
    sheets_dir = Path(args.sheets_dir) if args.sheets_dir else (out_dir / f"sheets_{args.tag}")
    sheets_dir.mkdir(parents=True, exist_ok=True)

    qa_ov_path = Path(args.qa_overrides) if args.qa_overrides else None
    overrides = _load_qa_overrides_for_stock(qa_ov_path, emulsion_id, corpus_stock_id, out_dir)

    baseline = _load_json(baseline_path)
    raw_pairs: list[dict[str, Any]] = baseline["pairs"]
    all_pairs: list[dict[str, Any]] = []
    excluded_by_ov = 0
    for p in raw_pairs:
        ov = overrides.get(p["pair_id"], {})
        if _ov_is_excluded(ov):
            excluded_by_ov += 1
            continue
        all_pairs.append(p)
    if excluded_by_ov:
        print(f"[{args.tag}] Excluded {excluded_by_ov} pair(s) via QA overrides")
    scorable = [p for p in all_pairs if p.get("usable_for_scoring")]
    if not scorable:
        raise RuntimeError(f"No scorable pairs in {baseline_path}")

    params_override: dict[str, float] | None = None
    if args.params_override:
        p_ov = Path(args.params_override)
        params_override = _load_json(p_ov) if p_ov.is_file() else json.loads(args.params_override)

    specs, lo_a, hi_a, seed_a, sig_a = _build_param_specs(emulsion, param_names, Path(args.floors_json) if args.floors_json else None, params_override)
    base_pp = dict(emulsion.get("physics_params", {}))
    if params_override:
        base_pp.update(params_override)

    # Preload cached images & enrich with tonal/chroma stats
    dig_by_pid, v560_by_pid, film_by_pid = {}, {}, {}
    for p in all_pairs:
        pid = p["pair_id"]
        dig_by_pid[pid] = _load_png(p["cache"]["digital_disp_jpg"])
        v560_by_pid[pid] = _load_png(p["cache"]["v560_srgb_u8_png"])
        film_by_pid[pid] = _load_png(p["cache"]["film_srgb_u8_png"])
        if p.get("usable_for_scoring"):
            p["sim"].update(fps._tonal_chroma_stats(v560_by_pid[pid], film_by_pid[pid]))
            p["digital"].update(fps._tonal_chroma_stats(dig_by_pid[pid], film_by_pid[pid]))
    v560_ref = [p["sim"] for p in scorable]

    def _vec_to_params(x: np.ndarray, paper_name: str, scanner_cfg: dict[str, Any] | None = None) -> PhysicsParams:
        xc = np.clip(x, lo_a, hi_a)
        vals = {k: float(base_pp.get(k, 0.0)) for k in ALL_PARAM_NAMES}
        for name, v in zip(param_names, xc):
            vals[name] = float(v)
        if is_non_neg:
            vals["paper_blend"] = 0.0
            if scanner_cfg:
                ts = scanner_cfg.get("tone_shift_for_non_neg") or {}
                if "tone_contrast" not in param_names:
                    vals["tone_contrast"] = float(ts.get("contrast", 1.0)) - 1.0
                if "black_lift" not in param_names:
                    vals["black_lift"] = float(ts.get("black_lift", 0.0))
                if "warmth_b" not in param_names:
                    vals["warmth_b"] = float(ts.get("warmth_b", 0.0))
        return PhysicsParams(
            ev_offset=vals["ev_offset"],
            wb_shift_r_log=vals["wb_shift_r_log"],
            wb_shift_b_log=vals["wb_shift_b_log"],
            dir_strength=vals["dir_strength"],
            dir_green_to_red=vals["dir_green_to_red"],
            paper_blend=vals["paper_blend"],
            paper_gamma=vals["paper_gamma"],
            neg_gamma_scale=vals["neg_gamma_scale"],
            dmin_shadow_floor=vals["dmin_shadow_floor"],
            paper_name=paper_name,
            tone_contrast=vals["tone_contrast"],
            black_lift=vals["black_lift"],
            warmth_b=vals["warmth_b"],
        )

    print(f"[{args.tag}] Loading model for {emulsion_id} (corpus={corpus_stock_id}, process={process}, scanners={[s['scanner_id'] for s in scanners]}) ...")
    model = _load_model_for_emulsion(emulsion_id, emulsion, src_entry)

    scanner_ab_results: list[dict[str, Any]] = []
    ab_renders: dict[str, dict[int, np.ndarray]] = {}
    if args.paper_ab or args.fit:
        print(f"[{args.tag}] Running scanner A/B across {len(scanners)} compatible scanners ...")
        for sc in scanners:
            pn = _scanner_to_paper_name(sc, scanner_sources)
            sc_vec = seed_a.copy()
            if sc.get("mode") == "direct_scan" and "paper_blend" in param_names:
                sc_vec[param_names.index("paper_blend")] = 0.0
            p_sc = _vec_to_params(sc_vec, pn, scanner_cfg=sc)
            ms_sc, rnd_sc = fps._eval_full_res(model, p_sc, scorable, return_renders=True)
            ab_renders[sc["scanner_id"]] = rnd_sc
            agg = fps._agg_metrics(ms_sc, scorable, per_source_weight=True, v560_ref=v560_ref)
            scanner_ab_results.append({
                "scanner_id": sc["scanner_id"],
                "display_name": sc["display_name"],
                "paper_name": pn,
                "mode": sc.get("mode"),
                "per_source": agg,
                "params": asdict(p_sc),
            })
            print(
                f"  scanner={sc['scanner_id']:20s} | pDE={agg['paired_zone_de']:5.2f} evDE={agg['ev_aligned_de']:5.2f} "
                f"cDE={agg['chroma_de']:5.2f} ChrR={agg.get('chroma_ratio', 0):.3f} P02={agg.get('p02_sim', 0):.3f}"
            )
        # Render scanner A/B contact sheet for up to 6 diverse pairs
        ab_pairs = scorable[:: max(1, len(scorable) // 6)][:6]
        ab_rows = []
        for p in ab_pairs:
            pid = p["pair_id"]
            ii = int(p["idx"])
            panels = [("Digital", dig_by_pid[pid])]
            for sc in scanners:
                sid = sc["scanner_id"]
                panels.append((sid[:18], ab_renders[sid][ii]))
            panels.append(("Real Film", film_by_pid[pid]))
            ab_rows.append((f"SCANNER A/B | {pid} | src={fps._short_source(p['source_page'])}", panels))
        ab_sheet_path = sheets_dir / "scanner_ab_strip.jpg"
        fps._make_contact_sheet(ab_rows, ab_sheet_path, panel_h=220, target_w=270, quality=90, subsampling=0)
        print(f"  Saved scanner A/B strip: {ab_sheet_path}")

    best_scanner_id = default_scanner_id
    if scanner_ab_results:
        best_scanner_id = min(
            scanner_ab_results,
            key=lambda r: float(r["per_source"]["ev_aligned_de"]) * 0.55 + float(r["per_source"]["paired_zone_de"]) * 0.45,
        )["scanner_id"]
    best_sc = next((s for s in scanners if s["scanner_id"] == best_scanner_id), scanners[0])
    win_paper_name = _scanner_to_paper_name(best_sc, scanner_sources)

    fit_payload: dict[str, Any] = {}
    if args.fit:
        print(f"[{args.tag}] Fitting {emulsion_id} on scanner={best_scanner_id} ({win_paper_name}) ...")
        # Build packed batch evaluator
        weights = fps._compute_weights(scorable, True)
        f_zones, f_p02, f_p98, f_chr, slices, chunks = [], [], [], [], [], []
        cur = 0
        for p in scorable:
            dig = np.load(p["cache"]["digital_lin_rec2020_npy"]).astype(np.float32)
            film = _load_png(p["cache"]["film_srgb_u8_png"])
            dc, fc, _ = center_crop_match_aspect(dig, film)
            th, tw = dc.shape[:2]
            sc = min(1.0, float(args.opt_max_edge) / max(tw, th))
            gw, gh = max(24, int(round(tw * sc))), max(24, int(round(th * sc)))
            ds = cv2.resize(dc, (gw, gh), interpolation=cv2.INTER_AREA).reshape(-1, 3)
            fs = cv2.resize(fc, (gw, gh), interpolation=cv2.INTER_AREA)
            flab = srgb_u8_to_lab(fs)
            flum = (fs.astype(np.float32) / 255.0) @ _LUMA_W
            p02_f, p98_f = np.percentile(flum, [2.0, 98.0])
            f_zones.append(paired_zone_lab(flab))
            f_p02.append(float(p02_f))
            f_p98.append(float(p98_f))
            f_chr.append(float(np.hypot(flab[..., 1], flab[..., 2]).mean()))
            chunks.append(np.ascontiguousarray(ds, dtype=np.float32))
            slices.append((cur, cur + ds.shape[0]))
            cur += ds.shape[0]
        packed_rgb = np.concatenate(chunks, axis=0)
        fz_arr = np.stack(f_zones, axis=0)
        fp02_arr = np.array(f_p02, dtype=np.float64)
        fchr_arr = np.array(f_chr, dtype=np.float64)

        def _obj(x: np.ndarray, indices: np.ndarray) -> float:
            xc = np.clip(x, lo_a, hi_a)
            out_x = x - xc
            box_pen = 500.0 * float(np.sum(out_x * out_x))
            p = _vec_to_params(xc, win_paper_name)
            out_lin = np.clip(np.nan_to_num(model.apply_linear_rec2020(packed_rgb, p, return_linear=True, backend="wgpu"), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            out_srgb = fps._lin_to_srgb_f32(out_lin)
            lum_all = out_srgb @ _LUMA_W
            lab_all = srgb_u8_to_lab((out_srgb * 255.0).reshape(1, -1, 3)).reshape(-1, 3)
            chr_all = np.hypot(lab_all[:, 1], lab_all[:, 2])
            m = len(indices)
            w_sub = weights[indices]
            w_sum = float(np.sum(w_sub))
            t_lin_bins = np.empty((m, 10, 3), dtype=np.float32)
            p02_s = np.empty(m, dtype=np.float64)
            p98_s = np.empty(m, dtype=np.float64)
            chr_r = np.empty(m, dtype=np.float64)
            for k, idx in enumerate(indices):
                ii = int(idx)
                s0, s1 = slices[ii]
                li = lum_all[s0:s1]
                order = np.argsort(li)
                slum = li[order]
                n = slum.shape[0]
                p02_s[k] = float(slum[min(n - 1, int(0.02 * (n - 1)))])
                p98_s[k] = float(slum[min(n - 1, int(0.98 * (n - 1)))])
                chr_r[k] = float(np.mean(chr_all[s0:s1])) / max(fchr_arr[ii], 1e-6)
                slin = out_lin[s0:s1][order]
                for b in range(10):
                    lo_b, hi_b = (b * n) // 10, max((b * n) // 10 + 1, ((b + 1) * n) // 10)
                    t_lin_bins[k, b] = np.median(slin[lo_b:hi_b], axis=0)
            tz = srgb_u8_to_lab((fps._lin_to_srgb_f32(t_lin_bins) * 255.0).reshape(1, -1, 3)).reshape(m, 10, 3)
            fz = fz_arr[indices]
            p_des = delta_e_2000(fz, tz).mean(axis=1).astype(np.float64)
            c_des = np.hypot(tz[:, :, 1] - fz[:, :, 1], tz[:, :, 2] - fz[:, :, 2]).mean(axis=1).astype(np.float64)
            scaled = fps._lin_to_srgb_f32(t_lin_bins[None, ...] * (np.float32(2.0) ** _EV_GRID)[:, None, None, None])
            ev_labs = srgb_u8_to_lab((scaled * 255.0).reshape(len(_EV_GRID), -1, 3)).reshape(len(_EV_GRID), m, 10, 3)
            ev_des = delta_e_2000(np.broadcast_to(fz[None, ...], ev_labs.shape), ev_labs).mean(axis=2).min(axis=0).astype(np.float64)
            cr = float(np.sum(w_sub * chr_r) / w_sum)
            p02_pen = float(np.sum(w_sub * np.maximum(0.0, p02_s - fp02_arr[indices] - 0.015) * 100.0) / w_sum)
            con_pen = float(np.sum(w_sub * np.maximum(0.0, 0.80 - (p98_s - p02_s)) * 100.0) / w_sum)
            z = (xc - seed_a) / sig_a
            return (
                0.55 * float(np.sum(w_sub * ev_des) / w_sum)
                + 0.45 * float(np.sum(w_sub * p_des) / w_sum)
                + 0.30 * float(np.sum(w_sub * c_des) / w_sum)
                + 6.0 * max(0.0, 0.95 - cr)
                + 4.0 * max(0.0, cr - 1.08)
                + 0.15 * p02_pen
                + 0.10 * con_pen
                + L2_WEIGHT * float(np.mean(z * z))
                + box_pen
            )

        all_idx = np.arange(len(scorable), dtype=np.intp)
        bounds = list(zip(lo_a.tolist(), hi_a.tolist()))
        t_f0 = time.perf_counter()
        res = minimize(
            lambda x: _obj(x, all_idx),
            np.clip(seed_a, lo_a, hi_a),
            method="Powell",
            bounds=bounds,
            options={"xtol": 2e-2, "ftol": 2e-2, "maxiter": args.maxiter, "maxfev": args.maxfev},
        )
        x_fit = np.clip(res.x, lo_a, hi_a)
        fit_params = _vec_to_params(x_fit, win_paper_name)
        fit_runtime = round(time.perf_counter() - t_f0, 2)

        # Grouped-by-source LOOCV
        source_pages = sorted({p["source_page"] for p in scorable})
        loocv_by_pid: dict[str, dict[str, Any]] = {}
        folds = []
        for fi, sp in enumerate(source_pages):
            hold_pos = [i for i, p in enumerate(scorable) if p["source_page"] == sp]
            train_pos = np.array([i for i, p in enumerate(scorable) if p["source_page"] != sp], dtype=np.intp)
            hold_pairs = [scorable[i] for i in hold_pos]
            if len(train_pos) == 0:
                continue
            rf = minimize(
                lambda x: _obj(x, train_pos),
                np.clip(seed_a, lo_a, hi_a),
                method="Powell",
                bounds=bounds,
                options={"xtol": 2e-2, "ftol": 2e-2, "maxiter": args.loocv_maxiter, "maxfev": args.loocv_maxfev},
            )
            p_fold = _vec_to_params(np.clip(rf.x, lo_a, hi_a), win_paper_name)
            hms, _ = fps._eval_full_res(model, p_fold, hold_pairs, return_renders=False)
            for hp, hm in zip(hold_pairs, hms):
                loocv_by_pid[hp["pair_id"]] = hm
            folds.append({
                "fold": fi + 1,
                "source_page": sp,
                "held_out_count": len(hold_pairs),
                "held_out_paired_zone_de": round(float(np.mean([m["paired_zone_de"] for m in hms])), 3),
                "held_out_v560_paired_zone_de": round(float(np.mean([hp["sim"]["paired_zone_de"] for hp in hold_pairs])), 3),
                "params": asdict(p_fold),
            })

        # Render full-res fit for all pairs & save contact sheets
        ms_fit_all, rnd_fit_all = fps._eval_full_res(model, fit_params, all_pairs, return_renders=True)
        pair_records = []
        for p, mf in zip(all_pairs, ms_fit_all):
            pid = p["pair_id"]
            cdir = Path(p["cache"]["digital_lin_rec2020_npy"]).parent
            pf_png = cdir / f"{args.tag}_fit_srgb_u8.png"
            pf_jpg = cdir / f"{args.tag}_fit_disp.jpg"
            fps._save_png_rgb(rnd_fit_all[int(p["idx"])], pf_png)
            fps._save_disp_jpg(rnd_fit_all[int(p["idx"])], pf_jpg, max_edge=960)
            usable = bool(p.get("usable_for_scoring"))
            v560_m = p["sim"] if usable else p["diagnostic_raw_metrics_if_unusable"]["sim"]
            dig_m = p["digital"] if usable else p["diagnostic_raw_metrics_if_unusable"]["digital"]
            cache_m = dict(p["cache"])
            cache_m[f"{args.tag}_fit_srgb_u8_png"] = str(pf_png)
            cache_m[f"{args.tag}_fit_disp_jpg"] = str(pf_jpg)
            pair_records.append({
                "idx": int(p["idx"]),
                "pair_id": pid,
                "scene": p.get("scene", ""),
                "scene_bucket": p.get("scene_bucket", []),
                "source_page": p.get("source_page", ""),
                "qa_status": p.get("qa_status", ""),
                "qa_group": p.get("qa_group", "clean"),
                "flags": p.get("flags", []),
                "usable_for_scoring": usable,
                "cache": cache_m,
                "digital": dig_m,
                "v560": v560_m,
                "fit": mf,
                "loocv": loocv_by_pid.get(pid),
                "delta_fit_vs_v560": round(float(mf["paired_zone_de"]) - float(v560_m["paired_zone_de"]), 3),
            })

        # Contact sheets ordered BEST -> WORST by fit pDE
        sc_recs = sorted([r for r in pair_records if r["usable_for_scoring"]], key=lambda r: r["fit"]["paired_zone_de"])
        sheet_paths = []
        for si in range(0, len(sc_recs), 6):
            chunk = sc_recs[si : si + 6]
            rows = []
            for r in chunk:
                pid = r["pair_id"]
                panels = [
                    ("Digital", dig_by_pid[pid]),
                    (f"v5.6.0 {r['v560']['paired_zone_de']:.1f}", v560_by_pid[pid]),
                    (f"Fit {r['fit']['paired_zone_de']:.1f}", rnd_fit_all[r["idx"]]),
                    ("Real Film", film_by_pid[pid]),
                ]
                rows.append((f"{pid} | Δ={r['delta_fit_vs_v560']:+.2f} | src={fps._short_source(r['source_page'])}", panels))
            sp_out = sheets_dir / f"fit_sheet_{si // 6 + 1:02d}.jpg"
            fps._make_contact_sheet(rows, sp_out, panel_h=230, target_w=290, quality=90, subsampling=0)
            sheet_paths.append(str(sp_out))

        ms_sc = [r["fit"] for r in sc_recs]
        ms_cv = [loocv_by_pid[r["pair_id"]] for r in sc_recs if r["pair_id"] in loocv_by_pid]
        ps_sc = [next(p for p in scorable if p["pair_id"] == r["pair_id"]) for r in sc_recs]
        vrefs = [r["v560"] for r in sc_recs]
        fit_payload = {
            "winning_scanner_id": best_scanner_id,
            "winning_paper_name": win_paper_name,
            "fitted_params": asdict(fit_params),
            "fit_runtime_s": fit_runtime,
            "fit_obj": round(float(res.fun), 4),
            "summary": {
                "per_source": {
                    "v560": fps._agg_metrics(vrefs, ps_sc, per_source_weight=True),
                    "fit": fps._agg_metrics(ms_sc, ps_sc, per_source_weight=True, v560_ref=vrefs),
                    "loocv": fps._agg_metrics(ms_cv, ps_sc, per_source_weight=True, v560_ref=vrefs) if len(ms_cv) == len(ps_sc) else {},
                },
                "unweighted": {
                    "v560": fps._agg_metrics(vrefs, ps_sc, weighted=False),
                    "fit": fps._agg_metrics(ms_sc, ps_sc, weighted=False, v560_ref=vrefs),
                    "loocv": fps._agg_metrics(ms_cv, ps_sc, weighted=False, v560_ref=vrefs) if len(ms_cv) == len(ps_sc) else {},
                },
            },
            "loocv_folds": folds,
            "fit_sheets": sheet_paths,
            "pairs": pair_records,
        }

        if args.write_json:
            em_path = EMULSIONS_DIR / f"{emulsion_id}.json"
            em_out = _load_json(em_path)
            em_out["default_scanner"] = best_scanner_id
            em_out["calibrated"] = True
            em_out["physics_params"] = {k: round(float(getattr(fit_params, k)), 4) for k in param_names if hasattr(fit_params, k)}
            _save_json(em_out, em_path)
            print(f"  Persisted calibrated params -> {em_path}")

    results = {
        "schema_version": 2,
        "tag": args.tag,
        "emulsion_id": emulsion_id,
        "stock_id": corpus_stock_id,
        "process": process,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "param_specs": [{"name": s[0], "lo": s[1], "hi": s[2], "seed": s[3], "sigma": s[4]} for s in specs],
        "counts": baseline["counts"],
        "scanner_ab": scanner_ab_results,
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        **fit_payload,
    }
    res_path = out_dir / f"{args.tag}_results.json"
    _save_json(results, res_path)
    print(f"[{args.tag}] Saved results -> {res_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Reusable per-stock emulsion calibration & QA CLI.")
    ap.add_argument("--emulsion-id", default=None, help="Generic emulsion_id matching src/bromidelab/data/emulsions/<id>.json")
    ap.add_argument("--stock-id", default=None, help="Optional corpus stock_id alias resolved via tools/bench/calibration_sources.json")
    ap.add_argument("--tag", default="v1", help="Run tag for output JSON and sheets directory")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: .bench/<emulsion_id>_cal, falling back to existing .bench/<corpus_stock_id>_cal)")
    ap.add_argument("--qa-overrides", default=None, help="QA overrides JSON (default: auto-loads .bench/tier1_qa/qa_overrides_all.json if present)")
    ap.add_argument("--sheets-dir", default=None, help="Optional override for contact sheets directory")
    ap.add_argument("--cache-only", action="store_true", help="Cache decoded pairs + v5.6.0 baseline + QA sheets (no physics import)")
    ap.add_argument("--fit", action="store_true", help="Run grouped-by-source weighted fit + LOOCV")
    ap.add_argument("--paper-ab", action="store_true", help="Run compatible scanner A/B matrix")
    ap.add_argument("--params-override", default=None, help="JSON file or inline JSON dict overriding seed params")
    ap.add_argument("--floors-json", default=None, help="JSON file mapping param name -> [lo, hi, seed?, sigma?]")
    ap.add_argument("--write-json", action="store_true", help="Persist fitted params into src/bromidelab/data/emulsions/<emulsion_id>.json")
    ap.add_argument("--opt-max-edge", type=int, default=96)
    ap.add_argument("--maxfev", type=int, default=320)
    ap.add_argument("--maxiter", type=int, default=5)
    ap.add_argument("--loocv-maxfev", type=int, default=220)
    ap.add_argument("--loocv-maxiter", type=int, default=4)
    args = ap.parse_args()

    emulsion_id, src_entry = _resolve_emulsion_id(args.emulsion_id, args.stock_id)
    args.emulsion_id = emulsion_id
    args.src_entry = src_entry
    corpus_stock_id = src_entry["corpus_stock_id"]
    out_dir = _resolve_out_dir(args.out_dir, emulsion_id, corpus_stock_id)
    qa_ov_path = Path(args.qa_overrides) if args.qa_overrides else None
    if args.cache_only:
        return run_cache_only(corpus_stock_id, out_dir, emulsion_id=emulsion_id, qa_overrides_path=qa_ov_path)
    if args.fit or args.paper_ab:
        return run_fit_and_ab(args)
    ap.error("Specify at least one of --cache-only, --paper-ab, or --fit")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
