#!/usr/bin/env python3
"""Rerunnable, datasheet-prior-regularized film stock tuning pipeline.

Optimizes compact bounded photochemical parameters per eligible film stock
using fast CPU LUT evaluations on cached linear frames, grouped leave-one-scene-
out cross-validation (LOOCV), L2 regularization toward baseline / datasheet
curve slope priors, and an outer verification gate on real `wgpu` `render_job`
plus `Film-Base` -6..+4 EV DR wedge invariants.

Outputs ONLY changed `<stock_id>.json` candidate files into `--out-dir`
(default `.bench/candidates/<utc_stamp>`, updating `.bench/candidates/latest`)
along with `summary.json`, `diff_report.html`, and per-stock 4-panel VLM Judge
sheets in `<out_dir>/vlm_sheets/<stock_id>.jpg`.

Apply validated candidates atomically with backup:
  uv run python tools/bench/tune_film_stocks.py --apply .bench/candidates/latest
  uv run python tools/bench/tune_film_stocks.py --apply .bench/candidates/latest --stock kodak_gold_200

Run tuning:
  uv run python tools/bench/tune_film_stocks.py --stock kodak_gold_200 --open
  uv run python tools/bench/tune_film_stocks.py --min-pairs 3
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import html
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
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

from bromidelab import models
from bromidelab.adapters.codec import PillowCodec
from bromidelab.adapters.decoder import decode_image
from bromidelab.adapters.denoiser import make_denoiser
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.models import EditParams, FilmStockSpec, get_stock_spec
from bromidelab.pipeline import fast_lut, kernels
from bromidelab.pipeline.runner import analyze_full_frame
from suite_color_deviation import delta_e_2000, srgb_u8_to_lab
from suite_film_sim import (
    DEFAULT_MANIFEST,
    DEFAULT_STOCKS_DIR,
    RAW_EXTENSIONS,
    _srgb_u8_to_linear,
    compute_film_metrics,
    evaluate_film_base_dr_wedge,
    fetch_asset,
    load_rgb_u8,
    make_triptych_b64,
    materialize_cropped_digital,
    optimize_linear_ev_alignment,
    paired_zone_lab,
    render_digital_with_stock,
)

DEFAULT_DATASHEETS_DIR = REPO_ROOT / ".bench" / "corpus" / "film_datasheets"
CANDIDATES_ROOT = REPO_ROOT / ".bench" / "candidates"
HISTORY_ROOT = REPO_ROOT / ".bench" / "history"
HAS_SCIPY = importlib.util.find_spec("scipy") is not None

# Map BromideLab stock_id -> OwlMightyCh/film-scan-calibration datasheet filename prefix (14 stocks)
DATASHEET_MAP: dict[str, str] = {
    "kodak_gold_200": "Gold200",
    "kodak_portra_160": "Portra160",
    "kodak_portra_400": "Portra400",
    "kodak_portra_800": "Portra800",
    "kodak_ultramax_400": "Ultramax400",
    "kodak_ektar_100": "Ektar100",
    "fujifilm_pro_400h": "Pro400H",
    "fujifilm_superia_400": "SuperiaPremium400",
    "fujifilm_provia_100f": "Provia100F",
    "fujifilm_velvia_50": "Velvia50",
    "kodak_ektachrome_e100": "EktachromeE100",
    "kodak_vision3_500t": "V3500T",
    "fujifilm_c200": "Fujifilm200",
    "cinestill_50d": "Vision3_50D",
}

# Parameter specs: (name, lo, hi, init_step, is_color_only)
PARAM_SPECS: list[tuple[str, float, float, float, bool]] = [
    ("mid_lift", -0.08, 0.08, 0.025, False),
    ("toe_lift", -0.06, 0.06, 0.020, False),
    ("hi_lift", -0.06, 0.06, 0.020, False),
    ("white_pt", -0.06, 0.04, 0.015, False),
    ("saturation_boost", -0.22, 0.22, 0.06, True),
    ("native_wb_shift_k", -220.0, 220.0, 60.0, True),
    ("native_tint_shift", -12.0, 12.0, 3.5, True),
    ("shadows_strength", -0.03, 0.05, 0.012, True),
    ("midtones_strength", -0.03, 0.05, 0.012, True),
    ("highlights_strength", -0.03, 0.05, 0.012, True),
    ("hue_rot_red_rad", -0.08, 0.08, 0.025, True),
    ("hue_rot_green_rad", -0.08, 0.08, 0.025, True),
    ("hue_rot_blue_rad", -0.08, 0.08, 0.025, True),
]


def _utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _open_html(path: Path) -> None:
    try:
        if sys.platform == "darwin":
            res = subprocess.run(["open", "-a", "Google Chrome", str(path)], check=False)
            if res.returncode == 0:
                return
        webbrowser.open(path.resolve().as_uri())
    except OSError as exc:
        print(f"[WARN] Could not open {path}: {exc}")


def _clear_fast_lut_caches() -> None:
    """Ensure candidate FilmStockSpec tweaks never hit stale curve or LUT cache entries."""
    kernels.clear_stock_curve_cache()
    fast_lut.clear_lut_caches()


def _clear_backend_lut_cache(backend: WgpuRenderBackend | None) -> None:
    if backend is None or not hasattr(backend, "_lut_pairs"):
        return
    lock = getattr(backend, "_lock", None)

    def _clear() -> None:
        while backend._lut_pairs:
            _, (b1, b3) = backend._lut_pairs.popitem(last=False)
            if hasattr(backend, "_destroy_or_defer_locked"):
                backend._destroy_or_defer_locked(b1)
                backend._destroy_or_defer_locked(b3)

    if lock is not None:
        with lock:
            _clear()
    else:
        _clear()


def _extract_density_channels(curves: dict[str, Any], expected_len: int) -> list[np.ndarray]:
    ch_vals: list[np.ndarray] = []
    # Real OwlMightyCh/film-scan-calibration nested dicts
    for container_key in ("statusM_density", "statusA_density", "density"):
        sub = curves.get(container_key)
        if isinstance(sub, dict):
            for ch in ("R", "G", "B", "r", "g", "b"):
                arr = sub.get(ch)
                if isinstance(arr, list) and len(arr) == expected_len and len(arr) > 4:
                    ch_vals.append(np.asarray(arr, dtype=np.float64))
            if ch_vals:
                return ch_vals
    # Flat fallback keys
    for k in ("red", "green", "blue", "R", "G", "B", "y"):
        arr = curves.get(k)
        if isinstance(arr, list) and len(arr) == expected_len and len(arr) > 4:
            ch_vals.append(np.asarray(arr, dtype=np.float64))
    return ch_vals


def load_datasheet_prior(stock_id: str, datasheets_dir: Path) -> dict[str, Any] | None:
    prefix = DATASHEET_MAP.get(stock_id)
    if not prefix:
        return None
    path = datasheets_dir / "data" / "films" / f"{prefix}_datasheet_curves.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        curves = data.get("char_curves", {})
        log_e = np.asarray(curves.get("log_exposure", []), dtype=np.float64)
        ch_vals = _extract_density_channels(curves, len(log_e))
        if len(log_e) < 5 or not ch_vals:
            return {"prefix": prefix, "source": data.get("source", str(path.name)), "mid_slope": None}
        mean_d = np.mean(ch_vals, axis=0)
        finite = np.isfinite(log_e) & np.isfinite(mean_d)
        lx, dy = log_e[finite], mean_d[finite]
        if len(lx) < 5:
            return {"prefix": prefix, "source": data.get("source", str(path.name)), "mid_slope": None}
        i0, i1 = int(len(lx) * 0.3), int(len(lx) * 0.7)
        dx = float(lx[i1] - lx[i0])
        mid_slope = abs(float((dy[i1] - dy[i0]) / dx)) if abs(dx) > 1e-6 else None
        return {
            "prefix": prefix,
            "source": data.get("source", str(path.name)),
            "mid_slope": round(mid_slope, 3) if mid_slope is not None else None,
        }
    except Exception:
        return None


def _tone_curve_mid_slope(nodes: list[tuple[float, float]] | list[list[float]]) -> float:
    xs = np.asarray([float(p[0]) for p in nodes], dtype=np.float64)
    ys = np.asarray([float(p[1]) for p in nodes], dtype=np.float64)
    y_lo = float(np.interp(0.25, xs, ys))
    y_hi = float(np.interp(0.75, xs, ys))
    return (y_hi - y_lo) / 0.50


def _shift_tone_curve_nodes(
    base_nodes: list[tuple[float, float]] | list[list[float]],
    *,
    mid_lift: float,
    toe_lift: float,
    hi_lift: float,
    white_pt_delta: float,
    lock_white_pt: bool = False,
) -> list[list[float]]:
    out: list[list[float]] = []
    prev_y = 0.0
    for idx, (x, y) in enumerate(base_nodes):
        xf = float(x)
        yf = float(y)
        w_toe = float(np.exp(-((xf - 0.175) / 0.14) ** 2)) if xf <= 0.50 else 0.0
        w_mid = float(np.exp(-((xf - 0.50) / 0.22) ** 2))
        w_hi = float(np.exp(-((xf - 0.825) / 0.14) ** 2)) if xf >= 0.45 else 0.0
        if xf >= 0.999:
            ny = 1.0 if lock_white_pt else max(0.90, min(1.0, yf + white_pt_delta))
        else:
            ny = yf + toe_lift * w_toe + mid_lift * w_mid + hi_lift * w_hi
            ny = max(0.0, min(1.0, ny))
        if idx > 0:
            ny = max(prev_y + 1e-4 if prev_y < 0.999 else 1.0, ny)
        ny = max(0.0, min(1.0, ny))
        prev_y = ny
        out.append([round(xf, 4), round(ny, 4)])
    return out


def apply_param_delta_to_spec_dict(
    base_dict: dict[str, Any],
    param_names: list[str],
    vec: np.ndarray,
    *,
    extra_hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    d = copy.deepcopy(base_dict)
    vals = {name: float(val) for name, val in zip(param_names, vec)}
    lock_wp = str(base_dict.get("stock_id", "")) == "neutral"
    d["tone_curve_nodes"] = _shift_tone_curve_nodes(
        base_dict["tone_curve_nodes"],
        mid_lift=vals.get("mid_lift", 0.0),
        toe_lift=vals.get("toe_lift", 0.0),
        hi_lift=vals.get("hi_lift", 0.0),
        white_pt_delta=vals.get("white_pt", 0.0),
        lock_white_pt=lock_wp,
    )
    if "saturation_boost" in vals:
        d["saturation_boost"] = round(max(0.0, min(2.0, float(base_dict["saturation_boost"]) + vals["saturation_boost"])), 4)
    if "native_wb_shift_k" in vals:
        d["native_wb_shift_k"] = round(max(-1200.0, min(1200.0, float(base_dict["native_wb_shift_k"]) + vals["native_wb_shift_k"])), 2)
    if "native_tint_shift" in vals:
        d["native_tint_shift"] = round(max(-40.0, min(40.0, float(base_dict["native_tint_shift"]) + vals["native_tint_shift"])), 3)
    for k in ("shadows_strength", "midtones_strength", "highlights_strength"):
        if k in vals:
            d[k] = round(max(0.0, min(0.25, float(base_dict[k]) + vals[k])), 4)
    for k in ("hue_rot_red_rad", "hue_rot_green_rad", "hue_rot_blue_rad"):
        if k in vals:
            d[k] = round(max(-0.6, min(0.6, float(base_dict[k]) + vals[k])), 4)

    # Optional VLM-hinted chroma_band_scale deltas (keys: "chroma:<band>")
    chroma_bands = dict(base_dict.get("chroma_band_scale", {}))
    changed_chroma = False
    for k, dv in vals.items():
        if k.startswith("chroma:"):
            band = k.split(":", 1)[1]
            chroma_bands[band] = round(max(0.1, min(2.5, float(chroma_bands.get(band, 1.0)) + dv)), 4)
            changed_chroma = True
    if changed_chroma:
        d["chroma_band_scale"] = chroma_bands

    # Optional VLM-hinted channel_mix_matrix static override or element deltas
    if extra_hints and "channel_mix_matrix" in extra_hints:
        d["channel_mix_matrix"] = extra_hints["channel_mix_matrix"]
    return d


def _build_edits_for_spec(spec: FilmStockSpec) -> EditParams:
    return EditParams(
        stock_id=spec.stock_id,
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


def _eval_fast_pair_loss(
    lin_rec2020_small: np.ndarray,
    film_zones: np.ndarray,
    spec: FilmStockSpec,
    edits: EditParams,
    *,
    target_ev_weight: float = 0.5,
) -> tuple[float, float, float]:
    """Return (objective_loss, paired_zone_de, ev_aligned_de)."""
    _clear_fast_lut_caches()
    wb_gains = kernels.compute_wb_exposure_gains(spec, edits)
    lin_wb = lin_rec2020_small * wb_gains
    sim_u8 = fast_lut.fast_film_sim(lin_wb, spec, edits, film_base_w=0.0)
    t_zones = paired_zone_lab(srgb_u8_to_lab(sim_u8))
    paired_de = float(delta_e_2000(film_zones, t_zones).mean())
    chroma_de = float(np.hypot(t_zones[:, 1] - film_zones[:, 1], t_zones[:, 2] - film_zones[:, 2]).mean())
    if target_ev_weight > 0.0:
        t_lin = _srgb_u8_to_linear(sim_u8)
        ev_de, _, _ = optimize_linear_ev_alignment(t_lin, film_zones, lo=-2.5, hi=2.5)
    else:
        ev_de = paired_de
    loss = (1.0 - target_ev_weight) * paired_de + target_ev_weight * ev_de + 0.1 * chroma_de
    return loss, paired_de, ev_de


def _u_to_x(u: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    lo = np.asarray([b[0] for b in bounds], dtype=np.float64)
    hi = np.asarray([b[1] for b in bounds], dtype=np.float64)
    return lo + 0.5 * (u + 1.0) * (hi - lo)


def _x_to_u(x: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    lo = np.asarray([b[0] for b in bounds], dtype=np.float64)
    hi = np.asarray([b[1] for b in bounds], dtype=np.float64)
    span = np.maximum(1e-12, hi - lo)
    return np.clip(2.0 * (x - lo) / span - 1.0, -1.0, 1.0)


def _optimize_vector(
    objective: Any,
    bounds: list[tuple[float, float]],
    init_steps: list[float],
    x_init: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    n = len(bounds)
    x0 = np.zeros(n, dtype=np.float64) if x_init is None else np.clip(x_init, [b[0] for b in bounds], [b[1] for b in bounds])
    u0 = _x_to_u(x0, bounds)
    norm_bounds = [(-1.0, 1.0)] * n

    def _u_obj(u: np.ndarray) -> float:
        return float(objective(_u_to_x(u, bounds)))

    best_u = u0.copy()
    best_f = _u_obj(u0)

    if HAS_SCIPY:
        from scipy.optimize import minimize

        res = minimize(
            _u_obj,
            u0,
            method="Powell",
            bounds=norm_bounds,
            options={"maxiter": 12, "maxfev": 450, "xtol": 0.02, "ftol": 0.015},
        )
        cand_u = np.clip(res.x, -1.0, 1.0)
        cand_f = _u_obj(cand_u)
        if cand_f < best_f:
            return _u_to_x(cand_u, bounds), cand_f
        return _u_to_x(best_u, bounds), best_f

    # Pure-NumPy shrinking-step coordinate search fallback in normalized u space
    steps = np.asarray(
        [max(0.05, 2.0 * st / max(1e-9, hi - lo)) for st, (lo, hi) in zip(init_steps, bounds)],
        dtype=np.float64,
    )
    u = u0.copy()
    for _ in range(5):
        improved = False
        for i in range(n):
            for sign in (-1.0, 1.0):
                cand = u.copy()
                cand[i] = float(np.clip(u[i] + sign * steps[i], -1.0, 1.0))
                if cand[i] == u[i]:
                    continue
                val = _u_obj(cand)
                if val + 1e-4 < best_f:
                    best_f = val
                    best_u = cand.copy()
                    u = cand
                    improved = True
        if not improved:
            steps *= 0.5
    return _u_to_x(best_u, bounds), best_f


def _reg_penalty(
    vec: np.ndarray,
    bounds: list[tuple[float, float]],
    reg_weight: float,
    *,
    cand_nodes: list[list[float]] | None = None,
    base_mid_slope: float | None = None,
    prior: dict[str, Any] | None = None,
) -> float:
    total = 0.0
    for val, (lo, hi) in zip(vec, bounds):
        scale = max(1e-6, 0.5 * (hi - lo))
        total += (val / scale) ** 2
    penalty = reg_weight * (total / max(1.0, float(len(bounds)) * 0.5))

    # Datasheet mid-curve slope prior regularization when available
    if prior and prior.get("mid_slope") is not None and cand_nodes is not None and base_mid_slope is not None:
        # Compare candidate slope drift against baseline slope; datasheet mid_slope anchors expected contrast scale
        cand_slope = _tone_curve_mid_slope(cand_nodes)
        ds_slope = float(prior["mid_slope"])
        target_slope = base_mid_slope if ds_slope <= 0.0 else 0.85 * base_mid_slope + 0.15 * min(1.8, max(0.45, ds_slope / 0.85))
        slope_dev = (cand_slope - target_slope) / max(0.25, abs(target_slope))
        penalty += 0.6 * reg_weight * (slope_dev ** 2)
    return penalty


def _apply_candidates(candidate_dir: Path, stocks_dir: Path, only_stocks: set[str]) -> int:
    if not candidate_dir.is_dir():
        print(f"[ERROR] Candidate directory not found: {candidate_dir}")
        return 1
    files = sorted(p for p in candidate_dir.glob("*.json") if p.name not in ("summary.json", "_defaults.json"))
    if only_stocks:
        files = [p for p in files if p.stem in only_stocks]
    if not files:
        print(f"[INFO] No changed candidate stock JSONs to apply in {candidate_dir}")
        return 0

    backup_dir = HISTORY_ROOT / f"stocks_{_utc_stamp()}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    applied = []
    for src in files:
        data = json.loads(src.read_text(encoding="utf-8"))
        # Validate FULL dict via Pydantic FilmStockSpec (includes schema_version and film_base_overrides)
        spec = FilmStockSpec.model_validate(data)
        if spec.stock_id != src.stem:
            print(f"[ERROR] {src.name}: stock_id {spec.stock_id!r} != filename stem {src.stem!r}")
            return 1
        dst = stocks_dir / src.name
        if dst.is_file():
            shutil.copy2(dst, backup_dir / dst.name)
        tmp = dst.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, dst)
        applied.append(src.name)

    print(f"Applied {len(applied)} stock JSON(s) to {stocks_dir} (backup: {backup_dir}): {', '.join(applied)}")
    return 0


def _select_vlm_rows(
    prepared: list[dict[str, Any]],
    base_metrics: list[dict[str, Any]],
    cand_metrics: list[dict[str, Any]],
    base_rgbs: list[np.ndarray],
    cand_rgbs: list[np.ndarray],
) -> list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]]:
    """Select Best, Worst, and up to 2 diverse scene_bucket rows (deduplicated)."""
    n = len(prepared)
    if n == 0:
        return []
    indices_by_de = sorted(range(n), key=lambda i: cand_metrics[i]["paired_zone_de"])
    chosen: list[tuple[int, str]] = [(indices_by_de[0], "Best")]
    used = {indices_by_de[0]}
    if indices_by_de[-1] not in used:
        chosen.append((indices_by_de[-1], "Worst"))
        used.add(indices_by_de[-1])

    seen_buckets: set[str] = set()
    for i in used:
        seen_buckets.update(prepared[i]["pair"].get("scene_bucket", []))

    extra_added = 0
    for i in range(n):
        if extra_added >= 2:
            break
        if i in used:
            continue
        buckets = set(prepared[i]["pair"].get("scene_bucket", []))
        if buckets - seen_buckets:
            chosen.append((i, f"Bucket: {next(iter(buckets - seen_buckets))}"))
            used.add(i)
            seen_buckets.update(buckets)
            extra_added += 1
    for i in range(n):
        if extra_added >= 2:
            break
        if i not in used:
            chosen.append((i, "Sample"))
            used.add(i)
            extra_added += 1

    return [
        (tag, prepared[i], base_metrics[i], cand_metrics[i], base_rgbs[i], cand_rgbs[i])
        for i, tag in chosen
    ]


def _write_vlm_judge_sheet(
    out_path: Path,
    stock_id: str,
    display_name: str,
    accepted: bool,
    reason: str,
    rows: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]],
    panel_h: int = 240,
) -> None:
    """Emit crisp 4-panel JPEG: Digital Input | Baseline Sim | Candidate Sim | Real Film Scan."""
    if not rows:
        return
    rendered_rows: list[np.ndarray] = []
    max_w = 0
    for tag, it, bm, cm, b_rgb, c_rgb in rows:
        panels: list[np.ndarray] = []
        for label, img in (
            ("Digital Input", it["dig_rgb"]),
            ("Baseline Sim", b_rgb),
            ("Candidate Sim", c_rgb),
            ("Real Film Scan", it["film_rgb"]),
        ):
            h, w = img.shape[:2]
            pw = max(96, int(round(w * (panel_h / max(1, h)))))
            rs = cv2.resize(img, (pw, panel_h), interpolation=cv2.INTER_AREA if h > panel_h else cv2.INTER_LINEAR)
            bar = np.full((24, pw, 3), (24, 24, 28), dtype=np.uint8)
            cv2.putText(bar, label, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (238, 238, 242), 1, cv2.LINE_AA)
            panels.append(np.vstack([bar, rs]))
        sep = np.full((panel_h + 24, 4, 3), (62, 62, 70), dtype=np.uint8)
        row_img = np.hstack([panels[0], sep, panels[1], sep, panels[2], sep, panels[3]])
        dp = cm["paired_zone_de"] - bm["paired_zone_de"]
        dev = cm["ev_aligned_de"] - bm["ev_aligned_de"]
        hdr = np.full((28, row_img.shape[1], 3), (36, 38, 46), dtype=np.uint8)
        row_text = (
            f"{tag} | {it['pair']['pair_id']} | "
            f"pDE00: {bm['paired_zone_de']:.2f} -> {cm['paired_zone_de']:.2f} ({dp:+.2f}) | "
            f"evDE00: {bm['ev_aligned_de']:.2f} -> {cm['ev_aligned_de']:.2f} ({dev:+.2f}) | "
            f"chromaDE: {bm['chroma_de']:.2f} -> {cm['chroma_de']:.2f} | "
            f"dL/da/db: {cm['dL']:+.1f}/{cm['da']:+.1f}/{cm['db']:+.1f}"
        )
        cv2.putText(hdr, row_text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 248), 1, cv2.LINE_AA)
        full_row = np.vstack([hdr, row_img])
        max_w = max(max_w, full_row.shape[1])
        rendered_rows.append(full_row)

    # Pad rows to same width
    padded: list[np.ndarray] = []
    title_bar = np.full((34, max_w, 3), (18, 20, 26), dtype=np.uint8)
    status = "ACCEPTED" if accepted else "REJECTED (KEEP BASELINE)"
    title_txt = f"{display_name} ({stock_id}) — {status} — {reason}"
    cv2.putText(title_bar, title_txt[:150], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 230, 165) if accepted else (255, 195, 120), 1, cv2.LINE_AA)
    padded.append(title_bar)
    for r in rendered_rows:
        if r.shape[1] < max_w:
            pad = np.full((r.shape[0], max_w - r.shape[1], 3), (18, 20, 26), dtype=np.uint8)
            r = np.hstack([r, pad])
        padded.append(np.full((6, max_w, 3), (12, 13, 16), dtype=np.uint8))
        padded.append(r)

    sheet = np.vstack(padded)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out_path, format="JPEG", quality=92, subsampling=0)


def _build_diff_html(report: dict[str, Any], out_html: Path) -> None:
    rows = []
    sections = []
    for sr in report["stocks"]:
        status_cls = "b-ok" if sr["accepted"] else "b-mild"
        status_txt = "✓ ACCEPTED" if sr["accepted"] else "KEEP BASELINE"
        rows.append(
            f"""<tr>
              <th scope="row"><div class="row-title">{html.escape(sr["display_name"])}</div><div class="row-sub">{html.escape(sr["stock_id"])} · {sr["pair_count"]} clean / {sr["fold_count"]} folds</div></th>
              <td><span class="badge {status_cls}">{status_txt}</span></td>
              <td class="num">{sr["base_wgpu_paired_de"]:.2f} → <strong>{sr["cand_wgpu_paired_de"]:.2f}</strong> ({sr["cand_wgpu_paired_de"] - sr["base_wgpu_paired_de"]:+.2f})</td>
              <td class="num">{sr["base_loocv_de"]:.2f} → <strong>{sr["cand_loocv_de"]:.2f}</strong> ({sr["cand_loocv_de"] - sr["base_loocv_de"]:+.2f})</td>
              <td class="num">{sr["base_wgpu_ev_de"]:.2f} → {sr["cand_wgpu_ev_de"]:.2f}</td>
              <td class="num">{'PASS' if sr["dr_wedge_ok"] else 'FAIL'}</td>
              <td class="small">{html.escape(sr["reason"])}</td>
            </tr>"""
        )

        p_trs = "".join(
            f"<tr><td><code>{html.escape(k)}</code></td><td class='num mono'>{v['before']}</td><td class='num mono'>{v['after']}</td></tr>"
            for k, v in sr.get("param_deltas", {}).items()
        )
        param_html = (
            f"<table><thead><tr><th>Field</th><th>Before</th><th>After</th></tr></thead><tbody>{p_trs}</tbody></table>"
            if p_trs
            else "<p class='muted small'>No parameter changes.</p>"
        )

        b_trs = "".join(
            f"<tr><td><code>{html.escape(b['bucket'])}</code></td><td class='num'>{b['before']:.2f}</td><td class='num'>{b['after']:.2f}</td><td class='num'>{b['delta']:+.2f}</td></tr>"
            for b in sr.get("bucket_deltas", [])
        )
        bucket_html = (
            f"<table><thead><tr><th>Scene Bucket</th><th>Before</th><th>After</th><th>Delta</th></tr></thead><tbody>{b_trs}</tbody></table>"
            if b_trs
            else ""
        )

        bw_sim = min(220.0, max(0.0, sr["dr_wedge"]["sim_dr_stops"] * 22.0))
        bw_base = min(220.0, max(0.0, sr["dr_wedge"]["base_dr_stops"] * 22.0))
        wedge_svg = f"""<svg viewBox="0 0 360 54" class="wedge-svg" role="img" aria-label="Film-Base DR wedge">
          <text x="0" y="16" class="svg-lbl">Film-Base ({sr['dr_wedge']['base_dr_stops']:.2f} EV)</text>
          <rect x="130" y="6" width="{bw_base:.1f}" height="12" rx="3" class="bar-ok"/>
          <text x="0" y="38" class="svg-lbl">Film-Sim ({sr['dr_wedge']['sim_dr_stops']:.2f} EV)</text>
          <rect x="130" y="28" width="{bw_sim:.1f}" height="12" rx="3" class="bar-mid"/>
        </svg>"""

        trip_html = ""
        if sr.get("sample_triptych_b64"):
            trip_html = f'<figure class="trip"><img src="{sr["sample_triptych_b64"]}" alt="{html.escape(sr["display_name"])} sample triptych"><figcaption class="muted small">Candidate sample triptych (Digital Input · BromideLab Candidate · Real Film Scan)</figcaption></figure>'

        prior_note = f"Datasheet prior: <code>{html.escape(sr['datasheet_prior']['prefix'])}</code> (mid slope {sr['datasheet_prior']['mid_slope']})" if sr.get("datasheet_prior") else "No mapped datasheet prior"
        vlm_note = f" · VLM sheet: <code>{html.escape(sr['vlm_sheet'])}</code>" if sr.get("vlm_sheet") else ""
        sections.append(
            f"""<section class="panel stock-card">
              <h3>{html.escape(sr["display_name"])} <span class="badge {status_cls}">{status_txt}</span></h3>
              <p class="muted small">{html.escape(sr["reason"])} · {prior_note}{vlm_note}</p>
              <div class="two-col">
                <div><h4>Parameter Deltas</h4>{param_html}</div>
                <div><h4>Scene Bucket Deltas</h4>{bucket_html}<h4>Film-Base DR Wedge</h4>{wedge_svg}</div>
              </div>
              {trip_html}
            </section>"""
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>BromideLab — Film Stock Tuning Diff Report</title>
<style>
  :root {{
    --bg-light:#f6f6f4;--bg-dark:#141518;--surf-light:#fff;--surf-dark:#1c1e23;
    --surf2-light:#efefe9;--surf2-dark:#252830;--text-light:#17181c;--text-dark:#eceef2;
    --muted-light:#595e69;--muted-dark:#a2a8b5;--border-light:#d4d6dc;--border-dark:#383d47;
    --ok-light:#166534;--ok-dark:#75d999;--mild-light:#1e40af;--mild-dark:#8ab4ff;
    --bg:var(--bg-light);--surf:var(--surf-light);--surf2:var(--surf2-light);
    --text:var(--text-light);--muted:var(--muted-light);--border:var(--border-light);
    --ok:var(--ok-light);--mild:var(--mild-light);
    @media (prefers-color-scheme: dark) {{
      --bg:var(--bg-dark);--surf:var(--surf-dark);--surf2:var(--surf2-dark);
      --text:var(--text-dark);--muted:var(--muted-dark);--border:var(--border-dark);
      --ok:var(--ok-dark);--mild:var(--mild-dark);
    }}
    color-scheme:light dark;
  }}
  *{{box-sizing:border-box}}
  body{{margin:0;padding:1.5rem clamp(1rem,3vw,2.25rem) 3rem;font-family:ui-sans-serif,system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text);line-height:1.5}}
  header,main{{max-inline-size:1280px;margin-inline:auto}}
  .meta{{display:flex;flex-wrap:wrap;gap:.45rem 1.2rem;font-size:.82rem;color:var(--muted);padding:.65rem .9rem;background:var(--surf);border:1px solid var(--border);border-radius:8px;margin-block:1rem}}
  .panel{{background:var(--surf);border:1px solid var(--border);border-radius:10px;padding:1rem 1.15rem;margin-block-end:1.25rem}}
  .table-wrap{{overflow:auto;border:1px solid var(--border);border-radius:10px;background:var(--surf);margin-block-end:1.25rem}}
  table{{border-collapse:collapse;inline-size:100%;font-size:.82rem}}
  th,td{{text-align:start;padding:.5rem .65rem;border-block-end:1px solid var(--border)}}
  thead th{{background:var(--surf2);white-space:nowrap}}
  .row-title{{font-weight:600}}.row-sub,.small,.muted{{font-size:.78rem;color:var(--muted)}}
  .num{{font-variant-numeric:tabular-nums}}.mono{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.74rem}}
  .badge{{display:inline-block;padding:.1rem .45rem;border-radius:5px;font-weight:600;font-size:.74rem;border:1px solid currentColor}}
  .b-ok{{color:var(--ok);background:color-mix(in oklab,var(--ok) 12%,transparent)}}
  .b-mild{{color:var(--mild);background:color-mix(in oklab,var(--mild) 12%,transparent)}}
  .two-col{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1rem}}
  .wedge-svg{{inline-size:100%;max-inline-size:360px;block-size:auto}}
  .svg-lbl{{fill:var(--muted);font-size:11px}}
  .bar-ok{{fill:var(--ok)}}.bar-mid{{fill:var(--mild)}}
  .trip{{margin:1rem 0 0}}.trip img{{display:block;inline-size:100%;border-radius:6px;border:1px solid var(--border)}}
</style>
</head>
<body>
<header>
  <h1>BromideLab — Film Stock Tuning Diff Report</h1>
  <div class="meta">
    <span><strong>Stocks dir:</strong> <code>{html.escape(report["stocks_dir"])}</code></span>
    <span><strong>Out dir:</strong> <code>{html.escape(report["out_dir"])}</code></span>
    <span><strong>Optimizer:</strong> <code>{html.escape(report["optimizer"])}</code></span>
    <span><strong>Accepted:</strong> {report["accepted_count"]} / {len(report["stocks"])}</span>
    <span><strong>EV weight:</strong> {report.get("target_ev_weight", 0.5)}</span>
    <span><strong>Runtime:</strong> {report["elapsed_s"]}s</span>
  </div>
</header>
<main>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Stock</th><th>Status</th><th>wgpu Paired ΔE00</th><th>Grouped LOOCV</th><th>wgpu EV-Aligned</th><th>DR Wedge</th><th>Gate Note</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
  </div>
  {"".join(sections)}
</main>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Rerunnable film stock tuning pipeline.")
    ap.add_argument("--stocks-dir", type=Path, default=DEFAULT_STOCKS_DIR)
    ap.add_argument("--seed-dir", type=Path, default=None, help="Optional candidate directory to seed starting stock specs.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--datasheets", type=Path, default=DEFAULT_DATASHEETS_DIR)
    ap.add_argument("--min-pairs", type=int, default=3)
    ap.add_argument("--allow-thin", action="store_true", help="Allow thin stocks (n < 3) with strong L2 regularization for VLM review.")
    ap.add_argument("--target-ev-weight", type=float, default=0.5, help="Blend between paired_zone_de and ev_aligned_de (default 0.5).")
    ap.add_argument("--stock", action="append", default=[], help="Restrict to specific stock_id(s).")
    ap.add_argument("--focus-stock", type=str, default=None, help="Focus tuning on one stock_id (optionally with --hints-json).")
    ap.add_argument("--hints-json", type=Path, default=None, help="Optional JSON with VLM Judge box-bound shifts/extra chroma params.")
    ap.add_argument("--vlm-sheet", type=Path, default=None, help="Explicit JPEG path for single-stock VLM Judge sheet.")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--apply", type=Path, default=None, help="Apply changed stock JSONs from candidate dir.")
    ap.add_argument("--open", action="store_true", help="Open diff_report.html in Google Chrome.")
    args = ap.parse_args()

    stocks_dir = args.stocks_dir.resolve()
    seed_dir = args.seed_dir.resolve() if args.seed_dir is not None else None
    os.environ["BROMIDELAB_STOCKS_DIR"] = str(stocks_dir)
    if hasattr(models, "reload_stock_specs"):
        models.reload_stock_specs(stocks_dir)

    if args.apply is not None:
        only = set(args.stock)
        if args.focus_stock:
            only.add(args.focus_stock)
        return _apply_candidates(args.apply.resolve(), stocks_dir, only)

    hints_all: dict[str, Any] = {}
    if args.hints_json is not None and args.hints_json.is_file():
        hints_all = json.loads(args.hints_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    stamp = _utc_stamp()
    out_dir = (args.out_dir or (CANDIDATES_ROOT / stamp)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    vlm_sheets_dir = out_dir / "vlm_sheets"
    target_ev_weight = max(0.0, min(1.0, float(args.target_ev_weight)))

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    # Exclude double_simmed, lr_autotone_baseline, and quarantined_pairs completely
    clean_pairs = [
        p for p in manifest.get("pairs", [])
        if not p.get("double_simmed") and not p.get("lr_autotone_baseline")
    ]
    by_stock: dict[str, list[dict[str, Any]]] = {}
    for p in clean_pairs:
        sid = p["stock_id"]
        if sid in models.STOCK_SPECS and sid != "neutral":
            by_stock.setdefault(sid, []).append(p)

    wanted = set(args.stock)
    if args.focus_stock:
        wanted.add(args.focus_stock)
    if wanted:
        target_stocks = [sid for sid in sorted(by_stock) if sid in wanted]
    else:
        min_req = 1 if args.allow_thin and args.min_pairs > 1 else args.min_pairs
        target_stocks = [sid for sid, ps in sorted(by_stock.items()) if len(ps) >= min_req]

    backend = WgpuRenderBackend(slot_count=2)
    use_gpu = backend is not None and backend.is_available()
    denoiser = make_denoiser("oidn_subgrid")
    codec = PillowCodec()

    results: list[dict[str, Any]] = []
    accepted_count = 0
    decode_cache: dict[tuple[str, tuple[float, ...] | None], tuple[Path, Any, Any, np.ndarray, np.ndarray]] = {}

    with tempfile.TemporaryDirectory(prefix="bromidelab_tune_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for sid in target_stocks:
            stock_pairs = by_stock[sid]
            orig_spec_path = stocks_dir / f"{sid}.json"
            if not orig_spec_path.is_file():
                print(f"[SKIP] {sid}: missing {orig_spec_path}")
                continue
            seed_path = (seed_dir / f"{sid}.json") if (seed_dir and (seed_dir / f"{sid}.json").is_file()) else orig_spec_path
            base_dict = json.loads(seed_path.read_text(encoding="utf-8"))
            base_spec = FilmStockSpec.model_validate(base_dict)
            stock_hints = hints_all.get(sid, hints_all if sid == args.focus_stock else {})
            if not isinstance(stock_hints, dict):
                stock_hints = {}
            prior = load_datasheet_prior(sid, args.datasheets)
            base_mid_slope = _tone_curve_mid_slope(base_dict["tone_curve_nodes"])

            # Prepare cached pair data
            prepared = []
            for p in stock_pairs:
                pid = p["pair_id"]
                dig_path = fetch_asset(pid, "digital", p["digital_url"], expected_sha256=p.get("digital_sha256"), referer=p.get("source_page"))
                film_path = fetch_asset(pid, "film", p["film_url"], expected_sha256=p.get("film_sha256"), referer=p.get("source_page"))
                if not dig_path or not film_path:
                    continue
                dig_crop = p.get("digital_crop")
                film_crop = p.get("film_crop")
                crop_key = tuple(round(float(x), 4) for x in dig_crop) if dig_crop else None
                ck = (str(dig_path.resolve()), crop_key)
                if ck not in decode_cache:
                    dig_render_path = materialize_cropped_digital(dig_path, pid, dig_crop)
                    dec = decode_image(str(dig_render_path), half_size=False, fast_demosaic=True, use_gpu_demosaic=use_gpu, wgpu_backend=backend)
                    an = analyze_full_frame(dec.linear_rec2020, exif_summary=dec.exif_summary, orig_w=dec.native_width, orig_h=dec.native_height)
                    dig_rgb = load_rgb_u8(dig_path, max_edge=1280, crop=dig_crop, decoded_rec2020=dec.linear_rec2020 if dig_path.suffix.lower() in RAW_EXTENSIONS else None)
                    h, w = dec.linear_rec2020.shape[:2]
                    sc = min(1.0, 192.0 / max(w, h))
                    gw, gh = max(24, int(round(w * sc))), max(24, int(round(h * sc)))
                    lin_small = cv2.resize(dec.linear_rec2020.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
                    decode_cache[ck] = (dig_render_path, dec, an, dig_rgb, lin_small)
                else:
                    dig_render_path, dec, an, dig_rgb, lin_small = decode_cache[ck]

                film_rgb = load_rgb_u8(film_path, max_edge=1280, crop=film_crop)
                fh, fw = film_rgb.shape[:2]
                fsc = min(1.0, 192.0 / max(fw, fh))
                film_small = cv2.resize(film_rgb, (max(24, int(round(fw * fsc))), max(24, int(round(fh * fsc)))), interpolation=cv2.INTER_AREA)
                film_zones = paired_zone_lab(srgb_u8_to_lab(film_small))
                source_page = str(p.get("source_page") or "").strip()
                group_key = source_page if source_page else str(p.get("digital_url") or pid)
                prepared.append({
                    "pair": p,
                    "group": group_key,
                    "dig_render_path": dig_render_path,
                    "dec": dec,
                    "an": an,
                    "dig_rgb": dig_rgb,
                    "film_rgb": film_rgb,
                    "lin_small": lin_small,
                    "film_zones": film_zones,
                })

            min_needed = 1 if args.allow_thin else args.min_pairs
            if len(prepared) < min_needed:
                print(f"[SKIP] {sid}: only {len(prepared)} cached clean pairs (< {min_needed})")
                continue

            # Select active parameters (skip chroma/WB/tints/hue on monochrome stocks)
            active: list[tuple[str, float, float, float, bool]] = [
                ps for ps in PARAM_SPECS if not (base_spec.is_monochrome and ps[4])
            ]
            # Optional VLM-guided bound overrides & extra chroma_band_scale params
            bounds_override = stock_hints.get("bounds_override", {})
            if isinstance(bounds_override, dict):
                active = [
                    (n, float(bounds_override[n][0]), float(bounds_override[n][1]), st, co)
                    if n in bounds_override and len(bounds_override[n]) == 2
                    else (n, lo, hi, st, co)
                    for (n, lo, hi, st, co) in active
                ]
            extra_bands = stock_hints.get("extra_chroma_bands", [])
            if isinstance(extra_bands, list) and not base_spec.is_monochrome:
                for band in extra_bands:
                    if isinstance(band, str):
                        active.append((f"chroma:{band}", -0.35, 0.35, 0.10, True))

            param_names = [ps[0] for ps in active]
            bounds = [(ps[1], ps[2]) for ps in active]
            init_steps = [ps[3] for ps in active]
            seed_offsets = stock_hints.get("seed_offsets", {})
            x_init = np.asarray([float(seed_offsets.get(n, 0.0)) for n in param_names], dtype=np.float64)

            def _make_spec(vec: np.ndarray) -> tuple[dict[str, Any], FilmStockSpec]:
                cand_d = apply_param_delta_to_spec_dict(base_dict, param_names, vec, extra_hints=stock_hints)
                spec = FilmStockSpec.model_validate(cand_d)
                return cand_d, spec

            def _reg_weight_for(n_items: int) -> float:
                if n_items < 3:
                    return 2.4
                return 1.6 / max(1.0, float(n_items) / 3.0)

            def _fit_subset(items: list[dict[str, Any]]) -> tuple[np.ndarray, float]:
                rw = _reg_weight_for(len(items))

                def _obj(vec: np.ndarray) -> float:
                    cand_d, sp = _make_spec(vec)
                    ed = _build_edits_for_spec(sp)
                    losses = [
                        _eval_fast_pair_loss(it["lin_small"], it["film_zones"], sp, ed, target_ev_weight=target_ev_weight)[0]
                        for it in items
                    ]
                    return float(np.mean(losses)) + _reg_penalty(
                        vec,
                        bounds,
                        rw,
                        cand_nodes=cand_d["tone_curve_nodes"],
                        base_mid_slope=base_mid_slope,
                        prior=prior,
                    )

                return _optimize_vector(_obj, bounds, init_steps, x_init=x_init)

            # Full-set fit for candidate params
            best_vec, _ = _fit_subset(prepared)
            cand_dict, cand_spec = _make_spec(best_vec)

            # Grouped LOOCV by source_page (fallback digital_url)
            groups = sorted({it["group"] for it in prepared})
            base_cv_losses: list[float] = []
            cand_cv_losses: list[float] = []
            base_edits = _build_edits_for_spec(base_spec)
            if len(groups) >= 2:
                for g in groups:
                    train = [it for it in prepared if it["group"] != g]
                    test = [it for it in prepared if it["group"] == g]
                    fold_vec, _ = _fit_subset(train)
                    _, fold_spec = _make_spec(fold_vec)
                    fold_edits = _build_edits_for_spec(fold_spec)
                    for it in test:
                        base_cv_losses.append(
                            _eval_fast_pair_loss(it["lin_small"], it["film_zones"], base_spec, base_edits, target_ev_weight=target_ev_weight)[0]
                        )
                        cand_cv_losses.append(
                            _eval_fast_pair_loss(it["lin_small"], it["film_zones"], fold_spec, fold_edits, target_ev_weight=target_ev_weight)[0]
                        )
            else:
                for it in prepared:
                    base_cv_losses.append(
                        _eval_fast_pair_loss(it["lin_small"], it["film_zones"], base_spec, base_edits, target_ev_weight=target_ev_weight)[0]
                    )
                    cand_cv_losses.append(
                        _eval_fast_pair_loss(it["lin_small"], it["film_zones"], cand_spec, _build_edits_for_spec(cand_spec), target_ev_weight=target_ev_weight)[0]
                    )

            base_loocv = float(np.mean(base_cv_losses))
            cand_loocv = float(np.mean(cand_cv_losses))

            # Outer verification gate on real wgpu render_job with safe restore in try...finally
            base_wgpu_metrics: list[dict[str, Any]] = []
            cand_wgpu_metrics: list[dict[str, Any]] = []
            base_rgbs: list[np.ndarray] = []
            cand_rgbs: list[np.ndarray] = []
            saved_spec = models.STOCK_SPECS[sid]
            sample_triptych = None

            try:
                models.STOCK_SPECS[sid] = base_spec
                _clear_fast_lut_caches()
                _clear_backend_lut_cache(backend)
                for it in prepared:
                    b_rgb = render_digital_with_stock(it["dig_render_path"], sid, dec=it["dec"], an=it["an"], backend=backend, denoiser=denoiser, codec=codec, tmp_dir=tmp_dir, max_edge=1280)
                    base_rgbs.append(b_rgb)
                    base_wgpu_metrics.append(compute_film_metrics(b_rgb, it["film_rgb"]))

                models.STOCK_SPECS[sid] = cand_spec
                _clear_fast_lut_caches()
                _clear_backend_lut_cache(backend)
                for idx, it in enumerate(prepared):
                    c_rgb = render_digital_with_stock(it["dig_render_path"], sid, dec=it["dec"], an=it["an"], backend=backend, denoiser=denoiser, codec=codec, tmp_dir=tmp_dir, max_edge=1280)
                    cand_rgbs.append(c_rgb)
                    cand_wgpu_metrics.append(compute_film_metrics(c_rgb, it["film_rgb"]))
                    if idx == 0:
                        sample_triptych = make_triptych_b64(it["dig_rgb"], c_rgb, it["film_rgb"])

                wedge = evaluate_film_base_dr_wedge([sid])[0]
            finally:
                models.STOCK_SPECS[sid] = saved_spec
                _clear_fast_lut_caches()
                _clear_backend_lut_cache(backend)

            base_wgpu_paired = float(np.mean([m["paired_zone_de"] for m in base_wgpu_metrics]))
            cand_wgpu_paired = float(np.mean([m["paired_zone_de"] for m in cand_wgpu_metrics]))
            base_wgpu_ev = float(np.mean([m["ev_aligned_de"] for m in base_wgpu_metrics]))
            cand_wgpu_ev = float(np.mean([m["ev_aligned_de"] for m in cand_wgpu_metrics]))

            # Scene bucket regression check (<= +1.5 ΔE00)
            b_before: dict[str, list[float]] = {}
            b_after: dict[str, list[float]] = {}
            for it, bm, cm in zip(prepared, base_wgpu_metrics, cand_wgpu_metrics):
                for b in it["pair"].get("scene_bucket", []):
                    b_before.setdefault(b, []).append(bm["paired_zone_de"])
                    b_after.setdefault(b, []).append(cm["paired_zone_de"])
            bucket_deltas = []
            max_bucket_reg = 0.0
            for b in sorted(b_before):
                mb = float(np.mean(b_before[b]))
                ma = float(np.mean(b_after[b]))
                d = ma - mb
                max_bucket_reg = max(max_bucket_reg, d)
                bucket_deltas.append({"bucket": b, "before": round(mb, 3), "after": round(ma, 3), "delta": round(d, 3)})

            dr_ok = (
                wedge["base_dr_stops"] >= wedge["sim_dr_stops"] - 0.05
                and wedge["base_hi_slope"] > 0.0
                and wedge["base_sh_slope"] >= wedge["sim_sh_slope"] - 1e-4
            )
            is_thin = len(prepared) < 3
            loocv_ok = cand_loocv < base_loocv - 0.05
            wgpu_no_reg = cand_wgpu_paired <= base_wgpu_paired + 0.05
            wgpu_improved = cand_wgpu_paired <= base_wgpu_paired - 0.05 or cand_wgpu_ev <= base_wgpu_ev - 0.05
            wgpu_ok = wgpu_no_reg and wgpu_improved
            bucket_ok = max_bucket_reg <= 1.5
            accepted = bool(loocv_ok and wgpu_ok and bucket_ok and dr_ok)

            if accepted:
                (out_dir / f"{sid}.json").write_text(json.dumps(cand_dict, indent=2) + "\n", encoding="utf-8")
                accepted_count += 1
                reason = (
                    "Passed LOOCV, wgpu verification, bucket regression gate, and DR wedge"
                    + (" (thin n<3; strong L2, VLM review required)." if is_thin else ".")
                )
            else:
                fails = []
                if not loocv_ok:
                    fails.append(f"LOOCV {cand_loocv - base_loocv:+.2f}")
                if not wgpu_no_reg:
                    fails.append(f"wgpu paired regressed {cand_wgpu_paired - base_wgpu_paired:+.2f}")
                elif not wgpu_improved:
                    fails.append(f"wgpu flat (p={cand_wgpu_paired - base_wgpu_paired:+.2f}, ev={cand_wgpu_ev - base_wgpu_ev:+.2f})")
                if not bucket_ok:
                    fails.append(f"bucket regression {max_bucket_reg:+.2f} > +1.5")
                if not dr_ok:
                    fails.append("DR wedge failed")
                reason = "Kept baseline (" + ", ".join(fails) + ")."

            # Emit crisp 4-panel VLM Judge sheet for EVERY evaluated stock (accepted or rejected)
            vlm_sheet_path = args.vlm_sheet if (args.vlm_sheet is not None and len(target_stocks) == 1) else (vlm_sheets_dir / f"{sid}.jpg")
            vlm_rows = _select_vlm_rows(prepared, base_wgpu_metrics, cand_wgpu_metrics, base_rgbs, cand_rgbs)
            _write_vlm_judge_sheet(vlm_sheet_path, sid, base_spec.display_name, accepted, reason, vlm_rows)

            param_deltas = {}
            for k in (
                "tone_curve_nodes",
                "saturation_boost",
                "native_wb_shift_k",
                "native_tint_shift",
                "shadows_strength",
                "midtones_strength",
                "highlights_strength",
                "hue_rot_red_rad",
                "hue_rot_green_rad",
                "hue_rot_blue_rad",
                "chroma_band_scale",
                "channel_mix_matrix",
            ):
                if base_dict.get(k) != cand_dict.get(k):
                    param_deltas[k] = {"before": base_dict.get(k), "after": cand_dict.get(k)}

            print(
                f"[{sid:22s}] {'ACCEPT' if accepted else 'KEEP  '} "
                f"wgpu={base_wgpu_paired:.2f}->{cand_wgpu_paired:.2f} "
                f"ev={base_wgpu_ev:.2f}->{cand_wgpu_ev:.2f} "
                f"loocv={base_loocv:.2f}->{cand_loocv:.2f} ({reason})"
            )
            results.append({
                "stock_id": sid,
                "display_name": base_spec.display_name,
                "pair_count": len(prepared),
                "fold_count": len(groups),
                "accepted": accepted,
                "reason": reason,
                "base_wgpu_paired_de": round(base_wgpu_paired, 3),
                "cand_wgpu_paired_de": round(cand_wgpu_paired, 3),
                "base_wgpu_ev_de": round(base_wgpu_ev, 3),
                "cand_wgpu_ev_de": round(cand_wgpu_ev, 3),
                "base_loocv_de": round(base_loocv, 3),
                "cand_loocv_de": round(cand_loocv, 3),
                "dr_wedge_ok": dr_ok,
                "dr_wedge": wedge,
                "datasheet_prior": prior,
                "vlm_sheet": str(vlm_sheet_path),
                "param_deltas": param_deltas,
                "bucket_deltas": bucket_deltas,
                "sample_triptych_b64": sample_triptych,
            })

    summary = {
        "stocks_dir": str(stocks_dir),
        "seed_dir": str(seed_dir) if seed_dir else None,
        "out_dir": str(out_dir),
        "manifest": str(args.manifest.name),
        "target_ev_weight": target_ev_weight,
        "optimizer": "scipy.optimize.minimize (Powell normalized)" if HAS_SCIPY else "numpy coordinate search (normalized)",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "accepted_count": accepted_count,
        "stocks": results,
    }
    diff_html = out_dir / "diff_report.html"
    _build_diff_html(summary, diff_html)
    summary_json = {
        **summary,
        "stocks": [{k: v for k, v in s.items() if k != "sample_triptych_b64"} for s in results],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Update .bench/candidates/latest symlink
    CANDIDATES_ROOT.mkdir(parents=True, exist_ok=True)
    latest_link = CANDIDATES_ROOT / "latest"
    if latest_link.is_symlink() or latest_link.exists():
        latest_link.unlink()
    latest_link.symlink_to(out_dir)

    print(f"\nSaved {out_dir / 'summary.json'} and {diff_html} (accepted {accepted_count}/{len(results)}) in {summary['elapsed_s']}s")
    if args.open:
        _open_html(diff_html)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
