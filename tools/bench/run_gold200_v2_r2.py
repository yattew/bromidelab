#!/usr/bin/env python3
"""Kodak Gold 200 V2 Round 2: VLM-guided anti-hedge fit, 4-paper A/B, and 12-fold LOOCV.

Reuses cached baseline pairs from `.bench/gold200_smoketest/baseline_v560.json`
and shared helpers from `tools/bench/fit_physics_stock.py`.
Makes ZERO modifications to live BromideLab app code or preset JSONs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import fit_physics_stock as fps  # noqa: E402
from bromidelab.pipeline.physics_emulsion import EmulsionModel, PhysicsParams  # noqa: E402
from suite_color_deviation import delta_e_2000, srgb_u8_to_lab  # noqa: E402
from suite_film_sim import center_crop_match_aspect, paired_zone_lab  # noqa: E402

OUTLIER_PAIR_ID = "pixls_gold_pond"

# Exact VLM Judge Round 2 DNA-preserving recipe & hard anti-hedge bounds:
# (name, lo, hi, vlm_seed, weak_l2_sigma)
R2_PARAM_SPECS: list[tuple[str, float, float, float, float]] = [
    ("ev_offset", 0.000, 0.220, 0.150, 0.110),
    ("wb_shift_r_log", 0.000, 0.035, 0.015, 0.020),
    ("wb_shift_b_log", -0.045, -0.005, -0.020, 0.020),
    ("dir_strength", 0.220, 0.400, 0.280, 0.100),
    ("dir_green_to_red", 0.080, 0.220, 0.140, 0.080),
    ("paper_blend", 0.450, 0.750, 0.550, 0.150),
    ("paper_gamma", 0.920, 1.100, 0.980, 0.100),
    ("neg_gamma_scale", 0.950, 1.080, 1.000, 0.070),
    ("dmin_shadow_floor", 0.005, 0.014, 0.010, 0.005),
]
R2_NAMES = [s[0] for s in R2_PARAM_SPECS]
R2_LO = np.array([s[1] for s in R2_PARAM_SPECS], dtype=np.float64)
R2_HI = np.array([s[2] for s in R2_PARAM_SPECS], dtype=np.float64)
R2_SEED = np.array([s[3] for s in R2_PARAM_SPECS], dtype=np.float64)
R2_SIG = np.array([s[4] for s in R2_PARAM_SPECS], dtype=np.float64)
L2_WEIGHT = 0.20

# Paper order: dp_ii primary first, then the remaining 3 optical papers.
PAPER_LIST = [
    "crystal_archive_dp_ii",
    "endura_premier",
    "portra_endura",
    "crystal_archive_type_ca",
]

PAPER_SHORT = {
    "crystal_archive_dp_ii": "dp_ii",
    "endura_premier": "endura_premier",
    "portra_endura": "portra_endura",
    "crystal_archive_type_ca": "type_ca",
}

HUE_DIAG_PAIR_IDS = [
    "r_1f84gbp_gold_3_sea_cave",
    "pixls_48209_565_gold200_bodenalm",
    "r_1f84gbp_gold_1_red_cliffs",
    "af_gold_02",
    "pixls_61485_77_gold200_liverpool",
]

PAPER_AB_PAIR_IDS = [
    "r_1f84gbp_gold_4_rock_spire",
    "pixls_61485_77_gold200_liverpool",
    "af_gold_02",
    "r_1f84gbp_gold_1_red_cliffs",
    "r_1f84gbp_gold_3_sea_cave",
    "reddit_1ec3qdl_gold200_03_groomsmen_portrait",
]


def _vec_to_params(x: np.ndarray, paper_name: str) -> PhysicsParams:
    xc = np.clip(x, R2_LO, R2_HI)
    return PhysicsParams(
        ev_offset=float(xc[0]),
        wb_shift_r_log=float(xc[1]),
        wb_shift_b_log=float(xc[2]),
        dir_strength=float(xc[3]),
        dir_green_to_red=float(xc[4]),
        paper_blend=float(xc[5]),
        paper_gamma=float(xc[6]),
        neg_gamma_scale=float(xc[7]),
        dmin_shadow_floor=float(xc[8]),
        paper_name=paper_name,
    )


def _params_to_vec(p: PhysicsParams) -> np.ndarray:
    return np.array(
        [
            p.ev_offset,
            p.wb_shift_r_log,
            p.wb_shift_b_log,
            p.dir_strength,
            p.dir_green_to_red,
            p.paper_blend,
            p.paper_gamma,
            p.neg_gamma_scale,
            p.dmin_shadow_floor,
        ],
        dtype=np.float64,
    )


def _circ_hue_diff_deg(h_sim: np.ndarray, h_film: np.ndarray) -> float:
    diff = ((h_sim - h_film + 180.0) % 360.0) - 180.0
    ang = np.deg2rad(diff)
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))))


def _hue_region_stats(sim_u8: np.ndarray, film_u8: np.ndarray) -> dict[str, Any]:
    s_c, f_c, _ = center_crop_match_aspect(sim_u8, film_u8)
    gh = min(s_c.shape[0], f_c.shape[0])
    gw = min(s_c.shape[1], f_c.shape[1])
    if s_c.shape[:2] != (gh, gw):
        s_c = cv2.resize(s_c, (gw, gh), interpolation=cv2.INTER_AREA)
    if f_c.shape[:2] != (gh, gw):
        f_c = cv2.resize(f_c, (gw, gh), interpolation=cv2.INTER_AREA)
    s_lab = srgb_u8_to_lab(s_c)
    f_lab = srgb_u8_to_lab(f_c)
    f_L = f_lab[..., 0]
    f_C = np.hypot(f_lab[..., 1], f_lab[..., 2])
    f_h = np.mod(np.rad2deg(np.arctan2(f_lab[..., 2], f_lab[..., 1])), 360.0)
    s_C = np.hypot(s_lab[..., 1], s_lab[..., 2])
    s_h = np.mod(np.rad2deg(np.arctan2(s_lab[..., 2], s_lab[..., 1])), 360.0)
    de_map = delta_e_2000(f_lab, s_lab)

    def _stats(mask: np.ndarray) -> dict[str, Any]:
        n = int(np.sum(mask))
        frac = n / float(mask.size)
        if n < 150:
            return {"count": n, "frac": round(frac, 4), "present": False}
        return {
            "count": n,
            "frac": round(frac, 4),
            "present": True,
            "film_hue_deg": round(float(np.rad2deg(np.arctan2(np.mean(np.sin(np.deg2rad(f_h[mask]))), np.mean(np.cos(np.deg2rad(f_h[mask]))))) % 360.0), 2),
            "sim_hue_deg": round(float(np.rad2deg(np.arctan2(np.mean(np.sin(np.deg2rad(s_h[mask]))), np.mean(np.cos(np.deg2rad(s_h[mask]))))) % 360.0), 2),
            "hue_delta_deg": round(_circ_hue_diff_deg(s_h[mask], f_h[mask]), 2),
            "dL": round(float(np.mean(s_lab[..., 0][mask] - f_L[mask])), 2),
            "da": round(float(np.mean(s_lab[..., 1][mask] - f_lab[..., 1][mask])), 2),
            "db": round(float(np.mean(s_lab[..., 2][mask] - f_lab[..., 2][mask])), 2),
            "dC": round(float(np.mean(s_C[mask] - f_C[mask])), 2),
            "de00": round(float(np.mean(de_map[mask])), 2),
        }

    # Cyan/aqua/blue sky mask in real film scan
    sky_mask = (f_L > 40.0) & (f_C > 6.0) & (f_h >= 185.0) & (f_h <= 275.0)
    # Warm red / terracotta / skin-red mask in real film scan
    red_mask = (f_L >= 15.0) & (f_L <= 85.0) & (f_C > 10.0) & ((f_h >= 345.0) | (f_h <= 55.0))
    return {"cyan_sky": _stats(sky_mask), "red_warm": _stats(red_mask)}


def _r2_obj_from_terms(
    *,
    w_ev_de: float,
    w_paired: float,
    w_chroma: float,
    chroma_ratio: float,
    w_p02_pen: float,
    w_con_pen: float,
    x: np.ndarray,
) -> dict[str, float]:
    xc = np.clip(x, R2_LO, R2_HI)
    wb_sep = float(xc[1] - xc[2])
    chr_lo_pen = 6.0 * max(0.0, 0.95 - chroma_ratio)
    chr_hi_pen = 4.0 * max(0.0, chroma_ratio - 1.08)
    wb_pen = 4.0 * max(0.0, 0.015 - wb_sep)
    p02_term = 0.15 * w_p02_pen
    con_term = 0.10 * w_con_pen
    z = (xc - R2_SEED) / R2_SIG
    l2_term = L2_WEIGHT * float(np.mean(z * z))
    total = (
        0.55 * w_ev_de
        + 0.45 * w_paired
        + 0.30 * w_chroma
        + chr_lo_pen
        + chr_hi_pen
        + wb_pen
        + p02_term
        + con_term
        + l2_term
    )
    return {
        "total": total,
        "ev_term": 0.55 * w_ev_de,
        "paired_term": 0.45 * w_paired,
        "chroma_de_term": 0.30 * w_chroma,
        "chr_lo_pen": chr_lo_pen,
        "chr_hi_pen": chr_hi_pen,
        "wb_pen": wb_pen,
        "wb_r_minus_b": wb_sep,
        "p02_term": p02_term,
        "con_term": con_term,
        "l2_term": l2_term,
    }


def _full_res_r2_obj(
    metrics_list: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    params: PhysicsParams,
    *,
    exclude_pond_from_chroma_pen: bool = True,
) -> dict[str, float]:
    w = fps._compute_weights(pairs, True)
    ws = float(np.sum(w))

    def _wm(key: str) -> float:
        return float(np.sum(w * np.array([float(m[key]) for m in metrics_list], dtype=np.float64)) / ws)

    if exclude_pond_from_chroma_pen:
        mask = np.array([p["pair_id"] != OUTLIER_PAIR_ID for p in pairs], dtype=bool)
        c_w = w[mask]
        c_r = float(np.sum(c_w * np.array([float(m["chroma_ratio"]) for m, keep in zip(metrics_list, mask) if keep])) / np.sum(c_w))
    else:
        c_r = _wm("chroma_ratio")

    terms = _r2_obj_from_terms(
        w_ev_de=_wm("ev_aligned_de"),
        w_paired=_wm("paired_zone_de"),
        w_chroma=_wm("chroma_de"),
        chroma_ratio=c_r,
        w_p02_pen=_wm("p02_lift_pen"),
        w_con_pen=_wm("contrast_pen"),
        x=_params_to_vec(params),
    )
    terms["chroma_ratio_used"] = c_r
    return terms


class R2BatchEvaluator:
    """Fast batched WGPU evaluator with per-source weighting & chroma ratio penalty."""

    def __init__(self, pairs: list[dict[str, Any]], max_edge: int = 96) -> None:
        self.pairs = pairs
        self.weights = fps._compute_weights(pairs, True)
        self.is_not_pond = np.array([p["pair_id"] != OUTLIER_PAIR_ID for p in pairs], dtype=bool)
        self.film_zones: list[np.ndarray] = []
        self.film_p02: list[float] = []
        self.film_p98: list[float] = []
        self.film_chroma: list[float] = []
        slices: list[tuple[int, int]] = []
        chunks: list[np.ndarray] = []
        cursor = 0
        for p in pairs:
            dig = np.load(p["cache"]["digital_lin_rec2020_npy"]).astype(np.float32)
            film = fps._load_png_rgb(p["cache"]["film_srgb_u8_png"])
            dig_c, film_c, _ = center_crop_match_aspect(dig, film)
            th, tw = dig_c.shape[:2]
            sc = min(1.0, float(max_edge) / max(tw, th))
            gw, gh = max(24, int(round(tw * sc))), max(24, int(round(th * sc)))
            dig_s = cv2.resize(dig_c, (gw, gh), interpolation=cv2.INTER_AREA).reshape(-1, 3)
            film_s = cv2.resize(film_c, (gw, gh), interpolation=cv2.INTER_AREA)
            f_lab = srgb_u8_to_lab(film_s)
            f_lum = (film_s.astype(np.float32) / np.float32(255.0)) @ fps._LUMA_W
            p02_f, p98_f = np.percentile(f_lum, [2.0, 98.0])
            self.film_zones.append(paired_zone_lab(f_lab))
            self.film_p02.append(float(p02_f))
            self.film_p98.append(float(p98_f))
            self.film_chroma.append(float(np.hypot(f_lab[..., 1], f_lab[..., 2]).mean()))
            n = dig_s.shape[0]
            chunks.append(np.ascontiguousarray(dig_s, dtype=np.float32))
            slices.append((cursor, cursor + n))
            cursor += n
        self.packed_rgb = np.concatenate(chunks, axis=0)
        self.slices = slices
        self.film_zones_arr = np.stack(self.film_zones, axis=0)
        self.film_p02_arr = np.array(self.film_p02, dtype=np.float64)
        self.film_p98_arr = np.array(self.film_p98, dtype=np.float64)
        self.film_chroma_arr = np.array(self.film_chroma, dtype=np.float64)

    def objective(self, model: EmulsionModel, x: np.ndarray, paper_name: str, indices: np.ndarray) -> float:
        xc = np.clip(x, R2_LO, R2_HI)
        outside = x - xc
        box_pen = 500.0 * float(np.sum(outside * outside))
        params = _vec_to_params(xc, paper_name)

        out_lin = np.clip(
            np.nan_to_num(
                model.apply_linear_rec2020(self.packed_rgb, params, return_linear=True, backend="wgpu"),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ),
            0.0,
            1.0,
        )
        out_srgb = fps._lin_to_srgb_f32(out_lin)
        lum_all = out_srgb @ fps._LUMA_W
        lab_all = srgb_u8_to_lab((out_srgb * np.float32(255.0)).reshape(1, -1, 3)).reshape(-1, 3)
        chroma_all = np.hypot(lab_all[:, 1], lab_all[:, 2])

        m = len(indices)
        f_zones_sub = self.film_zones_arr[indices]
        w_sub = self.weights[indices]
        w_sum = float(np.sum(w_sub))

        t_lin_bins = np.empty((m, 10, 3), dtype=np.float32)
        p02_sims = np.empty(m, dtype=np.float64)
        p98_sims = np.empty(m, dtype=np.float64)
        chr_ratios = np.empty(m, dtype=np.float64)
        for k, idx in enumerate(indices):
            ii = int(idx)
            s0, s1 = self.slices[ii]
            li = lum_all[s0:s1]
            order = np.argsort(li)
            slum = li[order]
            n = slum.shape[0]
            p02_sims[k] = float(slum[min(n - 1, int(0.02 * (n - 1)))])
            p98_sims[k] = float(slum[min(n - 1, int(0.98 * (n - 1)))])
            chr_ratios[k] = float(np.mean(chroma_all[s0:s1])) / max(self.film_chroma_arr[ii], 1e-6)
            slin = out_lin[s0:s1][order]
            for b in range(10):
                lo = (b * n) // 10
                hi = max(lo + 1, ((b + 1) * n) // 10)
                t_lin_bins[k, b] = np.median(slin[lo:hi], axis=0)

        t_srgb_bins = fps._lin_to_srgb_f32(t_lin_bins)
        t_zones_sub = srgb_u8_to_lab((t_srgb_bins * np.float32(255.0)).reshape(1, -1, 3)).reshape(m, 10, 3)
        p_des = delta_e_2000(f_zones_sub, t_zones_sub).mean(axis=1).astype(np.float64)
        c_des = np.hypot(
            t_zones_sub[:, :, 1] - f_zones_sub[:, :, 1],
            t_zones_sub[:, :, 2] - f_zones_sub[:, :, 2],
        ).mean(axis=1).astype(np.float64)

        scaled = fps._lin_to_srgb_f32(
            t_lin_bins[None, ...] * (np.float32(2.0) ** fps._EV_GRID)[:, None, None, None]
        )
        ev_labs = srgb_u8_to_lab((scaled * np.float32(255.0)).reshape(len(fps._EV_GRID), -1, 3)).reshape(
            len(fps._EV_GRID), m, 10, 3
        )
        ev_des = delta_e_2000(np.broadcast_to(f_zones_sub[None, ...], ev_labs.shape), ev_labs).mean(axis=2)
        ev_aligned_des = ev_des.min(axis=0).astype(np.float64)

        p02_pens = np.maximum(0.0, p02_sims - self.film_p02_arr[indices] - 0.015) * 100.0
        con_pens = np.maximum(0.0, 0.80 - (p98_sims - p02_sims)) * 100.0

        # Exclude pixls_gold_pond lab outlier from the chroma_ratio richness penalty
        keep_chr = self.is_not_pond[indices]
        if np.any(keep_chr):
            chr_r_pen = float(np.sum(w_sub[keep_chr] * chr_ratios[keep_chr]) / np.sum(w_sub[keep_chr]))
        else:
            chr_r_pen = float(np.sum(w_sub * chr_ratios) / w_sum)

        terms = _r2_obj_from_terms(
            w_ev_de=float(np.sum(w_sub * ev_aligned_des) / w_sum),
            w_paired=float(np.sum(w_sub * p_des) / w_sum),
            w_chroma=float(np.sum(w_sub * c_des) / w_sum),
            chroma_ratio=chr_r_pen,
            w_p02_pen=float(np.sum(w_sub * p02_pens) / w_sum),
            w_con_pen=float(np.sum(w_sub * con_pens) / w_sum),
            x=xc,
        )
        return terms["total"] + box_pen


def _fit_r2(
    model: EmulsionModel,
    evaluator: R2BatchEvaluator,
    paper_name: str,
    indices: np.ndarray,
    starts: list[np.ndarray],
    *,
    maxfev: int,
    maxiter: int,
) -> tuple[np.ndarray, float, int]:
    best_x = starts[0].copy()
    best_val = float("inf")
    total_evals = 0
    bounds = list(zip(R2_LO.tolist(), R2_HI.tolist()))

    def _fn(x: np.ndarray) -> float:
        nonlocal total_evals
        total_evals += 1
        return evaluator.objective(model, x, paper_name, indices)

    for s in starts:
        res = minimize(
            _fn,
            np.clip(s, R2_LO, R2_HI),
            method="Powell",
            bounds=bounds,
            options={"xtol": 1.5e-2, "ftol": 1.5e-2, "maxiter": maxiter, "maxfev": maxfev},
        )
        xc = np.clip(res.x, R2_LO, R2_HI)
        val = float(res.fun)
        if val < best_val:
            best_val = val
            best_x = xc.copy()
    return best_x, best_val, total_evals


def _eval_hue_diag_bundle(
    renders_by_pid: dict[str, np.ndarray],
    film_by_pid: dict[str, np.ndarray],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pid in HUE_DIAG_PAIR_IDS:
        out[pid] = _hue_region_stats(renders_by_pid[pid], film_by_pid[pid])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Kodak Gold 200 V2 Round 2 (VLM-guided anti-hedge fit + 4-paper A/B).")
    ap.add_argument("--stock", default="Gold200")
    ap.add_argument("--baseline", type=Path, default=fps.DEFAULT_BASELINE)
    ap.add_argument("--r1-json", type=Path, default=fps.DEFAULT_OUT_DIR / "v2_r1_results.json")
    ap.add_argument("--out-dir", type=Path, default=fps.DEFAULT_OUT_DIR)
    ap.add_argument("--sheets-dir", type=Path, default=fps.DEFAULT_OUT_DIR / "vlm_sheets_v2_r2")
    ap.add_argument("--opt-max-edge", type=int, default=96)
    ap.add_argument("--maxfev", type=int, default=360)
    ap.add_argument("--maxiter", type=int, default=5)
    ap.add_argument("--loocv-maxfev", type=int, default=260)
    ap.add_argument("--loocv-maxiter", type=int, default=4)
    args = ap.parse_args()

    t_start = time.perf_counter()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    r1_data = json.loads(args.r1_json.read_text(encoding="utf-8"))
    all_pairs: list[dict[str, Any]] = baseline["pairs"]
    scorable = [p for p in all_pairs if p.get("usable_for_scoring")]
    scorable_no_pond = [p for p in scorable if p["pair_id"] != OUTLIER_PAIR_ID]
    r1_by_pid = {r["pair_id"]: r for r in r1_data["pairs"]}

    # Preload cached film/v560/r1/digital images and enrich baseline metrics
    film_by_pid: dict[str, np.ndarray] = {}
    v560_by_pid: dict[str, np.ndarray] = {}
    r1_img_by_pid: dict[str, np.ndarray] = {}
    dig_by_pid: dict[str, np.ndarray] = {}
    for p in all_pairs:
        pid = p["pair_id"]
        cdir = Path(p["cache"]["digital_lin_rec2020_npy"]).parent
        film_u8 = fps._load_png_rgb(p["cache"]["film_srgb_u8_png"])
        v560_u8 = fps._load_png_rgb(p["cache"]["v560_srgb_u8_png"])
        r1_u8 = fps._load_png_rgb(cdir / "v2_r1_srgb_u8.png")
        dig_u8 = fps._load_png_rgb(p["cache"]["digital_disp_jpg"])
        film_by_pid[pid] = film_u8
        v560_by_pid[pid] = v560_u8
        r1_img_by_pid[pid] = r1_u8
        dig_by_pid[pid] = dig_u8
        if p.get("usable_for_scoring"):
            p["sim"].update(fps._tonal_chroma_stats(v560_u8, film_u8))
            p["digital"].update(fps._tonal_chroma_stats(dig_u8, film_u8))

    v560_scorable = [p["sim"] for p in scorable]
    v560_no_pond = [p["sim"] for p in scorable_no_pond]
    r1_scorable = [r1_by_pid[p["pair_id"]]["phys_fit"] for p in scorable]
    r1_no_pond = [r1_by_pid[p["pair_id"]]["phys_fit"] for p in scorable_no_pond]

    print(f"[1/6] Loading EmulsionModel('{args.stock}') | 23 scorable (12 sources) / 22 excl. {OUTLIER_PAIR_ID} (11 sources) ...")
    model = EmulsionModel.cached(args.stock)
    diag_dp = model.calibration_diagnostics("crystal_archive_dp_ii")
    if not diag_dp["wgpu_available"]:
        raise RuntimeError(f"WGPU required: {diag_dp['wgpu_unavailable_reason']}")
    print(f"      WGPU ready. dp_ii midscale_rmse={diag_dp['midscale_rmse_density']:.5f}")

    # Step 1: Evaluate exact VLM seed recipe (0-iter) on ALL 4 papers
    print("[2/6] Step 1: Evaluating exact VLM seed (0-iter) on ALL 4 optical papers ...")
    paper_seed_results: list[dict[str, Any]] = []
    seed_renders_by_paper: dict[str, dict[int, np.ndarray]] = {}
    for pn in PAPER_LIST:
        p_seed = _vec_to_params(R2_SEED, pn)
        ms_seed, renders_seed = fps._eval_full_res(model, p_seed, scorable, return_renders=True)
        seed_renders_by_paper[pn] = renders_seed
        idx_map = {p["pair_id"]: i for i, p in enumerate(scorable)}
        ms_no_pond = [ms_seed[idx_map[p["pair_id"]]] for p in scorable_no_pond]

        agg_src = fps._agg_metrics(ms_seed, scorable, per_source_weight=True, v560_ref=v560_scorable)
        agg_u = fps._agg_metrics(ms_seed, scorable, weighted=False, v560_ref=v560_scorable)
        agg_src_np = fps._agg_metrics(ms_no_pond, scorable_no_pond, per_source_weight=True, v560_ref=v560_no_pond)
        agg_u_np = fps._agg_metrics(ms_no_pond, scorable_no_pond, weighted=False, v560_ref=v560_no_pond)

        terms_ex_pond = _full_res_r2_obj(ms_seed, scorable, p_seed, exclude_pond_from_chroma_pen=True)
        terms_inc_pond = _full_res_r2_obj(ms_seed, scorable, p_seed, exclude_pond_from_chroma_pen=False)
        hue_diag = _eval_hue_diag_bundle(
            {pid: renders_seed[int(next(p for p in scorable if p["pair_id"] == pid)["idx"])] for pid in HUE_DIAG_PAIR_IDS},
            film_by_pid,
        )
        row = {
            "paper_name": pn,
            "paper_short": PAPER_SHORT[pn],
            "params": asdict(p_seed),
            "obj_ex_pond_chr_pen": round(terms_ex_pond["total"], 4),
            "obj_inc_pond_chr_pen": round(terms_inc_pond["total"], 4),
            "obj_terms": {k: round(v, 4) for k, v in terms_ex_pond.items()},
            "with_pond_per_source": agg_src,
            "with_pond_unweighted": agg_u,
            "no_pond_per_source": agg_src_np,
            "no_pond_unweighted": agg_u_np,
            "hue_diag": hue_diag,
        }
        paper_seed_results.append(row)
        print(
            f"      {pn:24s} | obj={terms_ex_pond['total']:6.3f} (incP={terms_inc_pond['total']:6.3f}) | "
            f"src_pDE={agg_src['paired_zone_de']:6.3f} evDE={agg_src['ev_aligned_de']:6.3f} cDE={agg_src['chroma_de']:6.3f} | "
            f"ChrR={agg_src['chroma_ratio']:.3f} (noP={agg_src_np['chroma_ratio']:.3f}) "
            f"Con={agg_src['contrast_sim']:.3f} P02={agg_src['p02_sim']:.3f} dL={agg_src['dL']:+.2f} "
            f"da={agg_src['da']:+.2f} db={agg_src['db']:+.2f}"
        )

    # Also build baseline hue diagnostics for Digital, v5.6.0, and V2 R1
    ref_hue_diag = {
        "digital": _eval_hue_diag_bundle(dig_by_pid, film_by_pid),
        "v560": _eval_hue_diag_bundle(v560_by_pid, film_by_pid),
        "v2_r1": _eval_hue_diag_bundle(r1_img_by_pid, film_by_pid),
    }

    # Generate 4-paper A/B comparison strip at VLM seed
    args.sheets_dir.mkdir(parents=True, exist_ok=True)
    ab_rows = []
    for pid in PAPER_AB_PAIR_IDS:
        p = next(x for x in scorable if x["pair_id"] == pid)
        ii = int(p["idx"])
        panels: list[tuple[str, np.ndarray]] = [("Digital", dig_by_pid[pid])]
        for pn in PAPER_LIST:
            ps = PAPER_SHORT[pn]
            panels.append((ps, seed_renders_by_paper[pn][ii]))
        panels.append(("Real Film", film_by_pid[pid]))
        hdr = (
            f"PAPER A/B @ VLM Seed (pb=0.55 ev=+0.15 wr=+0.015 wb=-0.020 dir=0.28 g2r=0.14 pg=0.98 ng=1.00 dm=0.010) | "
            f"{pid} [{p['qa_group']}] src={fps._short_source(p['source_page'])}"
        )
        ab_rows.append((hdr, panels))
    paper_ab_path = args.sheets_dir / "paper_ab_strip.jpg"
    fps._make_contact_sheet(
        ab_rows,
        paper_ab_path,
        panel_h=260,
        target_w=320,
        quality=92,
        subsampling=0,
        header_scale=0.42,
        bar_scale=0.42,
    )
    print(f"      Saved 4-paper A/B strip: {paper_ab_path}")

    # Pick top 2 papers for bounded fit + 12-fold LOOCV:
    # Always include crystal_archive_dp_ii + best alternative among the other 3 papers.
    ranked_seed = sorted(paper_seed_results, key=lambda r: r["obj_ex_pond_chr_pen"])
    if ranked_seed[0]["paper_name"] == "crystal_archive_dp_ii":
        top2_papers = ["crystal_archive_dp_ii", ranked_seed[1]["paper_name"]]
    else:
        top2_papers = [ranked_seed[0]["paper_name"], "crystal_archive_dp_ii"]
    print(f"      -> Top 2 papers for fit + 12-fold LOOCV: {top2_papers}")

    # Step 2: Bounded fit + 12-fold grouped-by-source_page LOOCV on top 2 papers
    print(f"[3/6] Building R2 batched WGPU evaluator (max_edge={args.opt_max_edge}) ...")
    evaluator = R2BatchEvaluator(scorable, max_edge=args.opt_max_edge)
    print(f"      Packed {len(scorable)} frames -> {evaluator.packed_rgb.shape[0]:,} pixels")
    all_idx = np.arange(len(scorable), dtype=np.intp)
    source_pages = sorted({p["source_page"] for p in scorable})

    # Multi-start seeds strictly inside R2 bounds
    s0 = R2_SEED.copy()
    s1 = R2_SEED.copy()
    s1[5] = 0.65  # higher paper blend
    s1[3] = 0.33  # stronger DIR couplers
    s1[1] = 0.024 # slightly warmer R
    s1[2] = -0.028 # slightly warmer B
    s2 = R2_SEED.copy()
    s2[0] = 0.08  # slightly lower EV
    s2[6] = 1.04  # slightly punchier paper gamma
    s2[7] = 1.03  # slightly higher neg gamma

    candidate_fits: dict[str, Any] = {}
    candidate_loocv_by_paper: dict[str, dict[str, dict[str, Any]]] = {}

    for pn in top2_papers:
        print(f"[4/6] Fitting + 12-fold LOOCV for paper='{pn}' ...")
        t_f0 = time.perf_counter()
        x_fit, opt_obj, evals = _fit_r2(
            model,
            evaluator,
            pn,
            all_idx,
            [s0, s1, s2],
            maxfev=args.maxfev,
            maxiter=args.maxiter,
        )
        fit_time = time.perf_counter() - t_f0
        p_fit = _vec_to_params(x_fit, pn)
        ms_fit, renders_fit_sc = fps._eval_full_res(model, p_fit, scorable, return_renders=True)
        terms_ex = _full_res_r2_obj(ms_fit, scorable, p_fit, exclude_pond_from_chroma_pen=True)
        terms_inc = _full_res_r2_obj(ms_fit, scorable, p_fit, exclude_pond_from_chroma_pen=False)
        idx_map = {p["pair_id"]: i for i, p in enumerate(scorable)}
        ms_fit_np = [ms_fit[idx_map[p["pair_id"]]] for p in scorable_no_pond]

        print(
            f"      FIT {pn:24s} ({fit_time:.1f}s, {evals} evals) | opt_obj={opt_obj:.4f} full_obj={terms_ex['total']:.4f} "
            f"(incP={terms_inc['total']:.4f})"
        )
        for nm, val, lo, hi, sd in zip(R2_NAMES, x_fit, R2_LO, R2_HI, R2_SEED):
            tag = " [AT LO]" if abs(val - lo) < 1e-4 else (" [AT HI]" if abs(val - hi) < 1e-4 else "")
            print(f"        {nm:20s} = {val:+8.4f}  (seed {sd:+.4f}, bounds [{lo:+.3f}, {hi:+.3f}]){tag}")
        print(f"        wb_r - wb_b          = {x_fit[1]-x_fit[2]:+8.4f}  (target >= +0.0150)")

        # 12-fold grouped-by-source_page LOOCV (zero leakage: starts at exact VLM seed s0!)
        t_cv0 = time.perf_counter()
        loocv_by_pid: dict[str, dict[str, Any]] = {}
        folds: list[dict[str, Any]] = []
        for fi, sp in enumerate(source_pages):
            hold_pos = [i for i, p in enumerate(scorable) if p["source_page"] == sp]
            train_pos = np.array([i for i, p in enumerate(scorable) if p["source_page"] != sp], dtype=np.intp)
            hold_pairs = [scorable[i] for i in hold_pos]
            x_fold, f_opt, f_evals = _fit_r2(
                model,
                evaluator,
                pn,
                train_pos,
                [s0],
                maxfev=args.loocv_maxfev,
                maxiter=args.loocv_maxiter,
            )
            p_fold = _vec_to_params(x_fold, pn)
            hold_ms, _ = fps._eval_full_res(model, p_fold, hold_pairs, return_renders=False)
            for hp, hm in zip(hold_pairs, hold_ms):
                loocv_by_pid[hp["pair_id"]] = hm
            fold_de = round(float(np.mean([m["paired_zone_de"] for m in hold_ms])), 3)
            v560_de = round(float(np.mean([hp["sim"]["paired_zone_de"] for hp in hold_pairs])), 3)
            r1_de = round(float(np.mean([r1_by_pid[hp["pair_id"]]["phys_fit"]["paired_zone_de"] for hp in hold_pairs])), 3)
            folds.append({
                "fold": fi + 1,
                "source_page": sp,
                "held_out_count": len(hold_pairs),
                "held_out_pair_ids": [hp["pair_id"] for hp in hold_pairs],
                "train_count": len(train_pos),
                "evals": f_evals,
                "train_obj": round(f_opt, 4),
                "held_out_paired_zone_de": fold_de,
                "held_out_v560_paired_zone_de": v560_de,
                "held_out_r1_paired_zone_de": r1_de,
                "delta_vs_v560": round(fold_de - v560_de, 3),
                "delta_vs_r1": round(fold_de - r1_de, 3),
                "params": asdict(p_fold),
            })
            print(
                f"      Fold {fi+1:2d}/{len(source_pages)} ({fps._short_source(sp):18s}, n={len(hold_pairs)}) | "
                f"CV={fold_de:5.2f} v560={v560_de:5.2f} R1={r1_de:5.2f} | "
                f"pb={p_fold.paper_blend:.2f} ev={p_fold.ev_offset:+.2f} wr={p_fold.wb_shift_r_log:+.3f} "
                f"wb={p_fold.wb_shift_b_log:+.3f} dir={p_fold.dir_strength:.2f} pg={p_fold.paper_gamma:.2f} ng={p_fold.neg_gamma_scale:.2f}"
            )
        cv_time = time.perf_counter() - t_cv0
        ms_cv = [loocv_by_pid[p["pair_id"]] for p in scorable]
        ms_cv_np = [loocv_by_pid[p["pair_id"]] for p in scorable_no_pond]
        hue_fit = _eval_hue_diag_bundle(
            {pid: renders_fit_sc[int(next(p for p in scorable if p["pair_id"] == pid)["idx"])] for pid in HUE_DIAG_PAIR_IDS},
            film_by_pid,
        )
        candidate_loocv_by_paper[pn] = loocv_by_pid
        candidate_fits[pn] = {
            "paper_name": pn,
            "paper_short": PAPER_SHORT[pn],
            "fit_runtime_s": round(fit_time, 2),
            "cv_runtime_s": round(cv_time, 2),
            "fit_evals": evals,
            "opt_obj": round(opt_obj, 4),
            "full_res_obj_ex_pond": round(terms_ex["total"], 4),
            "full_res_obj_inc_pond": round(terms_inc["total"], 4),
            "obj_terms": {k: round(v, 4) for k, v in terms_ex.items()},
            "params": asdict(p_fit),
            "fit_with_pond_per_source": fps._agg_metrics(ms_fit, scorable, per_source_weight=True, v560_ref=v560_scorable),
            "fit_with_pond_unweighted": fps._agg_metrics(ms_fit, scorable, weighted=False, v560_ref=v560_scorable),
            "fit_no_pond_per_source": fps._agg_metrics(ms_fit_np, scorable_no_pond, per_source_weight=True, v560_ref=v560_no_pond),
            "fit_no_pond_unweighted": fps._agg_metrics(ms_fit_np, scorable_no_pond, weighted=False, v560_ref=v560_no_pond),
            "loocv_with_pond_per_source": fps._agg_metrics(ms_cv, scorable, per_source_weight=True, v560_ref=v560_scorable),
            "loocv_with_pond_unweighted": fps._agg_metrics(ms_cv, scorable, weighted=False, v560_ref=v560_scorable),
            "loocv_no_pond_per_source": fps._agg_metrics(ms_cv_np, scorable_no_pond, per_source_weight=True, v560_ref=v560_no_pond),
            "loocv_no_pond_unweighted": fps._agg_metrics(ms_cv_np, scorable_no_pond, weighted=False, v560_ref=v560_no_pond),
            "loocv_folds": folds,
            "hue_diag": hue_fit,
        }

    # Winner by full-res anti-hedge objective
    win_paper = min(top2_papers, key=lambda pn: candidate_fits[pn]["full_res_obj_ex_pond"])
    win_cand = candidate_fits[win_paper]
    win_params = PhysicsParams(**win_cand["params"])
    win_loocv_by_pid = candidate_loocv_by_paper[win_paper]
    print(f"\n-> WINNING PAPER: {win_paper} (full_obj={win_cand['full_res_obj_ex_pond']:.4f})")

    # Step 3: Render winning V2 R2 for ALL 24 pairs & cache (keeping v2_r1_* and v2_0fit_* intact!)
    print(f"[5/6] Caching v2_r2_srgb_u8.png + v2_r2_disp.jpg for all {len(all_pairs)} pairs ...")
    ms_r2_all, renders_r2_all = fps._eval_full_res(model, win_params, all_pairs, return_renders=True)
    # Also compute seed render metrics on the winning paper for completeness
    seed_win_params = _vec_to_params(R2_SEED, win_paper)
    ms_seed_win_all, _ = fps._eval_full_res(model, seed_win_params, all_pairs, return_renders=False)

    cache_paths_by_pid: dict[str, dict[str, str]] = {}
    for p in all_pairs:
        pid = p["pair_id"]
        cdir = Path(p["cache"]["digital_lin_rec2020_npy"]).parent
        pf_png = cdir / "v2_r2_srgb_u8.png"
        pf_jpg = cdir / "v2_r2_disp.jpg"
        fps._save_png_rgb(renders_r2_all[int(p["idx"])], pf_png)
        fps._save_disp_jpg(renders_r2_all[int(p["idx"])], pf_jpg, max_edge=960)
        cache_paths_by_pid[pid] = {
            "v2_r2_srgb_u8_png": str(pf_png),
            "v2_r2_disp_jpg": str(pf_jpg),
        }

    # Step 4: Parity, timings, DR wedge
    print("[6/6] Running WGPU parity/timing (33^3 vs 65^3 vs direct), DR wedge, and VLM R2 sheets ...")
    parity_targets = [
        next(p for p in scorable if p["pair_id"] == "r_1f84gbp_gold_1_red_cliffs"),
        next(p for p in scorable if p["pair_id"] == "phillipreeve_2022_gold200_mountains"),
    ]
    parity_results = [fps._bench_parity_and_timings(model, win_params, tp) for tp in parity_targets]
    dr_wedge = fps._eval_dr_wedge(model, win_params)
    # Annotate expected mild warm wb_r != wb_b mid-gray spread separately
    wb_sep = win_params.wb_shift_r_log - win_params.wb_shift_b_log
    dr_wedge["expected_warm_wb_note"] = (
        f"Intentional Kodak Gold warm bias wb_r-wb_b={wb_sep:+.4f} log creates mild mid-gray RGB spread "
        f"(print={dr_wedge['print_mid_max_rgb_spread']:.4f}, base={dr_wedge['base_mid_max_rgb_spread']:.4f})."
    )
    diag_win = model.calibration_diagnostics(win_paper)

    # Build per-pair records
    pair_records: list[dict[str, Any]] = []
    for p, m_seed, m_r2 in zip(all_pairs, ms_seed_win_all, ms_r2_all):
        pid = p["pair_id"]
        usable = bool(p.get("usable_for_scoring"))
        v560_m = p["sim"] if usable else p["diagnostic_raw_metrics_if_unusable"]["sim"]
        dig_m = p["digital"] if usable else p["diagnostic_raw_metrics_if_unusable"]["digital"]
        r1_rec = r1_by_pid[pid]
        r1_m = r1_rec["phys_fit"]
        cv_m = win_loocv_by_pid.get(pid)
        cache_merged = dict(r1_rec["cache"])
        cache_merged.update(cache_paths_by_pid[pid])
        pair_records.append({
            "idx": int(p["idx"]),
            "pair_id": pid,
            "scene": p["scene"],
            "scene_bucket": p["scene_bucket"],
            "alignment": p["alignment"],
            "source_page": p["source_page"],
            "credit": p["credit"],
            "qa_status": p["qa_status"],
            "qa_group": p["qa_group"],
            "flags": p["flags"],
            "notes": p.get("notes", ""),
            "usable_for_scoring": usable,
            "is_pond_outlier": pid == OUTLIER_PAIR_ID,
            "unusable_reason": p.get("unusable_reason"),
            "cache": cache_merged,
            "digital": dig_m,
            "v560": v560_m,
            "v2_r1": r1_m,
            "v2_r2_seed": m_seed,
            "v2_r2": m_r2,
            "v2_r2_loocv": cv_m,
            "delta_r2_vs_v560": round(float(m_r2["paired_zone_de"]) - float(v560_m["paired_zone_de"]), 3),
            "delta_r2_vs_r1": round(float(m_r2["paired_zone_de"]) - float(r1_m["paired_zone_de"]), 3),
            "delta_r2_vs_raw_dig": round(float(m_r2["paired_zone_de"]) - float(dig_m["paired_zone_de"]), 3),
            "delta_loocv_vs_v560": round(float(cv_m["paired_zone_de"]) - float(v560_m["paired_zone_de"]), 3) if cv_m else None,
        })

    scorable_recs = [r for r in pair_records if r["usable_for_scoring"]]
    scorable_recs_np = [r for r in scorable_recs if not r["is_pond_outlier"]]
    clean_recs = [r for r in scorable_recs if r["qa_group"] == "clean"]
    flagged_recs = [r for r in scorable_recs if r["qa_group"] == "flagged"]

    def _summarize(recs: list[dict[str, Any]], *, per_source_weight: bool, weighted: bool = False) -> dict[str, Any]:
        ps = [next(p for p in scorable if p["pair_id"] == r["pair_id"]) for r in recs]
        vrefs = [r["v560"] for r in recs]
        return {
            "raw_digital": fps._agg_metrics([r["digital"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight),
            "v560": fps._agg_metrics([r["v560"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight),
            "v2_r1": fps._agg_metrics([r["v2_r1"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight, v560_ref=vrefs),
            "v2_r2_seed": fps._agg_metrics([r["v2_r2_seed"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight, v560_ref=vrefs),
            "v2_r2": fps._agg_metrics([r["v2_r2"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight, v560_ref=vrefs),
            "v2_r2_loocv": fps._agg_metrics([r["v2_r2_loocv"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight, v560_ref=vrefs),
        }

    summary = {
        "all_23_per_source": _summarize(scorable_recs, per_source_weight=True),
        "all_23_unweighted": _summarize(scorable_recs, per_source_weight=False),
        "excl_pond_22_per_source": _summarize(scorable_recs_np, per_source_weight=True),
        "excl_pond_22_unweighted": _summarize(scorable_recs_np, per_source_weight=False),
        "clean_only_unweighted": _summarize(clean_recs, per_source_weight=False),
        "flagged_only_unweighted": _summarize(flagged_recs, per_source_weight=False),
    }

    # Generate 4 high-res VLM R2 verification sheets:
    # Columns: Digital | v5.6.0 | V2 R1 (hedged) | V2 R2 (VLM-guided) | Real Film
    ranked_sc = sorted(scorable_recs, key=lambda r: r["v2_r2"]["paired_zone_de"])
    sheet_paths: list[str] = []
    for si in range(0, len(ranked_sc), 6):
        chunk = ranked_sc[si : si + 6]
        rows = []
        for j, rec in enumerate(chunk):
            pid = rec["pair_id"]
            mr2 = rec["v2_r2"]
            mr1 = rec["v2_r1"]
            pond_tag = " [POND OUTLIER]" if rec["is_pond_outlier"] else ""
            title = (
                f"#{si + j + 1} {pid} [{rec['qa_group']}]{pond_tag} src={fps._short_source(rec['source_page'])} | "
                f"Raw:{rec['digital']['paired_zone_de']:.2f} v560:{rec['v560']['paired_zone_de']:.2f} "
                f"R1:{mr1['paired_zone_de']:.2f} R2:{mr2['paired_zone_de']:.2f} ev:{mr2['ev_aligned_de']:.2f} "
                f"cDE:{mr2['chroma_de']:.2f} dL:{mr2['dL']:+.1f} P02:{mr2['p02_sim']:.3f}({mr2['p02_film']:.3f}) "
                f"Con:{mr2['contrast_sim']:.2f} ChrR:{mr2['chroma_ratio']:.2f}"
            )
            panels = [
                (f"Digital dE={rec['digital']['paired_zone_de']:.2f} ChrR={rec['digital']['chroma_ratio']:.2f}", dig_by_pid[pid]),
                (f"v5.6.0 dE={rec['v560']['paired_zone_de']:.2f} ChrR={rec['v560']['chroma_ratio']:.2f}", v560_by_pid[pid]),
                (f"V2 R1 (hedged) dE={mr1['paired_zone_de']:.2f} ChrR={mr1['chroma_ratio']:.2f}", r1_img_by_pid[pid]),
                (f"V2 R2 (VLM-guided) dE={mr2['paired_zone_de']:.2f} ChrR={mr2['chroma_ratio']:.2f}", renders_r2_all[rec["idx"]]),
                (f"Real Film P02={mr2['p02_film']:.3f} C={mr2['contrast_film']:.2f}", film_by_pid[pid]),
            ]
            rows.append((title, panels))
        sp = args.sheets_dir / f"sheet_{(si // 6) + 1}.jpg"
        fps._make_contact_sheet(
            rows,
            sp,
            panel_h=280,
            target_w=360,
            quality=92,
            subsampling=0,
            header_scale=0.44,
            bar_scale=0.39,
        )
        sheet_paths.append(str(sp))

    # Build group aggregations mapped cleanly to v2_r2 keys
    def _group_r2(recs: list[dict[str, Any]], key_fn: Any) -> list[dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            groups.setdefault(str(key_fn(r)), []).append(r)
        out = []
        for k, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            def _avg(fn: Any) -> float:
                return round(float(np.mean([fn(x) for x in rs])), 3)
            out.append({
                "key": k,
                "count": len(rs),
                "raw_digital_de": _avg(lambda r: r["digital"]["paired_zone_de"]),
                "v560_de": _avg(lambda r: r["v560"]["paired_zone_de"]),
                "v2_r1_de": _avg(lambda r: r["v2_r1"]["paired_zone_de"]),
                "v2_r2_de": _avg(lambda r: r["v2_r2"]["paired_zone_de"]),
                "v2_r2_loocv_de": _avg(lambda r: r["v2_r2_loocv"]["paired_zone_de"]),
                "v2_r2_chroma_ratio": _avg(lambda r: r["v2_r2"]["chroma_ratio"]),
                "delta_r2_vs_v560": round(_avg(lambda r: r["v2_r2"]["paired_zone_de"]) - _avg(lambda r: r["v560"]["paired_zone_de"]), 3),
                "delta_r2_vs_r1": round(_avg(lambda r: r["v2_r2"]["paired_zone_de"]) - _avg(lambda r: r["v2_r1"]["paired_zone_de"]), 3),
            })
        return out

    results = {
        "schema_version": 2,
        "tag": "v2_r2",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stock_datasheet": args.stock,
        "stock_id": baseline["stock_id"],
        "baseline_preset_version": baseline["preset_version"],
        "baseline_path": str(args.baseline),
        "r1_results_path": str(args.r1_json),
        "outlier_excluded_from_chroma_pen": OUTLIER_PAIR_ID,
        "weights": {"mode": "per_source_equal_1.0", "clean": 1.0, "flagged": 0.6},
        "objective_formula": (
            "0.55*src_mean(ev_aligned_de) + 0.45*src_mean(paired_zone_de) + 0.30*src_mean(chroma_de) "
            "+ 6.0*max(0, 0.95-chroma_ratio_no_pond) + 4.0*max(0, chroma_ratio_no_pond-1.08) "
            "+ 4.0*max(0, 0.015-(wb_shift_r_log-wb_shift_b_log)) "
            "+ 0.15*src_mean(max(0, P02_sim-P02_film-0.015)*100) "
            "+ 0.10*src_mean(max(0, 0.80-(P98_sim-P02_sim))*100) "
            "+ 0.20*mean(((x-vlm_seed)/sigma)^2)"
        ),
        "param_specs": [
            {"name": n, "lo": lo, "hi": hi, "vlm_seed": sd, "prior_sigma": sg}
            for n, lo, hi, sd, sg in R2_PARAM_SPECS
        ],
        "counts": {
            **baseline["counts"],
            "scorable_excl_pond": len(scorable_no_pond),
            "unique_sources_excl_pond": len({p["source_page"] for p in scorable_no_pond}),
        },
        "paper_seed_ab": paper_seed_results,
        "top2_optical_papers": top2_papers,
        "winning_optical_paper": win_paper,
        "fitted_params": asdict(win_params),
        "fit_runtime_s": win_cand["fit_runtime_s"],
        "cv_runtime_s": win_cand["cv_runtime_s"],
        "fit_evals": win_cand["fit_evals"],
        "fit_obj_ex_pond": win_cand["full_res_obj_ex_pond"],
        "fit_obj_inc_pond": win_cand["full_res_obj_inc_pond"],
        "fit_obj_terms": win_cand["obj_terms"],
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "candidate_fits": candidate_fits,
        "calibration_diagnostics": diag_win,
        "ref_hue_diag": ref_hue_diag,
        "winner_hue_diag": win_cand["hue_diag"],
        "summary": summary,
        "loocv_folds": win_cand["loocv_folds"],
        "per_source_page": _group_r2(scorable_recs, lambda r: r["source_page"]),
        "per_scene_bucket": _group_r2(scorable_recs, lambda r: r["scene_bucket"]),
        "parity_and_timings": parity_results,
        "dr_wedge": dr_wedge,
        "qa_sheets": sheet_paths,
        "paper_ab_strip": str(paper_ab_path),
        "pairs": pair_records,
    }

    out_json = args.out_dir / "v2_r2_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print crisp final summary
    print("\n================ 4-PAPER VLM SEED (0-iter, 12-source equal) ================")
    for r in paper_seed_results:
        s = r["with_pond_per_source"]
        sn = r["no_pond_per_source"]
        print(
            f"{r['paper_name']:24s} | obj={r['obj_ex_pond_chr_pen']:6.3f} | pDE={s['paired_zone_de']:6.3f} "
            f"evDE={s['ev_aligned_de']:6.3f} cDE={s['chroma_de']:6.3f} | ChrR={s['chroma_ratio']:.3f} (noP={sn['chroma_ratio']:.3f}) "
            f"Con={s['contrast_sim']:.3f} P02={s['p02_sim']:.3f} dL={s['dL']:+.2f} da={s['da']:+.2f} db={s['db']:+.2f}"
        )

    for grp_lbl, grp_key in [
        ("ALL 23 (12 sources)", "all_23_per_source"),
        ("ALL 23 (unweighted)", "all_23_unweighted"),
        ("EXCL POND 22 (11 sources)", "excl_pond_22_per_source"),
    ]:
        g = summary[grp_key]
        print(f"\n================ {grp_lbl} ================")
        for lbl, key in [
            ("RawDig->Film ", "raw_digital"),
            ("v5.6.0       ", "v560"),
            ("V2 R1 (hedge)", "v2_r1"),
            ("V2 R2 Seed   ", "v2_r2_seed"),
            ("V2 R2 Fit    ", "v2_r2"),
            ("12-Fold LOOCV", "v2_r2_loocv"),
        ]:
            m = g[key]
            extra = ""
            if "vs_v560" in m:
                v = m["vs_v560"]
                extra = f"  ({v['improved']}W/{v['flat']}F/{v['regressed']}L vs v5.6.0)"
            print(
                f"{lbl}: pDE={m['paired_zone_de']:6.3f} evDE={m['ev_aligned_de']:6.3f} cDE={m['chroma_de']:6.3f} "
                f"ChrR={m['chroma_ratio']:.3f} Con={m['contrast_sim']:.3f} P02={m['p02_sim']:.3f} dL={m['dL']:+.2f} "
                f"da={m['da']:+.2f} db={m['db']:+.2f}{extra}"
            )
    p0 = parity_results[0]
    print(
        f"\nParity ({p0['pair_id']}): 33^3={p0['parity']['lut33_vs_wgpu_direct']['de_mean']:.4f}dE "
        f"(max {p0['parity']['lut33_vs_wgpu_direct']['de_max']:.4f}), "
        f"65^3={p0['parity']['lut65_vs_wgpu_direct']['de_mean']:.4f}dE "
        f"(max {p0['parity']['lut65_vs_wgpu_direct']['de_max']:.4f}), "
        f"dir={p0['timings_ms']['wgpu_direct']}ms bake33={p0['timings_ms']['wgpu_bake_33']}ms "
        f"apply33={p0['timings_ms']['wgpu_apply_33']}ms bake65={p0['timings_ms']['wgpu_bake_65']}ms "
        f"apply65={p0['timings_ms']['wgpu_apply_65']}ms"
    )
    print(
        f"DR wedge: passed={dr_wedge['passed']} print={dr_wedge['print_srgb']['dr_stops']}EV "
        f"base={dr_wedge['base_srgb']['dr_stops']}EV print_rgb_spread={dr_wedge['print_mid_max_rgb_spread']:.4f}"
    )
    print(f"Saved: {out_json}")
    print(f"Paper A/B strip: {paper_ab_path}")
    print(f"VLM R2 sheets: {sheet_paths}")
    print(f"Total runtime: {results['total_runtime_s']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
