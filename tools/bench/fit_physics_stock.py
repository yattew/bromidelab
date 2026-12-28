#!/usr/bin/env python3
"""Reusable 1-shot photochemical physics calibration & LOOCV benchmark.

Evaluates `bromidelab.pipeline.physics_emulsion.EmulsionModel` on a cached
paired digital-vs-film baseline JSON (e.g. Gold 200 smoketest), without
modifying any live BromideLab app code or preset JSONs.

Steps:
1. Zero-fit paper sweep across all 4 RA-4 papers (paper_blend=1.0, 0.60) plus
   pure Status M scanner inversion (paper_blend=0.0).
2. Bounded 9-parameter weighted fit (clean=1.0, flagged=0.5) using fast WGPU
   batched emulsion evaluation + weak L2 prior toward datasheet defaults.
3. Grouped-by-source_page Leave-One-Out Cross-Validation (LOOCV).
4. Direct WGPU vs 33^3 LUT vs 65^3 LUT vs CPU parity and timing benchmarks,
   plus -6..+4 EV neutral ramp dynamic range wedge (film_base vs print).
5. Full-resolution cached renders (phys_0fit + phys_fit) for all pairs
   (including excluded diagnostic pairs), contact sheets for visual QA, and
   JSON results output.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import minimize

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from bromidelab.pipeline.physics_emulsion import (  # noqa: E402
    PAPER_FILES,
    EmulsionModel,
    PhysicsParams,
)
from suite_color_deviation import delta_e_2000, srgb_u8_to_lab  # noqa: E402
from suite_film_sim import (  # noqa: E402
    center_crop_match_aspect,
    compute_film_metrics,
    paired_zone_lab,
)

DEFAULT_BASELINE = REPO_ROOT / ".bench" / "gold200_smoketest" / "baseline_v560.json"
DEFAULT_OUT_DIR = REPO_ROOT / ".bench" / "gold200_smoketest"
PAPER_ORDER = [
    "endura_premier",
    "crystal_archive_dp_ii",
    "portra_endura",
    "crystal_archive_type_ca",
]

# Parameter order, bounds, datasheet default, and weak L2 prior scale.
PARAM_SPECS_V1: list[tuple[str, float, float, float, float]] = [
    ("ev_offset", -1.2, 1.2, 0.0, 1.0),
    ("wb_shift_r_log", -0.18, 0.18, 0.0, 0.15),
    ("wb_shift_b_log", -0.18, 0.18, 0.0, 0.15),
    ("dir_strength", 0.0, 0.65, 0.25, 0.40),
    ("dir_green_to_red", -0.25, 0.35, 0.10, 0.25),
    ("paper_blend", 0.0, 1.0, 0.60, 0.80),
    ("paper_gamma", 0.80, 1.25, 1.0, 0.25),
    ("neg_gamma_scale", 0.85, 1.15, 1.0, 0.20),
    ("dmin_shadow_floor", 0.0, 0.06, 0.015, 0.04),
]
# Tighter V2 physical bounds keeping film crisp, punchy, and genuine.
PARAM_SPECS_V2: list[tuple[str, float, float, float, float]] = [
    ("ev_offset", -0.45, 0.65, 0.0, 0.45),
    ("wb_shift_r_log", -0.15, 0.15, 0.0, 0.12),
    ("wb_shift_b_log", -0.15, 0.15, 0.0, 0.12),
    ("dir_strength", 0.10, 0.60, 0.25, 0.30),
    ("dir_green_to_red", -0.10, 0.35, 0.10, 0.20),
    ("paper_blend", 0.0, 1.0, 0.60, 0.60),
    ("paper_gamma", 0.78, 1.25, 1.0, 0.20),
    ("neg_gamma_scale", 0.85, 1.18, 1.0, 0.15),
    ("dmin_shadow_floor", 0.0, 0.025, 0.005, 0.015),
]
PARAM_SPECS = PARAM_SPECS_V1
PARAM_NAMES = [s[0] for s in PARAM_SPECS]
PARAM_LO = np.array([s[1] for s in PARAM_SPECS], dtype=np.float64)
PARAM_HI = np.array([s[2] for s in PARAM_SPECS], dtype=np.float64)
PARAM_DEF = np.array([s[3] for s in PARAM_SPECS], dtype=np.float64)
PARAM_SIG = np.array([s[4] for s in PARAM_SPECS], dtype=np.float64)
L2_WEIGHT = 0.20
_EV_GRID = np.linspace(-2.5, 2.5, 21, dtype=np.float32)
_LUMA_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _set_active_specs(anti_mush: bool) -> None:
    global PARAM_SPECS, PARAM_NAMES, PARAM_LO, PARAM_HI, PARAM_DEF, PARAM_SIG
    PARAM_SPECS = PARAM_SPECS_V2 if anti_mush else PARAM_SPECS_V1
    PARAM_NAMES = [s[0] for s in PARAM_SPECS]
    PARAM_LO = np.array([s[1] for s in PARAM_SPECS], dtype=np.float64)
    PARAM_HI = np.array([s[2] for s in PARAM_SPECS], dtype=np.float64)
    PARAM_DEF = np.array([s[3] for s in PARAM_SPECS], dtype=np.float64)
    PARAM_SIG = np.array([s[4] for s in PARAM_SPECS], dtype=np.float64)


def _compute_weights(pairs: list[dict[str, Any]], per_source_weight: bool) -> np.ndarray:
    if not per_source_weight:
        return np.array(
            [1.0 if p["qa_group"] == "clean" else 0.5 for p in pairs],
            dtype=np.float64,
        )
    raw = np.array(
        [1.0 if p["qa_group"] == "clean" else 0.6 for p in pairs],
        dtype=np.float64,
    )
    sums: dict[str, float] = {}
    for p, w in zip(pairs, raw):
        sp = str(p["source_page"])
        sums[sp] = sums.get(sp, 0.0) + float(w)
    return np.array(
        [float(w) / max(sums[str(p["source_page"])], 1e-12) for p, w in zip(pairs, raw)],
        dtype=np.float64,
    )


def _lin_to_srgb_f32(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return np.where(
        xc <= np.float32(0.0031308),
        np.float32(12.92) * xc,
        np.float32(1.055) * np.power(np.maximum(xc, np.float32(1e-12)), np.float32(1.0 / 2.4)) - np.float32(0.055),
    ).astype(np.float32)


def _tonal_chroma_stats(test_u8: np.ndarray, film_u8: np.ndarray) -> dict[str, float]:
    t_c, f_c, _ = center_crop_match_aspect(test_u8, film_u8)
    th, tw = t_c.shape[:2]
    sc = min(1.0, 256.0 / max(tw, th))
    gw, gh = max(24, int(round(tw * sc))), max(24, int(round(th * sc)))
    t_s = cv2.resize(t_c, (gw, gh), interpolation=cv2.INTER_AREA)
    f_s = cv2.resize(f_c, (gw, gh), interpolation=cv2.INTER_AREA)
    t_lum = (t_s.astype(np.float32) / np.float32(255.0)) @ _LUMA_W
    f_lum = (f_s.astype(np.float32) / np.float32(255.0)) @ _LUMA_W
    p02_s, p98_s = [float(v) for v in np.percentile(t_lum, [2.0, 98.0])]
    p02_f, p98_f = [float(v) for v in np.percentile(f_lum, [2.0, 98.0])]
    con_s = p98_s - p02_s
    con_f = p98_f - p02_f
    t_lab = srgb_u8_to_lab(t_s)
    f_lab = srgb_u8_to_lab(f_s)
    c_s = float(np.hypot(t_lab[..., 1], t_lab[..., 2]).mean())
    c_f = float(np.hypot(f_lab[..., 1], f_lab[..., 2]).mean())
    return {
        "p02_sim": round(p02_s, 4),
        "p98_sim": round(p98_s, 4),
        "contrast_sim": round(con_s, 4),
        "p02_film": round(p02_f, 4),
        "p98_film": round(p98_f, 4),
        "contrast_film": round(con_f, 4),
        "p02_delta": round(p02_s - p02_f, 4),
        "p02_lift_pen": round(max(0.0, p02_s - p02_f - 0.015) * 100.0, 3),
        "contrast_pen": round(max(0.0, 0.80 - con_s) * 100.0, 3),
        "chroma_sim": round(c_s, 3),
        "chroma_film": round(c_f, 3),
        "chroma_ratio": round(c_s / max(c_f, 1e-6), 4),
    }


def _short_source(source_page: str) -> str:
    sp = source_page.replace("https://", "").replace("http://", "").replace("www.", "")
    if "reddit.com/r/" in sp:
        parts = sp.split("/")
        return f"r/{parts[4]}" if len(parts) > 4 else sp[:18]
    if "discuss.pixls.us/t/" in sp:
        parts = sp.split("/")
        return f"pixls/{parts[-2] if parts[-1].isdigit() and len(parts) >= 2 and not parts[-2].isalpha() else parts[-1]}"[:18]
    if "phillipreeve.net" in sp:
        return "phillipreeve"
    if "analoge-fotografie.net" in sp:
        return "analoge-foto"
    if "note.com/tetsujin96" in sp:
        return "note/tetsujin96"
    return sp.split("/")[0][:18]


def _to_u8(arr_f32: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.nan_to_num(arr_f32, nan=0.0, posinf=1.0, neginf=0.0) * 255.0), 0, 255).astype(np.uint8)


def _load_png_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _save_png_rgb(arr_u8: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_u8).save(path, format="PNG")


def _save_disp_jpg(arr_u8: np.ndarray, path: Path, max_edge: int = 960, quality: int = 90) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = arr_u8.shape[:2]
    if max(w, h) > max_edge:
        s = max_edge / float(max(w, h))
        arr_u8 = cv2.resize(arr_u8, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    Image.fromarray(arr_u8).save(path, format="JPEG", quality=quality, subsampling=1)


def _vec_to_params(x: np.ndarray, paper_name: str) -> PhysicsParams:
    xc = np.clip(x, PARAM_LO, PARAM_HI)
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


class FastBatchEvaluator:
    """Packs center-cropped downsampled digital frames for fast batched WGPU eval."""

    def __init__(
        self,
        pairs: list[dict[str, Any]],
        max_edge: int = 80,
        *,
        per_source_weight: bool = False,
        anti_mush: bool = False,
    ) -> None:
        self.pairs = pairs
        self.per_source_weight = per_source_weight
        self.anti_mush = anti_mush
        self.weights = _compute_weights(pairs, per_source_weight)
        self.film_zones: list[np.ndarray] = []
        self.film_L_mean: list[float] = []
        self.film_p02: list[float] = []
        self.film_p98: list[float] = []
        slices: list[tuple[int, int]] = []
        chunks: list[np.ndarray] = []
        cursor = 0
        for p in pairs:
            dig = np.load(p["cache"]["digital_lin_rec2020_npy"]).astype(np.float32)
            film = _load_png_rgb(p["cache"]["film_srgb_u8_png"])
            dig_c, film_c, _ = center_crop_match_aspect(dig, film)
            th, tw = dig_c.shape[:2]
            sc = min(1.0, float(max_edge) / max(tw, th))
            gw, gh = max(24, int(round(tw * sc))), max(24, int(round(th * sc)))
            dig_s = cv2.resize(dig_c, (gw, gh), interpolation=cv2.INTER_AREA).reshape(-1, 3)
            film_s = cv2.resize(film_c, (gw, gh), interpolation=cv2.INTER_AREA)
            f_lab = srgb_u8_to_lab(film_s)
            f_lum = (film_s.astype(np.float32) / np.float32(255.0)) @ _LUMA_W
            p02_f, p98_f = np.percentile(f_lum, [2.0, 98.0])
            self.film_zones.append(paired_zone_lab(f_lab))
            self.film_L_mean.append(float(f_lab[..., 0].mean()))
            self.film_p02.append(float(p02_f))
            self.film_p98.append(float(p98_f))
            n = dig_s.shape[0]
            chunks.append(np.ascontiguousarray(dig_s, dtype=np.float32))
            slices.append((cursor, cursor + n))
            cursor += n
        self.packed_rgb = np.concatenate(chunks, axis=0)
        self.slices = slices
        self.film_zones_arr = np.stack(self.film_zones, axis=0)  # (P, 10, 3)
        self.film_L_arr = np.array(self.film_L_mean, dtype=np.float64)
        self.film_p02_arr = np.array(self.film_p02, dtype=np.float64)
        self.film_p98_arr = np.array(self.film_p98, dtype=np.float64)

    def score_subset(
        self,
        model: EmulsionModel,
        params: PhysicsParams,
        indices: np.ndarray,
        *,
        use_lut33: bool = False,
    ) -> dict[str, float]:
        if use_lut33:
            _, lut33 = model.bake_lut(params, size=33, backend="wgpu")
            out_srgb = model.apply_baked_lut(self.packed_rgb, lut33, backend="wgpu")
            out_srgb = np.clip(np.nan_to_num(out_srgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            out_lin = None
        elif self.anti_mush:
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
            out_srgb = _lin_to_srgb_f32(out_lin)
        else:
            out_srgb = model.apply_linear_rec2020(self.packed_rgb, params, backend="wgpu")
            out_srgb = np.clip(np.nan_to_num(out_srgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            out_lin = None

        m = len(indices)
        f_zones_sub = self.film_zones_arr[indices]
        w_sub = self.weights[indices]
        w_sum = float(np.sum(w_sub))

        if self.anti_mush and out_lin is not None:
            lum_all = out_srgb @ _LUMA_W
            t_lin_bins = np.empty((m, 10, 3), dtype=np.float32)
            p02_sims = np.empty(m, dtype=np.float64)
            p98_sims = np.empty(m, dtype=np.float64)
            for k, idx in enumerate(indices):
                ii = int(idx)
                s0, s1 = self.slices[ii]
                li = lum_all[s0:s1]
                order = np.argsort(li)
                slum = li[order]
                n = slum.shape[0]
                p02_sims[k] = float(slum[min(n - 1, int(0.02 * (n - 1)))])
                p98_sims[k] = float(slum[min(n - 1, int(0.98 * (n - 1)))])
                slin = out_lin[s0:s1][order]
                for b in range(10):
                    lo = (b * n) // 10
                    hi = max(lo + 1, ((b + 1) * n) // 10)
                    t_lin_bins[k, b] = np.median(slin[lo:hi], axis=0)

            t_srgb_bins = _lin_to_srgb_f32(t_lin_bins)
            t_zones_sub = srgb_u8_to_lab((t_srgb_bins * np.float32(255.0)).reshape(1, -1, 3)).reshape(m, 10, 3)
            p_des = delta_e_2000(f_zones_sub, t_zones_sub).mean(axis=1).astype(np.float64)
            c_des = np.hypot(
                t_zones_sub[:, :, 1] - f_zones_sub[:, :, 1],
                t_zones_sub[:, :, 2] - f_zones_sub[:, :, 2],
            ).mean(axis=1).astype(np.float64)
            dLs = t_zones_sub[:, :, 0].mean(axis=1).astype(np.float64) - self.film_L_arr[indices]

            scaled = _lin_to_srgb_f32(
                t_lin_bins[None, ...] * (np.float32(2.0) ** _EV_GRID)[:, None, None, None]
            )
            ev_labs = srgb_u8_to_lab((scaled * np.float32(255.0)).reshape(len(_EV_GRID), -1, 3)).reshape(
                len(_EV_GRID), m, 10, 3
            )
            ev_des = delta_e_2000(np.broadcast_to(f_zones_sub[None, ...], ev_labs.shape), ev_labs).mean(axis=2)
            ev_aligned_des = ev_des.min(axis=0).astype(np.float64)

            p02_pens = np.maximum(0.0, p02_sims - self.film_p02_arr[indices] - 0.015) * 100.0
            con_pens = np.maximum(0.0, 0.80 - (p98_sims - p02_sims)) * 100.0
            return {
                "w_paired": float(np.sum(w_sub * p_des) / w_sum),
                "w_ev_de": float(np.sum(w_sub * ev_aligned_des) / w_sum),
                "w_chroma": float(np.sum(w_sub * c_des) / w_sum),
                "w_dL": float(np.sum(w_sub * dLs) / w_sum),
                "w_p02_pen": float(np.sum(w_sub * p02_pens) / w_sum),
                "w_con_pen": float(np.sum(w_sub * con_pens) / w_sum),
            }

        # V1 path: batched D65 sRGB -> Lab in float32 (no uint8 rint quantization noise).
        t_lab_all = srgb_u8_to_lab((out_srgb * np.float32(255.0)).reshape(1, -1, 3)).reshape(-1, 3)
        t_zones_sub = np.empty((m, 10, 3), dtype=np.float32)
        dLs = np.empty(m, dtype=np.float64)
        for k, idx in enumerate(indices):
            ii = int(idx)
            s0, s1 = self.slices[ii]
            lab = t_lab_all[s0:s1]
            order = np.argsort(lab[:, 0])
            slab = lab[order]
            n = slab.shape[0]
            for b in range(10):
                lo = (b * n) // 10
                hi = max(lo + 1, ((b + 1) * n) // 10)
                t_zones_sub[k, b] = np.median(slab[lo:hi], axis=0)
            dLs[k] = float(lab[:, 0].mean()) - self.film_L_arr[ii]

        p_des = delta_e_2000(f_zones_sub, t_zones_sub).mean(axis=1).astype(np.float64)
        c_des = np.hypot(
            t_zones_sub[:, :, 1] - f_zones_sub[:, :, 1],
            t_zones_sub[:, :, 2] - f_zones_sub[:, :, 2],
        ).mean(axis=1).astype(np.float64)
        return {
            "w_paired": float(np.sum(w_sub * p_des) / w_sum),
            "w_chroma": float(np.sum(w_sub * c_des) / w_sum),
            "w_dL": float(np.sum(w_sub * dLs) / w_sum),
        }

    def objective(
        self,
        model: EmulsionModel,
        x: np.ndarray,
        paper_name: str,
        indices: np.ndarray,
        *,
        use_lut33: bool = False,
    ) -> float:
        xc = np.clip(x, PARAM_LO, PARAM_HI)
        # Soft penalty outside box for Powell safety
        outside = x - xc
        box_pen = 500.0 * float(np.sum(outside * outside))
        p = _vec_to_params(xc, paper_name)
        st = self.score_subset(model, p, indices, use_lut33=use_lut33)
        z = (xc - PARAM_DEF) / PARAM_SIG
        l2_prior = L2_WEIGHT * float(np.mean(z * z))
        if self.anti_mush:
            return (
                0.55 * st["w_ev_de"]
                + 0.45 * st["w_paired"]
                + 0.30 * st["w_chroma"]
                + 0.20 * st["w_p02_pen"]
                + 0.12 * st["w_con_pen"]
                + l2_prior
                + box_pen
            )
        return (
            st["w_paired"]
            + 0.25 * st["w_chroma"]
            + 0.10 * max(0.0, abs(st["w_dL"]) - 2.0)
            + l2_prior
            + box_pen
        )


def _eval_full_res(
    model: EmulsionModel,
    params: PhysicsParams,
    pairs: list[dict[str, Any]],
    *,
    return_renders: bool = False,
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray]]:
    metrics_list: list[dict[str, Any]] = []
    renders: dict[int, np.ndarray] = {}
    for p in pairs:
        dig = np.load(p["cache"]["digital_lin_rec2020_npy"]).astype(np.float32)
        film = _load_png_rgb(p["cache"]["film_srgb_u8_png"])
        out_f32 = model.apply_linear_rec2020(dig, params, backend="wgpu")
        out_u8 = _to_u8(out_f32)
        if return_renders:
            renders[int(p["idx"])] = out_u8
        m = compute_film_metrics(out_u8, film)
        m.update(_tonal_chroma_stats(out_u8, film))
        metrics_list.append(m)
    return metrics_list, renders


def _anti_mush_full_obj(
    metrics_list: list[dict[str, Any]],
    weights: np.ndarray,
    params: PhysicsParams,
) -> float:
    ws = float(np.sum(weights))
    def _wm(key: str) -> float:
        return float(np.sum(weights * np.array([float(m[key]) for m in metrics_list], dtype=np.float64)) / ws)
    xc = np.clip(_params_to_vec(params), PARAM_LO, PARAM_HI)
    z = (xc - PARAM_DEF) / PARAM_SIG
    l2_prior = L2_WEIGHT * float(np.mean(z * z))
    return (
        0.55 * _wm("ev_aligned_de")
        + 0.45 * _wm("paired_zone_de")
        + 0.30 * _wm("chroma_de")
        + 0.20 * _wm("p02_lift_pen")
        + 0.12 * _wm("contrast_pen")
        + l2_prior
    )


def _agg_metrics(
    metrics_list: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    *,
    weighted: bool = False,
    per_source_weight: bool = False,
    v560_ref: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not metrics_list:
        return {"count": 0}
    if per_source_weight:
        w = _compute_weights(pairs, True)
    elif weighted:
        w = _compute_weights(pairs, False)
    else:
        w = np.ones(len(pairs), dtype=np.float64)
    w_sum = float(np.sum(w))

    def _m(key: str) -> float:
        vals = np.array([float(m[key]) for m in metrics_list], dtype=np.float64)
        return round(float(np.sum(w * vals) / w_sum), 3)

    paired_vals = [float(m["paired_zone_de"]) for m in metrics_list]
    ev_vals = [float(m["ev_aligned_de"]) for m in metrics_list]
    res: dict[str, Any] = {
        "count": len(metrics_list),
        "weighted": bool(weighted or per_source_weight),
        "per_source_weight": bool(per_source_weight),
        "paired_zone_de": _m("paired_zone_de"),
        "median_paired_zone_de": round(float(np.median(paired_vals)), 3),
        "ev_aligned_de": _m("ev_aligned_de"),
        "median_ev_aligned_de": round(float(np.median(ev_vals)), 3),
        "chroma_de": _m("chroma_de"),
        "quantile_de": _m("color_dist_de"),
        "spatial_de": _m("spatial_de_mean"),
        "dL": round(float(np.sum(w * np.array([m["dL"] for m in metrics_list])) / w_sum), 2),
        "da": round(float(np.sum(w * np.array([m["da"] for m in metrics_list])) / w_sum), 2),
        "db": round(float(np.sum(w * np.array([m["db"] for m in metrics_list])) / w_sum), 2),
        "dC": round(float(np.sum(w * np.array([m["dC"] for m in metrics_list])) / w_sum), 2),
        "d_contrast": round(float(np.sum(w * np.array([m["d_contrast"] for m in metrics_list])) / w_sum), 2),
        "zones": {
            z: {
                k: round(float(np.sum(w * np.array([m["zones"][z][k] for m in metrics_list])) / w_sum), 2)
                for k in ("dL", "da", "db", "dC")
            }
            for z in ("sh", "mid", "hi")
        },
    }
    if all("p02_sim" in m for m in metrics_list):
        c_sim = float(np.sum(w * np.array([m["chroma_sim"] for m in metrics_list])) / w_sum)
        c_film = float(np.sum(w * np.array([m["chroma_film"] for m in metrics_list])) / w_sum)
        res.update({
            "p02_sim": _m("p02_sim"),
            "p98_sim": _m("p98_sim"),
            "contrast_sim": _m("contrast_sim"),
            "p02_film": _m("p02_film"),
            "p98_film": _m("p98_film"),
            "contrast_film": _m("contrast_film"),
            "p02_delta": _m("p02_delta"),
            "p02_lift_pen": _m("p02_lift_pen"),
            "contrast_pen": _m("contrast_pen"),
            "chroma_sim": round(c_sim, 3),
            "chroma_film": round(c_film, 3),
            "chroma_ratio": round(float(np.sum(w * np.array([m["chroma_ratio"] for m in metrics_list])) / w_sum), 4),
            "chroma_ratio_agg": round(c_sim / max(c_film, 1e-6), 4),
        })
    if v560_ref is not None:
        imp_v560 = 0
        flat_v560 = 0
        reg_v560 = 0
        imp_dig = 0
        flat_dig = 0
        reg_dig = 0
        for m, p, v in zip(metrics_list, pairs, v560_ref):
            diff_v = float(v["paired_zone_de"]) - float(m["paired_zone_de"])
            if diff_v > 0.5:
                imp_v560 += 1
            elif diff_v >= -0.5:
                flat_v560 += 1
            else:
                reg_v560 += 1
            diff_d = float(p["digital"]["paired_zone_de"]) - float(m["paired_zone_de"])
            if diff_d > 0.5:
                imp_dig += 1
            elif diff_d >= -0.5:
                flat_dig += 1
            else:
                reg_dig += 1
        res["vs_v560"] = {
            "delta_paired_zone_de": round(res["paired_zone_de"] - float(np.sum(w * np.array([v["paired_zone_de"] for v in v560_ref])) / w_sum), 3),
            "improved": imp_v560,
            "flat": flat_v560,
            "regressed": reg_v560,
        }
        res["vs_raw_digital"] = {
            "delta_paired_zone_de": round(res["paired_zone_de"] - float(np.sum(w * np.array([p["digital"]["paired_zone_de"] for p in pairs])) / w_sum), 3),
            "improved": imp_dig,
            "flat": flat_dig,
            "regressed": reg_dig,
        }
    return res


def _fit_9param(
    model: EmulsionModel,
    evaluator: FastBatchEvaluator,
    paper_name: str,
    indices: np.ndarray,
    starts: list[np.ndarray],
    *,
    maxfev: int = 380,
    maxiter: int = 6,
    use_lut33: bool = False,
) -> tuple[np.ndarray, float, int]:
    best_x = starts[0].copy()
    best_val = float("inf")
    total_evals = 0

    def _fn(x: np.ndarray) -> float:
        nonlocal total_evals
        total_evals += 1
        return evaluator.objective(model, x, paper_name, indices, use_lut33=use_lut33)

    for s in starts:
        res = minimize(
            _fn,
            np.clip(s, PARAM_LO, PARAM_HI),
            method="Powell",
            bounds=list(zip(PARAM_LO.tolist(), PARAM_HI.tolist())),
            options={"xtol": 2e-2, "ftol": 2e-2, "maxiter": maxiter, "maxfev": maxfev},
        )
        xc = np.clip(res.x, PARAM_LO, PARAM_HI)
        val = float(res.fun)
        if val < best_val:
            best_val = val
            best_x = xc.copy()
    return best_x, best_val, total_evals


def _bench_parity_and_timings(
    model: EmulsionModel,
    params: PhysicsParams,
    pair: dict[str, Any],
    *,
    repeats: int = 10,
) -> dict[str, Any]:
    arr = np.load(pair["cache"]["digital_lin_rec2020_npy"]).astype(np.float32)

    # Warmup
    out_wgpu_dir = model.apply_linear_rec2020(arr, params, backend="wgpu")
    _, lut33 = model.bake_lut(params, size=33, backend="wgpu")
    out_wgpu_33 = model.apply_baked_lut(arr, lut33, backend="wgpu")
    _, lut65 = model.bake_lut(params, size=65, backend="wgpu")
    out_wgpu_65 = model.apply_baked_lut(arr, lut65, backend="wgpu")

    def _median_ms(fn: Any, n: int = repeats) -> float:
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return round(float(np.median(ts)), 3)

    t_wgpu_dir = _median_ms(lambda: model.apply_linear_rec2020(arr, params, backend="wgpu"))
    t_bake33 = _median_ms(lambda: model.bake_lut(params, size=33, backend="wgpu"))
    t_apply33 = _median_ms(lambda: model.apply_baked_lut(arr, lut33, backend="wgpu"))
    t_bake65 = _median_ms(lambda: model.bake_lut(params, size=65, backend="wgpu"))
    t_apply65 = _median_ms(lambda: model.apply_baked_lut(arr, lut65, backend="wgpu"))

    t0 = time.perf_counter()
    out_cpu = model.apply_linear_rec2020(arr, params, backend="cpu")
    t_cpu_dir = round((time.perf_counter() - t0) * 1000.0, 2)

    def _diff_stats(a_f32: np.ndarray, b_f32: np.ndarray) -> dict[str, float]:
        lab_a = srgb_u8_to_lab(_to_u8(a_f32))
        lab_b = srgb_u8_to_lab(_to_u8(b_f32))
        de = delta_e_2000(lab_a, lab_b)
        rgb_diff = np.abs(a_f32 - b_f32)
        return {
            "de_mean": round(float(np.mean(de)), 4),
            "de_p95": round(float(np.percentile(de, 95)), 4),
            "de_max": round(float(np.max(de)), 4),
            "rgb_max_abs": round(float(np.max(rgb_diff)), 5),
        }

    # Also score LUT33 & LUT65 vs real film for completeness
    film = _load_png_rgb(pair["cache"]["film_srgb_u8_png"])
    m_dir = compute_film_metrics(_to_u8(out_wgpu_dir), film)["paired_zone_de"]
    m_33 = compute_film_metrics(_to_u8(out_wgpu_33), film)["paired_zone_de"]
    m_65 = compute_film_metrics(_to_u8(out_wgpu_65), film)["paired_zone_de"]

    # Estimate scaled 24 MP frame timing linearly from pixel count
    n_pix = arr.shape[0] * arr.shape[1]
    scale_24mp = 24_000_000.0 / float(n_pix)

    return {
        "pair_id": pair["pair_id"],
        "shape": list(arr.shape),
        "pixels": int(n_pix),
        "timings_ms": {
            "cpu_direct": t_cpu_dir,
            "wgpu_direct": t_wgpu_dir,
            "wgpu_bake_33": t_bake33,
            "wgpu_apply_33": t_apply33,
            "wgpu_bake_65": t_bake65,
            "wgpu_apply_65": t_apply65,
            "wgpu_bake_plus_apply_33": round(t_bake33 + t_apply33, 3),
            "wgpu_bake_plus_apply_65": round(t_bake65 + t_apply65, 3),
            "speedup_wgpu_vs_cpu_direct": round(t_cpu_dir / max(t_wgpu_dir, 1e-3), 1),
            "est_24mp_apply33_ms": round(t_apply33 * scale_24mp, 1),
            "est_24mp_direct_ms": round(t_wgpu_dir * scale_24mp, 1),
        },
        "parity": {
            "lut33_vs_wgpu_direct": _diff_stats(out_wgpu_33, out_wgpu_dir),
            "lut65_vs_wgpu_direct": _diff_stats(out_wgpu_65, out_wgpu_dir),
            "cpu_vs_wgpu_direct": _diff_stats(out_cpu, out_wgpu_dir),
        },
        "paired_zone_de_vs_film": {
            "direct": m_dir,
            "lut33": m_33,
            "lut65": m_65,
        },
    }


def _eval_dr_wedge(model: EmulsionModel, params: PhysicsParams) -> dict[str, Any]:
    evs = np.linspace(-6.0, 4.0, 101, dtype=np.float32)
    lin = (np.float32(0.18) * np.power(np.float32(2.0), evs)).astype(np.float32)
    patch = np.repeat(lin[:, None], 3, axis=1)

    print_lin = model.apply_linear_rec2020(patch, params, film_base=False, return_linear=True, backend="wgpu")
    print_srgb = model.apply_linear_rec2020(patch, params, film_base=False, return_linear=False, backend="wgpu")
    base_lin = model.apply_linear_rec2020(patch, params, film_base=True, return_linear=True, backend="wgpu")
    base_srgb = model.apply_linear_rec2020(patch, params, film_base=True, return_linear=False, backend="wgpu")

    def _stats(y: np.ndarray, is_srgb: bool) -> dict[str, float]:
        # For display/sRGB, effective range [0.02, 0.98]; for HDR base, check >= 0.02 and monotonic
        if is_srgb:
            in_rng = np.where((y >= 0.02) & (y <= 0.98))[0]
        else:
            in_rng = np.where(y >= 0.02)[0]
        dr = float(evs[in_rng[-1]] - evs[in_rng[0]]) if len(in_rng) >= 2 else 0.0
        hi_m = evs >= 1.0
        sh_m = evs <= -3.0
        hi_sl = float((y[hi_m][-1] - y[hi_m][0]) / (evs[hi_m][-1] - evs[hi_m][0]))
        sh_sl = float((y[sh_m][-1] - y[sh_m][0]) / (evs[sh_m][-1] - evs[sh_m][0]))
        sw = float(np.interp(3.32, evs, y) - np.interp(2.47, evs, y))
        mono = bool(np.all(np.diff(y) >= -1e-5))
        return {
            "dr_stops": round(dr, 2),
            "hi_slope": round(hi_sl, 5),
            "sh_slope": round(sh_sl, 5),
            "superwhite_span_247_332": round(sw, 5),
            "y_at_m6ev": round(float(y[0]), 5),
            "y_at_0ev": round(float(y[60]), 5),
            "y_at_p4ev": round(float(y[-1]), 5),
            "monotonic": mono,
        }

    py = print_srgb.mean(axis=1)
    by = base_srgb.mean(axis=1)
    py_l = print_lin.mean(axis=1)
    by_l = base_lin.mean(axis=1)

    p_st = _stats(py, True)
    b_st = _stats(by, False)
    pl_st = _stats(py_l, True)
    bl_st = _stats(by_l, False)

    # Neutrality check across -4..+3 EV (max RGB channel spread in sRGB)
    mid_rng = (evs >= -4.0) & (evs <= 3.0)
    print_max_chroma = float(np.max(np.ptp(print_srgb[mid_rng], axis=1)))
    base_max_chroma = float(np.max(np.ptp(base_srgb[mid_rng], axis=1)))

    # Keep every 5th sample (0.5 EV step) for compact SVG plotting in HTML report
    step_idx = np.arange(0, len(evs), 5)
    return {
        "print_srgb": p_st,
        "base_srgb": b_st,
        "print_lin": pl_st,
        "base_lin": bl_st,
        "print_mid_max_rgb_spread": round(print_max_chroma, 5),
        "base_mid_max_rgb_spread": round(base_max_chroma, 5),
        "passed": bool(
            b_st["dr_stops"] >= p_st["dr_stops"] - 0.05
            and b_st["hi_slope"] > 0.0
            and b_st["sh_slope"] >= p_st["sh_slope"] - 1e-4
            and b_st["monotonic"]
            and p_st["monotonic"]
        ),
        "curve_ev": [round(float(evs[i]), 2) for i in step_idx],
        "curve_print_srgb": [round(float(py[i]), 4) for i in step_idx],
        "curve_base_srgb": [round(float(by[i]), 4) for i in step_idx],
        "curve_print_lin": [round(float(py_l[i]), 4) for i in step_idx],
        "curve_base_lin": [round(float(by_l[i]), 4) for i in step_idx],
    }


def _make_contact_sheet(
    rows: list[tuple[str, list[tuple[str, np.ndarray]]]],
    out_path: Path,
    panel_h: int = 220,
    target_w: int = 260,
    quality: int = 86,
    subsampling: int = 2,
    header_scale: float = 0.48,
    bar_scale: float = 0.43,
) -> Path:
    sheet_rows = []
    for title, imgs in rows:
        panels = []
        for col_label, img in imgs:
            h, w = img.shape[:2]
            pw = max(120, min(target_w, int(round(w * (panel_h / max(1, h))))))
            rs = cv2.resize(img, (pw, panel_h), interpolation=cv2.INTER_AREA)
            if pw > target_w:
                rs = cv2.resize(img, (target_w, max(100, int(round(h * (target_w / max(1, w)))))), interpolation=cv2.INTER_AREA)
            canvas = np.full((panel_h, target_w, 3), (22, 22, 26), dtype=np.uint8)
            rh, rw = rs.shape[:2]
            y0 = (panel_h - rh) // 2
            x0 = (target_w - rw) // 2
            canvas[y0 : y0 + rh, x0 : x0 + rw] = rs
            bar = np.full((26, target_w, 3), (32, 34, 40), dtype=np.uint8)
            cv2.putText(bar, col_label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, bar_scale, (238, 240, 244), 1, cv2.LINE_AA)
            panels.append(np.vstack([bar, canvas]))
        sep = np.full((panel_h + 26, 3, 3), (70, 72, 80), dtype=np.uint8)
        row_img = panels[0]
        for pn in panels[1:]:
            row_img = np.hstack([row_img, sep, pn])
        hdr = np.full((30, row_img.shape[1], 3), (18, 20, 25), dtype=np.uint8)
        cv2.putText(hdr, title[:185], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, header_scale, (250, 220, 130), 1, cv2.LINE_AA)
        sheet_rows.append(np.vstack([hdr, row_img]))
    row_sep = np.full((4, sheet_rows[0].shape[1], 3), (12, 12, 16), dtype=np.uint8)
    full = sheet_rows[0]
    for sr in sheet_rows[1:]:
        full = np.vstack([full, row_sep, sr])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(full).save(out_path, format="JPEG", quality=quality, subsampling=subsampling)
    return out_path


def _group_agg(records: list[dict[str, Any]], key_fn: Any) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        ks = key_fn(r)
        if not isinstance(ks, list):
            ks = [ks]
        for k in ks:
            groups.setdefault(str(k), []).append(r)
    out = []
    for k, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        def _avg(fn: Any) -> float:
            return round(float(np.mean([fn(r) for r in rs])), 3)
        out.append({
            "key": k,
            "count": len(rs),
            "raw_digital_de": _avg(lambda r: r["digital"]["paired_zone_de"]),
            "v560_de": _avg(lambda r: r["v560"]["paired_zone_de"]),
            "phys_0fit_de": _avg(lambda r: r["phys_0fit"]["paired_zone_de"]),
            "phys_fit_de": _avg(lambda r: r["phys_fit"]["paired_zone_de"]),
            "loocv_de": _avg(lambda r: r["phys_loocv"]["paired_zone_de"]) if all(r.get("phys_loocv") for r in rs) else None,
            "phys_fit_ev_de": _avg(lambda r: r["phys_fit"]["ev_aligned_de"]),
            "phys_fit_chroma_de": _avg(lambda r: r["phys_fit"]["chroma_de"]),
            "delta_vs_v560": round(_avg(lambda r: r["phys_fit"]["paired_zone_de"]) - _avg(lambda r: r["v560"]["paired_zone_de"]), 3),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Fit photochemical physics stock parameters with grouped LOOCV.")
    ap.add_argument("--stock", default="Gold200", help="Datasheet stock name in film_datasheets/data/films/")
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--opt-max-edge", type=int, default=80)
    ap.add_argument("--maxfev", type=int, default=360)
    ap.add_argument("--maxiter", type=int, default=5)
    ap.add_argument("--loocv-maxfev", type=int, default=260)
    ap.add_argument("--loocv-maxiter", type=int, default=4)
    ap.add_argument("--skip-loocv", action="store_true")
    ap.add_argument("--tag", default="", help="Run tag for output JSON and cache filenames (e.g. v2_r1)")
    ap.add_argument("--per-source-weight", action="store_true", help="Equal base weight 1.0 per source_page (clean=1.0, flagged=0.6 normalized per source)")
    ap.add_argument("--anti-mush", action="store_true", help="Use V2 anti-mush EV-aligned objective and tighter physical bounds")
    ap.add_argument("--paper", default="", choices=[""] + PAPER_ORDER, help="Explicit paper override for fitting")
    ap.add_argument("--params-json", default="", help="JSON file path or inline JSON dict of PhysicsParams overrides (skips fitting)")
    ap.add_argument("--sheets-dir", type=Path, default=None, help="Output directory for full 23-pair VLM Judge contact sheets (4 x 6)")
    args = ap.parse_args()

    _set_active_specs(args.anti_mush)
    is_v2 = bool(args.anti_mush or args.tag.startswith("v2"))
    fit_prefix = args.tag if args.tag else "phys_fit"
    zf_prefix = "v2_0fit" if is_v2 else "phys_0fit"
    out_json_name = f"{args.tag}_results.json" if args.tag else "smoketest_results.json"
    sheets_dir = args.sheets_dir if args.sheets_dir is not None else (args.out_dir / "vlm_sheets_v2" if is_v2 else None)

    t_start = time.perf_counter()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    all_pairs: list[dict[str, Any]] = baseline["pairs"]
    scorable = [p for p in all_pairs if p.get("usable_for_scoring")]
    v560_scorable: list[dict[str, Any]] = []
    for p in scorable:
        film_u8 = _load_png_rgb(p["cache"]["film_srgb_u8_png"])
        v560_u8 = _load_png_rgb(p["cache"]["v560_srgb_u8_png"])
        dig_u8 = _load_png_rgb(p["cache"]["digital_disp_jpg"])
        p["sim"].update(_tonal_chroma_stats(v560_u8, film_u8))
        p["digital"].update(_tonal_chroma_stats(dig_u8, film_u8))
        v560_scorable.append(p["sim"])
    src_weights_all = _compute_weights(scorable, args.per_source_weight)
    n_sources = len({p["source_page"] for p in scorable})

    print(f"[1/6] Loading EmulsionModel('{args.stock}') | tag={args.tag or 'default'} "
          f"per_source={args.per_source_weight} ({n_sources} groups) anti_mush={args.anti_mush} ...")
    model = EmulsionModel.cached(args.stock)
    diag_default = model.calibration_diagnostics("endura_premier")
    if not diag_default["wgpu_available"]:
        raise RuntimeError(f"WGPU required for fast fitting: {diag_default['wgpu_unavailable_reason']}")
    print(f"      WGPU ready. midscale_rmse={diag_default['midscale_rmse_density']:.5f}, "
          f"white_xyz_err={diag_default['white_d65_flat_xyz_error']:.2e}")

    print(f"[2/6] Running zero-fit paper sweep across {len(scorable)} scorable pairs (full 640px exact metrics) ...")
    sweep_results: list[dict[str, Any]] = []
    sweep_configs: list[tuple[str, float, str]] = []
    for pn in PAPER_ORDER:
        for pb in (1.0, 0.60):
            sweep_configs.append((pn, pb, f"{pn} (blend={pb:.2f})"))
    sweep_configs.append(("endura_premier", 0.0, "pure_scanner (blend=0.00)"))

    best_overall_sweep: dict[str, Any] | None = None
    best_paper_sweep: dict[str, Any] | None = None
    best_by_paper: dict[str, dict[str, Any]] = {}
    for pn, pb, label in sweep_configs:
        p = PhysicsParams(paper_name=pn, paper_blend=pb)
        ms, _ = _eval_full_res(model, p, scorable, return_renders=False)
        agg_s = _agg_metrics(ms, scorable, per_source_weight=True, v560_ref=v560_scorable)
        agg_w = _agg_metrics(ms, scorable, weighted=True, v560_ref=v560_scorable)
        agg_u = _agg_metrics(ms, scorable, weighted=False, v560_ref=v560_scorable)
        obj_s = _anti_mush_full_obj(ms, src_weights_all, p) if args.anti_mush else agg_w["paired_zone_de"]
        row = {
            "label": label,
            "paper_name": pn,
            "paper_blend": pb,
            "obj_score": round(obj_s, 4),
            "per_source": agg_s,
            "weighted": agg_w,
            "unweighted": agg_u,
        }
        sweep_results.append(row)
        print(f"      {label:38s} | obj={obj_s:6.3f} src_pDE={agg_s['paired_zone_de']:6.3f} w_pDE={agg_w['paired_zone_de']:6.3f} "
              f"u_pDE={agg_u['paired_zone_de']:6.3f} evDE={agg_s['ev_aligned_de']:6.3f} cDE={agg_s['chroma_de']:6.3f} "
              f"P02={agg_s['p02_sim']:.3f} Con={agg_s['contrast_sim']:.3f} ChrR={agg_s['chroma_ratio']:.2f}")
        key_score = obj_s if args.anti_mush else agg_w["paired_zone_de"]
        if best_overall_sweep is None or key_score < (best_overall_sweep["obj_score"] if args.anti_mush else best_overall_sweep["weighted"]["paired_zone_de"]):
            best_overall_sweep = row
        if pb > 0.0:
            prev = best_by_paper.get(pn)
            if prev is None or key_score < (prev["obj_score"] if args.anti_mush else prev["weighted"]["paired_zone_de"]):
                best_by_paper[pn] = row
            if best_paper_sweep is None or key_score < (best_paper_sweep["obj_score"] if args.anti_mush else best_paper_sweep["weighted"]["paired_zone_de"]):
                best_paper_sweep = row

    assert best_overall_sweep is not None and best_paper_sweep is not None
    ranked_papers = sorted(
        best_by_paper.values(),
        key=lambda r: r["obj_score"] if args.anti_mush else r["weighted"]["paired_zone_de"],
    )
    top2_papers = [str(r["paper_name"]) for r in ranked_papers[:2]]
    win_paper = args.paper if args.paper else str(best_paper_sweep["paper_name"])
    # 0-fit reference uses the best paper prior from the zero-fit sweep (or explicit --paper if best optical)
    zero_fit_params = PhysicsParams(paper_name=str(best_overall_sweep["paper_name"]), paper_blend=float(best_overall_sweep["paper_blend"]))
    print(f"      -> Top 2 optical papers: {top2_papers}")
    print(f"      -> Best overall 0-fit:   {best_overall_sweep['label']} "
          f"(obj={best_overall_sweep['obj_score']:.3f}, src_pDE={best_overall_sweep['per_source']['paired_zone_de']:.3f})")

    candidate_fits: list[dict[str, Any]] = []
    if args.params_json:
        print(f"[3/6] Using explicit --params-json override (skipping optimization) ...")
        pj_path = Path(args.params_json)
        raw_params = json.loads(pj_path.read_text(encoding="utf-8") if pj_path.exists() else args.params_json)
        allowed = {f for f in PhysicsParams.__dataclass_fields__}
        filtered = {k: v for k, v in raw_params.items() if k in allowed}
        if "paper_name" not in filtered:
            filtered["paper_name"] = win_paper
        fit_params = PhysicsParams(**filtered)
        win_paper = fit_params.paper_name
        x_fit = _params_to_vec(fit_params)
        fit_evals = 0
        fit_time_s = 0.0
        ms_chk, _ = _eval_full_res(model, fit_params, scorable, return_renders=False)
        fit_obj = _anti_mush_full_obj(ms_chk, src_weights_all, fit_params) if args.anti_mush else _agg_metrics(ms_chk, scorable, weighted=True)["paired_zone_de"]
        print(f"      Loaded override: {asdict(fit_params)}, full-res obj={fit_obj:.4f}")
        evaluator = None
    else:
        print(f"[3/6] Building batched WGPU evaluator (max_edge={args.opt_max_edge}) & fitting 9 params ...")
        evaluator = FastBatchEvaluator(
            scorable,
            max_edge=args.opt_max_edge,
            per_source_weight=args.per_source_weight,
            anti_mush=args.anti_mush,
        )
        print(f"      Packed {len(scorable)} scorable frames -> {evaluator.packed_rgb.shape[0]:,} pixels")
        all_idx = np.arange(len(scorable), dtype=np.intp)

        papers_to_try = [args.paper] if args.paper else top2_papers
        # Also include pure_scanner (paper_blend=0.0) start inside each paper's multi-start
        t_fit0 = time.perf_counter()
        best_cand: dict[str, Any] | None = None
        total_evals_all = 0
        for p_try in papers_to_try:
            pb_prior = float(best_by_paper[p_try]["paper_blend"])
            s0 = PARAM_DEF.copy()
            s0[5] = pb_prior
            s1 = PARAM_DEF.copy()
            s1[5] = 0.0  # pure_scanner prior start
            s2 = PARAM_DEF.copy()
            s2[0] = 0.25 if args.anti_mush else 0.45
            s2[5] = 0.60
            x_cand, cand_obj, cand_evals = _fit_9param(
                model,
                evaluator,
                p_try,
                all_idx,
                [s0, s1, s2],
                maxfev=args.maxfev,
                maxiter=args.maxiter,
                use_lut33=False,
            )
            total_evals_all += cand_evals
            p_cand = _vec_to_params(x_cand, p_try)
            # Score candidate at exact full-res 640px for unbiased paper winner selection
            ms_cand, _ = _eval_full_res(model, p_cand, scorable, return_renders=False)
            full_obj = _anti_mush_full_obj(ms_cand, src_weights_all, p_cand) if args.anti_mush else _agg_metrics(ms_cand, scorable, weighted=True)["paired_zone_de"]
            agg_cand = _agg_metrics(ms_cand, scorable, per_source_weight=args.per_source_weight, weighted=not args.per_source_weight, v560_ref=v560_scorable)
            cand_rec = {
                "paper_name": p_try,
                "opt_obj": round(cand_obj, 4),
                "full_res_obj": round(full_obj, 4),
                "evals": cand_evals,
                "params": asdict(p_cand),
                "metrics": agg_cand,
            }
            candidate_fits.append(cand_rec)
            print(f"      Prior {p_try:24s} | opt_obj={cand_obj:.4f} full_obj={full_obj:.4f} "
                  f"pDE={agg_cand['paired_zone_de']:.3f} evDE={agg_cand['ev_aligned_de']:.3f} "
                  f"cDE={agg_cand['chroma_de']:.3f} P02={agg_cand['p02_sim']:.3f} Con={agg_cand['contrast_sim']:.3f} "
                  f"pb={p_cand.paper_blend:.3f} ev={p_cand.ev_offset:+.3f} dir={p_cand.dir_strength:.3f} pg={p_cand.paper_gamma:.3f}")
            if best_cand is None or full_obj < best_cand["full_res_obj"]:
                best_cand = cand_rec
        assert best_cand is not None
        win_paper = str(best_cand["paper_name"])
        fit_params = PhysicsParams(**best_cand["params"])
        x_fit = _params_to_vec(fit_params)
        fit_obj = float(best_cand["full_res_obj"])
        fit_evals = total_evals_all
        fit_time_s = time.perf_counter() - t_fit0
        print(f"      -> Winning fit: {win_paper} in {fit_time_s:.2f}s ({fit_evals} evals), full_obj={fit_obj:.4f}")
        for nm, val, lo, hi, df in zip(PARAM_NAMES, x_fit, PARAM_LO, PARAM_HI, PARAM_DEF):
            bound_tag = " [AT LO]" if abs(val - lo) < 1e-3 else (" [AT HI]" if abs(val - hi) < 1e-3 else "")
            print(f"        {nm:20s} = {val:+8.4f}  (default {df:+.3f}, bounds [{lo:+.2f}, {hi:+.2f}]){bound_tag}")

    # Evaluate 0-fit and fitted on ALL 24 pairs at full 640px resolution
    print(f"[4/6] Rendering all {len(all_pairs)} pairs at 640px ({zf_prefix} + {fit_prefix}) & saving cache ...")
    ms_0fit_all, renders_0fit_all = _eval_full_res(model, zero_fit_params, all_pairs, return_renders=True)
    ms_fit_all, renders_fit_all = _eval_full_res(model, fit_params, all_pairs, return_renders=True)

    # Also save cached images under cache/<pair_id>/
    cache_paths_by_pid: dict[str, dict[str, str]] = {}
    for p in all_pairs:
        pid = p["pair_id"]
        cdir = Path(p["cache"]["digital_lin_rec2020_npy"]).parent
        p0_png = cdir / f"{zf_prefix}_srgb_u8.png"
        p0_jpg = cdir / f"{zf_prefix}_disp.jpg"
        pf_png = cdir / f"{fit_prefix}_srgb_u8.png"
        pf_jpg = cdir / f"{fit_prefix}_disp.jpg"
        _save_png_rgb(renders_0fit_all[int(p["idx"])], p0_png)
        _save_disp_jpg(renders_0fit_all[int(p["idx"])], p0_jpg, max_edge=960)
        _save_png_rgb(renders_fit_all[int(p["idx"])], pf_png)
        _save_disp_jpg(renders_fit_all[int(p["idx"])], pf_jpg, max_edge=960)
        cache_paths_by_pid[pid] = {
            f"{zf_prefix}_srgb_u8_png": str(p0_png),
            f"{zf_prefix}_disp_jpg": str(p0_jpg),
            f"{fit_prefix}_srgb_u8_png": str(pf_png),
            f"{fit_prefix}_disp_jpg": str(pf_jpg),
        }

    # Grouped-by-source_page LOOCV
    loocv_by_pid: dict[str, dict[str, Any]] = {}
    loocv_folds: list[dict[str, Any]] = []
    if not args.skip_loocv and evaluator is not None:
        source_pages = sorted({p["source_page"] for p in scorable})
        print(f"[5/6] Running {len(source_pages)}-fold grouped-by-source_page LOOCV ...")
        t_cv0 = time.perf_counter()
        cv_pb = float(best_by_paper[win_paper]["paper_blend"]) if win_paper in best_by_paper else float(best_overall_sweep["paper_blend"])
        for fi, sp in enumerate(source_pages):
            hold_pos = [i for i, p in enumerate(scorable) if p["source_page"] == sp]
            train_pos = np.array([i for i, p in enumerate(scorable) if p["source_page"] != sp], dtype=np.intp)
            hold_pairs = [scorable[i] for i in hold_pos]
            # Warm-start from global default + winning paper prior (NO leakage from x_fit!)
            cv_start = PARAM_DEF.copy()
            cv_start[5] = cv_pb
            x_fold, f_obj, f_evals = _fit_9param(
                model,
                evaluator,
                win_paper,
                train_pos,
                [cv_start],
                maxfev=args.loocv_maxfev,
                maxiter=args.loocv_maxiter,
                use_lut33=False,
            )
            p_fold = _vec_to_params(x_fold, win_paper)
            hold_ms, _ = _eval_full_res(model, p_fold, hold_pairs, return_renders=False)
            for hp, hm in zip(hold_pairs, hold_ms):
                loocv_by_pid[hp["pair_id"]] = hm
            fold_mean_de = round(float(np.mean([m["paired_zone_de"] for m in hold_ms])), 3)
            v560_hold_de = round(float(np.mean([hp["sim"]["paired_zone_de"] for hp in hold_pairs])), 3)
            loocv_folds.append({
                "fold": fi + 1,
                "source_page": sp,
                "held_out_count": len(hold_pairs),
                "held_out_pair_ids": [hp["pair_id"] for hp in hold_pairs],
                "train_count": len(train_pos),
                "evals": f_evals,
                "train_obj": round(f_obj, 4),
                "held_out_paired_zone_de": fold_mean_de,
                "held_out_v560_paired_zone_de": v560_hold_de,
                "delta_vs_v560": round(fold_mean_de - v560_hold_de, 3),
                "params": asdict(p_fold),
            })
            print(f"      Fold {fi+1:2d}/{len(source_pages)} ({_short_source(sp)}, n={len(hold_pairs)}) | "
                  f"LOOCV={fold_mean_de:6.3f} vs v5.6.0={v560_hold_de:6.3f} ({fold_mean_de-v560_hold_de:+6.3f}) | "
                  f"ev={p_fold.ev_offset:+.2f} pb={p_fold.paper_blend:.2f} dir={p_fold.dir_strength:.2f} pg={p_fold.paper_gamma:.2f} ng={p_fold.neg_gamma_scale:.2f} dm={p_fold.dmin_shadow_floor:.3f}")
        print(f"      LOOCV completed in {time.perf_counter()-t_cv0:.2f}s")

    # Parity, timings, and DR wedge
    print("[6/6] Running WGPU parity/timing benchmarks, DR wedge, and QA contact sheets ...")
    parity_targets = [
        next(p for p in scorable if p["pair_id"] == "r_1f84gbp_gold_1_red_cliffs"),
        next(p for p in scorable if p["pair_id"] == "phillipreeve_2022_gold200_mountains"),
    ]
    parity_results = [_bench_parity_and_timings(model, fit_params, tp) for tp in parity_targets]
    dr_wedge = _eval_dr_wedge(model, fit_params)
    diag_win = model.calibration_diagnostics(win_paper)

    # Assemble per-pair records
    pair_records: list[dict[str, Any]] = []
    for p, m0, mf in zip(all_pairs, ms_0fit_all, ms_fit_all):
        pid = p["pair_id"]
        usable = bool(p.get("usable_for_scoring"))
        v560_m = p["sim"] if usable else p["diagnostic_raw_metrics_if_unusable"]["sim"]
        dig_m = p["digital"] if usable else p["diagnostic_raw_metrics_if_unusable"]["digital"]
        loocv_m = loocv_by_pid.get(pid)
        cache_merged = dict(p["cache"])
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
            "unusable_reason": p.get("unusable_reason"),
            "cache": cache_merged,
            "digital": dig_m,
            "v560": v560_m,
            "phys_0fit": m0,
            "phys_fit": mf,
            "phys_loocv": loocv_m,
            "delta_fit_vs_v560": round(float(mf["paired_zone_de"]) - float(v560_m["paired_zone_de"]), 3),
            "delta_fit_vs_raw_dig": round(float(mf["paired_zone_de"]) - float(dig_m["paired_zone_de"]), 3),
            "delta_0fit_vs_v560": round(float(m0["paired_zone_de"]) - float(v560_m["paired_zone_de"]), 3),
            "delta_loocv_vs_v560": round(float(loocv_m["paired_zone_de"]) - float(v560_m["paired_zone_de"]), 3) if loocv_m else None,
        })

    scorable_recs = [r for r in pair_records if r["usable_for_scoring"]]
    clean_recs = [r for r in scorable_recs if r["qa_group"] == "clean"]
    flagged_recs = [r for r in scorable_recs if r["qa_group"] == "flagged"]
    ms_loocv_sc = [loocv_by_pid[p["pair_id"]] for p in scorable] if loocv_by_pid else []

    def _summarize_group(
        recs: list[dict[str, Any]],
        *,
        weighted: bool = False,
        per_source_weight: bool = False,
    ) -> dict[str, Any]:
        ps = [next(p for p in scorable if p["pair_id"] == r["pair_id"]) for r in recs]
        vrefs = [r["v560"] for r in recs]
        out = {
            "raw_digital": _agg_metrics([r["digital"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight),
            "v560": _agg_metrics([r["v560"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight),
            "phys_0fit": _agg_metrics([r["phys_0fit"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight, v560_ref=vrefs),
            "phys_fit": _agg_metrics([r["phys_fit"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight, v560_ref=vrefs),
        }
        if all(r["phys_loocv"] is not None for r in recs):
            out["phys_loocv"] = _agg_metrics([r["phys_loocv"] for r in recs], ps, weighted=weighted, per_source_weight=per_source_weight, v560_ref=vrefs)
        return out

    summary = {
        "all_scorable_unweighted": _summarize_group(scorable_recs, weighted=False),
        "all_scorable_weighted": _summarize_group(scorable_recs, weighted=True),
        "all_scorable_per_source": _summarize_group(scorable_recs, per_source_weight=True),
        "clean_only": _summarize_group(clean_recs, weighted=False),
        "flagged_only": _summarize_group(flagged_recs, weighted=False),
    }

    # Generate contact sheets ordered by Physics Fitted paired_zone_de
    ranked_sc = sorted(scorable_recs, key=lambda r: r["phys_fit"]["paired_zone_de"])
    fit_lbl = "V2 Fit R1" if args.tag == "v2_r1" else (args.tag if args.tag else "Fitted")
    zf_lbl = "V2 0-Fit" if is_v2 else "0-Fit"

    def _row_for(rec: dict[str, Any], tag: str, *, verbose: bool = False) -> tuple[str, list[tuple[str, np.ndarray]]]:
        dig_u8 = _load_png_rgb(rec["cache"]["digital_disp_jpg"])
        v5_u8 = _load_png_rgb(rec["cache"]["v560_srgb_u8_png"])
        p0_u8 = renders_0fit_all[rec["idx"]]
        pf_u8 = renders_fit_all[rec["idx"]]
        fm_u8 = _load_png_rgb(rec["cache"]["film_srgb_u8_png"])
        mf = rec["phys_fit"]
        if verbose:
            t = (
                f"{tag} {rec['pair_id']} [{rec['qa_group']}] src={_short_source(rec['source_page'])} | "
                f"Raw:{rec['digital']['paired_zone_de']:.2f} v560:{rec['v560']['paired_zone_de']:.2f} "
                f"0F:{rec['phys_0fit']['paired_zone_de']:.2f} {fit_lbl}:{mf['paired_zone_de']:.2f} "
                f"ev:{mf['ev_aligned_de']:.2f} cDE:{mf['chroma_de']:.2f} dL:{mf['dL']:+.1f} "
                f"P02:{mf['p02_sim']:.3f}({mf['p02_film']:.3f}) Con:{mf['contrast_sim']:.2f} ChrR:{mf['chroma_ratio']:.2f}"
            )
            return (
                t,
                [
                    (f"Digital dE={rec['digital']['paired_zone_de']:.2f} C={rec['digital']['contrast_sim']:.2f}", dig_u8),
                    (f"v5.6.0 dE={rec['v560']['paired_zone_de']:.2f} C={rec['v560']['contrast_sim']:.2f}", v5_u8),
                    (f"{zf_lbl} dE={rec['phys_0fit']['paired_zone_de']:.2f} ev={rec['phys_0fit']['ev_aligned_de']:.2f}", p0_u8),
                    (f"{fit_lbl} dE={mf['paired_zone_de']:.2f} ev={mf['ev_aligned_de']:.2f}", pf_u8),
                    (f"Real Film P02={mf['p02_film']:.3f} C={mf['contrast_film']:.2f}", fm_u8),
                ],
            )
        t = (
            f"{tag} {rec['pair_id']} | Raw:{rec['digital']['paired_zone_de']:.2f} "
            f"v560:{rec['v560']['paired_zone_de']:.2f} 0F:{rec['phys_0fit']['paired_zone_de']:.2f} "
            f"Fit:{mf['paired_zone_de']:.2f} ({rec['delta_fit_vs_v560']:+.2f})"
        )
        return (
            t,
            [
                ("Digital", dig_u8),
                (f"v5.6.0 {rec['v560']['paired_zone_de']:.2f}", v5_u8),
                (f"{zf_lbl} {rec['phys_0fit']['paired_zone_de']:.2f}", p0_u8),
                (f"{fit_lbl} {mf['paired_zone_de']:.2f}", pf_u8),
                ("Real Film", fm_u8),
            ],
        )

    qa_sheets_out: list[str] = []
    if sheets_dir is not None:
        sheets_dir.mkdir(parents=True, exist_ok=True)
        for si in range(0, len(ranked_sc), 6):
            chunk = ranked_sc[si : si + 6]
            s_path = sheets_dir / f"sheet_{(si // 6) + 1}.jpg"
            _make_contact_sheet(
                [_row_for(r, f"#{si + j + 1}", verbose=True) for j, r in enumerate(chunk)],
                s_path,
                panel_h=280,
                target_w=360,
                quality=92,
                subsampling=0,
                header_scale=0.45,
                bar_scale=0.42,
            )
            qa_sheets_out.append(str(s_path))
    else:
        qa_sheet_1 = _make_contact_sheet(
            [_row_for(ranked_sc[i], f"#{i+1}") for i in (0, 1, 2, 3, 10, 11, 12, 13)],
            args.out_dir / "qa_sheet_best_mid.jpg",
        )
        worst_and_diverse_idx = [19, 20, 21, 22]
        diverse_ids = [
            "reddit_1ec3qdl_gold200_03_groomsmen_portrait",
            "r_1f84gbp_gold_3_sea_cave",
            "r_1f84gbp_gold_1_red_cliffs",
            "note_tetsujin96_gold200_tower",
        ]
        rows_2 = [_row_for(ranked_sc[i], f"#{i+1}") for i in worst_and_diverse_idx]
        for did in diverse_ids:
            pos = next(i for i, r in enumerate(ranked_sc) if r["pair_id"] == did)
            rows_2.append(_row_for(ranked_sc[pos], f"#{pos+1}*"))
        qa_sheet_2 = _make_contact_sheet(rows_2, args.out_dir / "qa_sheet_worst_diverse.jpg")
        qa_sheets_out = [str(qa_sheet_1), str(qa_sheet_2)]

    results = {
        "schema_version": 2 if is_v2 else 1,
        "tag": args.tag or "default",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stock_datasheet": args.stock,
        "stock_id": baseline["stock_id"],
        "baseline_preset_version": baseline["preset_version"],
        "baseline_path": str(args.baseline),
        "per_source_weight": bool(args.per_source_weight),
        "anti_mush": bool(args.anti_mush),
        "weights": {"mode": "per_source_equal_1.0" if args.per_source_weight else "legacy_per_pair", "clean": 1.0, "flagged": 0.6 if args.per_source_weight else 0.5},
        "objective_formula": (
            "0.55*w_mean(ev_aligned_de) + 0.45*w_mean(paired_zone_de) + 0.30*w_mean(chroma_de) "
            "+ 0.20*w_mean(max(0, P02_sim-P02_film-0.015)*100) + 0.12*w_mean(max(0, 0.80-(P98_sim-P02_sim))*100) "
            "+ 0.20*mean(((x-def)/sigma)^2)"
            if args.anti_mush
            else "w_mean(paired_zone_de) + 0.25*w_mean(chroma_de) + 0.10*max(0, |w_mean_dL|-2.0) + 0.20*mean(((x-def)/sigma)^2)"
        ),
        "param_specs": [
            {"name": n, "lo": lo, "hi": hi, "default": df, "prior_sigma": sg}
            for n, lo, hi, df, sg in PARAM_SPECS
        ],
        "counts": baseline["counts"],
        "top2_optical_papers": top2_papers,
        "winning_optical_paper": {
            "paper_name": win_paper,
            "paper_blend": fit_params.paper_blend,
            "zero_fit_best_paper": best_paper_sweep["paper_name"],
            "zero_fit_best_blend": best_paper_sweep["paper_blend"],
            "weighted_paired_zone_de": best_paper_sweep["weighted"]["paired_zone_de"],
        },
        "candidate_fits": candidate_fits,
        "zero_fit_params": asdict(zero_fit_params),
        "best_zero_fit_label": best_overall_sweep["label"],
        "fitted_params": asdict(fit_params),
        "fit_runtime_s": round(fit_time_s, 2),
        "fit_evals": fit_evals,
        "fit_obj": round(fit_obj, 4),
        "total_runtime_s": round(time.perf_counter() - t_start, 2),
        "paper_sweep": sweep_results,
        "calibration_diagnostics": diag_win,
        "summary": summary,
        "loocv_folds": loocv_folds,
        "per_source_page": _group_agg(scorable_recs, lambda r: r["source_page"]),
        "per_scene_bucket": _group_agg(scorable_recs, lambda r: r["scene_bucket"]),
        "parity_and_timings": parity_results,
        "dr_wedge": dr_wedge,
        "qa_sheets": qa_sheets_out,
        "pairs": pair_records,
    }

    out_json = args.out_dir / out_json_name
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print headline summary
    u = summary["all_scorable_unweighted"]
    w = summary["all_scorable_weighted"]
    s = summary["all_scorable_per_source"]
    print("\n================ HEADLINE SUMMARY (23 scorable pairs, 12 sources) ================")
    for label, key in [
        ("RawDig->Film ", "raw_digital"),
        ("v5.6.0       ", "v560"),
        (f"{zf_lbl:13s}", "phys_0fit"),
        (f"{fit_lbl:13s}", "phys_fit"),
        ("12-Fold LOOCV", "phys_loocv"),
    ]:
        if key not in u:
            continue
        extra = ""
        if "vs_v560" in u[key]:
            v = u[key]["vs_v560"]
            extra = f"  ({v['improved']}W/{v['flat']}F/{v['regressed']}L vs v5.6.0)"
        print(
            f"{label}: u_pDE={u[key]['paired_zone_de']:.3f}  w_pDE={w[key]['paired_zone_de']:.3f}  "
            f"src_pDE={s[key]['paired_zone_de']:.3f}  evDE={s[key]['ev_aligned_de']:.3f}  "
            f"cDE={s[key]['chroma_de']:.3f}  dL={s[key]['dL']:+.2f}  "
            f"P02={s[key]['p02_sim']:.3f}  Con={s[key]['contrast_sim']:.3f}  ChrR={s[key]['chroma_ratio']:.3f}{extra}"
        )
    print(f"Real Film ref: src_P02={s['v560']['p02_film']:.3f}  src_Con={s['v560']['contrast_film']:.3f}  src_Chr={s['v560']['chroma_film']:.2f}  "
          f"(u_P02={u['v560']['p02_film']:.3f}  u_Con={u['v560']['contrast_film']:.3f}  u_Chr={u['v560']['chroma_film']:.2f})")
    p0 = parity_results[0]
    print(f"Parity ({p0['pair_id']}): 33^3={p0['parity']['lut33_vs_wgpu_direct']['de_mean']:.4f}dE (max {p0['parity']['lut33_vs_wgpu_direct']['de_max']:.4f}), "
          f"65^3={p0['parity']['lut65_vs_wgpu_direct']['de_mean']:.4f}dE (max {p0['parity']['lut65_vs_wgpu_direct']['de_max']:.4f}), "
          f"WGPU dir={p0['timings_ms']['wgpu_direct']}ms bake33={p0['timings_ms']['wgpu_bake_33']}ms apply33={p0['timings_ms']['wgpu_apply_33']}ms "
          f"bake65={p0['timings_ms']['wgpu_bake_65']}ms apply65={p0['timings_ms']['wgpu_apply_65']}ms")
    print(f"DR wedge: passed={dr_wedge['passed']} print={dr_wedge['print_srgb']['dr_stops']}EV base={dr_wedge['base_srgb']['dr_stops']}EV")
    print(f"Saved: {out_json}")
    print(f"QA sheets: {qa_sheets_out}")
    print(f"Total runtime: {results['total_runtime_s']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
