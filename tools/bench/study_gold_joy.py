"""Offline comparative study renderer for Gold Negative & Scanner evaluation.

Renders 7 emulsion variants (V0..V6) and a 7-scanner comparison (Current vs Bold)
from decoded float32 linear Rec.2020 arrays under `.bench/gold_joy_study/`.
Zero files under `src/` are modified.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bromidelab.models import EditParams, FilmStockSpec, get_stock_spec
from bromidelab.pipeline.fast_lut import fast_film_sim
from bromidelab.pipeline.kernels import (
    _HSL_CENTER_RAD,
    _LMS_TO_OKLAB,
    _OKLAB_TO_LMS,
    _SRGB_TO_LMS,
    _LMS_TO_SRGB,
    apply_bloom_and_halation,
    apply_color_and_grading,
    apply_display_tone_presence,
    apply_hd_tone_curve,
    apply_precurve_wb_exposure,
    rec2020_to_srgb_with_mix,
)
from bromidelab.pipeline.physics_emulsion import EmulsionModel, PhysicsParams

STUDY_ROOT = Path(".bench/gold_joy_study")

VARIANT_ORDER: tuple[str, ...] = (
    "V0_neutral",
    "V1_gold_current",
    "V2_physics_unchained",
    "V3_hybrid_finish",
    "V4_sunlit_punch",
    "V5_editorial_calm",
    "V6_legacy_tuned",
)

VARIANT_LABELS: dict[str, str] = {
    "V0_neutral": "Camera Neutral",
    "V1_gold_current": "Gold Current",
    "V2_physics_unchained": "Physics Unchained",
    "V3_hybrid_finish": "Hybrid Finish",
    "V4_sunlit_punch": "Sunlit Punch",
    "V5_editorial_calm": "Editorial Calm",
    "V6_legacy_tuned": "Legacy Tuned",
}

SCANNER_ORDER: tuple[str, ...] = (
    "neutral",
    "flat",
    "matte",
    "warm_matte",
    "lustre",
    "gloss",
    "cinema",
)

SCANNER_LABELS: dict[str, str] = {
    "neutral": "Neutral",
    "flat": "Flat",
    "matte": "Matte",
    "warm_matte": "Warm Matte",
    "lustre": "Lustre",
    "gloss": "Gloss",
    "cinema": "Cinema",
}

DEFAULT_V2_PHYSICS: dict[str, Any] = {
    "ev_offset": 0.14,
    "wb_shift_r_log": 0.032,
    "wb_shift_b_log": -0.042,
    "dir_strength": 0.38,
    "dir_green_to_red": 0.21,
    "paper_blend": 0.78,
    "paper_gamma": 1.07,
    "neg_gamma_scale": 1.09,
    "dmin_shadow_floor": 0.004,
    "paper_name": "lustre",
}

DEFAULT_V3_FINISH: dict[str, Any] = {
    "toe_depth": 0.040,
    "mid_contrast": 0.14,
    "shoulder_soft": 0.05,
    "shadow_tint_ab": [-0.008, -0.006],
    "highlight_tint_ab": [0.004, 0.016],
    "green_rot": -0.14,
    "blue_rot": -0.08,
    "red_rot": 0.06,
    "band_sat": {
        "yellow": 1.12,
        "green": 0.94,
        "orange": 1.08,
        "blue": 0.88,
        "aqua": 0.92,
        "red": 1.06,
    },
    "skin_protect": 0.72,
}

DEFAULT_V4_PHYSICS: dict[str, Any] = {
    **DEFAULT_V2_PHYSICS,
    "ev_offset": 0.18,
    "wb_shift_r_log": 0.044,
    "wb_shift_b_log": -0.056,
    "paper_gamma": 1.11,
    "neg_gamma_scale": 1.12,
    "paper_blend": 0.82,
}

DEFAULT_V4_FINISH: dict[str, Any] = {
    "toe_depth": 0.055,
    "mid_contrast": 0.22,
    "shoulder_soft": 0.04,
    "shadow_tint_ab": [-0.005, -0.010],
    "highlight_tint_ab": [0.006, 0.024],
    "green_rot": -0.18,
    "blue_rot": -0.10,
    "red_rot": 0.07,
    "band_sat": {
        "yellow": 1.18,
        "orange": 1.12,
        "green": 1.04,
        "blue": 0.94,
        "aqua": 0.96,
        "red": 1.08,
    },
    "skin_protect": 0.65,
}

DEFAULT_V4_HALATION: dict[str, float] = {
    "halation": 22.0,
    "halation_threshold": 52.0,
    "halation_spread": 54.0,
    "bloom": 0.0,
}

DEFAULT_V5_PHYSICS: dict[str, Any] = {
    **DEFAULT_V2_PHYSICS,
    "ev_offset": 0.10,
    "wb_shift_r_log": 0.020,
    "wb_shift_b_log": -0.026,
    "dir_strength": 0.30,
    "paper_blend": 0.68,
    "paper_gamma": 1.01,
    "neg_gamma_scale": 1.03,
    "dmin_shadow_floor": 0.010,
}

DEFAULT_V5_FINISH: dict[str, Any] = {
    "toe_depth": -0.014,
    "mid_contrast": 0.10,
    "shoulder_soft": 0.10,
    "shadow_tint_ab": [-0.004, -0.004],
    "highlight_tint_ab": [0.002, 0.010],
    "green_rot": -0.10,
    "blue_rot": -0.12,
    "red_rot": 0.04,
    "band_sat": {
        "yellow": 1.06,
        "green": 0.86,
        "blue": 0.80,
        "aqua": 0.88,
        "red": 1.02,
        "orange": 1.03,
    },
    "skin_protect": 0.80,
}

DEFAULT_V6_LEGACY: dict[str, Any] = {
    "native_wb_shift_k": 280.0,
    "native_tint_shift": -2.0,
    "channel_mix_matrix": [
        [1.05, -0.03, -0.02],
        [0.02, 0.99, -0.01],
        [-0.02, 0.04, 0.98],
    ],
    "gamma_rgb": [0.63, 0.66, 0.69],
    "shoulder_onset_ev": 3.1,
    "tone_curve_nodes": [
        [0.0, 0.012],
        [0.08, 0.052],
        [0.25, 0.210],
        [0.50, 0.510],
        [0.75, 0.815],
        [0.90, 0.928],
        [1.0, 0.975],
    ],
    "hue_rot_red_rad": 0.06,
    "hue_rot_green_rad": -0.14,
    "hue_rot_blue_rad": -0.07,
    "chroma_band_scale": {
        "red": 1.07,
        "orange": 1.09,
        "yellow": 1.15,
        "green": 0.94,
        "aqua": 0.92,
        "blue": 0.89,
        "purple": 0.95,
        "magenta": 0.98,
    },
    "saturation_boost": 1.08,
    "shadows_hue_deg": 195.0,
    "shadows_strength": 0.022,
    "midtones_hue_deg": 65.0,
    "midtones_strength": 0.014,
    "highlights_hue_deg": 55.0,
    "highlights_strength": 0.034,
}

DEFAULT_BOLD_SCANNERS: dict[str, dict[str, Any]] = {
    "neutral": {"direct_neutral": True},
    "flat": {
        "film_base": True,
        "paper_blend": 0.0,
        "gamma_mult": 1.0,
        "finish": {
            "mid_contrast": -0.22,
            "toe_depth": -0.026,
            "shoulder_soft": 0.14,
        },
    },
    "matte": {
        "paper_blend": 0.72,
        "gamma_mult": 0.90,
        "finish": {
            "toe_depth": -0.020,
            "mid_contrast": -0.08,
            "highlight_tint_ab": [0.002, 0.010],
            "shoulder_soft": 0.10,
        },
    },
    "warm_matte": {
        "paper_blend": 0.76,
        "gamma_mult": 0.88,
        "finish": {
            "toe_depth": -0.026,
            "mid_contrast": -0.10,
            "highlight_tint_ab": [0.006, 0.022],
            "shadow_tint_ab": [0.001, 0.008],
            "shoulder_soft": 0.12,
        },
    },
    "lustre": {
        "paper_blend": 0.74,
        "gamma_mult": 1.08,
        "finish": {
            "toe_depth": 0.012,
            "mid_contrast": 0.12,
            "highlight_tint_ab": [0.002, 0.007],
            "shadow_tint_ab": [0.001, 0.004],
        },
    },
    "gloss": {
        "paper_blend": 0.82,
        "gamma_mult": 1.14,
        "finish": {
            "toe_depth": 0.048,
            "mid_contrast": 0.18,
            "shadow_tint_ab": [-0.007, -0.006],
            "highlight_tint_ab": [0.0, 0.003],
        },
    },
    "cinema": {
        "paper_blend": 0.85,
        "gamma_mult": 1.18,
        "finish": {
            "toe_depth": 0.060,
            "mid_contrast": 0.22,
            "shadow_tint_ab": [-0.014, -0.018],
            "highlight_tint_ab": [0.008, 0.020],
        },
    },
}


def default_study_config() -> dict[str, Any]:
    return {
        "V2_physics_unchained": copy.deepcopy(DEFAULT_V2_PHYSICS),
        "V3_hybrid_finish": {"physics": copy.deepcopy(DEFAULT_V2_PHYSICS), "finish": copy.deepcopy(DEFAULT_V3_FINISH)},
        "V4_sunlit_punch": {
            "physics": copy.deepcopy(DEFAULT_V4_PHYSICS),
            "finish": copy.deepcopy(DEFAULT_V4_FINISH),
            "halation": copy.deepcopy(DEFAULT_V4_HALATION),
        },
        "V5_editorial_calm": {"physics": copy.deepcopy(DEFAULT_V5_PHYSICS), "finish": copy.deepcopy(DEFAULT_V5_FINISH)},
        "V6_legacy_tuned": copy.deepcopy(DEFAULT_V6_LEGACY),
        "bold_scanners": copy.deepcopy(DEFAULT_BOLD_SCANNERS),
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _srgb01_to_oklab(srgb: np.ndarray) -> np.ndarray:
    c = np.clip(srgb, 0.0, 1.0).astype(np.float32)
    lin = np.where(
        c <= np.float32(0.04045),
        c / np.float32(12.92),
        np.power((c + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
    )
    lms = np.maximum(lin @ _SRGB_TO_LMS.T, np.float32(0.0))
    return (np.cbrt(lms) @ _LMS_TO_OKLAB.T).astype(np.float32)


def _oklab_to_srgb01(oklab: np.ndarray) -> np.ndarray:
    lms_c = oklab @ _OKLAB_TO_LMS.T
    lms = np.maximum(lms_c * lms_c * lms_c, np.float32(0.0))
    lin = np.clip(lms @ _LMS_TO_SRGB.T, 0.0, 1.0)
    srgb = np.where(
        lin <= np.float32(0.0031308),
        lin * np.float32(12.92),
        np.float32(1.055) * np.power(np.maximum(lin, np.float32(1e-12)), np.float32(1.0 / 2.4)) - np.float32(0.055),
    )
    return np.clip(np.nan_to_num(srgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


def _wrap_angle_diff(h: np.ndarray, center: float) -> np.ndarray:
    return (h - np.float32(center) + np.float32(math.pi)) % np.float32(2.0 * math.pi) - np.float32(math.pi)


def _raised_cos_weight(h: np.ndarray, center: float, half_w: float) -> np.ndarray:
    d = np.abs(_wrap_angle_diff(h, center))
    t = np.clip(d / np.float32(max(half_w, 1e-4)), 0.0, 1.0)
    return (np.float32(0.5) * (np.float32(1.0) + np.cos(t * np.float32(math.pi)))).astype(np.float32)


def apply_finish_layer(srgb01: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """Apply offline tonal + OKLab color finish to display-sRGB float32 [0, 1]."""
    s = np.clip(np.nan_to_num(srgb01, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)

    toe_depth = float(cfg.get("toe_depth", 0.0))
    if abs(toe_depth) > 1e-6:
        if toe_depth >= 0.0:
            s = np.clip(
                s - np.float32(toe_depth) * np.power(np.float32(1.0) - s, np.float32(2.6)) * (s * np.float32(3.5)),
                0.0,
                1.0,
            )
        else:
            lift = np.float32(-toe_depth)
            s = np.clip(lift + (np.float32(1.0) - lift) * s, 0.0, 1.0)

    mid_contrast = float(cfg.get("mid_contrast", 0.0))
    if abs(mid_contrast) > 1e-6:
        k = np.float32(2.0 ** (mid_contrast * 1.4))
        s_eps = np.clip(s, np.float32(1e-5), np.float32(1.0 - 1e-5))
        sk = np.power(s_eps, k)
        ok = np.power(np.float32(1.0) - s_eps, k)
        s = np.clip(sk / np.maximum(sk + ok, np.float32(1e-6)), 0.0, 1.0)

    shoulder_soft = float(cfg.get("shoulder_soft", 0.0))
    if shoulder_soft > 1e-6:
        knee = np.float32(0.78)
        span = np.float32(1.0 - 0.78)
        over = np.maximum(s - knee, np.float32(0.0))
        compressed = knee + span * np.tanh(over / np.maximum(span * np.float32(1.0 + shoulder_soft * 2.5), np.float32(1e-4)))
        blend = np.float32(np.clip(shoulder_soft * 4.0, 0.0, 1.0))
        s = np.where(s > knee, s + blend * (compressed - s), s)
        s = np.clip(s, 0.0, 1.0)

    shadow_tint = cfg.get("shadow_tint_ab", [0.0, 0.0])
    highlight_tint = cfg.get("highlight_tint_ab", [0.0, 0.0])
    green_rot = float(cfg.get("green_rot", 0.0))
    blue_rot = float(cfg.get("blue_rot", 0.0))
    red_rot = float(cfg.get("red_rot", 0.0))
    band_sat = cfg.get("band_sat", {}) or {}
    skin_protect = float(np.clip(cfg.get("skin_protect", 0.0), 0.0, 1.0))

    needs_oklab = (
        any(abs(float(x)) > 1e-6 for x in shadow_tint)
        or any(abs(float(x)) > 1e-6 for x in highlight_tint)
        or abs(green_rot) > 1e-6
        or abs(blue_rot) > 1e-6
        or abs(red_rot) > 1e-6
        or any(abs(float(v) - 1.0) > 1e-6 for v in band_sat.values())
    )
    if not needs_oklab:
        return s

    ok = _srgb01_to_oklab(s)
    L = np.clip(ok[..., 0], 0.0, 1.0)
    a = ok[..., 1]
    b = ok[..., 2]
    C = np.sqrt(a * a + b * b)
    H = np.arctan2(b, a)

    # Peach-orange skin protection mask
    if skin_protect > 1e-6:
        hw = _raised_cos_weight(H, 0.75, 0.42)
        cw = np.clip((C - np.float32(0.015)) / np.float32(0.045), 0.0, 1.0) * np.clip(
            (np.float32(0.18) - C) / np.float32(0.10), 0.0, 1.0
        )
        lw = np.clip((L - np.float32(0.20)) / np.float32(0.20), 0.0, 1.0)
        skin_mask = hw * cw * lw * np.float32(skin_protect)
    else:
        skin_mask = np.zeros_like(L)
    damp = np.float32(1.0) - skin_mask

    # Smooth hue rotations (green ~2.45 rad, blue ~-1.75 rad, red ~0.48 rad)
    dH = np.zeros_like(H)
    if abs(green_rot) > 1e-6:
        dH += np.float32(green_rot) * _raised_cos_weight(H, 2.45, 0.65)
    if abs(blue_rot) > 1e-6:
        dH += np.float32(blue_rot) * _raised_cos_weight(H, -1.75, 0.65)
    if abs(red_rot) > 1e-6:
        dH += np.float32(red_rot) * _raised_cos_weight(H, 0.48, 0.55)
    if abs(green_rot) > 1e-6 or abs(blue_rot) > 1e-6 or abs(red_rot) > 1e-6:
        H = H + dH * damp

    # 8-band OKLab chroma multipliers
    if band_sat:
        sat_mult = np.ones_like(C)
        for band, mult in band_sat.items():
            m = float(mult)
            if abs(m - 1.0) <= 1e-6 or band not in _HSL_CENTER_RAD:
                continue
            center, hw_rad = _HSL_CENTER_RAD[band]
            w = _raised_cos_weight(H, center, hw_rad)
            # Dampen excessive chroma shifts on protected skin
            eff_m = 1.0 + (m - 1.0) * damp
            sat_mult *= np.float32(1.0) + (eff_m - np.float32(1.0)) * w
        C = np.maximum(C * sat_mult, np.float32(0.0))

    a_new = C * np.cos(H)
    b_new = C * np.sin(H)

    # Split tinting in OKLab attenuated by skin protection
    if any(abs(float(x)) > 1e-6 for x in shadow_tint):
        w_sh = np.power(np.float32(1.0) - L, np.float32(2.2)) * damp
        a_new = a_new + np.float32(float(shadow_tint[0])) * w_sh
        b_new = b_new + np.float32(float(shadow_tint[1])) * w_sh
    if any(abs(float(x)) > 1e-6 for x in highlight_tint):
        w_hi = np.power(L, np.float32(2.2)) * damp
        a_new = a_new + np.float32(float(highlight_tint[0])) * w_hi
        b_new = b_new + np.float32(float(highlight_tint[1])) * w_hi

    out_ok = np.stack([L, a_new, b_new], axis=-1)
    return _oklab_to_srgb01(out_ok)


def _to_u8(srgb01: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        np.clip(np.nan_to_num(srgb01, nan=0.0, posinf=1.0, neginf=0.0) * 255.0 + 0.5, 0.0, 255.0),
        dtype=np.uint8,
    )


def _resize_max_edge(img_u8: np.ndarray, max_edge: int) -> np.ndarray:
    h, w, _ = img_u8.shape
    longest = max(h, w)
    if longest <= max_edge:
        return img_u8
    scale = max_edge / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(img_u8, (nw, nh), interpolation=cv2.INTER_AREA)


def _save_jpeg(path: Path, img_u8: np.ndarray, quality: int = 86) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(img_u8, mode="RGB")
    try:
        im.save(path, format="JPEG", quality=quality, subsampling=0)
    finally:
        im.close()


def _make_physics_params(cfg: dict[str, Any]) -> PhysicsParams:
    return PhysicsParams(
        ev_offset=float(cfg.get("ev_offset", 0.0)),
        wb_shift_r_log=float(cfg.get("wb_shift_r_log", 0.0)),
        wb_shift_b_log=float(cfg.get("wb_shift_b_log", 0.0)),
        dir_strength=float(cfg.get("dir_strength", 0.0)),
        dir_green_to_red=float(cfg.get("dir_green_to_red", 0.0)),
        paper_blend=float(cfg.get("paper_blend", 0.0)),
        paper_gamma=float(cfg.get("paper_gamma", 1.0)),
        neg_gamma_scale=float(cfg.get("neg_gamma_scale", 1.0)),
        dmin_shadow_floor=float(cfg.get("dmin_shadow_floor", 0.004)),
        paper_name=str(cfg.get("paper_name", "lustre")),
    )


def _build_v6_spec(cfg: dict[str, Any]) -> FilmStockSpec:
    cm = cfg.get("channel_mix_matrix")
    mix = tuple(tuple(float(v) for v in row) for row in cm) if cm is not None else None
    nodes = [(float(x), float(y)) for x, y in cfg["tone_curve_nodes"]]
    gamma = tuple(float(g) for g in cfg["gamma_rgb"])
    return FilmStockSpec(
        stock_id="gold_legacy_tuned",
        display_name="Legacy Tuned",
        engine="legacy",
        native_wb_shift_k=float(cfg["native_wb_shift_k"]),
        native_tint_shift=float(cfg["native_tint_shift"]),
        channel_mix_matrix=mix,  # type: ignore[arg-type]
        gamma_rgb=gamma,  # type: ignore[arg-type]
        shoulder_onset_ev=float(cfg["shoulder_onset_ev"]),
        tone_curve_nodes=nodes,
        hue_rot_red_rad=float(cfg["hue_rot_red_rad"]),
        hue_rot_green_rad=float(cfg["hue_rot_green_rad"]),
        hue_rot_blue_rad=float(cfg["hue_rot_blue_rad"]),
        chroma_band_scale={str(k): float(v) for k, v in cfg["chroma_band_scale"].items()},
        saturation_boost=float(cfg["saturation_boost"]),
        shadows_hue_deg=float(cfg["shadows_hue_deg"]),
        shadows_strength=float(cfg["shadows_strength"]),
        midtones_hue_deg=float(cfg["midtones_hue_deg"]),
        midtones_strength=float(cfg["midtones_strength"]),
        highlights_hue_deg=float(cfg["highlights_hue_deg"]),
        highlights_strength=float(cfg["highlights_strength"]),
    )


def _rgb01_to_lab_d65(srgb01: np.ndarray) -> np.ndarray:
    c = np.clip(srgb01, 0.0, 1.0).astype(np.float32)
    lin = np.where(
        c <= np.float32(0.04045),
        c / np.float32(12.92),
        np.power((c + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
    )
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = lin @ m.T
    wp = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    ref = xyz / wp
    delta = np.float32(6.0 / 29.0)
    f = np.where(
        ref > np.float32(delta ** 3),
        np.cbrt(np.maximum(ref, np.float32(0.0))),
        ref / np.float32(3.0 * delta * delta) + np.float32(4.0 / 29.0),
    )
    L = np.float32(116.0) * f[..., 1] - np.float32(16.0)
    a = np.float32(500.0) * (f[..., 0] - f[..., 1])
    b = np.float32(200.0) * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _mean_delta_e00(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """Vectorized CIEDE2000 mean between two (H, W, 3) Lab arrays."""
    L1, a1, b1 = lab1[..., 0].astype(np.float64), lab1[..., 1].astype(np.float64), lab1[..., 2].astype(np.float64)
    L2, a2, b2 = lab2[..., 0].astype(np.float64), lab2[..., 1].astype(np.float64), lab2[..., 2].astype(np.float64)
    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))
    a1p = a1 * (1.0 + G)
    a2p = a2 * (1.0 + G)
    C1p = np.sqrt(a1p * a1p + b1 * b1)
    C2p = np.sqrt(a2p * a2p + b2 * b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = np.zeros_like(h1p)
    nz = (C1p * C2p) > 0.0
    diff_h = h2p - h1p
    dhp[nz] = np.where(
        np.abs(diff_h[nz]) <= 180.0,
        diff_h[nz],
        np.where(diff_h[nz] > 180.0, diff_h[nz] - 360.0, diff_h[nz] + 360.0),
    )
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(0.5 * dhp))
    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (C1p + C2p)
    hp_bar = 0.5 * (h1p + h2p)
    mask_wrap = nz & (np.abs(h1p - h2p) > 180.0)
    hp_bar[mask_wrap] = np.where(
        (h1p[mask_wrap] + h2p[mask_wrap]) < 360.0,
        0.5 * (h1p[mask_wrap] + h2p[mask_wrap] + 360.0),
        0.5 * (h1p[mask_wrap] + h2p[mask_wrap] - 360.0),
    )
    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar ** 7
    RC = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * ((Lp_bar - 50.0) ** 2)) / np.sqrt(20.0 + ((Lp_bar - 50.0) ** 2))
    SC = 1.0 + 0.045 * Cp_bar
    SH = 1.0 + 0.015 * Cp_bar * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC
    de2 = (dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2 + RT * (dCp / SC) * (dHp / SH)
    return float(np.mean(np.sqrt(np.maximum(de2, 0.0))))


def compute_image_metrics(srgb01: np.ndarray, ref_lab: np.ndarray | None = None) -> dict[str, float]:
    luma = 0.2126 * srgb01[..., 0] + 0.7152 * srgb01[..., 1] + 0.0722 * srgb01[..., 2]
    p02, p05, p95 = [float(x) for x in np.percentile(luma, [2, 5, 95])]
    clip_hi = float(np.mean(np.max(srgb01, axis=-1) >= 0.995) * 100.0)
    lab = _rgb01_to_lab_d65(srgb01)
    chroma = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    out: dict[str, float] = {
        "black_p02": round(p02, 4),
        "contrast_p95_p05": round(p95 - p05, 4),
        "mean_chroma": round(float(np.mean(chroma)), 3),
        "clip_hi_pct": round(clip_hi, 3),
        "mean_a": round(float(np.mean(lab[..., 1])), 3),
        "mean_b": round(float(np.mean(lab[..., 2])), 3),
    }
    if ref_lab is not None:
        out["de00_vs_neutral"] = round(_mean_delta_e00(lab, ref_lab), 3)
    return out


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _fit_tile(img_u8: np.ndarray, tile_w: int, tile_h: int) -> Image.Image:
    im = Image.fromarray(img_u8, mode="RGB")
    im.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tile_w, tile_h), (24, 24, 26))
    ox = (tile_w - im.width) // 2
    oy = (tile_h - im.height) // 2
    canvas.paste(im, (ox, oy))
    im.close()
    return canvas


def build_blind_strip(
    ref_u8: np.ndarray,
    shuffled_tiles: list[tuple[str, np.ndarray]],
    scene_info: dict[str, Any],
    out_path: Path,
) -> None:
    """Render 2x4 blind evaluation grid (Ref, A, B, C / D, E, F, Info)."""
    tile_w, tile_h = 440, 320
    header_h = 34
    pad = 12
    cols, rows = 4, 2
    cw = pad + cols * (tile_w + pad)
    ch = pad + rows * (tile_h + header_h + pad)
    sheet = Image.new("RGB", (cw, ch), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(20)
    font_small = _load_font(16)

    cells: list[tuple[str, np.ndarray | None]] = [("Ref", ref_u8)]
    cells.extend(shuffled_tiles)
    cells.append(("Info", None))

    for idx, (label, img_u8) in enumerate(cells):
        r, c = divmod(idx, cols)
        x = pad + c * (tile_w + pad)
        y = pad + r * (tile_h + header_h + pad)
        draw.text((x + 6, y + 6), label, fill=(235, 235, 238), font=font)
        if img_u8 is not None:
            tile = _fit_tile(img_u8, tile_w, tile_h)
            sheet.paste(tile, (x, y + header_h))
            tile.close()
        else:
            draw.rectangle([x, y + header_h, x + tile_w, y + header_h + tile_h], fill=(28, 28, 32), outline=(65, 65, 72))
            lines = [
                f"Scene: {scene_info.get('scene_id', 'unknown')}",
                f"Camera: {scene_info.get('camera', 'unknown')}",
                f"Bucket: {scene_info.get('bucket', 'unknown')}",
                f"EV med: {scene_info.get('ev_median', 'n/a')}",
                "",
                "Blind order: A-F shuffled",
                "Zero variant names shown",
            ]
            ty = y + header_h + 28
            for ln in lines:
                draw.text((x + 20, ty), ln, fill=(210, 210, 218), font=font_small)
                ty += 28

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=88, subsampling=0)
    sheet.close()


def build_scanner_strip(
    current_imgs: dict[str, np.ndarray],
    bold_imgs: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Render 2x7 scanner comparison JPEG (Row 1 CURRENT, Row 2 BOLD)."""
    tile_w, tile_h = 260, 190
    label_w = 104
    header_h = 30
    pad = 8
    cols = len(SCANNER_ORDER)
    cw = label_w + pad + cols * (tile_w + pad)
    ch = header_h + pad + 2 * (tile_h + pad)
    sheet = Image.new("RGB", (cw, ch), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(17)

    for c, sc_id in enumerate(SCANNER_ORDER):
        x = label_w + pad + c * (tile_w + pad)
        draw.text((x + 6, 6), SCANNER_LABELS[sc_id], fill=(235, 235, 238), font=font)

    for r, (row_label, imgs) in enumerate((("CURRENT", current_imgs), ("BOLD", bold_imgs))):
        y = header_h + pad + r * (tile_h + pad)
        draw.text((12, y + tile_h // 2 - 10), row_label, fill=(235, 235, 238), font=font)
        for c, sc_id in enumerate(SCANNER_ORDER):
            x = label_w + pad + c * (tile_w + pad)
            tile = _fit_tile(imgs[sc_id], tile_w, tile_h)
            sheet.paste(tile, (x, y))
            tile.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=86, subsampling=0)
    sheet.close()


def _get_physics_model(cache: dict[str, EmulsionModel], scanner_id: str) -> EmulsionModel:
    if scanner_id not in cache:
        cache[scanner_id] = EmulsionModel.from_runtime_optics(
            "gold_negative",
            scanner_id=scanner_id,
            process="c41_negative",
        )
    return cache[scanner_id]


def render_variants(
    rec2020: np.ndarray,
    cfg: dict[str, Any],
    model_cache: dict[str, EmulsionModel],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Render all 7 variants (V0..V6) as float32 sRGB [0, 1] arrays."""
    timings: dict[str, float] = {}
    out: dict[str, np.ndarray] = {}
    arr = np.ascontiguousarray(rec2020, dtype=np.float32)

    # V0: Camera Neutral
    t0 = time.perf_counter()
    v0_spec = get_stock_spec("neutral")
    v0_edits = EditParams(stock_id="neutral", scanner_id="neutral")
    v0_u8 = fast_film_sim(arr, v0_spec, v0_edits, film_base_w=0.0)
    out["V0_neutral"] = v0_u8.astype(np.float32) / 255.0
    timings["V0_neutral"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # V1: Gold Current (exact live stock + matte scanner)
    t0 = time.perf_counter()
    v1_spec = get_stock_spec("gold_negative")
    v1_edits = EditParams(stock_id="gold_negative", scanner_id="matte")
    v1_u8 = fast_film_sim(arr, v1_spec, v1_edits, film_base_w=0.0)
    out["V1_gold_current"] = v1_u8.astype(np.float32) / 255.0
    timings["V1_gold_current"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # V2: Physics Unchained (pure existing physics_emulsion.py)
    t0 = time.perf_counter()
    v2_cfg = cfg["V2_physics_unchained"]
    m_lustre = _get_physics_model(model_cache, str(v2_cfg.get("paper_name", "lustre")))
    v2_params = _make_physics_params(v2_cfg)
    v2_srgb = m_lustre.apply_linear_rec2020(arr, v2_params, film_base=False, return_linear=False, backend="auto")
    out["V2_physics_unchained"] = np.clip(np.nan_to_num(v2_srgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    timings["V2_physics_unchained"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # V3: Hybrid Finish
    t0 = time.perf_counter()
    v3_phys = cfg["V3_hybrid_finish"]["physics"]
    if v3_phys == v2_cfg:
        v3_base = out["V2_physics_unchained"]
    else:
        m_v3 = _get_physics_model(model_cache, str(v3_phys.get("paper_name", "lustre")))
        v3_base = np.clip(
            m_v3.apply_linear_rec2020(arr, _make_physics_params(v3_phys), film_base=False, return_linear=False, backend="auto"),
            0.0,
            1.0,
        ).astype(np.float32)
    out["V3_hybrid_finish"] = apply_finish_layer(v3_base, cfg["V3_hybrid_finish"]["finish"])
    timings["V3_hybrid_finish"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # V4: Sunlit Punch (with linear-space halation)
    t0 = time.perf_counter()
    v4_cfg = cfg["V4_sunlit_punch"]
    hal_cfg = v4_cfg["halation"]
    hal_edits = EditParams(
        stock_id="gold_negative",
        bloom=float(hal_cfg.get("bloom", 0.0)),
        halation=float(hal_cfg.get("halation", 22.0)),
        halation_threshold=float(hal_cfg.get("halation_threshold", 52.0)),
        halation_spread=float(hal_cfg.get("halation_spread", 54.0)),
    )
    arr_hal = apply_bloom_and_halation(arr, v1_spec, hal_edits)
    m_v4 = _get_physics_model(model_cache, str(v4_cfg["physics"].get("paper_name", "lustre")))
    v4_base = np.clip(
        m_v4.apply_linear_rec2020(arr_hal, _make_physics_params(v4_cfg["physics"]), film_base=False, return_linear=False, backend="auto"),
        0.0,
        1.0,
    ).astype(np.float32)
    out["V4_sunlit_punch"] = apply_finish_layer(v4_base, v4_cfg["finish"])
    timings["V4_sunlit_punch"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # V5: Editorial Calm
    t0 = time.perf_counter()
    v5_cfg = cfg["V5_editorial_calm"]
    m_v5 = _get_physics_model(model_cache, str(v5_cfg["physics"].get("paper_name", "lustre")))
    v5_base = np.clip(
        m_v5.apply_linear_rec2020(arr, _make_physics_params(v5_cfg["physics"]), film_base=False, return_linear=False, backend="auto"),
        0.0,
        1.0,
    ).astype(np.float32)
    out["V5_editorial_calm"] = apply_finish_layer(v5_base, v5_cfg["finish"])
    timings["V5_editorial_calm"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # V6: Legacy Tuned (zero physics_emulsion.py)
    t0 = time.perf_counter()
    v6_spec = _build_v6_spec(cfg["V6_legacy_tuned"])
    v6_edits = EditParams(stock_id="neutral", stock_strength=1.0, film_mode="film_sim")
    v6_lin = apply_precurve_wb_exposure(arr, v6_spec, v6_edits)
    v6_srgb_lin = rec2020_to_srgb_with_mix(v6_lin, v6_spec, 1.0)
    v6_hd = apply_hd_tone_curve(v6_srgb_lin, v6_spec, 1.0, film_base_w=0.0)
    v6_toned = apply_display_tone_presence(v6_hd, v6_edits, clarity_coarse=None, strip_y0=0, spec=v6_spec)
    v6_graded = apply_color_and_grading(v6_toned, v6_spec, v6_edits)
    out["V6_legacy_tuned"] = np.clip(np.nan_to_num(v6_graded, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    timings["V6_legacy_tuned"] = round((time.perf_counter() - t0) * 1000.0, 2)

    return out, timings


def render_scanner_comparison(
    rec2020: np.ndarray,
    cfg: dict[str, Any],
    model_cache: dict[str, EmulsionModel],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Render Current 7 vs Bold 7 scanner comparison and return Lab dE00 vs neutral."""
    arr = np.ascontiguousarray(rec2020, dtype=np.float32)
    gold_spec = get_stock_spec("gold_negative")
    neutral_spec = get_stock_spec("neutral")
    base_phys = cfg["V2_physics_unchained"]
    bold_cfgs = cfg["bold_scanners"]

    current_f: dict[str, np.ndarray] = {}
    bold_f: dict[str, np.ndarray] = {}

    for sc_id in SCANNER_ORDER:
        edits = EditParams(stock_id="gold_negative", scanner_id=sc_id)
        cur_u8 = fast_film_sim(arr, gold_spec, edits, film_base_w=0.0)
        current_f[sc_id] = cur_u8.astype(np.float32) / 255.0

        bc = bold_cfgs[sc_id]
        if bc.get("direct_neutral"):
            n_edits = EditParams(stock_id="neutral", scanner_id="neutral")
            bold_f[sc_id] = fast_film_sim(arr, neutral_spec, n_edits, film_base_w=0.0).astype(np.float32) / 255.0
        else:
            p_cfg = copy.deepcopy(base_phys)
            if "paper_blend" in bc:
                p_cfg["paper_blend"] = float(bc["paper_blend"])
            if "gamma_mult" in bc:
                p_cfg["paper_gamma"] = float(base_phys["paper_gamma"]) * float(bc["gamma_mult"])
            p_cfg["paper_name"] = sc_id if sc_id != "flat" else "lustre"
            model = _get_physics_model(model_cache, p_cfg["paper_name"])
            use_fb = bool(bc.get("film_base", False))
            srgb = model.apply_linear_rec2020(arr, _make_physics_params(p_cfg), film_base=use_fb, return_linear=False, backend="auto")
            srgb = np.clip(np.nan_to_num(srgb, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
            fin = bc.get("finish")
            bold_f[sc_id] = apply_finish_layer(srgb, fin) if fin else srgb

    cur_n_lab = _rgb01_to_lab_d65(current_f["neutral"])
    bold_n_lab = _rgb01_to_lab_d65(bold_f["neutral"])
    de_table: dict[str, dict[str, float]] = {"current": {}, "bold": {}}
    for sc_id in SCANNER_ORDER:
        de_table["current"][sc_id] = round(_mean_delta_e00(_rgb01_to_lab_d65(current_f[sc_id]), cur_n_lab), 3)
        de_table["bold"][sc_id] = round(_mean_delta_e00(_rgb01_to_lab_d65(bold_f[sc_id]), bold_n_lab), 3)

    return current_f, bold_f, de_table


def _make_synthetic_scene(h: int = 240, w: int = 360) -> np.ndarray:
    """Create a rich linear Rec.2020 synthetic test chart with sky, foliage, skin, gray ramp, and highlight."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = x / float(w - 1)
    yn = y / float(h - 1)
    img = np.zeros((h, w, 3), dtype=np.float32)
    # Smooth gradient backdrop
    img[..., 0] = 0.04 + 0.45 * xn
    img[..., 1] = 0.06 + 0.38 * (1.0 - yn)
    img[..., 2] = 0.05 + 0.55 * (1.0 - xn) * (1.0 - yn)
    # Color patches (skin, green foliage, blue sky, red accent, yellow sun, neutral ramp)
    patches = [
        (0.05, 0.25, 0.10, 0.45, (0.48, 0.24, 0.14)),
        (0.28, 0.48, 0.10, 0.45, (0.10, 0.32, 0.08)),
        (0.51, 0.71, 0.10, 0.45, (0.08, 0.22, 0.58)),
        (0.74, 0.94, 0.10, 0.45, (0.62, 0.08, 0.07)),
        (0.05, 0.25, 0.52, 0.85, (0.85, 0.68, 0.08)),
        (0.28, 0.48, 0.52, 0.85, (0.02, 0.02, 0.02)),
        (0.51, 0.71, 0.52, 0.85, (0.18, 0.18, 0.18)),
        (0.74, 0.94, 0.52, 0.85, (2.20, 2.05, 1.85)),  # HDR highlight for halation test
    ]
    for x0, x1, y0, y1, col in patches:
        mask = (xn >= x0) & (xn <= x1) & (yn >= y0) & (yn <= y1)
        img[mask] = np.array(col, dtype=np.float32)
    return img


def _run_smoke_synthetic(cfg: dict[str, Any]) -> int:
    print("Running synthetic self-test...")
    synth = _make_synthetic_scene()
    model_cache: dict[str, EmulsionModel] = {}

    variants, timings = render_variants(synth, cfg, model_cache)
    ref_lab = _rgb01_to_lab_d65(variants["V0_neutral"])
    for vid in VARIANT_ORDER:
        arr = variants[vid]
        assert np.isfinite(arr).all(), f"NaN/Inf in {vid}"
        u8 = _to_u8(arr)
        std = float(np.std(u8))
        assert std > 10.0, f"Low RGB std ({std:.2f}) in {vid}"
        m = compute_image_metrics(arr, ref_lab)
        print(f"  {vid:22s} std={std:5.1f} dE00={m['de00_vs_neutral']:5.2f} time={timings[vid]:6.1f}ms")

    cur_s, bold_s, de_tbl = render_scanner_comparison(synth, cfg, model_cache)
    for mode, imgs in (("current", cur_s), ("bold", bold_s)):
        for sc_id in SCANNER_ORDER:
            arr = imgs[sc_id]
            assert np.isfinite(arr).all(), f"NaN/Inf in scanner {mode}/{sc_id}"
            std = float(np.std(_to_u8(arr)))
            assert std > 10.0, f"Low RGB std ({std:.2f}) in scanner {mode}/{sc_id}"
    print("  Scanner mean dE00 vs neutral:")
    for sc_id in SCANNER_ORDER:
        print(f"    {sc_id:12s} current={de_tbl['current'][sc_id]:5.2f}  bold={de_tbl['bold'][sc_id]:5.2f}")

    smoke_dir = STUDY_ROOT / "smoke_synthetic"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    for vid in VARIANT_ORDER:
        _save_jpeg(smoke_dir / f"{vid}.jpg", _to_u8(variants[vid]), quality=86)
    shuffled = [(chr(ord("A") + i), _to_u8(variants[vid])) for i, vid in enumerate(VARIANT_ORDER[1:])]
    build_blind_strip(
        _to_u8(variants["V0_neutral"]),
        shuffled,
        {"scene_id": "smoke_synthetic", "camera": "Synthetic", "bucket": "test_chart", "ev_median": 0.0},
        smoke_dir / "blind_strip.jpg",
    )
    build_scanner_strip(
        {k: _to_u8(v) for k, v in cur_s.items()},
        {k: _to_u8(v) for k, v in bold_s.items()},
        smoke_dir / "scanner_strip.jpg",
    )
    print(f"Synthetic self-test PASSED. Artifacts written to {smoke_dir}")
    return 0


def _load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    for key in ("scenes", "items", "entries"):
        if isinstance(data.get(key), list):
            return data[key]
    raise ValueError(f"Unrecognized manifest format in {manifest_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="BromideLab Gold Negative & Scanner comparative study renderer.")
    parser.add_argument("--round", dest="round_id", default="r1", help="Round name under .bench/gold_joy_study/")
    parser.add_argument("--manifest", type=Path, default=STUDY_ROOT / "manifest.json", help="Path to scene manifest JSON")
    parser.add_argument("--params-json", type=Path, default=None, help="Optional parameter override JSON (for R2+)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of scenes rendered")
    parser.add_argument("--smoke-synthetic", action="store_true", help="Run 1-image synthetic self-test and exit")
    args = parser.parse_args()

    cfg = default_study_config()
    if args.params_json is not None:
        override = json.loads(args.params_json.read_text(encoding="utf-8"))
        cfg = _deep_merge(cfg, override)

    if args.smoke_synthetic:
        return _run_smoke_synthetic(cfg)

    scenes = _load_manifest(args.manifest)
    if args.limit is not None:
        scenes = scenes[: max(1, args.limit)]

    out_dir = STUDY_ROOT / args.round_id
    renders_dir = out_dir / "renders"
    sc_renders_dir = out_dir / "scanner_renders"
    blind_dir = out_dir / "blind_strips"
    sc_strips_dir = out_dir / "scanner_strips"
    for d in (renders_dir, sc_renders_dir, blind_dir, sc_strips_dir):
        d.mkdir(parents=True, exist_ok=True)

    hero_scenes = [s for s in scenes if s.get("is_hero_scanner")]
    hero_ids = {str(s.get("scene_id") or s.get("id")) for s in (hero_scenes if hero_scenes else scenes[:6])}

    model_cache: dict[str, EmulsionModel] = {}
    blind_keys: dict[str, dict[str, str]] = {}
    per_scene_metrics: dict[str, dict[str, Any]] = {}
    agg_variants: dict[str, list[dict[str, float]]] = {vid: [] for vid in VARIANT_ORDER}
    scanner_de_all: dict[str, dict[str, list[float]]] = {
        "current": {sc_id: [] for sc_id in SCANNER_ORDER},
        "bold": {sc_id: [] for sc_id in SCANNER_ORDER},
    }
    timings_total: dict[str, float] = {vid: 0.0 for vid in VARIANT_ORDER}

    for scene in scenes:
        scene_id = str(scene.get("scene_id") or scene.get("id"))
        npy_path = Path(scene["npy_path"]) if "npy_path" in scene else (STUDY_ROOT / "decoded_cache" / f"{scene_id}.npy")
        rec2020 = np.load(npy_path).astype(np.float32)

        variants, timings = render_variants(rec2020, cfg, model_cache)
        ref_lab = _rgb01_to_lab_d65(variants["V0_neutral"])
        scene_m: dict[str, Any] = {}
        u8_variants: dict[str, np.ndarray] = {}

        for vid in VARIANT_ORDER:
            arr = variants[vid]
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in {scene_id}/{vid}")
            u8 = _resize_max_edge(_to_u8(arr), 768)
            u8_variants[vid] = u8
            _save_jpeg(renders_dir / scene_id / f"{vid}.jpg", u8, quality=86)
            m = compute_image_metrics(arr, ref_lab)
            if vid == "V4_sunlit_punch":
                m["halation_test"] = float(cfg["V4_sunlit_punch"]["halation"]["halation"])
            m["render_ms"] = timings[vid]
            scene_m[vid] = m
            agg_variants[vid].append(m)
            timings_total[vid] += timings[vid]

        # Deterministic seeded shuffle of V1..V6 into A..F
        rng = random.Random(f"gold-joy:{args.round_id}:{scene_id}")
        pool = list(VARIANT_ORDER[1:])
        rng.shuffle(pool)
        letters = ["A", "B", "C", "D", "E", "F"]
        blind_keys[scene_id] = dict(zip(letters, pool))
        shuffled_tiles = [(lt, u8_variants[vid]) for lt, vid in zip(letters, pool)]
        build_blind_strip(
            u8_variants["V0_neutral"],
            shuffled_tiles,
            {
                "scene_id": scene_id,
                "camera": scene.get("camera", "unknown"),
                "bucket": scene.get("bucket", "unknown"),
                "ev_median": scene.get("ev_median", "n/a"),
            },
            blind_dir / f"{scene_id}.jpg",
        )

        # Scanner comparison on hero scenes
        if scene_id in hero_ids:
            cur_s, bold_s, de_tbl = render_scanner_comparison(rec2020, cfg, model_cache)
            cur_u8: dict[str, np.ndarray] = {}
            bold_u8: dict[str, np.ndarray] = {}
            for sc_id in SCANNER_ORDER:
                cu = _resize_max_edge(_to_u8(cur_s[sc_id]), 640)
                bu = _resize_max_edge(_to_u8(bold_s[sc_id]), 640)
                cur_u8[sc_id] = cu
                bold_u8[sc_id] = bu
                _save_jpeg(sc_renders_dir / scene_id / "current" / f"{sc_id}.jpg", cu, quality=84)
                _save_jpeg(sc_renders_dir / scene_id / "bold" / f"{sc_id}.jpg", bu, quality=84)
                scanner_de_all["current"][sc_id].append(de_tbl["current"][sc_id])
                scanner_de_all["bold"][sc_id].append(de_tbl["bold"][sc_id])
            build_scanner_strip(cur_u8, bold_u8, sc_strips_dir / f"{scene_id}_scanners.jpg")
            scene_m["scanner_de00"] = de_tbl

        per_scene_metrics[scene_id] = scene_m

    aggregate: dict[str, dict[str, float]] = {}
    for vid in VARIANT_ORDER:
        rows = agg_variants[vid]
        if not rows:
            continue
        keys = ("black_p02", "contrast_p95_p05", "mean_chroma", "clip_hi_pct", "mean_a", "mean_b", "de00_vs_neutral")
        aggregate[vid] = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}

    scanner_sep_summary: dict[str, dict[str, float]] = {"current": {}, "bold": {}}
    for mode in ("current", "bold"):
        for sc_id in SCANNER_ORDER:
            vals = scanner_de_all[mode][sc_id]
            scanner_sep_summary[mode][sc_id] = round(float(np.mean(vals)), 3) if vals else 0.0

    (out_dir / "blind_keys.json").write_text(json.dumps(blind_keys, indent=2) + "\n", encoding="utf-8")
    metrics_payload = {
        "round": args.round_id,
        "scene_count": len(scenes),
        "hero_scanner_count": len(hero_ids),
        "variant_labels": VARIANT_LABELS,
        "scanner_labels": SCANNER_LABELS,
        "params": cfg,
        "aggregate_variants": aggregate,
        "scanner_separation_de00_vs_neutral": scanner_sep_summary,
        "timings_total_ms": {k: round(v, 2) for k, v in timings_total.items()},
        "per_scene": per_scene_metrics,
    }
    (out_dir / "study_metrics.json").write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Rendered {len(scenes)} scenes to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
