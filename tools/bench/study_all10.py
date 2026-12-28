"""Offline blind A/B study renderer for all 10 Tier-1 emulsions and 7 scanners.

Zero files under `src/` are modified. Reuses decoded float32 linear Rec.2020 arrays
from `.bench/gold_joy_study/decoded_cache/`.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bromidelab.models import EditParams, get_scanner_spec, get_stock_spec, resolve_scanner_id
from bromidelab.pipeline.fast_lut import fast_film_sim
from bromidelab.pipeline.kernels import (
    _LMS_TO_OKLAB,
    _LMS_TO_SRGB,
    _OKLAB_TO_LMS,
    _SRGB_TO_LMS,
    rec2020_to_srgb_with_mix,
)
from bromidelab.pipeline.physics_emulsion import EmulsionModel, PhysicsParams

DECODED_CACHE = Path(".bench/gold_joy_study/decoded_cache")
STUDY_BASE = Path(".bench/all10_unshackled")

ALL_10_EMULSIONS: tuple[str, ...] = (
    "gold_negative",
    "fine_portrait",
    "bare_tungsten",
    "fine_chroma",
    "cool_portrait",
    "neutral_slide",
    "saturated_slide",
    "cinema_tungsten",
    "classic_mono",
    "neutral_panchromatic",
)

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

STUDY_SCENES: tuple[tuple[str, str], ...] = (
    ("06_olympus_em1mk2_colorchecker_20mp", "ColorChecker"),
    ("02_apple_iphone12pro_proraw_12mp", "Daylight Sky"),
    ("07_leica_m10_24mp", "Brick + Sky"),
    ("walk_playground_person_shadow_DSC06007", "Person Shadow"),
    ("walk_green_foliage_butterfly_DSC06047", "Foliage + White"),
    ("walk_vivid_orange_flowers_DSC05955", "Vivid Orange"),
    ("walk_white_building_overcast_DSC06055", "White Overcast"),
    ("walk_night_warm_street_DSC05925", "Night Street"),
)

SCANNER_SHEET_COMBOS: tuple[tuple[str, str, str], ...] = (
    ("gold_negative", "06_olympus_em1mk2_colorchecker_20mp", "Gold Negative — ColorChecker"),
    ("gold_negative", "walk_playground_person_shadow_DSC06007", "Gold Negative — Person Shadow"),
    ("gold_negative", "walk_white_building_overcast_DSC06055", "Gold Negative — White Overcast"),
    ("gold_negative", "walk_night_warm_street_DSC05925", "Gold Negative — Night Street"),
    ("neutral_slide", "02_apple_iphone12pro_proraw_12mp", "Neutral Slide — Daylight Sky"),
    ("classic_mono", "07_leica_m10_24mp", "Classic Mono — Brick + Sky"),
    ("neutral", "06_olympus_em1mk2_colorchecker_20mp", "Neutral — ColorChecker"),
)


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


def _linear_to_srgb_oetf(lin: np.ndarray) -> np.ndarray:
    x = np.clip(np.nan_to_num(lin, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    return np.where(
        x <= np.float32(0.0031308),
        x * np.float32(12.92),
        np.float32(1.055) * np.power(np.maximum(x, np.float32(1e-12)), np.float32(1.0 / 2.4)) - np.float32(0.055),
    ).astype(np.float32)


def apply_scanner_finish(
    srgb01: np.ndarray,
    scanner_cfg: dict[str, Any],
    *,
    process: str = "c41_negative",
    is_monochrome: bool = False,
) -> np.ndarray:
    """Reusable scanner tonal + OKLab split-tint finish on display-sRGB float32 [0, 1]."""
    s = np.clip(np.nan_to_num(srgb01, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    mode = str(scanner_cfg.get("mode", "optical_print"))

    toe_depth = float(scanner_cfg.get("toe_depth", 0.0))
    if abs(toe_depth) > 1e-6:
        if toe_depth > 0.0:
            s = np.clip(
                s - np.float32(toe_depth) * np.power(np.float32(1.0) - s, np.float32(2.6)) * (s * np.float32(3.5)),
                0.0,
                1.0,
            )
        else:
            lift = np.float32(-toe_depth)
            s = np.clip(lift + (np.float32(1.0) - lift) * s, 0.0, 1.0)

    tone_shift = scanner_cfg.get("tone_shift_for_non_neg", {}) or {}
    mid_contrast = float(tone_shift.get("contrast", 0.0))
    if abs(mid_contrast) > 1e-6 and (process in ("c41_negative", "cinema_negative", "neutral") or mode == "film_base"):
        k = np.float32(2.0 ** (mid_contrast * 1.4))
        s_eps = np.clip(s, np.float32(1e-5), np.float32(1.0 - 1e-5))
        sk = np.power(s_eps, k)
        ok = np.power(np.float32(1.0) - s_eps, k)
        s = np.clip(sk / np.maximum(sk + ok, np.float32(1e-6)), 0.0, 1.0)

    shoulder_soft = float(scanner_cfg.get("shoulder_soft", 0.0))
    if shoulder_soft > 1e-6:
        knee = np.float32(max(0.55, 1.0 - shoulder_soft * 1.4))
        span = np.float32(max(1.0 - float(knee), 1e-4))
        s = np.where(
            s > knee,
            knee + span * np.tanh((s - knee) / span),
            s,
        )
        s = np.clip(s, 0.0, 1.0)

    sh_tint = scanner_cfg.get("shadow_tint_ab", [0.0, 0.0]) or [0.0, 0.0]
    hi_tint = scanner_cfg.get("highlight_tint_ab", [0.0, 0.0]) or [0.0, 0.0]
    sh_a, sh_b = float(sh_tint[0]), float(sh_tint[1])
    hi_a, hi_b = float(hi_tint[0]), float(hi_tint[1])
    if is_monochrome:
        damp = 0.35
        sh_a *= damp
        sh_b *= damp
        hi_a *= damp
        hi_b *= damp

    if abs(sh_a) > 1e-6 or abs(sh_b) > 1e-6 or abs(hi_a) > 1e-6 or abs(hi_b) > 1e-6:
        ok = _srgb01_to_oklab(s)
        L = np.clip(ok[..., 0], 0.0, 1.0)
        sh_w = np.power(np.clip(np.float32(1.0) - L, 0.0, 1.0), np.float32(1.8))
        hi_w = np.power(np.clip(L, 0.0, 1.0), np.float32(1.8))
        ok[..., 1] = ok[..., 1] + np.float32(sh_a) * sh_w + np.float32(hi_a) * hi_w
        ok[..., 2] = ok[..., 2] + np.float32(sh_b) * sh_w + np.float32(hi_b) * hi_w
        s = _oklab_to_srgb01(ok)

    return np.clip(np.nan_to_num(s, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


def _render_neutral(lin_rec2020: np.ndarray) -> np.ndarray:
    """Simple neutral camera reference (Rec.2020 linear -> sRGB OETF)."""
    neutral_spec = get_stock_spec("neutral")
    lin_srgb = rec2020_to_srgb_with_mix(lin_rec2020, neutral_spec, 1.0)
    return _linear_to_srgb_oetf(lin_srgb)


def _render_current(lin_rec2020: np.ndarray, emulsion_id: str, scanner_id: str | None = None) -> np.ndarray:
    spec = get_stock_spec(emulsion_id)
    sc_id = scanner_id if scanner_id is not None else resolve_scanner_id(spec, None)
    edits = EditParams(scanner_id=sc_id)
    out = fast_film_sim(lin_rec2020, spec, edits, film_base_w=0.0)
    out_f = np.asarray(out, dtype=np.float32)
    if out.dtype == np.uint8 or float(np.nanmax(out_f)) > 2.0:
        out_f = out_f / np.float32(255.0)
    return np.clip(np.nan_to_num(out_f, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


def _build_candidate_model_and_params(
    emulsion_id: str,
    scanner_id: str,
    candidates: dict[str, Any],
) -> tuple[EmulsionModel, PhysicsParams, dict[str, Any]]:
    spec = get_stock_spec(emulsion_id)
    sc_cfg = candidates["scanners"][scanner_id]
    mode = str(sc_cfg.get("mode", "optical_print"))
    proc = str(spec.process or "c41_negative")

    em_cfg = candidates["emulsions"].get(emulsion_id)
    if em_cfg is not None:
        pp_dict = dict(em_cfg["physics_params"])
        cand_def_sc = str(em_cfg["default_scanner"])
        if mode in ("direct", "film_base"):
            paper_blend = 0.0
        elif scanner_id == cand_def_sc:
            paper_blend = float(pp_dict.get("paper_blend", sc_cfg.get("default_paper_blend", 0.0)))
        else:
            paper_blend = float(sc_cfg.get("default_paper_blend", pp_dict.get("paper_blend", 0.0)))
    else:
        pp_dict = dict(spec.physics_params or {})
        paper_blend = 0.0 if mode in ("direct", "film_base") else float(sc_cfg.get("default_paper_blend", 0.0))

    gamma_mult = float(sc_cfg.get("gamma_mult", 1.0))
    shadow_floor_add = float(sc_cfg.get("shadow_floor_add", 0.0))
    tone_shift = sc_cfg.get("tone_shift_for_non_neg", {}) or {}

    paper_gamma = float(pp_dict.get("paper_gamma", 1.0)) * gamma_mult
    dmin_floor = float(np.clip(float(pp_dict.get("dmin_shadow_floor", 0.005)) + shadow_floor_add, 0.0, 0.05))
    tone_contrast = float(pp_dict.get("tone_contrast", 0.0))
    black_lift = float(pp_dict.get("black_lift", 0.0))
    warmth_b = float(pp_dict.get("warmth_b", 0.0))

    if proc in ("e6_reversal", "bw_panchromatic") or emulsion_id == "neutral":
        tone_contrast += float(tone_shift.get("contrast", 0.0))
        black_lift += float(tone_shift.get("black_lift", 0.0))
        warmth_b += float(tone_shift.get("warmth_b", 0.0))

    params = PhysicsParams(
        ev_offset=float(pp_dict.get("ev_offset", 0.0)),
        wb_shift_r_log=float(pp_dict.get("wb_shift_r_log", 0.0)),
        wb_shift_b_log=float(pp_dict.get("wb_shift_b_log", 0.0)),
        dir_strength=float(pp_dict.get("dir_strength", 0.0)),
        dir_green_to_red=float(pp_dict.get("dir_green_to_red", 0.0)),
        paper_blend=float(np.clip(paper_blend, 0.0, 1.0)),
        paper_gamma=float(paper_gamma),
        neg_gamma_scale=float(pp_dict.get("neg_gamma_scale", 1.0)),
        dmin_shadow_floor=dmin_floor,
        tone_contrast=tone_contrast,
        black_lift=max(0.0, black_lift),
        warmth_b=warmth_b,
        paper_name=scanner_id,
    )

    model = EmulsionModel.from_runtime_optics(
        emulsion_id,
        scanner_id=scanner_id,
        process=proc,
        bw_config=spec.bw_config,
    )
    return model, params, sc_cfg


def _render_candidate(
    lin_rec2020: np.ndarray,
    emulsion_id: str,
    scanner_id: str,
    candidates: dict[str, Any],
) -> np.ndarray:
    spec = get_stock_spec(emulsion_id)
    if emulsion_id == "neutral" and scanner_id == "neutral":
        return _render_neutral(lin_rec2020)

    sc_cfg = candidates["scanners"][scanner_id]
    if emulsion_id == "neutral":
        base = _render_neutral(lin_rec2020)
        return apply_scanner_finish(base, sc_cfg, process="neutral", is_monochrome=False)

    model, params, sc_cfg = _build_candidate_model_and_params(emulsion_id, scanner_id, candidates)
    use_film_base = str(sc_cfg.get("mode", "")) == "film_base"
    out = model.apply_linear_rec2020(
        lin_rec2020,
        params,
        film_base=use_film_base,
        return_linear=False,
        backend="auto",
    )
    out = apply_scanner_finish(
        out,
        sc_cfg,
        process=str(spec.process or "c41_negative"),
        is_monochrome=bool(spec.is_monochrome),
    )
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)


def _mean_de00_oklab(a_srgb: np.ndarray, b_srgb: np.ndarray) -> float:
    """Fast perceptual ΔE proxy using OKLab Euclidean * 100 (subsampled)."""
    step = max(1, min(a_srgb.shape[0], a_srgb.shape[1]) // 160)
    oa = _srgb01_to_oklab(a_srgb[::step, ::step])
    ob = _srgb01_to_oklab(b_srgb[::step, ::step])
    diff = oa - ob
    return float(np.mean(np.sqrt(np.sum(diff * diff, axis=-1))) * 100.0)


def _image_stats(srgb: np.ndarray) -> dict[str, float]:
    ok = _srgb01_to_oklab(srgb[::4, ::4])
    L = ok[..., 0]
    C = np.sqrt(ok[..., 1] ** 2 + ok[..., 2] ** 2)
    luma = 0.2126 * srgb[..., 0] + 0.7152 * srgb[..., 1] + 0.0722 * srgb[..., 2]
    p02, p05, p95 = np.percentile(luma, [2, 5, 95])
    clip_hi = float(np.mean(np.max(srgb, axis=-1) >= 0.995) * 100.0)
    return {
        "black_p02": float(p02),
        "contrast_p95_p05": float(p95 - p05),
        "mean_chroma": float(np.mean(C)),
        "clip_hi_pct": clip_hi,
        "mean_L": float(np.mean(L)),
    }


def _to_u8(srgb01: np.ndarray) -> np.ndarray:
    return np.clip(np.round(srgb01 * 255.0), 0, 255).astype(np.uint8)


def _fit_tile(img_u8: np.ndarray, tile_w: int, tile_h: int) -> np.ndarray:
    h, w = img_u8.shape[:2]
    scale = min(tile_w / w, tile_h / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(img_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((tile_h, tile_w, 3), 24, dtype=np.uint8)
    y0 = (tile_h - nh) // 2
    x0 = (tile_w - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _save_preview(srgb01: np.ndarray, path: Path, max_edge: int = 560, quality: int = 82) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = _to_u8(srgb01)
    h, w = u8.shape[:2]
    if max(h, w) > max_edge:
        scale = max_edge / max(h, w)
        u8 = cv2.resize(u8, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    Image.fromarray(u8).save(path, format="JPEG", quality=quality, optimize=True)


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_blind_emulsion_sheet(
    emulsion_id: str,
    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    out_path: Path,
    *,
    tile_w: int = 360,
    tile_h: int = 240,
) -> None:
    label_w = 138
    gap = 8
    header_h = 44
    cols = 3
    w = label_w + cols * tile_w + (cols + 1) * gap
    h = header_h + len(rows) * tile_h + (len(rows) + 1) * gap
    canvas = Image.new("RGB", (w, h), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    font_title = _get_font(18)
    font_hdr = _get_font(15)
    font_row = _get_font(13)

    draw.text((14, 12), f"{emulsion_id}  (Blind A/B)", fill=(235, 235, 240), font=font_title)
    headers = ("Reference", "A", "B")
    for c, text in enumerate(headers):
        x = label_w + gap + c * (tile_w + gap) + 10
        draw.text((x, 14), text, fill=(210, 210, 220), font=font_hdr)

    for r, (scene_label, ref_img, a_img, b_img) in enumerate(rows):
        y = header_h + gap + r * (tile_h + gap)
        draw.text((12, y + tile_h // 2 - 8), scene_label, fill=(200, 200, 210), font=font_row)
        for c, im in enumerate((ref_img, a_img, b_img)):
            x = label_w + gap + c * (tile_w + gap)
            tile = _fit_tile(_to_u8(im), tile_w, tile_h)
            canvas.paste(Image.fromarray(tile), (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88, optimize=True)


def _make_scanner_sheet(
    title: str,
    curr_imgs: list[np.ndarray],
    new_imgs: list[np.ndarray],
    out_path: Path,
    *,
    tile_w: int = 230,
    tile_h: int = 160,
) -> None:
    label_w = 96
    gap = 6
    header_h = 56
    cols = len(SCANNER_ORDER)
    w = label_w + cols * tile_w + (cols + 1) * gap
    h = header_h + 2 * tile_h + 3 * gap
    canvas = Image.new("RGB", (w, h), (18, 18, 20))
    draw = ImageDraw.Draw(canvas)
    font_title = _get_font(17)
    font_hdr = _get_font(13)
    font_row = _get_font(14)

    draw.text((12, 8), title, fill=(235, 235, 240), font=font_title)
    for c, sc_id in enumerate(SCANNER_ORDER):
        x = label_w + gap + c * (tile_w + gap) + 6
        draw.text((x, 34), SCANNER_LABELS[sc_id], fill=(210, 210, 220), font=font_hdr)

    for r, (rlabel, imgs) in enumerate((("CURRENT", curr_imgs), ("NEW", new_imgs))):
        y = header_h + gap + r * (tile_h + gap)
        draw.text((12, y + tile_h // 2 - 8), rlabel, fill=(220, 220, 225), font=font_row)
        for c, im in enumerate(imgs):
            x = label_w + gap + c * (tile_w + gap)
            tile = _fit_tile(_to_u8(im), tile_w, tile_h)
            canvas.paste(Image.fromarray(tile), (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88, optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Blind A/B study for all 10 emulsions and 7 scanners")
    parser.add_argument("--round", default="r1", help="Round name under .bench/all10_unshackled/")
    parser.add_argument(
        "--candidates",
        default=".bench/all10_unshackled/candidates.json",
        help="Path to candidates JSON",
    )
    parser.add_argument("--only", default="", help="Comma-separated emulsion IDs to render")
    parser.add_argument("--seed", type=int, default=20261228, help="RNG seed for blind A/B flips")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cand_path = Path(args.candidates)
    candidates = json.loads(cand_path.read_text(encoding="utf-8"))

    round_dir = STUDY_BASE / args.round
    blind_dir = round_dir / "blind_emulsions"
    scanner_dir = round_dir / "scanner_sheets"
    renders_dir = round_dir / "renders"
    blind_dir.mkdir(parents=True, exist_ok=True)
    scanner_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)

    emulsions = (
        [e.strip() for e in args.only.split(",") if e.strip()]
        if args.only.strip()
        else list(ALL_10_EMULSIONS)
    )

    # Load decoded scenes once
    scenes: dict[str, np.ndarray] = {}
    neutrals: dict[str, np.ndarray] = {}
    for sid, _ in STUDY_SCENES:
        arr = np.load(DECODED_CACHE / f"{sid}.npy").astype(np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite input array for scene {sid}")
        scenes[sid] = arr
        neutrals[sid] = _render_neutral(arr)

    rng = random.Random(args.seed)
    blind_keys: dict[str, dict[str, str]] = {}
    emulsion_metrics: dict[str, Any] = {}

    for em_id in emulsions:
        flipped = rng.random() < 0.5
        if flipped:
            blind_keys[em_id] = {"A": "CANDIDATE", "B": "CURRENT"}
        else:
            blind_keys[em_id] = {"A": "CURRENT", "B": "CANDIDATE"}

        cand_sc = str(candidates["emulsions"][em_id]["default_scanner"])
        curr_stats_list: list[dict[str, float]] = []
        cand_stats_list: list[dict[str, float]] = []
        de_curr_neut: list[float] = []
        de_cand_neut: list[float] = []
        de_cand_curr: list[float] = []
        rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

        for sid, slabel in STUDY_SCENES:
            lin = scenes[sid]
            neut = neutrals[sid]
            curr = _render_current(lin, em_id, None)
            cand = _render_candidate(lin, em_id, cand_sc, candidates)
            if not (np.isfinite(curr).all() and np.isfinite(cand).all()):
                raise ValueError(f"Non-finite output for {em_id} on {sid}")

            curr_stats_list.append(_image_stats(curr))
            cand_stats_list.append(_image_stats(cand))
            de_curr_neut.append(_mean_de00_oklab(curr, neut))
            de_cand_neut.append(_mean_de00_oklab(cand, neut))
            de_cand_curr.append(_mean_de00_oklab(cand, curr))

            _save_preview(curr, renders_dir / em_id / "curr" / f"{sid}.jpg")
            _save_preview(cand, renders_dir / em_id / "cand" / f"{sid}.jpg")

            a_img, b_img = (cand, curr) if flipped else (curr, cand)
            rows.append((slabel, neut, a_img, b_img))

        _make_blind_emulsion_sheet(em_id, rows, blind_dir / f"{em_id}.jpg")

        def _mean_dict(items: list[dict[str, float]]) -> dict[str, float]:
            keys = items[0].keys()
            return {k: round(float(np.mean([d[k] for d in items])), 4) for k in keys}

        emulsion_metrics[em_id] = {
            "candidate_scanner": cand_sc,
            "current_mean": _mean_dict(curr_stats_list),
            "candidate_mean": _mean_dict(cand_stats_list),
            "de_curr_vs_neutral": round(float(np.mean(de_curr_neut)), 2),
            "de_cand_vs_neutral": round(float(np.mean(de_cand_neut)), 2),
            "de_cand_vs_curr": round(float(np.mean(de_cand_curr)), 2),
        }

    # Scanner sheets (only on full run unless requested)
    scanner_metrics: dict[str, Any] = {}
    if not args.only.strip():
        optical_ids = ["matte", "warm_matte", "lustre", "gloss", "cinema"]
        for em_id, sid, title in SCANNER_SHEET_COMBOS:
            lin = scenes[sid]
            curr_imgs = [_render_current(lin, em_id, sc) for sc in SCANNER_ORDER]
            new_imgs = [_render_candidate(lin, em_id, sc, candidates) for sc in SCANNER_ORDER]
            for sc, ci, ni in zip(SCANNER_ORDER, curr_imgs, new_imgs):
                if not (np.isfinite(ci).all() and np.isfinite(ni).all()):
                    raise ValueError(f"Non-finite scanner output for {em_id}/{sid}/{sc}")

            slug = f"{em_id}__{sid}"
            _make_scanner_sheet(title, curr_imgs, new_imgs, scanner_dir / f"{slug}.jpg")

            c_map = dict(zip(SCANNER_ORDER, curr_imgs))
            n_map = dict(zip(SCANNER_ORDER, new_imgs))

            def _pair_stats(m: dict[str, np.ndarray]) -> dict[str, Any]:
                vs_neut = {sc: round(_mean_de00_oklab(m[sc], m["neutral"]), 2) for sc in SCANNER_ORDER[1:]}
                pairs: dict[str, float] = {}
                min_pair = (999.0, "")
                for i, s1 in enumerate(optical_ids):
                    for s2 in optical_ids[i + 1 :]:
                        d = _mean_de00_oklab(m[s1], m[s2])
                        k = f"{s1}<->{s2}"
                        pairs[k] = round(d, 2)
                        if d < min_pair[0]:
                            min_pair = (d, k)
                return {
                    "vs_neutral": vs_neut,
                    "min_optical_pair": round(min_pair[0], 2),
                    "min_optical_pair_name": min_pair[1],
                    "lustre_gloss": pairs.get("lustre<->gloss", 0.0),
                    "gloss_cinema": pairs.get("gloss<->cinema", 0.0),
                    "lustre_cinema": pairs.get("lustre<->cinema", 0.0),
                }

            scanner_metrics[slug] = {
                "current": _pair_stats(c_map),
                "new": _pair_stats(n_map),
            }

    (round_dir / "blind_keys.json").write_text(json.dumps(blind_keys, indent=2), encoding="utf-8")
    metrics_out = {
        "round": args.round,
        "emulsions": emulsion_metrics,
        "scanners": scanner_metrics,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (round_dir / "study_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    # Compact console summary
    print(f"Done in {metrics_out['elapsed_s']:.1f}s -> {round_dir}")
    print("\nEMULSIONS (8-scene mean):")
    print(f"{'emulsion':<22} {'sc':<10} {'dE(c/n)':>7} {'dE(n/n)':>7} {'dE(c/c)':>7} {'ctr_c':>6} {'ctr_n':>6} {'clip_c':>6} {'clip_n':>6}")
    for em_id, m in emulsion_metrics.items():
        cm, nm = m["current_mean"], m["candidate_mean"]
        print(
            f"{em_id:<22} {m['candidate_scanner']:<10} "
            f"{m['de_curr_vs_neutral']:>7.2f} {m['de_cand_vs_neutral']:>7.2f} {m['de_cand_vs_curr']:>7.2f} "
            f"{cm['contrast_p95_p05']:>6.3f} {nm['contrast_p95_p05']:>6.3f} "
            f"{cm['clip_hi_pct']:>6.2f} {nm['clip_hi_pct']:>6.2f}"
        )
    if scanner_metrics:
        print("\nSCANNERS (optical pairwise dE):")
        print(f"{'sheet':<42} {'mode':<5} {'min':>5} {'L-G':>5} {'G-C':>5} {'L-C':>5} {'min_pair'}")
        for slug, sm in scanner_metrics.items():
            for mode in ("current", "new"):
                p = sm[mode]
                print(
                    f"{slug[:42]:<42} {mode[:4]:<5} {p['min_optical_pair']:>5.2f} "
                    f"{p['lustre_gloss']:>5.2f} {p['gloss_cinema']:>5.2f} {p['lustre_cinema']:>5.2f} {p['min_optical_pair_name']}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
