"""Data models for grain-free photochemical film simulations, Lightroom develop params, and state."""

from collections.abc import Iterable
import math
import re
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

HSL_BANDS: tuple[str, ...] = (
    "red",
    "orange",
    "yellow",
    "green",
    "aqua",
    "blue",
    "purple",
    "magenta",
)

DEFAULT_CURVE_POINTS: list[tuple[float, float]] = [
    (0.0, 0.0),
    (0.25, 0.25),
    (0.50, 0.50),
    (0.75, 0.75),
    (1.0, 1.0),
]


class FilmStockSpec(BaseModel):
    """Calibrated grain-free photochemical parameters grounded in docs/film_stock_simulation_spec.md."""

    stock_id: str = "kodak_gold_200"
    display_name: str = "Kodak Gold 200"
    family: str = "c41"  # base | c41 | slide | cinema | creative | bw
    category: str = "Warm C-41"
    tagline: str = "Golden highlights, lush greens, subtle teal shadows"
    swatches: tuple[str, str, str] = ("#e6a83a", "#4e8a6b", "#2d646b")
    is_monochrome: bool = False
    mono_weights: tuple[float, float, float] = (0.2627, 0.6780, 0.0593)

    native_wb_shift_k: float = 0.0
    native_tint_shift: float = 0.0
    gamma_rgb: tuple[float, float, float] = (0.64, 0.66, 0.68)
    shoulder_onset_ev: float = 3.6
    tone_curve_nodes: list[tuple[float, float]] = [
        (0.0, 0.02),
        (0.10, 0.07),
        (0.25, 0.215),
        (0.50, 0.505),
        (0.75, 0.795),
        (0.88, 0.905),
        (1.0, 0.96),
    ]
    shadows_hue_deg: float = 175.0
    shadows_strength: float = 0.015
    midtones_hue_deg: float = 60.0
    midtones_strength: float = 0.015
    highlights_hue_deg: float = 55.0
    highlights_strength: float = 0.025
    saturation_boost: float = 1.08
    hue_rot_red_rad: float = 0.04
    hue_rot_green_rad: float = -0.07
    hue_rot_blue_rad: float = -0.03
    chroma_band_scale: dict[str, float] = Field(default_factory=dict)
    channel_mix_matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ] | None = None
    halation_threshold_lin: float = 1.4
    halation_strength: float = 0.12
    halation_radius_pct: float = 0.65
    halation_rgb_weights: tuple[float, float, float] = (1.0, 0.32, 0.08)
    default_halation: float = 12.0
    default_halation_thresh: float = 55.0
    default_halation_spread: float = 50.0
    bloom_strength: float = 0.0
    bloom_radius_pct: float = 2.0


STOCK_SPECS: dict[str, FilmStockSpec] = {
    "neutral": FilmStockSpec(
        stock_id="neutral",
        display_name="Camera Neutral",
        family="base",
        category="Digital RAW",
        tagline="Clean scene-referred RAW profile with gentle highlight rolloff",
        swatches=("#9c958d", "#6f6961", "#3a352f"),
        gamma_rgb=(0.56, 0.56, 0.56),
        shoulder_onset_ev=4.0,
        tone_curve_nodes=[
            (0.0, 0.0),
            (0.12, 0.09),
            (0.25, 0.225),
            (0.50, 0.50),
            (0.75, 0.775),
            (0.90, 0.915),
            (1.0, 1.0),
        ],
        shadows_strength=0.0,
        midtones_strength=0.0,
        highlights_strength=0.0,
        saturation_boost=1.0,
        hue_rot_red_rad=0.0,
        hue_rot_green_rad=0.0,
        hue_rot_blue_rad=0.0,
        halation_strength=0.0,
        default_halation=0.0,
        bloom_strength=0.0,
    ),
    # ---- Color Negative (C-41) ----
    "kodak_gold_200": FilmStockSpec(
        stock_id="kodak_gold_200",
        display_name="Kodak Gold 200",
        family="c41",
        category="Warm C-41",
        tagline="Sunlit golden warmth, yellow-shifted foliage, classic consumer glow",
        swatches=("#e7a739", "#5c8c58", "#2d6d6f"),
        chroma_band_scale={"yellow": 1.10, "orange": 1.08, "blue": 0.92},
        default_halation=12.0,
    ),
    "kodak_colorplus_200": FilmStockSpec(
        stock_id="kodak_colorplus_200",
        display_name="Kodak ColorPlus 200",
        family="c41",
        category="Retro C-41",
        tagline="Softer vintage contrast, nostalgic amber wash, cool blue-violet lows",
        swatches=("#df9d46", "#c9744d", "#514f73"),
        native_wb_shift_k=110.0,
        gamma_rgb=(0.59, 0.60, 0.62),
        shoulder_onset_ev=4.1,
        tone_curve_nodes=[
            (0.0, 0.016),
            (0.10, 0.075),
            (0.25, 0.22),
            (0.50, 0.505),
            (0.75, 0.78),
            (0.90, 0.905),
            (1.0, 0.955),
        ],
        shadows_hue_deg=255.0,
        shadows_strength=0.012,
        midtones_hue_deg=52.0,
        midtones_strength=0.018,
        highlights_hue_deg=48.0,
        highlights_strength=0.024,
        saturation_boost=1.04,
        hue_rot_red_rad=0.045,
        hue_rot_green_rad=-0.055,
        hue_rot_blue_rad=-0.02,
        chroma_band_scale={"yellow": 1.12, "orange": 1.10, "red": 1.08, "blue": 0.88},
        default_halation=11.0,
    ),
    "kodak_ultramax_400": FilmStockSpec(
        stock_id="kodak_ultramax_400",
        display_name="Kodak UltraMax 400",
        family="c41",
        category="Vibrant C-41",
        tagline="Punchy T-grain contrast, bold reds & cyan-blues, lively street pop",
        swatches=("#e06743", "#4998c9", "#2c615b"),
        native_wb_shift_k=45.0,
        gamma_rgb=(0.68, 0.69, 0.71),
        shoulder_onset_ev=3.8,
        tone_curve_nodes=[
            (0.0, 0.010),
            (0.10, 0.055),
            (0.25, 0.195),
            (0.50, 0.495),
            (0.75, 0.805),
            (0.90, 0.925),
            (1.0, 0.975),
        ],
        shadows_hue_deg=162.0,
        shadows_strength=0.018,
        midtones_hue_deg=52.0,
        midtones_strength=0.012,
        highlights_hue_deg=50.0,
        highlights_strength=0.016,
        saturation_boost=1.14,
        hue_rot_red_rad=0.025,
        hue_rot_green_rad=-0.035,
        hue_rot_blue_rad=-0.02,
        chroma_band_scale={"red": 1.14, "blue": 1.12, "orange": 1.08, "yellow": 1.06},
        default_halation=10.0,
    ),
    "kodak_portra_160": FilmStockSpec(
        stock_id="kodak_portra_160",
        display_name="Kodak Portra 160",
        family="c41",
        category="Studio C-41",
        tagline="Quiet pastel primaries, soft contrast, porcelain skin transitions",
        swatches=("#e6c3ab", "#a8b295", "#7a93a1"),
        gamma_rgb=(0.52, 0.54, 0.55),
        shoulder_onset_ev=5.8,
        tone_curve_nodes=[
            (0.0, 0.022),
            (0.10, 0.095),
            (0.25, 0.245),
            (0.50, 0.515),
            (0.75, 0.775),
            (0.90, 0.905),
            (1.0, 0.96),
        ],
        shadows_hue_deg=198.0,
        shadows_strength=0.009,
        midtones_hue_deg=44.0,
        midtones_strength=0.008,
        highlights_hue_deg=48.0,
        highlights_strength=0.007,
        saturation_boost=0.90,
        hue_rot_red_rad=0.01,
        hue_rot_green_rad=-0.04,
        hue_rot_blue_rad=0.01,
        chroma_band_scale={"red": 0.94, "blue": 0.88, "green": 0.92},
        halation_threshold_lin=1.55,
        halation_strength=0.06,
        halation_radius_pct=0.50,
        default_halation=6.0,
        bloom_radius_pct=2.2,
    ),
    "kodak_portra_400": FilmStockSpec(
        stock_id="kodak_portra_400",
        display_name="Kodak Portra 400",
        family="c41",
        category="Portrait C-41",
        tagline="Luminous skin tones, wide +5.5 EV latitude, creamy soft highlights",
        swatches=("#e8b895", "#d99d73", "#5f7f8c"),
        gamma_rgb=(0.56, 0.58, 0.60),
        shoulder_onset_ev=5.5,
        tone_curve_nodes=[
            (0.0, 0.015),
            (0.10, 0.08),
            (0.25, 0.23),
            (0.50, 0.51),
            (0.75, 0.78),
            (0.90, 0.91),
            (1.0, 0.965),
        ],
        shadows_hue_deg=195.0,
        shadows_strength=0.012,
        midtones_hue_deg=42.0,
        midtones_strength=0.010,
        highlights_hue_deg=48.0,
        highlights_strength=0.008,
        saturation_boost=0.96,
        hue_rot_red_rad=0.01,
        hue_rot_green_rad=-0.02,
        hue_rot_blue_rad=0.01,
        chroma_band_scale={"orange": 1.04, "blue": 0.86, "aqua": 0.90},
        halation_threshold_lin=1.5,
        halation_strength=0.08,
        halation_radius_pct=0.55,
        halation_rgb_weights=(1.0, 0.28, 0.06),
        default_halation=8.0,
        bloom_radius_pct=2.2,
    ),
    "kodak_portra_800": FilmStockSpec(
        stock_id="kodak_portra_800",
        display_name="Kodak Portra 800",
        family="c41",
        category="Low-Light C-41",
        tagline="Richer golden skin, bolder reds & cobalt blues, punchy low-light curve",
        swatches=("#e59c6b", "#d95b4e", "#38689c"),
        native_wb_shift_k=65.0,
        gamma_rgb=(0.62, 0.63, 0.65),
        shoulder_onset_ev=4.9,
        tone_curve_nodes=[
            (0.0, 0.014),
            (0.10, 0.070),
            (0.25, 0.215),
            (0.50, 0.505),
            (0.75, 0.795),
            (0.90, 0.915),
            (1.0, 0.97),
        ],
        shadows_hue_deg=190.0,
        shadows_strength=0.010,
        midtones_hue_deg=45.0,
        midtones_strength=0.015,
        highlights_hue_deg=48.0,
        highlights_strength=0.014,
        saturation_boost=1.07,
        hue_rot_red_rad=0.015,
        hue_rot_green_rad=-0.025,
        hue_rot_blue_rad=0.015,
        chroma_band_scale={"red": 1.14, "yellow": 1.12, "orange": 1.08, "blue": 1.10},
        halation_threshold_lin=1.4,
        halation_strength=0.10,
        halation_radius_pct=0.62,
        default_halation=10.0,
    ),
    "kodak_ektar_100": FilmStockSpec(
        stock_id="kodak_ektar_100",
        display_name="Kodak Ektar 100",
        family="c41",
        category="Vivid C-41",
        tagline="Ultra-vivid DIR primaries, cyan-blue skies, crisp firm contrast",
        swatches=("#d94343", "#2d78c4", "#2f9c73"),
        gamma_rgb=(0.60, 0.57, 0.62),
        shoulder_onset_ev=4.3,
        tone_curve_nodes=[
            (0.0, 0.008),
            (0.12, 0.052),
            (0.25, 0.195),
            (0.50, 0.495),
            (0.75, 0.805),
            (0.90, 0.925),
            (1.0, 0.985),
        ],
        shadows_hue_deg=205.0,
        shadows_strength=0.014,
        midtones_hue_deg=40.0,
        midtones_strength=0.004,
        highlights_hue_deg=45.0,
        highlights_strength=0.006,
        saturation_boost=1.22,
        hue_rot_red_rad=-0.04,
        hue_rot_green_rad=0.02,
        hue_rot_blue_rad=-0.02,
        chroma_band_scale={"blue": 1.24, "red": 1.20, "aqua": 1.18, "green": 1.15, "orange": 1.08},
        halation_threshold_lin=1.5,
        halation_strength=0.08,
        halation_radius_pct=0.50,
        default_halation=8.0,
        bloom_radius_pct=1.8,
    ),
    "fujifilm_pro_400h": FilmStockSpec(
        stock_id="fujifilm_pro_400h",
        display_name="Fujifilm Pro 400H",
        family="c41",
        category="4-Layer C-41",
        tagline="515nm cyan-layer mint foliage, porcelain skin, lifted pastel blacks",
        swatches=("#79bfa9", "#e5c7c2", "#5d7c99"),
        gamma_rgb=(0.55, 0.56, 0.58),
        shoulder_onset_ev=5.0,
        tone_curve_nodes=[
            (0.0, 0.03),
            (0.10, 0.10),
            (0.25, 0.26),
            (0.50, 0.535),
            (0.75, 0.785),
            (0.90, 0.915),
            (1.0, 0.98),
        ],
        shadows_hue_deg=320.0,
        shadows_strength=0.008,
        midtones_hue_deg=190.0,
        midtones_strength=0.004,
        highlights_hue_deg=330.0,
        highlights_strength=0.006,
        saturation_boost=0.95,
        hue_rot_red_rad=-0.03,
        hue_rot_green_rad=0.08,
        hue_rot_blue_rad=-0.05,
        chroma_band_scale={"orange": 0.85, "green": 0.98, "blue": 1.04},
        halation_threshold_lin=1.55,
        halation_strength=0.06,
        halation_radius_pct=0.50,
        halation_rgb_weights=(1.0, 0.26, 0.06),
        default_halation=6.0,
        bloom_radius_pct=2.4,
    ),
    "fujifilm_superia_400": FilmStockSpec(
        stock_id="fujifilm_superia_400",
        display_name="Fujifilm Superia 400",
        family="c41",
        category="Street C-41",
        tagline="Emerald greens, snappy street contrast, cool cyan-green shadows",
        swatches=("#41a874", "#c95f97", "#2b5e57"),
        gamma_rgb=(0.65, 0.68, 0.72),
        shoulder_onset_ev=4.2,
        tone_curve_nodes=[
            (0.0, 0.015),
            (0.10, 0.065),
            (0.25, 0.205),
            (0.50, 0.50),
            (0.75, 0.80),
            (0.90, 0.92),
            (1.0, 0.97),
        ],
        shadows_hue_deg=145.0,
        shadows_strength=0.022,
        midtones_hue_deg=315.0,
        midtones_strength=0.007,
        highlights_hue_deg=45.0,
        highlights_strength=0.006,
        saturation_boost=1.07,
        hue_rot_red_rad=-0.03,
        hue_rot_green_rad=0.05,
        hue_rot_blue_rad=-0.04,
        chroma_band_scale={"green": 1.15, "magenta": 1.12, "blue": 1.05},
        halation_threshold_lin=1.45,
        halation_strength=0.09,
        halation_radius_pct=0.55,
        halation_rgb_weights=(1.0, 0.28, 0.06),
        default_halation=10.0,
        bloom_radius_pct=2.0,
    ),
    "fujifilm_c200": FilmStockSpec(
        stock_id="fujifilm_c200",
        display_name="Fujicolor C200",
        family="c41",
        category="Daylight C-41",
        tagline="Crisp separated blues & cool foliage greens, lively daylight snap",
        swatches=("#4a9ad4", "#46a67e", "#d46a6a"),
        gamma_rgb=(0.63, 0.64, 0.65),
        shoulder_onset_ev=4.3,
        tone_curve_nodes=[
            (0.0, 0.012),
            (0.10, 0.062),
            (0.25, 0.205),
            (0.50, 0.50),
            (0.75, 0.795),
            (0.90, 0.915),
            (1.0, 0.975),
        ],
        shadows_hue_deg=165.0,
        shadows_strength=0.012,
        midtones_hue_deg=190.0,
        midtones_strength=0.004,
        highlights_hue_deg=48.0,
        highlights_strength=0.008,
        saturation_boost=1.08,
        hue_rot_red_rad=-0.03,
        hue_rot_green_rad=0.06,
        hue_rot_blue_rad=-0.02,
        chroma_band_scale={"blue": 1.10, "green": 1.10, "aqua": 1.08, "red": 1.06},
        default_halation=8.0,
    ),
    "agfa_vista_200": FilmStockSpec(
        stock_id="agfa_vista_200",
        display_name="Agfa Vista 200",
        family="c41",
        category="Holiday C-41",
        tagline="Deep rich blacks, saturated holiday reds & golds, snappy commercial pop",
        swatches=("#df4e42", "#e3a63b", "#396e9c"),
        native_wb_shift_k=55.0,
        gamma_rgb=(0.69, 0.70, 0.71),
        shoulder_onset_ev=3.9,
        tone_curve_nodes=[
            (0.0, 0.008),
            (0.10, 0.048),
            (0.25, 0.185),
            (0.50, 0.50),
            (0.75, 0.815),
            (0.90, 0.93),
            (1.0, 0.98),
        ],
        shadows_hue_deg=200.0,
        shadows_strength=0.012,
        midtones_hue_deg=45.0,
        midtones_strength=0.010,
        highlights_hue_deg=48.0,
        highlights_strength=0.015,
        saturation_boost=1.15,
        hue_rot_red_rad=0.03,
        hue_rot_green_rad=-0.02,
        hue_rot_blue_rad=0.01,
        chroma_band_scale={"red": 1.18, "orange": 1.14, "yellow": 1.12, "blue": 1.05},
        default_halation=9.0,
    ),
    # ---- Color Reversal Slide (E-6 / K-14) ----
    "kodak_ektachrome_e100": FilmStockSpec(
        stock_id="kodak_ektachrome_e100",
        display_name="Kodak Ektachrome E100",
        family="slide",
        category="Slide E-6",
        tagline="Clean cool-neutral whites, crisp skies, rich slide micro-contrast",
        swatches=("#4b88d8", "#d95b66", "#d8e3ef"),
        native_wb_shift_k=-120.0,
        gamma_rgb=(0.69, 0.69, 0.70),
        shoulder_onset_ev=3.3,
        tone_curve_nodes=[
            (0.0, 0.005),
            (0.12, 0.045),
            (0.25, 0.175),
            (0.50, 0.495),
            (0.75, 0.81),
            (0.90, 0.935),
            (1.0, 0.99),
        ],
        shadows_hue_deg=225.0,
        shadows_strength=0.006,
        midtones_hue_deg=225.0,
        midtones_strength=0.003,
        highlights_hue_deg=225.0,
        highlights_strength=0.012,
        saturation_boost=1.12,
        hue_rot_red_rad=-0.02,
        hue_rot_green_rad=0.01,
        hue_rot_blue_rad=0.02,
        chroma_band_scale={"blue": 1.12, "magenta": 1.15, "red": 1.08},
        halation_threshold_lin=1.8,
        halation_strength=0.04,
        halation_radius_pct=0.40,
        halation_rgb_weights=(1.0, 0.25, 0.05),
        default_halation=4.0,
        bloom_radius_pct=1.6,
    ),
    "kodachrome_64": FilmStockSpec(
        stock_id="kodachrome_64",
        display_name="Kodachrome 64",
        family="slide",
        category="Classic K-14",
        tagline="Deep archival shadows, vermilion reds, quiet greens & amber warmth",
        swatches=("#cf4332", "#d9a23b", "#466e73"),
        native_wb_shift_k=130.0,
        gamma_rgb=(0.71, 0.72, 0.74),
        shoulder_onset_ev=3.2,
        tone_curve_nodes=[
            (0.0, 0.002),
            (0.12, 0.030),
            (0.25, 0.160),
            (0.50, 0.495),
            (0.75, 0.815),
            (0.90, 0.930),
            (1.0, 0.975),
        ],
        shadows_hue_deg=195.0,
        shadows_strength=0.015,
        midtones_hue_deg=48.0,
        midtones_strength=0.010,
        highlights_hue_deg=46.0,
        highlights_strength=0.014,
        saturation_boost=1.06,
        hue_rot_red_rad=0.07,
        hue_rot_green_rad=-0.04,
        hue_rot_blue_rad=-0.05,
        chroma_band_scale={"red": 1.24, "orange": 1.14, "yellow": 1.14, "green": 0.82, "aqua": 0.84, "blue": 0.94},
        halation_threshold_lin=1.75,
        halation_strength=0.05,
        halation_radius_pct=0.42,
        default_halation=5.0,
        bloom_radius_pct=1.7,
    ),
    "fujifilm_provia_100f": FilmStockSpec(
        stock_id="fujifilm_provia_100f",
        display_name="Fujifilm Provia 100F",
        family="slide",
        category="Slide E-6",
        tagline="Neutral true-to-life memory colors, brilliant highlights, crisp clarity",
        swatches=("#3b85d1", "#339c68", "#d64d5b"),
        gamma_rgb=(0.67, 0.68, 0.69),
        shoulder_onset_ev=3.5,
        tone_curve_nodes=[
            (0.0, 0.004),
            (0.12, 0.042),
            (0.25, 0.178),
            (0.50, 0.50),
            (0.75, 0.818),
            (0.90, 0.945),
            (1.0, 1.0),
        ],
        shadows_hue_deg=215.0,
        shadows_strength=0.004,
        midtones_hue_deg=0.0,
        midtones_strength=0.0,
        highlights_hue_deg=210.0,
        highlights_strength=0.003,
        saturation_boost=1.14,
        hue_rot_red_rad=0.0,
        hue_rot_green_rad=0.015,
        hue_rot_blue_rad=-0.01,
        chroma_band_scale={"green": 1.14, "blue": 1.12, "aqua": 1.10},
        halation_threshold_lin=1.8,
        halation_strength=0.04,
        halation_radius_pct=0.40,
        default_halation=4.0,
        bloom_radius_pct=1.5,
    ),
    "fujifilm_astia_100f": FilmStockSpec(
        stock_id="fujifilm_astia_100f",
        display_name="Fujifilm Astia 100F",
        family="slide",
        category="Portrait E-6",
        tagline="Soft studio slide rolloff, luminous skin tones & gentle pastel fidelity",
        swatches=("#e8b0a2", "#7ab59c", "#6c87c4"),
        gamma_rgb=(0.61, 0.62, 0.63),
        shoulder_onset_ev=3.9,
        tone_curve_nodes=[
            (0.0, 0.008),
            (0.12, 0.068),
            (0.25, 0.205),
            (0.50, 0.505),
            (0.75, 0.790),
            (0.90, 0.925),
            (1.0, 0.988),
        ],
        shadows_hue_deg=220.0,
        shadows_strength=0.005,
        midtones_hue_deg=42.0,
        midtones_strength=0.005,
        highlights_hue_deg=48.0,
        highlights_strength=0.005,
        saturation_boost=1.04,
        hue_rot_red_rad=0.01,
        hue_rot_green_rad=0.01,
        hue_rot_blue_rad=-0.01,
        chroma_band_scale={"red": 1.04, "orange": 1.02, "purple": 1.08},
        halation_threshold_lin=1.8,
        halation_strength=0.04,
        halation_radius_pct=0.40,
        default_halation=4.0,
    ),
    "fujifilm_velvia_50": FilmStockSpec(
        stock_id="fujifilm_velvia_50",
        display_name="Fujifilm Velvia 50",
        family="slide",
        category="Slide E-6",
        tagline="Deep obsidian blacks, electric landscapes, vivid indigo skies",
        swatches=("#8e3564", "#279964", "#2d4c9c"),
        gamma_rgb=(0.74, 0.75, 0.75),
        shoulder_onset_ev=3.1,
        tone_curve_nodes=[
            (0.0, 0.0),
            (0.10, 0.015),
            (0.20, 0.07),
            (0.35, 0.27),
            (0.50, 0.49),
            (0.65, 0.70),
            (0.80, 0.86),
            (0.93, 0.965),
            (1.0, 1.0),
        ],
        shadows_hue_deg=300.0,
        shadows_strength=0.020,
        midtones_hue_deg=300.0,
        midtones_strength=0.004,
        highlights_hue_deg=50.0,
        highlights_strength=0.005,
        saturation_boost=1.28,
        hue_rot_red_rad=-0.06,
        hue_rot_green_rad=0.02,
        hue_rot_blue_rad=0.04,
        chroma_band_scale={"green": 1.26, "yellow": 1.18, "magenta": 1.14, "blue": 1.06},
        halation_threshold_lin=1.8,
        halation_strength=0.04,
        halation_radius_pct=0.40,
        halation_rgb_weights=(1.0, 0.25, 0.05),
        default_halation=4.0,
        bloom_radius_pct=1.5,
    ),
    # ---- Cinema / Motion Picture (ECN-2 & Remjet-Free) ----
    "cinestill_800t": FilmStockSpec(
        stock_id="cinestill_800t",
        display_name="CineStill 800T",
        family="cinema",
        category="Cinema 800T",
        tagline="Tungsten night balance, deep cyan-teal shadows, signature halation",
        swatches=("#e05136", "#3da3a8", "#1d3d52"),
        native_wb_shift_k=-650.0,
        native_tint_shift=-4.0,
        gamma_rgb=(0.63, 0.65, 0.61),
        shoulder_onset_ev=4.8,
        tone_curve_nodes=[
            (0.0, 0.015),
            (0.10, 0.075),
            (0.25, 0.225),
            (0.50, 0.50),
            (0.75, 0.785),
            (0.90, 0.91),
            (1.0, 0.965),
        ],
        shadows_hue_deg=205.0,
        shadows_strength=0.032,
        midtones_hue_deg=200.0,
        midtones_strength=0.008,
        highlights_hue_deg=38.0,
        highlights_strength=0.022,
        saturation_boost=1.06,
        hue_rot_red_rad=0.02,
        hue_rot_green_rad=0.03,
        hue_rot_blue_rad=-0.04,
        halation_threshold_lin=1.05,
        halation_strength=0.78,
        halation_radius_pct=1.65,
        halation_rgb_weights=(1.0, 0.28, 0.05),
        default_halation=68.0,
        default_halation_thresh=48.0,
        default_halation_spread=62.0,
        bloom_radius_pct=2.8,
    ),
    "cinestill_400d": FilmStockSpec(
        stock_id="cinestill_400d",
        display_name="CineStill 400D",
        family="cinema",
        category="Cinema 400D",
        tagline="Daylight cinema range, golden skin lift, clean blues & crimson halo",
        swatches=("#e07c51", "#d9b468", "#3f799e"),
        native_wb_shift_k=45.0,
        gamma_rgb=(0.61, 0.62, 0.63),
        shoulder_onset_ev=5.2,
        tone_curve_nodes=[
            (0.0, 0.018),
            (0.10, 0.080),
            (0.25, 0.228),
            (0.50, 0.505),
            (0.75, 0.782),
            (0.90, 0.908),
            (1.0, 0.968),
        ],
        shadows_hue_deg=200.0,
        shadows_strength=0.014,
        midtones_hue_deg=46.0,
        midtones_strength=0.012,
        highlights_hue_deg=42.0,
        highlights_strength=0.014,
        saturation_boost=1.04,
        hue_rot_red_rad=0.015,
        hue_rot_green_rad=-0.02,
        hue_rot_blue_rad=-0.015,
        chroma_band_scale={"red": 1.10, "orange": 1.06, "green": 0.92},
        halation_threshold_lin=1.25,
        halation_strength=0.42,
        halation_radius_pct=1.15,
        default_halation=36.0,
        default_halation_thresh=54.0,
        default_halation_spread=54.0,
        bloom_radius_pct=2.4,
    ),
    "cinestill_50d": FilmStockSpec(
        stock_id="cinestill_50d",
        display_name="CineStill 50D",
        family="cinema",
        category="Cinema 50D",
        tagline="Ultra-clean Vision3 50D daylight clarity, creamy highs & soft halo",
        swatches=("#e8aa87", "#709e8f", "#5384b0"),
        gamma_rgb=(0.59, 0.60, 0.61),
        shoulder_onset_ev=5.6,
        tone_curve_nodes=[
            (0.0, 0.016),
            (0.10, 0.082),
            (0.25, 0.232),
            (0.50, 0.508),
            (0.75, 0.780),
            (0.90, 0.910),
            (1.0, 0.972),
        ],
        shadows_hue_deg=208.0,
        shadows_strength=0.010,
        midtones_hue_deg=44.0,
        midtones_strength=0.006,
        highlights_hue_deg=48.0,
        highlights_strength=0.008,
        saturation_boost=0.98,
        hue_rot_red_rad=0.01,
        hue_rot_green_rad=-0.01,
        hue_rot_blue_rad=-0.01,
        chroma_band_scale={"green": 0.90, "red": 1.08, "blue": 1.02},
        halation_threshold_lin=1.35,
        halation_strength=0.32,
        halation_radius_pct=0.95,
        default_halation=28.0,
        default_halation_thresh=60.0,
        default_halation_spread=50.0,
    ),
    "kodak_vision3_500t": FilmStockSpec(
        stock_id="kodak_vision3_500t",
        display_name="Kodak Vision3 500T",
        family="cinema",
        category="ECN-2 Cinema",
        tagline="Wide 14-stop cinema negative latitude, open shadows & rem-jet control",
        swatches=("#4d8aa1", "#cf8c5b", "#294659"),
        native_wb_shift_k=-580.0,
        native_tint_shift=-2.0,
        gamma_rgb=(0.52, 0.53, 0.53),
        shoulder_onset_ev=6.0,
        tone_curve_nodes=[
            (0.0, 0.032),
            (0.10, 0.105),
            (0.25, 0.250),
            (0.50, 0.505),
            (0.75, 0.755),
            (0.90, 0.890),
            (1.0, 0.950),
        ],
        shadows_hue_deg=202.0,
        shadows_strength=0.018,
        midtones_hue_deg=200.0,
        midtones_strength=0.004,
        highlights_hue_deg=42.0,
        highlights_strength=0.010,
        saturation_boost=0.94,
        hue_rot_red_rad=0.01,
        hue_rot_green_rad=0.01,
        hue_rot_blue_rad=-0.02,
        halation_threshold_lin=1.65,
        halation_strength=0.08,
        halation_radius_pct=0.48,
        default_halation=6.0,
        bloom_radius_pct=2.5,
    ),
    # ---- Creative / Experimental C-41 ----
    "lomography_cn_800": FilmStockSpec(
        stock_id="lomography_cn_800",
        display_name="Lomography CN 800",
        family="creative",
        category="Creative 800",
        tagline="Sun-drenched reds & magentas, warm vintage snap, wide latitude",
        swatches=("#e04a6d", "#e3a544", "#558c63"),
        native_wb_shift_k=40.0,
        gamma_rgb=(0.64, 0.63, 0.65),
        shoulder_onset_ev=4.5,
        tone_curve_nodes=[
            (0.0, 0.015),
            (0.10, 0.072),
            (0.25, 0.215),
            (0.50, 0.505),
            (0.75, 0.798),
            (0.90, 0.918),
            (1.0, 0.972),
        ],
        shadows_hue_deg=115.0,
        shadows_strength=0.012,
        midtones_hue_deg=35.0,
        midtones_strength=0.008,
        highlights_hue_deg=45.0,
        highlights_strength=0.010,
        saturation_boost=1.15,
        hue_rot_red_rad=-0.02,
        hue_rot_green_rad=-0.02,
        hue_rot_blue_rad=0.0,
        chroma_band_scale={"red": 1.18, "magenta": 1.16, "green": 1.10, "yellow": 1.08},
        halation_threshold_lin=1.35,
        halation_strength=0.14,
        halation_radius_pct=0.65,
        default_halation=14.0,
        bloom_radius_pct=2.3,
    ),
    "lomochrome_metropolis": FilmStockSpec(
        stock_id="lomochrome_metropolis",
        display_name="Lomo Metropolis",
        family="creative",
        category="Bleach C-41",
        tagline="Desaturated cinema noir, crushed blacks & olive-yellow urban tint",
        swatches=("#8c8c58", "#6b5447", "#2b3026"),
        gamma_rgb=(0.78, 0.80, 0.76),
        shoulder_onset_ev=3.5,
        tone_curve_nodes=[
            (0.0, 0.004),
            (0.10, 0.032),
            (0.25, 0.165),
            (0.50, 0.485),
            (0.75, 0.825),
            (0.90, 0.935),
            (1.0, 0.98),
        ],
        shadows_hue_deg=95.0,
        shadows_strength=0.030,
        midtones_hue_deg=72.0,
        midtones_strength=0.025,
        highlights_hue_deg=65.0,
        highlights_strength=0.010,
        saturation_boost=0.54,
        hue_rot_red_rad=0.04,
        hue_rot_green_rad=-0.10,
        hue_rot_blue_rad=-0.05,
        chroma_band_scale={"yellow": 1.15, "red": 0.90, "blue": 0.82},
        default_halation=10.0,
    ),
    "lomochrome_purple": FilmStockSpec(
        stock_id="lomochrome_purple",
        display_name="LomoChrome Purple",
        family="creative",
        category="False-Color",
        tagline="Spectral coupler swap: greens turn violet, blues jade, skin stays warm",
        swatches=("#9349b8", "#3ea396", "#df8d5b"),
        gamma_rgb=(0.67, 0.68, 0.66),
        shoulder_onset_ev=4.2,
        tone_curve_nodes=[
            (0.0, 0.014),
            (0.10, 0.068),
            (0.25, 0.210),
            (0.50, 0.500),
            (0.75, 0.800),
            (0.90, 0.920),
            (1.0, 0.975),
        ],
        shadows_hue_deg=290.0,
        shadows_strength=0.012,
        midtones_hue_deg=310.0,
        midtones_strength=0.006,
        highlights_hue_deg=35.0,
        highlights_strength=0.006,
        saturation_boost=1.12,
        hue_rot_red_rad=0.0,
        hue_rot_green_rad=0.0,
        hue_rot_blue_rad=0.0,
        channel_mix_matrix=(
            (0.85, 0.45, -0.15),
            (0.10, 0.15, 0.75),
            (0.05, 0.55, 0.40),
        ),
        halation_threshold_lin=1.35,
        halation_strength=0.15,
        halation_radius_pct=0.70,
        halation_rgb_weights=(1.0, 0.25, 0.15),
        default_halation=16.0,
    ),
    # ---- Black & White Silver Halide ----
    "kodak_trix_400": FilmStockSpec(
        stock_id="kodak_trix_400",
        display_name="Kodak Tri-X 400",
        family="bw",
        category="B&W Classic",
        tagline="Datasheet F-4017: bold cubic contrast, deep blacks & sparkling highs",
        swatches=("#e4e0d8", "#7e7a72", "#1c1a17"),
        is_monochrome=True,
        mono_weights=(0.27, 0.34, 0.39),
        gamma_rgb=(0.68, 0.68, 0.68),
        shoulder_onset_ev=4.0,
        tone_curve_nodes=[
            (0.0, 0.006),
            (0.12, 0.042),
            (0.28, 0.195),
            (0.50, 0.495),
            (0.75, 0.805),
            (0.90, 0.935),
            (1.0, 0.992),
        ],
        shadows_hue_deg=50.0,
        shadows_strength=0.004,
        midtones_strength=0.0,
        highlights_hue_deg=50.0,
        highlights_strength=0.004,
        saturation_boost=1.0,
        hue_rot_red_rad=0.0,
        hue_rot_green_rad=0.0,
        hue_rot_blue_rad=0.0,
        halation_strength=0.0,
        default_halation=0.0,
        bloom_radius_pct=1.8,
    ),
    "ilford_hp5_plus_400": FilmStockSpec(
        stock_id="ilford_hp5_plus_400",
        display_name="Ilford HP5 Plus 400",
        family="bw",
        category="B&W Wide DR",
        tagline="Harman ~12-stop B&W latitude, open shadows, bright skies & rich mids",
        swatches=("#d9d5ce", "#8a8680", "#2f2c28"),
        is_monochrome=True,
        mono_weights=(0.22, 0.29, 0.49),
        gamma_rgb=(0.63, 0.63, 0.63),
        shoulder_onset_ev=4.6,
        tone_curve_nodes=[
            (0.0, 0.018),
            (0.12, 0.072),
            (0.28, 0.232),
            (0.50, 0.508),
            (0.75, 0.778),
            (0.90, 0.910),
            (1.0, 0.978),
        ],
        shadows_hue_deg=55.0,
        shadows_strength=0.003,
        midtones_strength=0.0,
        highlights_hue_deg=55.0,
        highlights_strength=0.003,
        saturation_boost=1.0,
        hue_rot_red_rad=0.0,
        hue_rot_green_rad=0.0,
        hue_rot_blue_rad=0.0,
        halation_strength=0.0,
        default_halation=0.0,
        bloom_radius_pct=1.7,
    ),
    "fujifilm_acros_100": FilmStockSpec(
        stock_id="fujifilm_acros_100",
        display_name="Fujifilm Acros 100 II",
        family="bw",
        category="B&W Ortho",
        tagline="Orthopanchromatic curve: dramatic dark skies, smooth skin & crisp blacks",
        swatches=("#f0eee9", "#696763", "#121110"),
        is_monochrome=True,
        mono_weights=(0.18, 0.56, 0.26),
        gamma_rgb=(0.72, 0.72, 0.72),
        shoulder_onset_ev=3.8,
        tone_curve_nodes=[
            (0.0, 0.002),
            (0.12, 0.036),
            (0.25, 0.185),
            (0.50, 0.502),
            (0.75, 0.820),
            (0.90, 0.945),
            (1.0, 0.996),
        ],
        shadows_hue_deg=220.0,
        shadows_strength=0.003,
        midtones_strength=0.0,
        highlights_hue_deg=220.0,
        highlights_strength=0.002,
        saturation_boost=1.0,
        hue_rot_red_rad=0.0,
        hue_rot_green_rad=0.0,
        hue_rot_blue_rad=0.0,
        halation_strength=0.0,
        default_halation=0.0,
    ),
    "ilford_fp4_plus_125": FilmStockSpec(
        stock_id="ilford_fp4_plus_125",
        display_name="Ilford FP4 Plus 125",
        family="bw",
        category="B&W Studio",
        tagline="Fine-art continuous gradation, natural eye response, gentle shoulder",
        swatches=("#e0dcd5", "#8f8b83", "#262320"),
        is_monochrome=True,
        mono_weights=(0.25, 0.62, 0.13),
        gamma_rgb=(0.61, 0.61, 0.61),
        shoulder_onset_ev=4.6,
        tone_curve_nodes=[
            (0.0, 0.012),
            (0.12, 0.065),
            (0.25, 0.215),
            (0.50, 0.505),
            (0.75, 0.785),
            (0.90, 0.918),
            (1.0, 0.985),
        ],
        shadows_hue_deg=50.0,
        shadows_strength=0.002,
        midtones_strength=0.0,
        highlights_hue_deg=50.0,
        highlights_strength=0.002,
        saturation_boost=1.0,
        hue_rot_red_rad=0.0,
        hue_rot_green_rad=0.0,
        hue_rot_blue_rad=0.0,
        halation_strength=0.0,
        default_halation=0.0,
    ),
    "kodak_doublex_5222": FilmStockSpec(
        stock_id="kodak_doublex_5222",
        display_name="Kodak Double-X 5222",
        family="bw",
        category="B&W Cinema",
        tagline="Classic cinema monochrome: punchy midtone snap, deep tonal contrast",
        swatches=("#dedbd4", "#706d67", "#141311"),
        is_monochrome=True,
        mono_weights=(0.24, 0.34, 0.42),
        gamma_rgb=(0.73, 0.73, 0.73),
        shoulder_onset_ev=3.9,
        tone_curve_nodes=[
            (0.0, 0.004),
            (0.12, 0.038),
            (0.28, 0.182),
            (0.50, 0.495),
            (0.75, 0.825),
            (0.90, 0.942),
            (1.0, 0.992),
        ],
        shadows_hue_deg=210.0,
        shadows_strength=0.003,
        midtones_strength=0.0,
        highlights_hue_deg=50.0,
        highlights_strength=0.003,
        saturation_boost=1.0,
        hue_rot_red_rad=0.0,
        hue_rot_green_rad=0.0,
        hue_rot_blue_rad=0.0,
        halation_strength=0.0,
        default_halation=0.0,
    ),
}


def get_stock_spec(stock_id: str) -> FilmStockSpec:
    """Lookup a film simulation spec by ID, defaulting to Camera Neutral if unknown."""
    return STOCK_SPECS.get(stock_id, STOCK_SPECS["neutral"])


class SceneTelemetry(BaseModel):
    """Deterministic linear and perceptual measurements extracted from the RAW."""

    width: int
    height: int
    p5_luma: float
    p50_luma: float
    p95_luma: float
    p99_luma: float
    mean_luma: float
    estimated_ev_from_midgray: float
    clipped_highlight_pct: float
    crushed_shadow_pct: float
    mean_a_star: float
    mean_b_star: float
    noise_sigma: float = 0.004
    exif_summary: str = "unavailable"


class HslBandAdjust(BaseModel):
    """Per-hue band Hue / Saturation / Luminance adjustments."""

    model_config = ConfigDict(extra="ignore")

    hue: float = Field(default=0.0, ge=-30.0, le=30.0)
    sat: float = Field(default=0.0, ge=-100.0, le=100.0)
    lum: float = Field(default=0.0, ge=-100.0, le=100.0)


def _default_hsl() -> dict[str, HslBandAdjust]:
    return {band: HslBandAdjust() for band in HSL_BANDS}


class EditParams(BaseModel):
    """Complete grain-free Lightroom + Film Simulation develop settings."""

    model_config = ConfigDict(extra="ignore")

    # Core Film Simulation
    stock_id: str = "neutral"
    stock_strength: float = Field(default=1.0, ge=0.0, le=1.5)
    film_mode: Literal["film_base", "film_sim"] = "film_sim"

    # White Balance
    wb_temp_k: float = Field(default=0.0, ge=-2000.0, le=2000.0)
    wb_tint: float = Field(default=0.0, ge=-50.0, le=50.0)

    # Tone (Basic)
    exposure_ev: float = Field(default=0.0, ge=-3.0, le=3.0)
    contrast: float = Field(default=0.0, ge=-100.0, le=100.0)
    highlights: float = Field(default=0.0, ge=-100.0, le=100.0)
    shadows: float = Field(default=0.0, ge=-100.0, le=100.0)
    whites: float = Field(default=0.0, ge=-100.0, le=100.0)
    blacks: float = Field(default=0.0, ge=-100.0, le=100.0)

    # Interactive Point Tone Curves (Master RGB + per-channel R/G/B)
    curve_points: list[tuple[float, float]] = Field(default_factory=lambda: list(DEFAULT_CURVE_POINTS))
    curve_points_r: list[tuple[float, float]] = Field(default_factory=lambda: list(DEFAULT_CURVE_POINTS))
    curve_points_g: list[tuple[float, float]] = Field(default_factory=lambda: list(DEFAULT_CURVE_POINTS))
    curve_points_b: list[tuple[float, float]] = Field(default_factory=lambda: list(DEFAULT_CURVE_POINTS))

    # Presence & Detail (zero grain)
    clarity: float = Field(default=0.0, ge=-100.0, le=100.0)
    dehaze: float = Field(default=0.0, ge=-100.0, le=100.0)
    vibrance: float = Field(default=0.0, ge=-100.0, le=100.0)
    saturation: float = Field(default=0.0, ge=-100.0, le=100.0)
    sharpening: float = Field(default=25.0, ge=0.0, le=100.0)
    chroma_nr: float = Field(default=0.0, ge=0.0, le=100.0)
    luma_nr: float = Field(default=0.0, ge=0.0, le=100.0)

    # Optics & Physical Glow
    bloom: float = Field(default=0.0, ge=0.0, le=100.0)
    bloom_radius: float = Field(default=55.0, ge=15.0, le=100.0)
    halation: float = Field(default=0.0, ge=0.0, le=100.0)
    halation_threshold: float = Field(default=55.0, ge=0.0, le=100.0)
    halation_spread: float = Field(default=50.0, ge=15.0, le=100.0)
    vignette: float = Field(default=0.0, ge=-100.0, le=100.0)
    vignette_midpoint: float = Field(default=50.0, ge=15.0, le=85.0)

    # 8-Band HSL Color Mixer
    hsl: dict[str, HslBandAdjust] = Field(default_factory=_default_hsl)

    # 3-Way Color Grading
    grade_shadows_hue: float = Field(default=210.0, ge=0.0, le=360.0)
    grade_shadows_sat: float = Field(default=0.0, ge=0.0, le=100.0)
    grade_midtones_hue: float = Field(default=45.0, ge=0.0, le=360.0)
    grade_midtones_sat: float = Field(default=0.0, ge=0.0, le=100.0)
    grade_highlights_hue: float = Field(default=45.0, ge=0.0, le=360.0)
    grade_highlights_sat: float = Field(default=0.0, ge=0.0, le=100.0)
    grade_balance: float = Field(default=0.0, ge=-100.0, le=100.0)

    # Non-destructive Geometry (Crop & Straighten)
    rotate_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    rotate_90: int = Field(default=0)
    flip_h: bool = False
    crop_x: float = Field(default=0.0, ge=0.0, le=0.95)
    crop_y: float = Field(default=0.0, ge=0.0, le=0.95)
    crop_w: float = Field(default=1.0, ge=0.05, le=1.0)
    crop_h: float = Field(default=1.0, ge=0.05, le=1.0)
    crop_aspect: str = "free"

    @classmethod
    def sanitize(cls, raw: dict) -> "EditParams":
        """Parse and defensively clamp all numeric develop fields, ignoring legacy grain/AI keys."""
        def _finite_float(value: object, default: float) -> float:
            try:
                num = float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return default
            return num if math.isfinite(num) else default

        data = {k: v for k, v in raw.items() if v is not None}
        if data.get("stock_id") not in STOCK_SPECS:
            data["stock_id"] = "neutral"

        curve_fields = ("curve_points", "curve_points_r", "curve_points_g", "curve_points_b")
        for name, field in cls.model_fields.items():
            if name not in data or name in ("hsl", *curve_fields, "rotate_90", "flip_h", "stock_id", "crop_aspect", "film_mode"):
                continue
            lo = next((m.ge for m in field.metadata if hasattr(m, "ge")), None)
            hi = next((m.le for m in field.metadata if hasattr(m, "le")), None)
            if lo is None and hi is None:
                continue
            default_val = float(field.default) if isinstance(field.default, (int, float)) else 0.0
            try:
                val = float(data[name])
            except (TypeError, ValueError):
                data[name] = default_val
                continue
            if not math.isfinite(val):
                data[name] = default_val
                continue
            if "_hue" in name:
                val = val % 360.0
            if lo is not None:
                val = max(float(lo), val)
            if hi is not None:
                val = min(float(hi), val)
            data[name] = val

        # Normalize rotate_90
        r90 = int(_finite_float(data.get("rotate_90", 0), 0.0)) % 360
        data["rotate_90"] = (round(r90 / 90) * 90) % 360

        # Clamp crop rectangle cleanly within [0..1]
        cx = max(0.0, min(0.95, _finite_float(data.get("crop_x", 0.0), 0.0)))
        cy = max(0.0, min(0.95, _finite_float(data.get("crop_y", 0.0), 0.0)))
        cw = max(0.05, min(1.0 - cx, _finite_float(data.get("crop_w", 1.0), 1.0)))
        ch = max(0.05, min(1.0 - cy, _finite_float(data.get("crop_h", 1.0), 1.0)))
        data["crop_x"], data["crop_y"], data["crop_w"], data["crop_h"] = cx, cy, cw, ch

        # Normalize master and per-channel tone curves sorted & monotonically bounded
        for ckey in curve_fields:
            raw_pts = data.get(ckey) or DEFAULT_CURVE_POINTS
            pts: list[tuple[float, float]] = []
            for pt in raw_pts:
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    px = max(0.0, min(1.0, _finite_float(pt[0], 0.0)))
                    py = max(0.0, min(1.0, _finite_float(pt[1], 0.0)))
                    pts.append((px, py))
            if len(pts) < 2:
                pts = list(DEFAULT_CURVE_POINTS)
            else:
                pts.sort(key=lambda t: t[0])
                pts[0] = (0.0, pts[0][1])
                pts[-1] = (1.0, pts[-1][1])
                deduped: list[tuple[float, float]] = [pts[0]]
                for px, py in pts[1:]:
                    if px > deduped[-1][0] + 0.015:
                        deduped.append((px, py))
                if deduped[-1][0] < 1.0:
                    if len(deduped) >= 2 and 1.0 - deduped[-1][0] < 0.02:
                        deduped[-1] = (1.0, pts[-1][1])
                    else:
                        deduped.append((1.0, pts[-1][1]))
                pts = deduped
            data[ckey] = pts

        # Ensure all 8 HSL bands exist and are clamped
        raw_hsl = data.get("hsl") if isinstance(data.get("hsl"), dict) else {}
        hsl_clean: dict[str, HslBandAdjust] = {}
        for band in HSL_BANDS:
            bdata = raw_hsl.get(band)
            if isinstance(bdata, HslBandAdjust):
                bdata = bdata.model_dump()
            if isinstance(bdata, dict):
                hsl_clean[band] = HslBandAdjust(
                    hue=max(-30.0, min(30.0, _finite_float(bdata.get("hue", 0.0), 0.0))),
                    sat=max(-100.0, min(100.0, _finite_float(bdata.get("sat", 0.0), 0.0))),
                    lum=max(-100.0, min(100.0, _finite_float(bdata.get("lum", 0.0), 0.0))),
                )
            else:
                hsl_clean[band] = HslBandAdjust()
        data["hsl"] = hsl_clean
        data["film_mode"] = "film_base" if data.get("film_mode") == "film_base" else "film_sim"

        return cls.model_validate(data)


class PhotoState(BaseModel):
    """Persisted per-photo develop state and export metadata."""

    model_config = ConfigDict(extra="ignore")

    edits: EditParams = Field(default_factory=EditParams)
    last_render_ms: float | None = None
    exported_file: str | None = None
    marked_for_export: bool = False


_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_THEME_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _normalize_hex(value: object, field_name: str = "color") -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a hex color string")
    raw = value.strip()
    if not _HEX_COLOR_RE.fullmatch(raw):
        raise ValueError(f"{field_name} must be a valid hex color, got {value!r}")
    body = raw[1:].lower()
    if len(body) in (3, 4):
        body = "".join(ch * 2 for ch in body)
    return f"#{body}"


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    body = hex_color.lstrip("#")
    return int(body[0:2], 16), int(body[2:4], 16), int(body[4:6], 16)


def _mix_hex(hex_a: str, hex_b: str, t: float) -> str:
    r1, g1, b1 = _hex_to_rgb(hex_a)
    r2, g2, b2 = _hex_to_rgb(hex_b)
    r = max(0, min(255, round(r1 + (r2 - r1) * t)))
    g = max(0, min(255, round(g1 + (g2 - g1) * t)))
    b = max(0, min(255, round(b1 + (b2 - b1) * t)))
    return f"#{r:02x}{g:02x}{b:02x}"


def _relative_luminance(hex_color: str) -> float:
    def _lin(ch: int) -> float:
        s = ch / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = _hex_to_rgb(hex_color)
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


class ThemeColors(BaseModel):
    """CSS color token palette for a BromideLab UI theme."""

    model_config = ConfigDict(extra="ignore")

    bg: str
    bg_bar: str = ""
    bg_panel: str = ""
    bg_card: str = ""
    bg_input: str = ""
    bg_hover: str = ""
    bg_stage: str = ""
    border: str = ""
    border_strong: str = ""
    text: str
    muted: str = ""
    accent: str
    accent_hover: str = ""
    accent_contrast: str = ""
    teal: str = ""
    sage: str = ""
    sage_contrast: str = ""
    crimson: str = ""
    scroll_track: str = ""
    scroll_thumb: str = ""

    @model_validator(mode="before")
    @classmethod
    def _fill_missing_tokens(cls, raw: object) -> object:
        if not isinstance(raw, dict):
            return raw

        data = dict(raw)
        for key in list(cls.model_fields):
            val = data.get(key)
            if isinstance(val, str) and not val.strip():
                data.pop(key)

        if "bg" not in data or "text" not in data or "accent" not in data:
            return data

        bg = _normalize_hex(data["bg"], "bg")
        text = _normalize_hex(data["text"], "text")
        accent = _normalize_hex(data["accent"], "accent")
        is_light = _relative_luminance(bg) > 0.4

        bg_panel = _normalize_hex(data["bg_panel"], "bg_panel") if "bg_panel" in data else _mix_hex(bg, text, 0.03)
        bg_bar = _normalize_hex(data["bg_bar"], "bg_bar") if "bg_bar" in data else bg_panel
        bg_card = _normalize_hex(data["bg_card"], "bg_card") if "bg_card" in data else _mix_hex(bg_panel, text, 0.06)
        bg_input = _normalize_hex(data["bg_input"], "bg_input") if "bg_input" in data else bg
        bg_hover = _normalize_hex(data["bg_hover"], "bg_hover") if "bg_hover" in data else _mix_hex(bg_card, text, 0.09)
        bg_stage = (
            _normalize_hex(data["bg_stage"], "bg_stage")
            if "bg_stage" in data
            else _mix_hex(bg, "#000000" if not is_light else "#d8d8d8", 0.25 if not is_light else 0.08)
        )
        border = _normalize_hex(data["border"], "border") if "border" in data else _mix_hex(bg, text, 0.14)
        border_strong = (
            _normalize_hex(data["border_strong"], "border_strong")
            if "border_strong" in data
            else _mix_hex(bg, text, 0.28)
        )
        muted = _normalize_hex(data["muted"], "muted") if "muted" in data else _mix_hex(text, bg, 0.34)
        accent_hover = (
            _normalize_hex(data["accent_hover"], "accent_hover")
            if "accent_hover" in data
            else _mix_hex(accent, "#ffffff" if not is_light else "#000000", 0.16)
        )
        accent_contrast = (
            _normalize_hex(data["accent_contrast"], "accent_contrast")
            if "accent_contrast" in data
            else ("#111110" if _relative_luminance(accent) > 0.32 else "#ffffff")
        )
        sage = _normalize_hex(data["sage"], "sage") if "sage" in data else ("#337d21" if is_light else "#89bf7f")
        sage_contrast = (
            _normalize_hex(data["sage_contrast"], "sage_contrast")
            if "sage_contrast" in data
            else ("#111110" if _relative_luminance(sage) > 0.32 else "#ffffff")
        )

        defaults = {
            "bg": bg,
            "bg_bar": bg_bar,
            "bg_panel": bg_panel,
            "bg_card": bg_card,
            "bg_input": bg_input,
            "bg_hover": bg_hover,
            "bg_stage": bg_stage,
            "border": border,
            "border_strong": border_strong,
            "text": text,
            "muted": muted,
            "accent": accent,
            "accent_hover": accent_hover,
            "accent_contrast": accent_contrast,
            "teal": "#137a7f" if is_light else "#67baba",
            "sage": sage,
            "sage_contrast": sage_contrast,
            "crimson": "#c80f37" if is_light else "#eb7478",
            "scroll_track": bg_panel,
            "scroll_thumb": border_strong,
        }
        for key, fallback in defaults.items():
            data.setdefault(key, fallback)
        return data

    @field_validator("*", mode="before")
    @classmethod
    def _validate_hex_fields(cls, value: object, info) -> str:
        return _normalize_hex(value, info.field_name or "color")


class ThemeSpec(BaseModel):
    """Metadata and color palette for a BromideLab UI theme."""

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    description: str = ""
    color_scheme: Literal["dark", "light"] = "dark"
    colors: ThemeColors

    @model_validator(mode="before")
    @classmethod
    def _infer_color_scheme(cls, raw: object) -> object:
        if not isinstance(raw, dict):
            return raw
        data = dict(raw)
        if data.get("color_scheme") is None and isinstance(data.get("colors"), dict):
            bg_raw = data["colors"].get("bg")
            if isinstance(bg_raw, str) and _HEX_COLOR_RE.fullmatch(bg_raw.strip()):
                bg_hex = _normalize_hex(bg_raw, "bg")
                data["color_scheme"] = "light" if _relative_luminance(bg_hex) > 0.4 else "dark"
        elif isinstance(data.get("color_scheme"), str):
            data["color_scheme"] = data["color_scheme"].strip().lower()
        return data

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _THEME_ID_RE.fullmatch(cleaned):
            raise ValueError(f"Invalid theme id: {value!r}")
        return cleaned

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Theme name must be non-empty")
        return cleaned


def _coerce_bool(value: object, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(value):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    return default


def _clamp_int(value: object, default: int, lo: int, hi: int) -> int:
    if isinstance(value, bool) or value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(lo, min(hi, int(round(num))))


class AppSettings(BaseModel):
    """Persisted BromideLab workbench theme, layout, and translucency settings."""

    model_config = ConfigDict(extra="ignore")

    theme: str = "obsidian"
    filmstrip_pos: Literal["bottom", "left", "right", "hidden"] = "bottom"
    rail_pos: Literal["right", "left"] = "right"
    editor_mode: Literal["complete", "simple"] = "complete"
    transparent_mode: bool = False
    bg_opacity: int = Field(default=84, ge=25, le=100)
    blur_enabled: bool = True
    blur_radius: int = Field(default=16, ge=0, le=40)
    blur_type: Literal[
        "under-window",
        "hud",
        "sidebar",
        "popover",
        "fullscreen-ui",
        "header",
        "menu",
        "acrylic",
        "mica",
        "tabbed",
    ] = "under-window"
    enabled_stocks: list[str] | None = None
    preview_quality: Literal["low", "medium", "high"] = "medium"

    @classmethod
    def sanitize(cls, raw: dict, valid_themes: Iterable[str] | None = None) -> "AppSettings":
        """Normalize theme IDs, enums, booleans, and clamped numeric settings without raising."""
        valid_set = (
            {str(t).strip() for t in valid_themes if str(t).strip()}
            if valid_themes is not None
            else None
        )
        lower_theme_map = {t.lower(): t for t in valid_set} if valid_set is not None else {}
        default_theme = (
            "obsidian"
            if valid_set is None or "obsidian" in valid_set or not valid_set
            else next(iter(valid_set))
        )

        if not isinstance(raw, dict):
            return cls(theme=default_theme)

        cleaned: dict[str, object] = {}
        for name, field in cls.model_fields.items():
            default = default_theme if name == "theme" else field.default
            if name not in raw:
                cleaned[name] = default
                continue

            val = raw[name]
            choices = get_args(field.annotation)
            if name == "theme":
                if isinstance(val, str):
                    candidate = val.strip()
                    lowered = candidate.lower()
                    if valid_set is not None:
                        if candidate in valid_set:
                            cleaned[name] = candidate
                        elif lowered in lower_theme_map:
                            cleaned[name] = lower_theme_map[lowered]
                        else:
                            cleaned[name] = default
                    elif candidate and _THEME_ID_RE.fullmatch(lowered):
                        cleaned[name] = lowered
                    else:
                        cleaned[name] = default
                else:
                    cleaned[name] = default
            elif name == "enabled_stocks":
                if val is None:
                    cleaned[name] = None
                elif isinstance(val, list):
                    deduped: list[str] = []
                    for item in val:
                        if isinstance(item, str) and item in STOCK_SPECS and item not in deduped:
                            deduped.append(item)
                    cleaned[name] = deduped if deduped else None
                else:
                    cleaned[name] = default
            elif choices:
                cleaned[name] = (
                    val.strip().lower()
                    if isinstance(val, str) and val.strip().lower() in choices
                    else default
                )
            elif field.annotation is bool:
                cleaned[name] = _coerce_bool(val, bool(default))
            elif field.annotation is int:
                lo = int(next((m.ge for m in field.metadata if hasattr(m, "ge")), default))
                hi = int(next((m.le for m in field.metadata if hasattr(m, "le")), default))
                cleaned[name] = _clamp_int(val, int(default), lo, hi)
            else:
                cleaned[name] = val

        return cls.model_validate(cleaned)
