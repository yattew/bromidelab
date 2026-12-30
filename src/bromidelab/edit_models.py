"""Per-photo develop parameter, telemetry, and persisted state models."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from bromidelab.stock_registry import SCANNER_SPECS, STOCK_SPECS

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

DEFAULT_GRAIN_CURVE_POINTS: list[tuple[float, float]] = [
    (0.0, 0.50),
    (0.50, 0.50),
    (1.0, 0.50),
]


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
    as_shot_kelvin: int | None = None
    capture_timestamp: str = ""
    location_label: str = ""


class HslBandAdjust(BaseModel):
    """Per-hue band Hue / Saturation / Luminance adjustments."""

    model_config = ConfigDict(extra="ignore")

    hue: float = Field(default=0.0, ge=-30.0, le=30.0)
    sat: float = Field(default=0.0, ge=-100.0, le=100.0)
    lum: float = Field(default=0.0, ge=-100.0, le=100.0)


def _default_hsl() -> dict[str, HslBandAdjust]:
    return {band: HslBandAdjust() for band in HSL_BANDS}


class EditParams(BaseModel):
    """Complete Lightroom + Film Simulation develop settings."""

    model_config = ConfigDict(extra="ignore")

    # Core Film Simulation
    stock_id: str = "neutral"
    scanner_id: str | None = None
    stock_strength: float = Field(default=1.0, ge=0.0, le=1.5)
    film_mode: Literal["film_base", "film_sim"] = "film_sim"

    # White Balance
    wb_temp_k: float = Field(default=0.0, ge=-5000.0, le=5000.0)
    wb_tint: float = Field(default=0.0, ge=-50.0, le=50.0)

    # Tone (Basic)
    exposure_ev: float = Field(default=0.0, ge=-5.0, le=5.0)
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
    sharpening: float = Field(default=0.0, ge=0.0, le=100.0)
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
    grade_shadows_lum: float = Field(default=0.0, ge=-100.0, le=100.0)
    grade_midtones_hue: float = Field(default=45.0, ge=0.0, le=360.0)
    grade_midtones_sat: float = Field(default=0.0, ge=0.0, le=100.0)
    grade_midtones_lum: float = Field(default=0.0, ge=-100.0, le=100.0)
    grade_highlights_hue: float = Field(default=45.0, ge=0.0, le=360.0)
    grade_highlights_sat: float = Field(default=0.0, ge=0.0, le=100.0)
    grade_highlights_lum: float = Field(default=0.0, ge=-100.0, le=100.0)
    grade_balance: float = Field(default=0.0, ge=-100.0, le=100.0)
    grade_blending: float = Field(default=50.0, ge=0.0, le=100.0)

    # Post-crop Matte / Border Frame & Metadata Stamp (applied outside tile shaders)
    border_width_pct: float = Field(default=0.0, ge=0.0, le=35.0)
    border_top_pct: float = Field(default=0.0, ge=0.0, le=35.0)
    border_right_pct: float = Field(default=0.0, ge=0.0, le=35.0)
    border_bottom_pct: float = Field(default=0.0, ge=0.0, le=35.0)
    border_left_pct: float = Field(default=0.0, ge=0.0, le=35.0)
    border_linked: bool = True
    border_color: str = "#ffffff"
    border_stamp_enabled: bool = False
    border_stamp_timestamp: bool = True
    border_stamp_date_format: Literal[
        "d_month_yyyy",
        "month_d_yyyy",
        "d_mon_yyyy",
        "yyyy_mm_dd",
        "dd_mm_yyyy",
        "mm_dd_yyyy",
    ] = "d_month_yyyy"
    border_stamp_location: bool = False
    border_stamp_camera: bool = False
    border_stamp_emulsion: bool = False
    border_stamp_filename: bool = False
    border_stamp_custom: str = ""
    border_stamp_position: Literal[
        "bottom_left",
        "bottom_center",
        "bottom_right",
        "top_left",
        "top_center",
        "top_right",
    ] = "bottom_center"
    border_stamp_size: float = Field(default=100.0, ge=40.0, le=220.0)
    border_stamp_color: str = ""
    border_stamp_font: Literal["mono", "sans", "serif", "typewriter"] = "mono"
    border_stamp_style: Literal["regular", "bold", "italic", "bold_italic"] = "regular"
    border_stamp_tracking: float = Field(default=2.0, ge=-5.0, le=30.0)

    # Dedicated Coordinate-Seeded Film Grain Engine (decoupled from emulsions; default off)
    grain_density: float = Field(default=0.0, ge=0.0, le=100.0)
    grain_size: float = Field(default=35.0, ge=0.0, le=100.0)
    grain_roughness: float = Field(default=50.0, ge=0.0, le=100.0)
    grain_curve: list[tuple[float, float]] = Field(default_factory=lambda: list(DEFAULT_GRAIN_CURVE_POINTS))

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
        """Parse and defensively clamp all numeric develop fields."""
        if not isinstance(raw, dict):
            return cls()

        def _finite_float(value: object, default: float) -> float:
            if isinstance(value, bool):
                return default
            try:
                num = float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return default
            return num if math.isfinite(num) else default

        data = {k: v for k, v in raw.items() if v is not None}
        stock_id = data.get("stock_id")
        if not isinstance(stock_id, str) or stock_id not in STOCK_SPECS:
            data["stock_id"] = "neutral"
        if "scanner_id" in data:
            scanner_id = data["scanner_id"]
            if not isinstance(scanner_id, str) or scanner_id not in SCANNER_SPECS:
                data.pop("scanner_id", None)
        if not isinstance(data.get("crop_aspect"), str):
            data["crop_aspect"] = "free"
        raw_bc = data.get("border_color")
        if isinstance(raw_bc, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", raw_bc.strip()):
            data["border_color"] = raw_bc.strip().lower()
        else:
            data["border_color"] = "#ffffff"
        raw_sc = data.get("border_stamp_color")
        if isinstance(raw_sc, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", raw_sc.strip()):
            data["border_stamp_color"] = raw_sc.strip().lower()
        else:
            data["border_stamp_color"] = ""
        raw_custom = data.get("border_stamp_custom")
        data["border_stamp_custom"] = str(raw_custom).strip()[:120] if isinstance(raw_custom, str) else ""
        valid_stamp_pos = {
            "bottom_left",
            "bottom_center",
            "bottom_right",
            "top_left",
            "top_center",
            "top_right",
        }
        raw_pos = data.get("border_stamp_position")
        data["border_stamp_position"] = (
            raw_pos if isinstance(raw_pos, str) and raw_pos in valid_stamp_pos else "bottom_center"
        )
        valid_fonts = {"mono", "sans", "serif", "typewriter"}
        raw_font = data.get("border_stamp_font")
        data["border_stamp_font"] = raw_font if isinstance(raw_font, str) and raw_font in valid_fonts else "mono"
        valid_date_formats = {
            "d_month_yyyy",
            "month_d_yyyy",
            "d_mon_yyyy",
            "yyyy_mm_dd",
            "dd_mm_yyyy",
            "mm_dd_yyyy",
        }
        raw_dfmt = data.get("border_stamp_date_format")
        data["border_stamp_date_format"] = (
            raw_dfmt if isinstance(raw_dfmt, str) and raw_dfmt in valid_date_formats else "d_month_yyyy"
        )
        valid_styles = {"regular", "bold", "italic", "bold_italic"}
        raw_style = data.get("border_stamp_style")
        data["border_stamp_style"] = (
            raw_style if isinstance(raw_style, str) and raw_style in valid_styles else "regular"
        )
        data["border_linked"] = _coerce_bool(data.get("border_linked", True), True)
        data["border_stamp_enabled"] = _coerce_bool(data.get("border_stamp_enabled", False), False)
        data["border_stamp_timestamp"] = _coerce_bool(data.get("border_stamp_timestamp", True), True)
        data["border_stamp_location"] = _coerce_bool(data.get("border_stamp_location", False), False)
        data["border_stamp_camera"] = _coerce_bool(data.get("border_stamp_camera", False), False)
        data["border_stamp_emulsion"] = _coerce_bool(data.get("border_stamp_emulsion", False), False)
        data["border_stamp_filename"] = _coerce_bool(data.get("border_stamp_filename", False), False)
        # Legacy migration: promote uniform border_width_pct when per-side fields were absent.
        _side_keys = ("border_top_pct", "border_right_pct", "border_bottom_pct", "border_left_pct")
        if not any(k in data for k in _side_keys):
            legacy_bw = max(0.0, min(35.0, _finite_float(data.get("border_width_pct", 0.0), 0.0)))
            if legacy_bw > 1e-4:
                for sk in _side_keys:
                    data[sk] = legacy_bw
        data["flip_h"] = _coerce_bool(data.get("flip_h", False), False)

        curve_fields = ("curve_points", "curve_points_r", "curve_points_g", "curve_points_b", "grain_curve")
        skip_numeric = {
            "hsl",
            *curve_fields,
            "rotate_90",
            "flip_h",
            "stock_id",
            "scanner_id",
            "crop_aspect",
            "film_mode",
            "border_color",
            "border_stamp_color",
            "border_stamp_custom",
            "border_stamp_position",
            "border_stamp_font",
            "border_stamp_date_format",
            "border_stamp_style",
            "border_linked",
            "border_stamp_enabled",
            "border_stamp_timestamp",
            "border_stamp_location",
            "border_stamp_camera",
            "border_stamp_emulsion",
            "border_stamp_filename",
        }
        for name, field in cls.model_fields.items():
            if name not in data or name in skip_numeric:
                continue
            lo = next((m.ge for m in field.metadata if hasattr(m, "ge")), None)
            hi = next((m.le for m in field.metadata if hasattr(m, "le")), None)
            if lo is None and hi is None:
                continue
            default_val = float(field.default) if isinstance(field.default, (int, float)) else 0.0
            if isinstance(data[name], bool):
                data[name] = default_val
                continue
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
            fallback_pts = DEFAULT_GRAIN_CURVE_POINTS if ckey == "grain_curve" else DEFAULT_CURVE_POINTS
            raw_pts = data.get(ckey)
            if not isinstance(raw_pts, (list, tuple)):
                raw_pts = fallback_pts
            pts: list[tuple[float, float]] = []
            for pt in raw_pts:
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    px = max(0.0, min(1.0, _finite_float(pt[0], 0.0)))
                    py = max(0.0, min(1.0, _finite_float(pt[1], 0.0)))
                    pts.append((px, py))
            if len(pts) < 2:
                pts = list(fallback_pts)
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


class ExportRecord(BaseModel):
    """Tracks a completed export artifact and the photo_rev it was rendered from."""

    model_config = ConfigDict(extra="ignore")

    path: str
    format: str = "jpeg"
    color_space: str = "srgb"
    exported_at: str = ""
    photo_rev: int = Field(default=0, ge=0)


class PhotoState(BaseModel):
    """Persisted per-photo develop state, cull status, and export metadata."""

    model_config = ConfigDict(extra="ignore")

    edits: EditParams = Field(default_factory=EditParams)
    last_render_ms: float | None = None
    exported_file: str | None = None
    marked_for_export: bool = False
    cull_status: Literal["unflagged", "picked", "rejected"] = "unflagged"
    exports: list[ExportRecord] = Field(default_factory=list)
