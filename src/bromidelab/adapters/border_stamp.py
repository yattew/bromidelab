"""Export border padding, stamp metadata extraction, and tracked text rendering."""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bromidelab.adapters.exif_codec import (
    _EXIF_DATETIME_TAG,
    _EXIF_GPS_IFD_TAG,
    _EXIF_IFD_TAG,
)

_STAMP_META_LOCK = threading.Lock()
_STAMP_META_CACHE: OrderedDict[tuple[str, int, int, int], dict[str, str]] = OrderedDict()
_STAMP_META_CACHE_MAX = 512


def _dms_to_deg(val: Any, ref: Any) -> float | None:
    try:
        if isinstance(val, (tuple, list)) and len(val) == 3:
            d, m, s = float(val[0]), float(val[1]), float(val[2])
            deg = d + m / 60.0 + s / 3600.0
            r_str = str(ref or "").strip().upper()
            if r_str in ("S", "W"):
                deg = -abs(deg)
            return deg
    except Exception:
        return None
    return None


_MONTH_NAMES = (
    "",
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)
_MONTH_SHORT = (
    "",
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


def format_stamp_date(raw: Any, date_format: str = "d_month_yyyy") -> str:
    """Format a capture date/timestamp string as date-only (no time)."""
    s = str(raw or "").strip().split("\x00", 1)[0].strip()
    if not s:
        return ""
    m = re.match(r"^(\d{4})[-:](\d{2})[-:](\d{2})", s)
    if not m:
        return re.sub(r"\s+\d{1,2}:\d{2}(?::\d{2})?.*$", "", s)[:24].strip()
    year, month_s, day_s = m.group(1), m.group(2), m.group(3)
    month_i = int(month_s)
    day_i = int(day_s)
    if not (1 <= month_i <= 12 and 1 <= day_i <= 31):
        return f"{year}-{month_s}-{day_s}"
    if date_format == "month_d_yyyy":
        return f"{_MONTH_NAMES[month_i]} {day_i}, {year}"
    if date_format == "d_mon_yyyy":
        return f"{day_i} {_MONTH_SHORT[month_i]} {year}"
    if date_format == "yyyy_mm_dd":
        return f"{year}-{month_s}-{day_s}"
    if date_format == "dd_mm_yyyy":
        return f"{day_s}/{month_s}/{year}"
    if date_format == "mm_dd_yyyy":
        return f"{month_s}/{day_s}/{year}"
    return f"{day_i} {_MONTH_NAMES[month_i]} {year}"


def _format_exif_datetime(raw: Any) -> str:
    s = str(raw or "").strip().split("\x00", 1)[0].strip()
    if len(s) >= 10 and s[4:5] == ":" and s[7:8] == ":":
        return f"{s[0:4]}-{s[5:7]}-{s[8:10]}"
    return format_stamp_date(s, "yyyy_mm_dd")


def extract_stamp_fields(
    exif_bytes: bytes | None,
    source_path: str | Path | None = None,
) -> dict[str, str]:
    """Extract formatted capture timestamp and GPS location string for border stamps."""
    cache_key: tuple[str, int, int, int] | None = None
    exif_len = len(exif_bytes) if exif_bytes else 0
    if source_path:
        try:
            p = Path(source_path)
            st = os.stat(p)
            cache_key = (str(p.resolve()), st.st_size, st.st_mtime_ns, exif_len)
        except OSError:
            cache_key = None
    if cache_key is not None:
        with _STAMP_META_LOCK:
            hit = _STAMP_META_CACHE.get(cache_key)
            if hit is not None:
                _STAMP_META_CACHE.move_to_end(cache_key)
                return dict(hit)

    timestamp = ""
    location = ""
    if exif_bytes:
        try:
            parsed = Image.Exif()
            parsed.load(exif_bytes)
            exif_ifd = parsed.get_ifd(_EXIF_IFD_TAG) or {}
            raw_dt = exif_ifd.get(0x9003) or exif_ifd.get(0x9004) or parsed.get(_EXIF_DATETIME_TAG)
            if raw_dt:
                timestamp = _format_exif_datetime(raw_dt)
            gps = parsed.get_ifd(_EXIF_GPS_IFD_TAG) or {}
            lat = _dms_to_deg(gps.get(2), gps.get(1))
            lon = _dms_to_deg(gps.get(4), gps.get(3))
            if lat is not None and lon is not None:
                lat_c = "N" if lat >= 0 else "S"
                lon_c = "E" if lon >= 0 else "W"
                location = f"{abs(lat):.4f}° {lat_c}, {abs(lon):.4f}° {lon_c}"
        except Exception:
            pass

    if (not timestamp or not location) and source_path and sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                [
                    "mdls",
                    "-name", "kMDItemContentCreationDate",
                    "-name", "kMDItemLatitude",
                    "-name", "kMDItemLongitude",
                    "--",
                    str(source_path),
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=1.2,
            )
            vals: dict[str, str] = {}
            for line in out.splitlines():
                if "=" not in line:
                    continue
                k, v = (x.strip() for x in line.split("=", 1))
                if v != "(null)":
                    vals[k] = v.strip('"')
            if not timestamp and (cd := vals.get("kMDItemContentCreationDate")):
                timestamp = cd[:10]
            if not location and vals.get("kMDItemLatitude") and vals.get("kMDItemLongitude"):
                lat_f = float(vals["kMDItemLatitude"])
                lon_f = float(vals["kMDItemLongitude"])
                lat_c = "N" if lat_f >= 0 else "S"
                lon_c = "E" if lon_f >= 0 else "W"
                location = f"{abs(lat_f):.4f}° {lat_c}, {abs(lon_f):.4f}° {lon_c}"
        except Exception:
            pass

    result = {"timestamp": timestamp, "location": location}
    if cache_key is not None:
        with _STAMP_META_LOCK:
            _STAMP_META_CACHE[cache_key] = dict(result)
            while len(_STAMP_META_CACHE) > _STAMP_META_CACHE_MAX:
                _STAMP_META_CACHE.popitem(last=False)
    return result


def build_border_stamp_text(
    edits: Any,
    *,
    exif_bytes: bytes | None = None,
    exif_summary: str = "",
    source_path: str | Path | None = None,
    stock_label: str = "",
    scanner_label: str = "",
) -> str:
    """Assemble the border imprint text requested by EditParams border_stamp_* flags."""
    if not bool(getattr(edits, "border_stamp_enabled", False)):
        return ""
    parts: list[str] = []
    meta = None
    if bool(getattr(edits, "border_stamp_timestamp", False)) or bool(getattr(edits, "border_stamp_location", False)):
        meta = extract_stamp_fields(exif_bytes, source_path)
    if bool(getattr(edits, "border_stamp_timestamp", False)) and meta and meta.get("timestamp"):
        date_fmt = str(getattr(edits, "border_stamp_date_format", "d_month_yyyy") or "d_month_yyyy")
        formatted_date = format_stamp_date(meta["timestamp"], date_fmt)
        if formatted_date:
            parts.append(formatted_date)
    if bool(getattr(edits, "border_stamp_location", False)) and meta and meta.get("location"):
        parts.append(meta["location"])
    if bool(getattr(edits, "border_stamp_camera", False)) and exif_summary and exif_summary != "unavailable":
        parts.append(exif_summary.replace(", ", " · "))
    if bool(getattr(edits, "border_stamp_emulsion", False)):
        look = " · ".join(x for x in (stock_label, scanner_label) if x)
        if look:
            parts.append(look)
    if bool(getattr(edits, "border_stamp_filename", False)) and source_path:
        parts.append(Path(source_path).name)
    custom = str(getattr(edits, "border_stamp_custom", "") or "").strip()
    if custom:
        parts.append(custom)
    return "   |   ".join(parts)


def _parse_hex_rgb(color_hex: str | None, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    hx = (color_hex or "").strip().lstrip("#")
    if len(hx) == 6:
        try:
            return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
        except ValueError:
            pass
    return fallback


_STAMP_FONT_CANDIDATES: dict[str, dict[str, list[tuple[str, int]]]] = {
    "mono": {
        "regular": [
            ("/System/Library/Fonts/Menlo.ttc", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
            ("C:/Windows/Fonts/consola.ttf", 0),
        ],
        "bold": [
            ("/System/Library/Fonts/Menlo.ttc", 1),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
            ("C:/Windows/Fonts/consolab.ttf", 0),
        ],
        "italic": [
            ("/System/Library/Fonts/Menlo.ttc", 2),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf", 0),
            ("C:/Windows/Fonts/consolai.ttf", 0),
        ],
        "bold_italic": [
            ("/System/Library/Fonts/Menlo.ttc", 3),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-BoldOblique.ttf", 0),
            ("C:/Windows/Fonts/consolaz.ttf", 0),
        ],
    },
    "sans": {
        "regular": [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("/System/Library/Fonts/Helvetica.ttc", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
            ("C:/Windows/Fonts/arial.ttf", 0),
        ],
        "bold": [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
            ("C:/Windows/Fonts/arialbd.ttf", 0),
        ],
        "italic": [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 2),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf", 0),
            ("C:/Windows/Fonts/ariali.ttf", 0),
        ],
        "bold_italic": [
            ("/System/Library/Fonts/HelveticaNeue.ttc", 3),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf", 0),
            ("C:/Windows/Fonts/arialbi.ttf", 0),
        ],
    },
    "serif": {
        "regular": [
            ("/System/Library/Fonts/Times.ttc", 0),
            ("/System/Library/Fonts/Supplemental/Georgia.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 0),
            ("C:/Windows/Fonts/georgia.ttf", 0),
        ],
        "bold": [
            ("/System/Library/Fonts/Times.ttc", 1),
            ("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 0),
            ("C:/Windows/Fonts/georgiab.ttf", 0),
        ],
        "italic": [
            ("/System/Library/Fonts/Times.ttc", 2),
            ("/System/Library/Fonts/Supplemental/Georgia Italic.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf", 0),
            ("C:/Windows/Fonts/georgiai.ttf", 0),
        ],
        "bold_italic": [
            ("/System/Library/Fonts/Times.ttc", 3),
            ("/System/Library/Fonts/Supplemental/Georgia Bold Italic.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-BoldItalic.ttf", 0),
            ("C:/Windows/Fonts/georgiaz.ttf", 0),
        ],
    },
    "typewriter": {
        "regular": [
            ("/System/Library/Fonts/Supplemental/Courier New.ttf", 0),
            ("/System/Library/Fonts/Courier.ttc", 0),
            ("/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf", 0),
            ("C:/Windows/Fonts/cour.ttf", 0),
        ],
        "bold": [
            ("/System/Library/Fonts/Supplemental/Courier New Bold.ttf", 0),
            ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 0),
            ("C:/Windows/Fonts/courbd.ttf", 0),
        ],
        "italic": [
            ("/System/Library/Fonts/Supplemental/Courier New Italic.ttf", 0),
            ("/usr/share/fonts/truetype/liberation/LiberationMono-Italic.ttf", 0),
            ("C:/Windows/Fonts/couri.ttf", 0),
        ],
        "bold_italic": [
            ("/System/Library/Fonts/Supplemental/Courier New Bold Italic.ttf", 0),
            ("/usr/share/fonts/truetype/liberation/LiberationMono-BoldItalic.ttf", 0),
            ("C:/Windows/Fonts/courbi.ttf", 0),
        ],
    },
}


def _load_stamp_font(
    px: int,
    family: str = "mono",
    style: str = "regular",
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fam = _STAMP_FONT_CANDIDATES.get(family, _STAMP_FONT_CANDIDATES["mono"])
    styled = fam.get(style, fam["regular"])
    fallback_chain = [*styled, *fam["regular"], *_STAMP_FONT_CANDIDATES["mono"]["regular"]]
    for fp, idx in fallback_chain:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size=px, index=idx)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=px)
    except Exception:
        return ImageFont.load_default()


def _measure_tracked_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    tracking_px: float,
) -> tuple[int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    th = bbox[3] - bbox[1]
    if abs(tracking_px) < 0.05 or len(text) <= 1:
        return (bbox[2] - bbox[0], th, bbox[1])
    total = sum(draw.textlength(ch, font=font) for ch in text) + tracking_px * (len(text) - 1)
    return (int(round(max(0.0, total))), th, bbox[1])


def _draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int],
    tracking_px: float,
) -> None:
    if abs(tracking_px) < 0.05 or len(text) <= 1:
        draw.text(pos, text, font=font, fill=fill)
        return
    x = float(pos[0])
    y = float(pos[1])
    for ch in text:
        draw.text((x, y), ch, font=font, fill=fill)
        x += draw.textlength(ch, font=font) + tracking_px


def resolve_border_sides_pct(edits: Any) -> tuple[float, float, float, float]:
    """Return (top, right, bottom, left) border percentages, supporting legacy uniform width."""
    top = float(getattr(edits, "border_top_pct", 0.0) or 0.0)
    right = float(getattr(edits, "border_right_pct", 0.0) or 0.0)
    bottom = float(getattr(edits, "border_bottom_pct", 0.0) or 0.0)
    left = float(getattr(edits, "border_left_pct", 0.0) or 0.0)
    if top <= 1e-4 and right <= 1e-4 and bottom <= 1e-4 and left <= 1e-4:
        legacy = float(getattr(edits, "border_width_pct", 0.0) or 0.0)
        if legacy > 1e-4:
            return (legacy, legacy, legacy, legacy)
    return (top, right, bottom, left)


def apply_border_u8(
    rgb_u8: np.ndarray,
    width_pct: float = 0.0,
    color_hex: str = "#ffffff",
    *,
    sides_pct: tuple[float, float, float, float] | None = None,
    stamp_text: str = "",
    stamp_position: str = "bottom_center",
    stamp_size_pct: float = 100.0,
    stamp_color_hex: str = "",
    stamp_font: str = "mono",
    stamp_style: str = "regular",
    stamp_tracking_pct: float = 2.0,
) -> np.ndarray:
    """Pad image per-side by percentages of shorter edge and optionally stamp text."""
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    short_edge = max(1, min(h, w))
    if sides_pct is not None:
        t_p, r_p, b_p, l_p = (max(0.0, min(35.0, float(v or 0.0))) for v in sides_pct)
    else:
        u = max(0.0, min(35.0, float(width_pct or 0.0)))
        t_p = r_p = b_p = l_p = u
    pt = int(round(short_edge * (t_p / 100.0))) if t_p > 1e-4 else 0
    pr = int(round(short_edge * (r_p / 100.0))) if r_p > 1e-4 else 0
    pb = int(round(short_edge * (b_p / 100.0))) if b_p > 1e-4 else 0
    pl = int(round(short_edge * (l_p / 100.0))) if l_p > 1e-4 else 0
    text = (stamp_text or "").strip()
    if pt == 0 and pr == 0 and pb == 0 and pl == 0 and not text:
        return rgb_u8

    bg_rgb = _parse_hex_rgb(color_hex, (255, 255, 255))
    out = np.empty((h + pt + pb, w + pl + pr, 3), dtype=np.uint8)
    out[:, :] = bg_rgb
    out[pt : pt + h, pl : pl + w] = rgb_u8

    if not text:
        return out

    # Auto-contrast ink against border color when user left stamp color empty.
    bg_luma = 0.2126 * bg_rgb[0] + 0.7152 * bg_rgb[1] + 0.0722 * bg_rgb[2]
    auto_ink = (31, 31, 31) if bg_luma > 140.0 else (240, 240, 240)
    ink = _parse_hex_rgb(stamp_color_hex, auto_ink) if stamp_color_hex else auto_ink
    out_h, out_w = int(out.shape[0]), int(out.shape[1])
    pos = stamp_position if stamp_position in ("bottom_left", "bottom_center", "bottom_right", "top_left", "top_center", "top_right") else "bottom_center"
    is_top = pos.startswith("top")
    band_h = pt if is_top else pb
    scale = max(0.4, min(2.2, float(stamp_size_pct or 100.0) / 100.0))
    if band_h >= 16:
        font_px = max(10, int(round(min(band_h * 0.42, short_edge * 0.032) * scale)))
    else:
        font_px = max(12, int(round(short_edge * 0.022 * scale)))

    pil_img = Image.fromarray(out, mode="RGB")
    draw = ImageDraw.Draw(pil_img)
    font = _load_stamp_font(font_px, stamp_font, stamp_style)
    tracking_px = float(font_px) * (max(-5.0, min(30.0, float(stamp_tracking_pct or 0.0))) / 100.0)
    tw, th, top_off = _measure_tracked_text(draw, text, font, tracking_px)
    if pos.endswith("left"):
        tx = pl if pl >= 8 else int(round(short_edge * 0.02))
        if tx + tw > out_w - 4:
            tx = max(4, out_w - tw - 4)
    elif pos.endswith("right"):
        rx = out_w - (pr if pr >= 8 else int(round(short_edge * 0.02)))
        tx = max(4, rx - tw)
    else:
        tx = max(4, (out_w - tw) // 2)

    if band_h >= th + 4:
        ty = (band_h - th) // 2 - top_off if is_top else (out_h - band_h) + (band_h - th) // 2 - top_off
    elif is_top:
        ty = max(4, int(round(short_edge * 0.018)) - top_off)
    else:
        ty = max(4, out_h - int(round(short_edge * 0.018)) - th - top_off)
    if band_h < th + 4 and not stamp_color_hex:
        # Overlaid directly on photo edge: subtle drop shadow for legibility.
        _draw_tracked_text(draw, (tx + 1, ty + 1), text, font, (0, 0, 0), tracking_px)
        _draw_tracked_text(draw, (tx, ty), text, font, (245, 245, 245), tracking_px)
    else:
        _draw_tracked_text(draw, (tx, ty), text, font, ink, tracking_px)
    return np.asarray(pil_img, dtype=np.uint8)
