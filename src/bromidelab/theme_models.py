"""UI theme palette models and persisted application settings."""

from __future__ import annotations

from collections.abc import Iterable
import re
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bromidelab.edit_models import _clamp_int, _coerce_bool
from bromidelab.stock_registry import STOCK_SPECS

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


class AppSettings(BaseModel):
    """Persisted BromideLab workbench theme, layout, and export settings."""

    model_config = ConfigDict(extra="ignore")

    theme: str = "obsidian"
    filmstrip_pos: Literal["bottom", "left", "right", "hidden"] = "bottom"
    rail_pos: Literal["right", "left"] = "right"
    enabled_stocks: list[str] | None = None
    preview_quality: Literal["low", "medium", "high"] = "medium"
    cache_cap_gb: int = Field(default=10, ge=1, le=200)
    export_include_metadata: bool = True
    export_meta_camera: bool = True
    export_meta_exposure: bool = True
    export_meta_location: bool = True
    export_meta_software: bool = True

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
