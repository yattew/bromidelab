"""Re-export shim for stock registry, develop models, and UI theme models."""

from __future__ import annotations

from bromidelab import stock_registry as _stock_registry
from bromidelab.edit_models import (
    DEFAULT_CURVE_POINTS,
    DEFAULT_GRAIN_CURVE_POINTS,
    HSL_BANDS,
    EditParams,
    HslBandAdjust,
    PhotoState,
    SceneTelemetry,
)
from bromidelab.stock_registry import (
    SCANNER_ORDER,
    SCANNER_SPECS,
    STOCK_ORDER,
    STOCK_SPECS,
    CurveDomain,
    FilmBaseProfile,
    FilmStockSpec,
    ScannerSpec,
    get_curve_domain,
    get_film_base_profile,
    get_preset_version,
    get_scanner_spec,
    get_stock_spec,
    get_stocks_content_hash,
    get_stocks_dir,
    register_reload_hook,
    reload_stock_specs,
    resolve_scanner_id,
)
from bromidelab.theme_models import AppSettings, ThemeColors, ThemeSpec

# Rebound during reload_stock_specs(); served dynamically via __getattr__.
_DYNAMIC_REGISTRY_ATTRS = frozenset(
    {
        "CURVE_DOMAIN",
        "FILM_BASE_PROFILE",
        "PRESET_VERSION",
        "STOCKS_CONTENT_HASH",
        "STOCKS_DIR",
        "STOCKS_IS_OVERRIDE",
    }
)

__all__ = [
    "CurveDomain",
    "FilmBaseProfile",
    "ScannerSpec",
    "FilmStockSpec",
    "STOCK_SPECS",
    "STOCK_ORDER",
    "SCANNER_SPECS",
    "SCANNER_ORDER",
    "CURVE_DOMAIN",
    "FILM_BASE_PROFILE",
    "PRESET_VERSION",
    "STOCKS_CONTENT_HASH",
    "STOCKS_DIR",
    "STOCKS_IS_OVERRIDE",
    "register_reload_hook",
    "reload_stock_specs",
    "get_curve_domain",
    "get_film_base_profile",
    "get_stocks_content_hash",
    "get_preset_version",
    "get_stocks_dir",
    "get_stock_spec",
    "get_scanner_spec",
    "resolve_scanner_id",
    "HSL_BANDS",
    "DEFAULT_CURVE_POINTS",
    "DEFAULT_GRAIN_CURVE_POINTS",
    "SceneTelemetry",
    "HslBandAdjust",
    "EditParams",
    "PhotoState",
    "ThemeColors",
    "ThemeSpec",
    "AppSettings",
]


def __getattr__(name: str):
    if name in _DYNAMIC_REGISTRY_ATTRS:
        return getattr(_stock_registry, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _DYNAMIC_REGISTRY_ATTRS)
