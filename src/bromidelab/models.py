"""Data models for grain-free photochemical film simulations, Lightroom develop params, and state."""

from collections.abc import Callable, Iterable
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

logger = logging.getLogger(__name__)

_DEFAULT_STOCKS_DIR = Path(__file__).resolve().parent / "data" / "film_stocks"
_DEFAULT_EMULSIONS_DIR = Path(__file__).resolve().parent / "data" / "emulsions"
_DEFAULT_SCANNERS_DIR = Path(__file__).resolve().parent / "data" / "scanners"

_CANONICAL_EMULSION_ORDER: tuple[str, ...] = (
    "neutral",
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
_CANONICAL_SCANNER_ORDER: tuple[str, ...] = (
    "neutral",
    "flat",
    "matte",
    "gloss",
    "lustre",
    "warm_matte",
    "cinema",
)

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


class CurveDomain(BaseModel):
    """Domain mapping normalized film tone-curve x in [0..1] to linear scene light."""

    model_config = ConfigDict(frozen=True)

    domain_mode: Literal["srgb_oetf", "ev_midgray_pw", "ev_linear"] = "srgb_oetf"
    fb_knee_srgb: float = 0.78
    min_ev: float = -4.5
    max_ev: float = 2.474
    shoulder_headroom_min_ev: float = 0.5
    midgray_lin: float = 0.18


class FilmBaseProfile(BaseModel):
    """Shared film-base adaptation constants matching photochemical kernels and WGSL."""

    model_config = ConfigDict(frozen=True)

    weight_floor: float = 0.35
    weight_span: float = 0.65
    wb_damp_strong: float = 0.28
    wb_damp_mild: float = 0.15
    wb_strong_threshold_k: float = 200.0
    tint_damp: float = 0.35
    shadow_lift_pts: float = 32.0
    shadow_upper_delta: float = 0.14
    white_pull_pts: float = 14.0
    shoulder_target_ev: float = 5.8
    shoulder_blend: float = 0.55
    gamma_rel_damp: float = 0.32
    toe_lift_gain: float = 0.58
    toe_lift_power: float = 1.8
    mid_lift_gain: float = 0.032
    mid_lift_power: float = 2.6
    clarity_boost_pts: float = 14.0
    clarity_shadow_edge0: float = 0.06
    clarity_shadow_edge1: float = 0.22
    sharp_gain_mult: float = 0.48
    sharp_gain_add: float = 0.22
    sharp_noise_mult_add: float = 0.42
    sharp_thr_add: float = 0.0018
    sharp_acuity_add: float = 0.16
    hue_rot_damp: float = 0.22
    desat_band_recover: float = 0.48
    vib_gain: float = 0.25
    vib_chroma_decay: float = 0.115
    vib_skin_damp: float = 0.76
    sat_micro_gain: float = 0.03
    chroma_knee: float = 0.22
    chroma_knee_damp: float = 0.35
    tint_damp_shadows: float = 0.65
    tint_damp_midtones: float = 0.50
    tint_damp_highlights: float = 0.45


class ScannerSpec(BaseModel):
    """Generic scanner or optical print paper profile loaded from JSON."""

    schema_version: int = 2
    scanner_id: str
    display_name: str
    tagline: str = ""
    mode: Literal["direct", "film_base", "optical_print", "direct_scan", "optical_paper", "optical_print_film"] = "direct"
    compatible_processes: list[str] = Field(default_factory=list)
    default_paper_blend: float = 0.0
    gamma_mult: float = 1.0
    shadow_floor_add: float = 0.0
    toe_depth: float = 0.0
    shoulder_soft: float = 0.0
    shadow_tint_ab: tuple[float, float] = (0.0, 0.0)
    highlight_tint_ab: tuple[float, float] = (0.0, 0.0)
    tone_shift_for_non_neg: dict[str, float] = Field(
        default_factory=lambda: {"contrast": 1.0, "black_lift": 0.0, "warmth_b": 0.0}
    )


class FilmStockSpec(BaseModel):
    """Calibrated grain-free photochemical parameters loaded from JSON preset files."""

    schema_version: int = 1
    stock_id: str = "neutral"
    display_name: str = "Camera Neutral"
    family: str = "c41"  # base | c41 | slide | cinema | creative | bw
    category: str = "Warm C-41"
    tagline: str = "Faithful neutral rendering"
    swatches: tuple[str, str, str] = ("#e6a83a", "#4e8a6b", "#2d646b")
    is_monochrome: bool = False
    mono_weights: tuple[float, float, float] = (0.2627, 0.6780, 0.0593)

    # Phase 4 physics emulsion metadata (optional for legacy JSON presets)
    engine: Literal["legacy", "physics"] = "legacy"
    process: str | None = None
    default_scanner: str | None = None
    remjet: bool = False
    tungsten_balanced: bool = False
    calibrated: bool = False
    physics_params: dict[str, float] | None = None
    bw_config: dict[str, Any] | None = None
    film_base: dict[str, Any] | None = None

    native_wb_shift_k: float = 0.0
    native_tint_shift: float = 0.0
    gamma_rgb: tuple[float, float, float] = (0.64, 0.66, 0.68)
    shoulder_onset_ev: float = 3.6
    tone_curve_nodes: list[tuple[float, float]] = Field(
        default_factory=lambda: [
            (0.0, 0.02),
            (0.10, 0.07),
            (0.25, 0.215),
            (0.50, 0.505),
            (0.75, 0.795),
            (0.88, 0.905),
            (1.0, 0.96),
        ]
    )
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
    default_halation: float = 12.0
    default_halation_thresh: float = 55.0
    default_halation_spread: float = 50.0
    film_base_overrides: dict[str, float] = Field(default_factory=dict)

    @field_validator("tone_curve_nodes")
    @classmethod
    def _validate_tone_curve_nodes(cls, nodes: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(nodes) < 2:
            raise ValueError("tone_curve_nodes must contain at least 2 points")
        prev_x = -1.0
        for idx, (x, y) in enumerate(nodes):
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"tone_curve_nodes[{idx}] contains non-finite value: {(x, y)!r}")
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"tone_curve_nodes[{idx}] out of [0.0, 1.0]: {(x, y)!r}")
            if x <= prev_x:
                raise ValueError(f"tone_curve_nodes must be strictly ascending in x (at index {idx}: {x} <= {prev_x})")
            prev_x = x
        return nodes

    @field_validator("channel_mix_matrix")
    @classmethod
    def _validate_channel_mix_matrix(
        cls,
        matrix: tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
        ] | None,
    ):
        if matrix is None:
            return None
        for r_idx, row in enumerate(matrix):
            for c_idx, val in enumerate(row):
                if not math.isfinite(val):
                    raise ValueError(f"channel_mix_matrix[{r_idx}][{c_idx}] is not finite: {val!r}")
            row_sum = sum(row)
            if abs(row_sum - 1.0) > 0.02:
                logger.warning(
                    "channel_mix_matrix row %d sum %.6f deviates > 0.02 from 1.0",
                    r_idx,
                    row_sum,
                )
        return matrix

    @field_validator("film_base_overrides")
    @classmethod
    def _validate_film_base_overrides(cls, overrides: dict[str, float]) -> dict[str, float]:
        valid_fields = FilmBaseProfile.model_fields
        for key, val in overrides.items():
            if key not in valid_fields:
                raise ValueError(f"Unknown film_base_overrides field: {key!r}")
            if not math.isfinite(val):
                raise ValueError(f"film_base_overrides[{key!r}] must be finite, got {val!r}")
        return overrides


STOCK_SPECS: dict[str, FilmStockSpec] = {}
STOCK_ORDER: list[str] = []
SCANNER_SPECS: dict[str, ScannerSpec] = {}
SCANNER_ORDER: list[str] = []
CURVE_DOMAIN: CurveDomain = CurveDomain()
FILM_BASE_PROFILE: FilmBaseProfile = FilmBaseProfile()
PRESET_VERSION: str = "5.6.0"
STOCKS_CONTENT_HASH: str = ""
STOCKS_DIR: Path = _DEFAULT_STOCKS_DIR
STOCKS_IS_OVERRIDE: bool = False

_RELOAD_LOCK = threading.RLock()
_RELOAD_HOOKS: list[Callable[[], None]] = []


def _resolve_stocks_dir(stocks_dir: Path | None = None) -> tuple[Path, bool]:
    if stocks_dir is not None:
        resolved = Path(stocks_dir).expanduser().resolve()
        return resolved, resolved != _DEFAULT_STOCKS_DIR.resolve()
    env_dir = os.environ.get("BROMIDELAB_STOCKS_DIR", "").strip()
    if env_dir:
        resolved = Path(env_dir).expanduser().resolve()
        return resolved, resolved != _DEFAULT_STOCKS_DIR.resolve()
    return _DEFAULT_STOCKS_DIR.resolve(), False


def _load_json_file(path: Path) -> tuple[dict, bytes]:
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Failed to read film stock JSON {path}: {exc}") from exc
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data, raw_bytes


def register_reload_hook(fn: Callable[[], None]) -> None:
    """Register a callback invoked after reload_stock_specs() completes."""
    with _RELOAD_LOCK:
        if fn not in _RELOAD_HOOKS:
            _RELOAD_HOOKS.append(fn)


def _emulsion_json_to_spec(data: dict[str, Any], stem: str) -> FilmStockSpec:
    """Convert a brand-free data/emulsions/*.json object into a FilmStockSpec."""
    eid = str(data.get("emulsion_id", stem))
    if eid != stem:
        raise ValueError(f"Emulsion emulsion_id mismatch: {eid!r} != stem={stem!r}")
    hal = data.get("halation") or {}
    payload: dict[str, Any] = {
        "schema_version": int(data.get("schema_version", 2)),
        "stock_id": eid,
        "display_name": str(data.get("display_name", eid)),
        "family": str(data.get("family", "c41")),
        "category": str(data.get("category", "Film")),
        "tagline": str(data.get("tagline", "")),
        "swatches": tuple(data.get("swatches", ("#999999", "#666666", "#333333"))),
        "is_monochrome": bool(data.get("is_monochrome", False)),
        "shadows_strength": 0.0 if bool(data.get("is_monochrome", False)) else 0.015,
        "midtones_strength": 0.0 if bool(data.get("is_monochrome", False)) else 0.015,
        "highlights_strength": 0.0 if bool(data.get("is_monochrome", False)) else 0.025,
        "engine": "physics",
        "process": data.get("process"),
        "default_scanner": data.get("default_scanner"),
        "remjet": bool(data.get("remjet", False)),
        "tungsten_balanced": bool(data.get("tungsten_balanced", False)),
        "calibrated": bool(data.get("calibrated", False)),
        "physics_params": data.get("physics_params"),
        "bw_config": data.get("bw_config"),
        "film_base": data.get("film_base"),
        "default_halation": float(hal.get("amount", 0.0)),
        "default_halation_thresh": float(hal.get("threshold", 55.0)),
        "default_halation_spread": float(hal.get("spread", 50.0)),
    }
    return FilmStockSpec.model_validate(payload)


def reload_stock_specs(stocks_dir: Path | None = None) -> str:
    """Load _defaults.json, stock/emulsion JSONs, and scanner JSONs into module state."""
    global CURVE_DOMAIN, FILM_BASE_PROFILE, PRESET_VERSION
    global STOCKS_CONTENT_HASH, STOCKS_DIR, STOCKS_IS_OVERRIDE

    target_dir, is_override = _resolve_stocks_dir(stocks_dir)
    if not target_dir.is_dir():
        raise ValueError(f"Film stocks directory does not exist: {target_dir}")

    defaults_path = target_dir / "_defaults.json"
    if not defaults_path.is_file():
        raise ValueError(f"Missing _defaults.json in film stocks directory: {target_dir}")

    defaults_data, _ = _load_json_file(defaults_path)
    try:
        new_curve_domain = CurveDomain.model_validate(defaults_data.get("curve_domain", {}))
        new_film_base = FilmBaseProfile.model_validate(defaults_data.get("film_base_profile", {}))
    except ValidationError as exc:
        raise ValueError(f"Invalid _defaults.json schema in {defaults_path}: {exc}") from exc

    preset_version_raw = defaults_data.get("preset_version", "5.6.0")
    new_preset_version = str(preset_version_raw).strip() or "5.6.0"

    stock_order_raw = defaults_data.get("stock_order", [])
    if not isinstance(stock_order_raw, list) or not all(isinstance(s, str) for s in stock_order_raw):
        raise ValueError(f"Invalid stock_order in {defaults_path}: expected list of strings")

    use_emulsions = (
        not is_override
        and _DEFAULT_EMULSIONS_DIR.is_dir()
        and _DEFAULT_SCANNERS_DIR.is_dir()
    )

    hasher = hashlib.sha256()
    loaded_specs: dict[str, FilmStockSpec] = {}
    loaded_scanners: dict[str, ScannerSpec] = {}

    if use_emulsions:
        # Include _defaults.json and neutral.json from film_stocks/
        for json_path in (defaults_path, target_dir / "neutral.json"):
            if not json_path.is_file():
                continue
            raw_bytes = json_path.read_bytes()
            hasher.update(json_path.name.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(raw_bytes)
            hasher.update(b"\0")
            if json_path.name == "neutral.json":
                data = json.loads(raw_bytes.decode("utf-8"))
                loaded_specs["neutral"] = FilmStockSpec.model_validate(data)

        # Load brand-free physics emulsions
        for json_path in sorted(_DEFAULT_EMULSIONS_DIR.glob("*.json"), key=lambda p: p.name):
            raw_bytes = json_path.read_bytes()
            hasher.update(b"emulsion:")
            hasher.update(json_path.name.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(raw_bytes)
            hasher.update(b"\0")
            if json_path.name.startswith("_"):
                continue
            data = json.loads(raw_bytes.decode("utf-8"))
            spec = _emulsion_json_to_spec(data, json_path.stem)
            loaded_specs[spec.stock_id] = spec

        # Load brand-free scanners
        for json_path in sorted(_DEFAULT_SCANNERS_DIR.glob("*.json"), key=lambda p: p.name):
            raw_bytes = json_path.read_bytes()
            hasher.update(b"scanner:")
            hasher.update(json_path.name.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(raw_bytes)
            hasher.update(b"\0")
            if json_path.name.startswith("_"):
                continue
            data = json.loads(raw_bytes.decode("utf-8"))
            sc = ScannerSpec.model_validate(data)
            if sc.scanner_id != json_path.stem:
                raise ValueError(f"Scanner scanner_id mismatch in {json_path.name}: {sc.scanner_id!r}")
            loaded_scanners[sc.scanner_id] = sc
        order_seed: list[str] = list(_CANONICAL_EMULSION_ORDER)
    else:
        json_files = sorted(target_dir.glob("*.json"), key=lambda p: p.name)
        for json_path in json_files:
            raw_bytes = json_path.read_bytes()
            hasher.update(json_path.name.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(raw_bytes)
            hasher.update(b"\0")

            if json_path.name.startswith("_"):
                continue

            try:
                data = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON in {json_path}: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"Expected JSON object in {json_path}, got {type(data).__name__}")

            try:
                spec = FilmStockSpec.model_validate(data)
            except ValidationError as exc:
                raise ValueError(f"Invalid film stock schema in {json_path}: {exc}") from exc

            if spec.stock_id != json_path.stem:
                raise ValueError(
                    f"Film stock_id mismatch in {json_path.name}: "
                    f"stock_id={spec.stock_id!r} != stem={json_path.stem!r}"
                )
            loaded_specs[spec.stock_id] = spec
        order_seed = list(stock_order_raw)

    if "neutral" not in loaded_specs:
        raise ValueError(f"Required 'neutral' film stock missing from {target_dir}")

    new_order: list[str] = []
    seen: set[str] = set()
    for sid in order_seed:
        if sid in loaded_specs and sid not in seen:
            new_order.append(sid)
            seen.add(sid)
    for sid in sorted(loaded_specs):
        if sid not in seen:
            new_order.append(sid)
            seen.add(sid)

    new_scanner_order: list[str] = []
    seen_sc: set[str] = set()
    for sc_id in _CANONICAL_SCANNER_ORDER:
        if sc_id in loaded_scanners and sc_id not in seen_sc:
            new_scanner_order.append(sc_id)
            seen_sc.add(sc_id)
    for sc_id in sorted(loaded_scanners):
        if sc_id not in seen_sc:
            new_scanner_order.append(sc_id)
            seen_sc.add(sc_id)

    ordered_specs = {sid: loaded_specs[sid] for sid in new_order}
    ordered_scanners = {sc_id: loaded_scanners[sc_id] for sc_id in new_scanner_order}
    content_hash = hasher.hexdigest()[:12]

    with _RELOAD_LOCK:
        STOCK_SPECS.update(ordered_specs)
        for k in list(STOCK_SPECS):
            if k not in ordered_specs:
                del STOCK_SPECS[k]
        STOCK_ORDER[:] = new_order
        SCANNER_SPECS.update(ordered_scanners)
        for k in list(SCANNER_SPECS):
            if k not in ordered_scanners:
                del SCANNER_SPECS[k]
        SCANNER_ORDER[:] = new_scanner_order
        CURVE_DOMAIN = new_curve_domain
        FILM_BASE_PROFILE = new_film_base
        PRESET_VERSION = new_preset_version
        STOCKS_CONTENT_HASH = content_hash
        STOCKS_DIR = target_dir
        STOCKS_IS_OVERRIDE = is_override
        hooks = list(_RELOAD_HOOKS)

    for hook in hooks:
        hook()

    return content_hash


def get_curve_domain() -> CurveDomain:
    """Return the active CurveDomain loaded from _defaults.json."""
    return CURVE_DOMAIN


def get_film_base_profile(spec: FilmStockSpec | None = None) -> FilmBaseProfile:
    """Return active FilmBaseProfile, optionally merged with spec.film_base_overrides."""
    if spec is None or not spec.film_base_overrides:
        return FILM_BASE_PROFILE
    try:
        return FILM_BASE_PROFILE.model_copy(update=spec.film_base_overrides)
    except ValidationError as exc:
        raise ValueError(f"Invalid film_base_overrides for {spec.stock_id!r}: {exc}") from exc


def get_stocks_content_hash() -> str:
    """Return the 12-char lowercase hex SHA-256 hash of active film stock JSON files."""
    return STOCKS_CONTENT_HASH


def get_preset_version() -> str:
    """Return the active preset_version from _defaults.json."""
    return PRESET_VERSION


def get_stocks_dir() -> Path:
    """Return the active film stocks directory."""
    return STOCKS_DIR


def get_stock_spec(stock_id: str) -> FilmStockSpec:
    """Lookup a film simulation spec by ID, defaulting to Camera Neutral if unknown."""
    return STOCK_SPECS.get(stock_id, STOCK_SPECS["neutral"])


def get_scanner_spec(scanner_id: str | None) -> ScannerSpec | None:
    """Lookup a scanner spec by ID, or None if unavailable."""
    if not scanner_id:
        return None
    return SCANNER_SPECS.get(scanner_id)


def resolve_scanner_id(spec: FilmStockSpec, scanner_id: str | None = None) -> str | None:
    """Resolve effective scanner_id for a stock, falling back to default_scanner (or 'neutral')."""
    proc = spec.process or ("neutral" if spec.engine != "physics" else "c41_negative")
    if scanner_id and scanner_id in SCANNER_SPECS:
        sc = SCANNER_SPECS[scanner_id]
        if not sc.compatible_processes or proc in sc.compatible_processes:
            return scanner_id
    default_id = spec.default_scanner
    if default_id and default_id in SCANNER_SPECS:
        return default_id
    if "neutral" in SCANNER_SPECS:
        return "neutral"
    return None


reload_stock_specs()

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
    scanner_id: str | None = None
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
        if "scanner_id" in data and data["scanner_id"] not in SCANNER_SPECS:
            data.pop("scanner_id", None)

        curve_fields = ("curve_points", "curve_points_r", "curve_points_g", "curve_points_b")
        for name, field in cls.model_fields.items():
            if name not in data or name in ("hsl", *curve_fields, "rotate_90", "flip_h", "stock_id", "scanner_id", "crop_aspect", "film_mode"):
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
