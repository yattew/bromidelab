"""Film emulsion, stock, and scanner registry loaded from JSON presets."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import threading
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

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
    "flat",
    "matte",
    "gloss",
    "lustre",
    "cinema",
)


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
    mode: Literal[
        "direct",
        "film_base",
        "optical_print",
        "direct_scan",
        "optical_paper",
        "optical_print_film",
    ] = "direct"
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
                raise ValueError(
                    f"tone_curve_nodes must be strictly ascending in x (at index {idx}: {x} <= {prev_x})"
                )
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
        # Mutate registries in place so existing dict/list references stay live.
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
    """Resolve effective scanner_id for a stock, falling back to default_scanner (or 'flat')."""
    proc = spec.process or ("neutral" if spec.engine != "physics" else "c41_negative")
    if scanner_id and scanner_id in SCANNER_SPECS:
        sc = SCANNER_SPECS[scanner_id]
        if not sc.compatible_processes or proc in sc.compatible_processes:
            return scanner_id
    default_id = spec.default_scanner
    if default_id and default_id in SCANNER_SPECS:
        return default_id
    if "flat" in SCANNER_SPECS:
        return "flat"
    return next(iter(SCANNER_SPECS), None)


reload_stock_specs()
