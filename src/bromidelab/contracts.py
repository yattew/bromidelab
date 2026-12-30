"""Shared, dependency-free v5 contracts for Orchestrator, Workers, IPC, and Caches.

STRICT INVARIANT: This module MUST NOT import numpy, cv2, PIL, rawpy, pyoidn,
scipy, colour, or bromidelab.pipeline so the Orchestrator remains pixel-blind.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Literal
import unicodedata

from pydantic import BaseModel, ConfigDict, Field

from bromidelab.hardware import get_hardware_profile
from bromidelab.models import (
    DEFAULT_CURVE_POINTS,
    HSL_BANDS,
    STOCK_SPECS,
    AppSettings,
    CurveDomain,
    EditParams,
    FilmBaseProfile,
    FilmStockSpec,
    HslBandAdjust,
    PhotoState,
    SceneTelemetry,
    ThemeColors,
    ThemeSpec,
    get_curve_domain,
    get_film_base_profile,
    get_preset_version,
    get_stocks_content_hash,
    reload_stock_specs,
)

__all__ = [
    "DEFAULT_CURVE_POINTS",
    "HSL_BANDS",
    "STOCK_SPECS",
    "AppSettings",
    "CurveDomain",
    "EditParams",
    "ExportMetadataOptions",
    "FilmBaseProfile",
    "FilmStockSpec",
    "HslBandAdjust",
    "PhotoState",
    "SceneTelemetry",
    "ThemeColors",
    "ThemeSpec",
    "get_curve_domain",
    "get_film_base_profile",
    "get_preset_version",
    "get_stocks_content_hash",
    "reload_stock_specs",
    "STAGE_PIPELINE_VERSION",
    "PREVIEW_QUALITY_EDGES",
    "RAW_EXTENSIONS",
    "ALLOWED_IMAGE_EXTENSIONS",
    "LaneName",
    "JobKind",
    "ComputeDeviceMode",
    "SourceFingerprint",
    "ComputeProfile",
    "RoiSpec",
    "TileSpec",
    "JobSpec",
    "JobResult",
    "EditMutation",
    "ExportStartRequest",
    "SseEvent",
    "normalize_rel_path",
    "make_photo_id",
    "make_project_id",
    "make_source_fp",
    "quantize_float",
    "canonicalize_edits",
    "canonicalize_tile_edits",
    "neutral_edits_preserving_geometry",
    "canonicalize_geometry",
    "canonicalize_roi",
    "canonicalize_tile",
    "build_cache_key",
    "make_uds_dir",
    "make_socket_path",
    "recommend_nr_for_sigma",
    "oriented_dimensions",
    "inscribed_rect_dims",
    "crop_pixel_dims",
    "compute_quality_scale",
]

# Bump whenever any atomic pipeline stage changes output semantics.
STAGE_PIPELINE_VERSION = "v5.7.3"

PREVIEW_QUALITY_EDGES: dict[str, int] = {
    "low": 960,
    "medium": 1280,
    "high": 1920,
}

RAW_EXTENSIONS: frozenset[str] = frozenset(
    {".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".orf", ".rw2"}
)
ALLOWED_IMAGE_EXTENSIONS: frozenset[str] = RAW_EXTENSIONS | frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif"}
)

LaneName = Literal["interactive", "prep", "thumb", "export"]
JobKind = Literal[
    "decode_info",
    "preview",
    "preview_uncropped",
    "original_preview",
    "roi",
    "tile",
    "warm_base",
    "thumb",
    "switching_preview",
    "export",
]
ComputeDeviceMode = Literal["auto", "metal", "cpu"]


def normalize_rel_path(rel_path: str) -> str:
    """Normalize macOS NFD/NFC unicode and path separators for stable opaque IDs."""
    return unicodedata.normalize("NFC", rel_path.replace("\\", "/")).lstrip("/")


def make_photo_id(project_id: str, rel_path: str) -> str:
    """Opaque, stable, NFC-normalized photo identifier (no filesystem path leaked)."""
    norm = normalize_rel_path(rel_path)
    digest = hashlib.sha1(f"{project_id}:{norm}".encode("utf-8")).hexdigest()[:16]
    return f"p_{digest}"


def make_project_id(folder_path: str | Path) -> str:
    """Opaque, stable project identifier derived from NFC-normalized resolved folder path."""
    resolved = unicodedata.normalize("NFC", str(Path(folder_path).expanduser().resolve()))
    digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]
    return f"proj_{digest}"


class SourceFingerprint(BaseModel):
    """Fast content identity without hashing 80MB RAWs on startup."""

    model_config = ConfigDict(frozen=True)

    size_bytes: int
    mtime_ns: int

    def token(self) -> str:
        return f"{self.size_bytes}:{self.mtime_ns}"


def make_source_fp(path: str | Path) -> SourceFingerprint:
    st = os.stat(path)
    return SourceFingerprint(size_bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))


def quantize_float(value: float, digits: int = 4) -> float:
    if not math.isfinite(value):
        return 0.0
    q = round(float(value), digits)
    return 0.0 if q == -0.0 else q


def _compute_canonical_edits(edits: EditParams | dict[str, Any] | None) -> dict[str, Any]:
    """Produce a deterministic, float-quantized dict for hashing and cache keys."""
    if edits is None:
        clean = EditParams()
    elif isinstance(edits, EditParams):
        clean = EditParams.sanitize(edits.model_dump())
    else:
        clean = EditParams.sanitize(edits)
    raw = clean.model_dump()

    def _q(obj: Any) -> Any:
        if isinstance(obj, float):
            return quantize_float(obj)
        if isinstance(obj, bool) or isinstance(obj, int) or isinstance(obj, str) or obj is None:
            return obj
        if isinstance(obj, (list, tuple)):
            return [_q(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): _q(v) for k, v in sorted(obj.items())}
        return obj

    return _q(raw)


_DEFAULT_EDIT_PARAMS = EditParams()
_DEFAULT_CANONICAL_EDITS = _compute_canonical_edits(_DEFAULT_EDIT_PARAMS)


def canonicalize_edits(edits: EditParams | dict[str, Any] | None) -> dict[str, Any]:
    """Produce a deterministic, float-quantized dict for hashing and cache keys."""
    if edits is None or (isinstance(edits, EditParams) and edits == _DEFAULT_EDIT_PARAMS):
        return copy.deepcopy(_DEFAULT_CANONICAL_EDITS)
    return _compute_canonical_edits(edits)


class RoiSpec(BaseModel):
    """Normalized ROI request in final oriented (or cropped) display coordinates."""

    model_config = ConfigDict(frozen=True)

    x0: float = Field(ge=0.0, le=1.0)
    y0: float = Field(ge=0.0, le=1.0)
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    max_edge: int = Field(default=1280, ge=128, le=4096)
    apply_crop: bool = True


def canonicalize_roi(roi: RoiSpec | None) -> dict[str, Any] | None:
    if roi is None:
        return None
    return {
        "x0": quantize_float(roi.x0),
        "y0": quantize_float(roi.y0),
        "x1": quantize_float(roi.x1),
        "y1": quantize_float(roi.y1),
        "max_edge": int(roi.max_edge),
        "apply_crop": bool(roi.apply_crop),
    }


class TileSpec(BaseModel):
    """World-space uncropped mipmap tile request in oriented coordinates."""

    model_config = ConfigDict(frozen=True)

    level: int = Field(default=0, ge=0, le=3)
    tx: int = Field(ge=0)
    ty: int = Field(ge=0)
    tile_size: int = Field(default=512, ge=128, le=1024)


def canonicalize_tile(tile: TileSpec | None) -> dict[str, Any] | None:
    if tile is None:
        return None
    return {
        "level": int(tile.level),
        "tx": int(tile.tx),
        "ty": int(tile.ty),
        "ts": int(tile.tile_size),
    }


_TILE_IGNORED_EDIT_KEYS: frozenset[str] = frozenset(
    {
        "crop_x",
        "crop_y",
        "crop_w",
        "crop_h",
        "crop_aspect",
        "rotate_deg",
        "vignette",
        "vignette_midpoint",
    }
)


def canonicalize_tile_edits(edits: EditParams | dict[str, Any] | None) -> dict[str, Any]:
    """Canonical edit dict for uncropped tiles (strips crop, rotate_deg, and vignette)."""
    canon = canonicalize_edits(edits)
    return {k: v for k, v in canon.items() if k not in _TILE_IGNORED_EDIT_KEYS}


def neutral_edits_preserving_geometry(edits: EditParams | dict[str, Any] | None) -> EditParams:
    """Return neutral Camera Neutral edits while preserving orientation, flip, and crop."""
    if edits is None:
        return EditParams(stock_id="neutral", sharpening=0.0)
    if isinstance(edits, EditParams):
        clean = EditParams.sanitize(edits.model_dump())
    else:
        clean = EditParams.sanitize(edits)
    return EditParams(
        stock_id="neutral",
        sharpening=0.0,
        rotate_deg=clean.rotate_deg,
        rotate_90=clean.rotate_90,
        flip_h=clean.flip_h,
        crop_x=clean.crop_x,
        crop_y=clean.crop_y,
        crop_w=clean.crop_w,
        crop_h=clean.crop_h,
        crop_aspect=clean.crop_aspect,
    )


def _compute_canonical_geometry(
    edits: EditParams | dict[str, Any] | None,
    *,
    apply_crop: bool = True,
) -> dict[str, Any]:
    """Quantized geometry dict for original_preview cache keys."""
    e = neutral_edits_preserving_geometry(edits)
    geo: dict[str, Any] = {
        "rotate_deg": quantize_float(e.rotate_deg),
        "rotate_90": int(e.rotate_90),
        "flip_h": bool(e.flip_h),
        "apply_crop": bool(apply_crop),
    }
    if apply_crop:
        geo["crop_x"] = quantize_float(e.crop_x)
        geo["crop_y"] = quantize_float(e.crop_y)
        geo["crop_w"] = quantize_float(e.crop_w)
        geo["crop_h"] = quantize_float(e.crop_h)
    return geo


_DEFAULT_GEOM_CROP = _compute_canonical_geometry(_DEFAULT_EDIT_PARAMS, apply_crop=True)
_DEFAULT_GEOM_NOCROP = _compute_canonical_geometry(_DEFAULT_EDIT_PARAMS, apply_crop=False)


def canonicalize_geometry(
    edits: EditParams | dict[str, Any] | None,
    *,
    apply_crop: bool = True,
) -> dict[str, Any]:
    """Quantized geometry dict for original_preview cache keys."""
    if edits is None or (isinstance(edits, EditParams) and edits == _DEFAULT_EDIT_PARAMS):
        return copy.deepcopy(_DEFAULT_GEOM_CROP if apply_crop else _DEFAULT_GEOM_NOCROP)
    return _compute_canonical_geometry(edits, apply_crop=apply_crop)


def build_cache_key(
    *,
    kind: JobKind,
    photo_id: str,
    source_fp: SourceFingerprint,
    edits: EditParams | dict[str, Any] | None = None,
    quality_edge: int = 1280,
    roi: RoiSpec | None = None,
    tile: TileSpec | None = None,
    apply_crop: bool = True,
    stage_ver: str = STAGE_PIPELINE_VERSION,
    plugin_ver: str | None = None,
    fmt: str = "jpeg",
    fmt_quality: int = 92,
) -> str:
    """Orchestrator-side single source of truth for immutable versioned cache keys."""
    if plugin_ver is None:
        plugin_ver = (
            "base"
            if kind in ("decode_info", "warm_base")
            else f"stocks-{get_stocks_content_hash()}"
        )
    if kind in ("decode_info", "warm_base"):
        key_edits: Any = None
    elif kind == "original_preview":
        key_edits = canonicalize_geometry(edits, apply_crop=apply_crop)
    elif kind == "tile":
        key_edits = canonicalize_tile_edits(edits)
    else:
        key_edits = canonicalize_edits(edits)
    payload: dict[str, Any] = {
        "kind": kind,
        "photo_id": photo_id,
        "src": source_fp.token(),
        "edits": key_edits,
        "ac": False if kind == "tile" else bool(apply_crop),
        "q": int(quality_edge),
        "roi": canonicalize_roi(roi),
        "sv": stage_ver,
        "pv": plugin_ver,
        "fmt": fmt.lower(),
        "fq": int(fmt_quality),
    }
    if tile is not None:
        payload["tile"] = canonicalize_tile(tile)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()[:24]
    return f"{kind}_{photo_id}_{digest}"


class ComputeProfile(BaseModel):
    """Per-job compute & thread budget enforced by Workers."""

    model_config = ConfigDict(frozen=True)

    device: ComputeDeviceMode = "auto"
    render_backend: Literal["auto", "cpu", "wgpu"] = "auto"
    max_threads: int = Field(default=0, ge=0, le=64)  # 0 = library default


class ExportMetadataOptions(BaseModel):
    """Per-job resolved metadata preservation flags passed to workers."""

    model_config = ConfigDict(extra="ignore")

    include_metadata: bool = True
    include_camera: bool = True
    include_exposure: bool = True
    include_location: bool = True
    include_software: bool = True


class JobSpec(BaseModel):
    """Immutable clean job envelope pushed from Orchestrator to a Worker."""

    model_config = ConfigDict(extra="ignore")

    job_id: str
    kind: JobKind
    lane: LaneName
    user_id: str = "local"
    project_id: str
    photo_id: str
    photo_name: str  # display/rel name within project (NFC normalized)
    source_path: str  # BE-only local path or staged path (never sent to FE)
    source_fp: SourceFingerprint
    cache_key: str  # Orchestrator-computed immutable key
    artifact_path: str  # BE-only destination path (atomic temp->rename by worker)
    worker_epoch: int
    session_epoch: int
    photo_rev: int
    edits: EditParams = Field(default_factory=EditParams)
    quality_edge: int = 1280
    roi: RoiSpec | None = None
    tile: TileSpec | None = None
    apply_crop: bool = True
    fmt: Literal["jpeg", "png", "tiff", "webp"] = "jpeg"
    fmt_quality: int = Field(default=92, ge=1, le=100)
    max_edge: int | None = Field(default=None, ge=64, le=16384)
    compute: ComputeProfile = Field(default_factory=ComputeProfile)
    force_reanalyze: bool = False
    plugin_ver: str = "default"
    stage_ver: str = STAGE_PIPELINE_VERSION
    export_id: str | None = None
    export_mode: Literal["gpu", "cpu"] = "gpu"
    color_space: Literal["srgb", "display_p3", "adobe_rgb"] | None = None
    metadata_options: ExportMetadataOptions = Field(default_factory=ExportMetadataOptions)


class JobResult(BaseModel):
    """Result envelope emitted by a Worker on DONE / PROGRESS / CANCELLED / FAILED."""

    model_config = ConfigDict(extra="ignore")

    job_id: str
    kind: JobKind
    lane: LaneName
    project_id: str
    photo_id: str
    worker_epoch: int
    session_epoch: int
    photo_rev: int
    cache_key: str
    status: Literal["progress", "done", "cancelled", "failed"]
    artifact_path: str | None = None
    mime: str = "image/jpeg"
    size_bytes: int = 0
    width: int = 0
    height: int = 0
    elapsed_ms: float = 0.0
    progress: float = 0.0
    message: str = ""
    error: str | None = None
    telemetry: SceneTelemetry | None = None
    actual_roi_box: tuple[float, float, float, float] | None = None
    full_crop_w: int | None = None
    full_crop_h: int | None = None
    native_dims: tuple[int, int] | None = None
    export_id: str | None = None


class EditMutation(BaseModel):
    """Monotonic client edit mutation with gesture-boundary Undo/Redo metadata."""

    model_config = ConfigDict(extra="ignore")

    edits: EditParams
    session_token: str = ""
    client_seq: int = 0
    gesture_id: str | None = None
    commit_gesture: bool = True
    defer_preview: bool = False


class ExportStartRequest(BaseModel):
    """Fenced export batch request referencing client's flushed edit sequence."""

    model_config = ConfigDict(extra="ignore")

    photo_ids: list[str] = Field(default_factory=list)  # empty => marked photos
    format: Literal["jpeg", "png", "tiff", "webp"] = "jpeg"
    quality: int = Field(default=96, ge=50, le=100)
    max_edge: int | None = Field(default=None, ge=256, le=16384)
    out_dir: str | None = None
    session_token: str = ""
    min_client_seq: int = 0
    export_mode: Literal["gpu", "cpu"] = "gpu"
    color_space: Literal["srgb", "display_p3", "adobe_rgb"] = "srgb"
    include_metadata: bool | None = None
    metadata_options: ExportMetadataOptions | None = None
    overwrite: bool = False


@dataclass(frozen=True, slots=True)
class SseEvent:
    """Monotonic server-sent event pushed over the Control/Events channel."""

    event_seq: int
    event: str
    data: dict[str, Any]

    def format_sse(self) -> str:
        payload = json.dumps(self.data, separators=(",", ":"), ensure_ascii=False)
        return f"id: {self.event_seq}\nevent: {self.event}\ndata: {payload}\n\n"


def make_uds_dir(tag: str = "") -> Path:
    """Create a short 0o700 AF_UNIX runtime dir under /tmp (stays under macOS 104B sun_path).

    On Windows, creates a temp dir for loopback TCP endpoint files.
    IMPORTANT: Do NOT call Path.resolve() because macOS /tmp -> /private/tmp adds 8 bytes.
    """
    uid = os.getuid() if hasattr(os, "getuid") else 0
    if get_hardware_profile().use_binary_open:
        return Path(tempfile.mkdtemp(prefix=f"blab-{uid}-"))
    return Path(tempfile.mkdtemp(prefix=f"blab-{uid}-", dir="/tmp"))


def make_socket_path(uds_dir: Path, role: str, worker_epoch: int) -> str:
    """Build an epoch-stamped AF_UNIX socket path guaranteed <= 103 UTF-8 bytes."""
    r = role[:1].lower()
    if get_hardware_profile().use_binary_open:
        return str(uds_dir / f"{r}-{worker_epoch}.addr")
    path = f"{uds_dir}/{r}-{worker_epoch}.sock"
    if len(path.encode("utf-8")) > 103:
        raise ValueError(f"AF_UNIX socket path exceeds macOS 104-byte limit: {path!r}")
    return path


# --- Pure scalar helpers (moved out of pixel modules so Orchestrator stays pixel-blind) ---

def recommend_nr_for_sigma(noise_sigma: float, *, film_mode: str = "film_sim") -> tuple[float, float]:
    """Recommend (chroma_nr, luma_nr) in [0..100] from linear Anscombe Haar noise sigma."""
    sig = max(0.0, float(noise_sigma))
    if sig <= 0.0020:
        base_c, base_l = 0.0, 0.0
    elif sig <= 0.0055:
        t = (sig - 0.0020) / 0.0035
        base_c = 12.0 + t * 24.0
        base_l = t * 14.0
    elif sig <= 0.012:
        t = (sig - 0.0055) / 0.0065
        base_c = 36.0 + t * 32.0
        base_l = 14.0 + t * 24.0
    else:
        t = min(1.0, (sig - 0.012) / 0.018)
        base_c = 68.0 + t * 24.0
        base_l = 38.0 + t * 30.0
    if film_mode == "film_base":
        base_c = min(100.0, base_c * 1.18 + (10.0 if sig > 0.0015 else 0.0))
        base_l = min(100.0, base_l * 1.25 + (6.0 if sig > 0.0025 else 0.0))
    return (round(base_c, 1), round(base_l, 1))


def oriented_dimensions(width: int, height: int, rotate_90: int) -> tuple[int, int]:
    """Return (W_o, H_o) after applying orthogonal 90-degree rotation."""
    r = int(round(rotate_90 / 90.0) * 90) % 360
    if r in (90, 270):
        return int(height), int(width)
    return int(width), int(height)


def inscribed_rect_dims(w: int, h: int, angle_deg: float) -> tuple[int, int]:
    """Return largest axis-aligned inscribed rectangle after rotating (w, h) by angle_deg."""
    a = abs(float(angle_deg)) % 180.0
    if a < 1e-4 or w <= 2 or h <= 2:
        return int(w), int(h)
    rad = math.radians(a if a <= 90.0 else 180.0 - a)
    sin_a, cos_a = math.sin(rad), math.cos(rad)
    w_long, h_short = (float(w), float(h)) if w >= h else (float(h), float(w))
    if h_short <= 2.0 * sin_a * cos_a * w_long or abs(cos_a * cos_a - sin_a * sin_a) < 1e-6:
        x = 0.5 * h_short
        wr = x / sin_a if sin_a > 1e-6 else w_long
        hr = x / cos_a if cos_a > 1e-6 else h_short
    else:
        cos_2a = cos_a * cos_a - sin_a * sin_a
        wr = (w_long * cos_a - h_short * sin_a) / cos_2a
        hr = (h_short * cos_a - w_long * sin_a) / cos_2a
    if w < h:
        wr, hr = hr, wr
    return max(1, min(int(w), int(math.floor(wr)))), max(1, min(int(h), int(math.floor(hr))))


def crop_pixel_dims(width: int, height: int, edits: EditParams, apply_crop: bool = True) -> tuple[int, int]:
    """Compute final integer (crop_w, crop_h) after rotate_90, rotate_deg, and crop box."""
    wo, ho = oriented_dimensions(width, height, edits.rotate_90)
    iw, ih = inscribed_rect_dims(wo, ho, edits.rotate_deg)
    if not apply_crop:
        return iw, ih
    cw = max(1, int(round(iw * edits.crop_w)))
    ch = max(1, int(round(ih * edits.crop_h)))
    return min(iw, cw), min(ih, ch)


def compute_quality_scale(inner_w: int, inner_h: int, quality_edge: int) -> float:
    """Absolute pre-op scale factor derived ONLY from inner ROI size and Quality target."""
    longest = max(1, int(inner_w), int(inner_h))
    return min(1.0, float(max(64, int(quality_edge))) / float(longest))
