"""FastAPI Darkroom server for BromideLab RAW editing with Film Simulations."""

from collections import OrderedDict
import hashlib
import io
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Literal

import cv2
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from film_sim.denoise import recommend_nr_for_sigma, run_oidn_subgrid
from film_sim.engine import apply_geometry, render_photo
from film_sim.models import (
    HSL_BANDS,
    STOCK_SPECS,
    AppSettings,
    EditParams,
    PhotoState,
    SceneTelemetry,
    ThemeSpec,
    get_stock_spec,
)
from film_sim.pipeline import process_image
from film_sim.raw_io import (
    ALLOWED_IMAGE_EXTENSIONS,
    RAW_EXTENSIONS,
    downsample_proxy,
    extract_fast_thumbnail,
    extract_telemetry,
    linear_rec2020_to_srgb_uint8,
    list_supported_images,
    load_linear_frame,
)

STATIC_DIR = Path(__file__).parent / "static"
BUILTIN_THEMES_FILE = Path(__file__).parent / "themes.json"
USER_CONFIG_THEMES_DIR = Path.home() / ".config" / "bromidelab" / "themes"
MAX_RECENT_PROJECTS = 25
PREVIEW_THUMB_LRU_LIMIT = 256
PREVIEW_MAX_EDGE = 1280
PREVIEW_QUALITY_EDGES: dict[str, int] = {
    "low": 960,
    "medium": 1280,
    "high": 1920,
}
PROXY_LRU_LIMIT = 8
ROI_HALO_PX = 160
ROI_MAX_OUT_EDGE = 2048
CACHE_VERSION_MARKER = ".cache_v5_1280"
_DEFAULT_EDITS = EditParams()
logger = logging.getLogger("bromidelab")


def _fallback_obsidian_theme() -> ThemeSpec:
    return ThemeSpec.model_validate(
        {
            "id": "obsidian",
            "name": "BromideLab Obsidian",
            "description": "Warm darkroom obsidian with calibrated amber highlights",
            "color_scheme": "dark",
            "colors": {
                "bg": "#111110",
                "text": "#ede8df",
                "accent": "#e5a445",
            },
        }
    )


def _load_themes_from_json_file(path: Path) -> list[ThemeSpec]:
    """Load one or many ThemeSpec entries from a JSON file, skipping invalid items with warnings."""
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Skipping unreadable theme file %s: %s", path, exc)
        return []

    if isinstance(parsed, list):
        entries = parsed
    elif isinstance(parsed, dict) and isinstance(parsed.get("themes"), list):
        entries = parsed["themes"]
    elif isinstance(parsed, dict):
        entries = [parsed]
    else:
        logger.warning("Skipping theme file %s: expected JSON object or array", path)
        return []

    specs: list[ThemeSpec] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            logger.warning("Skipping non-object theme entry #%d in %s", idx, path)
            continue
        try:
            specs.append(ThemeSpec.model_validate(entry))
        except Exception as exc:
            logger.warning("Skipping invalid theme entry #%d in %s: %s", idx, path, exc)
    return specs


def _configure_file_logger(cache_root: Path) -> None:
    log_path = cache_root / "bromidelab.log"
    for handler in logger.handlers:
        if isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == log_path:
            return
    logger.setLevel(logging.INFO)
    fh = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)


class BatchApplyRequest(BaseModel):
    edits: EditParams
    target_names: list[str] = Field(default_factory=list)


class ExportRequest(BaseModel):
    format: Literal["jpeg", "png", "tiff", "webp"] = "jpeg"
    quality: int = Field(default=96, ge=60, le=100)
    max_edge: int | None = Field(default=None, ge=512, le=12000)
    out_dir: str | None = None


class ExportMarkRequest(BaseModel):
    marked_for_export: bool


class BatchExportMarkRequest(BaseModel):
    marked_for_export: bool
    target_names: list[str] = Field(default_factory=list)


class OpenFolderRequest(BaseModel):
    folder_path: str


class WorkbenchService:
    """Manages cached 1024px linear proxies, live Lightroom state, projects, and full-res exports."""

    def __init__(
        self,
        raw_dir: Path | None = None,
        *,
        export_dir: Path = Path("out/ui"),
        cache_dir: Path = Path(".cache/ui"),
        auto_warm: bool = True,
    ) -> None:
        self.cache_root = cache_dir.expanduser().resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        _configure_file_logger(self.cache_root)
        self.cache_dir = self.cache_root
        self._legacy_sample_dir = (Path.cwd() / "sample-raws").resolve()
        self.projects_file = self.cache_root / "projects.json"
        self.settings_file = self.cache_root / "settings.json"
        self.custom_themes_dir = self.cache_root / "themes"
        self.custom_themes_dir.mkdir(parents=True, exist_ok=True)
        self._auto_warm = auto_warm

        self.raw_dir: Path | None = None
        self.export_dir = export_dir.expanduser().resolve()

        self._decode_sem = threading.Semaphore(2)
        self._export_lock = threading.Lock()
        self._bg_lock = threading.Lock()
        self._bg_cond = threading.Condition(self._bg_lock)
        self._bg_gen = 0
        self._bg_thread: threading.Thread | None = None
        self._bg_active = False
        self._bg_folder: str | None = None
        self._bg_total = 0
        self._bg_current: str | None = None
        self._fg_decodes = 0

        self._photo_locks: dict[str, threading.RLock] = {}
        self._photo_locks_guard = threading.Lock()
        self._projects_lock = threading.Lock()
        self._settings_lock = threading.Lock()
        self._themes_lock = threading.Lock()
        self._themes: dict[str, ThemeSpec] = {}
        self._proxy_lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._oidn_lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._preview_thumb_lru: OrderedDict[str, bytes] = OrderedDict()
        self._lru_lock = threading.Lock()
        self._full_lock = threading.Lock()
        self._active_full_key: str | None = None
        self._active_full_lin: np.ndarray | None = None
        self._active_full_prep_key: str | None = None
        self._roi_oidn_lru: OrderedDict[tuple[str, int, int, int, int], np.ndarray] = OrderedDict()

        self.reload_themes()
        self._seed_projects_if_needed()
        if raw_dir is not None:
            self.switch_folder(raw_dir)

    def _has_legacy_sample_cache(self) -> bool:
        for child in self.cache_root.iterdir():
            if not child.is_dir() or child.name == "_folders":
                continue
            if (child / "state.json").exists() or (child / ".cache_v3_dht").exists():
                return True
        return False

    def _project_cache_dir(self, resolved_dir: Path) -> Path:
        key = hashlib.sha1(str(resolved_dir).encode("utf-8")).hexdigest()[:12]
        hashed = self.cache_root / "_folders" / f"{resolved_dir.name}_{key}"
        if not hashed.exists() and resolved_dir == self._legacy_sample_dir and self._has_legacy_sample_cache():
            return self.cache_root
        return hashed

    def _load_projects_locked(self) -> list[dict]:
        if not self.projects_file.exists():
            return []
        try:
            raw = json.loads(self.projects_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [x for x in raw if isinstance(x, dict) and isinstance(x.get("path"), str)]
        except Exception:
            pass
        return []

    def _write_projects_locked(self, items: list[dict]) -> None:
        tmp = self.projects_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(items[:MAX_RECENT_PROJECTS], indent=2), encoding="utf-8")
        tmp.replace(self.projects_file)

    def reload_themes(self) -> list[dict]:
        """Scan built-in themes.json and custom theme directories, merging by theme ID."""
        loaded: dict[str, ThemeSpec] = {}
        sources: list[Path] = []
        if BUILTIN_THEMES_FILE.is_file():
            sources.append(BUILTIN_THEMES_FILE)
        for theme_dir in (USER_CONFIG_THEMES_DIR, self.custom_themes_dir):
            if theme_dir.is_dir():
                for candidate in sorted(theme_dir.glob("*.json")):
                    if candidate.is_file() and not candidate.name.startswith("."):
                        sources.append(candidate)

        for src_path in sources:
            for spec in _load_themes_from_json_file(src_path):
                loaded[spec.id] = spec

        if "obsidian" not in loaded:
            fallback = _fallback_obsidian_theme()
            loaded = {fallback.id: fallback, **loaded}

        with self._themes_lock:
            self._themes = loaded
            return [spec.model_dump() for spec in self._themes.values()]

    def list_themes(self) -> list[dict]:
        """Return currently loaded UI theme specifications."""
        with self._themes_lock:
            return [spec.model_dump() for spec in self._themes.values()]

    def _valid_theme_ids(self) -> set[str]:
        with self._themes_lock:
            return set(self._themes.keys())

    def _load_settings_locked(self, valid_themes: set[str]) -> AppSettings:
        if not self.settings_file.exists():
            return AppSettings.sanitize({}, valid_themes=valid_themes)
        try:
            raw = json.loads(self.settings_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return AppSettings.sanitize(raw, valid_themes=valid_themes)
        except Exception as exc:
            logger.warning("Failed to parse %s, using defaults: %s", self.settings_file, exc)
        return AppSettings.sanitize({}, valid_themes=valid_themes)

    def _write_settings_locked(self, settings: AppSettings) -> None:
        self.settings_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.settings_file.with_suffix(".tmp")
        tmp.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(self.settings_file)

    def get_settings(self) -> AppSettings:
        """Load persisted workbench settings with safe sanitization fallback."""
        valid_themes = self._valid_theme_ids()
        with self._settings_lock:
            return self._load_settings_locked(valid_themes)

    def update_settings(self, patch: dict) -> AppSettings:
        """Merge partial settings patch onto persisted state, sanitize, and persist atomically."""
        valid_themes = self._valid_theme_ids()
        with self._settings_lock:
            merged = self._load_settings_locked(valid_themes).model_dump()
            if isinstance(patch, dict):
                merged.update(patch)
            updated = AppSettings.sanitize(merged, valid_themes=valid_themes)
            self._write_settings_locked(updated)
            return updated

    def reset_settings(self) -> AppSettings:
        """Reset workbench settings to defaults and persist atomically."""
        valid_themes = self._valid_theme_ids()
        with self._settings_lock:
            defaults = AppSettings.sanitize({}, valid_themes=valid_themes)
            self._write_settings_locked(defaults)
            return defaults

    def _seed_projects_if_needed(self) -> None:
        with self._projects_lock:
            if self.projects_file.exists():
                return
            initial: list[dict] = []
            if self._legacy_sample_dir.is_dir() and list_supported_images(self._legacy_sample_dir):
                initial.append(
                    {
                        "path": str(self._legacy_sample_dir),
                        "name": self._legacy_sample_dir.name,
                        "last_opened": time.time(),
                    }
                )
            self._write_projects_locked(initial)

    def _record_project(self, resolved_dir: Path) -> None:
        with self._projects_lock:
            items = self._load_projects_locked()
            target = str(resolved_dir)
            filtered = [x for x in items if str(Path(x["path"]).expanduser().resolve()) != target]
            filtered.insert(
                0,
                {
                    "path": target,
                    "name": resolved_dir.name or target,
                    "last_opened": time.time(),
                },
            )
            self._write_projects_locked(filtered)

    @staticmethod
    def _resolve_path_str(folder_path: str) -> str:
        raw_str = str(folder_path).strip()
        try:
            return str(Path(raw_str).expanduser().resolve())
        except Exception:
            return raw_str

    def remove_project(self, folder_path: str) -> bool:
        """Deregister project from recent list without deleting any photos or folders on disk."""
        raw_str = str(folder_path).strip()
        resolved_str = self._resolve_path_str(raw_str)
        with self._projects_lock:
            items = self._load_projects_locked()
            kept = [
                x
                for x in items
                if x.get("path") != raw_str and self._resolve_path_str(x["path"]) != resolved_str
            ]
            self._write_projects_locked(kept)

        if self.raw_dir is not None and self._resolve_path_str(str(self.raw_dir)) == resolved_str:
            self.stop_background_warm()
            self.raw_dir = None
            self.cache_dir = self.cache_root
            with self._lru_lock:
                self._proxy_lru.clear()
                self._oidn_lru.clear()
            return True
        return False

    def _read_custom_edit_stock(self, state_path: Path) -> tuple[bool, str, bool, float]:
        """Return (has_custom_edit, stock_id, modern_film, mtime) for an existing state.json."""
        if not state_path.exists():
            return False, "neutral", False, 0.0
        try:
            obj = json.loads(state_path.read_text(encoding="utf-8"))
            edits = obj.get("edits") if isinstance(obj, dict) else None
            exported = obj.get("exported_file") if isinstance(obj, dict) else None
            if not isinstance(edits, dict):
                return False, "neutral", False, 0.0
            parsed = EditParams.sanitize(edits)
            stock_id = parsed.stock_id
            changed = bool(exported) or parsed != _DEFAULT_EDITS
            return changed, stock_id, bool(parsed.modern_film), state_path.stat().st_mtime
        except Exception:
            pass
        return False, "neutral", False, 0.0

    def _inspect_folder_summary(self, target_dir: Path) -> dict:
        expanded = target_dir.expanduser()
        exists = expanded.exists() and expanded.is_dir()
        if not exists:
            return {
                "path": str(expanded),
                "name": expanded.name or str(expanded),
                "exists": False,
                "active": False,
                "total_count": 0,
                "raw_count": 0,
                "other_count": 0,
                "edited_count": 0,
                "last_stock_name": None,
                "files": [],
                "cache_dir": None,
                "photo_meta": {},
            }

        resolved = expanded.resolve()
        files = list_supported_images(resolved)
        raw_count = sum(1 for f in files if f.suffix.lower() in RAW_EXTENSIONS)
        pcache = self._project_cache_dir(resolved)
        edited_count = 0
        latest_stock: tuple[float, str | None] = (0.0, None)
        photo_meta: dict[str, dict] = {}

        if pcache.exists():
            for f in files:
                has_edit, stock_id, modern_film, mtime = self._read_custom_edit_stock(pcache / f.stem / "state.json")
                photo_meta[f.stem] = {
                    "has_edit": has_edit,
                    "stock_id": stock_id,
                    "modern_film": modern_film,
                }
                if has_edit:
                    edited_count += 1
                    if mtime >= latest_stock[0] and stock_id in STOCK_SPECS:
                        latest_stock = (mtime, get_stock_spec(stock_id).display_name)

        return {
            "path": str(resolved),
            "name": resolved.name or str(resolved),
            "exists": True,
            "active": self.raw_dir is not None and resolved == self.raw_dir,
            "total_count": len(files),
            "raw_count": raw_count,
            "other_count": len(files) - raw_count,
            "edited_count": edited_count,
            "last_stock_name": latest_stock[1],
            "files": files,
            "cache_dir": pcache,
            "photo_meta": photo_meta,
        }

    def list_projects(self) -> list[dict]:
        with self._projects_lock:
            entries = self._load_projects_locked()
        out: list[dict] = []
        for entry in entries:
            info = self._inspect_folder_summary(Path(entry["path"]))
            out.append(
                {
                    "path": info["path"],
                    "name": info["name"] or entry.get("name") or info["path"],
                    "last_opened": entry.get("last_opened", 0),
                    "exists": info["exists"],
                    "active": info["active"],
                    "total_count": info["total_count"],
                    "raw_count": info["raw_count"],
                    "other_count": info["other_count"],
                    "edited_count": info["edited_count"],
                    "last_stock_name": info["last_stock_name"],
                }
            )
        return out

    def preview_project(self, folder_path: Path, limit: int = 12) -> dict:
        info = self._inspect_folder_summary(folder_path)
        files: list[Path] = info["files"]
        photo_meta: dict[str, dict] = info.get("photo_meta", {})
        shown = files[:limit]
        items = []
        for f in shown:
            meta = photo_meta.get(f.stem, {})
            spec = get_stock_spec(meta.get("stock_id", "neutral"))
            items.append(
                {
                    "name": f.name,
                    "stem": f.stem,
                    "is_raw": f.suffix.lower() in RAW_EXTENSIONS,
                    "has_edit": bool(meta.get("has_edit", False)),
                    "stock_id": spec.stock_id,
                    "stock_name": spec.display_name,
                    "stock_color": spec.swatches[0],
                    "modern_film": bool(meta.get("modern_film", False)),
                }
            )
        return {
            "path": info["path"],
            "name": info["name"],
            "exists": info["exists"],
            "active": info["active"],
            "total_count": info["total_count"],
            "raw_count": info["raw_count"],
            "other_count": info["other_count"],
            "edited_count": info["edited_count"],
            "last_stock_name": info["last_stock_name"],
            "remaining_count": max(0, len(files) - len(shown)),
            "items": items,
        }

    def get_project_thumb_bytes(self, folder_path: Path, name: str) -> bytes:
        resolved_dir = folder_path.expanduser().resolve()
        if not resolved_dir.exists() or not resolved_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Project folder not found: {folder_path}")

        target = (resolved_dir / name).resolve()
        if (
            target.parent != resolved_dir
            or not target.is_file()
            or target.name.startswith(".")
            or target.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS
        ):
            raise HTTPException(status_code=404, detail=f"Photo not found: {name}")

        cdir = self._project_cache_dir(resolved_dir) / target.stem
        ed_thumb = cdir / "thumb_edited.jpg"
        if ed_thumb.exists():
            return ed_thumb.read_bytes()
        orig_thumb = cdir / "thumb.jpg"
        if orig_thumb.exists():
            return orig_thumb.read_bytes()

        stat = target.stat()
        lru_key = f"{target}::{stat.st_mtime_ns}::{stat.st_size}"
        with self._lru_lock:
            if lru_key in self._preview_thumb_lru:
                self._preview_thumb_lru.move_to_end(lru_key)
                return self._preview_thumb_lru[lru_key]

        data = extract_fast_thumbnail(target, max_edge=280)
        with self._lru_lock:
            self._preview_thumb_lru[lru_key] = data
            self._preview_thumb_lru.move_to_end(lru_key)
            if len(self._preview_thumb_lru) > PREVIEW_THUMB_LRU_LIMIT:
                self._preview_thumb_lru.popitem(last=False)
        return data

    def switch_folder(self, new_dir: Path) -> None:
        """Switch active RAW/image folder cleanly with isolated proxy cache and background pre-decode."""
        resolved = new_dir.expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise HTTPException(status_code=400, detail=f"Not a valid folder: {new_dir}")
        self.stop_background_warm()
        self.raw_dir = resolved
        self.cache_dir = self._project_cache_dir(resolved)
        self._record_project(resolved)
        with self._lru_lock:
            self._proxy_lru.clear()
            self._oidn_lru.clear()
        self._clear_active_full()
        if self._auto_warm:
            self._start_background_warm(resolved, self.cache_dir)

    def _lru_key(self, path: Path, cache_dir: Path | None = None) -> str:
        target_cache = cache_dir or self.cache_dir
        return f"{target_cache}::{path.name}"

    def _get_lock(self, path: Path, cache_dir: Path | None = None) -> threading.RLock:
        k = self._lru_key(path, cache_dir)
        with self._photo_locks_guard:
            if k not in self._photo_locks:
                self._photo_locks[k] = threading.RLock()
            return self._photo_locks[k]

    def list_raw_files(self) -> list[Path]:
        if self.raw_dir is None:
            return []
        return list_supported_images(self.raw_dir)

    def resolve_photo(self, name: str) -> Path:
        for p in self.list_raw_files():
            if p.name == name:
                return p
        raise HTTPException(status_code=404, detail=f"Photo not found: {name}")

    def _photo_cache_dir(self, path: Path, cache_dir: Path | None = None) -> Path:
        target_cache = cache_dir or self.cache_dir
        d = target_cache / path.stem
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _clear_active_full(self) -> None:
        with self._full_lock:
            self._active_full_key = None
            self._active_full_lin = None
            self._active_full_prep_key = None
            self._roi_oidn_lru.clear()

    def _store_active_full(self, lkey: str, linear: np.ndarray) -> None:
        with self._full_lock:
            if self._active_full_key != lkey:
                self._roi_oidn_lru.clear()
            self._active_full_key = lkey
            self._active_full_lin = linear

    def _ensure_full_linear(
        self, path: Path, *, cache_dir: Path | None = None, foreground: bool = True
    ) -> np.ndarray:
        """Hold exactly one active photo's full-res float32 linear buffer in RAM."""
        target_cache = cache_dir or self.cache_dir
        lkey = self._lru_key(path, target_cache)
        with self._full_lock:
            if self._active_full_key == lkey and self._active_full_lin is not None:
                return self._active_full_lin
        with self._get_lock(path, target_cache):
            with self._full_lock:
                if self._active_full_key == lkey and self._active_full_lin is not None:
                    return self._active_full_lin
            if foreground:
                with self._bg_lock:
                    self._fg_decodes += 1
            try:
                with self._decode_sem:
                    frame = load_linear_frame(path)
                    linear = np.ascontiguousarray(frame.linear_rec2020, dtype=np.float32)
            finally:
                if foreground:
                    with self._bg_lock:
                        self._fg_decodes = max(0, self._fg_decodes - 1)
                        self._bg_cond.notify_all()
            if target_cache == self.cache_dir:
                self._store_active_full(lkey, linear)
            return linear

    def _warm_active_full_async(self, path: Path) -> None:
        """Pre-decode active photo's full-res buffer once in background for instant zoom/crop."""
        target_cache = self.cache_dir
        lkey = self._lru_key(path, target_cache)
        with self._full_lock:
            if (
                (self._active_full_key == lkey and self._active_full_lin is not None)
                or self._active_full_prep_key == lkey
            ):
                return
            self._active_full_prep_key = lkey

        def _worker() -> None:
            try:
                self._ensure_full_linear(path, cache_dir=target_cache, foreground=False)
            except Exception as exc:
                logger.debug("Background full-res warm failed for %s: %s", path.name, exc)
            finally:
                with self._full_lock:
                    if self._active_full_prep_key == lkey:
                        self._active_full_prep_key = None

        threading.Thread(
            target=_worker, name=f"bromide-full-warm-{path.stem}", daemon=True
        ).start()

    def _ensure_roi_oidn(
        self,
        lkey: str,
        padded_lin: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> np.ndarray:
        """Cache last 2 padded ROI OIDN results so zoomed slider tweaks skip repeat Metal OIDN."""
        key = (lkey, box[0], box[1], box[2], box[3])
        with self._full_lock:
            if key in self._roi_oidn_lru:
                self._roi_oidn_lru.move_to_end(key)
                return self._roi_oidn_lru[key]
        oidn_patch = run_oidn_subgrid(padded_lin, is_proxy=False)
        with self._full_lock:
            if self._active_full_key == lkey:
                self._roi_oidn_lru[key] = oidn_patch
                self._roi_oidn_lru.move_to_end(key)
                while len(self._roi_oidn_lru) > 2:
                    self._roi_oidn_lru.popitem(last=False)
        return oidn_patch

    @staticmethod
    def _has_crop_box(edits: EditParams) -> bool:
        return (
            edits.crop_x > 1e-4
            or edits.crop_y > 1e-4
            or edits.crop_w < 1.0 - 1e-4
            or edits.crop_h < 1.0 - 1e-4
        )

    @staticmethod
    def _orient_linear(arr: np.ndarray, edits: EditParams) -> np.ndarray:
        img = np.fliplr(arr) if edits.flip_h else arr
        steps90 = (edits.rotate_90 // 90) % 4
        if steps90:
            img = np.rot90(img, k=-steps90)
        return img

    @staticmethod
    def _inscribed_rect_dims(W: int, H: int, rotate_deg: float) -> tuple[int, int, int, int]:
        if abs(rotate_deg) <= 0.05:
            return 0, 0, W, H
        theta = abs(math.radians(rotate_deg))
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        k = min(W / (W * cos_t + H * sin_t), H / (W * sin_t + H * cos_t))
        in_w = max(8, int(round(W * k)))
        in_h = max(8, int(round(H * k)))
        left_in = (W - in_w) // 2
        top_in = (H - in_h) // 2
        return left_in, top_in, in_w, in_h

    @staticmethod
    def _downsample_u8_max_edge(arr_u8: np.ndarray, max_edge: int) -> np.ndarray:
        h, w, _ = arr_u8.shape
        longest = max(h, w)
        if longest <= max_edge:
            return arr_u8
        scale = max_edge / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return np.ascontiguousarray(
            cv2.resize(arr_u8, (new_w, new_h), interpolation=cv2.INTER_AREA),
            dtype=np.uint8,
        )

    def _render_native_region(
        self,
        lkey: str,
        full_lin: np.ndarray,
        edits: EditParams,
        noise_sigma: float | None,
        nx0: float,
        ny0: float,
        nx1: float,
        ny1: float,
        *,
        apply_crop_bounds: bool = True,
    ) -> tuple[np.ndarray, tuple[float, float, float, float], tuple[int, int]]:
        """Render exact native-resolution region from oriented full_lin with halo padding."""
        oriented = self._orient_linear(full_lin, edits)
        H_o, W_o, _ = oriented.shape
        has_angle = abs(edits.rotate_deg) > 0.05
        left_in, top_in, in_w, in_h = self._inscribed_rect_dims(W_o, H_o, edits.rotate_deg)

        if apply_crop_bounds and self._has_crop_box(edits):
            cx0 = max(0, min(in_w - 8, int(round(edits.crop_x * in_w))))
            cy0 = max(0, min(in_h - 8, int(round(edits.crop_y * in_h))))
            cx1 = max(cx0 + 8, min(in_w, int(round((edits.crop_x + edits.crop_w) * in_w))))
            cy1 = max(cy0 + 8, min(in_h, int(round((edits.crop_y + edits.crop_h) * in_h))))
        else:
            cx0, cy0, cx1, cy1 = 0, 0, in_w, in_h

        crop_w = max(8, cx1 - cx0)
        crop_h = max(8, cy1 - cy0)
        # Pixel coordinates in final cropped (post-rotation) space
        fx0 = max(0, min(crop_w - 1, int(math.floor(nx0 * crop_w))))
        fy0 = max(0, min(crop_h - 1, int(math.floor(ny0 * crop_h))))
        fx1 = max(fx0 + 1, min(crop_w, int(math.ceil(nx1 * crop_w))))
        fy1 = max(fy0 + 1, min(crop_h, int(math.ceil(ny1 * crop_h))))

        # Pixel coordinates in uncropped inscribed space
        ix0, iy0 = cx0 + fx0, cy0 + fy0
        ix1, iy1 = cx0 + fx1, cy0 + fy1
        needs_wide_halo = (
            edits.bloom > 1e-3
            or edits.halation > 1e-3
            or abs(edits.clarity) > 1e-3
            or edits.chroma_nr > 1e-3
            or edits.luma_nr > 1e-3
        )
        halo_px = ROI_HALO_PX if needs_wide_halo else 24

        if not has_angle:
            rx0, ry0, rx1, ry1 = ix0, iy0, ix1, iy1
            px0 = max(0, rx0 - halo_px)
            py0 = max(0, ry0 - halo_px)
            px1 = min(W_o, rx1 + halo_px)
            py1 = min(H_o, ry1 + halo_px)
            padded_lin = np.ascontiguousarray(oriented[py0:py1, px0:px1], dtype=np.float32)
            oidn_patch = (
                self._ensure_roi_oidn(lkey, padded_lin, (px0, py0, px1, py1))
                if (edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3)
                else None
            )
            uv_box = (px0 / float(W_o), py0 / float(H_o), px1 / float(W_o), py1 / float(H_o))
            no_geo_edits = edits.model_copy(
                update={
                    "rotate_90": 0,
                    "flip_h": False,
                    "rotate_deg": 0.0,
                    "crop_x": 0.0,
                    "crop_y": 0.0,
                    "crop_w": 1.0,
                    "crop_h": 1.0,
                }
            )
            rendered_pad = render_photo(
                padded_lin,
                edits=no_geo_edits,
                is_proxy=False,
                apply_crop=False,
                oidn_linear=oidn_patch,
                ref_width=W_o,
                uv_box=uv_box,
                noise_sigma=noise_sigma,
            )
            tile = np.ascontiguousarray(
                rendered_pad[ry0 - py0 : ry1 - py0, rx0 - px0 : rx1 - px0],
                dtype=np.uint8,
            )
        else:
            # Map rotated ROI corners back into unrotated oriented space
            ang = math.radians(-edits.rotate_deg)
            cos_a, sin_a = math.cos(ang), math.sin(ang)
            ocx, ocy = W_o * 0.5, H_o * 0.5
            pts_x: list[float] = []
            pts_y: list[float] = []
            for sx in (left_in + ix0, left_in + ix1):
                for sy in (top_in + iy0, top_in + iy1):
                    dx, dy = sx - ocx, sy - ocy
                    # Inverse of PIL rotate(-rotate_deg) (CCW by -rotate_deg => inverse is CW by -rotate_deg => -ang)
                    ux = ocx + dx * cos_a - dy * sin_a
                    uy = ocy + dx * sin_a + dy * cos_a
                    pts_x.append(ux)
                    pts_y.append(uy)
            px0 = max(0, int(math.floor(min(pts_x))) - halo_px)
            py0 = max(0, int(math.floor(min(pts_y))) - halo_px)
            px1 = min(W_o, int(math.ceil(max(pts_x))) + halo_px)
            py1 = min(H_o, int(math.ceil(max(pts_y))) + halo_px)
            padded_lin = np.ascontiguousarray(oriented[py0:py1, px0:px1], dtype=np.float32)
            oidn_patch = (
                self._ensure_roi_oidn(lkey, padded_lin, (px0, py0, px1, py1))
                if (edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3)
                else None
            )
            uv_box = (px0 / float(W_o), py0 / float(H_o), px1 / float(W_o), py1 / float(H_o))
            no_geo_edits = edits.model_copy(
                update={
                    "rotate_90": 0,
                    "flip_h": False,
                    "rotate_deg": 0.0,
                    "crop_x": 0.0,
                    "crop_y": 0.0,
                    "crop_w": 1.0,
                    "crop_h": 1.0,
                }
            )
            rendered_pad = render_photo(
                padded_lin,
                edits=no_geo_edits,
                is_proxy=False,
                apply_crop=False,
                oidn_linear=oidn_patch,
                ref_width=W_o,
                uv_box=uv_box,
                noise_sigma=noise_sigma,
            )
            # Warp padded patch into destination ROI coords cleanly with bicubic interpolation
            # M maps patch coord (u, v) -> destination (dx, dy) matching PIL rotate(-rotate_deg) around (ocx, ocy)
            rot_m = cv2.getRotationMatrix2D((ocx - px0, ocy - py0), -edits.rotate_deg, 1.0)
            rot_m[0, 2] -= (left_in + ix0 - px0)
            rot_m[1, 2] -= (top_in + iy0 - py0)
            tw, th = max(1, ix1 - ix0), max(1, iy1 - iy0)
            tile = np.ascontiguousarray(
                cv2.warpAffine(
                    rendered_pad,
                    rot_m,
                    (tw, th),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                ),
                dtype=np.uint8,
            )

        actual_box = (
            fx0 / float(crop_w),
            fy0 / float(crop_h),
            fx1 / float(crop_w),
            fy1 / float(crop_h),
        )
        return tile, actual_box, (int(tile.shape[1]), int(tile.shape[0]))

    def _is_photo_decoded(self, path: Path, cache_dir: Path | None = None) -> bool:
        target_cache = cache_dir or self.cache_dir
        cdir = target_cache / path.stem
        return all(
            (cdir / fname).exists()
            for fname in (CACHE_VERSION_MARKER, "proxy.npy", "telemetry.json", "original.jpg", "thumb.jpg")
        )

    def get_photo_payload(self, path: Path, *, ensure_decoded: bool = False) -> dict:
        """Return photo telemetry & state; avoid heavy RAW decoding on list unless cached."""
        cdir = self.cache_dir / path.stem
        is_cached = self._is_photo_decoded(path)
        if ensure_decoded or is_cached:
            _, tel = self._ensure_cached(path, foreground=ensure_decoded)
            if ensure_decoded:
                self._warm_active_full_async(path)
            state = self.load_state(path)
            acc_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=False)
            mod_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=True)
            return {
                "name": path.name,
                "stem": path.stem,
                "cached": True,
                "telemetry": tel.model_dump(),
                "recommended_nr": {
                    "accurate": {"chroma_nr": acc_nr[0], "luma_nr": acc_nr[1]},
                    "modern": {"chroma_nr": mod_nr[0], "luma_nr": mod_nr[1]},
                },
                "state": state.model_dump(),
            }

        state_path = cdir / "state.json"
        if state_path.exists():
            state = self.load_state(path)
        else:
            state = PhotoState()
        return {
            "name": path.name,
            "stem": path.stem,
            "cached": False,
            "telemetry": None,
            "recommended_nr": None,
            "state": state.model_dump(),
        }

    def _ensure_cached(
        self,
        path: Path,
        *,
        force_reanalyze: bool = False,
        cache_dir: Path | None = None,
        foreground: bool = True,
    ) -> tuple[np.ndarray, SceneTelemetry]:
        """Decode RAW into cached 1280px linear proxy, original preview, thumb, and telemetry."""
        target_cache = cache_dir or self.cache_dir
        cdir = self._photo_cache_dir(path, target_cache)
        proxy_path = cdir / "proxy.npy"
        tel_path = cdir / "telemetry.json"
        orig_path = cdir / "original.jpg"
        thumb_path = cdir / "thumb.jpg"
        v3_marker = cdir / ".cache_v3_dht"
        v4_marker = cdir / CACHE_VERSION_MARKER
        lkey = self._lru_key(path, target_cache)

        # Promote undecoded foreground requests ahead of background warming immediately
        promoted = foreground and (force_reanalyze or not self._is_photo_decoded(path, target_cache))
        if promoted:
            with self._bg_lock:
                self._fg_decodes += 1
        try:
            with self._get_lock(path, target_cache):
                if (
                    not force_reanalyze
                    and v4_marker.exists()
                    and proxy_path.exists()
                    and tel_path.exists()
                    and orig_path.exists()
                    and thumb_path.exists()
                ):
                    with self._lru_lock:
                        if lkey in self._proxy_lru:
                            self._proxy_lru.move_to_end(lkey)
                            proxy = self._proxy_lru[lkey]
                        else:
                            proxy = np.load(proxy_path)
                            if target_cache == self.cache_dir:
                                self._proxy_lru[lkey] = proxy
                                if len(self._proxy_lru) > PROXY_LRU_LIMIT:
                                    self._proxy_lru.popitem(last=False)
                    tel = SceneTelemetry.model_validate_json(tel_path.read_text(encoding="utf-8"))
                    return proxy, tel

                with self._decode_sem:
                    frame = load_linear_frame(path)
                    tel = extract_telemetry(frame)
                    proxy = downsample_proxy(frame.linear_rec2020, max_edge=PREVIEW_MAX_EDGE)
                    neutral_u8 = linear_rec2020_to_srgb_uint8(proxy)

                    np.save(proxy_path, proxy)
                    tel_path.write_text(tel.model_dump_json(indent=2), encoding="utf-8")

                    orig_im = Image.fromarray(neutral_u8)
                    orig_im.save(orig_path, format="JPEG", quality=92)
                    thumb_im = orig_im.copy()
                    thumb_im.thumbnail((280, 280), Image.Resampling.LANCZOS)
                    thumb_im.save(thumb_path, format="JPEG", quality=82)

                    # Keep freshly decoded full-res linear buffer hot for active foreground photo
                    if foreground and target_cache == self.cache_dir:
                        self._store_active_full(
                            lkey, np.ascontiguousarray(frame.linear_rec2020, dtype=np.float32)
                        )

                    # Clear stale artifacts whenever RAW decode cache upgrades or re-decodes
                    for stale in (cdir / "proxy_oidn.npy", cdir / "edited.jpg", cdir / "thumb_edited.jpg"):
                        if stale.exists():
                            stale.unlink()
                    with self._lru_lock:
                        self._oidn_lru.pop(lkey, None)

                    if not v3_marker.exists() and not v4_marker.exists():
                        state_path = cdir / "state.json"
                        if state_path.exists():
                            st = self.load_state(path, target_cache)
                            spec = get_stock_spec(st.edits.stock_id)
                            st.edits.halation = spec.default_halation
                            st.edits.halation_threshold = spec.default_halation_thresh
                            st.edits.halation_spread = spec.default_halation_spread
                            self.save_state(path, st, target_cache)
                        v3_marker.write_text("3", encoding="utf-8")
                    v4_marker.write_text("4", encoding="utf-8")
        finally:
            if promoted:
                with self._bg_lock:
                    self._fg_decodes = max(0, self._fg_decodes - 1)
                    self._bg_cond.notify_all()

        if target_cache == self.cache_dir:
            with self._lru_lock:
                self._proxy_lru[lkey] = proxy
                self._proxy_lru.move_to_end(lkey)
                if len(self._proxy_lru) > PROXY_LRU_LIMIT:
                    self._proxy_lru.popitem(last=False)
        return proxy, tel

    def _preview_max_edge(self) -> int:
        quality = self.get_settings().preview_quality
        return PREVIEW_QUALITY_EDGES.get(quality, PREVIEW_MAX_EDGE)

    def _ensure_oidn_proxy(
        self,
        path: Path,
        proxy: np.ndarray,
        *,
        cache_dir: Path | None = None,
        target_hw: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Lazily compute and cache the 2x2 subgrid Metal OIDN base proxy once per RAW."""
        target_cache = cache_dir or self.cache_dir
        cdir = self._photo_cache_dir(path, target_cache)
        oidn_path = cdir / "proxy_oidn.npy"
        lkey = self._lru_key(path, target_cache)
        proxy_hw = (int(proxy.shape[0]), int(proxy.shape[1]))
        oidn_proxy: np.ndarray | None = None
        with self._get_lock(path, target_cache):
            with self._lru_lock:
                cached = self._oidn_lru.get(lkey)
                if cached is not None and (int(cached.shape[0]), int(cached.shape[1])) == proxy_hw:
                    self._oidn_lru.move_to_end(lkey)
                    oidn_proxy = cached
            if oidn_proxy is None and oidn_path.exists():
                loaded = np.load(oidn_path)
                if (int(loaded.shape[0]), int(loaded.shape[1])) == proxy_hw:
                    oidn_proxy = loaded
            if oidn_proxy is None:
                oidn_proxy = run_oidn_subgrid(proxy, is_proxy=True)
                np.save(oidn_path, oidn_proxy)
            if target_cache == self.cache_dir:
                with self._lru_lock:
                    self._oidn_lru[lkey] = oidn_proxy
                    self._oidn_lru.move_to_end(lkey)
                    if len(self._oidn_lru) > 8:
                        self._oidn_lru.popitem(last=False)
        if target_hw is not None and (int(oidn_proxy.shape[0]), int(oidn_proxy.shape[1])) != target_hw:
            th, tw = target_hw
            return np.ascontiguousarray(
                cv2.resize(oidn_proxy, (tw, th), interpolation=cv2.INTER_AREA),
                dtype=np.float32,
            )
        return oidn_proxy

    def load_state(self, path: Path, cache_dir: Path | None = None) -> PhotoState:
        """Load PhotoState cleanly, resetting legacy grain/AI schemas to clean defaults."""
        target_cache = cache_dir or self.cache_dir
        cdir = self._photo_cache_dir(path, target_cache)
        state_path = cdir / "state.json"
        if state_path.exists():
            try:
                raw_obj = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(raw_obj, dict) and "edits" in raw_obj:
                    st = PhotoState.model_validate(raw_obj)
                    st.edits = EditParams.sanitize(st.edits.model_dump())
                    return st
                # Clean migration away from legacy grain/AI state schema
                stock_id = raw_obj.get("stock_id", "neutral") if isinstance(raw_obj, dict) else "neutral"
                if stock_id not in STOCK_SPECS:
                    stock_id = "neutral"
                st = PhotoState(edits=EditParams(stock_id=stock_id))
                state_path.write_text(st.model_dump_json(indent=2), encoding="utf-8")
                # Remove stale AI/grain edited preview so clean version renders freshly
                edited_path = cdir / "edited.jpg"
                if edited_path.exists():
                    edited_path.unlink()
                return st
            except Exception:
                pass

        st = PhotoState()
        state_path.write_text(st.model_dump_json(indent=2), encoding="utf-8")
        return st

    def save_state(self, path: Path, state: PhotoState, cache_dir: Path | None = None) -> None:
        cdir = self._photo_cache_dir(path, cache_dir)
        (cdir / "state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")

    def render_edited_proxy(
        self,
        path: Path,
        state: PhotoState,
        *,
        persist: bool = True,
        apply_crop: bool = True,
        cache_dir: Path | None = None,
        foreground: bool = True,
    ) -> bytes:
        target_cache = cache_dir or self.cache_dir
        lkey = self._lru_key(path, target_cache)
        with self._get_lock(path, target_cache):
            proxy, tel = self._ensure_cached(path, cache_dir=target_cache, foreground=foreground)
            target_edge = self._preview_max_edge()
            use_full_crop = apply_crop and self._has_crop_box(state.edits)
            t0 = time.perf_counter()
            if use_full_crop:
                full_lin = self._ensure_full_linear(path, cache_dir=target_cache, foreground=foreground)
                cropped_u8, _, _ = self._render_native_region(
                    lkey,
                    full_lin,
                    state.edits,
                    tel.noise_sigma,
                    0.0,
                    0.0,
                    1.0,
                    1.0,
                    apply_crop_bounds=True,
                )
                edited_u8 = self._downsample_u8_max_edge(cropped_u8, target_edge)
            else:
                cur_edge = max(int(proxy.shape[0]), int(proxy.shape[1]))
                if target_edge > cur_edge and max(tel.width, tel.height) > cur_edge:
                    # Lazily upgrade this single cached proxy without invalidating the folder cache.
                    full_lin = self._ensure_full_linear(path, cache_dir=target_cache, foreground=foreground)
                    proxy = downsample_proxy(full_lin, max_edge=target_edge)
                    cdir = self._photo_cache_dir(path, target_cache)
                    np.save(cdir / "proxy.npy", proxy)
                    Image.fromarray(linear_rec2020_to_srgb_uint8(proxy)).save(
                        cdir / "original.jpg", format="JPEG", quality=92
                    )
                    stale_oidn = cdir / "proxy_oidn.npy"
                    if stale_oidn.exists():
                        stale_oidn.unlink()
                    with self._lru_lock:
                        self._oidn_lru.pop(lkey, None)
                        if target_cache == self.cache_dir:
                            self._proxy_lru[lkey] = proxy
                            self._proxy_lru.move_to_end(lkey)
                            if len(self._proxy_lru) > PROXY_LRU_LIMIT:
                                self._proxy_lru.popitem(last=False)
                    cur_edge = max(int(proxy.shape[0]), int(proxy.shape[1]))
                render_proxy = (
                    downsample_proxy(proxy, max_edge=target_edge)
                    if cur_edge > target_edge
                    else proxy
                )
                oidn_proxy = None
                if state.edits.chroma_nr > 1e-3 or state.edits.luma_nr > 1e-3:
                    target_hw = (int(render_proxy.shape[0]), int(render_proxy.shape[1]))
                    oidn_proxy = self._ensure_oidn_proxy(
                        path, proxy, cache_dir=target_cache, target_hw=target_hw
                    )
                edited_u8 = render_photo(
                    render_proxy,
                    edits=state.edits,
                    is_proxy=True,
                    apply_crop=apply_crop,
                    oidn_linear=oidn_proxy,
                )
            state.last_render_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            buf = io.BytesIO()
            edited_im = Image.fromarray(edited_u8)
            edited_im.save(buf, format="JPEG", quality=92)
            jpg_bytes = buf.getvalue()

            if persist and apply_crop:
                cdir = self._photo_cache_dir(path, target_cache)
                (cdir / "edited.jpg").write_bytes(jpg_bytes)
                thumb_im = edited_im.copy()
                thumb_im.thumbnail((240, 240), Image.Resampling.LANCZOS)
                thumb_im.save(cdir / "thumb_edited.jpg", format="JPEG", quality=80)
                self.save_state(path, state, target_cache)
            return jpg_bytes

    def render_roi_jpeg(
        self,
        path: Path,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        *,
        max_edge: int = ROI_MAX_OUT_EDGE,
    ) -> tuple[bytes, tuple[float, float, float, float], tuple[int, int], float]:
        """Render a native 1:1 viewport Region-of-Interest tile matching full-res export math."""
        lkey = self._lru_key(path, self.cache_dir)
        nx0 = max(0.0, min(0.999, float(x0)))
        ny0 = max(0.0, min(0.999, float(y0)))
        nx1 = max(nx0 + 0.001, min(1.0, float(x1)))
        ny1 = max(ny0 + 0.001, min(1.0, float(y1)))
        with self._bg_lock:
            self._fg_decodes += 1
        try:
            with self._get_lock(path, self.cache_dir):
                _, tel = self._ensure_cached(path, foreground=True)
                full_lin = self._ensure_full_linear(path, foreground=True)
                state = self.load_state(path)
                t0 = time.perf_counter()
                tile_u8, actual_box, native_dims = self._render_native_region(
                    lkey,
                    full_lin,
                    state.edits,
                    tel.noise_sigma,
                    nx0,
                    ny0,
                    nx1,
                    ny1,
                    apply_crop_bounds=True,
                )
                out_u8 = self._downsample_u8_max_edge(tile_u8, min(max_edge, ROI_MAX_OUT_EDGE))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                buf = io.BytesIO()
                Image.fromarray(out_u8).save(buf, format="JPEG", quality=94)
                return buf.getvalue(), actual_box, native_dims, elapsed_ms
        finally:
            with self._bg_lock:
                self._fg_decodes = max(0, self._fg_decodes - 1)
                self._bg_cond.notify_all()

    def get_edited_bytes(self, path: Path, *, uncropped: bool = False) -> bytes:
        if uncropped:
            state = self.load_state(path)
            return self.render_edited_proxy(path, state, persist=False, apply_crop=False)
        edited_path = self._photo_cache_dir(path) / "edited.jpg"
        if edited_path.exists():
            return edited_path.read_bytes()
        state = self.load_state(path)
        return self.render_edited_proxy(path, state)

    def reset_photo(self, path: Path, *, preserve_mark: bool = True) -> PhotoState:
        with self._get_lock(path):
            prev = self.load_state(path) if preserve_mark else None
            state = PhotoState(
                edits=EditParams(),
                marked_for_export=bool(prev.marked_for_export) if prev else False,
            )
            self.render_edited_proxy(path, state)
            return state

    def reset_all(self) -> int:
        files = self.list_raw_files()
        for p in files:
            self.reset_photo(p, preserve_mark=False)
        return len(files)

    def stop_background_warm(self) -> None:
        with self._bg_lock:
            self._bg_gen += 1
            self._bg_active = False
            self._bg_folder = None
            self._bg_total = 0
            self._bg_current = None
            self._bg_cond.notify_all()

    def _start_background_warm(self, resolved_dir: Path, target_cache: Path) -> None:
        files = list_supported_images(resolved_dir)
        all_ready = all(
            self._is_photo_decoded(p, target_cache) and (target_cache / p.stem / "edited.jpg").exists()
            for p in files
        )
        with self._bg_lock:
            self._bg_gen += 1
            gen = self._bg_gen
            self._bg_folder = str(resolved_dir)
            self._bg_total = len(files)
            self._bg_current = None
            self._bg_active = bool(files) and not all_ready
            self._bg_cond.notify_all()
            if not self._bg_active:
                return
            t = threading.Thread(
                target=self._background_warm_worker,
                args=(gen, resolved_dir, target_cache, files),
                name=f"bromide-bg-warm-{gen}",
                daemon=True,
            )
            self._bg_thread = t
        t.start()

    def _background_warm_worker(
        self, gen: int, folder: Path, cache_dir: Path, files: list[Path]
    ) -> None:
        try:
            for path in files:
                with self._bg_lock:
                    while self._fg_decodes > 0 and self._bg_gen == gen:
                        self._bg_cond.wait(timeout=0.25)
                    if self._bg_gen != gen:
                        return
                    self._bg_current = path.name

                try:
                    if not self._is_photo_decoded(path, cache_dir):
                        self._ensure_cached(path, cache_dir=cache_dir, foreground=False)

                    with self._bg_lock:
                        while self._fg_decodes > 0 and self._bg_gen == gen:
                            self._bg_cond.wait(timeout=0.25)
                        if self._bg_gen != gen:
                            return

                    edited_path = self._photo_cache_dir(path, cache_dir) / "edited.jpg"
                    if not edited_path.exists():
                        state = self.load_state(path, cache_dir)
                        self.render_edited_proxy(path, state, cache_dir=cache_dir, foreground=False)
                except Exception as exc:
                    # Keep background warm moving across remaining files if one RAW fails
                    logger.warning("Background warm skipped %s: %s", path.name, exc)
        finally:
            with self._bg_lock:
                if self._bg_gen == gen:
                    self._bg_active = False
                    self._bg_current = None

    def get_warm_status(self) -> dict:
        with self._bg_lock:
            gen = self._bg_gen
            active = self._bg_active
            folder = self._bg_folder
            total = self._bg_total
            current = self._bg_current
        files = self.list_raw_files()
        decoded_names = [p.name for p in files if self._is_photo_decoded(p)]
        return {
            "active": active,
            "folder": folder,
            "total": len(files) if folder and self.raw_dir and folder == str(self.raw_dir) else total,
            "done": len(decoded_names),
            "current": current,
            "cached_names": decoded_names,
            "gen": gen,
        }

    def warm_all(self) -> None:
        self.stop_background_warm()
        for path in self.list_raw_files():
            self._ensure_cached(path)
            state = self.load_state(path)
            edited_path = self._photo_cache_dir(path) / "edited.jpg"
            if not edited_path.exists():
                self.render_edited_proxy(path, state)


def create_app(
    raw_dir: Path | None = None,
    export_dir: Path = Path("out/ui"),
    cache_dir: Path = Path(".cache/ui"),
) -> FastAPI:
    """Create the BromideLab RAW + Film Simulation Darkroom app."""
    svc = WorkbenchService(
        raw_dir=raw_dir,
        export_dir=export_dir,
        cache_dir=cache_dir,
    )
    app = FastAPI(title="BromideLab · Film Simulation Darkroom")
    app.state.svc = svc

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(exc).__name__}: {exc}"},
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(
            (STATIC_DIR / "index.html").read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/static/{asset_name}")
    def get_static_asset(asset_name: str) -> FileResponse:
        if "/" in asset_name or "\\" in asset_name or asset_name not in ("styles.css", "app.js"):
            raise HTTPException(status_code=404, detail="Asset not found")
        media = "text/css" if asset_name.endswith(".css") else "application/javascript"
        return FileResponse(
            STATIC_DIR / asset_name,
            media_type=media,
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/config")
    def get_config() -> Response:
        payload = {
            "raw_dir": str(svc.raw_dir) if svc.raw_dir else None,
            "project_name": (svc.raw_dir.name or str(svc.raw_dir)) if svc.raw_dir else None,
            "export_dir": str(svc.export_dir),
            "hsl_bands": list(HSL_BANDS),
            "default_edits": EditParams().model_dump(),
            "stocks": [s.model_dump() for s in STOCK_SPECS.values()],
            "settings": svc.get_settings().model_dump(),
            "themes": svc.list_themes(),
            "custom_themes_dir": str(svc.custom_themes_dir),
        }
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/settings")
    def get_settings() -> Response:
        payload = {"settings": svc.get_settings().model_dump()}
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/settings")
    def update_settings(patch: dict[str, Any]) -> dict:
        updated = svc.update_settings(patch)
        return {"settings": updated.model_dump()}

    @app.post("/api/settings/reset")
    def reset_settings() -> dict:
        defaults = svc.reset_settings()
        return {"settings": defaults.model_dump()}

    @app.get("/api/themes")
    def list_themes() -> Response:
        payload = {
            "themes": svc.list_themes(),
            "custom_themes_dir": str(svc.custom_themes_dir),
        }
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/themes/reload")
    def reload_themes() -> dict:
        return {
            "themes": svc.reload_themes(),
            "custom_themes_dir": str(svc.custom_themes_dir),
        }

    @app.get("/api/projects")
    def list_projects() -> Response:
        payload = {
            "active_path": str(svc.raw_dir) if svc.raw_dir else None,
            "projects": svc.list_projects(),
        }
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/projects/preview")
    def preview_project(
        path: str = Query(...),
        limit: int = Query(default=12, ge=1, le=24),
    ) -> Response:
        payload = svc.preview_project(Path(path), limit=limit)
        return Response(
            content=json.dumps(payload),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/projects/thumb")
    def get_project_thumb(path: str = Query(...), name: str = Query(...)) -> Response:
        data = svc.get_project_thumb_bytes(Path(path), name)
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/api/projects/open")
    def open_project(req: OpenFolderRequest) -> dict:
        svc.switch_folder(Path(req.folder_path))
        return {
            "raw_dir": str(svc.raw_dir),
            "project_name": (svc.raw_dir.name or str(svc.raw_dir)) if svc.raw_dir else None,
            "count": len(svc.list_raw_files()),
        }

    @app.post("/api/projects/remove")
    def remove_recent_project(req: OpenFolderRequest) -> dict:
        cleared_active = svc.remove_project(req.folder_path)
        return {
            "removed": True,
            "cleared_active": cleared_active,
            "projects": svc.list_projects(),
        }

    @app.get("/api/warm-status")
    def get_warm_status() -> Response:
        return Response(
            content=json.dumps(svc.get_warm_status()),
            media_type="application/json",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/photos")
    def list_photos() -> list[dict]:
        return [svc.get_photo_payload(p, ensure_decoded=False) for p in svc.list_raw_files()]

    @app.get("/api/photos/{name}/info")
    def get_photo_info(name: str) -> dict:
        p = svc.resolve_photo(name)
        return svc.get_photo_payload(p, ensure_decoded=True)

    @app.post("/api/folder/pick")
    def pick_folder_macos(open_now: bool = Query(default=True)) -> dict:
        try:
            chosen = subprocess.check_output(
                [
                    "osascript",
                    "-e",
                    'POSIX path of (choose folder with prompt "Select Project Folder (Folder of Images)")',
                ],
                text=True,
                stderr=subprocess.PIPE,
                timeout=120.0,
            ).strip()
        except subprocess.CalledProcessError:
            return {"cancelled": True}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Folder picker failed: {exc}")

        if not chosen:
            return {"cancelled": True}
        resolved = str(Path(chosen).expanduser().resolve())
        if open_now:
            svc.switch_folder(Path(resolved))
            return {
                "cancelled": False,
                "folder_path": resolved,
                "raw_dir": str(svc.raw_dir),
                "count": len(svc.list_raw_files()),
            }
        return {"cancelled": False, "folder_path": resolved}

    @app.post("/api/folder/open")
    def open_folder_path(req: OpenFolderRequest) -> dict:
        svc.switch_folder(Path(req.folder_path))
        return {"raw_dir": str(svc.raw_dir), "count": len(svc.list_raw_files())}

    @app.post("/api/reset-all")
    def reset_all_photos() -> dict:
        return {"reset_count": svc.reset_all()}

    @app.get("/api/photos/{name}/thumb")
    def get_thumb(name: str) -> Response:
        p = svc.resolve_photo(name)
        assert svc.raw_dir is not None
        return Response(
            content=svc.get_project_thumb_bytes(svc.raw_dir, p.name),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/photos/{name}/original")
    def get_original(name: str, match: int = Query(default=0)) -> Response:
        p = svc.resolve_photo(name)
        svc._ensure_cached(p)
        orig_bytes = (svc._photo_cache_dir(p) / "original.jpg").read_bytes()
        if match:
            state = svc.load_state(p)
            orig_u8 = np.asarray(Image.open(io.BytesIO(orig_bytes)).convert("RGB"), dtype=np.uint8)
            aligned = apply_geometry(orig_u8, state.edits)
            buf = io.BytesIO()
            Image.fromarray(aligned).save(buf, format="JPEG", quality=92)
            orig_bytes = buf.getvalue()
        return Response(
            content=orig_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/photos/{name}/edited")
    def get_edited(name: str, uncropped: int = Query(default=0)) -> Response:
        p = svc.resolve_photo(name)
        data = svc.get_edited_bytes(p, uncropped=bool(uncropped))
        return Response(
            content=data,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/photos/{name}/roi")
    def get_roi(
        name: str,
        x0: float = Query(..., ge=0.0, le=1.0),
        y0: float = Query(..., ge=0.0, le=1.0),
        x1: float = Query(..., ge=0.0, le=1.0),
        y1: float = Query(..., ge=0.0, le=1.0),
        max_edge: int = Query(default=ROI_MAX_OUT_EDGE, ge=256, le=2560),
    ) -> Response:
        p = svc.resolve_photo(name)
        jpg_bytes, (ax0, ay0, ax1, ay1), (nw, nh), elapsed_ms = svc.render_roi_jpeg(
            p, x0, y0, x1, y1, max_edge=max_edge
        )
        return Response(
            content=jpg_bytes,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store",
                "X-ROI-Box": f"{ax0:.6f},{ay0:.6f},{ax1:.6f},{ay1:.6f}",
                "X-ROI-Native-Dims": f"{nw}x{nh}",
                "X-ROI-Render-Ms": f"{elapsed_ms:.1f}",
            },
        )

    @app.post("/api/photos/{name}/reanalyze")
    def reanalyze_photo(name: str) -> dict:
        p = svc.resolve_photo(name)
        _, tel = svc._ensure_cached(p, force_reanalyze=True)
        state = svc.load_state(p)
        svc.render_edited_proxy(p, state)
        acc_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=False)
        mod_nr = recommend_nr_for_sigma(tel.noise_sigma, modern_film=True)
        return {
            "telemetry": tel.model_dump(),
            "recommended_nr": {
                "accurate": {"chroma_nr": acc_nr[0], "luma_nr": acc_nr[1]},
                "modern": {"chroma_nr": mod_nr[0], "luma_nr": mod_nr[1]},
            },
            "state": state.model_dump(),
        }

    @app.post("/api/photos/{name}/reset")
    def reset_single_photo(name: str) -> dict:
        p = svc.resolve_photo(name)
        return {"state": svc.reset_photo(p).model_dump()}

    @app.post("/api/photos/{name}/state")
    def update_state(name: str, req: EditParams) -> dict:
        p = svc.resolve_photo(name)
        clean_edits = EditParams.sanitize(req.model_dump())
        with svc._get_lock(p):
            prev = svc.load_state(p)
            state = PhotoState(
                edits=clean_edits,
                exported_file=prev.exported_file,
                marked_for_export=prev.marked_for_export,
            )
            svc.render_edited_proxy(p, state)
        return {"state": state.model_dump()}

    @app.post("/api/photos/{name}/export-mark")
    def set_photo_export_mark(name: str, req: ExportMarkRequest) -> dict:
        p = svc.resolve_photo(name)
        with svc._get_lock(p):
            state = svc.load_state(p)
            state.marked_for_export = bool(req.marked_for_export)
            svc.save_state(p, state)
        return {"state": state.model_dump()}

    @app.post("/api/batch/export-mark")
    def batch_set_export_marks(req: BatchExportMarkRequest) -> dict:
        targets = [svc.resolve_photo(n) for n in req.target_names] if req.target_names else svc.list_raw_files()
        updated = []
        for p in targets:
            with svc._get_lock(p):
                state = svc.load_state(p)
                state.marked_for_export = bool(req.marked_for_export)
                svc.save_state(p, state)
                updated.append({"name": p.name, "state": state.model_dump()})
        return {"count": len(updated), "updated": updated}

    @app.post("/api/batch/apply")
    def batch_apply_edits(req: BatchApplyRequest) -> dict:
        clean_edits = EditParams.sanitize(req.edits.model_dump())
        targets = [svc.resolve_photo(n) for n in req.target_names] if req.target_names else svc.list_raw_files()
        updated = []
        for p in targets:
            with svc._get_lock(p):
                prev = svc.load_state(p)
                # Copy develop/film tweaks cleanly without overwriting another photo's specific crop/orientation
                per_photo = clean_edits.model_copy(
                    update={
                        "rotate_deg": prev.edits.rotate_deg,
                        "rotate_90": prev.edits.rotate_90,
                        "flip_h": prev.edits.flip_h,
                        "crop_x": prev.edits.crop_x,
                        "crop_y": prev.edits.crop_y,
                        "crop_w": prev.edits.crop_w,
                        "crop_h": prev.edits.crop_h,
                        "crop_aspect": prev.edits.crop_aspect,
                    }
                )
                state = PhotoState(
                    edits=per_photo,
                    exported_file=prev.exported_file,
                    marked_for_export=prev.marked_for_export,
                )
                svc.render_edited_proxy(p, state)
                updated.append({"name": p.name, "state": state.model_dump()})
        return {"count": len(updated), "updated": updated}

    @app.post("/api/photos/{name}/export")
    def export_fullres(name: str, req: ExportRequest | None = None) -> dict:
        req = req or ExportRequest()
        p = svc.resolve_photo(name)
        state = svc.load_state(p)
        spec = get_stock_spec(state.edits.stock_id)
        out_root = Path(req.out_dir).expanduser() if req.out_dir else svc.export_dir
        ext = "jpg" if req.format == "jpeg" else ("tif" if req.format == "tiff" else req.format)
        out_path = out_root / f"{p.stem}_{spec.stock_id}.{ext}"

        with svc._bg_lock:
            svc._fg_decodes += 1
        try:
            with svc._export_lock:
                res = process_image(
                    p,
                    out_path,
                    edits=state.edits,
                    fmt=req.format,
                    quality=req.quality,
                    max_edge=req.max_edge,
                )
        except Exception as exc:
            logger.exception("Full-res export failed for %s -> %s: %s", p.name, out_path, exc)
            raise HTTPException(status_code=500, detail=f"{p.name}: {type(exc).__name__}: {exc}") from exc
        finally:
            with svc._bg_lock:
                svc._fg_decodes = max(0, svc._fg_decodes - 1)
                svc._bg_cond.notify_all()

        with svc._get_lock(p):
            state.exported_file = str(out_path)
            svc.save_state(p, state)

        logger.info(
            "Exported %s -> %s (%dx%d, %.2fs)",
            p.name,
            out_path,
            res.width,
            res.height,
            res.elapsed_s,
        )
        return {
            "exported_file": str(out_path),
            "width": res.width,
            "height": res.height,
            "size_mb": round(out_path.stat().st_size / 1e6, 2),
            "elapsed_s": res.elapsed_s,
        }

    return app
