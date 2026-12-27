"""Pixel-blind workbench settings and theme registry with atomic persistence."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
from typing import Any
from uuid import uuid4

from bromidelab.contracts import PREVIEW_QUALITY_EDGES, AppSettings, ThemeSpec

logger = logging.getLogger("bromidelab.settings")

BUILTIN_THEMES_FILE = Path(__file__).resolve().parents[1] / "themes.json"
USER_CONFIG_THEMES_DIR = Path.home() / ".config" / "bromidelab" / "themes"


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via unique sibling temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid4().hex[:8]}"
    tmp_path = path.parent / tmp_name
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    """Atomically serialize JSON payload to disk."""
    atomic_write_text(path, json.dumps(payload, indent=indent, ensure_ascii=False))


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


class SettingsStore:
    """Loads bundled + custom themes and atomically persists AppSettings."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        builtin_themes_file: Path | None = None,
        user_themes_dir: Path | None = None,
        custom_themes_dir: Path | None = None,
    ) -> None:
        self.cache_dir = cache_dir.expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.settings_file = self.cache_dir / "settings.json"
        self.builtin_themes_file = builtin_themes_file or BUILTIN_THEMES_FILE
        self.user_themes_dir = user_themes_dir or USER_CONFIG_THEMES_DIR
        self.custom_themes_dir = custom_themes_dir or (self.cache_dir / "themes")
        self.custom_themes_dir.mkdir(parents=True, exist_ok=True)

        self._themes_lock = threading.Lock()
        self._settings_lock = threading.Lock()
        self._themes: dict[str, ThemeSpec] = {}
        self._cached_settings: AppSettings | None = None
        self._cached_sig: tuple[int, int] | None = None
        self._cached_valid_themes: frozenset[str] | None = None
        self.reload_themes()

    def reload_themes(self) -> list[dict[str, Any]]:
        """Scan bundled themes.json, ~/.config/bromidelab/themes/*.json, and <cache_dir>/themes/*.json."""
        loaded: dict[str, ThemeSpec] = {}
        sources: list[Path] = []
        if self.builtin_themes_file.is_file():
            sources.append(self.builtin_themes_file)
        for theme_dir in (self.user_themes_dir, self.custom_themes_dir):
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
            with self._settings_lock:
                self._cached_settings = None
                self._cached_sig = None
                self._cached_valid_themes = None
            return [spec.model_dump() for spec in self._themes.values()]

    def list_themes(self) -> list[dict[str, Any]]:
        with self._themes_lock:
            return [spec.model_dump() for spec in self._themes.values()]

    def valid_theme_ids(self) -> set[str]:
        with self._themes_lock:
            return set(self._themes.keys())

    def _load_locked(self, valid_themes: set[str]) -> AppSettings:
        if not self.settings_file.exists():
            return AppSettings.sanitize({}, valid_themes=valid_themes)
        try:
            raw = json.loads(self.settings_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return AppSettings.sanitize(raw, valid_themes=valid_themes)
        except Exception as exc:
            logger.warning("Failed to parse %s, using defaults: %s", self.settings_file, exc)
        return AppSettings.sanitize({}, valid_themes=valid_themes)

    def _save_locked(self, settings: AppSettings) -> None:
        atomic_write_text(self.settings_file, settings.model_dump_json(indent=2))

    def _settings_file_sig(self) -> tuple[int, int] | None:
        try:
            st = self.settings_file.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def get_settings(self) -> AppSettings:
        valid_themes = self.valid_theme_ids()
        valid_frozen = frozenset(valid_themes)
        with self._settings_lock:
            sig = self._settings_file_sig()
            if (
                self._cached_settings is not None
                and self._cached_sig == sig
                and self._cached_valid_themes == valid_frozen
            ):
                return self._cached_settings.model_copy(deep=True)
            loaded = self._load_locked(valid_themes)
            self._cached_settings = loaded
            self._cached_sig = sig
            self._cached_valid_themes = valid_frozen
            return loaded.model_copy(deep=True)

    def update_settings(self, patch: dict[str, Any]) -> AppSettings:
        valid_themes = self.valid_theme_ids()
        valid_frozen = frozenset(valid_themes)
        with self._settings_lock:
            merged = self._load_locked(valid_themes).model_dump()
            if isinstance(patch, dict):
                merged.update(patch)
            updated = AppSettings.sanitize(merged, valid_themes=valid_themes)
            self._save_locked(updated)
            self._cached_settings = updated
            self._cached_sig = self._settings_file_sig()
            self._cached_valid_themes = valid_frozen
            return updated.model_copy(deep=True)

    def reset_settings(self) -> AppSettings:
        valid_themes = self.valid_theme_ids()
        valid_frozen = frozenset(valid_themes)
        with self._settings_lock:
            defaults = AppSettings.sanitize({}, valid_themes=valid_themes)
            self._save_locked(defaults)
            self._cached_settings = defaults
            self._cached_sig = self._settings_file_sig()
            self._cached_valid_themes = valid_frozen
            return defaults.model_copy(deep=True)

    def preview_quality_edge(self, settings: AppSettings | None = None) -> int:
        active = settings if settings is not None else self.get_settings()
        return PREVIEW_QUALITY_EDGES.get(active.preview_quality, PREVIEW_QUALITY_EDGES["medium"])
