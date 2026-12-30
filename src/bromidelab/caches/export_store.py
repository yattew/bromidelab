"""Pixel-blind dedicated store for full-resolution exported artifacts.

Exports live outside the LRU preview cache and are NEVER evicted by preview churn.

STRICT INVARIANT: This module MUST NOT import numpy, cv2, PIL, rawpy, pyoidn,
scipy, colour, bromidelab.adapters, or bromidelab.pipeline.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import threading
from typing import Any

_FMT_TO_EXT: dict[str, str] = {
    "jpeg": "jpg",
    "jpg": "jpg",
    "png": "png",
    "tiff": "tiff",
    "tif": "tiff",
    "webp": "webp",
}
_BAD_CHARS_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_FORBIDDEN_EXPORT_ROOTS: frozenset[Path] = frozenset(
    Path(p)
    for p in (
        "/",
        "/System",
        "/usr",
        "/bin",
        "/sbin",
        "/etc",
        "/Library",
        "/private/etc",
        "/private/var",
        "/var",
    )
)
_FORBIDDEN_EXPORT_TREES: tuple[Path, ...] = tuple(
    Path(p)
    for p in (
        "/System",
        "/usr",
        "/bin",
        "/sbin",
        "/etc",
        "/Library",
        "/private/etc",
        "/private/var/db",
        "/private/var/log",
        "/var/db",
        "/var/log",
        "/dev",
        "/proc",
        "/sys",
        "/boot",
    )
)


def _is_forbidden_export_dir(target_dir: Path) -> bool:
    if target_dir.parent == target_dir:
        return True
    if os.name == "nt":
        norm_target = os.path.normcase(str(target_dir))
        win_roots = (
            os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows",
            os.environ.get("ProgramFiles") or r"C:\Program Files",
            os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)",
            os.environ.get("ProgramData") or r"C:\ProgramData",
        )
        for raw in win_roots:
            try:
                norm_root = os.path.normcase(str(Path(raw).resolve())).rstrip("\\/")
            except OSError:
                norm_root = os.path.normcase(raw).rstrip("\\/")
            if norm_target == norm_root or norm_target.startswith(norm_root + os.sep):
                return True
        return False
    return (
        target_dir in _FORBIDDEN_EXPORT_ROOTS
        or target_dir in _FORBIDDEN_EXPORT_TREES
        or any(root in target_dir.parents for root in _FORBIDDEN_EXPORT_TREES)
    )


def _normalize_ext(fmt: str) -> str:
    cleaned = fmt.strip().lower().lstrip(".")
    ext = _FMT_TO_EXT.get(cleaned)
    if ext is None:
        raise ValueError(f"Unsupported export format: {fmt!r}")
    return ext


def _sanitize_component(raw: str, fallback: str, max_len: int = 96) -> str:
    # Strip any directory segments first so callers cannot escape target_dir.
    base = os.path.basename(raw.replace("\\", "/"))
    cleaned = _BAD_CHARS_RE.sub("_", base).strip(" ._")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.replace("..", "_")
    if not cleaned:
        cleaned = fallback
    return cleaned[:max_len].rstrip(" ._") or fallback


from bromidelab.fs_utils import atomic_write_json as _fs_atomic_write_json


def _atomic_write_json(dest: Path, obj: Any) -> None:
    _fs_atomic_write_json(dest, obj, indent=None, hidden_tmp=False)


class ExportOutputStore:
    """Collision-safe destination resolver and metadata ledger for full-res exports."""

    def __init__(self, default_dir: Path, state_dir: Path | None = None) -> None:
        self.default_dir = Path(default_dir).expanduser()
        self._index_path = (Path(state_dir) / "exports.json") if state_dir is not None else None
        self._lock = threading.Lock()
        self._exports: dict[str, dict[str, Any]] = {}
        self._reserved: set[str] = set()
        if self._index_path is not None and self._index_path.is_file():
            self._load_index()

    def resolve_destination(
        self,
        stem: str,
        stock_id: str,
        fmt: str,
        out_dir: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Return a collision-safe export path and reserve it against concurrent exports."""
        safe_stem = _sanitize_component(stem, "export", max_len=120)
        safe_stock = _sanitize_component(stock_id, "stock", max_len=48)
        ext = _normalize_ext(fmt)
        if out_dir is None:
            target_dir = self.default_dir.expanduser().resolve()
        else:
            cleaned_out_dir = out_dir.strip()
            if not cleaned_out_dir:
                raise ValueError("Export directory must not be empty or whitespace-only")
            target_dir = Path(cleaned_out_dir).expanduser().resolve()

        if _is_forbidden_export_dir(target_dir):
            raise ValueError(f"Refusing to export into system directory: {target_dir}")
        if target_dir.exists() and not target_dir.is_dir():
            raise ValueError(f"Export destination is not a directory: {target_dir}")
        target_dir.mkdir(parents=True, exist_ok=True)
        if not target_dir.is_dir():
            raise ValueError(f"Export destination is not a directory: {target_dir}")

        with self._lock:
            candidate = target_dir / f"{safe_stem}_{safe_stock}.{ext}"
            counter = 1
            while (
                (not overwrite and candidate.exists())
                or os.path.normcase(str(candidate)) in self._reserved
            ):
                candidate = target_dir / f"{safe_stem}_{safe_stock}_{counter}.{ext}"
                counter += 1
            self._reserved.add(os.path.normcase(str(candidate)))
            return candidate

    def release_reservation(self, path: str | Path) -> None:
        """Release a previously reserved export destination (e.g. on cancel/failure)."""
        resolved = os.path.normcase(str(Path(path).expanduser().resolve()))
        with self._lock:
            self._reserved.discard(resolved)

    def record_export(self, export_id: str, entry: dict[str, Any], *, persist: bool = True) -> None:
        """Record export metadata by export_id without ever evicting exported files."""
        copy = dict(entry)
        with self._lock:
            self._exports[export_id] = copy
            for key in ("path", "artifact_path", "destination"):
                raw_path = copy.get(key)
                if isinstance(raw_path, str) and raw_path:
                    try:
                        self._reserved.discard(
                            os.path.normcase(str(Path(raw_path).expanduser().resolve()))
                        )
                    except OSError:
                        self._reserved.discard(os.path.normcase(raw_path))
            if persist:
                self._persist_locked()

    def get_export(self, export_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._exports.get(export_id)
            return dict(entry) if entry is not None else None

    def _load_index(self) -> None:
        if self._index_path is None:
            return
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._exports = {
                    str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)
                }
        except Exception:
            self._exports = {}

    def _persist_locked(self) -> None:
        if self._index_path is None:
            return
        try:
            _atomic_write_json(self._index_path, self._exports)
        except OSError:
            pass
