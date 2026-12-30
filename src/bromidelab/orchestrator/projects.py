"""Pixel-blind project registry, NFC photo indexing, and pure-Python RAW preview bytes reader."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

from bromidelab.contracts import (
    ALLOWED_IMAGE_EXTENSIONS,
    RAW_EXTENSIONS,
    STOCK_SPECS,
    EditParams,
    PhotoState,
    SourceFingerprint,
    _DEFAULT_EDIT_PARAMS,
    make_photo_id,
    make_project_id,
    make_source_fp,
    normalize_rel_path,
)
from bromidelab.embedded_preview import (
    DIRECT_MIME_MAP as _DIRECT_MIME_MAP,
    MAX_DIRECT_PREVIEW_BYTES as _MAX_DIRECT_PREVIEW_BYTES,
    extract_embedded_preview_bytes,
    extract_jpeg_exif_thumbnail,
    jpeg_has_exif_orientation as _jpeg_has_exif_orientation,
)
from bromidelab.fs_utils import atomic_write_bytes, atomic_write_json

logger = logging.getLogger("bromidelab.projects")

MAX_RECENT_PROJECTS = 25
PREVIEW_THUMB_LRU_LIMIT = 128
PREVIEW_THUMB_LRU_MAX_BYTES = 96 * 1024 * 1024
_PICKER_THUMB_MAX_EDGE = 320
_PICKER_THUMB_DIRECT_MAX_BYTES = 256 * 1024
_PICKER_THUMB_DISK_MAX_FILES = 2000
_PICKER_THUMB_TIMEOUT_S = 10.0
_PICKER_THUMB_SUBPROCESS_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"})

_BLOCKED_SYSTEM_ROOTS: tuple[Path, ...] = tuple(
    Path(p) for p in ("/etc", "/private/etc", "/System", "/dev", "/proc", "/bin", "/sbin", "/usr")
)


def _is_blocked_system_dir(resolved: Path) -> bool:
    """Reject filesystem root and OS system directories."""
    if resolved == resolved.parent:
        return True
    for root in _BLOCKED_SYSTEM_ROOTS:
        if resolved == root or root in resolved.parents:
            return True
    return False


@dataclass(frozen=True, slots=True)
class PhotoEntry:
    """Indexed photo metadata within an opened project (source_path stays backend-only)."""

    photo_id: str
    project_id: str
    rel_name: str
    source_path: str
    source_fp: SourceFingerprint
    is_raw: bool
    ext: str
    source_id: str = "primary"
    source_label: str = ""


@dataclass(frozen=True, slots=True)
class OpenedProject:
    """Snapshot of an opened/validated project directory (with optional extra linked sources)."""

    project_id: str
    name: str
    folder_path: str
    photos: list[PhotoEntry]
    by_id: dict[str, PhotoEntry]
    sources: list[dict[str, Any]] = field(default_factory=list)
    export_dir: str | None = None


def _first_supported_image(folder: Path) -> str | None:
    try:
        with os.scandir(folder) as it:
            for de in it:
                name = de.name
                if name.startswith("."):
                    continue
                dot = name.rfind(".")
                if dot <= 0 or name[dot:].lower() not in ALLOWED_IMAGE_EXTENSIONS:
                    continue
                try:
                    if de.is_file(follow_symlinks=False):
                        return name
                except OSError:
                    continue
    except OSError:
        return None
    return None


def list_supported_images(folder: Path) -> list[Path]:
    """Return sorted visible RAW and standard image files directly inside folder."""
    if not folder.exists() or not folder.is_dir():
        return []
    names: list[str] = []
    with os.scandir(folder) as it:
        for entry in it:
            name = entry.name
            if name.startswith("."):
                continue
            dot = name.rfind(".")
            if dot < 0:
                continue
            if name[dot:].lower() not in ALLOWED_IMAGE_EXTENSIONS:
                continue
            try:
                if entry.is_file():
                    names.append(name)
            except OSError:
                continue
    names.sort()
    return [folder / n for n in names]


def _is_safe_project_file(path: Path, resolved_dir: Path) -> bool:
    if not path.is_symlink():
        return True
    try:
        target = path.resolve()
    except OSError:
        return False
    return target.parent == resolved_dir and not _is_blocked_system_dir(target)


def _legacy_folder_dir(legacy_cache_dir: Path, resolved_dir: Path) -> Path:
    key = hashlib.sha1(str(resolved_dir).encode("utf-8")).hexdigest()[:12]
    return legacy_cache_dir / "_folders" / f"{resolved_dir.name}_{key}"


def _is_valid_thumb_candidate(candidate: Path, resolved_dir: Path) -> bool:
    return (
        candidate.parent == resolved_dir
        and candidate.is_file()
        and not candidate.name.startswith(".")
        and candidate.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    )


def _get_stock_meta(stock_id: str) -> tuple[str, str, str]:
    spec = STOCK_SPECS.get(stock_id) or STOCK_SPECS["neutral"]
    return spec.stock_id, spec.display_name, spec.swatches[0]


class ProjectRegistry:
    """Persists recent projects and indexes validated project folders cleanly (pixel-blind)."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        state_lookup: Callable[[str, str], PhotoState | None] | None = None,
        legacy_cache_dir: Path | None = None,
        seed_sample_dir: Path | None = None,
    ) -> None:
        self.cache_dir = cache_dir.expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.projects_file = self.cache_dir / "projects.json"
        self._state_lookup = state_lookup
        self._legacy_cache_dir = legacy_cache_dir
        self._seed_sample_dir = seed_sample_dir

        self._lock = threading.Lock()
        self._thumb_lock = threading.Lock()
        self._thumb_lru: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
        self._thumb_lru_bytes: int = 0
        self._picker_thumb_dir = self.cache_dir / "picker_thumbs"
        self._picker_gen_sem = threading.Semaphore(2)
        self._picker_disk_lock = threading.Lock()
        self._picker_disk_writes: int = 0
        self._seed_if_missing()

    @staticmethod
    def _ensure_added_at(items: list[dict[str, Any]]) -> bool:
        valid = [
            float(x["added_at"])
            for x in items
            if isinstance(x.get("added_at"), (int, float)) and not isinstance(x.get("added_at"), bool)
        ]
        if len(valid) == len(items):
            return False
        base = (min(valid) - 1.0) if valid else time.time()
        last: float | None = None
        for idx, entry in enumerate(items):
            val = entry.get("added_at")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                last = float(val)
                continue
            entry["added_at"] = (base - float(idx)) if last is None else (last - 1e-6)
            last = float(entry["added_at"])
        return True

    def _load_entries_locked(self) -> list[dict[str, Any]]:
        if not self.projects_file.exists():
            return []
        try:
            raw = json.loads(self.projects_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items = [x for x in raw if isinstance(x, dict) and isinstance(x.get("path"), str)]
                if self._ensure_added_at(items):
                    self._save_entries_locked(items)
                return items
            raise ValueError("projects.json root is not a list")
        except Exception as exc:
            corrupt = self.projects_file.with_name(f"projects.json.corrupt.{int(time.time())}")
            try:
                os.replace(self.projects_file, corrupt)
            except OSError:
                pass
            logger.warning("Quarantined corrupt %s to %s: %s", self.projects_file, corrupt, exc)
        return []

    def _save_entries_locked(self, items: list[dict[str, Any]]) -> None:
        atomic_write_json(self.projects_file, items[-MAX_RECENT_PROJECTS:])

    def _seed_if_missing(self) -> None:
        with self._lock:
            if self.projects_file.exists():
                return
            initial: list[dict[str, Any]] = []
            if (
                self._seed_sample_dir is not None
                and self._seed_sample_dir.is_dir()
                and list_supported_images(self._seed_sample_dir)
            ):
                resolved = self._seed_sample_dir.expanduser().resolve()
                now = time.time()
                initial.append(
                    {
                        "project_id": make_project_id(resolved),
                        "path": str(resolved),
                        "name": resolved.name,
                        "added_at": now,
                        "last_opened": now,
                    }
                )
            self._save_entries_locked(initial)

    @staticmethod
    def _resolve_path_str(folder_path: str | Path) -> str:
        raw_str = str(folder_path).strip()
        try:
            return str(Path(raw_str).expanduser().resolve())
        except Exception:
            return raw_str

    def _find_entry_locked(self, items: list[dict[str, Any]], key_or_path: str) -> dict[str, Any] | None:
        resolved_str = self._resolve_path_str(key_or_path)
        for x in items:
            if x.get("project_id") == key_or_path or x.get("path") == key_or_path:
                return x
            if self._resolve_path_str(x["path"]) == resolved_str:
                return x
        return None

    def _record_project(self, resolved_dir: Path, project_id: str) -> dict[str, Any]:
        target = str(resolved_dir)
        now = time.time()
        with self._lock:
            items = self._load_entries_locked()
            existing = self._find_entry_locked(items, project_id) or self._find_entry_locked(items, target)
            if existing is not None:
                existing_idx = next(i for i, x in enumerate(items) if x is existing)
                merged: dict[str, Any] = dict(existing)
                merged["project_id"] = project_id
                merged["path"] = target
                merged["name"] = resolved_dir.name or target
                merged["last_opened"] = now
                merged.pop("source_dirs", None)
                items[existing_idx] = merged
                deduped = [
                    x
                    for i, x in enumerate(items)
                    if i == existing_idx
                    or (x.get("project_id") != project_id and self._resolve_path_str(x["path"]) != target)
                ]
                self._save_entries_locked(deduped)
                return dict(merged)

            max_added = max(
                (
                    float(x["added_at"])
                    for x in items
                    if isinstance(x.get("added_at"), (int, float)) and not isinstance(x.get("added_at"), bool)
                ),
                default=0.0,
            )
            added_at = now if now > max_added else max_added + 1e-6
            merged = {
                "project_id": project_id,
                "path": target,
                "name": resolved_dir.name or target,
                "added_at": added_at,
                "last_opened": now,
            }
            items.append(merged)
            self._save_entries_locked(items)
            return dict(merged)

    def get_project_export_dir(self, project_id: str) -> str | None:
        with self._lock:
            items = self._load_entries_locked()
            entry = self._find_entry_locked(items, project_id)
            raw = str(entry.get("export_dir") or "").strip() if entry else ""
            return raw or None

    def set_project_export_dir(self, project_id: str, export_dir: str) -> str:
        resolved = Path(str(export_dir).strip()).expanduser().resolve()
        if _is_blocked_system_dir(resolved):
            raise ValueError(f"System directory cannot be used for exports: {resolved}")
        if resolved.exists() and not resolved.is_dir():
            raise ValueError(f"Export path is not a directory: {resolved}")
        clean = str(resolved)
        with self._lock:
            items = self._load_entries_locked()
            entry = self._find_entry_locked(items, project_id)
            if entry is None:
                raise ValueError(f"Unknown project: {project_id}")
            entry["export_dir"] = clean
            self._save_entries_locked(items)
        return clean

    def update_project_tally(
        self,
        project_id: str,
        tally: dict[str, int],
        *,
        cover_name: str | None = None,
        raw_count: int | None = None,
        other_count: int | None = None,
    ) -> None:
        with self._lock:
            items = self._load_entries_locked()
            entry = self._find_entry_locked(items, project_id)
            if entry is None:
                return
            entry["tally"] = {k: int(v) for k, v in tally.items()}
            if cover_name is not None:
                entry["cover_name"] = cover_name
            if raw_count is not None:
                entry["raw_count"] = int(raw_count)
            if other_count is not None:
                entry["other_count"] = int(other_count)
            self._save_entries_locked(items)

    def remove_project(self, folder_path: str | Path) -> bool:
        """Deregister project from recent list ONLY — never deletes any files on disk."""
        raw_str = str(folder_path).strip()
        resolved_str = self._resolve_path_str(raw_str)
        with self._lock:
            items = self._load_entries_locked()
            kept = [
                x
                for x in items
                if x.get("path") != raw_str
                and x.get("project_id") != raw_str
                and self._resolve_path_str(x["path"]) != resolved_str
            ]
            removed = len(kept) != len(items)
            self._save_entries_locked(kept)
        return removed

    def open_project(self, folder_path: str | Path) -> OpenedProject:
        """Validate single project folder (1 project = 1 folder) and index images with stable IDs."""
        raw_str = str(folder_path).strip()
        if not raw_str:
            raise ValueError("Folder path is required")
        resolved = Path(raw_str).expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise ValueError(f"Not a valid folder: {folder_path}")
        if _is_blocked_system_dir(resolved):
            raise ValueError(f"System directory cannot be opened: {resolved}")

        project_id = make_project_id(resolved)
        meta = self._record_project(resolved, project_id)
        photos: list[PhotoEntry] = []
        by_id: dict[str, PhotoEntry] = {}
        label = resolved.name or str(resolved)
        for f in list_supported_images(resolved):
            if not _is_safe_project_file(f, resolved):
                continue
            rel_name = normalize_rel_path(f.name)
            pid = make_photo_id(project_id, rel_name)
            if pid in by_id:
                continue
            try:
                fp = make_source_fp(f)
            except OSError:
                continue
            ext = f.suffix.lower()
            entry = PhotoEntry(
                photo_id=pid,
                project_id=project_id,
                rel_name=rel_name,
                source_path=str(f),
                source_fp=fp,
                is_raw=ext in RAW_EXTENSIONS,
                ext=ext,
                source_id="primary",
                source_label=label,
            )
            photos.append(entry)
            by_id[pid] = entry
        sources_out = [
            {
                "source_id": "primary",
                "label": label,
                "path": str(resolved),
                "online": True,
                "count": len(photos),
            }
        ]

        return OpenedProject(
            project_id=project_id,
            name=label,
            folder_path=str(resolved),
            photos=photos,
            by_id=by_id,
            sources=sources_out,
            export_dir=meta.get("export_dir") or None,
        )

    def _inspect_photo_meta(
        self,
        project_id: str,
        resolved: Path,
        f: Path,
        *,
        rel_name: str | None = None,
        photo_id: str | None = None,
        legacy_folder_dir: Path | None = None,
        legacy_dir_checked: bool = False,
        legacy_cache_exists: bool = False,
    ) -> tuple[bool, str, str]:
        if rel_name is None:
            rel_name = normalize_rel_path(f.name)
        if photo_id is None:
            photo_id = make_photo_id(project_id, rel_name)
        if self._state_lookup is not None:
            try:
                st = self._state_lookup(project_id, photo_id)
            except Exception:
                st = None
            if st is not None:
                has_edit = bool(st.exported_file) or st.edits != _DEFAULT_EDIT_PARAMS
                return has_edit, st.edits.stock_id, str(st.edits.film_mode)

        # Fallback: inspect legacy .cache/ui/<folder>/<stem>/state.json metadata read-only
        if legacy_dir_checked:
            check_legacy = legacy_cache_exists and self._legacy_cache_dir is not None
        else:
            check_legacy = self._legacy_cache_dir is not None and self._legacy_cache_dir.is_dir()
        if check_legacy and self._legacy_cache_dir is not None:
            if legacy_folder_dir is None:
                legacy_folder_dir = _legacy_folder_dir(self._legacy_cache_dir, resolved)
            legacy_state = legacy_folder_dir / f.stem / "state.json"
            if not legacy_state.exists():
                legacy_state = self._legacy_cache_dir / f.stem / "state.json"
            if legacy_state.exists():
                try:
                    obj = json.loads(legacy_state.read_text(encoding="utf-8"))
                    edits = obj.get("edits") if isinstance(obj, dict) else None
                    exported = obj.get("exported_file") if isinstance(obj, dict) else None
                    if isinstance(edits, dict):
                        parsed = EditParams.sanitize(edits)
                        has_edit = bool(exported) or parsed != _DEFAULT_EDIT_PARAMS
                        return has_edit, parsed.stock_id, str(parsed.film_mode)
                except Exception:
                    pass
        return False, "neutral", "film_sim"

    def _summarize_folder(
        self,
        folder_path: Path,
        active_project_id: str | None = None,
        *,
        include_photo_meta: bool = True,
    ) -> dict[str, Any]:
        expanded = folder_path.expanduser()
        if not expanded.exists() or not expanded.is_dir():
            return {
                "project_id": None,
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
                "photo_meta": {},
            }

        resolved = expanded.resolve()
        project_id = make_project_id(resolved)
        raw_files = list_supported_images(resolved)
        files = [f for f in raw_files if _is_safe_project_file(f, resolved)]
        raw_count = sum(1 for f in files if f.suffix.lower() in RAW_EXTENSIONS)
        edited_count = 0
        last_stock_name: str | None = None
        photo_meta: dict[str, dict[str, Any]] = {}
        legacy_cache_exists = self._legacy_cache_dir is not None and self._legacy_cache_dir.is_dir()
        legacy_folder_dir: Path | None = None
        if legacy_cache_exists and self._legacy_cache_dir is not None:
            legacy_folder_dir = _legacy_folder_dir(self._legacy_cache_dir, resolved)
        for f in files:
            rel_name = normalize_rel_path(f.name)
            photo_id = make_photo_id(project_id, rel_name)
            has_edit, stock_id, film_mode = self._inspect_photo_meta(
                project_id,
                resolved,
                f,
                rel_name=rel_name,
                photo_id=photo_id,
                legacy_folder_dir=legacy_folder_dir,
                legacy_dir_checked=True,
                legacy_cache_exists=legacy_cache_exists,
            )
            if include_photo_meta:
                photo_meta[rel_name] = {
                    "photo_id": photo_id,
                    "has_edit": has_edit,
                    "stock_id": stock_id,
                    "film_mode": film_mode,
                }
            if has_edit:
                edited_count += 1
                _, sname, _ = _get_stock_meta(stock_id)
                last_stock_name = sname

        return {
            "project_id": project_id,
            "path": str(resolved),
            "name": resolved.name or str(resolved),
            "exists": True,
            "active": active_project_id is not None and project_id == active_project_id,
            "total_count": len(files),
            "raw_count": raw_count,
            "other_count": len(files) - raw_count,
            "edited_count": edited_count,
            "last_stock_name": last_stock_name,
            "files": files,
            "photo_meta": photo_meta,
        }

    def list_projects(self, *, active_project_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            entries = self._load_entries_locked()
        indexed = sorted(
            enumerate(entries),
            key=lambda pair: (
                -(
                    float(pair[1]["added_at"])
                    if isinstance(pair[1].get("added_at"), (int, float)) and not isinstance(pair[1].get("added_at"), bool)
                    else float("-inf")
                ),
                pair[0],
            ),
        )
        entries = [entry for _, entry in indexed]
        out: list[dict[str, Any]] = []
        for entry in entries:
            sp = Path(str(entry["path"])).expanduser()
            online = sp.exists() and sp.is_dir()
            cover_name: str | None = None
            has_tally = isinstance(entry.get("tally"), dict)
            if has_tally and online:
                # O(1) fast path when tally is cached: never walk 10,000 files on GET /api/projects!
                cached_cover = entry.get("cover_name")
                if cached_cover and (sp / str(cached_cover)).is_file():
                    cover_name = str(cached_cover)
                else:
                    cover_name = _first_supported_image(sp)
                t_total = int(entry["tally"].get("total", 0))
                t_raw = int(entry.get("raw_count", t_total))
                t_other = int(entry.get("other_count", max(0, t_total - t_raw)))
                info = {
                    "project_id": entry.get("project_id"),
                    "path": str(sp),
                    "name": sp.name or str(sp),
                    "exists": True,
                    "active": active_project_id is not None and entry.get("project_id") == active_project_id,
                    "total_count": t_total,
                    "raw_count": t_raw,
                    "other_count": t_other,
                    "edited_count": int(entry["tally"].get("edited", 0)),
                    "last_stock_name": None,
                    "files": [],
                }
            else:
                info = self._summarize_folder(
                    sp,
                    active_project_id=active_project_id,
                    include_photo_meta=False,
                )
                if info["files"]:
                    cover_name = info["files"][0].name
            tally = entry.get("tally") if has_tally else None
            total = info["total_count"] if info["exists"] else (int(tally.get("total", 0)) if tally else 0)
            out.append(
                {
                    "project_id": info["project_id"] or entry.get("project_id"),
                    "path": info["path"],
                    "name": info["name"] or info["path"],
                    "added_at": entry.get("added_at", 0),
                    "last_opened": entry.get("last_opened", 0),
                    "exists": info["exists"],
                    "active": info["active"],
                    "total_count": total,
                    "raw_count": info["raw_count"],
                    "other_count": info["other_count"],
                    "edited_count": int(tally.get("edited", info["edited_count"])) if tally else info["edited_count"],
                    "last_stock_name": info["last_stock_name"],
                    "source_count": 1,
                    "offline_count": 0 if online else 1,
                    "cover_name": cover_name,
                    "tally": tally,
                }
            )
        return out

    def preview_project(
        self,
        folder_path: str | Path,
        *,
        limit: int = 12,
        active_project_id: str | None = None,
    ) -> dict[str, Any]:
        raw_str = str(folder_path).strip()
        if not raw_str:
            raise ValueError("Folder path is required")
        expanded = Path(raw_str).expanduser()
        if expanded.exists():
            if not expanded.is_dir():
                raise ValueError("Path is not a directory")
            if _is_blocked_system_dir(expanded.resolve()):
                raise ValueError("System directory preview is not allowed")
        info = self._summarize_folder(expanded, active_project_id=active_project_id)
        files: list[Path] = info["files"]
        photo_meta: dict[str, dict[str, Any]] = info["photo_meta"]
        shown = files[: max(1, min(64, int(limit)))]
        items: list[dict[str, Any]] = []
        for f in shown:
            rel_name = normalize_rel_path(f.name)
            meta = photo_meta.get(rel_name, {})
            sid, sname, scolor = _get_stock_meta(meta.get("stock_id", "neutral"))
            items.append(
                {
                    "photo_id": meta.get("photo_id") or (
                        make_photo_id(info["project_id"], rel_name) if info["project_id"] else rel_name
                    ),
                    "name": rel_name,
                    "stem": f.stem,
                    "is_raw": f.suffix.lower() in RAW_EXTENSIONS,
                    "has_edit": bool(meta.get("has_edit", False)),
                    "stock_id": sid,
                    "stock_name": sname,
                    "stock_color": scolor,
                    "film_mode": "film_base" if meta.get("film_mode") == "film_base" else "film_sim",
                }
            )
        return {
            "project_id": info["project_id"],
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

    def _picker_thumb_cache_path(self, candidate: Path, st: os.stat_result) -> Path:
        digest = hashlib.sha256(
            f"{candidate}|{st.st_mtime_ns}|{st.st_size}|{_PICKER_THUMB_MAX_EDGE}".encode("utf-8")
        ).hexdigest()
        return self._picker_thumb_dir / f"{digest}.jpg"

    def _trim_picker_thumb_cache_locked(self) -> None:
        try:
            entries: list[tuple[int, Path]] = []
            with os.scandir(self._picker_thumb_dir) as it:
                for ent in it:
                    if not ent.name.endswith(".jpg"):
                        continue
                    try:
                        entries.append((ent.stat(follow_symlinks=False).st_mtime_ns, Path(ent.path)))
                    except OSError:
                        continue
            excess = len(entries) - _PICKER_THUMB_DISK_MAX_FILES
            if excess <= 0:
                return
            entries.sort(key=lambda pair: pair[0])
            for _, p in entries[:excess]:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        except OSError:
            pass

    def _get_or_generate_picker_thumb(self, candidate: Path, st: os.stat_result) -> bytes | None:
        cache_path = self._picker_thumb_cache_path(candidate, st)
        if cache_path.is_file():
            try:
                cached = cache_path.read_bytes()
                if cached.startswith(b"\xff\xd8"):
                    return cached
            except OSError:
                pass
        with self._picker_gen_sem:
            if cache_path.is_file():
                try:
                    cached = cache_path.read_bytes()
                    if cached.startswith(b"\xff\xd8"):
                        return cached
                except OSError:
                    pass
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "bromidelab.adapters.picker_thumb",
                        str(candidate),
                        str(_PICKER_THUMB_MAX_EDGE),
                    ],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=_PICKER_THUMB_TIMEOUT_S,
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                logger.debug("picker_thumb subprocess failed for %s: %s", candidate.name, exc)
                return None
            blob = proc.stdout
            if proc.returncode != 0 or len(blob) < 512 or not blob.startswith(b"\xff\xd8"):
                logger.debug(
                    "picker_thumb returned rc=%s len=%d for %s",
                    proc.returncode,
                    len(blob),
                    candidate.name,
                )
                return None
            try:
                atomic_write_bytes(cache_path, blob, fsync=False)
            except OSError as exc:
                logger.debug("Failed to persist picker_thumb cache for %s: %s", candidate.name, exc)
                return blob
            with self._picker_disk_lock:
                self._picker_disk_writes += 1
                if self._picker_disk_writes % 50 == 0:
                    self._trim_picker_thumb_cache_locked()
            return blob

    def get_project_thumb_bytes(
        self,
        folder_path: str | Path,
        name: str,
        *,
        cached_thumb_bytes: bytes | None = None,
    ) -> tuple[bytes, str] | None:
        """Read project-picker thumbnail bytes without importing any pixel libraries."""
        if cached_thumb_bytes is not None:
            return cached_thumb_bytes, "image/jpeg"

        raw_dir = str(folder_path).strip()
        if not raw_dir:
            return None
        resolved_dir = Path(raw_dir).expanduser().resolve()
        if not resolved_dir.exists() or not resolved_dir.is_dir() or _is_blocked_system_dir(resolved_dir):
            return None

        norm_name = normalize_rel_path(name)
        candidate = (resolved_dir / name).resolve()
        if not _is_valid_thumb_candidate(candidate, resolved_dir):
            # Retry matching via NFC-normalized filename for macOS NFD paths.
            matched: Path | None = None
            for p in list_supported_images(resolved_dir):
                if normalize_rel_path(p.name) == norm_name:
                    matched = p
                    break
            if matched is None:
                return None
            candidate = matched.resolve()
            if not _is_valid_thumb_candidate(candidate, resolved_dir):
                return None

        # Check legacy cached thumbnails if present (pure bytes read, zero pixel decode).
        if self._legacy_cache_dir is not None and self._legacy_cache_dir.is_dir():
            for base in (
                _legacy_folder_dir(self._legacy_cache_dir, resolved_dir) / candidate.stem,
                self._legacy_cache_dir / candidate.stem,
            ):
                for fname in ("thumb_edited.jpg", "thumb.jpg"):
                    thumb_path = base / fname
                    if thumb_path.is_file():
                        try:
                            return thumb_path.read_bytes(), "image/jpeg"
                        except OSError:
                            pass

        try:
            st = candidate.stat()
        except OSError:
            return None
        lru_key = f"t:{candidate}::{st.st_mtime_ns}::{st.st_size}"
        with self._thumb_lock:
            hit = self._thumb_lru.get(lru_key)
            if hit is not None:
                self._thumb_lru.move_to_end(lru_key)
                return hit

        ext = candidate.suffix.lower()
        extracted: tuple[bytes, str] | None = None
        if ext in (".jpg", ".jpeg"):
            exif_thumb = extract_jpeg_exif_thumbnail(candidate)
            if exif_thumb is not None:
                extracted = (exif_thumb, "image/jpeg")
        elif ext in RAW_EXTENSIONS or ext in (".tif", ".tiff"):
            extracted = extract_embedded_preview_bytes(candidate, prefer_exif_thumb=True)

        if extracted is None and ext in _PICKER_THUMB_SUBPROCESS_EXTS:
            if ext in _DIRECT_MIME_MAP and st.st_size <= _PICKER_THUMB_DIRECT_MAX_BYTES:
                try:
                    extracted = (candidate.read_bytes(), _DIRECT_MIME_MAP[ext])
                except OSError:
                    return None
            else:
                downscaled = self._get_or_generate_picker_thumb(candidate, st)
                if downscaled is not None:
                    extracted = (downscaled, "image/jpeg")

        if extracted is None:
            extracted = extract_embedded_preview_bytes(candidate, prefer_exif_thumb=True)
        if extracted is None:
            return None

        self._thumb_lru_put(lru_key, extracted)
        return extracted

    def _thumb_lru_put(self, lru_key: str, value: tuple[bytes, str]) -> None:
        size = len(value[0])
        if size > PREVIEW_THUMB_LRU_MAX_BYTES:
            return
        with self._thumb_lock:
            prev = self._thumb_lru.pop(lru_key, None)
            if prev is not None:
                self._thumb_lru_bytes -= len(prev[0])
            self._thumb_lru[lru_key] = value
            self._thumb_lru_bytes += size
            self._thumb_lru.move_to_end(lru_key)
            while (
                len(self._thumb_lru) > PREVIEW_THUMB_LRU_LIMIT
                or self._thumb_lru_bytes > PREVIEW_THUMB_LRU_MAX_BYTES
            ) and self._thumb_lru:
                _, evicted = self._thumb_lru.popitem(last=False)
                self._thumb_lru_bytes = max(0, self._thumb_lru_bytes - len(evicted[0]))

    def get_fast_embedded_jpeg(
        self,
        source_path: str | Path,
        *,
        prefer_exif_thumb: bool = False,
        max_direct_bytes: int = _MAX_DIRECT_PREVIEW_BYTES,
    ) -> tuple[bytes, str] | None:
        """Pure-Python cached embedded JPEG preview reader (<1ms on Sony ARW / DNG / JPEG)."""
        candidate = Path(source_path)
        try:
            st = candidate.stat()
        except OSError:
            return None
        mode = "t" if prefer_exif_thumb else "f"
        lru_key = f"{mode}:{candidate}::{st.st_mtime_ns}::{st.st_size}"
        with self._thumb_lock:
            hit = self._thumb_lru.get(lru_key)
            if hit is not None:
                if (
                    max_direct_bytes < _MAX_DIRECT_PREVIEW_BYTES
                    and candidate.suffix.lower() in _DIRECT_MIME_MAP
                    and len(hit[0]) > max_direct_bytes
                ):
                    return None
                self._thumb_lru.move_to_end(lru_key)
                return hit
        extracted = extract_embedded_preview_bytes(
            candidate,
            prefer_exif_thumb=prefer_exif_thumb,
            max_direct_bytes=max_direct_bytes,
        )
        if extracted is None:
            return None
        self._thumb_lru_put(lru_key, extracted)
        return extracted
