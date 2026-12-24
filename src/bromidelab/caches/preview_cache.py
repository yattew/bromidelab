"""Pixel-blind, refcounted, POSIX-safe preview artifact cache (LRU + OS fd pinning).

STRICT INVARIANT: This module MUST NOT import numpy, cv2, PIL, rawpy, pyoidn,
scipy, colour, bromidelab.adapters, or bromidelab.pipeline.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any

_INDEX_FILENAME = "_index.json"
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_FMT_TO_EXT: dict[str, str] = {
    "jpeg": "jpg",
    "jpg": "jpg",
    "png": "png",
    "tiff": "tiff",
    "tif": "tiff",
    "webp": "webp",
}
_EXT_TO_FMT: dict[str, str] = {
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "png": "png",
    "tiff": "tiff",
    "tif": "tiff",
    "webp": "webp",
}


def _normalize_ext(fmt: str) -> str:
    cleaned = fmt.strip().lower().lstrip(".")
    ext = _FMT_TO_EXT.get(cleaned)
    if ext is None:
        raise ValueError(f"Unsupported preview format: {fmt!r}")
    return ext


def _validate_cache_key(cache_key: str) -> str:
    if not cache_key or cache_key in (".", "..") or not _SAFE_KEY_RE.fullmatch(cache_key):
        raise ValueError(f"Unsafe cache key: {cache_key!r}")
    return cache_key


def _atomic_write_json(dest: Path, obj: Any) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(6)
    tmp = dest.parent / f"{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}.{nonce}"
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    try:
        with open(tmp, "wb") as fh:
            fh.write(payload)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, dest)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@dataclass
class _CacheEntry:
    entry_key: str
    cache_key: str
    ext: str
    path: Path
    size_bytes: int
    last_access: float
    project_id: str = ""
    refcount: int = 0
    pending_delete: bool = False


class PreviewCache:
    """Thread-safe LRU preview cache with POSIX fd-pinned reads for safe concurrent eviction."""

    def __init__(self, root: Path, max_bytes: int = 1_500_000_000) -> None:
        self.root = Path(root)
        self.max_bytes = max(0, int(max_bytes))
        self._index_path = self.root / _INDEX_FILENAME
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._fd_to_key: dict[int, str] = {}
        self._total_bytes: int = 0
        self._last_persist: float = 0.0
        self._index_dirty: bool = False
        self.root.mkdir(parents=True, exist_ok=True)
        self._hydrate_locked()

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def pinned_count(self) -> int:
        with self._lock:
            return sum(1 for entry in self._entries.values() if entry.refcount > 0)

    def _entry_key(self, cache_key: str, fmt: str) -> tuple[str, str, str]:
        safe = _validate_cache_key(cache_key)
        ext = _normalize_ext(fmt)
        return f"{safe}.{ext}", safe, ext

    def path_for(self, cache_key: str, fmt: str = "jpeg") -> Path:
        filename, _, _ = self._entry_key(cache_key, fmt)
        return self.root / filename

    def exists(self, cache_key: str, fmt: str = "jpeg") -> bool:
        entry_key, _, _ = self._entry_key(cache_key, fmt)
        with self._lock:
            entry = self._entries.get(entry_key)
            if entry is not None:
                if entry.pending_delete:
                    return False
                if entry.path.is_file():
                    return True
                self._remove_entry_locked(entry_key)
                self._index_dirty = True
                return False
            candidate = self.root / entry_key
            return candidate.is_file()

    def register(
        self,
        cache_key: str,
        path: Path,
        size_bytes: int,
        *,
        fmt: str = "jpeg",
        project_id: str = "",
    ) -> None:
        """Record an immutable artifact and evict oldest unpinned entries over max_bytes."""
        entry_key, safe_key, ext = self._entry_key(cache_key, fmt)
        resolved = Path(path)
        size = int(size_bytes)
        if size <= 0:
            try:
                size = int(resolved.stat().st_size)
            except OSError:
                size = 0
        now = time.time()

        with self._lock:
            existing = self._entries.get(entry_key)
            if existing is not None:
                self._total_bytes -= existing.size_bytes
                existing.path = resolved
                existing.ext = ext
                existing.size_bytes = max(0, size)
                existing.last_access = now
                existing.pending_delete = False
                if project_id:
                    existing.project_id = project_id
                self._total_bytes += existing.size_bytes
                self._entries.move_to_end(entry_key)
            else:
                entry = _CacheEntry(
                    entry_key=entry_key,
                    cache_key=safe_key,
                    ext=ext,
                    path=resolved,
                    size_bytes=max(0, size),
                    last_access=now,
                    project_id=project_id,
                )
                self._entries[entry_key] = entry
                self._total_bytes += entry.size_bytes

            self._evict_locked(keep=entry_key)
            self._index_dirty = True
            self._maybe_persist_index_locked(force=len(self._entries) <= 5000)

    def open_pinned(self, cache_key: str, fmt: str = "jpeg") -> tuple[int, int] | None:
        """Open artifact as a refcounted read-only OS fd (POSIX-safe even if evicted mid-stream)."""
        entry_key, safe_key, ext = self._entry_key(cache_key, fmt)
        with self._lock:
            entry = self._entries.get(entry_key)
            if entry is not None and entry.pending_delete:
                return None
            target = entry.path if entry is not None else (self.root / entry_key)

            try:
                fd = os.open(target, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            except OSError:
                if entry is not None and entry.refcount == 0:
                    self._remove_entry_locked(entry_key)
                    self._index_dirty = True
                return None

            try:
                st = os.fstat(fd)
                size = int(st.st_size)
            except OSError:
                try:
                    os.close(fd)
                except OSError:
                    pass
                return None

            now = time.time()
            if entry is None:
                entry = _CacheEntry(
                    entry_key=entry_key,
                    cache_key=safe_key,
                    ext=ext,
                    path=target,
                    size_bytes=max(0, size),
                    last_access=now,
                    refcount=1,
                )
                self._entries[entry_key] = entry
                self._total_bytes += entry.size_bytes
                self._evict_locked()
                self._index_dirty = True
            else:
                if size != entry.size_bytes:
                    self._total_bytes += size - entry.size_bytes
                    entry.size_bytes = size
                entry.last_access = now
                entry.refcount += 1
                self._entries.move_to_end(entry_key)

            self._fd_to_key[fd] = entry_key
            return fd, size

    def release(self, cache_key: str, fd: int) -> None:
        """Always close a pinned fd and decrement its entry refcount."""
        should_close = False
        with self._lock:
            entry_key = self._fd_to_key.pop(fd, None)
            if entry_key is not None:
                should_close = True
                entry = self._entries.get(entry_key)
                if entry is not None:
                    entry.refcount = max(0, entry.refcount - 1)
                    if entry.refcount == 0:
                        if entry.pending_delete:
                            self._unlink_and_remove_locked(entry_key)
                            self._index_dirty = True
                            self._maybe_persist_index_locked(force=True)
                        elif self._total_bytes > self.max_bytes:
                            self._evict_locked()
                            if self._index_dirty:
                                self._maybe_persist_index_locked(force=False)
            elif fd >= 0:
                # Fallback if caller released an untracked fd; avoid raising on EBADF.
                try:
                    _validate_cache_key(cache_key)
                except ValueError:
                    pass
        if should_close:
            try:
                os.close(fd)
            except OSError:
                pass

    def cleanup_orphans(self, max_tmp_age_s: float = 120.0) -> int:
        """Delete stale *.tmp.* files left behind by crashed workers."""
        if not self.root.exists():
            return 0
        now = time.time()
        removed = 0
        for entry in list(self.root.iterdir()):
            if not entry.is_file() or ".tmp." not in entry.name:
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            if max_tmp_age_s <= 0.0 or (now - st.st_mtime) >= max_tmp_age_s:
                try:
                    entry.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def delete_project(self, project_id: str) -> int:
        """Remove unpinned entries for project_id (defer deletion for currently pinned fds)."""
        if not project_id:
            return 0
        removed = 0
        with self._lock:
            keys = [k for k, entry in self._entries.items() if entry.project_id == project_id]
            for key in keys:
                entry = self._entries.get(key)
                if entry is None:
                    continue
                if entry.refcount > 0:
                    entry.pending_delete = True
                else:
                    if self._unlink_and_remove_locked(key):
                        removed += 1
            if keys:
                self._index_dirty = True
                self._maybe_persist_index_locked(force=True)
        return removed

    def flush(self) -> None:
        """Flush in-memory LRU metadata index atomically to disk."""
        with self._lock:
            if self._index_dirty:
                self._maybe_persist_index_locked(force=True)

    def _hydrate_locked(self) -> None:
        saved: dict[str, dict[str, Any]] = {}
        if self._index_path.is_file():
            try:
                raw = json.loads(self._index_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
                    saved = raw["entries"]
            except Exception:
                saved = {}

        found: list[_CacheEntry] = []
        if self.root.exists():
            for child in self.root.iterdir():
                if not child.is_file():
                    continue
                name = child.name
                if name == _INDEX_FILENAME or ".tmp." in name:
                    continue
                stem, dot, raw_ext = name.rpartition(".")
                if not dot or not stem:
                    continue
                ext = _FMT_TO_EXT.get(raw_ext.lower())
                if ext is None or raw_ext.lower() not in _EXT_TO_FMT:
                    continue
                try:
                    _validate_cache_key(stem)
                    st = child.stat()
                except (ValueError, OSError):
                    continue
                entry_key = f"{stem}.{ext}"
                meta = saved.get(entry_key) or saved.get(name) or {}
                try:
                    last_access = float(meta.get("last_access", st.st_mtime))
                except (TypeError, ValueError):
                    last_access = float(st.st_mtime)
                project_id = str(meta.get("project_id", "")) if isinstance(meta, dict) else ""
                found.append(
                    _CacheEntry(
                        entry_key=entry_key,
                        cache_key=stem,
                        ext=ext,
                        path=child,
                        size_bytes=max(0, int(st.st_size)),
                        last_access=last_access,
                        project_id=project_id,
                    )
                )

        found.sort(key=lambda item: item.last_access)
        self._entries.clear()
        self._total_bytes = 0
        for item in found:
            if item.entry_key in self._entries:
                prev = self._entries[item.entry_key]
                self._total_bytes -= prev.size_bytes
            self._entries[item.entry_key] = item
            self._total_bytes += item.size_bytes

        self._evict_locked()

    def _remove_entry_locked(self, entry_key: str) -> _CacheEntry | None:
        entry = self._entries.pop(entry_key, None)
        if entry is not None:
            self._total_bytes = max(0, self._total_bytes - entry.size_bytes)
        return entry

    def _unlink_and_remove_locked(self, entry_key: str) -> bool:
        entry = self._remove_entry_locked(entry_key)
        if entry is None:
            return False
        try:
            entry.path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError:
            return False

    def _evict_locked(self, *, keep: str | None = None) -> int:
        if self._total_bytes <= self.max_bytes:
            return 0
        evicted = 0
        for key in list(self._entries.keys()):
            if self._total_bytes <= self.max_bytes:
                break
            if keep is not None and key == keep:
                continue
            entry = self._entries.get(key)
            if entry is None or entry.refcount > 0:
                continue
            self._unlink_and_remove_locked(key)
            evicted += 1
        if evicted > 0:
            self._index_dirty = True
        return evicted

    def _maybe_persist_index_locked(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_persist) < 0.5:
            return
        payload = {
            "version": 1,
            "entries": {
                entry.entry_key: {
                    "project_id": entry.project_id,
                    "ext": entry.ext,
                    "size_bytes": entry.size_bytes,
                    "last_access": entry.last_access,
                }
                for entry in self._entries.values()
                if not entry.pending_delete
            },
        }
        try:
            _atomic_write_json(self._index_path, payload)
            self._last_persist = now
            self._index_dirty = False
        except OSError:
            # Disk metadata flush is best-effort; hydration rebuilds from files on startup.
            pass
