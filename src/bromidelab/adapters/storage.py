"""Storage port, atomic file writers, and read-through staging cache for BromideLab v5."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import threading
from typing import Any, Protocol

from bromidelab.contracts import SourceFingerprint


class StoragePort(Protocol):
    """Port abstracting durable byte/JSON persistence."""

    def read_bytes(self, path: Path) -> bytes: ...

    def write_bytes(self, dest: Path, data: bytes) -> int: ...

    def write_json(self, dest: Path, obj: Any) -> None: ...

    def exists(self, path: Path) -> bool: ...


def _unique_tmp_path(dest: Path) -> Path:
    nonce = secrets.token_hex(6)
    return dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}.{nonce}")


def atomic_write_bytes(dest: Path, data: bytes) -> int:
    """Atomically write non-empty bytes to dest via unique temp file + os.replace()."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"Expected bytes-like object, got {type(data).__name__}")
    raw = bytes(data)
    if len(raw) == 0:
        raise ValueError(f"Refusing to atomically write empty payload to {dest}")

    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(dest_path)
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(raw)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, dest_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return len(raw)


def atomic_write_json(dest: Path, obj: Any) -> None:
    """Atomically serialize obj as compact UTF-8 JSON via atomic_write_bytes."""
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    atomic_write_bytes(Path(dest), payload)


class LocalDiskStorage:
    """Local filesystem implementation of StoragePort using atomic writes."""

    def read_bytes(self, path: Path) -> bytes:
        return Path(path).read_bytes()

    def write_bytes(self, dest: Path, data: bytes) -> int:
        return atomic_write_bytes(Path(dest), data)

    def write_json(self, dest: Path, obj: Any) -> None:
        atomic_write_json(Path(dest), obj)

    def exists(self, path: Path) -> bool:
        return Path(path).exists()


class ReadThroughStagingCache:
    """Optional local LRU staging cache for slow/remote RAW sources.

    Keyed by (sha1(source_path), source_fp.token()). Uses atomic copy + os.replace()
    and evicts least-recently-used entries when total bytes exceed max_bytes.
    """

    def __init__(
        self,
        root: Path,
        max_bytes: int,
        *,
        enabled: bool = True,
        on_copy: Callable[[Path, Path], None] | None = None,
    ) -> None:
        self.root = Path(root)
        self.max_bytes = max(0, int(max_bytes))
        self.enabled = bool(enabled)
        self._on_copy = on_copy
        self._lock = threading.Lock()

    def _staged_path(self, source_path: Path, source_fp: SourceFingerprint) -> Path:
        path_hash = hashlib.sha1(str(source_path).encode("utf-8")).hexdigest()[:20]
        fp_tok = source_fp.token().replace(":", "_")
        suffix = source_path.suffix.lower()
        return self.root / f"{path_hash}_{fp_tok}{suffix}"

    def stage(self, source_path: str | Path, source_fp: SourceFingerprint) -> Path:
        """Return local staged path for source_path, or source_path directly when disabled."""
        src = Path(source_path)
        if not self.enabled or self.max_bytes <= 0:
            return src

        dest = self._staged_path(src, source_fp)
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                try:
                    st = dest.stat()
                    if st.st_size == source_fp.size_bytes and st.st_size > 0:
                        os.utime(dest, None)
                        return dest
                except OSError:
                    pass
            tmp = _unique_tmp_path(dest)

        try:
            if self._on_copy is not None:
                self._on_copy(src, tmp)
            else:
                shutil.copyfile(src, tmp)
            if tmp.stat().st_size <= 0:
                raise ValueError(f"Staged copy produced empty file for {src}")
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        with self._lock:
            if dest.exists():
                try:
                    st = dest.stat()
                    if st.st_size == source_fp.size_bytes and st.st_size > 0:
                        os.utime(dest, None)
                        try:
                            tmp.unlink(missing_ok=True)
                        except OSError:
                            pass
                        return dest
                except OSError:
                    pass
            try:
                os.replace(tmp, dest)
            except Exception:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise

            self._evict_locked(keep=dest)
            return dest

    def _evict_locked(self, *, keep: Path | None = None) -> None:
        if not self.root.exists():
            return
        entries: list[tuple[int, int, Path]] = []
        total = 0
        keep_resolved = str(keep) if keep is not None else None
        for entry in self.root.iterdir():
            if not entry.is_file() or ".tmp." in entry.name:
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            total += st.st_size
            entries.append((st.st_mtime_ns, st.st_size, entry))

        if total <= self.max_bytes:
            return

        entries.sort(key=lambda item: item[0])
        for _, size, path in entries:
            if total <= self.max_bytes:
                break
            if keep_resolved is not None and str(path) == keep_resolved:
                continue
            try:
                path.unlink(missing_ok=True)
                total -= size
            except OSError:
                continue
