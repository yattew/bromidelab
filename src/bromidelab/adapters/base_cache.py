"""Lossless float32 disk cache for decoded source frames and OIDN base passes.

Lives in ``bromidelab.adapters`` (NOT ``bromidelab.caches``) to preserve the
strict pixel-blind invariant for orchestrator and metadata caches.

Safety guarantees:
- Zero pickle: arrays are stored as raw float32 ``.npy`` (``allow_pickle=False``)
  paired with a small UTF-8 JSON sidecar carrying schema version, canonical key,
  dtype/shape, CRC32 checksum, and ``DecodedSource`` metadata.
- Atomic multi-process-safe writes: unique temp file -> flush + fsync -> ``os.replace``.
- Path-traversal & symlink safe: filenames are SHA-256 hex digests verified inside
  the resolved cache directory.
- Bounded LRU byte budget with automatic eviction and graceful degradation on
  corrupt entries, ``ENOSPC``, or permission errors.
"""

from __future__ import annotations

import atexit
import base64
from collections import deque
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import secrets
import sys
import threading
import time
from typing import Any
import weakref
import zlib

import numpy as np
from numpy.lib import format as np_format

from bromidelab.contracts import RAW_EXTENSIONS
from bromidelab.pipeline.context import CancelToken, DecodedSource

log = logging.getLogger("bromidelab.base_cache")

SCHEMA_VERSION = 5
DEFAULT_MAX_MB = 4096
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_CRC_CHUNK_BYTES = 1024 * 1024
_KEY_LOCK_STRIPES = 64
_ORPHAN_NPY_MAX_AGE_S = 60.0
_STALE_TMP_MAX_AGE_S = 300.0
_ASYNC_QUEUE_MAX = 2
_MAX_EXIF_BYTES = 16 * 1024


def default_base_cache_dir() -> Path:
    """Return the platform-appropriate default directory for cached base frames."""
    plat = sys.platform.lower()
    if plat == "darwin":
        return Path.home() / "Library" / "Caches" / "bromidelab" / "base_frames"
    if plat == "win32":
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(local) / "bromidelab" / "Cache" / "base_frames"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "bromidelab" / "base_frames"


def compute_demosaic_tag(
    source_path: str | Path,
    *,
    half_size: bool = False,
    fast_demosaic: bool = False,
    use_gpu_demosaic: bool = False,
) -> str:
    """Return a canonical demosaic mode tag so GPU, fast, HQ, and raster decodes never collide."""
    if Path(source_path).suffix.lower() not in RAW_EXTENSIONS:
        return "raster"
    if use_gpu_demosaic and not half_size:
        return "gpu_rcd"
    return "libraw_fast" if fast_demosaic else "libraw_hq"


def _is_disabled_env() -> bool:
    return os.environ.get("BROMIDELAB_DISABLE_BASE_CACHE", "").strip().lower() in _TRUE_VALUES


def _env_max_bytes() -> int:
    raw = os.environ.get("BROMIDELAB_BASE_CACHE_MAX_MB", "").strip()
    if not raw:
        return DEFAULT_MAX_MB * 1024 * 1024
    try:
        mb = int(raw)
    except ValueError:
        return DEFAULT_MAX_MB * 1024 * 1024
    if mb <= 0:
        return 0
    return mb * 1024 * 1024


def _source_path_hash(source_path: str | Path | None) -> str:
    if source_path is None:
        return ""
    raw = str(source_path)
    if not raw:
        return ""
    try:
        norm = str(Path(raw).resolve())
    except OSError:
        norm = raw
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _make_canonical_key(
    *,
    source_fp_token: str,
    kind: str,
    half_size: bool,
    demosaic_tag: str,
    source_path: str | Path | None = None,
) -> str:
    path_hash = _source_path_hash(source_path)
    base = (
        f"v{SCHEMA_VERSION}|{kind}|{int(bool(half_size))}|"
        f"{demosaic_tag}|{source_fp_token}"
    )
    return f"{base}|{path_hash}" if path_hash else base


def _key_digest(canonical_key: str) -> str:
    return hashlib.sha256(canonical_key.encode("utf-8")).hexdigest()


def _is_safe_path(root: Path, candidate: Path) -> bool:
    try:
        if root.is_symlink() or candidate.is_symlink():
            return False
        resolved_root = root.resolve()
        resolved_parent = candidate.parent.resolve()
        return resolved_parent == resolved_root
    except OSError:
        return False


def _stat_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
        return (int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return None


def _unlink_if_unchanged(path: Path, expected_sig: tuple[int, int, int] | None) -> None:
    if expected_sig is None:
        return
    if _stat_sig(path) == expected_sig:
        _unlink_quiet(path)


def _touch_pair(arr_path: Path, meta_path: Path) -> None:
    now = time.time()
    for p in (arr_path, meta_path):
        try:
            os.utime(p, (now, now))
        except OSError:
            pass


def _unlink_quiet(*paths: Path) -> None:
    for p in paths:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


class BaseFrameDiskCache:
    """Thread-safe, multi-process-safe LRU disk cache for lossless float32 base frames."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        *,
        max_bytes: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        if enabled is None:
            env_disabled = _is_disabled_env()
        else:
            env_disabled = not bool(enabled)

        env_dir = os.environ.get("BROMIDELAB_BASE_CACHE_DIR", "").strip()
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
        elif env_dir:
            self.cache_dir = Path(env_dir)
        else:
            self.cache_dir = default_base_cache_dir()

        if max_bytes is None:
            self.max_bytes = _env_max_bytes()
        else:
            self.max_bytes = max(0, int(max_bytes))

        self.enabled = (not env_disabled) and (self.max_bytes > 0)
        self._lock = threading.Lock()
        self._evict_lock = threading.Lock()
        self._key_locks = [threading.Lock() for _ in range(_KEY_LOCK_STRIPES)]
        self._hits = 0
        self._misses = 0
        self._puts = 0
        self._evictions = 0
        self._async_cond = threading.Condition(self._lock)
        self._async_queue: deque[str] = deque()
        self._inflight_decoded: dict[str, tuple[DecodedSource, str, bool, str, str | Path | None, CancelToken | None]] = {}
        self._async_active = 0
        self._async_closed = False
        self._writer_thread: threading.Thread | None = None
        weak_self = weakref.ref(self)

        def _on_exit() -> None:
            inst = weak_self()
            if inst is not None:
                inst.close()

        self._atexit_cb = _on_exit
        atexit.register(self._atexit_cb)

    def _ensure_writer_thread(self) -> None:
        if self._writer_thread is None or not self._writer_thread.is_alive():
            t = threading.Thread(target=self._writer_loop, name="base-cache-writer", daemon=True)
            t.start()
            self._writer_thread = t

    def _writer_loop(self) -> None:
        while True:
            with self._async_cond:
                while not self._async_queue and not self._async_closed:
                    self._async_cond.wait()
                if not self._async_queue and self._async_closed:
                    return
                key = self._async_queue.popleft()
                item = self._inflight_decoded.get(key)
                if item is None:
                    continue
                self._async_active += 1
            decoded, source_fp_token, half_size, demosaic_tag, source_path, cancel = item
            try:
                self._put_decoded_sync(
                    source_fp_token,
                    decoded,
                    half_size=half_size,
                    demosaic_tag=demosaic_tag,
                    source_path=source_path,
                    cancel=cancel,
                )
            except Exception as exc:
                log.debug("Async base cache write failed for %s: %s", key, exc)
            finally:
                with self._async_cond:
                    self._async_active -= 1
                    # Only remove if no newer write replaced this key while flushing.
                    if self._inflight_decoded.get(key) is item:
                        self._inflight_decoded.pop(key, None)
                    self._async_cond.notify_all()

    def flush(self, timeout: float | None = 10.0) -> None:
        """Wait for queued async decoded writes to finish."""
        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        with self._async_cond:
            while self._async_queue or self._async_active > 0:
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        return
                    self._async_cond.wait(timeout=rem)
                else:
                    self._async_cond.wait()

    def close(self) -> None:
        """Drain and stop the optional background writer thread."""
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:
            pass
        with self._async_cond:
            if self._async_closed:
                return
            self._async_closed = True
            self._async_cond.notify_all()
            thread = self._writer_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    def _key_lock(self, digest: str) -> threading.Lock:
        return self._key_locks[int(digest[:4], 16) % _KEY_LOCK_STRIPES]

    def stats(self) -> dict[str, int | bool | str]:
        with self._lock:
            return {
                "enabled": self.enabled,
                "cache_dir": str(self.cache_dir),
                "max_bytes": self.max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "puts": self._puts,
                "evictions": self._evictions,
            }

    def _entry_paths(self, canonical_key: str) -> tuple[str, Path, Path]:
        digest = _key_digest(canonical_key)
        return digest, self.cache_dir / f"{digest}.npy", self.cache_dir / f"{digest}.json"

    def _ensure_dir(self) -> bool:
        try:
            if self.cache_dir.is_symlink():
                return False
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            return not self.cache_dir.is_symlink()
        except OSError:
            return False

    def _read_entry(
        self,
        *,
        source_fp_token: str,
        kind: str,
        half_size: bool,
        demosaic_tag: str,
        source_path: str | Path | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]] | None:
        if not self.enabled or not source_fp_token:
            return None

        canonical_key = _make_canonical_key(
            source_fp_token=source_fp_token,
            kind=kind,
            half_size=half_size,
            demosaic_tag=demosaic_tag,
            source_path=source_path,
        )
        digest, arr_path, meta_path = self._entry_paths(canonical_key)
        if not _is_safe_path(self.cache_dir, arr_path) or not _is_safe_path(
            self.cache_dir, meta_path
        ):
            with self._lock:
                self._misses += 1
            return None

        with self._key_lock(digest):
            if not arr_path.exists() or not meta_path.exists():
                with self._lock:
                    self._misses += 1
                return None

            arr_sig = _stat_sig(arr_path)
            meta_sig = _stat_sig(meta_path)
            try:
                meta_raw = meta_path.read_text(encoding="utf-8")
                meta = json.loads(meta_raw)
                if not isinstance(meta, dict):
                    raise ValueError("sidecar is not a JSON object")
                if int(meta.get("schema_version", -1)) != SCHEMA_VERSION:
                    raise ValueError("schema_version mismatch")
                if meta.get("key") != canonical_key:
                    raise ValueError("canonical key mismatch")
                if meta.get("kind") != kind:
                    raise ValueError("kind mismatch")
                if meta.get("dtype") != "float32":
                    raise ValueError("dtype mismatch")

                shape_raw = meta.get("shape")
                if not isinstance(shape_raw, list) or len(shape_raw) != 3:
                    raise ValueError("invalid shape")
                shape = tuple(int(d) for d in shape_raw)
                if any(d <= 0 for d in shape):
                    raise ValueError("non-positive shape dimension")
                expected_nbytes = int(shape[0]) * int(shape[1]) * int(shape[2]) * 4
                if int(meta.get("nbytes", -1)) != expected_nbytes:
                    raise ValueError("nbytes mismatch")

                expected_file_size = int(meta.get("file_size", -1))
                if arr_sig is None or arr_sig[1] != expected_file_size or expected_file_size <= 0:
                    raise ValueError("file_size mismatch")

                expected_crc = meta.get("crc32")
                if not isinstance(expected_crc, int):
                    raise ValueError("missing crc32")

                # Single sequential read for both CRC32 verification and array decoding.
                raw = arr_path.read_bytes()
                if len(raw) != expected_file_size:
                    raise ValueError("read length mismatch")
                actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
                if actual_crc != (expected_crc & 0xFFFFFFFF):
                    raise ValueError("crc32 mismatch")

                hdr_buf = io.BytesIO(raw)
                version = np_format.read_magic(hdr_buf)
                if version == (1, 0):
                    hdr_shape, fortran_order, dtype = np_format.read_array_header_1_0(hdr_buf)
                elif version == (2, 0):
                    hdr_shape, fortran_order, dtype = np_format.read_array_header_2_0(hdr_buf)
                else:
                    raise ValueError(f"unsupported npy version: {version}")
                if fortran_order:
                    raise ValueError("unsupported fortran_order array")
                if dtype != np.dtype("<f4"):
                    raise ValueError(f"unsupported array dtype: {dtype}")
                if tuple(hdr_shape) != shape:
                    raise ValueError("loaded array shape mismatch")
                data_offset = hdr_buf.tell()
                if len(raw) - data_offset != expected_nbytes:
                    raise ValueError("npy payload length mismatch")

                arr = np.frombuffer(
                    raw, dtype="<f4", count=expected_nbytes // 4, offset=data_offset
                ).reshape(shape)
                arr.setflags(write=False)
            except Exception as exc:
                log.debug("Dropping corrupt base cache entry %s: %s", arr_path.name, exc)
                _unlink_if_unchanged(arr_path, arr_sig)
                _unlink_if_unchanged(meta_path, meta_sig)
                with self._lock:
                    self._misses += 1
                return None

            _touch_pair(arr_path, meta_path)
            with self._lock:
                self._hits += 1
            return arr, meta

    def _write_entry(
        self,
        *,
        source_fp_token: str,
        kind: str,
        half_size: bool,
        demosaic_tag: str,
        arr: np.ndarray,
        source_path: str | Path | None = None,
        extra_meta: dict[str, Any] | None = None,
        cancel: CancelToken | None = None,
    ) -> bool:
        if not self.enabled or not source_fp_token:
            return False
        if cancel is not None and cancel.is_cancelled():
            return False

        src = np.asarray(arr, dtype="<f4")
        if src.ndim != 3 or any(d <= 0 for d in src.shape):
            return False
        if not src.flags.c_contiguous:
            src = np.ascontiguousarray(src, dtype="<f4")

        # Under the default 4 GB cap (1024 MB max entry), 45-61 MP float32 L0 frames fit;
        # larger entries (> max_bytes // 4) skip disk persistence unless BROMIDELAB_BASE_CACHE_MAX_MB is raised.
        max_entry_bytes = self.max_bytes // 4
        if max_entry_bytes <= 0 or src.nbytes > max_entry_bytes:
            return False

        if not self._ensure_dir():
            return False

        canonical_key = _make_canonical_key(
            source_fp_token=source_fp_token,
            kind=kind,
            half_size=half_size,
            demosaic_tag=demosaic_tag,
            source_path=source_path,
        )
        digest, arr_path, meta_path = self._entry_paths(canonical_key)
        if not _is_safe_path(self.cache_dir, arr_path) or not _is_safe_path(
            self.cache_dir, meta_path
        ):
            return False

        nonce = secrets.token_hex(6)
        tid = threading.get_ident()
        pid = os.getpid()
        tmp_arr = self.cache_dir / f"{arr_path.name}.tmp.{pid}.{tid}.{nonce}"
        tmp_meta = self.cache_dir / f"{meta_path.name}.tmp.{pid}.{tid}.{nonce}"

        try:
            hdr_buf = io.BytesIO()
            np_format.write_array_header_1_0(
                hdr_buf,
                {
                    "descr": "<f4",
                    "fortran_order": False,
                    "shape": tuple(int(d) for d in src.shape),
                },
            )
            header_bytes = hdr_buf.getvalue()
            file_size = len(header_bytes) + int(src.nbytes)
            if file_size <= 0 or file_size > max_entry_bytes:
                return False

            crc = zlib.crc32(header_bytes, 0)
            raw_view = memoryview(src).cast("B")
            with open(tmp_arr, "wb") as fh:
                fh.write(header_bytes)
                for offset in range(0, len(raw_view), _CRC_CHUNK_BYTES):
                    chunk = raw_view[offset : offset + _CRC_CHUNK_BYTES]
                    fh.write(chunk)
                    crc = zlib.crc32(chunk, crc)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            crc32 = crc & 0xFFFFFFFF

            meta: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "key": canonical_key,
                "kind": kind,
                "dtype": "float32",
                "shape": [int(src.shape[0]), int(src.shape[1]), int(src.shape[2])],
                "nbytes": int(src.nbytes),
                "file_size": file_size,
                "crc32": int(crc32),
            }
            if extra_meta:
                meta.update(extra_meta)
            meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

            if file_size + len(meta_bytes) > max_entry_bytes:
                _unlink_quiet(tmp_arr)
                return False

            with open(tmp_meta, "wb") as fh:
                fh.write(meta_bytes)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

            if cancel is not None and cancel.is_cancelled():
                _unlink_quiet(tmp_arr, tmp_meta)
                return False

            with self._key_lock(digest):
                os.replace(tmp_arr, arr_path)
                os.replace(tmp_meta, meta_path)
            with self._lock:
                self._puts += 1
            self._evict_if_needed(keep=digest)
            return True
        except OSError as exc:
            log.debug("Base cache write failed for %s: %s", arr_path.name, exc)
            _unlink_quiet(tmp_arr, tmp_meta)
            return False
        except BaseException:
            _unlink_quiet(tmp_arr, tmp_meta)
            raise

    def _evict_if_needed(self, *, keep: str | None = None) -> int:
        if not self.enabled:
            return 0
        with self._evict_lock:
            try:
                if self.cache_dir.is_symlink() or not self.cache_dir.is_dir():
                    return 0
                now = time.time()
                valid_stems: set[str] = set()
                entries: list[tuple[int, str, int, Path, Path]] = []
                total_bytes = 0
                for meta_path in self.cache_dir.glob("*.json"):
                    if meta_path.is_symlink():
                        continue
                    stem = meta_path.stem
                    arr_path = self.cache_dir / f"{stem}.npy"
                    if arr_path.is_symlink():
                        continue
                    try:
                        m_st = meta_path.stat()
                        if not arr_path.exists():
                            _unlink_quiet(meta_path)
                            continue
                        a_st = arr_path.stat()
                    except OSError:
                        continue
                    valid_stems.add(stem)
                    size = int(m_st.st_size) + int(a_st.st_size)
                    mtime_ns = max(int(m_st.st_mtime_ns), int(a_st.st_mtime_ns))
                    entries.append((mtime_ns, stem, size, arr_path, meta_path))
                    total_bytes += size

                # Sweep orphan .npy files (no matching .json, older than 60s) and stale .tmp.* files (> 300s).
                for npy_path in self.cache_dir.glob("*.npy"):
                    if npy_path.is_symlink() or npy_path.stem in valid_stems:
                        continue
                    try:
                        if now - npy_path.stat().st_mtime > _ORPHAN_NPY_MAX_AGE_S:
                            _unlink_quiet(npy_path)
                    except OSError:
                        continue
                for tmp_path in self.cache_dir.glob("*.tmp.*"):
                    if tmp_path.is_symlink():
                        continue
                    try:
                        if now - tmp_path.stat().st_mtime > _STALE_TMP_MAX_AGE_S:
                            _unlink_quiet(tmp_path)
                    except OSError:
                        continue

                if total_bytes <= self.max_bytes:
                    return 0

                entries.sort(key=lambda item: (item[0], item[1]))
                removed = 0
                for _mtime_ns, stem, size, arr_path, meta_path in entries:
                    if total_bytes <= self.max_bytes:
                        break
                    if keep is not None and stem == keep:
                        continue
                    _unlink_quiet(arr_path, meta_path)
                    total_bytes -= size
                    removed += 1
                if removed:
                    with self._lock:
                        self._evictions += removed
                return removed
            except OSError:
                return 0

    def get_decoded(
        self,
        source_fp_token: str,
        *,
        half_size: bool,
        demosaic_tag: str,
        source_path: str | Path | None = None,
    ) -> DecodedSource | None:
        """Load a cached DecodedSource from in-flight async queue or disk."""
        canonical_key = _make_canonical_key(
            source_fp_token=source_fp_token,
            kind="decode",
            half_size=bool(half_size),
            demosaic_tag=str(demosaic_tag),
            source_path=source_path,
        )
        with self._lock:
            inflight = self._inflight_decoded.get(canonical_key)
            if inflight is not None:
                self._hits += 1
                return inflight[0]

        hit = self._read_entry(
            source_fp_token=source_fp_token,
            kind="decode",
            half_size=bool(half_size),
            demosaic_tag=str(demosaic_tag),
            source_path=source_path,
        )
        if hit is None:
            return None
        arr, meta = hit
        exif_b64 = meta.get("exif_bytes_b64")
        exif_bytes: bytes | None = None
        if isinstance(exif_b64, str) and exif_b64:
            try:
                decoded_exif = base64.b64decode(exif_b64)
                if len(decoded_exif) <= _MAX_EXIF_BYTES:
                    exif_bytes = decoded_exif
            except Exception:
                exif_bytes = None
        h, w = int(arr.shape[0]), int(arr.shape[1])
        return DecodedSource(
            linear_rec2020=arr,
            width=w,
            height=h,
            exif_bytes=exif_bytes,
            exif_summary=str(meta.get("exif_summary", "unavailable")),
            as_shot_kelvin=int(meta["as_shot_kelvin"]) if meta.get("as_shot_kelvin") else None,
            is_raw=bool(meta.get("is_raw", False)),
            half_size=bool(meta.get("half_size", half_size)),
            native_width=int(meta.get("native_width", w) or w),
            native_height=int(meta.get("native_height", h) or h),
            demosaic_used=str(demosaic_tag),
        )

    def _put_decoded_sync(
        self,
        source_fp_token: str,
        decoded: DecodedSource,
        *,
        half_size: bool,
        demosaic_tag: str,
        source_path: str | Path | None = None,
        cancel: CancelToken | None = None,
    ) -> bool:
        """Persist a decoded float32 frame and its metadata atomically."""
        exif_b64: str | None = None
        if decoded.exif_bytes and len(decoded.exif_bytes) <= _MAX_EXIF_BYTES:
            exif_b64 = base64.b64encode(decoded.exif_bytes).decode("ascii")
        extra_meta = {
            "width": int(decoded.width),
            "height": int(decoded.height),
            "exif_bytes_b64": exif_b64,
            "exif_summary": str(decoded.exif_summary),
            "as_shot_kelvin": int(decoded.as_shot_kelvin) if decoded.as_shot_kelvin else None,
            "is_raw": bool(decoded.is_raw),
            "half_size": bool(decoded.half_size),
            "native_width": int(decoded.native_width),
            "native_height": int(decoded.native_height),
        }
        return self._write_entry(
            source_fp_token=source_fp_token,
            kind="decode",
            half_size=bool(half_size),
            demosaic_tag=str(demosaic_tag),
            arr=decoded.linear_rec2020,
            source_path=source_path,
            extra_meta=extra_meta,
            cancel=cancel,
        )

    def put_decoded(
        self,
        source_fp_token: str,
        decoded: DecodedSource,
        *,
        half_size: bool,
        demosaic_tag: str,
        source_path: str | Path | None = None,
        cancel: CancelToken | None = None,
        async_write: bool = False,
    ) -> bool:
        """Persist a decoded float32 frame and its metadata atomically.

        When ``async_write=True``, enqueue on a single bounded daemon writer thread
        (max queue depth ``_ASYNC_QUEUE_MAX``); falls back to synchronous write when
        the queue is full or the cache is closed.
        """
        if not async_write:
            return self._put_decoded_sync(
                source_fp_token,
                decoded,
                half_size=half_size,
                demosaic_tag=demosaic_tag,
                source_path=source_path,
                cancel=cancel,
            )
        if not self.enabled or not source_fp_token:
            return False
        if cancel is not None and cancel.is_cancelled():
            return False

        max_entry_bytes = self.max_bytes // 4
        if max_entry_bytes <= 0 or int(decoded.linear_rec2020.nbytes) > max_entry_bytes:
            return False

        canonical_key = _make_canonical_key(
            source_fp_token=source_fp_token,
            kind="decode",
            half_size=bool(half_size),
            demosaic_tag=str(demosaic_tag),
            source_path=source_path,
        )
        with self._async_cond:
            if self._async_closed:
                return self._put_decoded_sync(
                    source_fp_token,
                    decoded,
                    half_size=half_size,
                    demosaic_tag=demosaic_tag,
                    source_path=source_path,
                    cancel=cancel,
                )
            if canonical_key in self._inflight_decoded:
                # Deduplicate by key; update pending payload in place.
                self._inflight_decoded[canonical_key] = (
                    decoded,
                    source_fp_token,
                    bool(half_size),
                    str(demosaic_tag),
                    source_path,
                    cancel,
                )
                if canonical_key not in self._async_queue:
                    self._async_queue.append(canonical_key)
                    self._ensure_writer_thread()
                    self._async_cond.notify()
                return True
            if len(self._async_queue) >= _ASYNC_QUEUE_MAX:
                return self._put_decoded_sync(
                    source_fp_token,
                    decoded,
                    half_size=half_size,
                    demosaic_tag=demosaic_tag,
                    source_path=source_path,
                    cancel=cancel,
                )
            self._inflight_decoded[canonical_key] = (
                decoded,
                source_fp_token,
                bool(half_size),
                str(demosaic_tag),
                source_path,
                cancel,
            )
            self._async_queue.append(canonical_key)
            self._ensure_writer_thread()
            self._async_cond.notify()
        return True

    def get_oidn(
        self,
        source_fp_token: str,
        *,
        level: int,
        demosaic_tag: str = "",
        source_path: str | Path | None = None,
    ) -> np.ndarray | None:
        """Load a cached read-only float32 OIDN base pass (level 0 or 1)."""
        if level not in (0, 1):
            return None
        kind = f"oidn_l{level}"
        hit = self._read_entry(
            source_fp_token=source_fp_token,
            kind=kind,
            half_size=(level >= 1),
            demosaic_tag=str(demosaic_tag),
            source_path=source_path,
        )
        if hit is None:
            return None
        return hit[0]

    def put_oidn(
        self,
        source_fp_token: str,
        arr: np.ndarray,
        *,
        level: int,
        demosaic_tag: str = "",
        source_path: str | Path | None = None,
        cancel: CancelToken | None = None,
    ) -> bool:
        """Persist a float32 OIDN base pass (level 0 or 1) atomically."""
        if level not in (0, 1):
            return False
        kind = f"oidn_l{level}"
        return self._write_entry(
            source_fp_token=source_fp_token,
            kind=kind,
            half_size=(level >= 1),
            demosaic_tag=str(demosaic_tag),
            arr=arr,
            source_path=source_path,
            cancel=cancel,
        )
