"""Pixel-blind project registry, NFC photo indexing, and pure-Python RAW preview bytes reader."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import struct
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
    make_photo_id,
    make_project_id,
    make_source_fp,
    normalize_rel_path,
)
from bromidelab.orchestrator.settings import atomic_write_json

logger = logging.getLogger("bromidelab.projects")

MAX_RECENT_PROJECTS = 25
PREVIEW_THUMB_LRU_LIMIT = 128
PREVIEW_THUMB_LRU_MAX_BYTES = 96 * 1024 * 1024
_MAX_DIRECT_PREVIEW_BYTES = 24 * 1024 * 1024
_PICKER_THUMB_MAX_EDGE = 320
_PICKER_THUMB_DIRECT_MAX_BYTES = 256 * 1024
_PICKER_THUMB_DISK_MAX_FILES = 2000
_PICKER_THUMB_TIMEOUT_S = 10.0
_PICKER_THUMB_SUBPROCESS_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"})
_MIN_EXIF_THUMB_BYTES = 1024
_MAX_EXIF_THUMB_BYTES = 512 * 1024
_RAW_SCAN_BYTES = 12 * 1024 * 1024
_MAX_EMBEDDED_JPEG_BYTES = 16 * 1024 * 1024
_MIN_EMBEDDED_JPEG_BYTES = 4 * 1024
_DEFAULT_EDITS = EditParams()

_DIRECT_MIME_MAP: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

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


@dataclass(frozen=True, slots=True)
class OpenedProject:
    """Snapshot of an opened/validated project directory."""

    project_id: str
    name: str
    folder_path: str
    photos: list[PhotoEntry]
    by_id: dict[str, PhotoEntry]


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


def _read_exact_at(fh, offset: int, size: int) -> bytes:
    if offset < 0 or size <= 0 or size > _MAX_EMBEDDED_JPEG_BYTES:
        return b""
    fh.seek(offset)
    return fh.read(size)


def _jpeg_has_exif_orientation(jpeg_bytes: bytes) -> bool:
    """Return True if a JPEG already carries an APP1 Exif Orientation tag (0x0112)."""
    if len(jpeg_bytes) < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        return False
    n = len(jpeg_bytes)
    pos = 2
    while pos + 4 <= n:
        if jpeg_bytes[pos] != 0xFF:
            break
        while pos < n and jpeg_bytes[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = jpeg_bytes[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # EOI / SOS
            break
        if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7):
            continue
        if pos + 2 > n:
            break
        seg_len = (jpeg_bytes[pos] << 8) | jpeg_bytes[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            break
        if marker == 0xE1 and seg_len >= 16:
            seg = jpeg_bytes[pos + 2 : pos + seg_len]
            if seg.startswith(b"Exif\x00\x00"):
                tiff = seg[6:]
                if len(tiff) >= 8:
                    bo = tiff[:2]
                    en = "<" if bo == b"II" else (">" if bo == b"MM" else "")
                    if en:
                        first_ifd = struct.unpack_from(f"{en}I", tiff, 4)[0]
                        if 0 < first_ifd <= len(tiff) - 2:
                            (cnt,) = struct.unpack_from(f"{en}H", tiff, first_ifd)
                            for i in range(min(cnt, 128)):
                                off = first_ifd + 2 + i * 12
                                if off + 12 > len(tiff):
                                    break
                                (tag,) = struct.unpack_from(f"{en}H", tiff, off)
                                if tag == 0x0112:
                                    return True
        pos += seg_len
    return False


def _ensure_jpeg_exif_orientation(jpeg_bytes: bytes, orientation: int) -> bytes:
    """Inject a minimal APP1 EXIF Orientation segment if needed (pure Python)."""
    if orientation not in (2, 3, 4, 5, 6, 7, 8):
        return jpeg_bytes
    if len(jpeg_bytes) < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        return jpeg_bytes
    if _jpeg_has_exif_orientation(jpeg_bytes):
        return jpeg_bytes
    # Little-endian TIFF header (8B) + IFD0 count=1 (2B) + Orientation entry (12B) + next IFD=0 (4B) = 26B
    tiff = (
        b"II"
        + struct.pack("<HI", 42, 8)
        + struct.pack("<H", 1)
        + struct.pack("<HHII", 0x0112, 3, 1, orientation)
        + struct.pack("<I", 0)
    )
    payload = b"Exif\x00\x00" + tiff  # 32B
    seg = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    return jpeg_bytes[:2] + seg + jpeg_bytes[2:]


def _extract_tiff_embedded_jpeg(path: Path) -> bytes | None:
    """Parse TIFF/ARW/DNG/NEF/CR2/RW2 IFDs via seek() to locate embedded JPEG preview bytes."""
    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            header = fh.read(16)
            if len(header) < 8:
                return None
            byte_order = header[:2]
            if byte_order == b"II":
                endian = "<"
            elif byte_order == b"MM":
                endian = ">"
            else:
                return None

            magic = struct.unpack_from(f"{endian}H", header, 2)[0]
            if magic not in (42, 0x0055):  # Standard TIFF (42) or Panasonic RW2 (0x55)
                return None
            first_ifd = struct.unpack_from(f"{endian}I", header, 4)[0]

            visited: set[int] = set()
            queue: list[int] = [first_ifd]
            candidates: list[tuple[int, int]] = []  # (offset, length)
            outer_orientation = 1

            while queue and len(visited) < 32:
                ifd_off = queue.pop(0)
                if ifd_off <= 0 or ifd_off >= file_size - 2 or ifd_off in visited:
                    continue
                is_ifd0 = ifd_off == first_ifd
                visited.add(ifd_off)

                raw_cnt = _read_exact_at(fh, ifd_off, 2)
                if len(raw_cnt) < 2:
                    continue
                (count,) = struct.unpack(f"{endian}H", raw_cnt)
                if count <= 0 or count > 512:
                    continue
                entries = _read_exact_at(fh, ifd_off + 2, count * 12 + 4)
                if len(entries) < count * 12:
                    continue

                jpeg_off = 0
                jpeg_len = 0
                strip_off = 0
                strip_len = 0
                compression = 0

                for i in range(count):
                    base = i * 12
                    tag, typ, cnt, val_raw = struct.unpack_from(f"{endian}HHI4s", entries, base)
                    if typ == 3 and cnt == 1:  # SHORT
                        val = struct.unpack_from(f"{endian}H", val_raw, 0)[0]
                    elif typ == 4 and cnt == 1:  # LONG
                        val = struct.unpack_from(f"{endian}I", val_raw, 0)[0]
                    else:
                        val = struct.unpack_from(f"{endian}I", val_raw, 0)[0]

                    if tag == 274 and is_ifd0 and 1 <= val <= 8:  # Orientation
                        outer_orientation = val
                    elif tag == 259:  # Compression
                        compression = val
                    elif tag == 513:  # JPEGInterchangeFormat
                        jpeg_off = val
                    elif tag == 514:  # JPEGInterchangeFormatLength
                        jpeg_len = val
                    elif tag == 273 and cnt == 1:  # StripOffsets (some DNG/ARW previews)
                        strip_off = val
                    elif tag == 279 and cnt == 1:  # StripByteCounts
                        strip_len = val
                    elif tag in (330, 34665):  # SubIFDs or ExifIFD
                        if cnt == 1:
                            queue.append(val)
                        elif typ == 4 and 1 < cnt <= 16:
                            sub_raw = _read_exact_at(fh, val, cnt * 4)
                            if len(sub_raw) == cnt * 4:
                                queue.extend(struct.unpack(f"{endian}{cnt}I", sub_raw))

                if jpeg_off > 0 and _MIN_EMBEDDED_JPEG_BYTES <= jpeg_len <= _MAX_EMBEDDED_JPEG_BYTES:
                    if jpeg_off + jpeg_len <= file_size:
                        candidates.append((jpeg_off, jpeg_len))
                elif compression in (6, 7) and strip_off > 0 and _MIN_EMBEDDED_JPEG_BYTES <= strip_len <= _MAX_EMBEDDED_JPEG_BYTES:
                    if strip_off + strip_len <= file_size:
                        candidates.append((strip_off, strip_len))

                if len(entries) >= count * 12 + 4:
                    (next_ifd,) = struct.unpack_from(f"{endian}I", entries, count * 12)
                    if next_ifd > 0:
                        queue.append(next_ifd)

            # Prefer a reasonably sized preview (20KB..3MB), else largest valid JPEG candidate.
            candidates.sort(key=lambda t: t[1], reverse=True)
            ordered = [c for c in candidates if 20_000 <= c[1] <= 3_500_000] + [
                c for c in candidates if not (20_000 <= c[1] <= 3_500_000)
            ]
            for off, length in ordered:
                head = _read_exact_at(fh, off, 3)
                if head[:2] != b"\xff\xd8":
                    continue
                blob = _read_exact_at(fh, off, length)
                if blob.startswith(b"\xff\xd8") and blob.rstrip(b"\x00").endswith(b"\xff\xd9"):
                    return _ensure_jpeg_exif_orientation(blob, outer_orientation)
    except OSError:
        return None
    return None


def _extract_raf_embedded_jpeg(path: Path) -> bytes | None:
    """Fujifilm .RAF stores JPEG offset at 0x54 and length at 0x58 (big-endian)."""
    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            header = fh.read(96)
            if len(header) < 92 or not header.startswith(b"FUJIFILMCCD-RAW"):
                return None
            off, length = struct.unpack_from(">II", header, 0x54)
            if off <= 0 or length < _MIN_EMBEDDED_JPEG_BYTES or length > _MAX_EMBEDDED_JPEG_BYTES:
                return None
            if off + length > file_size:
                return None
            blob = _read_exact_at(fh, off, length)
            if blob.startswith(b"\xff\xd8") and blob.rstrip(b"\x00").endswith(b"\xff\xd9"):
                return blob
    except OSError:
        return None
    return None


def _find_jpeg_end(buf: bytes, start: int) -> int | None:
    """Locate EOI (FF D9) for a JPEG starting at start, respecting marker lengths."""
    n = len(buf)
    i = start + 2
    in_scan = False
    while i < n - 1:
        if not in_scan:
            if buf[i] != 0xFF:
                return None
            while i < n and buf[i] == 0xFF:
                i += 1
            if i >= n:
                return None
            marker = buf[i]
            i += 1
            if marker == 0xD9:
                return i
            if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7):
                continue
            if i + 2 > n:
                return None
            seg_len = (buf[i] << 8) | buf[i + 1]
            if seg_len < 2 or i + seg_len > n:
                return None
            i += seg_len
            if marker == 0xDA:  # Start Of Scan
                in_scan = True
        else:
            pos = buf.find(b"\xff\xd9", i)
            if pos == -1:
                return None
            return pos + 2
    return None


def _scan_raw_for_jpeg_bytes(path: Path) -> bytes | None:
    """Fallback pure-Python JPEG SOI..EOI marker scanner over the leading bytes of a RAW file."""
    try:
        with path.open("rb") as fh:
            buf = fh.read(_RAW_SCAN_BYTES)
    except OSError:
        return None

    best: bytes | None = None
    pos = 0
    while True:
        soi = buf.find(b"\xff\xd8\xff", pos)
        if soi == -1 or soi + 16 >= len(buf):
            break
        marker_next = buf[soi + 3]
        if marker_next in (0xE0, 0xE1, 0xDB, 0xC0, 0xC4, 0xEE):
            end = _find_jpeg_end(buf, soi)
            if end is not None:
                size = end - soi
                if _MIN_EMBEDDED_JPEG_BYTES <= size <= _MAX_EMBEDDED_JPEG_BYTES:
                    if best is None or size > len(best):
                        best = buf[soi:end]
                        if size >= 25_000:
                            break
                    pos = end
                    continue
        pos = soi + 3
    return best


def _extract_jpeg_exif_thumbnail(path: Path) -> bytes | None:
    """Extract embedded APP1 EXIF IFD1 JPEG thumbnail via seek() (pure Python)."""
    try:
        with path.open("rb") as fh:
            if fh.read(2) != b"\xff\xd8":
                return None
            for _ in range(128):
                b = fh.read(1)
                if b != b"\xff":
                    return None
                while b == b"\xff":
                    b = fh.read(1)
                    if not b:
                        return None
                marker = b[0]
                if marker in (0xD9, 0xDA):  # EOI / SOS
                    return None
                if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7):
                    continue
                len_bytes = fh.read(2)
                if len(len_bytes) < 2:
                    return None
                seg_len = (len_bytes[0] << 8) | len_bytes[1]
                if seg_len < 2:
                    return None
                payload_len = seg_len - 2
                if marker != 0xE1 or payload_len < 14:
                    fh.seek(payload_len, os.SEEK_CUR)
                    continue
                seg = fh.read(payload_len)
                if len(seg) < payload_len:
                    return None
                if not seg.startswith(b"Exif\x00\x00"):
                    continue
                tiff = seg[6:]
                if len(tiff) < 8:
                    return None
                bo = tiff[:2]
                if bo == b"II":
                    endian = "<"
                elif bo == b"MM":
                    endian = ">"
                else:
                    return None
                if struct.unpack_from(f"{endian}H", tiff, 2)[0] != 42:
                    return None
                ifd0 = struct.unpack_from(f"{endian}I", tiff, 4)[0]
                if ifd0 <= 0 or ifd0 + 2 > len(tiff):
                    return None
                (cnt0,) = struct.unpack_from(f"{endian}H", tiff, ifd0)
                if cnt0 > 512 or ifd0 + 2 + cnt0 * 12 + 4 > len(tiff):
                    return None
                orient0 = 0
                for i in range(cnt0):
                    off = ifd0 + 2 + i * 12
                    tag, typ, cnt, val_raw = struct.unpack_from(f"{endian}HHI4s", tiff, off)
                    if tag == 274 and typ == 3 and cnt == 1:
                        orient0 = struct.unpack_from(f"{endian}H", val_raw, 0)[0]
                (ifd1,) = struct.unpack_from(f"{endian}I", tiff, ifd0 + 2 + cnt0 * 12)
                if ifd1 <= 0 or ifd1 + 2 > len(tiff):
                    return None
                (cnt1,) = struct.unpack_from(f"{endian}H", tiff, ifd1)
                if cnt1 > 512 or ifd1 + 2 + cnt1 * 12 > len(tiff):
                    return None
                jpeg_off = 0
                jpeg_len = 0
                orient1 = 0
                for i in range(cnt1):
                    off = ifd1 + 2 + i * 12
                    tag, typ, cnt, val_raw = struct.unpack_from(f"{endian}HHI4s", tiff, off)
                    if typ == 3 and cnt == 1:
                        val = struct.unpack_from(f"{endian}H", val_raw, 0)[0]
                    else:
                        val = struct.unpack_from(f"{endian}I", val_raw, 0)[0]
                    if tag == 513:
                        jpeg_off = val
                    elif tag == 514:
                        jpeg_len = val
                    elif tag == 274 and typ == 3 and cnt == 1:
                        orient1 = val
                if jpeg_off <= 0 or not (_MIN_EXIF_THUMB_BYTES <= jpeg_len <= _MAX_EXIF_THUMB_BYTES):
                    return None
                if jpeg_off + jpeg_len > len(tiff):
                    return None
                blob = tiff[jpeg_off : jpeg_off + jpeg_len]
                if blob.startswith(b"\xff\xd8") and blob.rstrip(b"\x00").endswith(b"\xff\xd9"):
                    return _ensure_jpeg_exif_orientation(blob, orient1 or orient0)
                return None
    except OSError:
        return None
    return None


def extract_embedded_preview_bytes(
    path: Path,
    *,
    prefer_exif_thumb: bool = False,
    max_direct_bytes: int = _MAX_DIRECT_PREVIEW_BYTES,
) -> tuple[bytes, str] | None:
    """Return (image_bytes, mime_type) using pure-Python reads (zero pixel libraries)."""
    ext = path.suffix.lower()
    if prefer_exif_thumb and ext in (".jpg", ".jpeg"):
        exif_thumb = _extract_jpeg_exif_thumbnail(path)
        if exif_thumb is not None:
            return exif_thumb, "image/jpeg"
    if ext in _DIRECT_MIME_MAP:
        try:
            if path.stat().st_size > max_direct_bytes:
                return None
            return path.read_bytes(), _DIRECT_MIME_MAP[ext]
        except OSError:
            return None

    if ext in RAW_EXTENSIONS:
        blob = _extract_raf_embedded_jpeg(path) if ext == ".raf" else None
        if blob is None:
            blob = _extract_tiff_embedded_jpeg(path)
        if blob is None:
            blob = _scan_raw_for_jpeg_bytes(path)
        if blob is not None:
            return blob, "image/jpeg"
        return None

    if ext in (".tif", ".tiff"):
        blob = _extract_tiff_embedded_jpeg(path)
        if blob is not None:
            return blob, "image/jpeg"
    return None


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
        self._seed_if_missing()

    def _load_entries_locked(self) -> list[dict[str, Any]]:
        if not self.projects_file.exists():
            return []
        try:
            raw = json.loads(self.projects_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [x for x in raw if isinstance(x, dict) and isinstance(x.get("path"), str)]
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", self.projects_file, exc)
        return []

    def _save_entries_locked(self, items: list[dict[str, Any]]) -> None:
        atomic_write_json(self.projects_file, items[:MAX_RECENT_PROJECTS])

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
                initial.append(
                    {
                        "project_id": make_project_id(resolved),
                        "path": str(resolved),
                        "name": resolved.name,
                        "last_opened": time.time(),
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

    def _record_project(self, resolved_dir: Path, project_id: str) -> None:
        target = str(resolved_dir)
        with self._lock:
            items = self._load_entries_locked()
            filtered = [x for x in items if self._resolve_path_str(x["path"]) != target]
            filtered.insert(
                0,
                {
                    "project_id": project_id,
                    "path": target,
                    "name": resolved_dir.name or target,
                    "last_opened": time.time(),
                },
            )
            self._save_entries_locked(filtered)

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
        """Validate folder, index supported images with NFC photo_id and source_fp, and record recent."""
        raw_str = str(folder_path).strip()
        if not raw_str:
            raise ValueError("Folder path is required")
        resolved = Path(raw_str).expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise ValueError(f"Not a valid folder: {folder_path}")
        if _is_blocked_system_dir(resolved):
            raise ValueError(f"System directory cannot be opened: {resolved}")

        project_id = make_project_id(resolved)
        files = list_supported_images(resolved)
        photos: list[PhotoEntry] = []
        by_id: dict[str, PhotoEntry] = {}
        for f in files:
            if f.is_symlink():
                try:
                    f_resolved = f.resolve()
                except OSError:
                    continue
                if f_resolved.parent != resolved or _is_blocked_system_dir(f_resolved):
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
            )
            photos.append(entry)
            by_id[pid] = entry

        self._record_project(resolved, project_id)
        return OpenedProject(
            project_id=project_id,
            name=resolved.name or str(resolved),
            folder_path=str(resolved),
            photos=photos,
            by_id=by_id,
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
                has_edit = bool(st.exported_file) or st.edits != _DEFAULT_EDITS
                return has_edit, st.edits.stock_id, str(st.edits.film_mode)

        # Fallback: inspect legacy .cache/ui/<folder>/<stem>/state.json metadata read-only
        if legacy_dir_checked:
            check_legacy = legacy_cache_exists and self._legacy_cache_dir is not None
        else:
            check_legacy = self._legacy_cache_dir is not None and self._legacy_cache_dir.is_dir()
        if check_legacy and self._legacy_cache_dir is not None:
            if legacy_folder_dir is None:
                key = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:12]
                legacy_folder_dir = self._legacy_cache_dir / "_folders" / f"{resolved.name}_{key}"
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
                        has_edit = bool(exported) or parsed != _DEFAULT_EDITS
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
        files: list[Path] = []
        for f in raw_files:
            if f.is_symlink():
                try:
                    f_resolved = f.resolve()
                except OSError:
                    continue
                if f_resolved.parent != resolved or _is_blocked_system_dir(f_resolved):
                    continue
            files.append(f)
        raw_count = sum(1 for f in files if f.suffix.lower() in RAW_EXTENSIONS)
        edited_count = 0
        last_stock_name: str | None = None
        photo_meta: dict[str, dict[str, Any]] = {}
        legacy_cache_exists = self._legacy_cache_dir is not None and self._legacy_cache_dir.is_dir()
        legacy_folder_dir: Path | None = None
        if legacy_cache_exists and self._legacy_cache_dir is not None:
            key = hashlib.sha1(str(resolved).encode("utf-8")).hexdigest()[:12]
            legacy_folder_dir = self._legacy_cache_dir / "_folders" / f"{resolved.name}_{key}"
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
        out: list[dict[str, Any]] = []
        for entry in entries:
            info = self._summarize_folder(
                Path(entry["path"]),
                active_project_id=active_project_id,
                include_photo_meta=False,
            )
            out.append(
                {
                    "project_id": info["project_id"] or entry.get("project_id"),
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
            tmp = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                self._picker_thumb_dir.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(blob)
                os.replace(tmp, cache_path)
            except OSError as exc:
                logger.debug("Failed to persist picker_thumb cache for %s: %s", candidate.name, exc)
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                return blob
            with self._picker_disk_lock:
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
        if (
            candidate.parent != resolved_dir
            or not candidate.is_file()
            or candidate.name.startswith(".")
            or candidate.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS
        ):
            # Retry matching via NFC-normalized filename for macOS NFD paths.
            matched: Path | None = None
            for p in list_supported_images(resolved_dir):
                if normalize_rel_path(p.name) == norm_name:
                    matched = p
                    break
            if matched is None:
                return None
            candidate = matched.resolve()
            if (
                candidate.parent != resolved_dir
                or not candidate.is_file()
                or candidate.name.startswith(".")
                or candidate.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS
            ):
                return None

        # Check legacy cached thumbnails if present (pure bytes read, zero pixel decode).
        if self._legacy_cache_dir is not None and self._legacy_cache_dir.is_dir():
            import hashlib

            key = hashlib.sha1(str(resolved_dir).encode("utf-8")).hexdigest()[:12]
            for base in (
                self._legacy_cache_dir / "_folders" / f"{resolved_dir.name}_{key}" / candidate.stem,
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
            exif_thumb = _extract_jpeg_exif_thumbnail(candidate)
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
