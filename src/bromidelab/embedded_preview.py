"""Pure-stdlib binary JPEG/EXIF/TIFF/RAF embedded preview parser (zero pixel libraries)."""

from __future__ import annotations

import os
from pathlib import Path
import struct

from bromidelab.contracts import RAW_EXTENSIONS

MAX_DIRECT_PREVIEW_BYTES = 24 * 1024 * 1024
_MIN_EXIF_THUMB_BYTES = 1024
_MAX_EXIF_THUMB_BYTES = 512 * 1024
_RAW_SCAN_BYTES = 12 * 1024 * 1024
_MAX_EMBEDDED_JPEG_BYTES = 16 * 1024 * 1024
_MIN_EMBEDDED_JPEG_BYTES = 4 * 1024

DIRECT_MIME_MAP: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def _read_exact_at(fh, offset: int, size: int) -> bytes:
    if offset < 0 or size <= 0 or size > _MAX_EMBEDDED_JPEG_BYTES:
        return b""
    fh.seek(offset)
    return fh.read(size)


def _tiff_endian(header: bytes) -> str:
    bo = header[:2]
    if bo == b"II":
        return "<"
    if bo == b"MM":
        return ">"
    return ""


def jpeg_has_exif_orientation(jpeg_bytes: bytes) -> bool:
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
                    en = _tiff_endian(tiff)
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
    if jpeg_has_exif_orientation(jpeg_bytes):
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
            endian = _tiff_endian(header)
            if not endian:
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
                    else:  # LONG or pointer offset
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
                elif (
                    compression in (6, 7)
                    and strip_off > 0
                    and _MIN_EMBEDDED_JPEG_BYTES <= strip_len <= _MAX_EMBEDDED_JPEG_BYTES
                ):
                    if strip_off + strip_len <= file_size:
                        candidates.append((strip_off, strip_len))

                if len(entries) >= count * 12 + 4:
                    (next_ifd,) = struct.unpack_from(f"{endian}I", entries, count * 12)
                    if next_ifd > 0:
                        queue.append(next_ifd)

            # Prefer a reasonably sized preview (20KB..3.5MB), else largest valid JPEG candidate.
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


def extract_jpeg_exif_thumbnail(path: Path) -> bytes | None:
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
                endian = _tiff_endian(tiff)
                if not endian:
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
    max_direct_bytes: int = MAX_DIRECT_PREVIEW_BYTES,
) -> tuple[bytes, str] | None:
    """Return (image_bytes, mime_type) using pure-Python reads (zero pixel libraries)."""
    ext = path.suffix.lower()
    if prefer_exif_thumb and ext in (".jpg", ".jpeg"):
        exif_thumb = extract_jpeg_exif_thumbnail(path)
        if exif_thumb is not None:
            return exif_thumb, "image/jpeg"
    if ext in DIRECT_MIME_MAP:
        try:
            if path.stat().st_size > max_direct_bytes:
                return None
            return path.read_bytes(), DIRECT_MIME_MAP[ext]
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
