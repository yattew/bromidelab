"""Pixel-blind EXIF header metadata indexer and auto-burst detector.

Reads only the first header bytes of RAW/TIFF/JPEG files using pure Python stdlib
so large folders become filterable by Month/Day, Location, Camera, and ISO before
any RAW pixel decode occurs.

STRICT INVARIANT: This module MUST NOT import numpy, cv2, PIL, rawpy, pyoidn,
scipy, colour, bromidelab.adapters, or bromidelab.pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import struct
import threading
from typing import Any

from bromidelab.fs_utils import atomic_write_json

logger = logging.getLogger("bromidelab.metadata_index")

_MAX_HEADER_BYTES = 512 * 1024
_MAX_EXIF_READ_BYTES = 4 * 1024 * 1024
_CANON_CR3_UUID = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48")
_EXIF_MAKE = 0x010F
_EXIF_MODEL = 0x0110
_EXIF_DATETIME = 0x0132
_EXIF_IFD_PTR = 0x8769
_EXIF_GPS_PTR = 0x8825
_EXIF_EXPOSURE_TIME = 0x829A
_EXIF_FNUMBER = 0x829D
_EXIF_ISO = 0x8827
_EXIF_ISO_REI = 0x8832
_EXIF_DT_ORIG = 0x9003
_EXIF_FOCAL = 0x920A
_EXIF_LENS_MODEL = 0xA434
_GPS_LAT_REF = 0x0001
_GPS_LAT = 0x0002
_GPS_LON_REF = 0x0003
_GPS_LON = 0x0004

_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}


def _read_ifd(buf: bytes, tiff_start: int, ifd_rel: int, endian: str) -> dict[int, tuple[int, int, bytes]]:
    abs_off = tiff_start + ifd_rel
    if abs_off < tiff_start or abs_off + 2 > len(buf):
        return {}
    count = struct.unpack_from(endian + "H", buf, abs_off)[0]
    if count > 512:
        return {}
    entries: dict[int, tuple[int, int, bytes]] = {}
    pos = abs_off + 2
    for _ in range(count):
        if pos + 12 > len(buf):
            break
        tag, typ, cnt = struct.unpack_from(endian + "HHI", buf, pos)
        val_field = buf[pos + 8 : pos + 12]
        size = _TYPE_SIZES.get(typ, 0) * cnt
        if size <= 0 or size > 4096:
            pos += 12
            continue
        if size <= 4:
            raw_val = val_field[:size]
        else:
            val_rel = struct.unpack_from(endian + "I", val_field, 0)[0]
            val_abs = tiff_start + val_rel
            if val_abs < tiff_start or val_abs + size > len(buf):
                pos += 12
                continue
            raw_val = buf[val_abs : val_abs + size]
        entries[tag] = (typ, cnt, raw_val)
        pos += 12
    return entries


def _decode_str(entry: tuple[int, int, bytes] | None) -> str:
    if not entry:
        return ""
    return entry[2].split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()


def _decode_uint(entry: tuple[int, int, bytes] | None, endian: str) -> int | None:
    if not entry:
        return None
    typ, cnt, raw = entry
    if cnt < 1:
        return None
    try:
        if typ == 3 and len(raw) >= 2:
            return int(struct.unpack_from(endian + "H", raw, 0)[0])
        if typ == 4 and len(raw) >= 4:
            return int(struct.unpack_from(endian + "I", raw, 0)[0])
    except struct.error:
        return None
    return None


def _decode_rationals(entry: tuple[int, int, bytes] | None, endian: str, max_items: int = 3) -> list[float]:
    if not entry:
        return []
    typ, cnt, raw = entry
    if typ not in (5, 10) or cnt < 1:
        return []
    fmt = endian + ("II" if typ == 5 else "ii")
    out: list[float] = []
    for idx in range(min(cnt, max_items)):
        off = idx * 8
        if off + 8 > len(raw):
            break
        num, den = struct.unpack_from(fmt, raw, off)
        if den == 0:
            return []
        out.append(num / den)
    return out


def _dms_to_deg(vals: list[float], ref: str, *, is_lat: bool = False) -> float | None:
    if len(vals) != 3:
        return None
    r = (ref or "").strip().upper()
    valid_refs = ("N", "S") if is_lat else ("E", "W")
    if r not in valid_refs:
        return None
    deg = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
    if r in ("S", "W"):
        deg = -deg
    limit = 90.0 if is_lat else 180.0
    if not math.isfinite(deg) or not (-limit <= deg <= limit):
        return None
    return round(deg, 5)


def _find_tiff_header(buf: bytes) -> tuple[int, str, int] | None:
    if len(buf) < 8:
        return None
    # JPEG APP1 EXIF marker
    if buf[:2] == b"\xff\xd8":
        pos = 2
        while pos + 4 <= len(buf):
            if buf[pos] != 0xFF:
                break
            while pos + 1 < len(buf) and buf[pos + 1] == 0xFF:
                pos += 1
            if pos + 2 > len(buf):
                break
            marker = buf[pos + 1]
            if marker == 0xDA or marker == 0xD9:
                break
            if marker in (0x01,) or (0xD0 <= marker <= 0xD7):
                pos += 2
                continue
            if pos + 4 > len(buf):
                break
            seg_len = struct.unpack_from(">H", buf, pos + 2)[0]
            if seg_len < 2 or pos + 2 + seg_len > len(buf):
                break
            if marker == 0xE1 and seg_len >= 8 and buf[pos + 4 : pos + 10] == b"Exif\x00\x00":
                tiff_start = pos + 10
                if tiff_start + 8 <= len(buf):
                    byte_order = buf[tiff_start : tiff_start + 2]
                    endian = "<" if byte_order == b"II" else ">" if byte_order == b"MM" else ""
                    if endian:
                        magic = struct.unpack_from(endian + "H", buf, tiff_start + 2)[0]
                        if magic == 0x002A:
                            ifd0 = struct.unpack_from(endian + "I", buf, tiff_start + 4)[0]
                            return tiff_start, endian, ifd0
            pos += 2 + seg_len
        return None

    # TIFF / RAW containers (ARW, DNG, CR2, NEF, ORF, RW2)
    sig = buf[:4]
    if sig in (b"II*\x00", b"IIRO", b"IIRS", b"IIU\x00"):
        endian = "<"
        ifd0 = struct.unpack_from("<I", buf, 4)[0]
        return 0, endian, ifd0
    if sig == b"MM\x00*":
        endian = ">"
        ifd0 = struct.unpack_from(">I", buf, 4)[0]
        return 0, endian, ifd0
    return None


def _format_shutter(sec: float | None) -> str:
    if sec is None or sec <= 0:
        return ""
    if sec >= 1.0:
        return f"{sec:.1f}s".replace(".0s", "s")
    denom = round(1.0 / sec)
    return f"1/{denom}s" if denom > 0 else ""


def _parse_exif_dt(raw: str) -> tuple[str, str, str, float | None]:
    txt = (raw or "").strip()
    if len(txt) < 10:
        return "", "", "", None
    for fmt, n in (
        ("%Y:%m:%d %H:%M:%S", 19),
        ("%Y-%m-%d %H:%M:%S", 19),
        ("%Y-%m-%dT%H:%M:%S", 19),
        ("%Y:%m:%d %H:%M", 16),
    ):
        if len(txt) < n:
            continue
        try:
            dt = datetime.strptime(txt[:n], fmt).replace(tzinfo=timezone.utc)
            return (
                dt.strftime("%Y-%m-%dT%H:%M:%S"),
                dt.strftime("%Y-%m"),
                dt.strftime("%Y-%m-%d"),
                dt.timestamp(),
            )
        except ValueError:
            continue
    return "", "", "", None


def _fmt_gps_label(lat: float, lon: float) -> str:
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.2f}°{ns}, {abs(lon):.2f}°{ew}"


def _be_uint(buf: bytes, pos: int, nbytes: int) -> int:
    if nbytes <= 0:
        return 0
    return int.from_bytes(buf[pos : pos + nbytes], "big", signed=False)


def _iter_bmff_boxes(fh: Any, start: int, end: int, *, max_boxes: int = 256):
    pos = start
    for _ in range(max_boxes):
        if pos + 8 > end:
            return
        fh.seek(pos)
        hdr = fh.read(8)
        if len(hdr) < 8:
            return
        size, btype = struct.unpack(">I4s", hdr)
        hdr_len = 8
        if size == 1:
            ext = fh.read(8)
            if len(ext) < 8:
                return
            size = struct.unpack(">Q", ext)[0]
            hdr_len = 16
        elif size == 0:
            size = end - pos
        if size < hdr_len or pos + size > end:
            return
        yield btype, pos + hdr_len, pos + size
        pos += size


def _iter_mem_boxes(buf: bytes, start: int, end: int, *, max_boxes: int = 256):
    pos = start
    for _ in range(max_boxes):
        if pos + 8 > end:
            return
        size, btype = struct.unpack_from(">I4s", buf, pos)
        hdr_len = 8
        if size == 1:
            if pos + 16 > end:
                return
            size = struct.unpack_from(">Q", buf, pos + 8)[0]
            hdr_len = 16
        elif size == 0:
            size = end - pos
        if size < hdr_len or pos + size > end:
            return
        yield btype, pos + hdr_len, pos + size
        pos += size


def _parse_tiff_blob_header(blob: bytes) -> tuple[int, str, int] | None:
    if blob.startswith(b"Exif\x00\x00"):
        blob = blob[6:]
    if len(blob) < 8:
        return None
    byte_order = blob[:2]
    endian = "<" if byte_order == b"II" else ">" if byte_order == b"MM" else ""
    if not endian:
        return None
    magic = struct.unpack_from(endian + "H", blob, 2)[0]
    if magic not in (0x002A, 0x4F52, 0x5352, 0x0055):
        return None
    ifd0 = struct.unpack_from(endian + "I", blob, 4)[0]
    return 0, endian, ifd0


def _extract_exif_fields(
    ifd0: dict[int, tuple[int, int, bytes]],
    exif_ifd: dict[int, tuple[int, int, bytes]],
    gps_ifd: dict[int, tuple[int, int, bytes]],
    endian_ifd0: str,
    endian_exif: str | None = None,
    endian_gps: str | None = None,
) -> dict[str, Any]:
    e_ex = endian_exif or endian_ifd0
    e_gp = endian_gps or endian_ifd0
    dt_raw = _decode_str(exif_ifd.get(_EXIF_DT_ORIG)) or _decode_str(ifd0.get(_EXIF_DATETIME))
    capture_iso, year_month, day, capture_epoch = _parse_exif_dt(dt_raw)
    camera = _decode_str(ifd0.get(_EXIF_MODEL)) or _decode_str(ifd0.get(_EXIF_MAKE))
    lens = _decode_str(exif_ifd.get(_EXIF_LENS_MODEL))
    iso = _decode_uint(exif_ifd.get(_EXIF_ISO), e_ex) or _decode_uint(exif_ifd.get(_EXIF_ISO_REI), e_ex)
    f_vals = _decode_rationals(exif_ifd.get(_EXIF_FNUMBER), e_ex, 1)
    shutter_vals = _decode_rationals(exif_ifd.get(_EXIF_EXPOSURE_TIME), e_ex, 1)
    focal_vals = _decode_rationals(exif_ifd.get(_EXIF_FOCAL), e_ex, 1)

    lat_deg = _dms_to_deg(
        _decode_rationals(gps_ifd.get(_GPS_LAT), e_gp, 3),
        _decode_str(gps_ifd.get(_GPS_LAT_REF)),
        is_lat=True,
    )
    lon_deg = _dms_to_deg(
        _decode_rationals(gps_ifd.get(_GPS_LON), e_gp, 3),
        _decode_str(gps_ifd.get(_GPS_LON_REF)),
        is_lat=False,
    )
    if lat_deg == 0.0 and lon_deg == 0.0:
        lat_deg = lon_deg = None
    out: dict[str, Any] = {}
    if capture_iso:
        out["capture_iso"] = capture_iso
        out["year_month"] = year_month
        out["day"] = day
    if capture_epoch is not None:
        out["capture_epoch"] = capture_epoch
    if camera:
        out["camera"] = camera
    if lens:
        out["lens"] = lens
    if iso:
        out["iso"] = int(iso)
    if f_vals and f_vals[0] > 0:
        out["f_stop"] = round(f_vals[0], 1)
    if shutter_vals:
        sh = _format_shutter(shutter_vals[0])
        if sh:
            out["shutter"] = sh
    if focal_vals and focal_vals[0] > 0:
        out["focal_mm"] = round(focal_vals[0])
    if lat_deg is not None and lon_deg is not None:
        out["gps_lat"] = lat_deg
        out["gps_lon"] = lon_deg
        out["location_label"] = _fmt_gps_label(lat_deg, lon_deg)
    return out


def _parse_tiff_container(buf: bytes, tiff_start: int, endian: str, ifd0_rel: int) -> dict[str, Any]:
    ifd0 = _read_ifd(buf, tiff_start, ifd0_rel, endian)
    exif_ptr = _decode_uint(ifd0.get(_EXIF_IFD_PTR), endian)
    gps_ptr = _decode_uint(ifd0.get(_EXIF_GPS_PTR), endian)
    exif_ifd = _read_ifd(buf, tiff_start, exif_ptr, endian) if exif_ptr else {}
    gps_ifd = _read_ifd(buf, tiff_start, gps_ptr, endian) if gps_ptr else {}
    return _extract_exif_fields(ifd0, exif_ifd, gps_ifd, endian)


def _parse_png_exif(fh: Any, file_size: int) -> dict[str, Any]:
    pos = 8
    for _ in range(512):
        if pos + 8 > file_size:
            return {}
        fh.seek(pos)
        hdr = fh.read(8)
        if len(hdr) < 8:
            return {}
        clen, ctype = struct.unpack(">I4s", hdr)
        if ctype == b"IEND":
            return {}
        if ctype == b"eXIf" and 8 <= clen <= _MAX_HEADER_BYTES:
            data = fh.read(clen)
            if data.startswith(b"Exif\x00\x00"):
                data = data[6:]
            parsed_hdr = _parse_tiff_blob_header(data)
            if parsed_hdr is not None:
                return _parse_tiff_container(data, *parsed_hdr)
            return {}
        pos += 12 + clen
    return {}


def _parse_webp_exif(fh: Any, file_size: int) -> dict[str, Any]:
    pos = 12
    for _ in range(256):
        if pos + 8 > file_size:
            return {}
        fh.seek(pos)
        hdr = fh.read(8)
        if len(hdr) < 8:
            return {}
        fourcc, csize = struct.unpack("<4sI", hdr)
        if fourcc == b"EXIF" and 8 <= csize <= _MAX_HEADER_BYTES:
            data = fh.read(csize)
            if data.startswith(b"Exif\x00\x00"):
                data = data[6:]
            parsed_hdr = _parse_tiff_blob_header(data)
            if parsed_hdr is not None:
                return _parse_tiff_container(data, *parsed_hdr)
            return {}
        pos += 8 + csize + (csize & 1)
    return {}


def _parse_raf_exif(fh: Any, file_size: int) -> dict[str, Any]:
    fh.seek(84)
    raw = fh.read(8)
    if len(raw) < 8:
        return {}
    jpeg_off, jpeg_len = struct.unpack(">II", raw)
    if jpeg_off == 0 or jpeg_len < 16 or jpeg_off >= file_size:
        return {}
    fh.seek(jpeg_off)
    jbuf = fh.read(min(jpeg_len, _MAX_HEADER_BYTES))
    hdr = _find_tiff_header(jbuf)
    if hdr is None:
        return {}
    return _parse_tiff_container(jbuf, *hdr)


def _parse_heif_meta_exif(fh: Any, meta_start: int, meta_end: int, file_size: int) -> dict[str, Any]:
    iinf_buf = b""
    iloc_buf = b""
    idat_start: int | None = None
    for btype, bstart, bend in _iter_bmff_boxes(fh, meta_start, meta_end):
        size = bend - bstart
        if btype == b"iinf" and size <= 512 * 1024:
            fh.seek(bstart)
            iinf_buf = fh.read(size)
        elif btype == b"iloc" and size <= 512 * 1024:
            fh.seek(bstart)
            iloc_buf = fh.read(size)
        elif btype == b"idat":
            idat_start = bstart
    if not iinf_buf or not iloc_buf:
        return {}

    # Parse iinf -> find item_id where item_type == b"Exif"
    exif_item_id: int | None = None
    iv = iinf_buf[0]
    ipos = 6 if iv == 0 else 8
    if ipos > len(iinf_buf):
        return {}
    for btype, bstart, bend in _iter_mem_boxes(iinf_buf, ipos, len(iinf_buf), max_boxes=4096):
        if btype != b"infe" or bend - bstart < 12:
            continue
        fe_v = iinf_buf[bstart]
        if fe_v == 2 and bend - bstart >= 12:
            iid = struct.unpack_from(">H", iinf_buf, bstart + 4)[0]
            itype = iinf_buf[bstart + 8 : bstart + 12]
        elif fe_v == 3 and bend - bstart >= 14:
            iid = struct.unpack_from(">I", iinf_buf, bstart + 4)[0]
            itype = iinf_buf[bstart + 10 : bstart + 14]
        else:
            continue
        if itype == b"Exif":
            exif_item_id = iid
            break
    if exif_item_id is None or len(iloc_buf) < 8:
        return {}

    # Parse iloc -> locate Exif item extent
    lv = iloc_buf[0]
    off_sz = (iloc_buf[4] >> 4) & 0xF
    len_sz = iloc_buf[4] & 0xF
    base_sz = (iloc_buf[5] >> 4) & 0xF
    idx_sz = (iloc_buf[5] & 0xF) if lv in (1, 2) else 0
    lpos = 6
    if lv < 2:
        if lpos + 2 > len(iloc_buf):
            return {}
        item_count = struct.unpack_from(">H", iloc_buf, lpos)[0]
        lpos += 2
    else:
        if lpos + 4 > len(iloc_buf):
            return {}
        item_count = struct.unpack_from(">I", iloc_buf, lpos)[0]
        lpos += 4

    id_sz = 2 if lv < 2 else 4
    for _ in range(min(item_count, 8192)):
        if lpos + id_sz > len(iloc_buf):
            break
        iid = _be_uint(iloc_buf, lpos, id_sz)
        lpos += id_sz
        cmeth = 0
        if lv in (1, 2):
            if lpos + 2 > len(iloc_buf):
                break
            cmeth = struct.unpack_from(">H", iloc_buf, lpos)[0] & 0xF
            lpos += 2
        if lpos + 2 + base_sz + 2 > len(iloc_buf):
            break
        lpos += 2  # data_reference_index
        base_off = _be_uint(iloc_buf, lpos, base_sz)
        lpos += base_sz
        ext_cnt = struct.unpack_from(">H", iloc_buf, lpos)[0]
        lpos += 2
        ext_stride = idx_sz + off_sz + len_sz
        if lpos + ext_cnt * ext_stride > len(iloc_buf):
            break
        if iid == exif_item_id and ext_cnt >= 1:
            ep = lpos + idx_sz
            ext_off = _be_uint(iloc_buf, ep, off_sz)
            ext_len = _be_uint(iloc_buf, ep + off_sz, len_sz)
            if cmeth == 1:
                if idat_start is None:
                    return {}
                abs_off = idat_start + base_off + ext_off
            elif cmeth == 0:
                abs_off = base_off + ext_off
            else:
                return {}
            if abs_off >= file_size:
                return {}
            read_len = min(ext_len if ext_len > 0 else 262144, 262144)
            fh.seek(abs_off)
            raw = fh.read(read_len)
            if len(raw) < 12:
                return {}
            tiff_off = struct.unpack_from(">I", raw, 0)[0]
            if 4 + tiff_off + 8 > len(raw):
                return {}
            tdata = raw[4 + tiff_off :]
            if tdata.startswith(b"Exif\x00\x00"):
                tdata = tdata[6:]
            parsed_hdr = _parse_tiff_blob_header(tdata)
            if parsed_hdr is None:
                return {}
            return _parse_tiff_container(tdata, *parsed_hdr)
        lpos += ext_cnt * ext_stride
    return {}


def _parse_cr3_moov_exif(fh: Any, moov_start: int, moov_end: int) -> dict[str, Any]:
    size = moov_end - moov_start
    if size <= 0 or size > 8 * 1024 * 1024:
        return {}
    fh.seek(moov_start)
    moov = fh.read(size)
    ifd0: dict[int, tuple[int, int, bytes]] = {}
    exif_ifd: dict[int, tuple[int, int, bytes]] = {}
    gps_ifd: dict[int, tuple[int, int, bytes]] = {}
    e0 = ee = eg = "<"
    for btype, bstart, bend in _iter_mem_boxes(moov, 0, len(moov)):
        if btype != b"uuid" or bend - bstart < 16:
            continue
        if moov[bstart : bstart + 16] != _CANON_CR3_UUID:
            continue
        for ctype, cstart, cend in _iter_mem_boxes(moov, bstart + 16, bend):
            if ctype not in (b"CMT1", b"CMT2", b"CMT4"):
                continue
            blob = moov[cstart:cend]
            parsed_hdr = _parse_tiff_blob_header(blob)
            if parsed_hdr is None:
                continue
            tstart, endi, ifd_rel = parsed_hdr
            tbl = _read_ifd(blob, tstart, ifd_rel, endi)
            if ctype == b"CMT1":
                ifd0, e0 = tbl, endi
            elif ctype == b"CMT2":
                exif_ifd, ee = tbl, endi
            elif ctype == b"CMT4":
                gps_ifd, eg = tbl, endi
        break
    if not (ifd0 or exif_ifd or gps_ifd):
        return {}
    return _extract_exif_fields(ifd0, exif_ifd, gps_ifd, e0, ee, eg)


def _parse_bmff_exif(fh: Any, file_size: int) -> dict[str, Any]:
    for btype, bstart, bend in _iter_bmff_boxes(fh, 0, file_size):
        if btype == b"moov":
            res = _parse_cr3_moov_exif(fh, bstart, bend)
            if res:
                return res
        elif btype == b"meta" and bend - bstart > 8:
            res = _parse_heif_meta_exif(fh, bstart + 4, bend, file_size)
            if res:
                return res
    return {}


def parse_exif_header(path: Path) -> dict[str, Any]:
    """Extract capture time, GPS, camera, lens, and exposure from file headers only.

    Supports all BromideLab ALLOWED_IMAGE_EXTENSIONS (ARW, DNG, NEF, CR2, CR3, RAF,
    ORF, RW2, JPG, JPEG, PNG, TIF, TIFF, WEBP, HEIC, HEIF) using pure stdlib.
    """
    try:
        with path.open("rb") as fh:
            buf = fh.read(_MAX_HEADER_BYTES)
            if len(buf) < 12:
                return {}
            # 1. PNG (eXIf chunk)
            if buf[:8] == b"\x89PNG\r\n\x1a\n":
                file_size = fh.seek(0, 2)
                return _parse_png_exif(fh, file_size)
            # 2. WebP (RIFF/WEBP EXIF chunk)
            if buf[:4] == b"RIFF" and buf[8:12] == b"WEBP":
                file_size = fh.seek(0, 2)
                return _parse_webp_exif(fh, file_size)
            # 3. Fujifilm RAF (embedded JPEG APP1)
            if buf[:16] == b"FUJIFILMCCD-RAW ":
                file_size = fh.seek(0, 2)
                return _parse_raf_exif(fh, file_size)
            # 4. ISO BMFF: Canon CR3, HEIC, HEIF
            if buf[4:8] == b"ftyp":
                file_size = fh.seek(0, 2)
                return _parse_bmff_exif(fh, file_size)
            # 5. JPEG APP1 & TIFF / RAW (ARW, DNG, NEF, CR2, ORF, RW2, TIF, TIFF)
            hdr = _find_tiff_header(buf)
            if hdr is None:
                return {}
            out = _parse_tiff_container(buf, *hdr)
            # Retry with larger read if IFD0/Exif/GPS pointers sit past 512 KB.
            if not out and len(buf) == _MAX_HEADER_BYTES:
                fh.seek(0)
                big = fh.read(_MAX_EXIF_READ_BYTES)
                hdr2 = _find_tiff_header(big)
                if hdr2 is not None:
                    out = _parse_tiff_container(big, *hdr2)
            return out
    except OSError:
        return {}


def assign_bursts(
    entries: list[Any],
    meta_map: dict[str, dict[str, Any]],
    *,
    window_sec: float = 2.0,
) -> dict[str, str]:
    """Assign burst_id to runs of >=2 photos from the same camera within window_sec."""
    sortable: list[tuple[str, float, str]] = []
    for e in entries:
        m = meta_map.get(e.photo_id) or {}
        ep = m.get("capture_epoch")
        cam = str(m.get("camera") or "").strip()
        if not cam:
            continue
        if isinstance(ep, (int, float)) and not isinstance(ep, bool) and math.isfinite(ep):
            sortable.append((cam, float(ep), e.photo_id))
    sortable.sort(key=lambda t: (t[0], t[1], t[2]))
    bursts: dict[str, str] = {}
    run: list[tuple[str, float, str]] = []

    def _flush() -> None:
        if len(run) >= 2:
            bid = f"b_{run[0][2]}"
            for _, _, pid in run:
                bursts[pid] = bid
        run.clear()

    for item in sortable:
        if not run:
            run.append(item)
            continue
        prev = run[-1]
        if item[0] == prev[0] and (item[1] - prev[1]) <= window_sec:
            run.append(item)
        else:
            _flush()
            run.append(item)
    _flush()
    return bursts


class MetadataIndexStore:
    """Thread-safe atomic JSON cache for pre-decode EXIF metadata per project."""

    def __init__(self, cache_root: Path, project_id: str) -> None:
        self.project_id = project_id
        self.path = cache_root / project_id / "metadata_index.json"
        self._lock = threading.RLock()
        self._loaded = False
        self._items: dict[str, dict[str, Any]] = {}

    def _load_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.path.is_file():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            items = raw.get("items") if isinstance(raw, dict) else None
            if isinstance(items, dict):
                self._items = {str(k): dict(v) for k, v in items.items() if isinstance(v, dict)}
        except Exception as exc:
            logger.warning("Failed reading metadata index %s: %s", self.path, exc)

    def _save_locked(self) -> None:
        atomic_write_json(self.path, {"version": 1, "items": self._items}, indent=None, hidden_tmp=False)

    def get_all(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            self._load_locked()
            return {k: dict(v) for k, v in self._items.items()}

    def get(self, photo_id: str) -> dict[str, Any]:
        with self._lock:
            self._load_locked()
            return dict(self._items.get(photo_id) or {})

    @staticmethod
    def _merge_preserving_authoritative(cur: dict[str, Any], parsed: dict[str, Any], fp_tok: str) -> dict[str, Any]:
        merged = {**cur, **parsed, "fp": fp_tok}
        # Preserve richer location label (e.g. mdls place name) when new parse is just coords or missing.
        cur_loc = str(cur.get("location_label") or "")
        new_loc = str(parsed.get("location_label") or "")
        if cur_loc and "°" not in cur_loc and (not new_loc or "°" in new_loc):
            merged["location_label"] = cur_loc
        # Preserve decoded capture timestamp if header lacked one.
        if cur.get("capture_iso") and not parsed.get("capture_iso"):
            for k in ("capture_iso", "year_month", "day", "capture_epoch"):
                if k in cur:
                    merged[k] = cur[k]
        return merged

    def overlay_telemetry(self, photo_id: str, telemetry: Any) -> None:
        """Merge authoritative decoded SceneTelemetry fields into cached metadata."""
        if telemetry is None:
            return
        with self._lock:
            self._load_locked()
            cur = dict(self._items.get(photo_id) or {})
            updated = dict(cur)
            loc = str(getattr(telemetry, "location_label", "") or "").strip()
            cap = str(getattr(telemetry, "capture_timestamp", "") or "").strip()
            if loc:
                updated["location_label"] = loc
            if cap and not updated.get("capture_iso"):
                iso, ym, day, ep = _parse_exif_dt(cap)
                if iso:
                    updated["capture_iso"] = iso
                    updated["year_month"] = ym
                    updated["day"] = day
                if ep is not None:
                    updated["capture_epoch"] = ep
            if updated and updated != cur:
                self._items[photo_id] = updated
                self._save_locked()

    def scan_entries(
        self,
        entries: list[Any],
        *,
        on_progress: Callable[[int, int, dict[str, dict[str, Any]]], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Populate metadata headers for entries whose source_fp changed or is missing."""
        with self._lock:
            self._load_locked()
            known_fp = {k: v.get("fp") for k, v in self._items.items()}

        pending: list[Any] = []
        for e in entries:
            tok = e.source_fp.token()
            if known_fp.get(e.photo_id) != tok:
                pending.append(e)

        total = len(pending)
        if total == 0:
            return self.get_all()

        progress_step = max(20, total // 80)
        pending_flush: dict[str, tuple[dict[str, Any], str]] = {}
        batch_updates: dict[str, dict[str, Any]] = {}

        def _flush_pending() -> None:
            if not pending_flush:
                return
            with self._lock:
                self._load_locked()
                for pid, (parsed, tok) in pending_flush.items():
                    cur = self._items.get(pid) or {}
                    self._items[pid] = self._merge_preserving_authoritative(cur, parsed, tok)
                self._save_locked()
            pending_flush.clear()

        for idx, e in enumerate(pending, 1):
            if cancel_check is not None and cancel_check():
                _flush_pending()
                return self.get_all()
            parsed = parse_exif_header(Path(e.source_path))
            tok = e.source_fp.token()
            pending_flush[e.photo_id] = (parsed, tok)
            with self._lock:
                cur = self._items.get(e.photo_id) or {}
                merged = self._merge_preserving_authoritative(cur, parsed, tok)
            batch_updates[e.photo_id] = merged
            if idx % 200 == 0:
                _flush_pending()
            if on_progress is not None and (idx % progress_step == 0 or idx == total):
                if cancel_check is not None and cancel_check():
                    _flush_pending()
                    return self.get_all()
                on_progress(idx, total, dict(batch_updates))
                batch_updates.clear()

        _flush_pending()
        return self.get_all()
