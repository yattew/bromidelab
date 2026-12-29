"""EXIF metadata filtering, stripping, orientation normalization, and JPEG APP1 splicing."""

from __future__ import annotations

import struct
from typing import Any

from PIL import Image

_EXIF_ORIENTATION_TAG = 0x0112
_EXIF_MAKE_TAG = 0x010F
_EXIF_MODEL_TAG = 0x0110
_EXIF_DESC_TAG = 0x010E
_EXIF_SOFTWARE_TAG = 0x0131
_EXIF_DATETIME_TAG = 0x0132
_EXIF_IFD_TAG = 0x8769
_EXIF_GPS_IFD_TAG = 0x8825

_IFD0_CAMERA_TAGS = (_EXIF_MAKE_TAG, _EXIF_MODEL_TAG)
_EXIF_CAMERA_TAGS = (
    0x920A,  # FocalLength
    0xA405,  # FocalLengthIn35mmFilm
    0xA432,  # LensSpecification
    0xA433,  # LensMake
    0xA434,  # LensModel
)
_IFD0_EXPOSURE_TAGS = (_EXIF_DATETIME_TAG,)
_EXIF_EXPOSURE_TAGS = (
    0x829A,  # ExposureTime
    0x829D,  # FNumber
    0x8822,  # ExposureProgram
    0x8827,  # ISOSpeedRatings
    0x8830,  # SensitivityType
    0x8832,  # RecommendedExposureIndex
    0x9000,  # ExifVersion
    0x9003,  # DateTimeOriginal
    0x9004,  # DateTimeDigitized
    0x9010,  # OffsetTime
    0x9011,  # OffsetTimeOriginal
    0x9012,  # OffsetTimeDigitized
    0x9204,  # ExposureBiasValue
    0x9205,  # MaxApertureValue
    0x9207,  # MeteringMode
    0x9208,  # LightSource
    0x9209,  # Flash
    0xA001,  # ColorSpace
    0xA402,  # ExposureMode
    0xA403,  # WhiteBalance
    0xA406,  # SceneCaptureType
)
_GPS_TAGS: tuple[int, ...] = tuple(range(0, 32))
_MAX_OPAQUE_TAG_BYTES = 256
_MAX_JPEG_APP1_LEN = 0xFFFF


def _ascii_exif_text(value: str) -> str:
    """Keep EXIF ASCII strings clean (avoid '?' substitutions for middots/unicode)."""
    return value.encode("ascii", errors="ignore").decode("ascii").strip()


def _exif_app1_len(exif_bytes: bytes) -> int:
    payload_len = (
        len(exif_bytes)
        if exif_bytes.startswith(b"Exif\x00\x00")
        else len(exif_bytes) + 6
    )
    return payload_len + 2


def _copy_ifd_tags(
    src_ifd: Any,
    dst_ifd: Any,
    tags: tuple[int, ...] | None = None,
    *,
    max_opaque_bytes: int | None = None,
) -> bool:
    copied = False
    if not src_ifd:
        return False
    items = ((t, src_ifd[t]) for t in tags if t in src_ifd) if tags is not None else src_ifd.items()
    for tag, val in items:
        if (
            max_opaque_bytes is not None
            and isinstance(val, (bytes, bytearray))
            and len(val) > max_opaque_bytes
        ):
            continue
        try:
            dst_ifd[tag] = val
            copied = True
        except Exception:
            continue
    return copied


def build_export_exif(
    source_exif_bytes: bytes | None,
    *,
    options: Any | None = None,
    stock_label: str | None = None,
    scanner_label: str | None = None,
) -> bytes | None:
    """Rebuild a clean, curated EXIF block filtered by ExportMetadataOptions.

    Never copies raw structural TIFF tags (JpegIFOffset, SubIFDs, Compression)
    or bloated MakerNotes, and always resets Orientation (0x0112) to 1.
    """
    include_meta = bool(getattr(options, "include_metadata", True)) if options is not None else True
    if not include_meta:
        return None

    include_camera = bool(getattr(options, "include_camera", True)) if options is not None else True
    include_exposure = bool(getattr(options, "include_exposure", True)) if options is not None else True
    include_location = bool(getattr(options, "include_location", True)) if options is not None else True
    include_software = bool(getattr(options, "include_software", True)) if options is not None else True

    if not (include_camera or include_exposure or include_location or include_software):
        return None

    src_exif: Image.Exif | None = None
    if source_exif_bytes:
        try:
            parsed = Image.Exif()
            parsed.load(source_exif_bytes)
            src_exif = parsed
        except Exception:
            src_exif = None

    def _serialize_variant(
        inc_cam: bool,
        inc_exp: bool,
        inc_loc: bool,
        inc_sw: bool,
        inc_exif_ifd: bool,
    ) -> bytes | None:
        out = Image.Exif()
        has_data = False

        if src_exif is not None:
            if inc_cam:
                has_data |= _copy_ifd_tags(src_exif, out, _IFD0_CAMERA_TAGS)
            if inc_exp:
                has_data |= _copy_ifd_tags(src_exif, out, _IFD0_EXPOSURE_TAGS)

            if inc_exif_ifd and (inc_cam or inc_exp):
                src_exif_ifd = src_exif.get_ifd(_EXIF_IFD_TAG)
                if src_exif_ifd:
                    dst_exif_ifd = out.get_ifd(_EXIF_IFD_TAG)
                    if inc_cam:
                        has_data |= _copy_ifd_tags(src_exif_ifd, dst_exif_ifd, _EXIF_CAMERA_TAGS)
                    if inc_exp:
                        has_data |= _copy_ifd_tags(src_exif_ifd, dst_exif_ifd, _EXIF_EXPOSURE_TAGS)

            if inc_loc:
                src_gps = src_exif.get_ifd(_EXIF_GPS_IFD_TAG)
                if src_gps:
                    dst_gps = out.get_ifd(_EXIF_GPS_IFD_TAG)
                    has_data |= _copy_ifd_tags(
                        src_gps,
                        dst_gps,
                        _GPS_TAGS,
                        max_opaque_bytes=_MAX_OPAQUE_TAG_BYTES,
                    )

        if inc_sw:
            out[_EXIF_SOFTWARE_TAG] = "BromideLab"
            parts = [_ascii_exif_text(p) for p in (stock_label or "", scanner_label or "") if p]
            look = " / ".join(p for p in parts if p)
            out[_EXIF_DESC_TAG] = f"Processed with BromideLab ({look})" if look else "Processed with BromideLab"
            has_data = True

        if not has_data:
            return None

        out[_EXIF_ORIENTATION_TAG] = 1
        try:
            return out.tobytes()
        except Exception:
            return None

    candidates = [
        (include_camera, include_exposure, include_location, include_software, True),
        (include_camera, include_exposure, False, include_software, True),
        (include_camera, include_exposure, False, include_software, False),
        (False, False, False, include_software, False),
    ]
    seen: set[tuple[bool, bool, bool, bool, bool]] = set()
    for cfg in candidates:
        if cfg in seen:
            continue
        seen.add(cfg)
        raw = _serialize_variant(*cfg)
        if raw is not None and _exif_app1_len(raw) <= _MAX_JPEG_APP1_LEN:
            return raw
    return None


def _strip_exif_gps(exif_bytes: bytes | None) -> bytes | None:
    """Drop the GPS sub-IFD while keeping IFD0 and ExifIFD."""
    if not exif_bytes:
        return None
    try:
        src = Image.Exif()
        src.load(exif_bytes)
        out = Image.Exif()
        for tag, val in src.items():
            if tag in (_EXIF_IFD_TAG, _EXIF_GPS_IFD_TAG):
                continue
            try:
                out[tag] = val
            except Exception:
                continue
        src_exif_ifd = src.get_ifd(_EXIF_IFD_TAG)
        if src_exif_ifd:
            _copy_ifd_tags(src_exif_ifd, out.get_ifd(_EXIF_IFD_TAG), None)
        out[_EXIF_ORIENTATION_TAG] = 1
        return out.tobytes()
    except Exception:
        return None


def strip_exif_sub_ifds(exif_bytes: bytes | None) -> bytes | None:
    """Keep only flat IFD0 tags so Pillow libtiff ClassicTIFF never crashes on sub-IFD offsets."""
    if not exif_bytes:
        return None
    try:
        src = Image.Exif()
        src.load(exif_bytes)
        flat = Image.Exif()
        for tag, val in src.items():
            if tag in (_EXIF_IFD_TAG, _EXIF_GPS_IFD_TAG, 0xA005):
                continue
            try:
                flat[tag] = val
            except Exception:
                continue
        flat[_EXIF_ORIENTATION_TAG] = 1
        return flat.tobytes()
    except Exception:
        return None


def splice_jpeg_exif(jpeg_bytes: bytes, exif_bytes: bytes | None) -> bytes | None:
    """Splice normalized EXIF APP1 payload into a JPEG bitstream in pure Python.

    Keeps an existing APP0 (JFIF) marker first when present, replaces any existing
    EXIF APP1 marker so metadata is never duplicated, and returns None on any
    malformed stream or oversized (>64 KiB) EXIF segment.
    """
    if not jpeg_bytes or not exif_bytes or len(jpeg_bytes) < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        return None
    payload = (
        exif_bytes if exif_bytes.startswith(b"Exif\x00\x00") else (b"Exif\x00\x00" + exif_bytes)
    )
    app1_len = len(payload) + 2
    if app1_len > 0xFFFF:
        return None
    app1 = b"\xff\xe1" + struct.pack(">H", app1_len) + payload

    out = bytearray(jpeg_bytes[:2])
    pos = 2
    inserted = False
    n = len(jpeg_bytes)
    while pos < n:
        if jpeg_bytes[pos] != 0xFF:
            return None
        marker_start = pos
        while pos < n and jpeg_bytes[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return None
        marker = jpeg_bytes[pos]
        pos += 1
        if marker in (0xDA, 0xD9) or marker == 0x00:
            if not inserted:
                out.extend(app1)
                inserted = True
            out.extend(jpeg_bytes[marker_start:])
            return bytes(out)
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:
            out.extend(jpeg_bytes[marker_start:pos])
            continue
        if pos + 2 > n:
            return None
        mlen = struct.unpack(">H", jpeg_bytes[pos : pos + 2])[0]
        if mlen < 2 or pos + mlen > n:
            return None
        seg_payload_start = pos + 2
        seg_end = pos + mlen
        if marker == 0xE0 and not inserted:
            out.extend(jpeg_bytes[marker_start:seg_end])
            out.extend(app1)
            inserted = True
        elif (
            marker == 0xE1
            and (seg_end - seg_payload_start) >= 6
            and jpeg_bytes[seg_payload_start : seg_payload_start + 6] == b"Exif\x00\x00"
        ):
            if not inserted:
                out.extend(app1)
                inserted = True
        else:
            if not inserted:
                out.extend(app1)
                inserted = True
            out.extend(jpeg_bytes[marker_start:seg_end])
        pos = seg_end
    return None


def normalize_exif_orientation(exif_bytes: bytes | None) -> bytes | None:
    """Reset EXIF orientation tag 0x0112 to 1 so encoded pixels are never double-rotated."""
    if not exif_bytes:
        return None
    try:
        exif = Image.Exif()
        exif.load(exif_bytes)
        exif[_EXIF_ORIENTATION_TAG] = 1
        return exif.tobytes()
    except Exception:
        return None
