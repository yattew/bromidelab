"""Image encoding codec port and EXIF-safe Pillow implementation."""

from __future__ import annotations

import io
import struct
from typing import Protocol

import numpy as np
from PIL import Image

_EXIF_ORIENTATION_TAG = 0x0112


class CodecPort(Protocol):
    """Port abstracting display sRGB uint8 encoding to compressed/lossless bytes."""

    def encode(
        self,
        rgb_u8: np.ndarray,
        *,
        fmt: str,
        quality: int,
        exif_bytes: bytes | None = None,
        max_edge: int | None = None,
        subsampling: int = 0,
    ) -> tuple[bytes, str, int, int]: ...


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


class PillowCodec:
    """Encodes uint8 RGB arrays to jpeg, png, tiff, or webp with normalized EXIF orientation."""

    def encode_bgra_jpeg(
        self, bgra_u8: np.ndarray, *, quality: int
    ) -> tuple[bytes, str, int, int] | None:
        """Zero-copy fast JPEG encode directly from little-endian BGRA8 GPU staging view."""
        try:
            import cv2

            q = max(1, min(100, int(quality)))
            ok, encoded = cv2.imencode(
                ".jpg",
                bgra_u8,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    q,
                    cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
                ],
            )
            if ok:
                h, w = int(bgra_u8.shape[0]), int(bgra_u8.shape[1])
                return encoded.tobytes(), "image/jpeg", w, h
        except Exception:
            pass
        return None

    def encode(
        self,
        rgb_u8: np.ndarray,
        *,
        fmt: str,
        quality: int,
        exif_bytes: bytes | None = None,
        max_edge: int | None = None,
        subsampling: int = 0,
    ) -> tuple[bytes, str, int, int]:
        fmt_low = fmt.lower()
        q = max(1, min(100, int(quality)))
        pil_subsampling = int(subsampling) if int(subsampling) in (0, 1, 2) else 0
        safe_exif = (
            normalize_exif_orientation(exif_bytes)
            if exif_bytes and fmt_low in ("jpg", "jpeg", "tif", "tiff", "webp")
            else None
        )
        exif_oversized = False
        if safe_exif and fmt_low in ("jpg", "jpeg"):
            payload_len = (
                len(safe_exif)
                if safe_exif.startswith(b"Exif\x00\x00")
                else len(safe_exif) + 6
            )
            exif_oversized = (payload_len + 2) > 0xFFFF

        if max_edge is None and fmt_low in ("jpg", "jpeg"):
            try:
                import cv2

                cv_sampling = (
                    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420
                    if pil_subsampling == 2
                    else (
                        cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422
                        if pil_subsampling == 1
                        else cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444
                    )
                )
                rgb_c = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
                bgr = cv2.cvtColor(rgb_c, cv2.COLOR_RGB2BGR)
                ok, encoded = cv2.imencode(
                    ".jpg",
                    bgr,
                    [
                        cv2.IMWRITE_JPEG_QUALITY,
                        q,
                        cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                        cv_sampling,
                    ],
                )
                if ok:
                    raw_jpg = encoded.tobytes()
                    out_h, out_w = int(rgb_c.shape[0]), int(rgb_c.shape[1])
                    if safe_exif and not exif_oversized:
                        spliced = splice_jpeg_exif(raw_jpg, safe_exif)
                        if spliced is not None:
                            return spliced, "image/jpeg", out_w, out_h
                    else:
                        return raw_jpg, "image/jpeg", out_w, out_h
            except Exception:
                pass

        im = Image.fromarray(np.ascontiguousarray(rgb_u8, dtype=np.uint8), mode="RGB")
        try:
            if max_edge is not None and max(im.size) > int(max_edge):
                edge = max(1, int(max_edge))
                im.thumbnail((edge, edge), Image.Resampling.LANCZOS)

            if fmt_low in ("jpg", "jpeg"):
                mime = "image/jpeg"
                save_kwargs: dict = {
                    "format": "JPEG",
                    "quality": q,
                    "subsampling": pil_subsampling,
                    # Pillow 13 hits libjpeg JERR_CANT_SUSPEND on BytesIO when optimize=True
                    # combines with subsampling=0 and output exceeds ImageFile.MAXBLOCK (64 KB).
                    "optimize": False,
                }
            elif fmt_low == "png":
                mime = "image/png"
                save_kwargs = {"format": "PNG", "optimize": True}
            elif fmt_low in ("tif", "tiff"):
                mime = "image/tiff"
                save_kwargs = {"format": "TIFF", "compression": "tiff_adobe_deflate"}
            elif fmt_low == "webp":
                mime = "image/webp"
                save_kwargs = {"format": "WEBP", "quality": q, "method": 4}
            else:
                raise ValueError(f"Unsupported image format: {fmt!r}")

            if safe_exif and not exif_oversized:
                save_kwargs["exif"] = safe_exif
            if fmt_low in ("jpg", "jpeg"):
                try:
                    import cv2

                    cv_sampling = (
                        cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420
                        if pil_subsampling == 2
                        else (
                            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422
                            if pil_subsampling == 1
                            else cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444
                        )
                    )
                    bgr = np.ascontiguousarray(np.asarray(im)[..., ::-1])
                    ok, encoded = cv2.imencode(
                        ".jpg",
                        bgr,
                        [
                            cv2.IMWRITE_JPEG_QUALITY,
                            q,
                            cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                            cv_sampling,
                        ],
                    )
                    if ok:
                        raw_jpg = encoded.tobytes()
                        if safe_exif and not exif_oversized:
                            spliced = splice_jpeg_exif(raw_jpg, safe_exif)
                            if spliced is not None:
                                out_w, out_h = im.size
                                return spliced, mime, int(out_w), int(out_h)
                        else:
                            out_w, out_h = im.size
                            return raw_jpg, mime, int(out_w), int(out_h)
                except Exception:
                    pass

            buf = io.BytesIO()
            try:
                im.save(buf, **save_kwargs)
            except ValueError:
                save_kwargs.pop("exif", None)
                buf = io.BytesIO()
                im.save(buf, **save_kwargs)

            out_w, out_h = im.size
            return buf.getvalue(), mime, int(out_w), int(out_h)
        finally:
            im.close()
