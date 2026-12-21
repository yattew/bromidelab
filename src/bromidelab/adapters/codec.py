"""Image encoding codec port and EXIF-safe Pillow implementation."""

from __future__ import annotations

import io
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
    ) -> tuple[bytes, str, int, int]: ...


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
    ) -> tuple[bytes, str, int, int]:
        im = Image.fromarray(np.ascontiguousarray(rgb_u8, dtype=np.uint8), mode="RGB")
        try:
            if max_edge is not None and max(im.size) > int(max_edge):
                edge = max(1, int(max_edge))
                im.thumbnail((edge, edge), Image.Resampling.LANCZOS)

            fmt_low = fmt.lower()
            q = max(1, min(100, int(quality)))
            if fmt_low in ("jpg", "jpeg"):
                mime = "image/jpeg"
                save_kwargs: dict = {
                    "format": "JPEG",
                    "quality": q,
                    "subsampling": 0,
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

            safe_exif = (
                normalize_exif_orientation(exif_bytes)
                if exif_bytes and fmt_low in ("jpg", "jpeg", "tif", "tiff", "webp")
                else None
            )
            if safe_exif:
                save_kwargs["exif"] = safe_exif
            elif fmt_low in ("jpg", "jpeg"):
                try:
                    import cv2

                    bgr = np.ascontiguousarray(np.asarray(im)[..., ::-1])
                    ok, encoded = cv2.imencode(
                        ".jpg",
                        bgr,
                        [
                            cv2.IMWRITE_JPEG_QUALITY,
                            q,
                            cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
                        ],
                    )
                    if ok:
                        out_w, out_h = im.size
                        return encoded.tobytes(), mime, int(out_w), int(out_h)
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
