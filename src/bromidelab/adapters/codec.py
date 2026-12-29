"""Image encoding codec port and EXIF-safe Pillow implementation."""

from __future__ import annotations

import io
from typing import Protocol

import numpy as np
from PIL import Image

from bromidelab.adapters.border_stamp import (
    _STAMP_FONT_CANDIDATES,
    _STAMP_META_CACHE,
    _STAMP_META_CACHE_MAX,
    _STAMP_META_LOCK,
    _dms_to_deg,
    _draw_tracked_text,
    _format_exif_datetime,
    _load_stamp_font,
    _measure_tracked_text,
    _parse_hex_rgb,
    apply_border_u8,
    build_border_stamp_text,
    extract_stamp_fields,
    resolve_border_sides_pct,
)
from bromidelab.adapters.exif_codec import (
    _EXIF_CAMERA_TAGS,
    _EXIF_DATETIME_TAG,
    _EXIF_DESC_TAG,
    _EXIF_EXPOSURE_TAGS,
    _EXIF_GPS_IFD_TAG,
    _EXIF_IFD_TAG,
    _EXIF_MAKE_TAG,
    _EXIF_MODEL_TAG,
    _EXIF_ORIENTATION_TAG,
    _EXIF_SOFTWARE_TAG,
    _GPS_TAGS,
    _IFD0_CAMERA_TAGS,
    _IFD0_EXPOSURE_TAGS,
    _MAX_JPEG_APP1_LEN,
    _MAX_OPAQUE_TAG_BYTES,
    _ascii_exif_text,
    _copy_ifd_tags,
    _exif_app1_len,
    _strip_exif_gps,
    build_export_exif,
    normalize_exif_orientation,
    splice_jpeg_exif,
    strip_exif_sub_ifds,
)
from bromidelab.adapters.icc_profiles import (
    _ICC_CACHE,
    _SRGB_TO_ADOBE,
    _SRGB_TO_P3,
    _build_rgb_icc,
    _get_icc_profile,
    _make_icc_curv_gamma,
    _make_icc_desc,
    _make_icc_text,
    _make_icc_xyz_tag,
    _s15fixed16,
    convert_color_space_u8,
)

__all__ = [
    "CodecPort",
    "PillowCodec",
    "_EXIF_CAMERA_TAGS",
    "_EXIF_DATETIME_TAG",
    "_EXIF_DESC_TAG",
    "_EXIF_EXPOSURE_TAGS",
    "_EXIF_GPS_IFD_TAG",
    "_EXIF_IFD_TAG",
    "_EXIF_MAKE_TAG",
    "_EXIF_MODEL_TAG",
    "_EXIF_ORIENTATION_TAG",
    "_EXIF_SOFTWARE_TAG",
    "_GPS_TAGS",
    "_IFD0_CAMERA_TAGS",
    "_IFD0_EXPOSURE_TAGS",
    "_MAX_JPEG_APP1_LEN",
    "_MAX_OPAQUE_TAG_BYTES",
    "_ascii_exif_text",
    "_copy_ifd_tags",
    "_exif_app1_len",
    "_strip_exif_gps",
    "build_export_exif",
    "normalize_exif_orientation",
    "splice_jpeg_exif",
    "strip_exif_sub_ifds",
    "_ICC_CACHE",
    "_SRGB_TO_ADOBE",
    "_SRGB_TO_P3",
    "_build_rgb_icc",
    "_get_icc_profile",
    "_make_icc_curv_gamma",
    "_make_icc_desc",
    "_make_icc_text",
    "_make_icc_xyz_tag",
    "_s15fixed16",
    "convert_color_space_u8",
    "_STAMP_FONT_CANDIDATES",
    "_STAMP_META_CACHE",
    "_STAMP_META_CACHE_MAX",
    "_STAMP_META_LOCK",
    "_dms_to_deg",
    "_draw_tracked_text",
    "_format_exif_datetime",
    "_load_stamp_font",
    "_measure_tracked_text",
    "_parse_hex_rgb",
    "apply_border_u8",
    "build_border_stamp_text",
    "extract_stamp_fields",
    "resolve_border_sides_pct",
]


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
        color_space: str | None = None,
        border_width_pct: float = 0.0,
        border_color: str = "#ffffff",
        border_sides_pct: tuple[float, float, float, float] | None = None,
        border_stamp_text: str = "",
        border_stamp_position: str = "bottom_center",
        border_stamp_size: float = 100.0,
        border_stamp_color: str = "",
        border_stamp_font: str = "mono",
        border_stamp_style: str = "regular",
        border_stamp_tracking: float = 2.0,
    ) -> tuple[bytes, str, int, int]: ...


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
        color_space: str | None = None,
        border_width_pct: float = 0.0,
        border_color: str = "#ffffff",
        border_sides_pct: tuple[float, float, float, float] | None = None,
        border_stamp_text: str = "",
        border_stamp_position: str = "bottom_center",
        border_stamp_size: float = 100.0,
        border_stamp_color: str = "",
        border_stamp_font: str = "mono",
        border_stamp_style: str = "regular",
        border_stamp_tracking: float = 2.0,
    ) -> tuple[bytes, str, int, int]:
        fmt_low = fmt.lower()
        q = max(1, min(100, int(quality)))
        pil_subsampling = int(subsampling) if int(subsampling) in (0, 1, 2) else 0
        has_sides = border_sides_pct is not None and any(float(v or 0.0) > 1e-4 for v in border_sides_pct)
        if has_sides or (border_width_pct and float(border_width_pct) > 1e-4) or (border_stamp_text and border_stamp_text.strip()):
            rgb_u8 = apply_border_u8(
                rgb_u8,
                border_width_pct,
                border_color,
                sides_pct=border_sides_pct if has_sides else None,
                stamp_text=border_stamp_text,
                stamp_position=border_stamp_position,
                stamp_size_pct=border_stamp_size,
                stamp_color_hex=border_stamp_color,
                stamp_font=border_stamp_font,
                stamp_style=border_stamp_style,
                stamp_tracking_pct=border_stamp_tracking,
            )
        rgb_u8, icc_profile = convert_color_space_u8(rgb_u8, color_space)
        safe_exif = (
            normalize_exif_orientation(exif_bytes)
            if exif_bytes and fmt_low in ("jpg", "jpeg", "png", "tif", "tiff", "webp")
            else None
        )
        if safe_exif and fmt_low in ("tif", "tiff"):
            safe_exif = strip_exif_sub_ifds(safe_exif)
        exif_oversized = False
        if safe_exif and fmt_low in ("jpg", "jpeg"):
            if _exif_app1_len(safe_exif) > _MAX_JPEG_APP1_LEN:
                no_gps = _strip_exif_gps(safe_exif)
                if no_gps is not None and _exif_app1_len(no_gps) <= _MAX_JPEG_APP1_LEN:
                    safe_exif = no_gps
                else:
                    flat = strip_exif_sub_ifds(safe_exif)
                    if flat is not None and _exif_app1_len(flat) <= _MAX_JPEG_APP1_LEN:
                        safe_exif = flat
                    else:
                        exif_oversized = True

        cv2_jpeg_attempted = False
        if max_edge is None and icc_profile is None and fmt_low in ("jpg", "jpeg"):
            cv2_jpeg_attempted = True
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
            if icc_profile and fmt_low in ("jpg", "jpeg", "png", "tif", "tiff", "webp"):
                save_kwargs["icc_profile"] = icc_profile
            if fmt_low in ("jpg", "jpeg") and icc_profile is None and not cv2_jpeg_attempted:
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
            except (ValueError, RuntimeError):
                save_kwargs.pop("exif", None)
                buf = io.BytesIO()
                im.save(buf, **save_kwargs)

            out_w, out_h = im.size
            return buf.getvalue(), mime, int(out_w), int(out_h)
        finally:
            im.close()
