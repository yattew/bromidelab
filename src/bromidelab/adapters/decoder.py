"""Decoder and metadata ports with Orientation=1 normalization for RAW and raster images."""

from __future__ import annotations

from collections import OrderedDict
import io
import logging
import os
from pathlib import Path
import re
import subprocess
import threading
from typing import Protocol

import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageOps
import rawpy

try:
    from pillow_heif import register_heif_opener as _register_heif_opener

    _register_heif_opener()
except Exception:
    pass

from bromidelab.contracts import RAW_EXTENSIONS
from bromidelab.hardware import get_hardware_profile
from bromidelab.pipeline.context import CancelledError, CancelToken, DecodedSource

log = logging.getLogger("bromidelab.decoder")

# Calibrates rawpy [0..1] linear (WhiteLevel = 1.0) so sensor saturation sits
# ~3.32 stops above 0.18 middle gray (0.18 * 2^3.3219 ~= 1.80).
SCENE_LINEAR_SCALE = 1.80
HIGH_ISO_FBDD_THRESHOLD = 3200
_ISO_SUMMARY_RE = re.compile(r"\bISO\s+(\d+)\b", re.IGNORECASE)


def extract_iso_from_exif_summary(exif_summary: str | None) -> int | None:
    """Parse numeric ISO from a cached EXIF summary string, if present."""
    if not exif_summary:
        return None
    m = _ISO_SUMMARY_RE.search(exif_summary)
    if m is None:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def is_high_iso_raw(source_path: str | Path, metadata: MetadataPort | None = None) -> bool:
    """Return True when a RAW file has EXIF ISO >= HIGH_ISO_FBDD_THRESHOLD."""
    path = Path(source_path)
    if path.suffix.lower() not in RAW_EXTENSIONS:
        return False
    meta = metadata or MetadataExtractor()
    try:
        _, summary = meta.extract(path)
    except Exception:
        return False
    iso = extract_iso_from_exif_summary(summary)
    return iso is not None and iso >= HIGH_ISO_FBDD_THRESHOLD

# Exact BT.709/sRGB -> BT.2020 linear matrix (D65, matches colour-science).
_SRGB_TO_BT2020 = np.array(
    [
        [0.6274039, 0.32928303, 0.04331307],
        [0.06909729, 0.9195404, 0.01136232],
        [0.01639144, 0.08801331, 0.89559525],
    ],
    dtype=np.float32,
)


class MetadataPort(Protocol):
    """Port extracting raw EXIF bytes and a compact human-readable summary."""

    def extract(self, source_path: Path) -> tuple[bytes | None, str]: ...


class DecoderPort(Protocol):
    """Port decoding a RAW or raster image into scene-linear Rec.2020 at Orientation=1."""

    def decode(
        self,
        source_path: Path,
        *,
        half_size: bool = False,
        fast_demosaic: bool = False,
        use_gpu_demosaic: bool = False,
        wgpu_backend: object | None = None,
        cancel: CancelToken | None = None,
    ) -> DecodedSource: ...


def _read_arw_metadata_macos(path: Path) -> str:
    """Best-effort macOS Spotlight (mdls) metadata fallback for RAW files."""
    if get_hardware_profile().os_name != "macos":
        return "unavailable"
    try:
        out = subprocess.check_output(
            [
                "mdls",
                "-name", "kMDItemAcquisitionModel",
                "-name", "kMDItemFocalLength",
                "-name", "kMDItemFNumber",
                "-name", "kMDItemExposureTimeSeconds",
                "-name", "kMDItemISOSpeed",
                "--",
                str(path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
        )
        vals: dict[str, str] = {}
        for line in out.splitlines():
            if "=" not in line:
                continue
            k, v = (x.strip() for x in line.split("=", 1))
            if v != "(null)":
                vals[k] = v.strip('"')
        parts: list[str] = []
        if m := vals.get("kMDItemAcquisitionModel"):
            parts.append(m)
        if fl := vals.get("kMDItemFocalLength"):
            parts.append(f"{float(fl):.0f}mm")
        if fn := vals.get("kMDItemFNumber"):
            parts.append(f"f/{float(fn):.1f}")
        if exp := vals.get("kMDItemExposureTimeSeconds"):
            e = float(exp)
            parts.append(f"{e:.3g}s" if e >= 0.5 else f"1/{round(1.0 / max(e, 1e-6))}s")
        if iso := vals.get("kMDItemISOSpeed"):
            parts.append(f"ISO {iso}")
        return ", ".join(parts) if parts else "unavailable"
    except Exception:
        return "unavailable"


_META_CACHE_MAX = 512
_META_CACHE_LOCK = threading.Lock()
_META_CACHE: OrderedDict[tuple[str, int, int], tuple[bytes | None, str]] = OrderedDict()


class MetadataExtractor:
    """Extracts EXIF bytes & summary via Pillow with non-fatal macOS mdls fallback."""

    def extract(self, source_path: Path) -> tuple[bytes | None, str]:
        path = Path(source_path)
        cache_key: tuple[str, int, int] | None = None
        try:
            st = os.stat(path)
            cache_key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
        except OSError:
            cache_key = None

        if cache_key is not None:
            with _META_CACHE_LOCK:
                cached = _META_CACHE.get(cache_key)
                if cached is not None:
                    _META_CACHE.move_to_end(cache_key)
                    return cached

        result = self._extract_uncached(path)
        if cache_key is not None:
            with _META_CACHE_LOCK:
                _META_CACHE[cache_key] = result
                _META_CACHE.move_to_end(cache_key)
                while len(_META_CACHE) > _META_CACHE_MAX:
                    _META_CACHE.popitem(last=False)
        return result

    def _extract_uncached(self, path: Path) -> tuple[bytes | None, str]:
        exif_bytes: bytes | None = None
        try:
            with Image.open(path) as im:
                exif_bytes = im.info.get("exif")
                exif = im.getexif()
                if exif:
                    tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                    ifd = exif.get_ifd(ExifTags.IFD.Exif)
                    if ifd:
                        for k, v in ifd.items():
                            tag_map[ExifTags.TAGS.get(k, k)] = v
                    parts: list[str] = []
                    if model := tag_map.get("Model"):
                        parts.append(str(model).strip())
                    if iso := tag_map.get("ISOSpeedRatings"):
                        parts.append(f"ISO {iso}")
                    if exp := tag_map.get("ExposureTime"):
                        e = float(exp)
                        parts.append(f"{e:.4g}s" if e >= 0.5 else f"1/{round(1.0 / max(e, 1e-6))}s")
                    if fnum := tag_map.get("FNumber"):
                        parts.append(f"f/{float(fnum):.1f}")
                    if fl := tag_map.get("FocalLength"):
                        parts.append(f"{float(fl):.0f}mm")
                    if parts:
                        return exif_bytes, ", ".join(parts)
        except Exception:
            pass
        return exif_bytes, _read_arw_metadata_macos(path)


class RawPyDecoder:
    """Decodes camera RAW files via LibRaw/rawpy (DHT -> DCB -> AHD) to linear Rec.2020.

    LibRaw applies camera orientation automatically when user_flip is left at default None,
    so output pixels are normalized to top-left Orientation = 1.
    """

    def __init__(self, metadata: MetadataPort | None = None) -> None:
        self._metadata = metadata or MetadataExtractor()

    def decode(
        self,
        source_path: Path,
        *,
        half_size: bool = False,
        fast_demosaic: bool = False,
        use_gpu_demosaic: bool = False,
        wgpu_backend: object | None = None,
        cancel: CancelToken | None = None,
    ) -> DecodedSource:
        path = Path(source_path)
        if cancel is not None:
            cancel.raise_if_cancelled("decode")
        exif_bytes, exif_summary = self._metadata.extract(path)
        if cancel is not None:
            cancel.raise_if_cancelled("decode")

        if fast_demosaic:
            algos = (
                rawpy.DemosaicAlgorithm.AHD,
                rawpy.DemosaicAlgorithm.PPG,
                rawpy.DemosaicAlgorithm.LINEAR,
            )
            # Never disable FBDD at full resolution: high-ISO raw chroma spikes explode without it.
            fbdd_mode = (
                rawpy.FBDDNoiseReductionMode.Off
                if half_size
                else rawpy.FBDDNoiseReductionMode.Full
            )
        else:
            algos = (
                rawpy.DemosaicAlgorithm.DHT,
                rawpy.DemosaicAlgorithm.DCB,
                rawpy.DemosaicAlgorithm.AHD,
            )
            fbdd_mode = rawpy.FBDDNoiseReductionMode.Full

        iso = extract_iso_from_exif_summary(exif_summary)

        with rawpy.imread(str(path)) as raw:
            dec_w = int(raw.sizes.iwidth or raw.sizes.width or 0)
            dec_h = int(raw.sizes.iheight or raw.sizes.height or 0)
            dec_flip = int(raw.sizes.flip or 0)
            if dec_flip in (4, 5, 6, 7):
                dec_w, dec_h = dec_h, dec_w

            if use_gpu_demosaic and not half_size:
                try:
                    from bromidelab.adapters.gpu_demosaic import try_decode_bayer_gpu

                    gpu_linear = try_decode_bayer_gpu(
                        raw,
                        scene_linear_scale=SCENE_LINEAR_SCALE,
                        wgpu_backend=wgpu_backend,
                        cancel=cancel,
                        source_path=path,
                        iso=iso,
                    )
                except CancelledError:
                    raise
                except Exception as exc:
                    log.warning(
                        "GPU Bayer demosaic failed for %s (falling back to LibRaw): %s",
                        path.name,
                        exc,
                    )
                    gpu_linear = None
                if gpu_linear is not None:
                    out_h, out_w = int(gpu_linear.shape[0]), int(gpu_linear.shape[1])
                    return DecodedSource(
                        linear_rec2020=gpu_linear,
                        width=out_w,
                        height=out_h,
                        exif_bytes=exif_bytes,
                        exif_summary=exif_summary,
                        is_raw=True,
                        half_size=False,
                        native_width=out_w,
                        native_height=out_h,
                        demosaic_used="gpu_rcd",
                    )

            rgb16: np.ndarray | None = None
            for algo in algos:
                if cancel is not None:
                    cancel.raise_if_cancelled("decode")
                try:
                    rgb16 = raw.postprocess(
                        demosaic_algorithm=algo,
                        half_size=bool(half_size),
                        use_camera_wb=True,
                        use_auto_wb=False,
                        no_auto_bright=True,
                        output_bps=16,
                        gamma=(1, 1),
                        output_color=rawpy.ColorSpace.Rec2020,
                        highlight_mode=rawpy.HighlightMode.Clip,
                        fbdd_noise_reduction=fbdd_mode,
                    )
                    break
                except rawpy.LibRawError:
                    continue
            if rgb16 is None:
                rgb16 = raw.postprocess(
                    half_size=bool(half_size),
                    use_camera_wb=True,
                    no_auto_bright=True,
                    output_bps=16,
                    gamma=(1, 1),
                    output_color=rawpy.ColorSpace.Rec2020,
                    highlight_mode=rawpy.HighlightMode.Clip,
                    fbdd_noise_reduction=fbdd_mode,
                )

        linear = np.empty(rgb16.shape, dtype=np.float32)
        np.multiply(rgb16, np.float32(SCENE_LINEAR_SCALE / 65535.0), out=linear, casting="unsafe")
        del rgb16
        out_h, out_w = int(linear.shape[0]), int(linear.shape[1])
        if not half_size:
            native_w, native_h = out_w, out_h
        elif dec_w > 0 and dec_h > 0 and ((dec_w >= dec_h) == (out_w >= out_h)):
            native_w, native_h = dec_w, dec_h
        else:
            native_w, native_h = out_w * 2, out_h * 2
        return DecodedSource(
            linear_rec2020=linear,
            width=out_w,
            height=out_h,
            exif_bytes=exif_bytes,
            exif_summary=exif_summary,
            is_raw=True,
            half_size=bool(half_size),
            native_width=native_w,
            native_height=native_h,
            demosaic_used="libraw_fast" if fast_demosaic else "libraw_hq",
        )


_SRGB_ICC_PROFILE = ImageCms.createProfile("sRGB")
_SRGB_DESC_RE = re.compile(
    r"^(?:srgb(?:\s+(?:iec\s*61966-2\.1|built-in|colou?r\s+space\s+profile))?|iec\s*61966-2\.1\s+default\s+rgb\s+colou?r\s+space\s*-\s*srgb)$"
)


def _convert_to_srgb_rgb(im: Image.Image) -> Image.Image:
    """Convert an image to RGB, transforming non-sRGB ICC profiles (e.g. Display P3) to sRGB."""
    work_im = im
    if im.mode in ("I;16", "I;16L", "I;16B"):
        arr16 = np.asarray(im, dtype=np.float32)
        u8 = np.clip(arr16 * (255.0 / 65535.0) + 0.5, 0.0, 255.0).astype(np.uint8)
        work_im = Image.fromarray(u8, mode="L")
    try:
        icc_bytes = im.info.get("icc_profile")
        if icc_bytes:
            try:
                src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
                desc = (ImageCms.getProfileDescription(src_profile) or "").strip().lower()
                if not _SRGB_DESC_RE.match(desc):
                    if work_im.mode in ("RGB", "CMYK", "L", "LAB", "YCbCr"):
                        base = work_im
                    else:
                        base = work_im.convert("RGB")
                    try:
                        converted = ImageCms.profileToProfile(
                            base,
                            src_profile,
                            _SRGB_ICC_PROFILE,
                            outputMode="RGB",
                        )
                        if converted is not None:
                            return converted
                    finally:
                        if base is not work_im:
                            base.close()
            except Exception:
                pass
        return work_im.convert("RGB")
    finally:
        if work_im is not im:
            work_im.close()


class PillowImageDecoder:
    """Decodes standard raster images via Pillow with mandatory EXIF transpose (Orientation=1)."""

    def __init__(self, metadata: MetadataPort | None = None) -> None:
        self._metadata = metadata or MetadataExtractor()

    def decode(
        self,
        source_path: Path,
        *,
        half_size: bool = False,
        fast_demosaic: bool = False,
        use_gpu_demosaic: bool = False,
        wgpu_backend: object | None = None,
        cancel: CancelToken | None = None,
    ) -> DecodedSource:
        del fast_demosaic, use_gpu_demosaic
        path = Path(source_path)
        if cancel is not None:
            cancel.raise_if_cancelled("decode")
        exif_bytes, exif_summary = self._metadata.extract(path)
        if cancel is not None:
            cancel.raise_if_cancelled("decode")

        linear: np.ndarray | None = None
        with Image.open(path) as raw_im:
            oriented = ImageOps.exif_transpose(raw_im)
            try:
                rgb_im = _convert_to_srgb_rgb(oriented)
            finally:
                if oriented is not raw_im:
                    oriented.close()
            try:
                orig_w, orig_h = int(rgb_im.width), int(rgb_im.height)
                if half_size and min(rgb_im.size) >= 64:
                    new_size = (max(1, rgb_im.width // 2), max(1, rgb_im.height // 2))
                    resized = rgb_im.resize(new_size, Image.Resampling.BILINEAR)
                    rgb_im.close()
                    rgb_im = resized
                if wgpu_backend is not None and rgb_im.mode == "RGB":
                    rgb_u8 = np.asarray(rgb_im, dtype=np.uint8)
                    if rgb_u8.ndim == 3 and rgb_u8.shape[2] == 3 and rgb_u8.dtype == np.uint8:
                        from bromidelab.adapters.gpu_raster import (
                            try_linearize_srgb_to_rec2020_gpu,
                        )

                        linear = try_linearize_srgb_to_rec2020_gpu(
                            rgb_u8,
                            wgpu_backend=wgpu_backend,
                            cancel=cancel,
                        )
                if linear is None:
                    srgb = np.asarray(rgb_im, dtype=np.float32) / np.float32(255.0)
            finally:
                rgb_im.close()

        if linear is None:
            lin_srgb = np.where(
                srgb <= np.float32(0.04045),
                srgb / np.float32(12.92),
                ((srgb + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4),
            )
            linear = np.ascontiguousarray(
                np.clip(lin_srgb @ _SRGB_TO_BT2020.T, 0.0, None),
                dtype=np.float32,
            )
        return DecodedSource(
            linear_rec2020=linear,
            width=int(linear.shape[1]),
            height=int(linear.shape[0]),
            exif_bytes=exif_bytes,
            exif_summary=exif_summary,
            is_raw=False,
            half_size=bool(half_size),
            native_width=orig_w,
            native_height=orig_h,
            demosaic_used="raster",
        )


def decode_image(
    source_path: str | Path,
    *,
    half_size: bool = False,
    fast_demosaic: bool = False,
    use_gpu_demosaic: bool = False,
    wgpu_backend: object | None = None,
    cancel: CancelToken | None = None,
    metadata: MetadataPort | None = None,
) -> DecodedSource:
    """Dispatch decoding to RawPyDecoder for RAW files or PillowImageDecoder otherwise."""
    path = Path(source_path)
    meta = metadata or MetadataExtractor()
    decoder: DecoderPort = (
        RawPyDecoder(meta) if path.suffix.lower() in RAW_EXTENSIONS else PillowImageDecoder(meta)
    )
    return decoder.decode(
        path,
        half_size=half_size,
        fast_demosaic=fast_demosaic,
        use_gpu_demosaic=use_gpu_demosaic,
        wgpu_backend=wgpu_backend,
        cancel=cancel,
    )


def _encode_thumb_jpeg(im: Image.Image, edge: int) -> bytes:
    with im:
        oriented = ImageOps.exif_transpose(im)
        try:
            rgb = _convert_to_srgb_rgb(oriented)
        finally:
            if oriented is not im:
                oriented.close()
        try:
            rgb.thumbnail((edge, edge), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=80)
            return buf.getvalue()
        finally:
            rgb.close()


def extract_fast_thumb_bytes(source_path: str | Path, *, max_edge: int = 280) -> bytes:
    """Extract an EXIF-transposed JPEG thumbnail rapidly without full RAW demosaicing."""
    path = Path(source_path)
    edge = max(32, int(max_edge))
    if path.suffix.lower() in RAW_EXTENSIONS:
        with rawpy.imread(str(path)) as raw:
            try:
                thumb = raw.extract_thumb()
                im: Image.Image | None = None
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    im = Image.open(io.BytesIO(thumb.data))
                elif thumb.format == rawpy.ThumbFormat.BITMAP:
                    im = Image.fromarray(thumb.data)
                if im is not None:
                    return _encode_thumb_jpeg(im, edge)
            except Exception:
                pass
            rgb8 = raw.postprocess(
                half_size=True,
                use_camera_wb=True,
                output_bps=8,
            )
            return _encode_thumb_jpeg(Image.fromarray(rgb8), edge)
    return _encode_thumb_jpeg(Image.open(path), edge)
