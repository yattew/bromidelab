"""Decoder and metadata ports with Orientation=1 normalization for RAW and raster images."""

from __future__ import annotations

import io
from pathlib import Path
import subprocess
import sys
from typing import Protocol

import numpy as np
from PIL import ExifTags, Image, ImageOps
import rawpy

from bromidelab.contracts import RAW_EXTENSIONS
from bromidelab.pipeline.context import CancelToken, DecodedSource

# Calibrates rawpy [0..1] linear (WhiteLevel = 1.0) so sensor saturation sits
# ~3.32 stops above 0.18 middle gray (0.18 * 2^3.3219 ~= 1.80).
SCENE_LINEAR_SCALE = 1.80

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
        cancel: CancelToken | None = None,
    ) -> DecodedSource: ...


def _read_arw_metadata_macos(path: Path) -> str:
    """Best-effort macOS Spotlight (mdls) metadata fallback for RAW files."""
    if sys.platform != "darwin":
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


class MetadataExtractor:
    """Extracts EXIF bytes & summary via Pillow with non-fatal macOS mdls fallback."""

    def extract(self, source_path: Path) -> tuple[bytes | None, str]:
        path = Path(source_path)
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
        cancel: CancelToken | None = None,
    ) -> DecodedSource:
        path = Path(source_path)
        if cancel is not None:
            cancel.raise_if_cancelled("decode")
        exif_bytes, exif_summary = self._metadata.extract(path)
        if cancel is not None:
            cancel.raise_if_cancelled("decode")

        with rawpy.imread(str(path)) as raw:
            dec_w = int(raw.sizes.iwidth or raw.sizes.width or 0)
            dec_h = int(raw.sizes.iheight or raw.sizes.height or 0)
            dec_flip = int(raw.sizes.flip or 0)
            if dec_flip in (5, 6, 7, 8):
                dec_w, dec_h = dec_h, dec_w
            rgb16: np.ndarray | None = None
            for algo in (
                rawpy.DemosaicAlgorithm.DHT,
                rawpy.DemosaicAlgorithm.DCB,
                rawpy.DemosaicAlgorithm.AHD,
            ):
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
                        fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Full,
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
                    fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Full,
                )

        linear = np.ascontiguousarray(
            rgb16.astype(np.float32) * np.float32(SCENE_LINEAR_SCALE / 65535.0),
            dtype=np.float32,
        )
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
        )


class PillowImageDecoder:
    """Decodes standard raster images via Pillow with mandatory EXIF transpose (Orientation=1)."""

    def __init__(self, metadata: MetadataPort | None = None) -> None:
        self._metadata = metadata or MetadataExtractor()

    def decode(
        self,
        source_path: Path,
        *,
        half_size: bool = False,
        cancel: CancelToken | None = None,
    ) -> DecodedSource:
        path = Path(source_path)
        if cancel is not None:
            cancel.raise_if_cancelled("decode")
        exif_bytes, exif_summary = self._metadata.extract(path)
        if cancel is not None:
            cancel.raise_if_cancelled("decode")

        with Image.open(path) as raw_im:
            oriented = ImageOps.exif_transpose(raw_im)
            try:
                rgb_im = oriented.convert("RGB")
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
                srgb = np.asarray(rgb_im, dtype=np.float32) / np.float32(255.0)
            finally:
                rgb_im.close()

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
        )


def decode_image(
    source_path: str | Path,
    *,
    half_size: bool = False,
    cancel: CancelToken | None = None,
    metadata: MetadataPort | None = None,
) -> DecodedSource:
    """Dispatch decoding to RawPyDecoder for RAW files or PillowImageDecoder otherwise."""
    path = Path(source_path)
    meta = metadata or MetadataExtractor()
    decoder: DecoderPort = (
        RawPyDecoder(meta) if path.suffix.lower() in RAW_EXTENSIONS else PillowImageDecoder(meta)
    )
    return decoder.decode(path, half_size=half_size, cancel=cancel)


def extract_fast_thumb_bytes(source_path: str | Path, *, max_edge: int = 280) -> bytes:
    """Extract an EXIF-transposed JPEG thumbnail rapidly without full RAW demosaicing."""
    path = Path(source_path)
    im: Image.Image | None = None
    if path.suffix.lower() in RAW_EXTENSIONS:
        with rawpy.imread(str(path)) as raw:
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    im = Image.open(io.BytesIO(thumb.data))
                elif thumb.format == rawpy.ThumbFormat.BITMAP:
                    im = Image.fromarray(thumb.data)
            except Exception:
                im = None
            if im is None:
                rgb8 = raw.postprocess(
                    half_size=True,
                    use_camera_wb=True,
                    output_bps=8,
                )
                im = Image.fromarray(rgb8)
    else:
        im = Image.open(path)

    with im:
        oriented = ImageOps.exif_transpose(im)
        try:
            rgb = oriented.convert("RGB")
        finally:
            if oriented is not im:
                oriented.close()
        try:
            edge = max(32, int(max_edge))
            rgb.thumbnail((edge, edge), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=80)
            return buf.getvalue()
        finally:
            rgb.close()
