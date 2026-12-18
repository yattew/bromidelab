"""Sony RAW (.ARW) full-resolution linear decoding, EXIF extraction, and scene telemetry."""

from dataclasses import dataclass
import io
from pathlib import Path
import subprocess
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import colour

import cv2
import numpy as np
import rawpy
from PIL import ExifTags, Image, ImageOps

from film_sim.denoise import estimate_noise_sigma
from film_sim.models import SceneTelemetry

# Calibrates rawpy [0..1] linear (where WhiteLevel = 1.0) so Sony sensor saturation
# sits ~3.32 stops above 0.18 middle gray (0.18 * 2^3.3219 ≈ 1.80).
SCENE_LINEAR_SCALE = 1.80

RAW_EXTENSIONS = {".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".orf", ".rw2"}
ALLOWED_IMAGE_EXTENSIONS = RAW_EXTENSIONS | {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def list_supported_images(folder: Path) -> list[Path]:
    """Return sorted visible RAW and standard image files directly inside folder."""
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    )


def extract_fast_thumbnail(path: Path, max_edge: int = 280) -> bytes:
    """Extract an EXIF-oriented JPEG thumbnail quickly without full RAW demosaicing."""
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
        oriented = ImageOps.exif_transpose(im).convert("RGB")
        oriented.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        oriented.save(buf, format="JPEG", quality=80)
        return buf.getvalue()

_BT2020_TO_XYZ = colour.models.RGB_COLOURSPACE_BT2020.matrix_RGB_to_XYZ.astype(np.float32)
_BT2020_TO_SRGB = (
    colour.models.RGB_COLOURSPACE_BT709.matrix_XYZ_to_RGB
    @ colour.models.RGB_COLOURSPACE_BT2020.matrix_RGB_to_XYZ
).astype(np.float32)


@dataclass
class RawFrame:
    """Decoded full-resolution scene-linear image plus optional EXIF bytes."""

    linear_rec2020: np.ndarray  # float32 (H, W, 3) in scene-linear Rec.2020 (0.18 = midgray)
    width: int
    height: int
    exif_bytes: bytes | None
    exif_summary: str


def _read_arw_metadata_macos(path: Path) -> str:
    """Fallback metadata reader via macOS Spotlight (mdls) for Sony .ARW EXIF fields."""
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
            timeout=2.0,
        )
        vals: dict[str, str] = {}
        for line in out.splitlines():
            if "=" not in line:
                continue
            k, v = [x.strip() for x in line.split("=", 1)]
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


def _read_exif_best_effort(path: Path) -> tuple[bytes | None, str]:
    """Extract EXIF bytes and a compact human-readable summary."""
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
                    parts.append(f"{float(exp):.4g}s" if float(exp) >= 0.5 else f"1/{round(1/float(exp))}s")
                if fnum := tag_map.get("FNumber"):
                    parts.append(f"f/{float(fnum):.1f}")
                if fl := tag_map.get("FocalLength"):
                    parts.append(f"{float(fl):.0f}mm")
                if parts:
                    return exif_bytes, ", ".join(parts)
    except Exception:
        pass
    return None, _read_arw_metadata_macos(path)


def load_linear_frame(path: Path) -> RawFrame:
    """Decode a Sony .ARW (or standard image for synthetic tests) into full-res linear Rec.2020."""
    exif_bytes, exif_summary = _read_exif_best_effort(path)
    if path.suffix.lower() in RAW_EXTENSIONS:
        with rawpy.imread(str(path)) as raw:
            for algo in (
                rawpy.DemosaicAlgorithm.DHT,
                rawpy.DemosaicAlgorithm.DCB,
                rawpy.DemosaicAlgorithm.AHD,
            ):
                try:
                    rgb16 = raw.postprocess(
                        demosaic_algorithm=algo,
                        half_size=False,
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
            else:
                rgb16 = raw.postprocess(
                    half_size=False,
                    use_camera_wb=True,
                    no_auto_bright=True,
                    output_bps=16,
                    gamma=(1, 1),
                    output_color=rawpy.ColorSpace.Rec2020,
                    highlight_mode=rawpy.HighlightMode.Clip,
                    fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Full,
                )
        linear = rgb16.astype(np.float32) * (SCENE_LINEAR_SCALE / 65535.0)
    else:
        # Standard sRGB input fallback (handy for synthetic calibration tests)
        with Image.open(path) as im:
            srgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        lin_srgb = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        srgb_to_rec2020 = (
            colour.models.RGB_COLOURSPACE_BT2020.matrix_XYZ_to_RGB
            @ colour.models.RGB_COLOURSPACE_BT709.matrix_RGB_to_XYZ
        ).astype(np.float32)
        linear = np.clip(lin_srgb @ srgb_to_rec2020.T, 0.0, None).astype(np.float32)

    h, w, _ = linear.shape
    return RawFrame(
        linear_rec2020=linear,
        width=w,
        height=h,
        exif_bytes=exif_bytes,
        exif_summary=exif_summary,
    )


def downsample_proxy(img: np.ndarray, max_edge: int = 1024) -> np.ndarray:
    """High-precision area-averaged downsample preserving edge fidelity without sensor aliasing."""
    h, w, _ = img.shape
    longest = max(h, w)
    if longest <= max_edge:
        return img.copy()
    scale = max_edge / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    # Multi-channel OpenCV INTER_AREA averages full sensor pixel footprints cleanly
    return np.ascontiguousarray(
        cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA),
        dtype=np.float32,
    )


def extract_telemetry(frame: RawFrame) -> SceneTelemetry:
    """Compute linear tonal percentiles, clipping, noise floor, and CIELab color stats."""
    proxy = downsample_proxy(frame.linear_rec2020, max_edge=1024)
    noise_sig = estimate_noise_sigma(proxy)
    sample = downsample_proxy(proxy, max_edge=512)
    luma = 0.2627 * sample[..., 0] + 0.6780 * sample[..., 1] + 0.0593 * sample[..., 2]
    p5, p50, p95, p99 = [float(x) for x in np.percentile(luma, [5, 50, 95, 99])]
    mean_luma = float(np.mean(luma))
    est_ev = float(np.log2(max(p50, 1e-4) / 0.18))
    clipped_pct = float(np.mean(luma >= (SCENE_LINEAR_SCALE * 0.96)) * 100.0)
    crushed_pct = float(np.mean(luma <= 0.004) * 100.0)

    # Convert 0.18-referenced linear Rec.2020 -> normalized XYZ (D65 white = 1.0) -> Lab
    xyz = np.clip(sample / SCENE_LINEAR_SCALE, 0.0, 2.0) @ _BT2020_TO_XYZ.T
    lab = colour.XYZ_to_Lab(xyz)
    return SceneTelemetry(
        width=frame.width,
        height=frame.height,
        p5_luma=round(p5, 4),
        p50_luma=round(p50, 4),
        p95_luma=round(p95, 4),
        p99_luma=round(p99, 4),
        mean_luma=round(mean_luma, 4),
        estimated_ev_from_midgray=round(est_ev, 2),
        clipped_highlight_pct=round(clipped_pct, 2),
        crushed_shadow_pct=round(crushed_pct, 2),
        mean_a_star=round(float(np.mean(lab[..., 1])), 2),
        mean_b_star=round(float(np.mean(lab[..., 2])), 2),
        noise_sigma=round(noise_sig, 5),
        exif_summary=frame.exif_summary,
    )


def linear_rec2020_to_srgb_uint8(linear_rec2020: np.ndarray) -> np.ndarray:
    """Neutral scene-referred preview encoder (soft shoulder roll-off above 0.8 -> sRGB uint8)."""
    srgb_lin = np.maximum(0.0, linear_rec2020 @ _BT2020_TO_SRGB.T)
    # Soft rolloff above 0.8 so headroom up to 1.8 compresses cleanly for the neutral reference preview
    knee = 0.80
    rolled = np.where(
        srgb_lin <= knee,
        srgb_lin,
        knee + (1.0 - knee) * np.tanh((srgb_lin - knee) / (1.0 - knee)),
    )
    rolled = np.clip(rolled, 0.0, 1.0)
    srgb = np.where(rolled <= 0.0031308, 12.92 * rolled, 1.055 * (rolled ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
