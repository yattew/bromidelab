"""Lightweight subprocess entrypoint for cached 320px project-picker JPEG thumbnails."""

from __future__ import annotations

import io
from pathlib import Path
import sys

import numpy as np

try:
    from pillow_heif import register_heif_opener as _register_heif_opener

    _register_heif_opener()
except Exception:
    pass

from PIL import Image, ImageOps


def _normalize_int_grayscale(im: Image.Image) -> Image.Image:
    """Scale 16-bit/integer grayscale modes to uint8 'L' before RGB conversion."""
    arr = np.asarray(im, dtype=np.float32)
    if im.mode in ("I;16", "I;16L", "I;16B", "I;16N"):
        u8 = np.clip(arr * (255.0 / 65535.0) + 0.5, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(u8, mode="L")
    if arr.size == 0:
        return Image.fromarray(np.zeros(arr.shape, dtype=np.uint8), mode="L")
    min_v = float(arr.min())
    max_v = float(arr.max())
    if min_v < 0.0:
        span = max(max_v - min_v, 1.0)
        u8 = np.clip((arr - min_v) * (255.0 / span) + 0.5, 0.0, 255.0).astype(np.uint8)
    elif max_v > 65535.0:
        u8 = np.clip(arr * (255.0 / max_v) + 0.5, 0.0, 255.0).astype(np.uint8)
    elif max_v > 255.0:
        u8 = np.clip(arr * (255.0 / 65535.0) + 0.5, 0.0, 255.0).astype(np.uint8)
    else:
        u8 = np.clip(arr + 0.5, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="L")


def render_picker_thumb(path: Path, max_edge: int = 320, quality: int = 80) -> bytes:
    """Decode and downscale a raster/HEIC image into an upright 4:2:0 JPEG thumbnail."""
    edge = max(64, min(1024, int(max_edge)))
    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("RGB", (edge, edge))
        orig_mode = im.mode
        icc_profile = im.info.get("icc_profile") if orig_mode in ("RGB", "RGBA", "P") else None
        work = ImageOps.exif_transpose(im)
        work.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        if work.mode in ("I", "I;16", "I;16L", "I;16B", "I;16N"):
            prev = work
            work = _normalize_int_grayscale(prev)
            if prev is not im:
                prev.close()
        if work.mode != "RGB":
            prev = work
            work = prev.convert("RGB")
            if prev is not im:
                prev.close()
        try:
            buf = io.BytesIO()
            save_kwargs: dict[str, object] = {
                "format": "JPEG",
                "quality": int(quality),
                "subsampling": 2,
            }
            if isinstance(icc_profile, (bytes, bytearray)) and icc_profile:
                save_kwargs["icc_profile"] = bytes(icc_profile)
            work.save(buf, **save_kwargs)
            return buf.getvalue()
        finally:
            if work is not im:
                work.close()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 1 or len(args) > 2:
        sys.stderr.write("usage: python -m bromidelab.adapters.picker_thumb <path> [max_edge]\n")
        return 2
    src = Path(args[0])
    max_edge = int(args[1]) if len(args) == 2 else 320
    if not src.is_file():
        return 1
    try:
        blob = render_picker_thumb(src, max_edge=max_edge)
    except Exception as exc:
        sys.stderr.write(f"picker_thumb failed: {exc}\n")
        return 1
    sys.stdout.buffer.write(blob)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
