"""Lightweight subprocess entrypoint for cached 320px project-picker JPEG thumbnails."""

from __future__ import annotations

import io
from pathlib import Path
import sys

try:
    from pillow_heif import register_heif_opener as _register_heif_opener

    _register_heif_opener()
except Exception:
    pass

from PIL import Image, ImageOps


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
        if work.mode != "RGB":
            work = work.convert("RGB")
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
