"""Single-image RAW + Film Simulation export pipeline (grain-free, non-AI)."""

from dataclasses import dataclass
import gc
from pathlib import Path
import time

from PIL import Image

from film_sim.denoise import recommend_nr_for_sigma
from film_sim.engine import render_photo
from film_sim.models import EditParams, SceneTelemetry
from film_sim.raw_io import extract_telemetry, load_linear_frame


@dataclass
class ProcessResult:
    input_path: Path
    output_path: Path
    width: int
    height: int
    telemetry: SceneTelemetry
    edits: EditParams
    elapsed_s: float


def process_image(
    input_path: Path,
    output_path: Path,
    edits: EditParams | None = None,
    *,
    fmt: str = "jpeg",
    quality: int = 96,
    max_edge: int | None = None,
    auto_nr: bool = False,
) -> ProcessResult:
    """Render one RAW/image file with the given EditParams + Film Simulation to disk."""
    t0 = time.perf_counter()
    edits = edits or EditParams()
    frame = load_linear_frame(input_path)
    telemetry = extract_telemetry(frame)
    exif_bytes = frame.exif_bytes
    if auto_nr:
        rec_c, rec_l = recommend_nr_for_sigma(
            telemetry.noise_sigma, modern_film=edits.modern_film
        )
        edits = edits.model_copy(update={"chroma_nr": rec_c, "luma_nr": rec_l})

    final_u8 = render_photo(
        frame.linear_rec2020,
        edits=edits,
        is_proxy=False,
        apply_crop=True,
    )
    del frame
    im = Image.fromarray(final_u8)
    del final_u8
    if max_edge and max(im.size) > max_edge:
        im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmt_low = fmt.lower()
    save_kwargs: dict = {}
    if fmt_low in ("jpg", "jpeg"):
        save_kwargs = {"format": "JPEG", "quality": max(60, min(100, quality)), "subsampling": 0, "optimize": True}
    elif fmt_low == "png":
        save_kwargs = {"format": "PNG", "optimize": True}
    elif fmt_low in ("tif", "tiff"):
        save_kwargs = {"format": "TIFF", "compression": "tiff_adobe_deflate"}
    elif fmt_low == "webp":
        save_kwargs = {"format": "WEBP", "quality": max(60, min(100, quality)), "method": 4}
    else:
        save_kwargs = {"format": "JPEG", "quality": 96, "subsampling": 0, "optimize": True}

    if exif_bytes and fmt_low in ("jpg", "jpeg", "tif", "tiff", "webp"):
        save_kwargs["exif"] = exif_bytes
    try:
        im.save(output_path, **save_kwargs)
    except ValueError:
        save_kwargs.pop("exif", None)
        im.save(output_path, **save_kwargs)

    w_out, h_out = im.size
    im.close()
    gc.collect()
    return ProcessResult(
        input_path=input_path,
        output_path=output_path,
        width=w_out,
        height=h_out,
        telemetry=telemetry,
        edits=edits,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
