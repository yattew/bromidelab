"""Prepare the 20-RAW decoded dataset for the BromideLab Gold Negative & Scanner study.

Reuses bromidelab.adapters.decoder.RawPyDecoder directly for linear Rec.2020 decoding
(SCENE_LINEAR_SCALE = 1.80, camera WB, Orientation=1 normalization).
Outputs strictly under .bench/gold_joy_study/.
"""

from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import rawpy

from bromidelab.adapters.decoder import RawPyDecoder, SCENE_LINEAR_SCALE

OUT_DIR = Path(".bench/gold_joy_study")
CACHE_DIR = OUT_DIR / "decoded_cache"
CORE_DIR = Path(".bench/corpus/core")
WALK_DIR = Path("/Users/yattew/Desktop/photo walk 18-12-2026")

CORE_FILES: list[tuple[str, str, str]] = [
    # (filename, bucket, camera)
    ("01_apple_iphone8_12mp.dng", "core_mobile_dng", "Apple iPhone 8"),
    ("02_apple_iphone12pro_proraw_12mp.DNG", "core_proraw", "Apple iPhone 12 Pro"),
    ("04_nikon_d700_12mp.NEF", "core_ff_ccd_era", "Nikon D700"),
    ("05_canon_eos_m10_18mp.CR2", "core_canon_apsc", "Canon EOS M10"),
    ("06_olympus_em1mk2_colorchecker_20mp.ORF", "core_colorchecker", "Olympus E-M1 Mark II"),
    ("07_leica_m10_24mp.dng", "core_leica_dng", "Leica M10"),
    ("08_nikon_z6_24mp.NEF", "core_nikon_z", "Nikon Z6"),
    ("10_fujifilm_xt3_xtrans_26mp.RAF", "core_fuji_xtrans", "Fujifilm X-T3"),
    ("11_sony_a7rm2_42mp.ARW", "core_sony_42mp", "Sony A7R II"),
    ("12_canon_eos_r5_45mp.CR3", "core_canon_r5", "Canon EOS R5"),
]

CURATED_WALK_PICKS: list[tuple[str, str, bool]] = [
    # (filename, bucket, is_hero_scanner)
    ("DSC05925.ARW", "night_warm_street", True),
    ("DSC05929.ARW", "night_mixed_lights", False),
    ("DSC05955.ARW", "vivid_orange_flowers", True),
    ("DSC05967.ARW", "crimson_macro_dark", False),
    ("DSC05979.ARW", "purple_foliage_shade", False),
    ("DSC06003.ARW", "magenta_bougainvillea", False),
    ("DSC06007.ARW", "playground_person_shadow", True),
    ("DSC06027.ARW", "cat_architecture_shade", False),
    ("DSC06047.ARW", "green_foliage_butterfly", True),
    ("DSC06055.ARW", "white_building_overcast", True),
]

MAX_LONG_EDGE = 1024
MIN_FRAME_GAP = 6


def _extract_frame_index(path: Path) -> int:
    nums = re.findall(r"\d+", path.stem)
    return int(nums[-1]) if nums else 0


def _srgb_to_lab_approx(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized sRGB [0..1] -> approximate CIE L*, a*, b* for thumbnail/scene stats."""
    c = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    # Approximate sRGB -> linear
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    # Linear RGB -> XYZ (D65)
    x = 0.4124564 * lin[..., 0] + 0.3575761 * lin[..., 1] + 0.1804375 * lin[..., 2]
    y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    z = 0.0193339 * lin[..., 0] + 0.1191920 * lin[..., 1] + 0.9503041 * lin[..., 2]
    # Normalize by D65 white
    xn = x / 0.95047
    zn = z / 1.08883
    delta = 6.0 / 29.0
    d3 = delta ** 3
    k = 1.0 / (3.0 * delta ** 2)

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > d3, np.cbrt(np.maximum(t, 0.0)), k * t + 4.0 / 29.0)

    fx, fy, fz = f(xn), f(y), f(zn)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return L, a, b


def _rec2020_to_srgb_approx(linear_rec2020: np.ndarray) -> np.ndarray:
    """Simple Rec.2020 linear -> sRGB display approx for Lab chroma telemetry."""
    m = np.array(
        [
            [1.6604910, -0.5876411, -0.0728499],
            [-0.1245505, 1.1328999, -0.0083494],
            [-0.0181508, -0.1005789, 1.1187297],
        ],
        dtype=np.float32,
    )
    rgb = np.einsum("hwc,dc->hwd", linear_rec2020, m)
    rgb = np.clip(rgb / np.float32(SCENE_LINEAR_SCALE), 0.0, 1.0)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.power(np.maximum(rgb, 1e-8), 1.0 / 2.4) - 0.055)


def _area_resize_float32(arr: np.ndarray, max_long_edge: int) -> np.ndarray:
    """Resize float32 (H, W, 3) array so long edge <= max_long_edge using area-like downsampling."""
    h, w, _ = arr.shape
    long_edge = max(h, w)
    if long_edge <= max_long_edge:
        return np.ascontiguousarray(arr, dtype=np.float32)
    scale = max_long_edge / float(long_edge)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    # Use Pillow BOX (area) resampling per channel for exact float32 preservation without 8-bit quantization.
    out = np.empty((new_h, new_w, 3), dtype=np.float32)
    for ch in range(3):
        pil_ch = Image.fromarray(arr[..., ch], mode="F")
        resized = pil_ch.resize((new_w, new_h), Image.Resampling.BOX)
        out[..., ch] = np.asarray(resized, dtype=np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


def _extract_thumb_rgb(path: Path, max_edge: int = 320) -> np.ndarray:
    """Extract embedded JPEG/bitmap thumbnail via rawpy; fallback to half_size demosaic."""
    try:
        with rawpy.imread(str(path)) as raw:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                im = Image.open(io.BytesIO(thumb.data))
                im = ImageOps.exif_transpose(im).convert("RGB")
            elif thumb.format == rawpy.ThumbFormat.BITMAP:
                im = Image.fromarray(thumb.data).convert("RGB")
            else:
                raise ValueError(f"Unsupported thumb format: {thumb.format}")
            im.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
            return np.asarray(im, dtype=np.float32) / 255.0
    except Exception:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
            im = Image.fromarray(rgb).convert("RGB")
            im.thumbnail((max_edge, max_edge), Image.Resampling.BILINEAR)
            return np.asarray(im, dtype=np.float32) / 255.0


def _score_thumbnail(rgb: np.ndarray) -> dict[str, float]:
    L, a, b = _srgb_to_lab_approx(rgb)
    h = rgb.shape[0]
    upper_L, upper_a, upper_b = L[: h // 2], a[: h // 2], b[: h // 2]

    mean_L = float(np.mean(L))
    contrast = float(np.percentile(L, 95) - np.percentile(L, 5))
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    chroma = np.hypot(a, b)
    mean_chroma = float(np.mean(chroma))
    sat_high = float(np.mean(chroma > 35.0))
    dark_frac = float(np.mean(L < 18.0))
    bright_frac = float(np.mean(L > 72.0))

    # Green foliage: negative a*, positive b*, moderate chroma
    green_frac = float(np.mean((a < -8.0) & (b > 4.0) & (L > 15.0) & (L < 80.0)))
    # Blue sky in upper half: negative b*, near-neutral/slightly cool a*, bright
    blue_sky_frac = float(np.mean((upper_b < -10.0) & (upper_L > 35.0)))
    # Warm subject / skin-like: positive a* and positive b*, mid L*
    warm_skin_frac = float(np.mean((a > 5.0) & (a < 32.0) & (b > 8.0) & (b < 42.0) & (L > 28.0) & (L < 80.0)))
    # Vivid red/yellow accent
    vivid_accent = float(np.mean((chroma > 42.0) & (L > 20.0) & (L < 88.0)))

    return {
        "bright_sun_warm": (mean_L / 100.0) * 1.4 + (max(mean_b, 0.0) / 30.0) * 1.2 + bright_frac * 1.5,
        "open_shade": (1.0 - abs(mean_L - 48.0) / 50.0) + max(-mean_b, 0.0) / 20.0 * 0.8 + (1.0 - contrast / 100.0) * 0.5,
        "green_foliage": green_frac * 3.0 + max(-mean_a, 0.0) / 20.0,
        "blue_sky": blue_sky_frac * 3.5 + max(-float(np.mean(upper_b)), 0.0) / 25.0,
        "warm_subject_or_skin": warm_skin_frac * 3.0 + (1.0 - abs(mean_L - 52.0) / 50.0) * 0.4,
        "high_contrast_shadow": (contrast / 90.0) * 1.8 + dark_frac * 1.2 + bright_frac * 1.0,
        "tungsten_night": dark_frac * 2.5 + (1.0 - mean_L / 100.0) * 1.5 + max(mean_b, 0.0) / 25.0 * 0.8,
        "neutral_architectural": (1.0 - mean_chroma / 40.0) * 1.8 + (contrast / 90.0) * 0.7 - green_frac - blue_sky_frac * 0.5,
        "vivid_accent": vivid_accent * 3.5 + sat_high * 1.5,
        "overcast_flat": (1.0 - contrast / 90.0) * 2.0 + (1.0 - mean_chroma / 45.0) * 1.0 + (1.0 - abs(mean_L - 55.0) / 50.0) * 0.5,
    }


def _select_walk_frames(walk_files: list[Path]) -> list[tuple[Path, str]]:
    print(f"Scanning {len(walk_files)} walk ARW thumbnails...")
    records: list[dict[str, Any]] = []
    for i, path in enumerate(walk_files):
        rgb = _extract_thumb_rgb(path, max_edge=256)
        scores = _score_thumbnail(rgb)
        records.append(
            {
                "path": path,
                "idx": _extract_frame_index(path),
                "scores": scores,
            }
        )
        if (i + 1) % 30 == 0 or (i + 1) == len(walk_files):
            print(f"  scanned {i + 1}/{len(walk_files)}")

    selected: list[tuple[Path, str]] = []
    used_indices: list[int] = []
    used_paths: set[Path] = set()

    for bucket in WALK_BUCKETS:
        ranked = sorted(records, key=lambda r: r["scores"][bucket], reverse=True)
        chosen = None
        # Try with >= MIN_FRAME_GAP first, then relax if needed
        for gap in (MIN_FRAME_GAP, 3, 1, 0):
            for rec in ranked:
                if rec["path"] in used_paths:
                    continue
                if all(abs(rec["idx"] - ui) >= gap for ui in used_indices):
                    chosen = rec
                    break
            if chosen is not None:
                break
        if chosen is None:
            raise RuntimeError(f"Could not select frame for bucket {bucket}")
        selected.append((chosen["path"], bucket))
        used_indices.append(chosen["idx"])
        used_paths.add(chosen["path"])
        print(f"  bucket {bucket:22s} -> {chosen['path'].name} (score={chosen['scores'][bucket]:.3f})")
    return selected


def _save_contact_sheet(selected: list[tuple[Path, str]], out_path: Path) -> None:
    cols, rows = 5, 2
    tile_w, tile_h = 360, 270
    label_h = 46
    pad = 12
    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows * (tile_h + label_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13)
    except Exception:
        font = ImageFont.load_default()

    for idx, (path, bucket) in enumerate(selected):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + label_h + pad)
        rgb = _extract_thumb_rgb(path, max_edge=tile_w)
        im = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8))
        im.thumbnail((tile_w, tile_h), Image.Resampling.BILINEAR)
        px = x0 + (tile_w - im.width) // 2
        py = y0 + (tile_h - im.height) // 2
        canvas.paste(im, (px, py))
        draw.text((x0 + 4, y0 + tile_h + 4), bucket, fill=(240, 200, 110), font=font)
        draw.text((x0 + 4, y0 + tile_h + 22), path.name, fill=(220, 220, 220), font=font)

    canvas.save(out_path, format="JPEG", quality=90)
    print(f"Saved contact sheet: {out_path}")


def _compute_telemetry(linear_rec2020: np.ndarray) -> dict[str, float]:
    # Rec.2020 luminance weights
    luma = (
        0.2627 * linear_rec2020[..., 0]
        + 0.6780 * linear_rec2020[..., 1]
        + 0.0593 * linear_rec2020[..., 2]
    )
    p5, p50, p95, p99 = np.percentile(luma, [5, 50, 95, 99])
    mean_luma = float(np.mean(luma))
    est_ev = math.log2(max(float(p50), 1e-6) / 0.18)
    clipped_pct = float(np.mean(np.max(linear_rec2020, axis=-1) >= SCENE_LINEAR_SCALE * 0.995) * 100.0)
    srgb = _rec2020_to_srgb_approx(linear_rec2020)
    _, a, b = _srgb_to_lab_approx(srgb)
    return {
        "p5": round(float(p5), 5),
        "p50": round(float(p50), 5),
        "p95": round(float(p95), 5),
        "p99": round(float(p99), 5),
        "mean_luma": round(mean_luma, 5),
        "est_ev": round(est_ev, 3),
        "clipped_pct": round(clipped_pct, 3),
        "mean_a": round(float(np.mean(a)), 3),
        "mean_b": round(float(np.mean(b)), 3),
    }


def _decode_and_cache(
    decoder: RawPyDecoder,
    path: Path,
    scene_id: str,
) -> tuple[Path, dict[str, float], int, int]:
    decoded = decoder.decode(path, half_size=True, fast_demosaic=False)
    arr = _area_resize_float32(decoded.linear_rec2020, MAX_LONG_EDGE)
    arr = np.maximum(arr, 0.0)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in decoded {scene_id}")
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    npy_path = CACHE_DIR / f"{scene_id}.npy"
    np.save(npy_path, arr)
    telemetry = _compute_telemetry(arr)
    return npy_path, telemetry, int(arr.shape[0]), int(arr.shape[1])


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    decoder = RawPyDecoder()

    selected_walk: list[tuple[Path, str]] = []
    hero_walk_buckets: set[str] = set()
    for fname, bucket, is_hero in CURATED_WALK_PICKS:
        p = WALK_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing curated walk RAW: {p}")
        selected_walk.append((p, bucket))
        if is_hero:
            hero_walk_buckets.add(bucket)

    contact_sheet_path = OUT_DIR / "walk_thumbnails.jpg"
    _save_contact_sheet(selected_walk, contact_sheet_path)

    hero_buckets = {"core_colorchecker"} | hero_walk_buckets

    manifest_entries: list[dict[str, Any]] = []
    active_npy_names: set[str] = set()

    print("Loading/decoding 10 core RAWs...")
    for filename, bucket, camera in CORE_FILES:
        path = CORE_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing core RAW: {path}")
        scene_id = path.stem
        npy_path = CACHE_DIR / f"{scene_id}.npy"
        if npy_path.exists():
            arr = np.load(npy_path)
            telemetry = _compute_telemetry(arr)
            h, w = int(arr.shape[0]), int(arr.shape[1])
            cached_tag = " (reused)"
        else:
            npy_path, telemetry, h, w = _decode_and_cache(decoder, path, scene_id)
            cached_tag = ""
        active_npy_names.add(npy_path.name)
        entry = {
            "scene_id": scene_id,
            "source_group": "core",
            "bucket": bucket,
            "camera": camera,
            "path": str(path),
            "npy_path": str(npy_path),
            "height": h,
            "width": w,
            "is_hero_scanner": bucket in hero_buckets,
            **telemetry,
        }
        manifest_entries.append(entry)
        print(f"  {scene_id:40s} {w}x{h} ev={telemetry['est_ev']:+.2f} clip={telemetry['clipped_pct']:.2f}%{cached_tag}")

    print("Decoding 10 curated walk RAWs...")
    for path, bucket in selected_walk:
        scene_id = f"walk_{bucket}_{path.stem}"
        npy_path, telemetry, h, w = _decode_and_cache(decoder, path, scene_id)
        active_npy_names.add(npy_path.name)
        entry = {
            "scene_id": scene_id,
            "source_group": "walk",
            "bucket": bucket,
            "camera": "Sony (photo walk 18-12-2026)",
            "path": str(path),
            "npy_path": str(npy_path),
            "height": h,
            "width": w,
            "is_hero_scanner": bucket in hero_buckets,
            **telemetry,
        }
        manifest_entries.append(entry)
        print(f"  {scene_id:44s} {w}x{h} ev={telemetry['est_ev']:+.2f} clip={telemetry['clipped_pct']:.2f}%")

    # Remove stale .npy files from previous heuristic picks
    removed = 0
    for existing in CACHE_DIR.glob("*.npy"):
        if existing.name not in active_npy_names:
            existing.unlink()
            removed += 1
    if removed:
        print(f"Removed {removed} stale .npy file(s) from {CACHE_DIR}")

    manifest_path = OUT_DIR / "raw_manifest.json"
    manifest = {
        "scene_linear_scale": SCENE_LINEAR_SCALE,
        "color_space": "linear_rec2020",
        "max_long_edge": MAX_LONG_EDGE,
        "contact_sheet": str(contact_sheet_path),
        "count": len(manifest_entries),
        "hero_count": sum(1 for e in manifest_entries if e["is_hero_scanner"]),
        "scenes": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved manifest: {manifest_path} ({manifest['count']} scenes, {manifest['hero_count']} hero)")

    # Verification
    cached_files = sorted(p.name for p in CACHE_DIR.glob("*.npy"))
    assert len(cached_files) == 20, f"Expected 20 .npy files in cache, found {len(cached_files)}"
    for entry in manifest_entries:
        p = Path(entry["npy_path"])
        assert p.exists(), f"Missing {p}"
        arr = np.load(p)
        assert arr.dtype == np.float32, f"Bad dtype {arr.dtype} for {p}"
        assert arr.ndim == 3 and arr.shape[2] == 3, f"Bad shape {arr.shape} for {p}"
        assert np.all(np.isfinite(arr)), f"Non-finite values in {p}"
        assert float(arr.min()) >= 0.0, f"Negative values in {p}"
    with Image.open(contact_sheet_path) as cs:
        cs.verify()
    print("Verification PASSED: exactly 20 .npy files valid float32 >= 0 finite; walk_thumbnails.jpg readable.")


if __name__ == "__main__":
    main()
