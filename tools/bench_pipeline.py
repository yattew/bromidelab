#!/usr/bin/env python3
"""Repeatable benchmark suite for BromideLab pipeline phases.

Measures:
  1. Film applications (neutral, portra_160, gold_200, lomochrome_purple, portra_400+clarity)
  2. Denoising (OIDN full L0 + L1 warm, opponent chroma wavelets Portrait 92/42)
  3. Zooming (24x L0 512px tiles cold & warm stock switch, 4-thread concurrent)
  4. Cropping & Fit preview (full-frame crop render, 1280px preview)
  5. Tone / Optics slider tweaks (exposure EV, contrast, halation, sharpening)
  6. Optional pixel parity (PSNR / max_diff) against saved baseline reference tiles

Usage:
  uv run python tools/bench_pipeline.py --label baseline --out .bench/baseline.json --save-ref .bench/ref_tiles
  uv run python tools/bench_pipeline.py --label cpu_dag --out .bench/cpu_dag.json --compare-ref .bench/ref_tiles
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from bromidelab.adapters.codec import PillowCodec
from bromidelab.adapters.decoder import decode_image
from bromidelab.contracts import (
    ComputeProfile,
    EditParams,
    JobSpec,
    TileSpec,
    make_source_fp,
)
from bromidelab.hardware import get_hardware_profile
from bromidelab.models import get_stock_spec
from bromidelab.pipeline.runner import analyze_full_frame, render_job
from bromidelab.pipeline.tile_engine import TileIntermediateCache, render_tile

DEFAULT_PHOTO = Path("/Users/yattew/Desktop/steak lunch day/DSC05840.ARW")
L0_VIEWPORT = [(tx, ty) for ty in range(2, 6) for tx in range(2, 8)]  # 24 tiles (512x512)


def _stock_edits(stock_id: str, **overrides: Any) -> EditParams:
    spec = get_stock_spec(stock_id)
    base: dict[str, Any] = {
        "stock_id": stock_id,
        "halation": float(spec.default_halation),
    }
    base.update(overrides)
    return EditParams(**base)


def _make_tile_job(
    src: Path,
    fp: Any,
    edits: EditParams,
    level: int,
    tx: int,
    ty: int,
    *,
    render_backend: str = "cpu",
    max_threads: int = 1,
) -> JobSpec:
    ck = f"bench_{edits.stock_id}_{level}_{tx}_{ty}"
    kw: dict[str, Any] = {"max_threads": max_threads}
    if "render_backend" in ComputeProfile.model_fields:
        kw["render_backend"] = render_backend
    return JobSpec(
        job_id=ck,
        project_id="bench",
        photo_id="p_bench",
        photo_name=src.name,
        source_path=str(src),
        source_fp=fp,
        kind="tile",
        lane="interactive",
        photo_rev=1,
        session_epoch=1,
        worker_epoch=1,
        edits=edits,
        quality_edge=512,
        tile=TileSpec(level=level, tx=tx, ty=ty, tile_size=512),
        apply_crop=False,
        cache_key=ck,
        artifact_path="/tmp/bench_tile.jpg",
        compute=ComputeProfile(**kw),
    )


def _make_frame_job(
    src: Path,
    fp: Any,
    edits: EditParams,
    kind: str,
    quality_edge: int,
    *,
    apply_crop: bool = True,
    render_backend: str = "cpu",
    max_threads: int = 0,
) -> JobSpec:
    ck = f"bench_{kind}_{edits.stock_id}_{quality_edge}"
    kw: dict[str, Any] = {"max_threads": max_threads}
    if "render_backend" in ComputeProfile.model_fields:
        kw["render_backend"] = render_backend
    return JobSpec(
        job_id=ck,
        project_id="bench",
        photo_id="p_bench",
        photo_name=src.name,
        source_path=str(src),
        source_fp=fp,
        kind=kind,  # type: ignore[arg-type]
        lane="interactive",
        photo_rev=1,
        session_epoch=1,
        worker_epoch=1,
        edits=edits,
        quality_edge=quality_edge,
        apply_crop=apply_crop,
        cache_key=ck,
        artifact_path="/tmp/bench_frame.jpg",
        compute=ComputeProfile(**kw),
    )


def _decode_rgb(jpeg_bytes: bytes) -> np.ndarray:
    import cv2

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _psnr_maxdiff(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    max_d = int(np.max(diff))
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.9, max_d
    return round(float(10.0 * np.log10((255.0 * 255.0) / mse)), 2), max_d


def _run_tile_batch(
    coords: list[tuple[int, int]],
    *,
    src: Path,
    fp: Any,
    decoded: Any,
    analysis: Any,
    codec: PillowCodec,
    tile_cache: TileIntermediateCache,
    edits: EditParams,
    level: int,
    threads: int,
    render_backend: str,
    gpu_backend: Any = None,
    capture_center: bool = False,
) -> tuple[float, dict[str, float], bytes | None]:
    # Warm single center tile stage breakdown after parallel run? Capture stage sums across batch.
    t0 = time.perf_counter()
    if threads <= 1:
        outs = [
            render_tile(
                _make_tile_job(
                    src, fp, edits, level, tx, ty, render_backend=render_backend, max_threads=1
                ),
                decoded=decoded,
                analysis=analysis,
                codec=codec,
                tile_cache=tile_cache,
                render_backend=gpu_backend,
            )
            for tx, ty in coords
        ]
    else:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            outs = list(
                ex.map(
                    lambda c: render_tile(
                        _make_tile_job(
                            src, fp, edits, level, c[0], c[1], render_backend=render_backend, max_threads=1
                        ),
                        decoded=decoded,
                        analysis=analysis,
                        codec=codec,
                        tile_cache=tile_cache,
                        render_backend=gpu_backend,
                    ),
                    coords,
                )
            )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    stages: dict[str, float] = {}
    for o in outs:
        for k, v in o.stage_ms.items():
            stages[k] = stages.get(k, 0.0) + float(v)
    stages = {k: round(v / max(1, len(outs)), 2) for k, v in stages.items()}
    center_bytes = outs[len(outs) // 2].encoded_bytes if (capture_center and outs) else None
    return round(wall_ms, 2), stages, center_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--photo", default=str(DEFAULT_PHOTO))
    ap.add_argument("--backend", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save-ref", default="")
    ap.add_argument("--compare-ref", default="")
    args = ap.parse_args()

    src = Path(args.photo)
    hw = get_hardware_profile()
    fp = make_source_fp(src)
    codec = PillowCodec()
    tile_cache = TileIntermediateCache()
    gpu_backend = None
    adapter_name = ""
    if args.backend == "wgpu":
        from bromidelab.adapters.wgpu_backend import WgpuRenderBackend

        gpu_backend = WgpuRenderBackend(max_vram_bytes=512_000_000)
        if gpu_backend.is_available():
            adapter_name = gpu_backend.adapter_name
            print(f"  wgpu adapter: {adapter_name}")
            gpu_backend.warmup()
        else:
            print("  WARNING: wgpu unavailable, falling back to CPU")

    # Check frame shape orientation so L0 coords are strictly in bounds
    t0 = time.perf_counter()
    decoded_full = decode_image(src, half_size=False, fast_demosaic=True)
    decode_full_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    decoded_half = decode_image(src, half_size=True, fast_demosaic=True)
    decode_half_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    analysis_full = analyze_full_frame(
        decoded_full.linear_rec2020,
        exif_summary=decoded_full.exif_summary,
        orig_w=decoded_full.native_width,
        orig_h=decoded_full.native_height,
    )
    analyze_full_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    analysis_half = analyze_full_frame(
        decoded_half.linear_rec2020,
        exif_summary=decoded_half.exif_summary,
        orig_w=decoded_half.native_width,
        orig_h=decoded_half.native_height,
    )

    h, w = decoded_full.linear_rec2020.shape[:2]
    max_tx = max(0, (w - 1) // 512)
    max_ty = max(0, (h - 1) // 512)
    coords = [
        (tx, ty)
        for ty in range(min(2, max_ty), min(max_ty + 1, 6))
        for tx in range(min(2, max_tx), min(max_tx + 1, 8))
    ][:24]

    results: dict[str, Any] = {
        "label": args.label,
        "backend": args.backend,
        "adapter": adapter_name,
        "threads": args.threads,
        "photo": src.name,
        "dims": [w, h],
        "tile_count": len(coords),
        "hw": {"cores": hw.cpu_cores, "ram_gb": hw.total_ram_gb, "tile_workers": hw.tile_workers},
        "setup_ms": {
            "decode_full": decode_full_ms,
            "decode_half": decode_half_ms,
            "analyze_full": analyze_full_ms,
        },
        "metrics": {},
        "stages": {},
        "parity": {},
    }

    ref_dir = Path(args.save_ref) if args.save_ref else None
    cmp_dir = Path(args.compare_ref) if args.compare_ref else None
    if ref_dir:
        ref_dir.mkdir(parents=True, exist_ok=True)

    def record(name: str, wall_ms: float, stages: dict[str, float], center: bytes | None) -> None:
        results["metrics"][name] = wall_ms
        results["stages"][name] = stages
        if center is not None:
            if ref_dir:
                (ref_dir / f"{name}.jpg").write_bytes(center)
            if cmp_dir and (cmp_dir / f"{name}.jpg").is_file():
                ref_rgb = _decode_rgb((cmp_dir / f"{name}.jpg").read_bytes())
                cur_rgb = _decode_rgb(center)
                psnr, maxd = _psnr_maxdiff(ref_rgb, cur_rgb)
                results["parity"][name] = {"psnr_db": psnr, "max_diff": maxd}
        print(f"  {name:30s}: {wall_ms:7.1f} ms  stages={stages}")

    print(f"=== Benchmark: {args.label} (backend={args.backend}, threads={args.threads}, {len(coords)} L0 tiles) ===")
    print(f"  setup: decode_full={decode_full_ms}ms decode_half={decode_half_ms}ms analyze={analyze_full_ms}ms")

    # 1. Warm L0 zoomed baseline (neutral)
    w_ms, st, jb = _run_tile_batch(
        coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full, codec=codec,
        tile_cache=tile_cache, edits=_stock_edits("neutral"), level=0, threads=args.threads,
        render_backend=args.backend, gpu_backend=gpu_backend, capture_center=True,
    )
    record("zoom_neutral_24t", w_ms, st, jb)

    # 2. Film stock switches (all zoomed 24x L0 tiles)
    for key, edits in [
        ("film_portra_160_24t", _stock_edits("kodak_portra_160")),
        ("film_gold_200_24t", _stock_edits("kodak_gold_200")),
        ("film_lomochrome_purple_24t", _stock_edits("lomochrome_purple")),
        ("film_portra_clarity_24t", _stock_edits("kodak_portra_400", clarity=28.0)),
    ]:
        w_ms, st, jb = _run_tile_batch(
            coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full, codec=codec,
            tile_cache=tile_cache, edits=edits, level=0, threads=args.threads,
            render_backend=args.backend, gpu_backend=gpu_backend, capture_center=True,
        )
        record(key, w_ms, st, jb)

    # 3. Slider tweaks (same stock, testing checkpoint reuse!)
    for key, edits in [
        ("slider_exposure_ev_24t", _stock_edits("kodak_portra_160", exposure_ev=0.75)),
        ("slider_contrast_curve_24t", _stock_edits("kodak_portra_160", contrast=35.0, vibrance=25.0, saturation=15.0)),
        ("slider_sharpen_24t", _stock_edits("kodak_portra_160", sharpening=65.0)),
        ("slider_bloom_hal_24t", _stock_edits("kodak_portra_160", bloom=35.0, halation=45.0)),
        ("slider_dehaze_tone_24t", _stock_edits("kodak_portra_160", dehaze=30.0, highlights=-35.0, shadows=40.0)),
    ]:
        w_ms, st, jb = _run_tile_batch(
            coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full, codec=codec,
            tile_cache=tile_cache, edits=edits, level=0, threads=args.threads,
            render_backend=args.backend, gpu_backend=gpu_backend, capture_center=True,
        )
        record(key, w_ms, st, jb)

    # 4. Denoising (OIDN + opponent chroma wavelets on 24x L0 tiles)
    ed_nr_92 = _stock_edits("kodak_portra_160", chroma_nr=92.0, luma_nr=42.0)
    w_ms, st, jb = _run_tile_batch(
        coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full, codec=codec,
        tile_cache=tile_cache, edits=ed_nr_92, level=0, threads=args.threads,
        render_backend=args.backend, gpu_backend=gpu_backend, capture_center=True,
    )
    record("denoise_portrait_cold_24t", w_ms, st, jb)

    # Second NR run: change film stock while NR stays fixed (must hit post_dn / oidn cache!)
    ed_nr_gold = _stock_edits("kodak_gold_200", chroma_nr=92.0, luma_nr=42.0)
    w_ms, st, jb = _run_tile_batch(
        coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full, codec=codec,
        tile_cache=tile_cache, edits=ed_nr_gold, level=0, threads=args.threads,
        render_backend=args.backend, gpu_backend=gpu_backend, capture_center=True,
    )
    record("denoise_cached_stock_swap_24t", w_ms, st, jb)

    # Third NR run: tweak NR slider (must hit oidn cache, rerun wavelets only!)
    ed_nr_60 = _stock_edits("kodak_gold_200", chroma_nr=60.0, luma_nr=20.0)
    w_ms, st, jb = _run_tile_batch(
        coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full, codec=codec,
        tile_cache=tile_cache, edits=ed_nr_60, level=0, threads=args.threads,
        render_backend=args.backend, gpu_backend=gpu_backend, capture_center=True,
    )
    record("denoise_nr_slider_tweak_24t", w_ms, st, jb)

    # 5. Cropping & Fit preview
    for key, dec_src, ana_src, edits, qedge, apply_crop in [
        ("preview_fit_1280", decoded_half, analysis_half, _stock_edits("kodak_portra_160"), 1280, True),
        ("crop_fullres_roi_1280", decoded_full, analysis_full, _stock_edits("kodak_portra_160", crop_x=0.25, crop_y=0.25, crop_w=0.4, crop_h=0.4), 1280, True),
        ("crop_uncropped_1280", decoded_half, analysis_half, _stock_edits("kodak_portra_160", crop_x=0.25, crop_y=0.25, crop_w=0.4, crop_h=0.4), 1280, False),
    ]:
        t0 = time.perf_counter()
        out = render_job(
            _make_frame_job(src, fp, edits, "preview", qedge, apply_crop=apply_crop, render_backend=args.backend),
            decoded=dec_src,
            analysis=ana_src,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        record(key, ms, out.stage_ms, out.encoded_bytes)

    # 6. Cache footprint estimate
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    if results["parity"]:
        min_psnr = min(v["psnr_db"] for v in results["parity"].values())
        max_diff = max(v["max_diff"] for v in results["parity"].values())
        print(f"Parity summary: min_PSNR={min_psnr:.2f} dB, max_diff={max_diff}/255")
    if gpu_backend is not None:
        gpu_backend.release_device()


if __name__ == "__main__":
    main()
