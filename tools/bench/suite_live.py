#!/usr/bin/env python3
"""Suite 1: Live interactive rendering benchmark for BromideLab (CPU vs WebGPU).

Measures 32 live render scenarios (setup, 9 film stocks, NR + clarity, all sliders,
zoom/pan/preview/crop), a 10-step EV/contrast scrub burst, and pre-JPEG uint8 parity.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import inspect
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bromidelab.adapters.codec import PillowCodec
from bromidelab.adapters.decoder import decode_image
from bromidelab.contracts import (
    HSL_BANDS,
    ComputeProfile,
    EditParams,
    HslBandAdjust,
    JobSpec,
    TileSpec,
    make_source_fp,
)
from bromidelab.models import get_stock_spec
from bromidelab.pipeline.runner import analyze_full_frame, decode_source, render_job
from bromidelab.pipeline.tile_engine import TileIntermediateCache, render_tile

try:
    from tools.bench import common
except ImportError:
    import common  # type: ignore[no-redef]


class _CapturingCodec:
    """Wraps PillowCodec to capture exact pre-JPEG uint8 RGB pixels per encode call."""

    def __init__(self, inner: PillowCodec) -> None:
        self._inner = inner
        self._local = threading.local()

    def take_last_rgb(self) -> np.ndarray | None:
        arr = getattr(self._local, "last_rgb", None)
        self._local.last_rgb = None
        return arr

    def clear(self) -> None:
        self._local.last_rgb = None

    def encode_bgra_jpeg(
        self, bgra_u8: np.ndarray, *, quality: int
    ) -> tuple[bytes, str, int, int] | None:
        try:
            rgb = np.ascontiguousarray(bgra_u8[..., 2::-1], dtype=np.uint8)
            self._local.last_rgb = rgb
        except Exception:
            self._local.last_rgb = None
        return self._inner.encode_bgra_jpeg(bgra_u8, quality=quality)

    def encode(
        self,
        rgb_u8: np.ndarray,
        *,
        fmt: str,
        quality: int,
        exif_bytes: bytes | None = None,
        max_edge: int | None = None,
    ) -> tuple[bytes, str, int, int]:
        try:
            self._local.last_rgb = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
        except Exception:
            self._local.last_rgb = None
        return self._inner.encode(
            rgb_u8,
            fmt=fmt,
            quality=quality,
            exif_bytes=exif_bytes,
            max_edge=max_edge,
        )


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _filter_model_fields(model_cls: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    fields = getattr(model_cls, "model_fields", None)
    if isinstance(fields, dict):
        return {k: v for k, v in kwargs.items() if k in fields}
    return _filter_kwargs(model_cls, kwargs)


def _film_base_override() -> dict[str, Any]:
    fields = getattr(EditParams, "model_fields", {})
    return {"film_mode": "film_base"} if "film_mode" in fields else {"modern_film": True}


def _stock_edits(stock_id: str, **overrides: Any) -> EditParams:
    spec = get_stock_spec(stock_id)
    base: dict[str, Any] = {
        "stock_id": stock_id,
        "halation": float(spec.default_halation),
    }
    base.update(overrides)
    return EditParams.sanitize(_filter_model_fields(EditParams, base))


def _make_compute_profile(*, render_backend: str, max_threads: int) -> ComputeProfile:
    return ComputeProfile(
        **_filter_model_fields(
            ComputeProfile,
            {"max_threads": max_threads, "render_backend": render_backend},
        )
    )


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
    return JobSpec(
        **_filter_model_fields(
            JobSpec,
            {
                "job_id": ck,
                "project_id": "bench",
                "photo_id": "p_bench",
                "photo_name": src.name,
                "source_path": str(src),
                "source_fp": fp,
                "kind": "tile",
                "lane": "interactive",
                "photo_rev": 1,
                "session_epoch": 1,
                "worker_epoch": 1,
                "edits": edits,
                "quality_edge": 512,
                "tile": TileSpec(level=level, tx=tx, ty=ty, tile_size=512),
                "apply_crop": False,
                "cache_key": ck,
                "artifact_path": "/tmp/bench_tile.jpg",
                "compute": _make_compute_profile(
                    max_threads=max_threads, render_backend=render_backend
                ),
            },
        )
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
    return JobSpec(
        **_filter_model_fields(
            JobSpec,
            {
                "job_id": ck,
                "project_id": "bench",
                "photo_id": "p_bench",
                "photo_name": src.name,
                "source_path": str(src),
                "source_fp": fp,
                "kind": kind,
                "lane": "interactive",
                "photo_rev": 1,
                "session_epoch": 1,
                "worker_epoch": 1,
                "edits": edits,
                "quality_edge": quality_edge,
                "apply_crop": apply_crop,
                "cache_key": ck,
                "artifact_path": "/tmp/bench_frame.jpg",
                "compute": _make_compute_profile(
                    max_threads=max_threads, render_backend=render_backend
                ),
            },
        )
    )


def _decode_rgb_bytes(jpeg_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_png_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _save_png_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB").save(path, format="PNG")


def _parity_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    max_d = int(np.max(diff))
    exact_1lsb = float(np.mean(diff <= 1) * 100.0)
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    psnr = 99.9 if mse <= 1e-12 else round(float(10.0 * np.log10((255.0 * 255.0) / mse)), 2)
    return {
        "psnr_db": psnr,
        "max_diff": max_d,
        "exact_1lsb_pct": round(exact_1lsb, 2),
    }


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 2)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 2)


def _avg_stages(stage_list: list[dict[str, float]]) -> dict[str, float]:
    if not stage_list:
        return {}
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for st in stage_list:
        for k, v in st.items():
            totals[k] = totals.get(k, 0.0) + float(v)
            counts[k] = counts.get(k, 0) + 1
    return {k: round(totals[k] / counts[k], 2) for k in sorted(totals)}


def _resolve_anchor_photo(photo_arg: str) -> Path:
    if photo_arg:
        p = Path(photo_arg).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Anchor photo not found: {p}")
        return p
    entries = common.load_corpus_manifest("core", require_present=True)
    for entry in entries:
        if entry.is_live_default:
            return entry.local_path()
    if entries:
        return entries[0].local_path()
    raise FileNotFoundError(
        "No core corpus photos found locally and --photo was not specified."
    )


def _make_tile_coords(w: int, h: int, *, level: int = 0, shift_x: int = 0, shift_y: int = 0) -> list[tuple[int, int]]:
    lw = max(1, w >> level)
    lh = max(1, h >> level)
    max_tx = max(0, (lw - 1) // 512)
    max_ty = max(0, (lh - 1) // 512)
    x0 = min(max(0, 2 + shift_x), max_tx)
    y0 = min(max(0, 2 + shift_y), max_ty)
    x1 = min(max_tx + 1, x0 + 6)
    y1 = min(max_ty + 1, y0 + 4)
    coords = [(tx, ty) for ty in range(y0, y1) for tx in range(x0, x1)]
    return coords[:24] if coords else [(0, 0)]


def _run_tile_batch(
    coords: list[tuple[int, int]],
    *,
    src: Path,
    fp: Any,
    decoded: Any,
    analysis: Any,
    codec: _CapturingCodec,
    tile_cache: TileIntermediateCache,
    edits: EditParams,
    level: int,
    threads: int,
    render_backend: str,
    gpu_backend: Any = None,
    capture_center: bool = False,
) -> tuple[float, dict[str, float], np.ndarray | None, bytes | None, bool]:
    center_idx = len(coords) // 2
    center_rgb: np.ndarray | None = None
    center_bytes: bytes | None = None
    jpeg_decoded = False

    def _one(item: tuple[int, tuple[int, int]]) -> tuple[int, Any, np.ndarray | None]:
        idx, (tx, ty) = item
        codec.clear()
        out = render_tile(
            _make_tile_job(
                src, fp, edits, level, tx, ty, render_backend=render_backend, max_threads=1
            ),
            **_filter_kwargs(
                render_tile,
                {
                    "decoded": decoded,
                    "analysis": analysis,
                    "codec": codec,
                    "tile_cache": tile_cache,
                    "render_backend": gpu_backend,
                },
            ),
        )
        rgb = codec.take_last_rgb() if (capture_center and idx == center_idx) else None
        return idx, out, rgb

    items = list(enumerate(coords))
    t0 = time.perf_counter()
    if threads <= 1 or len(items) <= 1:
        results = [_one(it) for it in items]
    else:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            results = list(ex.map(_one, items))
    wall_ms = (time.perf_counter() - t0) * 1000.0

    stages: dict[str, float] = {}
    for idx, out, rgb in results:
        for k, v in out.stage_ms.items():
            stages[k] = stages.get(k, 0.0) + float(v)
        if capture_center and idx == center_idx:
            center_bytes = out.encoded_bytes
            if rgb is not None:
                center_rgb = rgb
                jpeg_decoded = False
            else:
                center_rgb = _decode_rgb_bytes(out.encoded_bytes)
                jpeg_decoded = True

    stages = {k: round(v / max(1, len(results)), 2) for k, v in sorted(stages.items())}
    return wall_ms, stages, center_rgb, center_bytes, jpeg_decoded


def _make_hsl_8band() -> dict[str, HslBandAdjust]:
    deltas = {
        "red": (6.0, 18.0, -4.0),
        "orange": (-4.0, 12.0, 8.0),
        "yellow": (8.0, -14.0, 6.0),
        "green": (-10.0, 22.0, -8.0),
        "aqua": (5.0, 16.0, 4.0),
        "blue": (-6.0, 20.0, -10.0),
        "purple": (12.0, 14.0, 5.0),
        "magenta": (-8.0, -10.0, 3.0),
    }
    out: dict[str, HslBandAdjust] = {}
    for band in HSL_BANDS:
        h, s, l = deltas.get(band, (0.0, 0.0, 0.0))
        out[band] = HslBandAdjust(hue=h, sat=s, lum=l)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="BromideLab Suite 1: Live render benchmark")
    ap.add_argument("--run-dir", required=True, help="Output run directory")
    ap.add_argument("--backend", required=True, choices=["cpu", "wgpu"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--photo", default="", help="Override anchor photo path")
    ap.add_argument("--compare-cpu-json", default="", help="Optional CPU live JSON path (metadata ref)")
    ap.add_argument("--save-prejpeg-dir", default="", help="Save center-tile pre-JPEG PNGs here")
    ap.add_argument("--compare-prejpeg-dir", default="", help="Compare center tiles against PNGs/JPGs here")
    ap.add_argument("--stress", action="store_true", help="Extra runs and longer scrub burst")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    src = _resolve_anchor_photo(args.photo)
    runs = max(1, int(args.runs))
    if args.stress:
        runs = max(runs, 5)
    scrub_steps_count = 20 if args.stress else 10

    save_dir = Path(args.save_prejpeg_dir).expanduser().resolve() if args.save_prejpeg_dir else None
    cmp_dir = Path(args.compare_prejpeg_dir).expanduser().resolve() if args.compare_prejpeg_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    fp = make_source_fp(src)
    codec = _CapturingCodec(PillowCodec())
    gpu_backend = None
    adapter_name = "cpu"
    backend_unavailable = False
    effective_backend = args.backend

    try:
        if args.backend == "wgpu":
            try:
                from bromidelab.adapters.wgpu_backend import WgpuRenderBackend

                gpu_backend = WgpuRenderBackend(max_vram_bytes=512_000_000)
                if gpu_backend.is_available():
                    adapter_name = gpu_backend.adapter_name
                    gpu_backend.warmup()
                else:
                    adapter_name = "unavailable"
                    backend_unavailable = True
                    effective_backend = "cpu"
                    gpu_backend = None
            except Exception as exc:
                print(f"[live] wgpu backend unavailable: {type(exc).__name__}: {exc}")
                adapter_name = "unavailable"
                backend_unavailable = True
                effective_backend = "cpu"
                gpu_backend = None

        compute_full = _make_compute_profile(
            max_threads=max(0, args.threads), render_backend=effective_backend
        )

        # Setup timings: decode_full (cold + warm), decode_half (LibRaw), analyze_full
        dec_kw = _filter_kwargs(
            decode_source,
            {"compute": compute_full, "half_size": False, "wgpu_backend": gpu_backend},
        )
        t0 = time.perf_counter()
        decoded_full = decode_source(src, **dec_kw)
        decode_full_cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        _decoded_warm = decode_source(src, **dec_kw)
        decode_full_warm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        del _decoded_warm

        t0 = time.perf_counter()
        decoded_half = decode_image(
            src,
            **_filter_kwargs(decode_image, {"half_size": True, "fast_demosaic": True}),
        )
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
        coords = _make_tile_coords(w, h, level=0)
        coords_pan = _make_tile_coords(w, h, level=0, shift_x=1, shift_y=0)

        scenarios: dict[str, dict[str, Any]] = {}
        parity: dict[str, dict[str, Any]] = {}

        def _record_parity(
            name: str,
            rgb: np.ndarray | None,
            encoded_bytes: bytes | None,
            jpeg_decoded: bool,
        ) -> None:
            if rgb is None and encoded_bytes is not None:
                rgb = _decode_rgb_bytes(encoded_bytes)
                jpeg_decoded = True
            if rgb is None:
                return
            if save_dir is not None:
                if not jpeg_decoded:
                    _save_png_rgb(save_dir / f"{name}.png", rgb)
                elif encoded_bytes is not None:
                    (save_dir / f"{name}.jpg").write_bytes(encoded_bytes)
            if cmp_dir is not None:
                ref_png = cmp_dir / f"{name}.png"
                ref_jpg = cmp_dir / f"{name}.jpg"
                if ref_png.is_file():
                    ref_rgb = _load_png_rgb(ref_png)
                    pm = _parity_metrics(ref_rgb, rgb)
                    pm["jpeg_decoded"] = bool(jpeg_decoded)
                    parity[name] = pm
                elif ref_jpg.is_file():
                    ref_rgb = _decode_rgb_bytes(ref_jpg.read_bytes())
                    pm = _parity_metrics(ref_rgb, rgb)
                    pm["jpeg_decoded"] = True
                    parity[name] = pm

        def _record_scenario(
            name: str,
            times_ms: list[float],
            stage_samples: list[dict[str, float]],
            notes: str = "",
        ) -> None:
            scenarios[name] = {
                "p50_ms": _pct(times_ms, 50.0),
                "p95_ms": _pct(times_ms, 95.0),
                "max_ms": round(max(times_ms) if times_ms else 0.0, 2),
                "stage_ms": _avg_stages(stage_samples),
                "notes": notes,
            }
            print(
                f"  {name:32s}: p50={scenarios[name]['p50_ms']:7.1f} ms  "
                f"p95={scenarios[name]['p95_ms']:7.1f} ms  max={scenarios[name]['max_ms']:7.1f} ms"
            )

        print(
            f"=== Suite 1 Live: backend={args.backend} ({adapter_name}) "
            f"threads={args.threads} runs={runs} photo={src.name} ({w}x{h}) tiles={len(coords)} ==="
        )
        print(
            f"  setup: decode_cold={decode_full_cold_ms}ms decode_warm={decode_full_warm_ms}ms "
            f"decode_half={decode_half_ms}ms analyze={analyze_full_ms}ms"
        )

        # Shared cache for realistic interactive session (cold NR explicitly resets a fresh cache).
        tile_cache = TileIntermediateCache()

        def _bench_tile_scenario(
            name: str,
            edits: EditParams,
            *,
            tile_coords: list[tuple[int, int]] = coords,
            cache: TileIntermediateCache | None = None,
            fresh_cache_each_run: bool = False,
            notes: str = "",
        ) -> None:
            times: list[float] = []
            stages: list[dict[str, float]] = []
            last_rgb: np.ndarray | None = None
            last_bytes: bytes | None = None
            last_jdec = False
            for r in range(runs):
                if fresh_cache_each_run:
                    use_cache = TileIntermediateCache()
                    if gpu_backend is not None and hasattr(gpu_backend, "invalidate_photo"):
                        gpu_backend.invalidate_photo("p_bench")
                else:
                    use_cache = cache or tile_cache
                ms, st, rgb, jb, jdec = _run_tile_batch(
                    tile_coords,
                    src=src,
                    fp=fp,
                    decoded=decoded_full,
                    analysis=analysis_full,
                    codec=codec,
                    tile_cache=use_cache,
                    edits=edits,
                    level=0,
                    threads=args.threads,
                    render_backend=effective_backend,
                    gpu_backend=gpu_backend,
                    capture_center=(r == runs - 1),
                )
                times.append(ms)
                stages.append(st)
                if r == runs - 1:
                    last_rgb, last_bytes, last_jdec = rgb, jb, jdec
            _record_scenario(name, times, stages, notes=notes)
            _record_parity(name, last_rgb, last_bytes, last_jdec)

        # ---- 1. Film stocks (9 scenarios) ----
        film_scenarios = [
            ("film_neutral_24t", _stock_edits("neutral"), "neutral stock"),
            ("film_portra_160_24t", _stock_edits("kodak_portra_160"), "kodak_portra_160"),
            ("film_gold_200_24t", _stock_edits("kodak_gold_200"), "kodak_gold_200"),
            ("film_velvia_50_24t", _stock_edits("fujifilm_velvia_50"), "fujifilm_velvia_50"),
            ("film_cinestill_800t_24t", _stock_edits("cinestill_800t"), "cinestill_800t"),
            ("film_lomochrome_purple_24t", _stock_edits("lomochrome_purple"), "lomochrome_purple channel mix"),
            ("film_hp5_plus_400_24t", _stock_edits("ilford_hp5_plus_400"), "ilford_hp5_plus_400 B&W"),
            ("film_strength_06_24t", _stock_edits("kodak_portra_400", stock_strength=0.6), "stock_strength=0.6"),
            ("film_modern_portra_24t", _stock_edits("kodak_portra_400", **_film_base_override()), "film_mode=film_base"),
        ]
        for name, edits, note in film_scenarios:
            _bench_tile_scenario(name, edits, notes=note)

        # ---- 2. NR + Clarity (7 scenarios) ----
        ed_nr_92 = _stock_edits("kodak_portra_160", chroma_nr=92.0, luma_nr=42.0)
        _bench_tile_scenario("nr_cold_92_42_24t", ed_nr_92, fresh_cache_each_run=True, notes="cold OIDN + wavelets")
        # Reset VRAM checkpoints after cold run so the shared cache prime populates CPU oidn_pad too.
        if gpu_backend is not None and hasattr(gpu_backend, "invalidate_photo"):
            gpu_backend.invalidate_photo("p_bench")
        _run_tile_batch(
            coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full,
            codec=codec, tile_cache=tile_cache, edits=ed_nr_92, level=0,
            threads=args.threads, render_backend=effective_backend, gpu_backend=gpu_backend,
        )
        _bench_tile_scenario(
            "nr_cached_stock_swap_24t",
            _stock_edits("kodak_gold_200", chroma_nr=92.0, luma_nr=42.0),
            notes="stock swap reusing OIDN/DN cache",
        )
        _bench_tile_scenario(
            "nr_slider_tweak_60_20_24t",
            _stock_edits("kodak_gold_200", chroma_nr=60.0, luma_nr=20.0),
            notes="NR slider tweak reusing OIDN cache",
        )
        _bench_tile_scenario("clarity_pos_28_24t", _stock_edits("kodak_portra_400", clarity=28.0), notes="clarity=+28")
        _bench_tile_scenario("clarity_neg_25_24t", _stock_edits("kodak_portra_400", clarity=-25.0), notes="clarity=-25")
        _bench_tile_scenario("clarity_max_60_24t", _stock_edits("kodak_portra_400", clarity=60.0), notes="clarity=+60")
        _bench_tile_scenario(
            "combo_modern_clarity_nr_24t",
            _stock_edits("kodak_portra_400", **_film_base_override(), clarity=28.0, chroma_nr=60.0, luma_nr=20.0),
            notes="film_mode=film_base + clarity=28 + NR 60/20",
        )

        # ---- 3. All sliders (8 scenarios) ----
        slider_scenarios = [
            ("slider_exposure_ev_24t", _stock_edits("kodak_portra_160", exposure_ev=0.75), "exposure_ev=+0.75"),
            ("slider_wb_temp_tint_24t", _stock_edits("kodak_portra_160", wb_temp_k=650.0, wb_tint=12.0), "wb_temp_k=+650 tint=+12"),
            (
                "slider_tone_recovery_dehaze_24t",
                _stock_edits("kodak_portra_160", highlights=-45.0, shadows=45.0, whites=20.0, blacks=-15.0, dehaze=30.0),
                "highlights/shadows/whites/blacks/dehaze",
            ),
            (
                "slider_contrast_curve_24t",
                _stock_edits(
                    "kodak_portra_160",
                    contrast=35.0,
                    vibrance=25.0,
                    saturation=15.0,
                    curve_points=[(0.0, 0.02), (0.25, 0.20), (0.50, 0.52), (0.75, 0.80), (1.0, 0.98)],
                ),
                "5-pt curve_points + contrast/vib/sat",
            ),
            ("slider_hsl_8band_24t", _stock_edits("kodak_portra_160", hsl=_make_hsl_8band()), "8-band HSL mixer"),
            (
                "slider_color_grade_3way_24t",
                _stock_edits(
                    "kodak_portra_160",
                    grade_shadows_hue=215.0,
                    grade_shadows_sat=35.0,
                    grade_midtones_hue=45.0,
                    grade_midtones_sat=20.0,
                    grade_highlights_hue=35.0,
                    grade_highlights_sat=30.0,
                    grade_balance=-15.0,
                ),
                "3-way color grading",
            ),
            ("slider_sharpen_65_24t", _stock_edits("kodak_portra_160", sharpening=65.0), "sharpening=65"),
            ("slider_bloom_halation_24t", _stock_edits("kodak_portra_160", bloom=35.0, halation=50.0), "bloom=35 halation=50"),
        ]
        for name, edits, note in slider_scenarios:
            _bench_tile_scenario(name, edits, notes=note)

        # ---- 4. Zoom / Pan / Preview / Crop (8 scenarios) ----
        # mipmap_l3_to_l0_sweep
        ed_sweep = _stock_edits("kodak_portra_160")
        sweep_times: list[float] = []
        sweep_stages: list[dict[str, float]] = []
        for _ in range(runs):
            t_sw = 0.0
            sw_st: list[dict[str, float]] = []
            for lvl in (3, 2, 1, 0):
                lvl_coords = _make_tile_coords(w, h, level=lvl)[:6]
                ms, st, _, _, _ = _run_tile_batch(
                    lvl_coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full,
                    codec=codec, tile_cache=tile_cache, edits=ed_sweep, level=lvl,
                    threads=args.threads, render_backend=effective_backend, gpu_backend=gpu_backend,
                )
                t_sw += ms
                sw_st.append(st)
            sweep_times.append(t_sw)
            sweep_stages.append(_avg_stages(sw_st))
        _record_scenario("mipmap_l3_to_l0_sweep", sweep_times, sweep_stages, notes="levels 3->2->1->0 (up to 6 tiles each)")

        # pan_hit_1tile_24t (shift viewport by 1 tile after warm)
        _run_tile_batch(
            coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full,
            codec=codec, tile_cache=tile_cache, edits=ed_sweep, level=0,
            threads=args.threads, render_backend=effective_backend, gpu_backend=gpu_backend,
        )
        _bench_tile_scenario("pan_hit_1tile_24t", ed_sweep, tile_coords=coords_pan, notes="shift viewport +1 tile after warm")

        # Frame preview & crop scenarios
        frame_scenarios = [
            ("preview_fit_1280", decoded_half, analysis_half, _stock_edits("kodak_portra_160"), 1280, True, "fit preview 1280"),
            ("preview_fit_1920", decoded_half, analysis_half, _stock_edits("kodak_portra_160"), 1920, True, "fit preview 1920"),
            ("preview_fit_vignette_1280", decoded_half, analysis_half, _stock_edits("kodak_portra_160", vignette=-45.0, vignette_midpoint=45.0), 1280, True, "fit preview with vignette"),
            ("crop_fullres_roi_1280", decoded_full, analysis_full, _stock_edits("kodak_portra_160", crop_x=0.25, crop_y=0.25, crop_w=0.4, crop_h=0.4), 1280, True, "cropped ROI from full-res"),
            ("crop_uncropped_1280", decoded_half, analysis_half, _stock_edits("kodak_portra_160", crop_x=0.25, crop_y=0.25, crop_w=0.4, crop_h=0.4), 1280, False, "uncropped context preview"),
            ("crop_rotate_3p5_flip_1280", decoded_full, analysis_full, _stock_edits("kodak_portra_160", rotate_deg=3.5, flip_h=True, crop_x=0.1, crop_y=0.1, crop_w=0.8, crop_h=0.8), 1280, True, "rotate_deg=3.5 flip_h=True"),
        ]
        for name, dec_src, ana_src, edits, qedge, apply_crop, note in frame_scenarios:
            times_f: list[float] = []
            stages_f: list[dict[str, float]] = []
            last_rgb_f: np.ndarray | None = None
            last_bytes_f: bytes | None = None
            last_jdec_f = False
            for r in range(runs):
                codec.clear()
                job = _make_frame_job(src, fp, edits, "preview", qedge, apply_crop=apply_crop, render_backend=effective_backend)
                t0 = time.perf_counter()
                out = render_job(
                    job,
                    **_filter_kwargs(
                        render_job,
                        {
                            "decoded": dec_src,
                            "analysis": ana_src,
                            "codec": codec,
                            "wgpu_backend": gpu_backend,
                            "compute": compute_full,
                        },
                    ),
                )
                times_f.append((time.perf_counter() - t0) * 1000.0)
                stages_f.append(out.stage_ms)
                if r == runs - 1:
                    last_bytes_f = out.encoded_bytes
                    last_rgb_f = codec.take_last_rgb()
                    last_jdec_f = last_rgb_f is None
            _record_scenario(name, times_f, stages_f, notes=note)
            _record_parity(name, last_rgb_f, last_bytes_f, last_jdec_f)

        # ---- 5. Scrub burst (10-step EV/contrast sweep, or 20 in --stress) ----
        scrub_times: list[float] = []
        for i in range(scrub_steps_count):
            t_ev = -1.0 + (2.0 * i / max(1, scrub_steps_count - 1))
            t_ct = -25.0 + (50.0 * i / max(1, scrub_steps_count - 1))
            ed_scrub = _stock_edits("kodak_portra_160", exposure_ev=round(t_ev, 3), contrast=round(t_ct, 1))
            ms, _, _, _, _ = _run_tile_batch(
                coords, src=src, fp=fp, decoded=decoded_full, analysis=analysis_full,
                codec=codec, tile_cache=tile_cache, edits=ed_scrub, level=0,
                threads=args.threads, render_backend=effective_backend, gpu_backend=gpu_backend,
            )
            scrub_times.append(round(ms, 2))
        total_scrub_s = sum(scrub_times) / 1000.0
        scrub_fps = round(len(scrub_times) / max(1e-6, total_scrub_s), 2)
        scrub_p95 = _pct(scrub_times, 95.0)
        print(f"  {'scrub_burst':32s}: fps={scrub_fps:.2f}  p95={scrub_p95:.1f} ms ({len(scrub_times)} steps)")

        payload: dict[str, Any] = {
            "backend": args.backend,
            "adapter": adapter_name,
            "unavailable": backend_unavailable,
            "threads": args.threads,
            "runs": runs,
            "photo": src.name,
            "dims": [w, h],
            "tile_count": len(coords),
            "setup_ms": {
                "decode_full_cold": decode_full_cold_ms,
                "decode_full_warm": decode_full_warm_ms,
                "decode_half": decode_half_ms,
                "analyze_full": analyze_full_ms,
            },
            "scenarios": scenarios,
            "scrub_burst": {
                "fps": scrub_fps,
                "p95_ms": scrub_p95,
                "steps_ms": scrub_times,
            },
            "parity_vs_cpu": parity,
            "peak_rss_mb": common.rss_mb(),
        }
        if args.compare_cpu_json:
            payload["compare_cpu_json"] = str(args.compare_cpu_json)

        out_path = run_dir / f"live_{args.backend}.json"
        common.write_json_atomic(out_path, payload)
        print(f"Wrote {out_path}")
        if parity:
            min_psnr = min(v["psnr_db"] for v in parity.values())
            max_diff = max(v["max_diff"] for v in parity.values())
            print(f"Parity vs CPU: count={len(parity)} min_PSNR={min_psnr:.2f} dB max_diff={max_diff}/255")
        return 0
    finally:
        if gpu_backend is not None:
            gpu_backend.release_device()


if __name__ == "__main__":
    raise SystemExit(main())
