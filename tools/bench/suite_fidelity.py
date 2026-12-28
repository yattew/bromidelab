#!/usr/bin/env python3
"""Fidelity & visual QA benchmark suite for BromideLab.

Modes:
  - Synthetic targets: ground-truth defect, ramp banding, 1-px chroma bars, tile seams.
  - Mode A (gpu_vs_cpu): neutral + heavy preset rendered on CPU vs WGPU.
  - Mode B (rcd_vs_libraw): Bayer RAW/DNG GPU RCD demosaic vs LibRaw CPU demosaic.
  - Mode C (format_roundtrip): lossless PNG vs JPEG q=96/100 4:4:4 and WebP q=92.

Strictly OSI open-source dependencies (stdlib, numpy, Pillow, optional scipy).
"""

from __future__ import annotations

import argparse
import inspect
import io
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np
from PIL import Image

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.append(str(REPO_ROOT / "src"))

from artifact_detectors import run_all_detectors
from common import (
    CORPUS_DIR,
    EXIT_FAIL,
    EXIT_PASS,
    EXIT_WARN,
    CorpusEntry,
    load_corpus_manifest,
    rss_mb,
    write_json_atomic,
)
from fidelity_metrics import (
    compute_pair_fidelity,
    compute_sanity,
    detect_optional_metrics,
    encode_patch_png_b64,
    extract_worst_patch_boxes,
)
from synthetic_targets import generate_all_targets

# Practical JND thresholds for baseline regression gating
JND_DELTA_PSNR_DB = -0.25
JND_DELTA_DE00 = 0.30
ALPHA_SIG = 0.05
BOOTSTRAP_RESAMPLES = 5000

MODE_A_PRESETS: list[tuple[str, dict[str, Any]]] = [
    ("neutral", {"stock_id": "neutral", "sharpening": 25.0, "exposure_ev": 0.0}),
    (
        "fine_portrait_heavy",
        {
            "stock_id": "fine_portrait",
            "film_mode": "film_base",
            "clarity": 28.0,
            "sharpening": 25.0,
            "exposure_ev": 0.0,
        },
    ),
]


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


def _has_gpu_demosaic() -> bool:
    try:
        import bromidelab.adapters.gpu_demosaic  # noqa: F401

        return True
    except ImportError:
        return False


def _linear_to_srgb_u8(arr: np.ndarray) -> np.ndarray:
    """Clip linear RGB array to [0, 1] and apply sRGB OETF -> uint8."""
    x = np.clip(np.asarray(arr, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.power(np.maximum(x, 0.0031308), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _decode_image_bytes_srgb_u8(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _encode_pil(rgb_u8: np.ndarray, fmt: str, **kwargs: Any) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _linear_psnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 0.0 or not math.isfinite(mse):
        return 120.0 if mse == 0.0 else 0.0
    return float(min(120.0, 10.0 * math.log10(1.0 / mse)))


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def _get_nested(d: dict[str, Any], *keys: str) -> float | None:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return _safe_float(cur)


def _metric_psnr(pair: dict[str, Any]) -> float | None:
    for path in (
        ("tier1_srgb", "psnr_rgb_db"),
        ("tier1_linear", "psnr_rgb_db"),
        ("psnr_db",),
        ("psnr",),
        ("tier2", "psnr_db"),
        ("tier2", "psnr"),
        ("visual", "psnr_db"),
    ):
        v = _get_nested(pair, *path)
        if v is not None:
            return v
    return None


def _metric_de00(pair: dict[str, Any]) -> float | None:
    for path in (
        ("tier2_color", "de00", "p95"),
        ("tier2_color", "de00", "mean"),
        ("de00_p95",),
        ("delta_e00_p95",),
        ("de00_mean",),
        ("delta_e00_mean",),
        ("de00", "p95"),
        ("de00", "mean"),
        ("tier4", "de00_p95"),
    ):
        v = _get_nested(pair, *path)
        if v is not None:
            return v
    return None


def _metric_oklab(pair: dict[str, Any]) -> float | None:
    for path in (
        ("tier2_color", "oklab_de", "p95"),
        ("tier2_color", "oklab_de", "mean"),
        ("oklab_de_p95",),
        ("oklab_p95",),
        ("oklab_de_mean",),
        ("oklab", "p95"),
        ("oklab", "mean"),
    ):
        v = _get_nested(pair, *path)
        if v is not None:
            return v
    return None


def _metric_detector_val(det: dict[str, Any], *paths: tuple[str, ...]) -> float | None:
    for p in paths:
        v = _get_nested(det, *p)
        if v is not None:
            return v
    return None


def _summarize_psnr(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"count": 0, "min": None, "p5": None, "median": None, "mean": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p5": round(float(np.percentile(arr, 5)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def _summarize_error(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"count": 0, "median": None, "p95": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "median": round(float(np.median(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _geomean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and math.isfinite(v) and v > 0.0]
    if not pos:
        return None
    return round(float(math.exp(sum(math.log(v) for v in pos) / len(pos))), 5)


def _aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    psnrs: list[float] = []
    de00s: list[float] = []
    oklabs: list[float] = []
    fringes: list[float] = []
    seams: list[float] = []
    seam_ratios: list[float] = []

    for r in records:
        if r.get("status") != "ok":
            continue
        p = _metric_psnr(r.get("metrics") or {})
        if p is not None:
            psnrs.append(p)
        d = _metric_de00(r.get("metrics") or {})
        if d is not None:
            de00s.append(d)
        ok = _metric_oklab(r.get("metrics") or {})
        if ok is not None:
            oklabs.append(ok)
        det = r.get("detectors_test") or r.get("detectors") or {}
        fr = _metric_detector_val(
            det,
            ("purple_fringing", "purple_fringe_score"),
            ("purple_fringe", "score"),
            ("purple_fringe", "ratio"),
            ("purple_fringe_ratio",),
        )
        if fr is not None:
            fringes.append(fr)
        sr = _metric_detector_val(
            det,
            ("tile_seams", "seam_ratio"),
            ("tile_seam", "seam_ratio"),
            ("tile_seam", "ratio"),
            ("tile_seam_ratio",),
        )
        if sr is not None:
            seams.append(sr)
            if sr > 0.0:
                seam_ratios.append(sr)

    return {
        "n_ok": sum(1 for r in records if r.get("status") == "ok"),
        "n_total": len(records),
        "psnr_db": _summarize_psnr(psnrs),
        "de00": _summarize_error(de00s),
        "oklab_de": _summarize_error(oklabs),
        "purple_fringe": _summarize_error(fringes),
        "tile_seam_ratio": _summarize_error(seams),
        "tile_seam_geomean": _geomean(seam_ratios),
    }


def _aggregate_by_stratum(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        stratum = str(r.get("stratum") or "unknown")
        buckets.setdefault(stratum, []).append(r)
    return {k: _aggregate_records(v) for k, v in sorted(buckets.items())}


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 20261225,
) -> tuple[float, float, float]:
    mean_diff = float(np.mean(diffs))
    if diffs.size <= 1:
        return mean_diff, mean_diff, mean_diff
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_diff, float(lo), float(hi)


def _paired_wilcoxon(diffs: np.ndarray) -> dict[str, Any]:
    nonzero = diffs[np.abs(diffs) > 0.0]
    if nonzero.size < 6:
        return {
            "method": "wilcoxon_skipped_lt6",
            "n_nonzero": int(nonzero.size),
            "statistic": None,
            "p_value": None,
        }
    try:
        from scipy.stats import wilcoxon

        stat, p_val = wilcoxon(nonzero, zero_method="wilcox")
        return {
            "method": "scipy.stats.wilcoxon",
            "n_nonzero": int(nonzero.size),
            "statistic": round(float(stat), 5),
            "p_value": round(float(p_val), 6),
        }
    except Exception as exc:
        return {
            "method": f"wilcoxon_unavailable ({type(exc).__name__})",
            "n_nonzero": int(nonzero.size),
            "statistic": None,
            "p_value": None,
        }


def _compare_against_baseline(
    current_mode_a: list[dict[str, Any]],
    baseline_payload: dict[str, Any],
) -> dict[str, Any]:
    base_records = baseline_payload.get("mode_a_gpu_vs_cpu", [])
    base_map: dict[tuple[str, str], dict[str, Any]] = {}
    for r in base_records:
        if r.get("status") == "ok":
            base_map[(str(r.get("id")), str(r.get("preset")))] = r

    psnr_diffs: list[float] = []
    de00_diffs: list[float] = []
    matched_keys: list[str] = []

    for r in current_mode_a:
        if r.get("status") != "ok":
            continue
        key = (str(r.get("id")), str(r.get("preset")))
        b = base_map.get(key)
        if not b:
            continue
        cp = _metric_psnr(r.get("metrics") or {})
        bp = _metric_psnr(b.get("metrics") or {})
        if cp is not None and bp is not None:
            psnr_diffs.append(cp - bp)
        cd = _metric_de00(r.get("metrics") or {})
        bd = _metric_de00(b.get("metrics") or {})
        if cd is not None and bd is not None:
            de00_diffs.append(cd - bd)
        matched_keys.append(f"{key[0]}:{key[1]}")

    result: dict[str, Any] = {
        "n_paired": len(matched_keys),
        "jnd_thresholds": {
            "delta_psnr_db_lt": JND_DELTA_PSNR_DB,
            "delta_de00_gt": JND_DELTA_DE00,
            "alpha": ALPHA_SIG,
        },
        "psnr": None,
        "de00": None,
        "regression_fail": False,
        "reasons": [],
    }

    if psnr_diffs:
        arr = np.asarray(psnr_diffs, dtype=np.float64)
        mean_d, lo, hi = _paired_bootstrap_ci(arr)
        w = _paired_wilcoxon(arr)
        p_val = w["p_value"]
        regressed = (p_val is not None and p_val < ALPHA_SIG and mean_d < JND_DELTA_PSNR_DB)
        result["psnr"] = {
            "mean_delta_db": round(mean_d, 4),
            "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
            "wilcoxon": w,
            "regressed": regressed,
        }
        if regressed:
            result["regression_fail"] = True
            result["reasons"].append(
                f"PSNR regression: mean={mean_d:.3f} dB < {JND_DELTA_PSNR_DB} dB (p={p_val:.4f})"
            )

    if de00_diffs:
        arr = np.asarray(de00_diffs, dtype=np.float64)
        mean_d, lo, hi = _paired_bootstrap_ci(arr)
        w = _paired_wilcoxon(arr)
        p_val = w["p_value"]
        regressed = (p_val is not None and p_val < ALPHA_SIG and mean_d > JND_DELTA_DE00)
        result["de00"] = {
            "mean_delta": round(mean_d, 4),
            "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
            "wilcoxon": w,
            "regressed": regressed,
        }
        if regressed:
            result["regression_fail"] = True
            result["reasons"].append(
                f"ΔE00 regression: mean={mean_d:+.3f} > +{JND_DELTA_DE00} (p={p_val:.4f})"
            )

    return result


def _run_synthetic_targets(size: int) -> dict[str, Any]:
    targets = generate_all_targets(size=size)
    results: dict[str, Any] = {}
    for name, bundle in targets.items():
        gt = bundle.get("ground_truth")
        if gt is None:
            gt = bundle.get("clean_rgb")
        if gt is None:
            gt = bundle["rgb"]
        gt_u8 = _linear_to_srgb_u8(gt) if gt.dtype != np.uint8 else gt
        gt_f32 = gt.astype(np.float32) if gt.dtype != np.uint8 else gt.astype(np.float32) / 255.0

        item: dict[str, Any] = {
            "shape": list(gt.shape),
            "sanity": compute_sanity(gt_u8, tile_size=512),
            "detectors": run_all_detectors(gt_u8, rgb_f32=gt_f32, ref_f32=gt_f32, tile_size=512),
        }

        noisy = bundle.get("noisy")
        if noisy is None and "clean_rgb" in bundle and "rgb" in bundle:
            noisy = bundle["rgb"]
        if noisy is not None:
            n_u8 = _linear_to_srgb_u8(noisy) if noisy.dtype != np.uint8 else noisy
            n_f32 = noisy.astype(np.float32) if noisy.dtype != np.uint8 else noisy.astype(np.float32) / 255.0
            item["noisy_pair"] = compute_pair_fidelity(gt_u8, n_u8, mode="synthetic_noisy")
            item["noisy_detectors"] = run_all_detectors(n_u8, rgb_f32=n_f32, ref_f32=gt_f32, tile_size=512)

        if "defect_coords" in bundle:
            item["defect_count"] = len(bundle["defect_coords"])

        if "bayer" in bundle:
            item["has_bayer"] = True

        # Check 1-px chroma bars / ramp targets through JPEG q=96 4:4:4 roundtrip
        lname = name.lower()
        if any(k in lname for k in ("chroma", "bar", "ramp", "banding", "gradient")):
            jpg_bytes = _encode_pil(gt_u8, "JPEG", quality=96, subsampling=0)
            jpg_u8 = _decode_image_bytes_srgb_u8(jpg_bytes)
            item["jpeg_q96_444_roundtrip"] = compute_pair_fidelity(
                gt_u8, jpg_u8, mode="synthetic_jpeg_roundtrip"
            )
            item["jpeg_q96_444_detectors"] = run_all_detectors(jpg_u8, tile_size=512)

        results[name] = item

    return {"size": size, "count": len(results), "targets": results}


def _make_job_spec(
    *,
    entry: CorpusEntry,
    source_path: Path,
    preset_name: str,
    edit_kwargs: dict[str, Any],
    compute: Any,
    job_id: str,
) -> Any:
    from bromidelab.contracts import EditParams, JobSpec, SourceFingerprint

    st = source_path.stat()
    mode_kwargs = dict(edit_kwargs)
    if "film_mode" in mode_kwargs and "film_mode" not in getattr(EditParams, "model_fields", {}):
        mode_kwargs["modern_film"] = mode_kwargs.pop("film_mode") == "film_base"
    edits = EditParams(**_filter_model_fields(EditParams, mode_kwargs))
    rb = getattr(compute, "render_backend", "cpu")
    return JobSpec(
        **_filter_model_fields(
            JobSpec,
            {
                "job_id": job_id,
                "kind": "export",
                "lane": "export",
                "project_id": "bench",
                "photo_id": entry.id,
                "photo_name": entry.filename,
                "source_path": str(source_path),
                "source_fp": SourceFingerprint(
                    size_bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns)
                ),
                "cache_key": f"bench_{entry.id}_{preset_name}_{rb}",
                "artifact_path": "",
                "worker_epoch": 1,
                "session_epoch": 1,
                "photo_rev": 1,
                "edits": edits,
                "fmt": "png",
                "fmt_quality": 100,
                "apply_crop": False,
                "compute": compute,
            },
        )
    )


def _patch_sort_key(patch: dict[str, Any]) -> float:
    for k in ("score", "mse", "rmse", "max_abs", "diff_mean", "mae"):
        v = _safe_float(patch.get(k))
        if v is not None:
            return v
    return 0.0


def _collect_worst_patches(
    candidate_pool: list[dict[str, Any]],
    *,
    mode: str,
    entry: CorpusEntry,
    preset: str,
    ref_u8: np.ndarray,
    test_u8: np.ndarray,
    per_pair: int = 2,
) -> None:
    try:
        boxes = extract_worst_patch_boxes(ref_u8, test_u8, patch_size=128, top_k=per_pair)
    except Exception:
        return
    for box_info in boxes or []:
        if isinstance(box_info, dict):
            box = box_info.get("box") or box_info.get("bbox")
            if box is None and all(k in box_info for k in ("x0", "y0", "x1", "y1")):
                box = (int(box_info["x0"]), int(box_info["y0"]), int(box_info["x1"]), int(box_info["y1"]))
            score = _patch_sort_key(box_info)
            if score == 0.0 and isinstance(box_info.get("mae_u8"), (int, float)):
                score = float(box_info["mae_u8"])
            meta = {k: v for k, v in box_info.items() if k not in ("box", "bbox", "x0", "y0", "x1", "y1")}
        elif isinstance(box_info, (tuple, list)) and len(box_info) >= 4:
            box = tuple(int(v) for v in box_info[:4])
            score = float(box_info[4]) if len(box_info) >= 5 and isinstance(box_info[4], (int, float)) else 0.0
            meta = {}
        else:
            continue
        if box is None:
            continue
        try:
            a_b64 = encode_patch_png_b64(ref_u8, box, max_size=256)
            b_b64 = encode_patch_png_b64(test_u8, box, max_size=256)
        except Exception:
            continue
        candidate_pool.append(
            {
                "mode": mode,
                "id": entry.id,
                "model": entry.model,
                "stratum": entry.stratum,
                "preset": preset,
                "box": [int(v) for v in box],
                "score": round(score, 6),
                "meta": meta,
                "a_b64": a_b64,
                "b_b64": b_b64,
            }
        )


def _run_mode_a(
    entries: list[CorpusEntry],
    corpus_dir: Path,
    wgpu_backend: Any | None,
    patch_pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    from bromidelab.contracts import ComputeProfile
    from bromidelab.pipeline.runner import analyze_full_frame, decode_source, render_job

    cpu_compute = ComputeProfile(
        **_filter_model_fields(ComputeProfile, {"device": "cpu", "render_backend": "cpu"})
    )
    gpu_compute = ComputeProfile(
        **_filter_model_fields(ComputeProfile, {"device": "auto", "render_backend": "wgpu"})
    )
    records: list[dict[str, Any]] = []

    for entry in entries:
        src_path = entry.local_path(corpus_dir)
        if not src_path.is_file():
            continue
        try:
            t0 = time.perf_counter()
            decoded = decode_source(
                src_path,
                **_filter_kwargs(
                    decode_source, {"compute": cpu_compute, "half_size": False}
                ),
            )
            analysis = analyze_full_frame(
                decoded.linear_rec2020,
                exif_summary=decoded.exif_summary,
                orig_w=decoded.native_width or decoded.width,
                orig_h=decoded.native_height or decoded.height,
            )
            decode_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            records.append(
                {
                    "id": entry.id,
                    "stratum": entry.stratum,
                    "preset": "decode",
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        for preset_name, edit_kwargs in MODE_A_PRESETS:
            rec: dict[str, Any] = {
                "id": entry.id,
                "model": entry.model,
                "format": entry.format,
                "mp": entry.mp,
                "stratum": entry.stratum,
                "preset": preset_name,
                "expect_gpu_demosaic": entry.expect_gpu_demosaic,
                "decode_ms": round(decode_ms, 1),
            }
            if wgpu_backend is None:
                rec["status"] = "skipped"
                rec["reason"] = "wgpu_backend_unavailable"
                records.append(rec)
                continue
            try:
                job_cpu = _make_job_spec(
                    entry=entry,
                    source_path=src_path,
                    preset_name=preset_name,
                    edit_kwargs=edit_kwargs,
                    compute=cpu_compute,
                    job_id=f"fid_cpu_{entry.id}_{preset_name}",
                )
                job_gpu = _make_job_spec(
                    entry=entry,
                    source_path=src_path,
                    preset_name=preset_name,
                    edit_kwargs=edit_kwargs,
                    compute=gpu_compute,
                    job_id=f"fid_gpu_{entry.id}_{preset_name}",
                )
                t_cpu = time.perf_counter()
                out_cpu = render_job(
                    job_cpu,
                    **_filter_kwargs(
                        render_job,
                        {"decoded": decoded, "analysis": analysis, "compute": cpu_compute},
                    ),
                )
                cpu_ms = (time.perf_counter() - t_cpu) * 1000.0

                t_gpu = time.perf_counter()
                out_gpu = render_job(
                    job_gpu,
                    **_filter_kwargs(
                        render_job,
                        {
                            "decoded": decoded,
                            "analysis": analysis,
                            "wgpu_backend": wgpu_backend,
                            "compute": gpu_compute,
                        },
                    ),
                )
                gpu_ms = (time.perf_counter() - t_gpu) * 1000.0

                cpu_u8 = _decode_image_bytes_srgb_u8(out_cpu.encoded_bytes)
                gpu_u8 = _decode_image_bytes_srgb_u8(out_gpu.encoded_bytes)

                pair = compute_pair_fidelity(cpu_u8, gpu_u8, mode="gpu_vs_cpu")
                det_cpu = run_all_detectors(cpu_u8, tile_size=512)
                det_gpu = run_all_detectors(gpu_u8, tile_size=512)

                rec.update(
                    {
                        "status": "ok",
                        "dims": [int(cpu_u8.shape[1]), int(cpu_u8.shape[0])],
                        "cpu_ms": round(cpu_ms, 1),
                        "gpu_ms": round(gpu_ms, 1),
                        "fallback_parity_check": (not entry.expect_gpu_demosaic),
                        "metrics": pair,
                        "detectors_ref": det_cpu,
                        "detectors_test": det_gpu,
                    }
                )
                _collect_worst_patches(
                    patch_pool,
                    mode="gpu_vs_cpu",
                    entry=entry,
                    preset=preset_name,
                    ref_u8=cpu_u8,
                    test_u8=gpu_u8,
                )
            except Exception as exc:
                rec["status"] = "error"
                rec["error"] = f"{type(exc).__name__}: {exc}"
                rec["traceback"] = traceback.format_exc(limit=4)
            records.append(rec)

    return records


def _run_mode_b(
    entries: list[CorpusEntry],
    corpus_dir: Path,
    wgpu_backend: Any | None,
    patch_pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    from bromidelab.adapters.decoder import decode_image

    records: list[dict[str, Any]] = []
    for entry in entries:
        if not entry.expect_gpu_demosaic:
            continue
        src_path = entry.local_path(corpus_dir)
        if not src_path.is_file():
            continue
        rec: dict[str, Any] = {
            "id": entry.id,
            "model": entry.model,
            "format": entry.format,
            "mp": entry.mp,
            "stratum": entry.stratum,
            "preset": "rcd_vs_libraw",
        }
        if wgpu_backend is None:
            rec["status"] = "skipped"
            rec["reason"] = "wgpu_backend_unavailable"
            records.append(rec)
            continue
        try:
            t0 = time.perf_counter()
            dec_cpu = decode_image(
                src_path,
                **_filter_kwargs(
                    decode_image, {"half_size": False, "use_gpu_demosaic": False}
                ),
            )
            cpu_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            dec_gpu = decode_image(
                src_path,
                **_filter_kwargs(
                    decode_image,
                    {
                        "half_size": False,
                        "use_gpu_demosaic": True,
                        "wgpu_backend": wgpu_backend,
                    },
                ),
            )
            gpu_ms = (time.perf_counter() - t1) * 1000.0

            ref_lin = dec_cpu.linear_rec2020
            test_lin = dec_gpu.linear_rec2020
            if ref_lin.shape != test_lin.shape:
                rec["status"] = "error"
                rec["error"] = f"shape mismatch: cpu={ref_lin.shape} gpu={test_lin.shape}"
                records.append(rec)
                continue

            used_gpu_demosaic = not bool(np.array_equal(ref_lin, test_lin))
            ref_u8 = _linear_to_srgb_u8(ref_lin)
            test_u8 = _linear_to_srgb_u8(test_lin)
            pair = compute_pair_fidelity(
                ref_u8,
                test_u8,
                ref_linear=ref_lin,
                test_linear=test_lin,
                mode="rcd_vs_libraw",
            )
            det_gpu = run_all_detectors(test_u8, rgb_f32=test_lin, ref_f32=ref_lin, tile_size=512)
            rec.update(
                {
                    "status": "ok",
                    "used_gpu_demosaic": used_gpu_demosaic,
                    "dims": [int(ref_u8.shape[1]), int(ref_u8.shape[0])],
                    "cpu_ms": round(cpu_ms, 1),
                    "gpu_ms": round(gpu_ms, 1),
                    "linear_psnr_db": round(_linear_psnr_db(ref_lin, test_lin), 4),
                    "sanity_ref": compute_sanity(ref_lin, tile_size=512),
                    "sanity_test": compute_sanity(test_lin, tile_size=512),
                    "metrics": pair,
                    "detectors_test": det_gpu,
                }
            )
            _collect_worst_patches(
                patch_pool,
                mode="rcd_vs_libraw",
                entry=entry,
                preset="rcd_vs_libraw",
                ref_u8=ref_u8,
                test_u8=test_u8,
            )
        except Exception as exc:
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["traceback"] = traceback.format_exc(limit=4)
        records.append(rec)

    return records


def _run_mode_c(entries: list[CorpusEntry], corpus_dir: Path) -> dict[str, Any]:
    from bromidelab.contracts import ComputeProfile
    from bromidelab.pipeline.runner import decode_source

    present = [e for e in entries if e.local_path(corpus_dir).is_file()]
    if not present:
        return {"status": "skipped", "reason": "no_corpus_files_present"}

    target = next((e for e in present if e.id == "nikon_z6_24mp_nef"), present[0])
    src_path = target.local_path(corpus_dir)
    try:
        dec = decode_source(
            src_path,
            **_filter_kwargs(
                decode_source,
                {
                    "compute": ComputeProfile(
                        **_filter_model_fields(
                            ComputeProfile, {"device": "cpu", "render_backend": "cpu"}
                        )
                    ),
                    "half_size": False,
                },
            ),
        )
        base_u8 = _linear_to_srgb_u8(dec.linear_rec2020)
        png_bytes = _encode_pil(base_u8, "PNG")
        ref_u8 = _decode_image_bytes_srgb_u8(png_bytes)

        variants = [
            ("jpeg_q96_444", "JPEG", {"quality": 96, "subsampling": 0}),
            ("jpeg_q100_444", "JPEG", {"quality": 100, "subsampling": 0}),
            ("webp_q92", "WEBP", {"quality": 92, "method": 4}),
        ]
        results: dict[str, Any] = {
            "png_lossless": {"bytes": len(png_bytes), "ratio_vs_png": 1.0}
        }
        comparisons: dict[str, Any] = {}
        psnrs: list[float] = []
        de00s: list[float] = []
        for label, fmt, kw in variants:
            enc = _encode_pil(ref_u8, fmt, **kw)
            dec_u8 = _decode_image_bytes_srgb_u8(enc)
            pair = compute_pair_fidelity(ref_u8, dec_u8, mode=f"roundtrip_{label}")
            entry_res = {
                "bytes": len(enc),
                "ratio_vs_png": round(len(enc) / max(1, len(png_bytes)), 4),
                "metrics": pair,
                "detectors": run_all_detectors(dec_u8, tile_size=512),
            }
            results[label] = entry_res
            comparisons[label] = entry_res
            p = _metric_psnr(pair)
            if p is not None:
                psnrs.append(p)
            d = _metric_de00(pair)
            if d is not None:
                de00s.append(d)
        return {
            "status": "ok",
            "id": target.id,
            "model": target.model,
            "dims": [int(ref_u8.shape[1]), int(ref_u8.shape[0])],
            "comparisons": comparisons,
            "variants": results,
            "summary": {
                "psnr_db": _summarize_psnr(psnrs),
                "de00": _summarize_error(de00s),
            },
        }
    except Exception as exc:
        return {"status": "error", "id": target.id, "error": f"{type(exc).__name__}: {exc}"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run BromideLab fidelity & visual QA suite.")
    p.add_argument("--run-dir", type=Path, required=True, help="Immutable run directory.")
    p.add_argument("--tier", choices=["core", "ultra", "all"], default="core")
    p.add_argument("--corpus-dir", type=Path, default=CORPUS_DIR)
    p.add_argument("--baseline-json", type=Path, default=None)
    p.add_argument("--only", type=str, default="", help="Comma-separated corpus entry IDs.")
    p.add_argument("--skip-mode-b", action="store_true")
    p.add_argument("--skip-roundtrip", action="store_true")
    p.add_argument("--synth-size", type=int, default=512)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.perf_counter()
    args.run_dir.mkdir(parents=True, exist_ok=True)

    entries = load_corpus_manifest(
        tier=args.tier, corpus_root=args.corpus_dir, require_present=True
    )
    if args.only.strip():
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        entries = [e for e in entries if e.id in wanted]

    wgpu_backend = None
    wgpu_info = {"available": False, "adapter": "unavailable"}
    try:
        from bromidelab.adapters.wgpu_backend import WgpuRenderBackend

        cand = WgpuRenderBackend()
        if cand.is_available():
            wgpu_backend = cand
            an = getattr(cand, "adapter_name", "wgpu")
            wgpu_info = {"available": True, "adapter": str(an() if callable(an) else an)}
    except Exception as exc:
        wgpu_info = {"available": False, "adapter": f"error: {type(exc).__name__}: {exc}"}

    gpu_demosaic_present = _has_gpu_demosaic()
    mode_b_unavailable: str | None = None
    patch_pool: list[dict[str, Any]] = []
    try:
        synthetic = _run_synthetic_targets(size=args.synth_size)
        mode_a = _run_mode_a(entries, args.corpus_dir, wgpu_backend, patch_pool)
        if args.skip_mode_b:
            mode_b = []
        elif not gpu_demosaic_present:
            mode_b = []
            mode_b_unavailable = "gpu_demosaic not present in target version"
        else:
            mode_b = _run_mode_b(entries, args.corpus_dir, wgpu_backend, patch_pool)
        mode_c = (
            {"status": "skipped", "reason": "skip_roundtrip_flag"}
            if args.skip_roundtrip
            else _run_mode_c(entries, args.corpus_dir)
        )
    finally:
        if wgpu_backend is not None:
            try:
                wgpu_backend.release_device()
            except Exception:
                pass

    patch_pool.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
    worst_patches = patch_pool[:6]

    baseline_cmp = None
    if args.baseline_json is not None and args.baseline_json.is_file():
        import json

        base_data = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        baseline_cmp = _compare_against_baseline(mode_a, base_data)

    n_errors = sum(1 for r in mode_a if r.get("status") == "error") + sum(
        1 for r in mode_b if r.get("status") == "error"
    )
    if mode_c.get("status") == "error":
        n_errors += 1

    exit_code = EXIT_PASS
    if baseline_cmp and baseline_cmp.get("regression_fail"):
        exit_code = EXIT_FAIL
    elif n_errors > 0:
        exit_code = EXIT_WARN if entries else EXIT_FAIL
    elif not entries or (wgpu_backend is None and mode_b_unavailable is None):
        exit_code = EXIT_WARN

    mode_b_rcd_only = [r for r in mode_b if r.get("used_gpu_demosaic") is True]
    payload = {
        "schema_version": 1,
        "tier": args.tier,
        "corpus_present_count": len(entries),
        "optional_metrics": detect_optional_metrics(),
        "wgpu": wgpu_info,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "peak_rss_mb": rss_mb(),
        "synthetic": synthetic,
        "mode_a_gpu_vs_cpu": mode_a,
        "mode_a_summary": _aggregate_records(mode_a),
        "mode_a_by_stratum": _aggregate_by_stratum(mode_a),
        "mode_b_rcd_vs_libraw": mode_b,
        "mode_b_unavailable": mode_b_unavailable,
        "mode_b_summary": _aggregate_records(mode_b),
        "mode_b_summary_rcd_only": _aggregate_records(mode_b_rcd_only),
        "mode_b_by_stratum": _aggregate_by_stratum(mode_b),
        "mode_c_roundtrip": mode_c,
        "worst_patches": worst_patches,
        "baseline_comparison": baseline_cmp,
        "exit_code": exit_code,
    }
    out_path = write_json_atomic(args.run_dir / "fidelity.json", payload)
    print(
        f"[fidelity] wrote {out_path} | corpus={len(entries)} | "
        f"mode_a={len(mode_a)} mode_b={len(mode_b)} | errors={n_errors} | exit={exit_code}"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
