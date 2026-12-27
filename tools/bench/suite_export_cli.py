#!/usr/bin/env python3
"""Suite 2A: Headless CLI / batch export benchmark across corpus tiers and formats.

Measures cold CLI subprocess latency, instrumented in-process stage timings
(with subprocess isolation for ultra-res 177-200 MP photos to contain OOMs),
EXIF/dimension/temp-file integrity assertions, and optional format sweep.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bromidelab.contracts import (
    ComputeProfile,
    EditParams,
    JobSpec,
    build_cache_key,
    crop_pixel_dims,
    make_photo_id,
    make_project_id,
    make_source_fp,
    normalize_rel_path,
    recommend_nr_for_sigma,
)
from bromidelab.pipeline.runner import analyze_full_frame, decode_source, render_job

try:
    from tools.bench import common
except ImportError:
    import common  # type: ignore[no-redef]

_EXIF_ORIENTATION_TAG = 0x0112
_EXIF_MAKE_TAG = 0x010F
_EXIF_MODEL_TAG = 0x0110

PRESET_DEFS: dict[str, dict[str, Any]] = {
    "p1_fast_gold": {
        "stock_id": "kodak_gold_200",
        "film_mode": "film_sim",
        "clarity": 0.0,
        "auto_nr": False,
        "chroma_nr": 0.0,
        "luma_nr": 0.0,
        "fmt": "jpeg",
        "quality": 96,
        "max_edge": None,
    },
    "p2_heavy_modern_nr": {
        "stock_id": "kodak_portra_400",
        "film_mode": "film_base",
        "clarity": 28.0,
        "auto_nr": True,
        "chroma_nr": 0.0,
        "luma_nr": 0.0,
        "fmt": "jpeg",
        "quality": 96,
        "max_edge": None,
    },
}

FORMAT_SWEEP: list[dict[str, Any]] = [
    {"label": "jpeg_q96", "fmt": "jpeg", "quality": 96, "max_edge": None},
    {"label": "jpeg_q100", "fmt": "jpeg", "quality": 100, "max_edge": None},
    {"label": "png", "fmt": "png", "quality": 100, "max_edge": None},
    {"label": "tiff", "fmt": "tiff", "quality": 100, "max_edge": None},
    {"label": "webp_q92", "fmt": "webp", "quality": 92, "max_edge": None},
    {"label": "jpeg_max2048", "fmt": "jpeg", "quality": 96, "max_edge": 2048},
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


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 3)
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(idx)
    hi = min(len(s) - 1, lo + 1)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 3)


def _normalize_preset_name(name: str) -> str:
    low = name.strip().lower()
    if low in ("p1", "p1_fast_gold"):
        return "p1_fast_gold"
    if low in ("p2", "p2_heavy_modern_nr"):
        return "p2_heavy_modern_nr"
    return low


def _expected_dims(w: int, h: int, max_edge: int | None) -> tuple[int, int]:
    if max_edge is None or max(w, h) <= max_edge:
        return w, h
    scale = float(max_edge) / float(max(w, h))
    return max(1, int(round(w * scale))), max(1, int(round(h * scale)))


def _read_exif_make_model(exif_bytes: bytes | None) -> tuple[str | None, str | None]:
    if not exif_bytes:
        return None, None
    try:
        exif = Image.Exif()
        exif.load(exif_bytes)
        make = exif.get(_EXIF_MAKE_TAG)
        model = exif.get(_EXIF_MODEL_TAG)
        return (str(make).strip() if make else None), (str(model).strip() if model else None)
    except Exception:
        return None, None


def _verify_output(
    out_path: Path,
    *,
    fmt: str,
    expected_w: int,
    expected_h: int,
    input_exif_bytes: bytes | None,
    export_dir: Path,
) -> dict[str, Any]:
    size_bytes = out_path.stat().st_size if out_path.is_file() else 0
    tmp_leftovers = list(export_dir.glob("*.tmp.*")) + list(export_dir.glob(".*.tmp.*"))
    tmp_clean = len(tmp_leftovers) == 0

    exif_orientation: int | None = None
    exif_ok = True
    dims_ok = False
    actual_dims = [0, 0]
    error: str | None = None

    if size_bytes <= 0:
        return {
            "bytes": 0,
            "dims": actual_dims,
            "exif_ok": False,
            "exif_orientation": None,
            "tmp_clean": tmp_clean,
            "error": "empty output file",
        }

    try:
        with Image.open(out_path) as im:
            im.load()
            actual_dims = [int(im.size[0]), int(im.size[1])]
            # Allow +-1 px tolerance on thumbnail/max_edge rounding
            dims_ok = (abs(actual_dims[0] - expected_w) <= 1) and (abs(actual_dims[1] - expected_h) <= 1)
            if fmt.lower() in ("jpg", "jpeg", "tif", "tiff", "webp"):
                out_exif = im.getexif()
                if out_exif:
                    orient_val = out_exif.get(_EXIF_ORIENTATION_TAG)
                    if orient_val is not None:
                        exif_orientation = int(orient_val)
                        if exif_orientation != 1:
                            exif_ok = False
                    in_make, in_model = _read_exif_make_model(input_exif_bytes)
                    if in_make and str(out_exif.get(_EXIF_MAKE_TAG) or "").strip() != in_make:
                        exif_ok = False
                    if in_model and str(out_exif.get(_EXIF_MODEL_TAG) or "").strip() != in_model:
                        exif_ok = False
    except Exception as exc:
        error = f"verify failed: {exc}"
        exif_ok = False

    if not dims_ok and error is None:
        error = f"dims mismatch: got {actual_dims}, expected {[expected_w, expected_h]}"
    if not tmp_clean and error is None:
        error = f"leftover tmp files: {len(tmp_leftovers)}"

    return {
        "bytes": int(size_bytes),
        "dims": actual_dims,
        "exif_ok": exif_ok,
        "exif_orientation": exif_orientation,
        "tmp_clean": tmp_clean,
        "error": error,
    }


def _render_single_photo(
    src: Path,
    *,
    entry_meta: dict[str, Any],
    preset: dict[str, Any],
    backend: str,
    out_dir: Path,
    gpu_backend: Any = None,
    keep_path: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = str(preset["fmt"])
    quality = int(preset["quality"])
    max_edge = preset.get("max_edge")
    stock_id = str(preset["stock_id"])
    film_mode = str(preset.get("film_mode", "film_sim"))
    is_film_base = film_mode == "film_base"
    clarity = float(preset.get("clarity", 0.0))
    auto_nr = bool(preset.get("auto_nr", False))

    ext = "jpg" if fmt == "jpeg" else fmt
    suffix = f"_{preset.get('label', stock_id)}"
    dest = out_dir / f"{src.stem}{suffix}.{ext}"
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")

    effective_backend = backend
    if backend == "wgpu" and gpu_backend is None:
        effective_backend = "cpu"
    used_gpu_demosaic = bool(
        _has_gpu_demosaic()
        and effective_backend == "wgpu"
        and gpu_backend is not None
        and entry_meta.get("expect_gpu_demosaic", False)
    )

    compute = ComputeProfile(
        **_filter_model_fields(
            ComputeProfile,
            {
                "device": "cpu" if effective_backend == "cpu" else "auto",
                "render_backend": effective_backend,
                "max_threads": 0,
            },
        )
    )

    t0 = time.perf_counter()
    try:
        decoded = decode_source(
            src,
            **_filter_kwargs(
                decode_source,
                {"compute": compute, "half_size": False, "wgpu_backend": gpu_backend},
            ),
        )
        analysis = analyze_full_frame(
            decoded.linear_rec2020,
            exif_summary=decoded.exif_summary,
            orig_w=decoded.width,
            orig_h=decoded.height,
        )
        c_nr = float(preset.get("chroma_nr", 0.0))
        l_nr = float(preset.get("luma_nr", 0.0))
        if auto_nr:
            nr_mode_kw = (
                {"film_mode": film_mode}
                if "film_mode" in inspect.signature(recommend_nr_for_sigma).parameters
                else {"modern_film": is_film_base}
            )
            c_nr, l_nr = recommend_nr_for_sigma(analysis.noise_sigma, **nr_mode_kw)

        edit_mode_kw = (
            {"film_mode": film_mode}
            if "film_mode" in getattr(EditParams, "model_fields", {})
            else {"modern_film": is_film_base}
        )
        edits = EditParams.sanitize(
            _filter_model_fields(
                EditParams,
                {
                    "stock_id": stock_id,
                    **edit_mode_kw,
                    "clarity": clarity,
                    "chroma_nr": c_nr,
                    "luma_nr": l_nr,
                },
            )
        )
        project_id = make_project_id(src.parent)
        rel_name = normalize_rel_path(src.name)
        photo_id = make_photo_id(project_id, rel_name)
        source_fp = make_source_fp(src)
        cache_key = build_cache_key(
            **_filter_kwargs(
                build_cache_key,
                {
                    "kind": "export",
                    "photo_id": photo_id,
                    "source_fp": source_fp,
                    "edits": edits,
                    "quality_edge": max_edge or 0,
                    "fmt": fmt,
                    "fmt_quality": quality,
                },
            )
        )
        job = JobSpec(
            **_filter_model_fields(
                JobSpec,
                {
                    "job_id": f"bench_{photo_id}",
                    "kind": "export",
                    "lane": "export",
                    "project_id": project_id,
                    "photo_id": photo_id,
                    "photo_name": rel_name,
                    "source_path": str(src.resolve()),
                    "source_fp": source_fp,
                    "cache_key": cache_key,
                    "artifact_path": str(dest),
                    "worker_epoch": 1,
                    "session_epoch": 1,
                    "photo_rev": 0,
                    "edits": edits,
                    "quality_edge": max_edge or 0,
                    "fmt": fmt,
                    "fmt_quality": quality,
                    "max_edge": max_edge,
                    "compute": compute,
                },
            )
        )
        output = render_job(
            job,
            **_filter_kwargs(
                render_job,
                {
                    "decoded": decoded,
                    "analysis": analysis,
                    "wgpu_backend": gpu_backend,
                    "compute": compute,
                },
            ),
        )
        tmp.write_bytes(output.encoded_bytes)
        os.replace(tmp, dest)
        wall_s = round(time.perf_counter() - t0, 3)

        crop_w, crop_h = crop_pixel_dims(decoded.width, decoded.height, edits, apply_crop=True)
        exp_w, exp_h = _expected_dims(crop_w, crop_h, max_edge)
        ver = _verify_output(
            dest,
            fmt=fmt,
            expected_w=exp_w,
            expected_h=exp_h,
            input_exif_bytes=decoded.exif_bytes,
            export_dir=out_dir,
        )
        return {
            **entry_meta,
            "dims": ver["dims"],
            "wall_s": wall_s,
            "stage_ms": output.stage_ms,
            "bytes": ver["bytes"],
            "exif_ok": ver["exif_ok"],
            "exif_orientation": ver["exif_orientation"],
            "tmp_clean": ver["tmp_clean"],
            "used_gpu_demosaic": used_gpu_demosaic,
            "out_path": str(dest) if keep_path else "",
            "error": ver["error"],
        }
    except Exception as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return {
            **entry_meta,
            "dims": [0, 0],
            "wall_s": round(time.perf_counter() - t0, 3),
            "stage_ms": {},
            "bytes": 0,
            "exif_ok": False,
            "exif_orientation": None,
            "tmp_clean": True,
            "used_gpu_demosaic": False,
            "out_path": "",
            "error": f"{type(exc).__name__}: {exc}",
        }


def _run_isolated_child(
    src: Path,
    *,
    entry_meta: dict[str, Any],
    preset: dict[str, Any],
    backend: str,
    out_dir: Path,
    keep_path: bool,
) -> dict[str, Any]:
    """Run one ultra-res photo in a child process so an OOM/crash is recorded cleanly."""
    payload = {
        "src": str(src),
        "entry_meta": entry_meta,
        "preset": preset,
        "backend": backend,
        "out_dir": str(out_dir),
        "keep_path": keep_path,
    }
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--_worker-json", json.dumps(payload)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if proc.returncode != 0:
            err = "OOM/crash" if proc.returncode < 0 else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"exit {proc.returncode}")
            return {
                **entry_meta,
                "dims": [0, 0],
                "wall_s": 0.0,
                "stage_ms": {},
                "bytes": 0,
                "exif_ok": False,
                "exif_orientation": None,
                "tmp_clean": True,
                "out_path": "",
                "error": err,
            }
        line = proc.stdout.strip().splitlines()[-1]
        return json.loads(line)
    except subprocess.TimeoutExpired:
        return {
            **entry_meta,
            "dims": [0, 0],
            "wall_s": 600.0,
            "stage_ms": {},
            "bytes": 0,
            "exif_ok": False,
            "exif_orientation": None,
            "tmp_clean": True,
            "out_path": "",
            "error": "timeout (600s)",
        }
    except Exception as exc:
        return {
            **entry_meta,
            "dims": [0, 0],
            "wall_s": 0.0,
            "stage_ms": {},
            "bytes": 0,
            "exif_ok": False,
            "exif_orientation": None,
            "tmp_clean": True,
            "out_path": "",
            "error": f"subprocess error: {exc}",
        }


def _summarize_preset(photos: list[dict[str, Any]], peak_rss: float) -> dict[str, Any]:
    ok_rows = [p for p in photos if not p.get("error")]
    times = [float(p["wall_s"]) for p in ok_rows]
    total_s = round(sum(times), 3)
    total_mp = sum(float(p.get("mp", 0.0)) for p in ok_rows)
    return {
        "count": len(photos),
        "ok": len(ok_rows),
        "failed": len(photos) - len(ok_rows),
        "total_s": total_s,
        "mean_s": round(total_s / len(times), 3) if times else 0.0,
        "p50_s": _pct(times, 50.0),
        "p95_s": _pct(times, 95.0),
        "max_s": round(max(times), 3) if times else 0.0,
        "photos_per_min": round((len(ok_rows) / total_s) * 60.0, 2) if total_s > 0 else 0.0,
        "mp_per_s": round(total_mp / total_s, 2) if total_s > 0 else 0.0,
        "peak_rss_mb": peak_rss,
    }


def _run_cold_cli_probe(photo: Path, backend: str) -> float:
    help_text = ""
    try:
        hp = subprocess.run(
            [sys.executable, "-m", "bromidelab.cli", "render", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        help_text = (hp.stdout or "") + "\n" + (hp.stderr or "")
    except Exception:
        pass
    flag = "--gpu" if backend == "wgpu" else "--cpu"
    with tempfile.TemporaryDirectory(prefix="blab_cli_probe_") as td:
        cmd = [
            sys.executable,
            "-m",
            "bromidelab.cli",
            "render",
            str(photo),
            "--stock",
            "kodak_gold_200",
            "--out",
            td,
            "--quality",
            "96",
        ]
        if flag in help_text:
            cmd.append(flag)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        elapsed = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            print(f"  WARNING: cold CLI probe failed (rc={proc.returncode}): {proc.stderr.strip()[:200]}")
        return elapsed


def _worker_mode(raw_json: str) -> int:
    payload = json.loads(raw_json)
    gpu_backend = None
    try:
        if payload["backend"] == "wgpu":
            try:
                from bromidelab.adapters.wgpu_backend import WgpuRenderBackend

                gpu_backend = WgpuRenderBackend(max_vram_bytes=512_000_000)
                if gpu_backend.is_available():
                    gpu_backend.warmup()
                else:
                    gpu_backend = None
            except Exception:
                gpu_backend = None
        row = _render_single_photo(
            Path(payload["src"]),
            entry_meta=payload["entry_meta"],
            preset=payload["preset"],
            backend=payload["backend"],
            out_dir=Path(payload["out_dir"]),
            gpu_backend=gpu_backend,
            keep_path=bool(payload["keep_path"]),
        )
        print(json.dumps(row))
        return 0
    finally:
        if gpu_backend is not None:
            gpu_backend.release_device()


def main() -> int:
    ap = argparse.ArgumentParser(description="BromideLab Suite 2A: Export CLI benchmark")
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--backend", choices=["cpu", "wgpu"], default="cpu")
    ap.add_argument("--tier", choices=["core", "ultra", "all"], default="core")
    ap.add_argument("--presets", default="p1_fast_gold,p2_heavy_modern_nr")
    ap.add_argument("--formats", action="store_true", help="Run format sweep on 1st 24MP RAW")
    ap.add_argument("--corpus-dir", default="", help="Override corpus directory")
    ap.add_argument("--keep-outputs", action="store_true", help="Keep exported images under run_dir")
    ap.add_argument("--only", default="", help="Comma-separated corpus entry IDs")
    ap.add_argument("--_worker-json", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._worker_json:
        return _worker_mode(args._worker_json)
    if not args.run_dir:
        ap.error("--run-dir is required")

    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    corpus_root = Path(args.corpus_dir).expanduser().resolve() if args.corpus_dir else common.CORPUS_DIR

    entries = common.load_corpus_manifest(args.tier, corpus_root=corpus_root, require_present=True)
    if args.only:
        allowed = {x.strip() for x in args.only.split(",") if x.strip()}
        entries = [e for e in entries if e.id in allowed]
    if not entries:
        print(f"No present corpus files found for tier={args.tier} in {corpus_root}", file=sys.stderr)
        return 1

    preset_ids = [_normalize_preset_name(p) for p in args.presets.split(",") if p.strip()]
    preset_ids = [p for p in preset_ids if p in PRESET_DEFS]
    if not preset_ids:
        print(f"No valid presets selected from {args.presets!r}", file=sys.stderr)
        return 1

    print(
        f"=== Suite 2A Export CLI: backend={args.backend} tier={args.tier} "
        f"photos={len(entries)} presets={preset_ids} formats={args.formats} ==="
    )

    # 1. Cold CLI subprocess probe on first anchor photo
    probe_entry = next((e for e in entries if e.is_live_default), entries[0])
    cli_subprocess_cold_s = _run_cold_cli_probe(probe_entry.local_path(corpus_root), args.backend)
    print(f"  cli_subprocess_cold_s ({probe_entry.id}): {cli_subprocess_cold_s:.2f}s")

    gpu_backend = None
    adapter_name = "cpu"
    backend_unavailable = False
    temp_root = Path(tempfile.mkdtemp(prefix="blab_export_bench_")) if not args.keep_outputs else None
    export_base = (run_dir / f"exports_cli_{args.backend}") if args.keep_outputs else (temp_root or run_dir)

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
                    gpu_backend = None
            except Exception as exc:
                print(f"  WARNING: wgpu backend unavailable: {type(exc).__name__}: {exc}")
                adapter_name = "unavailable"
                backend_unavailable = True
                gpu_backend = None

        presets_out: dict[str, Any] = {}
        for pid in preset_ids:
            pdef = dict(PRESET_DEFS[pid])
            pdef["label"] = pid
            out_dir = export_base / pid
            out_dir.mkdir(parents=True, exist_ok=True)
            rows: list[dict[str, Any]] = []
            print(f"  -- preset {pid} --")
            for entry in entries:
                src = entry.local_path(corpus_root)
                entry_meta = {
                    "id": entry.id,
                    "filename": entry.filename,
                    "brand": entry.brand,
                    "model": entry.model,
                    "format": entry.format,
                    "mp": entry.mp,
                    "expect_gpu_demosaic": entry.expect_gpu_demosaic,
                }
                if entry.tier == "ultra":
                    row = _run_isolated_child(
                        src,
                        entry_meta=entry_meta,
                        preset=pdef,
                        backend=args.backend,
                        out_dir=out_dir,
                        keep_path=bool(args.keep_outputs),
                    )
                else:
                    row = _render_single_photo(
                        src,
                        entry_meta=entry_meta,
                        preset=pdef,
                        backend=args.backend,
                        out_dir=out_dir,
                        gpu_backend=gpu_backend,
                        keep_path=bool(args.keep_outputs),
                    )
                rows.append(row)
                status = "OK" if not row["error"] else f"FAIL ({row['error']})"
                print(f"    {entry.id:28s}: {row['wall_s']:6.2f}s  {row['bytes']:>10d} B  {status}")
            presets_out[pid] = {
                "summary": _summarize_preset(rows, common.rss_mb()),
                "photos": rows,
            }

        # 2. Optional format sweep on 1st 24MP RAW (nikon_z6_24mp_nef or fallback)
        formats_out: list[dict[str, Any]] = []
        if args.formats:
            fmt_entry = next(
                (e for e in entries if e.id == "nikon_z6_24mp_nef"),
                next((e for e in entries if e.is_live_default), entries[0]),
            )
            fmt_src = fmt_entry.local_path(corpus_root)
            fmt_dir = export_base / "formats"
            fmt_dir.mkdir(parents=True, exist_ok=True)
            print(f"  -- format sweep ({fmt_entry.id}) --")
            for fspec in FORMAT_SWEEP:
                pdef = {
                    **PRESET_DEFS["p1_fast_gold"],
                    "fmt": fspec["fmt"],
                    "quality": fspec["quality"],
                    "max_edge": fspec["max_edge"],
                    "label": fspec["label"],
                }
                entry_meta = {
                    "id": f"{fmt_entry.id}_{fspec['label']}",
                    "label": fspec["label"],
                    "filename": fmt_entry.filename,
                    "brand": fmt_entry.brand,
                    "model": fmt_entry.model,
                    "format": fspec["fmt"],
                    "quality": fspec["quality"],
                    "max_edge": fspec["max_edge"],
                    "mp": fmt_entry.mp,
                    "expect_gpu_demosaic": fmt_entry.expect_gpu_demosaic,
                }
                row = _render_single_photo(
                    fmt_src,
                    entry_meta=entry_meta,
                    preset=pdef,
                    backend=args.backend,
                    out_dir=fmt_dir,
                    gpu_backend=gpu_backend,
                    keep_path=bool(args.keep_outputs),
                )
                formats_out.append(row)
                status = "OK" if not row["error"] else f"FAIL ({row['error']})"
                print(f"    {fspec['label']:16s}: {row['wall_s']:6.2f}s  {row['bytes']:>10d} B  {status}")

        payload = {
            "backend": args.backend,
            "tier": args.tier,
            "adapter": adapter_name,
            "unavailable": backend_unavailable,
            "gpu_demosaic_available": _has_gpu_demosaic(),
            "cli_subprocess_cold_s": cli_subprocess_cold_s,
            "presets": presets_out,
            "formats": formats_out,
        }
        out_path = run_dir / f"export_cli_{args.backend}.json"
        common.write_json_atomic(out_path, payload)
        print(f"Wrote {out_path}")
        return 0
    finally:
        if gpu_backend is not None:
            gpu_backend.release_device()
        if temp_root is not None and temp_root.exists():
            shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
