"""Shared test helpers for BromideLab unit and GPU parity suites."""

from __future__ import annotations

import io
import math
from pathlib import Path
import threading

import numpy as np

from bromidelab.contracts import (
    ComputeProfile,
    JobSpec,
    RoiSpec,
    SceneTelemetry,
    SourceFingerprint,
    TileSpec,
)
from bromidelab.models import EditParams
from bromidelab.pipeline.context import FullFrameAnalysis


class FakeBackend:
    """Lightweight wgpu_backend shim sharing a device, wgpu module, and lock."""

    def __init__(self, device: object, wgpu_mod: object) -> None:
        self._lock = threading.Lock()
        self._device = device
        self._wgpu = wgpu_mod


def make_synthetic_frame(w: int, h: int, *, seed: int = 7) -> np.ndarray:
    """Create a deterministic linear Rec.2020 frame with gradients, texture, and highlights."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / float(max(1, w - 1))
    ny = yy / float(max(1, h - 1))

    base = 0.04 + 0.72 * (0.65 * nx + 0.35 * ny)
    checker = (((xx // 24).astype(np.int32) + (yy // 24).astype(np.int32)) & 1).astype(np.float32)
    waves = 0.10 * np.sin(nx * 28.0) * np.cos(ny * 20.0)
    fine = 0.06 * (checker - 0.5) + waves

    r = np.clip(base * 1.15 + fine, 0.005, 1.9)
    g = np.clip(base * 0.96 + fine * 0.85, 0.005, 1.9)
    b = np.clip(base * 0.82 - fine * 0.45 + 0.12 * ny, 0.005, 1.9)
    img = np.stack([r, g, b], axis=-1).astype(np.float32)
    img += rng.normal(0.0, 0.003, size=img.shape).astype(np.float32)
    return np.clip(img, 0.001, 2.0)


def make_analysis(
    w: int = 32,
    h: int = 24,
    *,
    noise_sigma: float = 0.004,
    dehaze_veil: np.ndarray | None = None,
    dehaze_t_coarse: np.ndarray | None = None,
) -> FullFrameAnalysis:
    """Build a minimal deterministic FullFrameAnalysis for unit and parity tests."""
    telemetry = SceneTelemetry(
        width=w,
        height=h,
        p5_luma=0.05,
        p50_luma=0.22,
        p95_luma=0.72,
        p99_luma=0.88,
        mean_luma=0.25,
        estimated_ev_from_midgray=0.0,
        clipped_highlight_pct=0.0,
        crushed_shadow_pct=0.0,
        mean_a_star=0.0,
        mean_b_star=0.0,
        noise_sigma=noise_sigma,
    )
    return FullFrameAnalysis(
        telemetry=telemetry,
        noise_sigma=noise_sigma,
        dehaze_veil=dehaze_veil,
        dehaze_t_coarse=dehaze_t_coarse,
        orig_w=w,
        orig_h=h,
    )


def make_job(
    *,
    job_id: str | None = None,
    kind: str = "preview",
    lane: str = "interactive",
    project_id: str = "proj-test",
    photo_id: str = "p1",
    photo_name: str | None = None,
    source_path: str = "/tmp/synthetic.dng",
    source_fp: SourceFingerprint | None = None,
    cache_key: str | None = None,
    artifact_path: str = "/tmp/out.bin",
    edits: EditParams | None = None,
    quality_edge: int = 1280,
    max_edge: int | None = None,
    apply_crop: bool = True,
    roi: RoiSpec | None = None,
    tile: TileSpec | None = None,
    fmt: str = "png",
    fmt_quality: int = 92,
    compute: ComputeProfile | None = None,
    export_mode: str = "gpu",
    force_reanalyze: bool = False,
) -> JobSpec:
    """Construct a JobSpec with concise defaults for tests."""
    return JobSpec(
        job_id=job_id if job_id is not None else f"job-{kind}-{photo_id}",
        kind=kind,  # type: ignore[arg-type]
        lane=lane,  # type: ignore[arg-type]
        project_id=project_id,
        photo_id=photo_id,
        photo_name=photo_name if photo_name is not None else Path(source_path).name,
        source_path=source_path,
        source_fp=source_fp or SourceFingerprint(size_bytes=12345, mtime_ns=67890),
        cache_key=cache_key if cache_key is not None else f"ck-{kind}-{photo_id}",
        artifact_path=artifact_path,
        worker_epoch=1,
        session_epoch=1,
        photo_rev=1,
        edits=edits if edits is not None else EditParams(),
        quality_edge=quality_edge,
        max_edge=max_edge,
        apply_crop=apply_crop,
        roi=roi,
        tile=tile,
        fmt=fmt,  # type: ignore[arg-type]
        fmt_quality=fmt_quality,
        compute=compute if compute is not None else ComputeProfile(device="cpu", render_backend="cpu"),
        export_mode=export_mode,  # type: ignore[arg-type]
        force_reanalyze=force_reanalyze,
    )


def decode_rgb(encoded_bytes: bytes) -> np.ndarray:
    """Decode encoded image bytes into an RGB uint8 numpy array."""
    from PIL import Image

    with Image.open(io.BytesIO(encoded_bytes)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def psnr(a: np.ndarray, b: np.ndarray, peak: float | None = 255.0) -> float:
    """Compute PSNR (dB) between two arrays; peak=None uses max(1.0, max(|b|))."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return float("inf")
    if peak is None:
        peak = max(1.0, float(np.max(np.abs(b))))
    return 10.0 * math.log10((peak * peak) / mse)
