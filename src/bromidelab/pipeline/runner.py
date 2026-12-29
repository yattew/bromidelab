"""Aligned 9-stage atomic rendering runner for BromideLab v5."""

from __future__ import annotations

from collections.abc import Callable
import logging
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from bromidelab.adapters.codec import (
    CodecPort,
    PillowCodec,
    build_border_stamp_text,
    resolve_border_sides_pct,
)
from bromidelab.adapters.compute import apply_thread_cap
from bromidelab.adapters.decoder import (
    decode_image,
    extract_fast_thumb_bytes,
    resolve_export_exif_bytes,
)
from bromidelab.adapters.denoiser import DenoiserPort
from bromidelab.contracts import (
    ComputeProfile,
    JobSpec,
    compute_quality_scale,
    crop_pixel_dims,
    inscribed_rect_dims,
    neutral_edits_preserving_geometry,
    oriented_dimensions,
)
from bromidelab.models import get_scanner_spec, get_stock_spec
from bromidelab.pipeline.context import (
    CancelToken,
    DecodedSource,
    FullFrameAnalysis,
    StageOutput,
    check_cancel as _check_cancel,
    emit_progress as _emit_progress,
    get_default_denoiser as _get_default_denoiser,
)
from bromidelab.pipeline.fast_lut import fast_film_sim
from bromidelab.pipeline.kernels import (
    apply_bloom_and_halation,
    apply_color_and_grading,
    apply_display_tone_presence,
    apply_film_grain,
    apply_linear_capture_sharpen,
    apply_linear_tone_recovery_and_dehaze,
    apply_stock_channel_mix,
    apply_vignette,
    bloom_halation_active,
    compute_dehaze_maps,
    compute_scene_telemetry,
    compute_wb_exposure_gains,
    downsample_proxy,
    effective_clarity,
    estimate_noise_sigma,
    film_base_weight,
    precompute_clarity_coarse,
    rec2020_to_soft_srgb_linear,
)

log = logging.getLogger("bromidelab.runner")

_DEFAULT_CODEC = PillowCodec()


def _orient_2d_or_3d(arr: np.ndarray, flip_h: bool, rotate_90: int) -> np.ndarray:
    """Zero-copy view transform applying horizontal flip then CW 90-degree rotation."""
    out = arr
    if flip_h:
        out = np.fliplr(out)
    steps90 = (int(round(rotate_90 / 90.0) * 90) % 360) // 90
    if steps90:
        out = np.rot90(out, k=-steps90)
    return out


def _sample_coarse_extent(
    plane: np.ndarray | None,
    *,
    norm_box: tuple[float, float, float, float],
    target_h: int,
    target_w: int,
) -> np.ndarray | None:
    if plane is None:
        return None
    ch, cw = plane.shape
    nx0, ny0, nx1, ny1 = norm_box
    c_im = Image.fromarray(np.ascontiguousarray(plane, dtype=np.float32), mode="F")
    try:
        sampled = np.asarray(
            c_im.transform(
                (target_w, target_h),
                Image.Transform.EXTENT,
                (nx0 * cw, ny0 * ch, nx1 * cw, ny1 * ch),
                resample=Image.Resampling.BILINEAR,
            ),
            dtype=np.float32,
        )
        return np.ascontiguousarray(sampled, dtype=np.float32)
    finally:
        c_im.close()


def decode_source(
    source_path: str | Path,
    *,
    compute: ComputeProfile,
    cancel: CancelToken | None = None,
    half_size: bool = False,
    wgpu_backend: Any | None = None,
) -> DecodedSource:
    """Decode a RAW or raster image into an immutable Orientation=1 linear Rec.2020 frame."""
    apply_thread_cap(compute)
    _check_cancel(cancel, "decode")
    return decode_image(
        source_path,
        half_size=half_size,
        cancel=cancel,
        use_gpu_demosaic=(
            compute.render_backend == "wgpu"
            or (compute.render_backend == "auto" and wgpu_backend is not None)
        ),
        wgpu_backend=wgpu_backend,
    )


def analyze_full_frame(
    linear_rec2020: np.ndarray,
    *,
    exif_summary: str = "unavailable",
    cancel: CancelToken | None = None,
    orig_w: int | None = None,
    orig_h: int | None = None,
    wgpu_backend: Any | None = None,
    as_shot_kelvin: int | None = None,
    capture_timestamp: str = "",
    location_label: str = "",
) -> FullFrameAnalysis:
    """Compute once-per-photo full-frame telemetry, noise floor, and unrotated dehaze context."""
    _check_cancel(cancel, "analyze")
    h, w = int(linear_rec2020.shape[0]), int(linear_rec2020.shape[1])
    full_w = int(orig_w) if orig_w is not None else w
    full_h = int(orig_h) if orig_h is not None else h

    proxy: np.ndarray | None = None
    if wgpu_backend is not None and max(h, w) > 1024:
        scale = 1024.0 / float(max(h, w))
        pw = max(1, int(round(w * scale)))
        ph = max(1, int(round(h * scale)))
        from bromidelab.adapters.gpu_downsample import try_area_downsample_gpu

        proxy = try_area_downsample_gpu(
            linear_rec2020, pw, ph, wgpu_backend=wgpu_backend, cancel=cancel
        )
    if proxy is None:
        proxy = downsample_proxy(linear_rec2020, max_edge=1024)
    _check_cancel(cancel, "analyze")
    noise_sigma = estimate_noise_sigma(proxy)
    _check_cancel(cancel, "analyze")
    telemetry = compute_scene_telemetry(
        linear_rec2020,
        orig_w=full_w,
        orig_h=full_h,
        exif_summary=exif_summary,
        proxy=proxy,
        noise_sigma=noise_sigma,
        as_shot_kelvin=as_shot_kelvin,
        capture_timestamp=capture_timestamp,
        location_label=location_label,
    )
    _check_cancel(cancel, "analyze")
    veil_c, t_coarse = compute_dehaze_maps(proxy)
    return FullFrameAnalysis(
        telemetry=telemetry,
        noise_sigma=float(noise_sigma),
        dehaze_veil=veil_c,
        dehaze_t_coarse=t_coarse,
        orig_w=full_w,
        orig_h=full_h,
    )


def render_fast_thumb(source_path: str | Path, *, max_edge: int = 280) -> bytes:
    """Extract an EXIF-transposed JPEG thumbnail rapidly without full RAW demosaicing."""
    return extract_fast_thumb_bytes(source_path, max_edge=max_edge)


def _final_corners_to_oriented_bbox(
    *,
    fx0: int,
    fy0: int,
    fx1: int,
    fy1: int,
    cx0_px: int,
    cy0_px: int,
    iw: int,
    ih: int,
    wo: int,
    ho: int,
    rotate_deg: float,
) -> tuple[int, int, int, int]:
    """Map final cropped rectangle corners back into oriented space (inverse CW rotation)."""
    theta = math.radians(float(rotate_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    icx = (iw - 1) * 0.5
    icy = (ih - 1) * 0.5
    ocx = (wo - 1) * 0.5
    ocy = (ho - 1) * 0.5

    xs: list[float] = []
    ys: list[float] = []
    for fx, fy in ((fx0, fy0), (fx1, fy0), (fx1, fy1), (fx0, fy1)):
        dx_i = (cx0_px + fx) - icx
        dy_i = (cy0_px + fy) - icy
        # Inverse of CW screen rotation (matching cv2.getRotationMatrix2D(c, -rotate_deg, 1.0)).
        dx_o = dx_i * cos_t + dy_i * sin_t
        dy_o = -dx_i * sin_t + dy_i * cos_t
        xs.append(dx_o + ocx)
        ys.append(dy_o + ocy)

    ox0 = max(0, min(wo - 1, int(math.floor(min(xs)))))
    oy0 = max(0, min(ho - 1, int(math.floor(min(ys)))))
    ox1 = max(ox0 + 1, min(wo, int(math.ceil(max(xs)))))
    oy1 = max(oy0 + 1, min(ho, int(math.ceil(max(ys)))))
    return ox0, oy0, ox1, oy1


def _build_inverse_affine_out_to_patch(
    *,
    out_w: int,
    out_h: int,
    inner_w: int,
    inner_h: int,
    fx0: int,
    fy0: int,
    cx0_px: int,
    cy0_px: int,
    iw: int,
    ih: int,
    wo: int,
    ho: int,
    px0: int,
    py0: int,
    sx: float,
    sy: float,
    rotate_deg: float,
) -> np.ndarray:
    """Build exact 2x3 matrix mapping output pixel (u, v) -> scaled patch pixel (x_p, y_p)."""
    step_x = float(inner_w) / float(max(1, out_w))
    step_y = float(inner_h) / float(max(1, out_h))
    theta = math.radians(float(rotate_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    icx = (iw - 1) * 0.5
    icy = (ih - 1) * 0.5
    ocx = (wo - 1) * 0.5
    ocy = (ho - 1) * 0.5

    # dx_i = cx0_px + fx0 + (u + 0.5) * step_x - 0.5 - icx = a_x * u + b_x
    b_x = cx0_px + fx0 + 0.5 * step_x - 0.5 - icx
    b_y = cy0_px + fy0 + 0.5 * step_y - 0.5 - icy

    # dx_o = cos_t * dx_i + sin_t * dy_i
    # dy_o = -sin_t * dx_i + cos_t * dy_i
    # x_p = (dx_o + ocx - px0 + 0.5) * sx - 0.5
    # y_p = (dy_o + ocy - py0 + 0.5) * sy - 0.5
    m00 = cos_t * step_x * sx
    m01 = sin_t * step_y * sx
    m02 = (cos_t * b_x + sin_t * b_y + ocx - px0 + 0.5) * sx - 0.5

    m10 = -sin_t * step_x * sy
    m11 = cos_t * step_y * sy
    m12 = (-sin_t * b_x + cos_t * b_y + ocy - py0 + 0.5) * sy - 0.5

    return np.array([[m00, m01, m02], [m10, m11, m12]], dtype=np.float64)


_GPU_ROUTE_KINDS = frozenset(
    ("export", "preview", "original_preview", "roi", "switching_preview", "preview_uncropped")
)


def _prepare_gpu_job(job: JobSpec) -> JobSpec | None:
    """Adapt a JobSpec so render_export_gpu matches runner.py geometry and edits exactly.

    Returns None when the job has a combination render_export_gpu cannot match
    verbatim (for example roi with a smaller job.max_edge than roi.max_edge).
    """
    if job.kind not in _GPU_ROUTE_KINDS:
        return None
    updates: dict[str, Any] = {}
    if job.compute.render_backend == "auto":
        updates["compute"] = job.compute.model_copy(update={"render_backend": "wgpu"})
    if job.kind == "export":
        return job.model_copy(update=updates) if updates else job

    if job.kind == "original_preview":
        updates["edits"] = neutral_edits_preserving_geometry(job.edits)
        if job.roi is not None:
            updates["roi"] = job.roi.model_copy(update={"apply_crop": bool(job.apply_crop)})
    elif job.kind == "preview_uncropped":
        updates["apply_crop"] = False
        if job.roi is not None:
            updates["roi"] = job.roi.model_copy(update={"apply_crop": False})

    if job.roi is not None:
        target_edge = max(64, int(job.roi.max_edge))
        if job.max_edge is not None and int(job.max_edge) < target_edge:
            # runner.py renders ROI at roi.max_edge then downscales on encode.
            return None
        updates["max_edge"] = target_edge
    else:
        if job.max_edge is not None and int(job.max_edge) < 64:
            return None
        target_edge = (
            int(job.quality_edge)
            if job.max_edge is None
            else min(int(job.quality_edge), int(job.max_edge))
        )
        updates["max_edge"] = max(64, target_edge)

    return job.model_copy(update=updates) if updates else job


def render_job(
    job: JobSpec,
    *,
    decoded: DecodedSource,
    analysis: FullFrameAnalysis,
    cancel: CancelToken | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    denoiser: DenoiserPort | None = None,
    codec: CodecPort | None = None,
    wgpu_backend: Any | None = None,
    pre_denoised: np.ndarray | None = None,
    on_denoised: Callable[[np.ndarray], None] | None = None,
) -> StageOutput:
    """Execute the strict aligned 9-stage atomic pipeline for one JobSpec."""
    if wgpu_backend is not None and job.compute.render_backend != "cpu":
        gpu_job = _prepare_gpu_job(job)
        if gpu_job is not None:
            from bromidelab.pipeline.export_gpu import render_export_gpu

            gpu_pre_denoised = (
                pre_denoised
                if (
                    job.kind == "export"
                    or gpu_job.edits.chroma_nr > 1e-3
                    or gpu_job.edits.luma_nr > 1e-3
                )
                else None
            )
            gpu_handoff: dict[str, Any] = {}
            gpu_out = render_export_gpu(
                gpu_job,
                decoded=decoded,
                analysis=analysis,
                cancel=cancel,
                on_progress=on_progress,
                denoiser=denoiser,
                codec=codec,
                wgpu_backend=wgpu_backend,
                pre_denoised=gpu_pre_denoised,
                handoff=gpu_handoff,
                on_denoised=on_denoised,
            )
            if gpu_out is not None:
                return gpu_out
            if pre_denoised is None and "pre_denoised" in gpu_handoff:
                pre_denoised = gpu_handoff["pre_denoised"]
            log.warning(
                "GPU render returned None for %s job %s; falling back to CPU",
                job.kind,
                job.job_id,
            )

    apply_thread_cap(job.compute)
    active_denoiser = denoiser or _get_default_denoiser()
    active_codec = codec or _DEFAULT_CODEC
    if job.kind == "original_preview":
        edits = neutral_edits_preserving_geometry(job.edits)
        effective_apply_crop = bool(job.apply_crop)
    else:
        edits = job.edits
        if job.kind == "preview_uncropped":
            effective_apply_crop = False
        else:
            effective_apply_crop = job.roi.apply_crop if job.roi is not None else job.apply_crop
    spec = get_stock_spec(edits.stock_id)
    fb_w = film_base_weight(edits, spec)
    stage_ms: dict[str, float] = {}

    orig_w = int(analysis.orig_w or decoded.width)
    orig_h = int(analysis.orig_h or decoded.height)
    full_crop_w, full_crop_h = crop_pixel_dims(orig_w, orig_h, edits, apply_crop=effective_apply_crop)

    # ---- Stage 1: decode (uses pre-decoded immutable linear Rec.2020 source) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "decode")
    _emit_progress(on_progress, 0.05, "decode")
    src_lin = decoded.linear_rec2020
    stage_ms["decode"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 2: analyze (uses pre-computed full-frame context) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "analyze")
    _emit_progress(on_progress, 0.12, "analyze")
    noise_sigma = float(analysis.noise_sigma)
    stage_ms["analyze"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 3: roi_quality (orient, slice ROI + halo BEFORE scaling, compute ref_width) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "roi_quality")
    _emit_progress(on_progress, 0.22, "roi_quality")

    oriented_view = _orient_2d_or_3d(src_lin, edits.flip_h, edits.rotate_90)
    ho, wo = int(oriented_view.shape[0]), int(oriented_view.shape[1])
    check_wo, check_ho = oriented_dimensions(decoded.width, decoded.height, edits.rotate_90)
    wo, ho = check_wo, check_ho

    iw, ih = inscribed_rect_dims(wo, ho, edits.rotate_deg)
    if effective_apply_crop:
        cw_px = max(1, min(iw, int(round(iw * edits.crop_w))))
        ch_px = max(1, min(ih, int(round(ih * edits.crop_h))))
        cx0_px = max(0, min(iw - cw_px, int(round(iw * edits.crop_x))))
        cy0_px = max(0, min(ih - ch_px, int(round(ih * edits.crop_y))))
    else:
        cx0_px, cy0_px, cw_px, ch_px = 0, 0, iw, ih

    actual_roi_box: tuple[float, float, float, float] | None = None
    if job.roi is not None:
        rx0 = max(0.0, min(1.0, float(job.roi.x0)))
        rx1 = max(0.0, min(1.0, float(job.roi.x1)))
        ry0 = max(0.0, min(1.0, float(job.roi.y0)))
        ry1 = max(0.0, min(1.0, float(job.roi.y1)))
        if rx1 <= rx0:
            rx0, rx1 = 0.0, 1.0
        if ry1 <= ry0:
            ry0, ry1 = 0.0, 1.0
        fx0 = max(0, min(cw_px - 1, int(math.floor(rx0 * cw_px))))
        fy0 = max(0, min(ch_px - 1, int(math.floor(ry0 * ch_px))))
        fx1 = max(fx0 + 1, min(cw_px, int(math.ceil(rx1 * cw_px))))
        fy1 = max(fy0 + 1, min(ch_px, int(math.ceil(ry1 * ch_px))))
        actual_roi_box = (
            float(fx0) / float(cw_px),
            float(fy0) / float(ch_px),
            float(fx1) / float(cw_px),
            float(fy1) / float(ch_px),
        )
    else:
        fx0, fy0, fx1, fy1 = 0, 0, cw_px, ch_px

    inner_w = max(1, fx1 - fx0)
    inner_h = max(1, fy1 - fy0)

    if job.kind == "export":
        if job.max_edge is None:
            quality_scale = 1.0
        else:
            quality_scale = min(1.0, float(job.max_edge) / float(max(1, inner_w, inner_h)))
    else:
        target_edge = int(job.roi.max_edge) if job.roi is not None else int(job.quality_edge)
        if job.roi is None and job.max_edge is not None:
            target_edge = min(target_edge, int(job.max_edge))
        quality_scale = compute_quality_scale(inner_w, inner_h, target_edge)

    # Full-frame uncropped path spans entire oriented frame; cropped/ROI uses inverse bbox + halo.
    if job.roi is None and not effective_apply_crop and abs(edits.rotate_deg) < 1e-4:
        px0, py0, px1, py1 = 0, 0, wo, ho
    else:
        ox0, oy0, ox1, oy1 = _final_corners_to_oriented_bbox(
            fx0=fx0,
            fy0=fy0,
            fx1=fx1,
            fy1=fy1,
            cx0_px=cx0_px,
            cy0_px=cy0_px,
            iw=iw,
            ih=ih,
            wo=wo,
            ho=ho,
            rotate_deg=edits.rotate_deg,
        )
        has_spatial_ops = (
            edits.chroma_nr > 1e-3
            or edits.luma_nr > 1e-3
            or edits.sharpening > 1e-3
            or abs(effective_clarity(edits, spec)) > 1e-3
            or bloom_halation_active(edits)
            or abs(edits.dehaze) > 1e-3
        )
        if has_spatial_ops:
            halo_scaled = min(192, max(24, int(round(0.03 * max(1, wo, ho) * quality_scale))))
        else:
            halo_scaled = 8 if (abs(edits.rotate_deg) >= 1e-4 or quality_scale < 1.0) else 0
        halo_o = int(math.ceil(halo_scaled / max(quality_scale, 1e-4))) if halo_scaled > 0 else 0
        px0 = max(0, ox0 - halo_o)
        py0 = max(0, oy0 - halo_o)
        px1 = min(wo, ox1 + halo_o)
        py1 = min(ho, oy1 + halo_o)

    patch_src_w = max(1, px1 - px0)
    patch_src_h = max(1, py1 - py0)
    patch = np.ascontiguousarray(oriented_view[py0:py1, px0:px1], dtype=np.float32)

    patch_w_s = max(1, int(round(patch_src_w * quality_scale)))
    patch_h_s = max(1, int(round(patch_src_h * quality_scale)))
    if patch_w_s != patch_src_w or patch_h_s != patch_src_h:
        interp = cv2.INTER_AREA if quality_scale < 1.0 else cv2.INTER_LINEAR
        patch = np.ascontiguousarray(
            cv2.resize(patch, (patch_w_s, patch_h_s), interpolation=interp),
            dtype=np.float32,
        )
    sx = float(patch.shape[1]) / float(patch_src_w)
    sy = float(patch.shape[0]) / float(patch_src_h)

    # CRITICAL: ref_width is oriented full width scaled by quality_scale, NEVER patch.shape[1].
    ref_width = max(1, int(round(float(wo) * quality_scale)))
    out_est_w = max(1, int(round(inner_w * quality_scale)))
    is_proxy = (float(out_est_w) / float(max(1, full_crop_w))) < 0.75

    # Align unrotated full-frame dehaze maps to oriented patch coordinates.
    norm_box = (
        float(px0) / float(wo),
        float(py0) / float(ho),
        float(px1) / float(wo),
        float(py1) / float(ho),
    )
    veil_oriented = (
        _orient_2d_or_3d(analysis.dehaze_veil, edits.flip_h, edits.rotate_90)
        if analysis.dehaze_veil is not None
        else None
    )
    t_oriented = (
        _orient_2d_or_3d(analysis.dehaze_t_coarse, edits.flip_h, edits.rotate_90)
        if analysis.dehaze_t_coarse is not None
        else None
    )
    veil_patch = _sample_coarse_extent(
        veil_oriented, norm_box=norm_box, target_h=patch.shape[0], target_w=patch.shape[1]
    )
    t_patch = _sample_coarse_extent(
        t_oriented, norm_box=norm_box, target_h=patch.shape[0], target_w=patch.shape[1]
    )
    stage_ms["roi_quality"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 4: denoise (raw linear Rec.2020 matching analysis.noise_sigma) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "denoise")
    _emit_progress(on_progress, 0.34, "denoise")
    if (
        (edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3)
        and pre_denoised is not None
        and pre_denoised.shape == patch.shape
        and pre_denoised.dtype == np.float32
    ):
        patch = np.ascontiguousarray(pre_denoised, dtype=np.float32)
    elif edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3:
        chroma_sigmas: tuple[float, float] | None = None
        if edits.chroma_nr > 1e-3:
            from bromidelab.adapters.gpu_wavelets import estimate_chroma_sigmas

            chroma_sigmas = estimate_chroma_sigmas(
                decoded.linear_rec2020, noise_sigma=noise_sigma
            )
        patch = active_denoiser.denoise(
            patch,
            chroma_nr=edits.chroma_nr,
            luma_nr=edits.luma_nr,
            noise_sigma=noise_sigma,
            is_proxy=is_proxy,
            compute=job.compute,
            cancel=cancel,
            wgpu_backend=wgpu_backend,
            chroma_sigmas=chroma_sigmas,
        )
        if on_denoised is not None:
            on_denoised(patch)
    stage_ms["denoise"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 5: tone_color (linear WB/exposure + tone recovery + dehaze with full-frame maps) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "tone_color")
    _emit_progress(on_progress, 0.48, "tone_color")
    wb_gains = compute_wb_exposure_gains(spec, edits)
    patch = patch * wb_gains
    veil_scale = float(np.min(wb_gains))
    patch = apply_linear_tone_recovery_and_dehaze(
        patch,
        edits,
        spec=spec,
        veil_patch=veil_patch,
        t_patch=t_patch,
        veil_scale=veil_scale,
    )
    del veil_patch, t_patch
    stage_ms["tone_color"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 7 (linear HDR optics): run before H&D curve so glow rolls off naturally ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "optics")
    _emit_progress(on_progress, 0.60, "optics")
    patch = apply_linear_capture_sharpen(
        patch,
        edits.sharpening,
        is_proxy=is_proxy,
        film_base_w=fb_w,
        noise_sigma=noise_sigma * max(1.0, float(np.mean(wb_gains))),
        fast_mode=(job.kind != "export"),
        spec=spec,
    )
    patch = apply_bloom_and_halation(patch, spec, edits, ref_width=ref_width)
    stage_ms["optics"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 6 (display photochemical pass): channel mix, H&D curve, presence/clarity, HSL/grade ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "film_sim")
    _emit_progress(on_progress, 0.74, "film_sim")
    eff_clar = effective_clarity(edits, spec)
    if job.kind != "export" and abs(eff_clar) < 1e-3:
        out_u8 = fast_film_sim(patch, spec, edits, film_base_w=fb_w)
        del patch
    elif spec.engine == "physics":
        from scipy.ndimage import gaussian_filter
        from bromidelab.pipeline.fast_lut import (
            apply_clarity_luma_blend,
            compute_clarity_coarse_luma,
            get_float_luts,
            sample_physics_lut3d,
        )

        _, lut3d_f32 = get_float_luts(spec, edits, fb_w)
        ph, pw = int(patch.shape[0]), int(patch.shape[1])
        clarity_blur_c: np.ndarray | None = None
        if abs(eff_clar) >= 1e-3:
            ref_w = int(ref_width) if ref_width else pw
            sigma_clar = max(3.5, 0.016 * ref_w)
            step = max(1, int(sigma_clar // 2.5))
            luma_c = compute_clarity_coarse_luma(patch[::step, ::step], spec, edits, fb_w)
            clarity_blur_c = gaussian_filter(luma_c, sigma=sigma_clar / float(step), mode="reflect").astype(
                np.float32
            )

        out_u8 = np.empty((ph, pw, 3), dtype=np.uint8)
        strip_rows = 1024
        c_im = (
            Image.fromarray(np.ascontiguousarray(clarity_blur_c, dtype=np.float32), mode="F")
            if clarity_blur_c is not None
            else None
        )
        try:
            scale_y = (float(clarity_blur_c.shape[0]) / float(ph)) if clarity_blur_c is not None else 0.0
            cw_c = float(clarity_blur_c.shape[1]) if clarity_blur_c is not None else 0.0
            for y0 in range(0, ph, strip_rows):
                _check_cancel(cancel, "film_sim")
                y1 = min(ph, y0 + strip_rows)
                graded = sample_physics_lut3d(patch[y0:y1], lut3d_f32)
                if c_im is not None:
                    sh = y1 - y0
                    luma_blur_strip = np.asarray(
                        c_im.transform(
                            (pw, sh),
                            Image.Transform.EXTENT,
                            (0.0, y0 * scale_y, cw_c, y1 * scale_y),
                            resample=Image.Resampling.BILINEAR,
                        ),
                        dtype=np.float32,
                    )
                    graded = apply_clarity_luma_blend(
                        graded, luma_blur_strip, edits, spec, film_base_w=fb_w
                    )
                out_u8[y0:y1] = np.clip(
                    graded * np.float32(255.0) + np.float32(0.5), 0.0, 255.0
                ).astype(np.uint8)
        finally:
            if c_im is not None:
                c_im.close()
        del patch
    else:
        from bromidelab.models import get_scanner_spec, resolve_scanner_id
        from bromidelab.pipeline.fast_lut import (
            apply_legacy_scanner_curve,
            apply_legacy_scanner_tint,
            apply_legacy_scanner_tone,
        )

        sc = get_scanner_spec(resolve_scanner_id(spec, edits.scanner_id))
        clarity_coarse = precompute_clarity_coarse(patch, spec, edits, ref_width=ref_width)
        ph, pw = int(patch.shape[0]), int(patch.shape[1])
        out_u8 = np.empty((ph, pw, 3), dtype=np.uint8)
        strip_rows = 1024
        pad = 8
        for y0 in range(0, ph, strip_rows):
            _check_cancel(cancel, "film_sim")
            y1 = min(ph, y0 + strip_rows)
            sy0 = max(0, y0 - pad)
            sy1 = min(ph, y1 + pad)

            srgb_lin = apply_stock_channel_mix(
                rec2020_to_soft_srgb_linear(patch[sy0:sy1]), spec, edits.stock_strength
            )
            srgb_curve = apply_legacy_scanner_curve(srgb_lin, spec, edits, fb_w, sc)
            srgb_toned = apply_display_tone_presence(
                srgb_curve,
                edits,
                clarity_coarse=clarity_coarse,
                strip_y0=sy0,
                spec=spec,
            )
            srgb_toned = apply_legacy_scanner_tone(srgb_toned, sc)
            srgb_graded = apply_color_and_grading(srgb_toned, spec, edits)
            srgb_graded = apply_legacy_scanner_tint(srgb_graded, sc, spec.is_monochrome)

            top_crop = y0 - sy0
            bot_crop = top_crop + (y1 - y0)
            out_u8[y0:y1] = np.clip(
                srgb_graded[top_crop:bot_crop] * np.float32(255.0) + np.float32(0.5),
                0.0,
                255.0,
            ).astype(np.uint8)
        del patch, clarity_coarse
    stage_ms["film_sim"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 8: final_crop (unified warpAffine/slice + halo trim + post-crop Vignette) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "final_crop")
    _emit_progress(on_progress, 0.86, "final_crop")

    out_w = max(1, int(round(inner_w * quality_scale)))
    out_h = max(1, int(round(inner_h * quality_scale)))

    is_exact_slice = (
        abs(edits.rotate_deg) < 1e-4
        and abs(sx - 1.0) < 1e-6
        and abs(sy - 1.0) < 1e-6
        and out_w == inner_w
        and out_h == inner_h
    )
    is_identity_warp = (
        abs(edits.rotate_deg) < 1e-4
        and job.roi is None
        and cx0_px == 0
        and cy0_px == 0
        and px0 == 0
        and py0 == 0
        and px1 == wo
        and py1 == ho
        and inner_w == wo
        and inner_h == ho
        and out_w == out_u8.shape[1]
        and out_h == out_u8.shape[0]
    )
    if is_exact_slice:
        sx0 = cx0_px + fx0 - px0
        sy0 = cy0_px + fy0 - py0
        cropped_u8 = np.ascontiguousarray(out_u8[sy0 : sy0 + inner_h, sx0 : sx0 + inner_w])
    elif is_identity_warp:
        cropped_u8 = np.ascontiguousarray(out_u8)
    else:
        m_inv = _build_inverse_affine_out_to_patch(
            out_w=out_w,
            out_h=out_h,
            inner_w=inner_w,
            inner_h=inner_h,
            fx0=fx0,
            fy0=fy0,
            cx0_px=cx0_px,
            cy0_px=cy0_px,
            iw=iw,
            ih=ih,
            wo=wo,
            ho=ho,
            px0=px0,
            py0=py0,
            sx=sx,
            sy=sy,
            rotate_deg=edits.rotate_deg,
        )
        cropped_u8 = np.ascontiguousarray(
            cv2.warpAffine(
                out_u8,
                m_inv,
                (out_w, out_h),
                flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            ),
            dtype=np.uint8,
        )
    del out_u8

    uv_box = actual_roi_box if actual_roi_box is not None else (0.0, 0.0, 1.0, 1.0)
    if abs(edits.vignette) >= 1e-3:
        vig_f = apply_vignette(cropped_u8.astype(np.float32) / np.float32(255.0), edits, uv_box=uv_box)
        cropped_u8 = np.clip(vig_f * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)
    if float(getattr(edits, "grain_density", 0.0) or 0.0) > 1e-4:
        cropped_u8 = apply_film_grain(cropped_u8, edits, uv_box=uv_box, full_dims=(full_crop_w, full_crop_h))
    stage_ms["final_crop"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 9: encode (resets EXIF Orientation tag 0x0112 -> 1) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "encode")
    _emit_progress(on_progress, 0.94, "encode")
    border_sides_pct: tuple[float, float, float, float] | None = None
    border_stamp_text = ""
    if job.kind == "export":
        border_sides_pct = resolve_border_sides_pct(edits)
        if bool(getattr(edits, "border_stamp_enabled", False)):
            st_lbl = ""
            sc_lbl = ""
            try:
                st_lbl = get_stock_spec(edits.stock_id).display_name
            except Exception:
                pass
            try:
                sc_obj = get_scanner_spec(getattr(edits, "scanner_id", None))
                sc_lbl = sc_obj.display_name if sc_obj is not None else ""
            except Exception:
                pass
            border_stamp_text = build_border_stamp_text(
                edits,
                exif_bytes=decoded.exif_bytes,
                exif_summary=decoded.exif_summary,
                source_path=getattr(job, "source_path", None),
                stock_label=st_lbl,
                scanner_label=sc_lbl,
            )
    encoded_bytes, mime, enc_w, enc_h = active_codec.encode(
        cropped_u8,
        fmt=job.fmt,
        quality=job.fmt_quality,
        exif_bytes=resolve_export_exif_bytes(job, decoded, edits),
        max_edge=job.max_edge,
        subsampling=2 if job.kind == "thumb" else 0,
        color_space=job.color_space if job.kind == "export" else None,
        border_width_pct=float(edits.border_width_pct) if job.kind == "export" else 0.0,
        border_color=str(edits.border_color) if job.kind == "export" else "#ffffff",
        border_sides_pct=border_sides_pct,
        border_stamp_text=border_stamp_text,
        border_stamp_position=str(getattr(edits, "border_stamp_position", "bottom_center") or "bottom_center"),
        border_stamp_size=float(getattr(edits, "border_stamp_size", 100.0) or 100.0),
        border_stamp_color=str(getattr(edits, "border_stamp_color", "") or ""),
        border_stamp_font=str(getattr(edits, "border_stamp_font", "mono") or "mono"),
        border_stamp_style=str(getattr(edits, "border_stamp_style", "regular") or "regular"),
        border_stamp_tracking=float(2.0 if getattr(edits, "border_stamp_tracking", None) is None else edits.border_stamp_tracking),
    )
    stage_ms["encode"] = round((time.perf_counter() - t0) * 1000.0, 2)
    _emit_progress(on_progress, 1.0, "done")

    return StageOutput(
        encoded_bytes=encoded_bytes,
        mime=mime,
        width=enc_w,
        height=enc_h,
        actual_roi_box=actual_roi_box,
        full_crop_w=full_crop_w,
        full_crop_h=full_crop_h,
        native_dims=(orig_w, orig_h),
        telemetry=analysis.telemetry,
        stage_ms=stage_ms,
    )
