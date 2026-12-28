"""GPU tiled full-resolution export renderer backed by WgpuRenderBackend."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import logging
import math
import threading
import time
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from bromidelab.adapters.codec import CodecPort, PillowCodec
from bromidelab.adapters.compute import apply_thread_cap
from bromidelab.adapters.denoiser import DenoiserPort, make_denoiser
from bromidelab.adapters.gpu_bloom import try_compute_bloom_halation_delta_gpu
from bromidelab.contracts import (
    JobSpec,
    crop_pixel_dims,
    inscribed_rect_dims,
    oriented_dimensions,
)
from bromidelab.models import get_stock_spec
from bromidelab.pipeline.context import (
    CancelledError,
    CancelToken,
    DecodedSource,
    FullFrameAnalysis,
    StageOutput,
)
from bromidelab.pipeline.kernels import (
    apply_bloom_and_halation,
    apply_display_tone_presence,
    apply_hd_tone_curve,
    apply_linear_tone_recovery_and_dehaze,
    apply_stock_channel_mix,
    apply_vignette,
    bloom_halation_active,
    compute_wb_exposure_gains,
    effective_clarity,
    film_base_weight,
    rec2020_to_soft_srgb_linear,
)

__all__ = ["EXPORT_TILE_SIZE", "EXPORT_SHARP_HALO", "render_export_gpu"]

log = logging.getLogger("bromidelab.export_gpu")

EXPORT_TILE_SIZE = 512
EXPORT_SHARP_HALO = 16

_DEFAULT_DENOISER_LOCK = threading.Lock()
_DEFAULT_DENOISER: DenoiserPort | None = None
_DEFAULT_CODEC = PillowCodec()


def _get_default_denoiser() -> DenoiserPort:
    global _DEFAULT_DENOISER
    if _DEFAULT_DENOISER is None:
        with _DEFAULT_DENOISER_LOCK:
            if _DEFAULT_DENOISER is None:
                _DEFAULT_DENOISER = make_denoiser("oidn_subgrid")
    return _DEFAULT_DENOISER


def _norm_rot90(rotate_90: int | float) -> int:
    return (int(round(float(rotate_90) / 90.0)) * 90) % 360


def _compute_coarse_bh_delta_for_patch(
    patch: np.ndarray,
    *,
    edits: Any,
    spec: Any,
    wb_gains: np.ndarray,
    veil_oriented: np.ndarray | None,
    t_oriented: np.ndarray | None,
    veil_scale: float,
    ref_width: int,
    sample_coarse_fn: Callable[..., np.ndarray | None],
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> np.ndarray:
    """Compute a single global coarse bloom/halation delta over the oriented export patch."""
    ph, pw = int(patch.shape[0]), int(patch.shape[1])
    long_edge = max(pw, ph)
    scale = (
        8
        if long_edge >= 3500
        else (4 if long_edge >= 1800 else (2 if long_edge >= 900 else 1))
    )
    cw = max(1, min(pw, max(16, pw // scale)))
    ch = max(1, min(ph, max(16, ph // scale)))
    if scale == 1:
        coarse = (
            patch
            if (patch.flags.c_contiguous and patch.dtype == np.float32)
            else np.ascontiguousarray(patch, dtype=np.float32)
        )
    else:
        src = (
            patch
            if (patch.flags.c_contiguous and patch.dtype == np.float32)
            else np.ascontiguousarray(patch, dtype=np.float32)
        )
        coarse: np.ndarray | None = None
        if wgpu_backend is not None:
            from bromidelab.adapters.gpu_downsample import try_area_downsample_gpu

            coarse = try_area_downsample_gpu(
                src, cw, ch, wgpu_backend=wgpu_backend, cancel=cancel
            )
        if coarse is None:
            coarse = cv2.resize(src, (cw, ch), interpolation=cv2.INTER_AREA)
        if coarse.dtype != np.float32 or not coarse.flags.c_contiguous:
            coarse = np.ascontiguousarray(coarse, dtype=np.float32)
    ch, cw = int(coarse.shape[0]), int(coarse.shape[1])
    coarse_wb = coarse * wb_gains
    full_box = (0.0, 0.0, 1.0, 1.0)
    veil_c = sample_coarse_fn(veil_oriented, norm_box=full_box, target_h=ch, target_w=cw)
    t_c = sample_coarse_fn(t_oriented, norm_box=full_box, target_h=ch, target_w=cw)
    coarse_toned = apply_linear_tone_recovery_and_dehaze(
        coarse_wb,
        edits,
        spec=spec,
        veil_patch=veil_c,
        t_patch=t_c,
        veil_scale=veil_scale,
    )
    bh_ref_width = max(1, int(round(float(ref_width) * float(cw) / float(max(1, pw)))))
    bh_delta: np.ndarray | None = None
    if wgpu_backend is not None and bloom_halation_active(edits):
        bh_delta = try_compute_bloom_halation_delta_gpu(
            coarse_toned,
            spec,
            edits,
            ref_width=bh_ref_width,
            wgpu_backend=wgpu_backend,
            cancel=cancel,
        )
    if bh_delta is None:
        bh_out = apply_bloom_and_halation(coarse_toned, spec, edits, ref_width=bh_ref_width)
        bh_delta = np.ascontiguousarray(bh_out - coarse_toned, dtype=np.float32)
    return bh_delta


def _compute_clarity_coarse_for_patch(
    patch: np.ndarray,
    *,
    edits: Any,
    spec: Any,
    wb_gains: np.ndarray,
    veil_oriented: np.ndarray | None,
    t_oriented: np.ndarray | None,
    veil_scale: float,
    ref_width: int,
    sample_coarse_fn: Callable[..., np.ndarray | None],
    bh_delta: np.ndarray | None = None,
    wgpu_backend: Any | None = None,
    cancel: CancelToken | None = None,
) -> np.ndarray | None:
    """Compute seam-free coarse low-pass luminance grid for midtone Clarity without 24MP copies."""
    if abs(effective_clarity(edits, spec)) <= 1e-3:
        return None
    _, pw = int(patch.shape[0]), int(patch.shape[1])
    ref_w = int(ref_width) if ref_width else pw
    fb_w = film_base_weight(edits, spec)
    sigma_clar = max(3.5, 0.016 * ref_w)
    step = max(1, int(sigma_clar // 2.5))
    sub = np.ascontiguousarray(patch[::step, ::step], dtype=np.float32)
    ch, cw = int(sub.shape[0]), int(sub.shape[1])
    sub_wb = sub * wb_gains
    full_box = (0.0, 0.0, 1.0, 1.0)
    veil_c = sample_coarse_fn(veil_oriented, norm_box=full_box, target_h=ch, target_w=cw)
    t_c = sample_coarse_fn(t_oriented, norm_box=full_box, target_h=ch, target_w=cw)
    sub_toned = apply_linear_tone_recovery_and_dehaze(
        sub_wb,
        edits,
        spec=spec,
        veil_patch=veil_c,
        t_patch=t_c,
        veil_scale=veil_scale,
    )
    if bh_delta is not None:
        bh_c = cv2.resize(bh_delta, (cw, ch), interpolation=cv2.INTER_LINEAR)
        sub_toned = np.maximum(sub_toned + bh_c, 0.0)
    coarse_lin = apply_stock_channel_mix(
        rec2020_to_soft_srgb_linear(sub_toned), spec, edits.stock_strength
    )
    coarse_curve = apply_hd_tone_curve(coarse_lin, spec, edits.stock_strength, film_base_w=fb_w)
    coarse_toned = apply_display_tone_presence(
        coarse_curve,
        edits,
        clarity_coarse=None,
        skip_clarity=True,
        spec=spec,
    )
    luma_c = (
        np.float32(0.2126) * coarse_toned[..., 0]
        + np.float32(0.7152) * coarse_toned[..., 1]
        + np.float32(0.0722) * coarse_toned[..., 2]
    )
    sigma_eff = sigma_clar / float(step)
    blurred = None
    if wgpu_backend is not None:
        from bromidelab.adapters.gpu_clarity import try_clarity_gaussian_gpu

        blurred = try_clarity_gaussian_gpu(
            luma_c,
            sigma_eff,
            wgpu_backend=wgpu_backend,
            cancel=cancel,
        )
    if blurred is None:
        blurred = gaussian_filter(luma_c, sigma=sigma_eff, mode="reflect")
    return np.ascontiguousarray(blurred, dtype=np.float32)


def render_export_gpu(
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
    handoff: dict[str, Any] | None = None,
    on_denoised: Callable[[np.ndarray], None] | None = None,
) -> StageOutput | None:
    """Render a full-resolution export job on wgpu using overlapping tiles.

    Returns ``None`` cleanly so callers can fall back to the CPU reference path when
    ``wgpu_backend`` is unavailable or a GPU tile dispatch returns ``None``.
    """
    from bromidelab.pipeline.runner import (
        _build_inverse_affine_out_to_patch,
        _check_cancel,
        _emit_progress,
        _final_corners_to_oriented_bbox,
        _orient_2d_or_3d,
        _sample_coarse_extent,
    )

    if wgpu_backend is None:
        return None
    if not getattr(wgpu_backend, "is_available", lambda: False)():
        log.warning("render_export_gpu falling back to CPU: wgpu backend unavailable")
        return None
    render_bgra_fn = getattr(wgpu_backend, "render_tile_bgra", None)
    if not callable(render_bgra_fn):
        log.warning(
            "render_export_gpu falling back to CPU: wgpu backend missing render_tile_bgra"
        )
        return None

    edits = job.edits

    apply_thread_cap(job.compute)
    active_denoiser = denoiser or _get_default_denoiser()
    active_codec = codec or _DEFAULT_CODEC
    effective_apply_crop = job.roi.apply_crop if job.roi is not None else job.apply_crop
    spec = get_stock_spec(edits.stock_id)
    fb_w = film_base_weight(edits, spec)
    stage_ms: dict[str, float] = {}

    orig_w = int(analysis.orig_w or decoded.width)
    orig_h = int(analysis.orig_h or decoded.height)
    full_crop_w, full_crop_h = crop_pixel_dims(
        orig_w, orig_h, edits, apply_crop=effective_apply_crop
    )

    # ---- Stage 1 & 2: decode / analyze ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "decode")
    _emit_progress(on_progress, 0.05, "decode")
    src_lin = decoded.linear_rec2020
    stage_ms["decode"] = round((time.perf_counter() - t0) * 1000.0, 2)

    t0 = time.perf_counter()
    _check_cancel(cancel, "analyze")
    _emit_progress(on_progress, 0.12, "analyze")
    noise_sigma = float(analysis.noise_sigma)
    stage_ms["analyze"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 3: roi_quality (exact parity with runner.py) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "roi_quality")
    _emit_progress(on_progress, 0.22, "roi_quality")

    norm_rot90 = _norm_rot90(edits.rotate_90)
    oriented_view = _orient_2d_or_3d(src_lin, edits.flip_h, norm_rot90)
    wo, ho = oriented_dimensions(decoded.width, decoded.height, norm_rot90)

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

    if job.max_edge is None:
        quality_scale = 1.0
    else:
        quality_scale = min(1.0, float(job.max_edge) / float(max(1, inner_w, inner_h)))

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
            or bloom_halation_active(edits)
            or abs(edits.dehaze) > 1e-3
            or abs(effective_clarity(edits, spec)) > 1e-3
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
        down_patch: np.ndarray | None = None
        if quality_scale < 1.0 and wgpu_backend is not None:
            from bromidelab.adapters.gpu_downsample import try_area_downsample_gpu

            down_patch = try_area_downsample_gpu(
                patch, patch_w_s, patch_h_s, wgpu_backend=wgpu_backend, cancel=cancel
            )
        if down_patch is not None:
            patch = down_patch
        else:
            interp = cv2.INTER_AREA if quality_scale < 1.0 else cv2.INTER_LINEAR
            patch = np.ascontiguousarray(
                cv2.resize(patch, (patch_w_s, patch_h_s), interpolation=interp),
                dtype=np.float32,
            )
    ph, pw = int(patch.shape[0]), int(patch.shape[1])
    sx = float(pw) / float(patch_src_w)
    sy = float(ph) / float(patch_src_h)

    ref_width = max(1, int(round(float(wo) * quality_scale)))
    out_est_w = max(1, int(round(inner_w * quality_scale)))
    is_proxy = (float(out_est_w) / float(max(1, full_crop_w))) < 0.75

    norm_box = (
        float(px0) / float(wo),
        float(py0) / float(ho),
        float(px1) / float(wo),
        float(py1) / float(ho),
    )
    veil_full_oriented = (
        _orient_2d_or_3d(analysis.dehaze_veil, edits.flip_h, norm_rot90)
        if analysis.dehaze_veil is not None
        else None
    )
    t_full_oriented = (
        _orient_2d_or_3d(analysis.dehaze_t_coarse, edits.flip_h, norm_rot90)
        if analysis.dehaze_t_coarse is not None
        else None
    )
    if norm_box == (0.0, 0.0, 1.0, 1.0):
        veil_oriented = veil_full_oriented
        t_oriented = t_full_oriented
    else:
        veil_oriented = (
            _sample_coarse_extent(
                veil_full_oriented,
                norm_box=norm_box,
                target_h=max(1, int(veil_full_oriented.shape[0])),
                target_w=max(1, int(veil_full_oriented.shape[1])),
            )
            if veil_full_oriented is not None
            else None
        )
        t_oriented = (
            _sample_coarse_extent(
                t_full_oriented,
                norm_box=norm_box,
                target_h=max(1, int(t_full_oriented.shape[0])),
                target_w=max(1, int(t_full_oriented.shape[1])),
            )
            if t_full_oriented is not None
            else None
        )
    stage_ms["roi_quality"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 4: denoise (reuse pre_denoised when shape & dtype match) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "denoise")
    _emit_progress(on_progress, 0.34, "denoise")
    has_nr = edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3
    denoised_ready = False
    if (
        has_nr
        and pre_denoised is not None
        and pre_denoised.shape == patch.shape
        and pre_denoised.dtype == np.float32
    ):
        patch = np.ascontiguousarray(pre_denoised, dtype=np.float32)
        denoised_ready = True
    elif has_nr:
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
        denoised_ready = True
        if on_denoised is not None:
            on_denoised(patch)
    stage_ms["denoise"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Precompute WB/exposure gains & global coarse bloom/halation delta ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "optics")
    _emit_progress(on_progress, 0.45, "optics")
    wb_gains = compute_wb_exposure_gains(spec, edits)
    veil_scale = float(np.min(wb_gains))
    has_bh = bloom_halation_active(edits)
    bh_delta: np.ndarray | None = None
    if has_bh:
        bh_delta = _compute_coarse_bh_delta_for_patch(
            patch,
            edits=edits,
            spec=spec,
            wb_gains=wb_gains,
            veil_oriented=veil_oriented,
            t_oriented=t_oriented,
            veil_scale=veil_scale,
            ref_width=ref_width,
            sample_coarse_fn=_sample_coarse_extent,
            wgpu_backend=wgpu_backend,
            cancel=cancel,
        )
    has_clarity = abs(effective_clarity(edits, spec)) > 1e-3
    clarity_grid: np.ndarray | None = None
    if has_clarity:
        clarity_grid = _compute_clarity_coarse_for_patch(
            patch,
            edits=edits,
            spec=spec,
            wb_gains=wb_gains,
            veil_oriented=veil_oriented,
            t_oriented=t_oriented,
            veil_scale=veil_scale,
            ref_width=ref_width,
            sample_coarse_fn=_sample_coarse_extent,
            bh_delta=bh_delta,
            wgpu_backend=wgpu_backend,
            cancel=cancel,
        )
    stage_ms["optics"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Tiled GPU Island C (tone/dehaze/sharpen/optics/LUT/pack) ----
    t0 = time.perf_counter()
    _emit_progress(on_progress, 0.50, "film_sim")
    out_u8 = np.empty((ph, pw, 3), dtype=np.uint8)
    tile_size = EXPORT_TILE_SIZE
    halo = EXPORT_SHARP_HALO
    nx = (pw + tile_size - 1) // tile_size
    ny = (ph + tile_size - 1) // tile_size
    total_tiles = max(1, nx * ny)

    # Unique ephemeral photo_id isolates bh/clarity buffers for cleanup in finally:.
    # Single-use tile checkpoints go to temp_bufs via cache_checkpoints=False so they
    # do not evict interactive zoom-tile VRAM checkpoints cached under job.photo_id.
    export_token = f"__export__:{job.photo_id}:{time.monotonic_ns()}"
    src_fp_token = job.source_fp.token()
    bh_key = (export_token, src_fp_token, "bh") if has_bh else None
    clarity_key = (export_token, src_fp_token, "clar") if has_clarity and clarity_grid is not None else None

    tiles: list[tuple[int, int, int, int, int, int, int, int, int, int, int, int, int, int]] = []
    for ty in range(ny):
        y0 = ty * tile_size
        y1 = min(ph, y0 + tile_size)
        sy0 = max(0, y0 - halo)
        sy1 = min(ph, y1 + halo)
        cy0 = y0 - sy0
        th = y1 - y0
        for tx in range(nx):
            x0 = tx * tile_size
            x1 = min(pw, x0 + tile_size)
            sx0 = max(0, x0 - halo)
            sx1 = min(pw, x1 + halo)
            cx0 = x0 - sx0
            tw = x1 - x0
            tiles.append((tx, ty, x0, y0, x1, y1, sx0, sy0, sx1, sy1, cx0, cy0, tw, th))

    # Pre-bind read-only closures once; wgpu_backend caches bh/clarity uploads under its lock.
    bh_delta_fn = (lambda d=bh_delta: d) if bh_delta is not None else (lambda: None)
    clarity_grid_fn = (lambda c=clarity_grid: c) if clarity_grid is not None else None
    abort_event = threading.Event()
    progress_lock = threading.Lock()
    done_tiles = 0

    def _render_one_tile(
        tile: tuple[int, int, int, int, int, int, int, int, int, int, int, int, int, int],
    ) -> str | None:
        nonlocal done_tiles
        if abort_event.is_set():
            return "aborted"
        try:
            _check_cancel(cancel, "film_sim")
        except CancelledError:
            abort_event.set()
            raise

        tx, ty, x0, y0, x1, y1, sx0, sy0, sx1, sy1, cx0, cy0, tw, th = tile
        dn_s = np.ascontiguousarray(patch[sy0:sy1, sx0:sx1], dtype=np.float32)
        lc_key = (export_token, src_fp_token, "lc", tx, ty)
        po_key = (export_token, src_fp_token, "po", tx, ty)

        bgra = render_bgra_fn(
            consume_fn=None,
            photo_id=export_token,
            dn_s=dn_s,
            lin_core_key=lc_key,
            post_optics_key=po_key,
            spec=spec,
            edits=edits,
            mod_w=fb_w,
            noise_sigma=noise_sigma,
            is_proxy=is_proxy,
            wb_gains=wb_gains,
            veil_oriented=veil_oriented,
            t_oriented=t_oriented,
            veil_scale=veil_scale,
            bh_key=bh_key,
            bh_delta_fn=bh_delta_fn,
            full_w=pw,
            full_h=ph,
            sx0=sx0,
            sy0=sy0,
            sx1=sx1,
            sy1=sy1,
            x0=x0,
            y0=y0,
            cx0=cx0,
            cy0=cy0,
            tw=tw,
            th=th,
            src_fp_token=src_fp_token,
            flip_h=bool(edits.flip_h),
            norm_rot90=norm_rot90,
            clarity_key=clarity_key,
            clarity_grid_fn=clarity_grid_fn,
            cache_checkpoints=False,
        )
        if bgra is None:
            abort_event.set()
            return f"tile ({tx}, {ty}) returned None"
        out_u8[y0:y1, x0:x1] = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)
        with progress_lock:
            done_tiles += 1
            frac = 0.50 + 0.34 * (float(done_tiles) / float(total_tiles))
            _emit_progress(on_progress, frac, "film_sim")
        return None

    pin_fn = getattr(wgpu_backend, "pin_photo", None)
    pinned = False
    if callable(pin_fn):
        try:
            pin_fn(export_token)
            pinned = True
        except Exception:
            pass

    try:
        cancel_exc: CancelledError | None = None
        fail_reason: str | None = None
        if len(tiles) >= 2:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="gpu-export") as pool:
                pending = {pool.submit(_render_one_tile, t) for t in tiles}
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        try:
                            err = fut.result()
                        except CancelledError as exc:
                            cancel_exc = exc
                            abort_event.set()
                            for rem in pending:
                                rem.cancel()
                            pending = set()
                            break
                        except Exception as exc:
                            if fail_reason is None:
                                fail_reason = f"tile raised {type(exc).__name__}: {exc}"
                            abort_event.set()
                            for rem in pending:
                                rem.cancel()
                            pending = set()
                            break
                        if err is not None:
                            if fail_reason is None:
                                fail_reason = err
                            abort_event.set()
                            for rem in pending:
                                rem.cancel()
                            pending = set()
                            break
        else:
            for tile in tiles:
                try:
                    err = _render_one_tile(tile)
                except CancelledError as exc:
                    cancel_exc = exc
                    break
                except Exception as exc:
                    fail_reason = f"tile raised {type(exc).__name__}: {exc}"
                    break
                if err is not None:
                    fail_reason = err
                    break

        if cancel_exc is not None:
            raise cancel_exc
        if fail_reason is not None:
            _check_cancel(cancel, "film_sim")
            if handoff is not None and denoised_ready:
                handoff["pre_denoised"] = patch
            log.warning("render_export_gpu falling back to CPU: %s", fail_reason)
            return None
    finally:
        if pinned:
            unpin_fn = getattr(wgpu_backend, "unpin_photo", None)
            if callable(unpin_fn):
                try:
                    unpin_fn(export_token)
                except Exception:
                    pass
        inv_fn = getattr(wgpu_backend, "invalidate_photo", None)
        if callable(inv_fn):
            try:
                inv_fn(export_token)
            except Exception:
                pass
        if wgpu_backend is not None:
            try:
                from bromidelab.adapters.gpu_bloom import trim_gpu_bloom_pool

                trim_gpu_bloom_pool(wgpu_backend)
            except Exception:
                pass
    del patch, bh_delta, clarity_grid
    stage_ms["film_sim"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 8: final_crop (unified warpAffine/slice + post-crop Vignette) ----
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
    needs_warp = not is_exact_slice and not is_identity_warp
    has_vignette = abs(edits.vignette) >= 1e-3
    uv_box = actual_roi_box if actual_roi_box is not None else (0.0, 0.0, 1.0, 1.0)
    m_inv: np.ndarray | None = None
    if needs_warp:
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

    cropped_u8: np.ndarray | None = None
    if wgpu_backend is not None and (needs_warp or has_vignette):
        try:
            from bromidelab.adapters.gpu_stage8 import trim_gpu_stage8_pool, try_apply_stage8_gpu

            if is_exact_slice:
                sx0_c = float(cx0_px + fx0 - px0)
                sy0_c = float(cy0_px + fy0 - py0)
                cropped_u8 = try_apply_stage8_gpu(
                    out_u8,
                    out_w=inner_w,
                    out_h=inner_h,
                    edits=edits,
                    wgpu_backend=wgpu_backend,
                    is_exact_slice=True,
                    crop_x0=sx0_c,
                    crop_y0=sy0_c,
                    uv_box=uv_box,
                )
            elif is_identity_warp:
                cropped_u8 = try_apply_stage8_gpu(
                    out_u8,
                    out_w=out_w,
                    out_h=out_h,
                    edits=edits,
                    wgpu_backend=wgpu_backend,
                    is_exact_slice=True,
                    crop_x0=0.0,
                    crop_y0=0.0,
                    uv_box=uv_box,
                )
            else:
                cropped_u8 = try_apply_stage8_gpu(
                    out_u8,
                    out_w=out_w,
                    out_h=out_h,
                    edits=edits,
                    wgpu_backend=wgpu_backend,
                    m_inv=m_inv,
                    is_exact_slice=False,
                    uv_box=uv_box,
                )
            trim_gpu_stage8_pool(wgpu_backend)
        except Exception:
            cropped_u8 = None

    if cropped_u8 is not None:
        del out_u8
    else:
        if is_exact_slice:
            sx0_c_i = cx0_px + fx0 - px0
            sy0_c_i = cy0_px + fy0 - py0
            cropped_u8 = np.ascontiguousarray(
                out_u8[sy0_c_i : sy0_c_i + inner_h, sx0_c_i : sx0_c_i + inner_w]
            )
        elif is_identity_warp:
            cropped_u8 = np.ascontiguousarray(out_u8)
        else:
            assert m_inv is not None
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

        if has_vignette:
            vig_f = apply_vignette(
                cropped_u8.astype(np.float32) / np.float32(255.0), edits, uv_box=uv_box
            )
            cropped_u8 = np.clip(vig_f * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(
                np.uint8
            )
    stage_ms["final_crop"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # ---- Stage 9: encode (resets EXIF Orientation tag 0x0112 -> 1) ----
    t0 = time.perf_counter()
    _check_cancel(cancel, "encode")
    _emit_progress(on_progress, 0.94, "encode")
    encoded_bytes, mime, enc_w, enc_h = active_codec.encode(
        cropped_u8,
        fmt=job.fmt,
        quality=job.fmt_quality,
        exif_bytes=decoded.exif_bytes,
        max_edge=job.max_edge,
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
