"""Atomic CPU render engines for the static tile DAG."""

from __future__ import annotations

import time

import numpy as np

from bromidelab.models import EditParams
from bromidelab.pipeline.context import CancelToken
from bromidelab.pipeline.dag import BackendName, CheckpointName, FrameRef, RenderEngine, TileCtx
from bromidelab.pipeline.fast_lut import fast_film_sim
from bromidelab.pipeline.kernels import (
    apply_color_and_grading,
    apply_display_tone_presence,
    apply_hd_tone_curve,
    apply_linear_capture_sharpen,
    apply_linear_tone_recovery_and_dehaze,
    apply_stock_channel_mix,
    bloom_halation_active,
    effective_clarity,
    rec2020_to_soft_srgb_linear,
)
from bromidelab.pipeline.runner import _orient_2d_or_3d, _sample_coarse_extent

__all__ = [
    "WaveletNREngine",
    "ExposureWBEngine",
    "ToneRecoveryEngine",
    "DehazeEngine",
    "SharpenEngine",
    "OpticsApplyEngine",
    "FilmSimEngine",
    "EncodeEngine",
    "build_tile_dag",
]


def _check_cancel(cancel: CancelToken | None, stage: str) -> None:
    if cancel is not None:
        cancel.raise_if_cancelled(stage)


def _emit_progress(ctx: TileCtx, pct: float, stage: str) -> None:
    if ctx.on_progress is not None:
        try:
            ctx.on_progress(float(pct), stage)
        except Exception:
            pass


def _add_stage_ms(ctx: TileCtx, domain: str, elapsed_ms: float) -> None:
    ctx.stage_ms[domain] = ctx.stage_ms.get(domain, 0.0) + elapsed_ms


class WaveletNREngine:
    """OIDN base + opponent wavelet denoising with post_dn and oidn_base LRU reuse."""

    engine_id = "wavelet_nr"
    domain = "denoise"
    checkpoint: CheckpointName = "post_dn"
    deps: tuple[str, ...] = ()

    def is_active(self, edits: EditParams, ctx: TileCtx) -> bool:
        return edits.chroma_nr > 1e-3 or edits.luma_nr > 1e-3

    def backend(self, ctx: TileCtx) -> BackendName:
        return "cpu"

    def run(self, frame: FrameRef, edits: EditParams, ctx: TileCtx) -> FrameRef:
        from bromidelab.pipeline.tile_engine import OIDN_TILE_HALO

        t0 = time.perf_counter()
        _check_cancel(ctx.cancel, "denoise")
        _emit_progress(ctx, 0.30, "denoise")

        tile = ctx.job.tile
        assert tile is not None
        expected_s_shape = (ctx.sy1 - ctx.sy0, ctx.sx1 - ctx.sx0, 3)
        ox0 = max(0, ctx.sx0 - OIDN_TILE_HALO)
        oy0 = max(0, ctx.sy0 - OIDN_TILE_HALO)
        ox1 = min(ctx.w, ctx.sx1 + OIDN_TILE_HALO)
        oy1 = min(ctx.h, ctx.sy1 + OIDN_TILE_HALO)
        expected_o_shape = (oy1 - oy0, ox1 - ox0, 3)

        oidn_key = (
            ctx.job.photo_id,
            ctx.src_fp_token,
            int(tile.level),
            bool(edits.flip_h),
            ctx.norm_rot90,
            int(tile.tile_size),
            int(tile.tx),
            int(tile.ty),
        )
        dn_key = oidn_key + (
            round(float(edits.chroma_nr), 2),
            round(float(edits.luma_nr), 2),
        )

        tile_cache = ctx.tile_cache
        dn_cached = (
            tile_cache.get_dn(dn_key, expected_shape=expected_s_shape)
            if tile_cache is not None
            else None
        )
        if dn_cached is not None:
            dn_s = dn_cached
        else:
            active_denoiser = ctx.denoiser
            run_oidn_only = getattr(active_denoiser, "run_oidn_only", None)
            apply_wavelets = getattr(active_denoiser, "apply_wavelets", None)
            can_split = callable(run_oidn_only) and callable(apply_wavelets)

            oidn_pad = (
                tile_cache.get_oidn(oidn_key, expected_shape=expected_o_shape)
                if (tile_cache is not None and can_split)
                else None
            )
            if oidn_pad is None and tile_cache is not None and can_split:
                full_oidn = tile_cache.get_full_oidn(
                    ctx.job.photo_id, ctx.src_fp_token, int(tile.level)
                )
                if full_oidn is not None:
                    oriented_oidn = _orient_2d_or_3d(
                        full_oidn, edits.flip_h, ctx.norm_rot90
                    )
                    if oriented_oidn.shape == (ctx.h, ctx.w, 3):
                        oidn_pad = np.ascontiguousarray(
                            oriented_oidn[oy0:oy1, ox0:ox1], dtype=np.float32
                        )
            pad_patch = np.ascontiguousarray(
                ctx.frame[oy0:oy1, ox0:ox1], dtype=np.float32
            )

            if can_split and oidn_pad is not None:
                dn_pad = apply_wavelets(
                    pad_patch,
                    oidn_pad,
                    chroma_nr=edits.chroma_nr,
                    luma_nr=edits.luma_nr,
                    noise_sigma=ctx.noise_sigma,
                    is_proxy=ctx.is_proxy,
                    compute=ctx.job.compute,
                    wgpu_backend=ctx.render_backend,
                    chroma_sigmas=ctx.chroma_sigmas,
                    cancel=ctx.cancel,
                )
            else:
                if can_split:
                    oidn_pad = run_oidn_only(
                        pad_patch,
                        is_proxy=ctx.is_proxy,
                        compute=ctx.job.compute,
                        cancel=ctx.cancel,
                    )

                if can_split and oidn_pad is not None:
                    if tile_cache is not None:
                        oidn_pad = tile_cache.put_oidn(oidn_key, oidn_pad)
                    dn_pad = apply_wavelets(
                        pad_patch,
                        oidn_pad,
                        chroma_nr=edits.chroma_nr,
                        luma_nr=edits.luma_nr,
                        noise_sigma=ctx.noise_sigma,
                        is_proxy=ctx.is_proxy,
                        compute=ctx.job.compute,
                        wgpu_backend=ctx.render_backend,
                        chroma_sigmas=ctx.chroma_sigmas,
                        cancel=ctx.cancel,
                    )
                elif can_split:
                    fallback = getattr(active_denoiser, "_fallback", None)
                    if fallback is not None:
                        dn_pad = fallback.denoise(
                            pad_patch,
                            chroma_nr=edits.chroma_nr,
                            luma_nr=edits.luma_nr,
                            noise_sigma=ctx.noise_sigma,
                            is_proxy=ctx.is_proxy,
                            compute=ctx.job.compute,
                            chroma_sigmas=ctx.chroma_sigmas,
                            cancel=ctx.cancel,
                        )
                    else:
                        dn_pad = active_denoiser.denoise(
                            pad_patch,
                            chroma_nr=edits.chroma_nr,
                            luma_nr=edits.luma_nr,
                            noise_sigma=ctx.noise_sigma,
                            is_proxy=ctx.is_proxy,
                            compute=ctx.job.compute,
                            chroma_sigmas=ctx.chroma_sigmas,
                            wgpu_backend=ctx.render_backend,
                            cancel=ctx.cancel,
                        )
                else:
                    dn_pad = active_denoiser.denoise(
                        pad_patch,
                        chroma_nr=edits.chroma_nr,
                        luma_nr=edits.luma_nr,
                        noise_sigma=ctx.noise_sigma,
                        is_proxy=ctx.is_proxy,
                        compute=ctx.job.compute,
                        wgpu_backend=ctx.render_backend,
                        cancel=ctx.cancel,
                    )

            dn_s = np.ascontiguousarray(
                dn_pad[ctx.sy0 - oy0 : ctx.sy1 - oy0, ctx.sx0 - ox0 : ctx.sx1 - ox0],
                dtype=np.float32,
            )
            if tile_cache is not None:
                dn_s = tile_cache.put_dn(dn_key, dn_s)

        _add_stage_ms(ctx, self.domain, (time.perf_counter() - t0) * 1000.0)
        return FrameRef(location="cpu", data=dn_s, shape=dn_s.shape, stage=self.engine_id)


class ExposureWBEngine:
    """Linear EV exposure and luminance-preserving WB/tint gain multiply."""

    engine_id = "exposure_wb"
    domain = "tone_color"
    checkpoint: CheckpointName = "none"
    deps: tuple[str, ...] = ("wavelet_nr",)

    def is_active(self, edits: EditParams, ctx: TileCtx) -> bool:
        g = ctx.wb_gains
        return (
            abs(float(g[0]) - 1.0) > 1e-6
            or abs(float(g[1]) - 1.0) > 1e-6
            or abs(float(g[2]) - 1.0) > 1e-6
        )

    def backend(self, ctx: TileCtx) -> BackendName:
        return "cpu"

    def run(self, frame: FrameRef, edits: EditParams, ctx: TileCtx) -> FrameRef:
        t0 = time.perf_counter()
        _check_cancel(ctx.cancel, "tone_color")
        _emit_progress(ctx, 0.48, "tone_color")
        out = frame.data * ctx.wb_gains
        _add_stage_ms(ctx, self.domain, (time.perf_counter() - t0) * 1000.0)
        return FrameRef(location="cpu", data=out, shape=out.shape, stage=self.engine_id)


class ToneRecoveryEngine:
    """Scene-referred Highlights/Shadows/Whites recovery (pruned when all zero)."""

    engine_id = "tone_recovery"
    domain = "tone_color"
    checkpoint: CheckpointName = "none"
    deps: tuple[str, ...] = ("exposure_wb",)

    def is_active(self, edits: EditParams, ctx: TileCtx) -> bool:
        eff_hi = edits.highlights
        eff_sh = edits.shadows + 32.0 * ctx.mod_w
        eff_wh = edits.whites - 14.0 * ctx.mod_w
        return abs(eff_hi) > 1e-3 or abs(eff_sh) > 1e-3 or abs(eff_wh) > 1e-3

    def backend(self, ctx: TileCtx) -> BackendName:
        return "cpu"

    def run(self, frame: FrameRef, edits: EditParams, ctx: TileCtx) -> FrameRef:
        t0 = time.perf_counter()
        _check_cancel(ctx.cancel, "tone_color")
        out = apply_linear_tone_recovery_and_dehaze(
            frame.data,
            edits,
            spec=ctx.spec,
            apply_recovery=True,
            apply_dehaze=False,
        )
        _add_stage_ms(ctx, self.domain, (time.perf_counter() - t0) * 1000.0)
        return FrameRef(location="cpu", data=out, shape=out.shape, stage=self.engine_id)


class DehazeEngine:
    """Atmospheric dark-channel dehaze / mist (samples veil/t only when active)."""

    engine_id = "dehaze"
    domain = "tone_color"
    checkpoint: CheckpointName = "none"
    deps: tuple[str, ...] = ("tone_recovery",)

    def is_active(self, edits: EditParams, ctx: TileCtx) -> bool:
        return abs(edits.dehaze) > 1e-3

    def backend(self, ctx: TileCtx) -> BackendName:
        return "cpu"

    def run(self, frame: FrameRef, edits: EditParams, ctx: TileCtx) -> FrameRef:
        t0 = time.perf_counter()
        _check_cancel(ctx.cancel, "tone_color")
        norm_box = (
            float(ctx.sx0) / float(ctx.w),
            float(ctx.sy0) / float(ctx.h),
            float(ctx.sx1) / float(ctx.w),
            float(ctx.sy1) / float(ctx.h),
        )
        target_h = ctx.sy1 - ctx.sy0
        target_w = ctx.sx1 - ctx.sx0
        veil_patch = _sample_coarse_extent(
            ctx.veil_oriented, norm_box=norm_box, target_h=target_h, target_w=target_w
        )
        t_patch = _sample_coarse_extent(
            ctx.t_oriented, norm_box=norm_box, target_h=target_h, target_w=target_w
        )
        out = apply_linear_tone_recovery_and_dehaze(
            frame.data,
            edits,
            spec=ctx.spec,
            veil_patch=veil_patch,
            t_patch=t_patch,
            veil_scale=ctx.veil_scale,
            apply_recovery=False,
            apply_dehaze=True,
        )
        _add_stage_ms(ctx, self.domain, (time.perf_counter() - t0) * 1000.0)
        return FrameRef(location="cpu", data=out, shape=out.shape, stage=self.engine_id)


class SharpenEngine:
    """Linear capture sharpening + mandatory SHARP_HALO trim and lin_core checkpoint."""

    engine_id = "sharpen"
    domain = "optics"
    checkpoint: CheckpointName = "lin_core"
    deps: tuple[str, ...] = ("dehaze",)

    def is_active(self, edits: EditParams, ctx: TileCtx) -> bool:
        # Always active so SHARP_HALO is trimmed and lin_core is strictly (th, tw, 3).
        return True

    def backend(self, ctx: TileCtx) -> BackendName:
        return "cpu"

    def run(self, frame: FrameRef, edits: EditParams, ctx: TileCtx) -> FrameRef:
        t0 = time.perf_counter()
        _check_cancel(ctx.cancel, "optics")
        _emit_progress(ctx, 0.62, "optics")

        patch = frame.data
        if float(edits.sharpening) / 100.0 > 1e-3:
            patch = apply_linear_capture_sharpen(
                patch,
                edits.sharpening,
                is_proxy=ctx.is_proxy,
                film_base_w=ctx.mod_w,
                noise_sigma=ctx.noise_sigma,
                fast_mode=True,
                spec=ctx.spec,
            )

        lin_core = np.ascontiguousarray(
            patch[ctx.cy0 : ctx.cy0 + ctx.th, ctx.cx0 : ctx.cx0 + ctx.tw],
            dtype=np.float32,
        )
        if ctx.tile_cache is not None and ctx.lin_core_key:
            lin_core = ctx.tile_cache.put_lin_core(ctx.lin_core_key, lin_core)

        _add_stage_ms(ctx, self.domain, (time.perf_counter() - t0) * 1000.0)
        return FrameRef(
            location="cpu", data=lin_core, shape=lin_core.shape, stage=self.engine_id
        )


class OpticsApplyEngine:
    """Apply coarse single-flight bloom/halation delta and store post_optics checkpoint."""

    engine_id = "optics_apply"
    domain = "optics"
    checkpoint: CheckpointName = "post_optics"
    deps: tuple[str, ...] = ("sharpen",)

    def is_active(self, edits: EditParams, ctx: TileCtx) -> bool:
        return bloom_halation_active(edits)

    def backend(self, ctx: TileCtx) -> BackendName:
        return "cpu"

    def run(self, frame: FrameRef, edits: EditParams, ctx: TileCtx) -> FrameRef:
        from bromidelab.pipeline.tile_engine import _sample_bh_delta

        t0 = time.perf_counter()
        _check_cancel(ctx.cancel, "optics")
        tile = ctx.job.tile
        assert tile is not None
        delta_tile = _sample_bh_delta(
            ctx.frame,
            photo_id=ctx.job.photo_id,
            src_fp_token=ctx.src_fp_token,
            level=tile.level,
            edits=edits,
            spec=ctx.spec,
            wb_gains=ctx.wb_gains,
            veil_oriented=ctx.veil_oriented,
            t_oriented=ctx.t_oriented,
            veil_scale=ctx.veil_scale,
            x0=ctx.x0,
            y0=ctx.y0,
            x1=ctx.x1,
            y1=ctx.y1,
            tile_cache=ctx.tile_cache,
        )
        post_optics = np.maximum(frame.data + delta_tile, np.float32(0.0))
        if ctx.tile_cache is not None and ctx.post_optics_key:
            post_optics = ctx.tile_cache.put_post_optics(
                ctx.post_optics_key, post_optics
            )

        _add_stage_ms(ctx, self.domain, (time.perf_counter() - t0) * 1000.0)
        return FrameRef(
            location="cpu",
            data=post_optics,
            shape=post_optics.shape,
            stage=self.engine_id,
        )


class FilmSimEngine:
    """Photochemical film simulation (fused 1D/3D LUT fast path or exact clarity path)."""

    engine_id = "film_sim"
    domain = "film_sim"
    checkpoint: CheckpointName = "none"
    deps: tuple[str, ...] = ("optics_apply",)

    def is_active(self, edits: EditParams, ctx: TileCtx) -> bool:
        return True

    def backend(self, ctx: TileCtx) -> BackendName:
        return "cpu"

    def run(self, frame: FrameRef, edits: EditParams, ctx: TileCtx) -> FrameRef:
        t0 = time.perf_counter()
        _check_cancel(ctx.cancel, "film_sim")
        _emit_progress(ctx, 0.78, "film_sim")

        lin_core = frame.data
        eff_clar = effective_clarity(edits, ctx.spec)
        if abs(eff_clar) < 1e-3:
            tile_u8 = fast_film_sim(lin_core, ctx.spec, edits, film_base_w=ctx.mod_w)
        elif ctx.spec.engine == "physics":
            # Match tile_film_island.wgsl direct Rec.2020 33^3 physics LUT + post-LUT clarity.
            from bromidelab.pipeline.fast_lut import _LUT_MAX_LIN, _SHAPER_HALF, _trilinear_sample_bgr, get_float_luts
            from bromidelab.pipeline.kernels import _smoothstep, compute_film_base_gpu_params
            from bromidelab.pipeline.tile_engine import _sample_clarity_coarse_tile

            tile = ctx.job.tile
            assert tile is not None
            luma_blur, _, _ = _sample_clarity_coarse_tile(
                ctx.frame,
                photo_id=ctx.job.photo_id,
                src_fp_token=ctx.src_fp_token,
                level=tile.level,
                edits=edits,
                spec=ctx.spec,
                mod_w=ctx.mod_w,
                wb_gains=ctx.wb_gains,
                veil_oriented=ctx.veil_oriented,
                t_oriented=ctx.t_oriented,
                veil_scale=ctx.veil_scale,
                x0=ctx.x0,
                y0=ctx.y0,
                x1=ctx.x1,
                y1=ctx.y1,
                tile_cache=ctx.tile_cache,
            )
            _, lut3d_f32 = get_float_luts(ctx.spec, edits, ctx.mod_w)
            pos = np.clip(
                np.nan_to_num(lin_core, nan=0.0, posinf=32.0, neginf=0.0),
                np.float32(0.0),
                _LUT_MAX_LIN,
            )
            u = np.sqrt(pos / (pos + _SHAPER_HALF))
            graded = _trilinear_sample_bgr(lut3d_f32, u)
            luma = (
                np.float32(0.2126) * graded[..., 0]
                + np.float32(0.7152) * graded[..., 1]
                + np.float32(0.0722) * graded[..., 2]
            )
            w_mid = np.float32(4.0) * luma * (np.float32(1.0) - luma)
            if ctx.mod_w > 1e-4 and edits.clarity >= 0.0:
                fb = compute_film_base_gpu_params(
                    ctx.spec, edits, film_base_w=ctx.mod_w, noise_sigma=ctx.noise_sigma
                )
                w_mid = w_mid * (
                    np.float32(1.0 - ctx.mod_w)
                    + np.float32(ctx.mod_w)
                    * _smoothstep(fb["clarity_shadow_edge0"], fb["clarity_shadow_edge1"], luma)
                )
            clarity_amt = np.float32(eff_clar / 100.0 * 0.55)
            luma_out = np.clip(luma + clarity_amt * w_mid * (luma - luma_blur), 0.0, 1.0)
            ratio = luma_out / np.maximum(luma, np.float32(1e-4))
            graded = np.clip(graded * ratio[..., None], 0.0, 1.0)
            tile_u8 = np.ascontiguousarray(
                np.clip(graded * np.float32(255.0) + np.float32(0.5), 0.0, 255.0),
                dtype=np.uint8,
            )
        else:
            from bromidelab.pipeline.tile_engine import _sample_clarity_coarse_tile

            tile = ctx.job.tile
            assert tile is not None
            clarity_coarse = _sample_clarity_coarse_tile(
                ctx.frame,
                photo_id=ctx.job.photo_id,
                src_fp_token=ctx.src_fp_token,
                level=tile.level,
                edits=edits,
                spec=ctx.spec,
                mod_w=ctx.mod_w,
                wb_gains=ctx.wb_gains,
                veil_oriented=ctx.veil_oriented,
                t_oriented=ctx.t_oriented,
                veil_scale=ctx.veil_scale,
                x0=ctx.x0,
                y0=ctx.y0,
                x1=ctx.x1,
                y1=ctx.y1,
                tile_cache=ctx.tile_cache,
            )
            from bromidelab.models import get_scanner_spec, resolve_scanner_id
            from bromidelab.pipeline.fast_lut import (
                apply_legacy_scanner_curve,
                apply_legacy_scanner_tint,
                apply_legacy_scanner_tone,
            )

            sc = get_scanner_spec(resolve_scanner_id(ctx.spec, edits.scanner_id))
            srgb_lin = apply_stock_channel_mix(
                rec2020_to_soft_srgb_linear(lin_core), ctx.spec, edits.stock_strength
            )
            srgb_curve = apply_legacy_scanner_curve(srgb_lin, ctx.spec, edits, ctx.mod_w, sc)
            srgb_toned = apply_display_tone_presence(
                srgb_curve,
                edits,
                clarity_coarse=clarity_coarse,
                strip_y0=0,
                spec=ctx.spec,
            )
            srgb_toned = apply_legacy_scanner_tone(srgb_toned, sc)
            srgb_graded = apply_color_and_grading(srgb_toned, ctx.spec, edits)
            srgb_graded = apply_legacy_scanner_tint(srgb_graded, sc, ctx.spec.is_monochrome)
            tile_u8 = np.clip(
                srgb_graded * np.float32(255.0) + np.float32(0.5),
                0.0,
                255.0,
            ).astype(np.uint8)

        _add_stage_ms(ctx, self.domain, (time.perf_counter() - t0) * 1000.0)
        return FrameRef(
            location="cpu", data=tile_u8, shape=tile_u8.shape, stage=self.engine_id
        )


class EncodeEngine:
    """Encode uint8 RGB tile through the configured CodecPort."""

    engine_id = "encode"
    domain = "encode"
    checkpoint: CheckpointName = "none"
    deps: tuple[str, ...] = ("film_sim",)

    def is_active(self, edits: EditParams, ctx: TileCtx) -> bool:
        return True

    def backend(self, ctx: TileCtx) -> BackendName:
        return "cpu"

    def run(self, frame: FrameRef, edits: EditParams, ctx: TileCtx) -> FrameRef:
        t0 = time.perf_counter()
        _check_cancel(ctx.cancel, "encode")
        _emit_progress(ctx, 0.94, "encode")
        encoded_bytes, mime, enc_w, enc_h = ctx.codec.encode(
            frame.data,
            fmt=ctx.job.fmt,
            quality=ctx.job.fmt_quality,
            exif_bytes=None,
            max_edge=None,
        )
        _add_stage_ms(ctx, self.domain, (time.perf_counter() - t0) * 1000.0)
        return FrameRef(
            location="cpu",
            data=(encoded_bytes, mime, enc_w, enc_h),
            shape=(enc_h, enc_w, 3),
            stage=self.engine_id,
        )


def build_tile_dag() -> tuple[RenderEngine, ...]:
    """Return the static 8-engine tile render DAG in exact optical order."""
    return (
        WaveletNREngine(),
        ExposureWBEngine(),
        ToneRecoveryEngine(),
        DehazeEngine(),
        SharpenEngine(),
        OpticsApplyEngine(),
        FilmSimEngine(),
        EncodeEngine(),
    )
