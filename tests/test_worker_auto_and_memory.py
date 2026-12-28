"""Focused tests for hardware cache budget, GPU auto-promotion, wavelet forwarding, and LiveWorker memory hygiene."""

from __future__ import annotations

import io
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from bromidelab.adapters.base_cache import BaseFrameDiskCache
from bromidelab.adapters.codec import PillowCodec
from bromidelab.adapters.denoiser import NoopDenoiser
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.contracts import (
    ComputeProfile,
    JobSpec,
    RoiSpec,
    SceneTelemetry,
    SourceFingerprint,
    TileSpec,
)
from bromidelab.hardware import compute_hardware_profile
from bromidelab.models import EditParams, get_stock_spec
from bromidelab.pipeline.context import DecodedSource, FullFrameAnalysis
from bromidelab.pipeline.dag import FrameRef, TileCtx
from bromidelab.pipeline.engines import WaveletNREngine
from bromidelab.pipeline.runner import decode_source, render_job
from bromidelab.workers.live_worker import LiveWorkerApp, _rss_mb


def _make_synthetic_frame(w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / float(max(1, w - 1))
    ny = yy / float(max(1, h - 1))
    base = 0.05 + 0.65 * (0.6 * nx + 0.4 * ny)
    checker = (((xx // 20).astype(np.int32) + (yy // 20).astype(np.int32)) & 1).astype(np.float32)
    fine = 0.05 * (checker - 0.5) + 0.08 * np.sin(nx * 24.0) * np.cos(ny * 18.0)
    img = np.stack(
        [
            np.clip(base * 1.1 + fine, 0.005, 1.8),
            np.clip(base * 0.96 + fine * 0.8, 0.005, 1.8),
            np.clip(base * 0.84 - fine * 0.4 + 0.1 * ny, 0.005, 1.8),
        ],
        axis=-1,
    ).astype(np.float32)
    img += rng.normal(0.0, 0.002, size=img.shape).astype(np.float32)
    return np.clip(img, 0.001, 2.0)


def _make_decoded_and_analysis(w: int = 384, h: int = 256) -> tuple[DecodedSource, FullFrameAnalysis]:
    arr = _make_synthetic_frame(w, h)
    decoded = DecodedSource(
        linear_rec2020=arr,
        width=w,
        height=h,
        native_width=w,
        native_height=h,
        exif_bytes=None,
        exif_summary="test",
    )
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
        noise_sigma=0.004,
    )
    analysis = FullFrameAnalysis(
        telemetry=telemetry,
        noise_sigma=0.004,
        dehaze_veil=np.full((32, 48), 0.01, dtype=np.float32),
        dehaze_t_coarse=np.full((32, 48), 0.95, dtype=np.float32),
        orig_w=w,
        orig_h=h,
    )
    return decoded, analysis


def _make_job(
    *,
    kind: str = "preview",
    edits: EditParams | None = None,
    compute: ComputeProfile | None = None,
    quality_edge: int = 256,
    max_edge: int | None = None,
    apply_crop: bool = True,
    roi: RoiSpec | None = None,
    tile: TileSpec | None = None,
    photo_id: str = "p1",
) -> JobSpec:
    return JobSpec(
        job_id=f"job-{kind}",
        kind=kind,  # type: ignore[arg-type]
        lane="interactive",
        project_id="proj1",
        photo_id=photo_id,
        photo_name="test.dng",
        source_path="/tmp/test.dng",
        source_fp=SourceFingerprint(size_bytes=123, mtime_ns=456),
        cache_key=f"ck-{kind}",
        artifact_path="/tmp/out.jpg",
        worker_epoch=1,
        session_epoch=1,
        photo_rev=1,
        edits=edits or EditParams(),
        quality_edge=quality_edge,
        max_edge=max_edge,
        apply_crop=apply_crop,
        roi=roi,
        tile=tile,
        compute=compute or ComputeProfile(device="auto", render_backend="auto"),
        fmt="png",
    )


def _decode_rgb(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return float("inf")
    return 10.0 * math.log10((255.0 * 255.0) / mse)


class TestHardwareBudget(unittest.TestCase):
    def test_16gb_cache_budget_under_6_5gb(self) -> None:
        prof = compute_hardware_profile(cpu_cores=8, total_ram_gb=16.0)
        self.assertEqual(prof.max_full_frames, 4)
        self.assertEqual(prof.max_half_frames, 8)
        byte_caches = (
            prof.full_oidn_max_bytes
            + prof.oidn_tile_max_bytes
            + prof.dn_tile_max_bytes
            + prof.lin_core_max_bytes
            + prof.post_optics_max_bytes
        )
        # Estimate 24MP float32 frame sizes: full=288 MB, half=72 MB.
        frame_bytes = prof.max_full_frames * 288_000_000 + prof.max_half_frames * 72_000_000
        total_bytes = byte_caches + frame_bytes
        self.assertLessEqual(total_bytes, 6_500_000_000)
        # 61 MP (9504x6336) float32 RGB L0 + L1 must fit without thrashing warm_base.
        l0_bytes = 9504 * 6336 * 3 * 4
        l1_bytes = (9504 >> 1) * (6336 >> 1) * 3 * 4
        self.assertLessEqual(l0_bytes + l1_bytes, prof.full_oidn_max_bytes)

    def test_32gb_stays_generous(self) -> None:
        prof = compute_hardware_profile(cpu_cores=10, total_ram_gb=32.0)
        self.assertGreaterEqual(prof.max_full_frames, 8)
        self.assertGreater(prof.full_oidn_max_bytes, 3_000_000_000)


class TestWaveletNREngineForwarding(unittest.TestCase):
    def _make_ctx(self, denoiser: object, backend: object, tile_cache: object | None = None) -> TileCtx:
        edits = EditParams(chroma_nr=40.0, luma_nr=10.0)
        job = _make_job(
            kind="tile",
            edits=edits,
            compute=ComputeProfile(device="metal", render_backend="wgpu"),
            tile=TileSpec(level=0, tile_size=128, tx=0, ty=0),
        )
        frame = np.full((64, 64, 3), 0.2, dtype=np.float32)
        return TileCtx(
            job=job,
            spec=get_stock_spec(edits.stock_id),
            mod_w=0.0,
            noise_sigma=0.004,
            is_proxy=False,
            frame=frame,
            h=64,
            w=64,
            x0=0,
            y0=0,
            x1=64,
            y1=64,
            sx0=0,
            sy0=0,
            sx1=64,
            sy1=64,
            cx0=0,
            cy0=0,
            th=64,
            tw=64,
            norm_rot90=0,
            src_fp_token="fp",
            wb_gains=np.ones(3, dtype=np.float32),
            veil_oriented=None,
            t_oriented=None,
            veil_scale=1.0,
            tile_cache=tile_cache,
            denoiser=denoiser,
            codec=PillowCodec(),
            cancel=None,
            on_progress=None,
            render_backend=backend,
        )

    def test_forwards_compute_and_backend_to_apply_wavelets(self) -> None:
        calls: list[dict] = []

        class _SplitDenoiser:
            def run_oidn_only(self, pad_patch, **kwargs):
                return pad_patch.copy()

            def apply_wavelets(self, raw_lin, oidn_lin, **kwargs):
                calls.append(kwargs)
                return oidn_lin.copy()

            def denoise(self, linear, **kwargs):
                raise AssertionError("should use split path")

        sentinel_backend = object()
        ctx = self._make_ctx(_SplitDenoiser(), sentinel_backend)
        eng = WaveletNREngine()
        eng.run(FrameRef("cpu", ctx.frame, ctx.frame.shape), ctx.job.edits, ctx)

        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["compute"], ctx.job.compute)
        self.assertIs(calls[0]["wgpu_backend"], sentinel_backend)

    def test_forwards_compute_and_backend_to_cached_oidn_apply_wavelets(self) -> None:
        calls: list[dict] = []

        class _FakeTileCache:
            def get_dn(self, key, expected_shape=None):
                return None

            def get_oidn(self, key, expected_shape=None):
                return np.full(expected_shape, 0.2, dtype=np.float32)

            def put_dn(self, key, arr):
                return arr

        class _SplitDenoiser:
            def run_oidn_only(self, pad_patch, **kwargs):
                raise AssertionError("oidn should come from cache")

            def apply_wavelets(self, raw_lin, oidn_lin, **kwargs):
                calls.append(kwargs)
                return oidn_lin.copy()

        sentinel_backend = object()
        ctx = self._make_ctx(_SplitDenoiser(), sentinel_backend, tile_cache=_FakeTileCache())
        WaveletNREngine().run(FrameRef("cpu", ctx.frame, ctx.frame.shape), ctx.job.edits, ctx)

        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["compute"], ctx.job.compute)
        self.assertIs(calls[0]["wgpu_backend"], sentinel_backend)

    def test_forwards_compute_and_backend_to_denoise_fallback(self) -> None:
        calls: list[dict] = []

        class _NonSplitDenoiser:
            def denoise(self, linear, **kwargs):
                calls.append(kwargs)
                return linear.copy()

        sentinel_backend = object()
        ctx = self._make_ctx(_NonSplitDenoiser(), sentinel_backend)
        WaveletNREngine().run(FrameRef("cpu", ctx.frame, ctx.frame.shape), ctx.job.edits, ctx)

        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["compute"], ctx.job.compute)
        self.assertIs(calls[0]["wgpu_backend"], sentinel_backend)


class TestRunnerAutoPromotion(unittest.TestCase):
    def test_decode_source_promotes_auto_with_backend(self) -> None:
        sentinel = object()
        with mock.patch("bromidelab.pipeline.runner.decode_image") as m_dec:
            decode_source(
                "/tmp/a.dng",
                compute=ComputeProfile(device="auto", render_backend="auto"),
                wgpu_backend=sentinel,
            )
            self.assertTrue(m_dec.call_args.kwargs["use_gpu_demosaic"])
            self.assertIs(m_dec.call_args.kwargs["wgpu_backend"], sentinel)

    def test_render_job_promotes_auto_and_routes_non_export_kinds(self) -> None:
        decoded, analysis = _make_decoded_and_analysis()
        sentinel_backend = object()
        seen_jobs: list[JobSpec] = []

        def _fake_export_gpu(job, **kwargs):
            seen_jobs.append(job)
            return None  # trigger fallback path without needing real GPU

        with mock.patch("bromidelab.pipeline.export_gpu.render_export_gpu", side_effect=_fake_export_gpu):
            with self.assertLogs("bromidelab.runner", level="WARNING"):
                for kind in (
                    "export",
                    "preview",
                    "original_preview",
                    "switching_preview",
                    "preview_uncropped",
                    "roi",
                ):
                    roi = RoiSpec(x0=0.1, y0=0.1, x1=0.6, y1=0.6, max_edge=300) if kind == "roi" else None
                    edits = EditParams(exposure_ev=1.2, contrast=20.0, crop_w=0.8, crop_h=0.8)
                    job = _make_job(
                        kind=kind,
                        edits=edits,
                        compute=ComputeProfile(device="auto", render_backend="auto"),
                        quality_edge=240,
                        roi=roi,
                    )
                    render_job(
                        job,
                        decoded=decoded,
                        analysis=analysis,
                        denoiser=NoopDenoiser(),
                        wgpu_backend=sentinel_backend,
                    )

        self.assertEqual(len(seen_jobs), 6)
        for j in seen_jobs:
            self.assertEqual(j.compute.render_backend, "wgpu")
        by_kind = {j.kind: j for j in seen_jobs}
        self.assertEqual(by_kind["preview"].max_edge, 240)
        self.assertEqual(by_kind["roi"].max_edge, 300)
        self.assertFalse(by_kind["preview_uncropped"].apply_crop)
        self.assertEqual(by_kind["original_preview"].edits.exposure_ev, 0.0)
        self.assertEqual(by_kind["original_preview"].edits.crop_w, 0.8)

    def test_gpu_preview_and_film_base_parity_vs_cpu(self) -> None:
        backend = WgpuRenderBackend()
        if not backend.is_available():
            self.skipTest("wgpu backend unavailable")
        try:
            decoded, analysis = _make_decoded_and_analysis(384, 256)
            cases = [
                ("preview_default", "preview", EditParams(stock_id="kodak_portra_400", contrast=15.0, sharpening=25.0), None),
                ("preview_clarity", "preview", EditParams(stock_id="kodak_portra_400", clarity=40.0, film_mode="film_base", bloom=20.0), None),
                ("preview_uncropped", "preview_uncropped", EditParams(crop_x=0.1, crop_y=0.1, crop_w=0.7, crop_h=0.7), None),
                ("original_preview", "original_preview", EditParams(exposure_ev=1.5, saturation=40.0, crop_w=0.8, crop_h=0.8), None),
                ("roi_clarity", "roi", EditParams(clarity=35.0, film_mode="film_base", rotate_deg=3.0), RoiSpec(x0=0.15, y0=0.15, x1=0.75, y1=0.75, max_edge=256)),
            ]
            for name, kind, edits, roi in cases:
                cpu_job = _make_job(
                    kind=kind,
                    edits=edits,
                    compute=ComputeProfile(device="cpu", render_backend="cpu"),
                    quality_edge=256,
                    roi=roi,
                )
                gpu_job = cpu_job.model_copy(
                    update={"compute": ComputeProfile(device="auto", render_backend="auto")}
                )
                cpu_out = render_job(
                    cpu_job, decoded=decoded, analysis=analysis, denoiser=NoopDenoiser()
                )
                gpu_out = render_job(
                    gpu_job,
                    decoded=decoded,
                    analysis=analysis,
                    denoiser=NoopDenoiser(),
                    wgpu_backend=backend,
                )
                self.assertEqual((gpu_out.width, gpu_out.height), (cpu_out.width, cpu_out.height), name)
                psnr = _psnr(_decode_rgb(cpu_out.encoded_bytes), _decode_rgb(gpu_out.encoded_bytes))
                print(f"[parity] {name}: {psnr:.2f} dB ({gpu_out.width}x{gpu_out.height})")
                self.assertGreaterEqual(psnr, 40.0, f"{name} PSNR too low: {psnr:.2f} dB")
        finally:
            backend.release_device()


class TestLiveWorkerAutoAndMemory(unittest.TestCase):
    def _make_worker(self, profile: ComputeProfile) -> LiveWorkerApp:
        return LiveWorkerApp(
            socket_path="/tmp/unused-live-worker.sock",
            worker_epoch=1,
            session_epoch=1,
            project_id="proj1",
            profile=profile,
            base_cache=BaseFrameDiskCache(enabled=False),
        )

    def test_resolve_backend_promotes_auto_and_passes_backend_on_preview(self) -> None:
        worker = self._make_worker(ComputeProfile(device="auto", render_backend="auto"))
        fake_backend = mock.Mock()
        fake_backend.is_available.return_value = True
        fake_backend.trim_other_photos = mock.Mock()
        worker._render_backend = fake_backend

        eff_prof, active_be = worker._resolve_backend_and_profile(worker._get_profile())
        self.assertEqual(eff_prof.render_backend, "wgpu")
        self.assertIs(active_be, fake_backend)

        decoded, analysis = _make_decoded_and_analysis(128, 96)
        worker._decode_image = mock.Mock(return_value=decoded)
        worker._analyze_full_frame = mock.Mock(return_value=analysis)
        captured: dict = {}

        def _fake_render_job(job, **kwargs):
            captured["job"] = job
            captured["kwargs"] = kwargs
            return mock.Mock(
                encoded_bytes=b"png",
                mime="image/png",
                width=128,
                height=96,
                telemetry=analysis.telemetry,
                actual_roi_box=None,
                full_crop_w=128,
                full_crop_h=96,
                native_dims=(128, 96),
            )

        worker._render_job = _fake_render_job
        worker._emit_result = mock.Mock()

        with tempfile.TemporaryDirectory() as td:
            job = _make_job(kind="preview", photo_id="photo-a").model_copy(
                update={"artifact_path": str(Path(td) / "out.png")}
            )
            cancel = worker._CancelToken()
            active = mock.Mock()
            worker._run_job_thread(job, active, cancel)

        self.assertEqual(captured["job"].compute.render_backend, "wgpu")
        self.assertIs(captured["kwargs"]["wgpu_backend"], fake_backend)

    def test_set_profile_cpu_releases_singleton_wavelets(self) -> None:
        worker = self._make_worker(ComputeProfile(device="auto", render_backend="auto"))
        fake_backend = mock.Mock()
        worker._render_backend = fake_backend
        with mock.patch("bromidelab.adapters.gpu_wavelets.release_gpu_wavelets") as m_rel:
            worker._set_profile(ComputeProfile(device="cpu", render_backend="cpu"))
            fake_backend.release_device.assert_called_once()
            m_rel.assert_called_once_with(None)

    def test_touch_active_photo_trims_to_two_recent(self) -> None:
        worker = self._make_worker(ComputeProfile(device="cpu", render_backend="cpu"))
        fake_backend = mock.Mock()
        worker._render_backend = fake_backend
        worker._touch_active_photo("p1")
        worker._touch_active_photo("p2")
        worker._touch_active_photo("p3")
        self.assertEqual(fake_backend.trim_other_photos.call_args.args[0], {"p2", "p3"})

    def test_background_prep_jobs_do_not_evict_active_photo(self) -> None:
        worker = self._make_worker(ComputeProfile(device="cpu", render_backend="cpu"))
        fake_backend = mock.Mock()
        worker._render_backend = fake_backend
        worker._touch_active_photo("active-1")
        fake_backend.trim_other_photos.reset_mock()

        decoded, analysis = _make_decoded_and_analysis(64, 48)
        worker._decode_image = mock.Mock(return_value=decoded)
        worker._analyze_full_frame = mock.Mock(return_value=analysis)
        worker._render_fast_thumb = mock.Mock(side_effect=RuntimeError("force fallback"))
        worker._render_job = mock.Mock(
            return_value=mock.Mock(
                encoded_bytes=b"png",
                mime="image/png",
                width=64,
                height=48,
                telemetry=None,
                actual_roi_box=None,
                full_crop_w=64,
                full_crop_h=48,
                native_dims=(64, 48),
            )
        )
        worker._emit_result = mock.Mock()
        worker._denoiser = mock.Mock()
        worker._denoiser.run_oidn_only = mock.Mock(return_value=decoded.linear_rec2020.copy())

        with tempfile.TemporaryDirectory() as td:
            for kind, pid in (
                ("thumb", "bg-thumb"),
                ("warm_base", "bg-warm-1"),
                ("warm_base", "bg-warm-2"),
                ("decode_info", "bg-info"),
            ):
                job = _make_job(kind=kind, photo_id=pid).model_copy(
                    update={"artifact_path": str(Path(td) / f"{pid}.png"), "lane": "prep"}
                )
                worker._run_job_thread(job, mock.Mock(), worker._CancelToken())

        self.assertEqual(list(worker._recent_photo_ids.keys()), ["active-1"])
        fake_backend.trim_other_photos.assert_not_called()

    def test_warm_base_inserts_l1_before_l0(self) -> None:
        worker = self._make_worker(ComputeProfile(device="cpu", render_backend="cpu"))
        decoded, analysis = _make_decoded_and_analysis(64, 48)
        worker._decode_image = mock.Mock(return_value=decoded)
        worker._analyze_full_frame = mock.Mock(return_value=analysis)
        worker._emit_result = mock.Mock()
        worker._denoiser = mock.Mock()
        worker._denoiser.run_oidn_only = mock.Mock(return_value=decoded.linear_rec2020.copy())

        insert_levels: list[int] = []
        orig_put = worker._tile_cache.put_full_oidn

        def _spy_put(photo_id: str, source_tok: str, level: int, arr: np.ndarray) -> None:
            insert_levels.append(level)
            return orig_put(photo_id, source_tok, level, arr)

        worker._tile_cache.put_full_oidn = _spy_put  # type: ignore[method-assign]
        job = _make_job(kind="warm_base", photo_id="warm-order").model_copy(
            update={"artifact_path": None, "lane": "prep"}
        )
        worker._run_job_thread(job, mock.Mock(), worker._CancelToken())
        self.assertEqual(insert_levels, [2, 1, 0])

    def test_rss_mb_reports_positive_current_rss(self) -> None:
        self.assertGreater(_rss_mb(), 0.0)


if __name__ == "__main__":
    unittest.main()
