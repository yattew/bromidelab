"""Tests for overlapped tiling, bounded circuit breaker, and safe release in gpu_wavelets/denoiser."""

from __future__ import annotations

import math
import threading
import unittest
from unittest import mock

import cv2
import numpy as np

from bromidelab.adapters import denoiser as denoiser_mod
from bromidelab.adapters import gpu_demosaic as gd
from bromidelab.adapters import gpu_wavelets as gw
from bromidelab.contracts import ComputeProfile


def _has_wgpu() -> bool:
    try:
        import wgpu  # type: ignore[import-not-found]

        return wgpu.gpu.request_adapter_sync(power_preference="high-performance") is not None
    except Exception:
        return False


def _psnr(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return float("inf")
    return 10.0 * math.log10((peak * peak) / mse)


def _seam_ratio(
    diff: np.ndarray,
    *,
    w: int,
    h: int,
    step_x: int,
    step_y: int,
) -> float:
    """Ratio of mean error at interior tile boundaries to mean error at interior non-boundaries."""
    abs_err = np.abs(diff)
    b_vals: list[np.ndarray] = []
    n_vals: list[np.ndarray] = []

    for cx in range(step_x, w, step_x):
        if 2 <= cx < w - 2:
            # Difference across vertical seam x=cx vs nearby interior step
            b_vals.append(abs_err[:, cx - 1 : cx + 1].ravel())
            if cx + 4 < w:
                n_vals.append(abs_err[:, cx + 2 : cx + 4].ravel())
    for cy in range(step_y, h, step_y):
        if 2 <= cy < h - 2:
            b_vals.append(abs_err[cy - 1 : cy + 1, :].ravel())
            if cy + 4 < h:
                n_vals.append(abs_err[cy + 2 : cy + 4, :].ravel())

    if not b_vals or not n_vals:
        return 1.0
    b_mean = float(np.mean(np.concatenate(b_vals)))
    n_mean = float(np.mean(np.concatenate(n_vals)))
    if n_mean < 1e-12:
        return 1.0 if b_mean < 1e-12 else float("inf")
    return b_mean / n_mean


def _make_synthetic_pair(h: int, w: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack(
        [
            0.15 + 0.55 * (xx / max(w - 1, 1)),
            0.12 + 0.45 * (yy / max(h - 1, 1)),
            0.18 + 0.35 * (0.5 + 0.5 * np.sin(xx * 0.03) * np.cos(yy * 0.025)),
        ],
        axis=-1,
    ).astype(np.float32)
    # Add sharp step edge across likely tile boundaries to stress Sobel & wavelets.
    base[:, w // 2 :, 0] += 0.18
    base[h // 2 :, :, 2] += 0.14
    chroma_noise = rng.normal(0.0, 0.03, size=(h, w, 3)).astype(np.float32)
    raw = np.clip(base + chroma_noise, 0.0, 64.0).astype(np.float32)
    oidn = np.clip(base + rng.normal(0.0, 0.004, size=(h, w, 3)).astype(np.float32), 0.0, 64.0).astype(np.float32)
    return raw, oidn


class _FakeBackend:
    def __init__(self, device: object, wgpu_mod: object) -> None:
        import threading

        self._lock = threading.Lock()
        self._device = device
        self._wgpu = wgpu_mod


class TestWaveletHaloAndTileMath(unittest.TestCase):
    def test_halo_exact_values_and_alignment(self) -> None:
        self.assertEqual(gw._wavelet_halo(is_proxy=True), 124)
        self.assertEqual(gw._wavelet_halo(is_proxy=False), 124)
        self.assertEqual(gw._wavelet_halo(is_proxy=True) % 4, 0)
        self.assertEqual(gw._wavelet_halo(is_proxy=False) % 4, 0)

    def test_tile_steps_respect_budget(self) -> None:
        halo = gw._wavelet_halo(is_proxy=False)
        # 50 MP simulated budget: 128 MB storage limit -> 8M pixels max tile
        max_px = 128_000_000 // 16
        steps = gw._compute_tile_steps(8192, 6144, max_px, halo)
        self.assertIsNotNone(steps)
        sx, sy = steps  # type: ignore[misc]
        self.assertGreaterEqual(sx, 32)
        self.assertGreaterEqual(sy, 32)
        self.assertEqual(sx % 4, 0)
        self.assertEqual(sy % 4, 0)
        # Worst-case tile size must stay within pixel budget
        self.assertLessEqual((sx + 2 * halo) * (sy + 2 * halo), max_px)

    def test_tile_steps_too_small_returns_none(self) -> None:
        halo = gw._wavelet_halo(is_proxy=False)
        self.assertIsNone(gw._compute_tile_steps(1024, 1024, 100 * 100, halo))

    def test_ram_threshold_aligned(self) -> None:
        self.assertEqual(gw._UNIFIED_MEM_THRESHOLD_GB, 16.5)


@unittest.skipUnless(_has_wgpu(), "No WebGPU adapter available")
class TestGpuWaveletsTilingParity(unittest.TestCase):
    def _run_parity_case(self, *, h: int, w: int, is_proxy: bool, limit_bytes: int) -> None:
        raw, oidn = _make_synthetic_pair(h, w, seed=123 if is_proxy else 456)
        runner = gw.WgpuChromaWavelets()
        try:
            # Untiled baseline on real GPU
            untiled = runner.apply(
                raw,
                oidn,
                chroma_s=0.75,
                luma_s=0.45,
                is_proxy=is_proxy,
                noise_sigma=0.02,
            )
            self.assertIsNotNone(untiled)
            assert untiled is not None

            # Force tiled execution by lowering buffer limits on the runner
            orig_storage = runner._max_storage_bytes
            orig_buffer = runner._max_buffer_bytes
            halo = gw._wavelet_halo(is_proxy)
            max_tile_pixels = limit_bytes // gw._BYTES_PER_PIXEL_AUX
            steps = gw._compute_tile_steps(w, h, max_tile_pixels, halo)
            self.assertIsNotNone(steps)
            step_x, step_y = steps  # type: ignore[misc]
            self.assertTrue(step_x < w or step_y < h, "Test limit must force multi-tile split")

            tile_calls: list[tuple[tuple[int, int, int], float, float]] = []
            orig_run_tile = runner._run_tile_locked

            def _spy_run_tile(raw_tile: np.ndarray, oidn_tile: np.ndarray, **kwargs: object):
                tile_calls.append((raw_tile.shape, float(kwargs["sig1"]), float(kwargs["sig2"])))
                return orig_run_tile(raw_tile, oidn_tile, **kwargs)

            try:
                runner._max_storage_bytes = limit_bytes
                runner._max_buffer_bytes = limit_bytes
                with mock.patch.object(runner, "_run_tile_locked", side_effect=_spy_run_tile):
                    tiled = runner.apply(
                        raw,
                        oidn,
                        chroma_s=0.75,
                        luma_s=0.45,
                        is_proxy=is_proxy,
                        noise_sigma=0.02,
                    )
            finally:
                runner._max_storage_bytes = orig_storage
                runner._max_buffer_bytes = orig_buffer

            self.assertIsNotNone(tiled)
            assert tiled is not None
            self.assertGreater(len(tile_calls), 1, "Expected multiple GPU tile executions")
            self.assertTrue(np.isfinite(tiled).all())

            # Every tile must receive identical full-frame chroma noise sigmas
            s1_set = {round(c[1], 12) for c in tile_calls}
            s2_set = {round(c[2], 12) for c in tile_calls}
            self.assertEqual(len(s1_set), 1, "Chroma sigma1 differed across tiles")
            self.assertEqual(len(s2_set), 1, "Chroma sigma2 differed across tiles")

            # Every tile buffer must respect the lowered byte limit
            for shape, _, _ in tile_calls:
                th, tw, _ = shape
                self.assertLessEqual(max(tw * th * 12, tw * th * 16), limit_bytes)

            diff_gpu = tiled - untiled
            psnr_gpu = _psnr(tiled, untiled, peak=float(max(raw.max(), 1.0)))
            max_diff_gpu = float(np.max(np.abs(diff_gpu)))
            seam_gpu = _seam_ratio(diff_gpu, w=w, h=h, step_x=step_x, step_y=step_y)

            cpu_out = denoiser_mod._apply_opponent_chroma_wavelets(
                raw,
                oidn,
                chroma_s=0.75,
                luma_s=0.45,
                is_proxy=is_proxy,
                noise_sigma=0.02,
            )
            diff_cpu = tiled - cpu_out
            psnr_cpu = _psnr(tiled, cpu_out, peak=float(max(raw.max(), 1.0)))
            max_diff_cpu = float(np.max(np.abs(diff_cpu)))

            mode = "proxy" if is_proxy else "full"
            print(
                f"\n[parity {mode} {w}x{h} tiles={len(tile_calls)} step=({step_x},{step_y}) halo={halo}] "
                f"tiled_vs_untiled: PSNR={psnr_gpu:.2f}dB max_diff={max_diff_gpu:.2e} seam_ratio={seam_gpu:.3f} | "
                f"tiled_vs_cpu: PSNR={psnr_cpu:.2f}dB max_diff={max_diff_cpu:.2e}"
            )

            self.assertGreater(psnr_gpu, 90.0)
            self.assertLess(max_diff_gpu, 1e-4)
            self.assertLess(seam_gpu, 2.0)
            self.assertGreater(psnr_cpu, 40.0)
        finally:
            runner.release()

    def test_proxy_2d_tiling_parity(self) -> None:
        # 512x512 with 2 MB limit -> ~352x352 max tile, step=208 -> 3x3 = 9 tiles
        self._run_parity_case(h=512, w=512, is_proxy=True, limit_bytes=2_000_000)

    def test_full_2d_tiling_parity(self) -> None:
        # 640x640 with 2 MB limit -> ~352x352 max tile, halo=124, step=104 -> 7x7 = 49 tiles
        self._run_parity_case(h=640, w=640, is_proxy=False, limit_bytes=2_000_000)

    def test_non_multiple_of_4_dims_tiling(self) -> None:
        # Odd dimensions not divisible by 4 exercise boundary clamping & phase alignment
        h, w = 418, 514
        raw, oidn = _make_synthetic_pair(h, w, seed=789)
        runner = gw.WgpuChromaWavelets()
        try:
            untiled = runner.apply(raw, oidn, chroma_s=0.65, luma_s=0.3, is_proxy=True, noise_sigma=0.02)
            assert untiled is not None
            runner._max_storage_bytes = 2_000_000
            runner._max_buffer_bytes = 2_000_000
            tiled = runner.apply(raw, oidn, chroma_s=0.65, luma_s=0.3, is_proxy=True, noise_sigma=0.02)
            assert tiled is not None
            self.assertEqual(tiled.shape, (h, w, 3))
            self.assertTrue(np.isfinite(tiled).all())
            psnr_gpu = _psnr(tiled, untiled, peak=float(max(raw.max(), 1.0)))
            max_diff = float(np.max(np.abs(tiled - untiled)))
            print(
                f"\n[parity odd {w}x{h}] tiled_vs_untiled: PSNR={psnr_gpu:.2f}dB max_diff={max_diff:.2e}"
            )
            self.assertGreater(psnr_gpu, 55.0)
        finally:
            runner.release()

    def test_non_multiple_of_4_edge_pad_seam_parity(self) -> None:
        # w=519, h=417 (mod 4 = 3, 1) with forced small tile limit exercises ds=4 edge padding
        h, w = 417, 519
        limit_bytes = 2_000_000
        raw, oidn = _make_synthetic_pair(h, w, seed=901)
        runner = gw.WgpuChromaWavelets()
        try:
            for is_proxy in (False, True):
                untiled = runner.apply(
                    raw, oidn, chroma_s=0.75, luma_s=0.45, is_proxy=is_proxy, noise_sigma=0.02
                )
                assert untiled is not None
                orig_storage = runner._max_storage_bytes
                orig_buffer = runner._max_buffer_bytes
                halo = gw._wavelet_halo(is_proxy)
                pad_w = ((w + 3) // 4) * 4
                pad_h = ((h + 3) // 4) * 4
                steps = gw._compute_tile_steps(pad_w, pad_h, limit_bytes // gw._BYTES_PER_PIXEL_AUX, halo)
                self.assertIsNotNone(steps)
                step_x, step_y = steps  # type: ignore[misc]
                tile_shapes: list[tuple[int, int, int]] = []
                orig_run_tile = runner._run_tile_locked

                def _spy(rt: np.ndarray, ot: np.ndarray, **kwargs: object):
                    tile_shapes.append(rt.shape)
                    return orig_run_tile(rt, ot, **kwargs)

                try:
                    runner._max_storage_bytes = limit_bytes
                    runner._max_buffer_bytes = limit_bytes
                    with mock.patch.object(runner, "_run_tile_locked", side_effect=_spy):
                        tiled = runner.apply(
                            raw, oidn, chroma_s=0.75, luma_s=0.45, is_proxy=is_proxy, noise_sigma=0.02
                        )
                finally:
                    runner._max_storage_bytes = orig_storage
                    runner._max_buffer_bytes = orig_buffer

                assert tiled is not None
                self.assertEqual(tiled.shape, (h, w, 3))
                self.assertGreater(len(tile_shapes), 1)
                self.assertTrue(np.isfinite(tiled).all())
                for th, tw, _ in tile_shapes:
                    self.assertEqual(tw % 4, 0, f"Unaligned tile width {tw}")
                    self.assertEqual(th % 4, 0, f"Unaligned tile height {th}")
                    self.assertLessEqual(max(tw * th * 12, tw * th * 16), limit_bytes)

                diff_gpu = tiled - untiled
                psnr_gpu = _psnr(tiled, untiled, peak=float(max(raw.max(), 1.0)))
                max_diff_gpu = float(np.max(np.abs(diff_gpu)))
                seam_gpu = _seam_ratio(diff_gpu, w=w, h=h, step_x=step_x, step_y=step_y)
                cpu_out = denoiser_mod._apply_opponent_chroma_wavelets(
                    raw, oidn, chroma_s=0.75, luma_s=0.45, is_proxy=is_proxy, noise_sigma=0.02
                )
                psnr_cpu = _psnr(tiled, cpu_out, peak=float(max(raw.max(), 1.0)))
                mode = "proxy" if is_proxy else "full"
                print(
                    f"\n[parity edge-pad {mode} {w}x{h} tiles={len(tile_shapes)} step=({step_x},{step_y})] "
                    f"tiled_vs_untiled: PSNR={psnr_gpu:.2f}dB max_diff={max_diff_gpu:.2e} seam_ratio={seam_gpu:.3f} | "
                    f"tiled_vs_cpu: PSNR={psnr_cpu:.2f}dB"
                )
                self.assertGreater(psnr_gpu, 90.0)
                self.assertLess(max_diff_gpu, 1e-4)
                self.assertAlmostEqual(seam_gpu, 1.0, delta=0.05)
                self.assertGreater(psnr_cpu, 40.0)
        finally:
            runner.release()

    def test_tiny_frames_fallback_cleanly(self) -> None:
        runner = gw.WgpuChromaWavelets(device=object(), wgpu_mod=object())
        for h, w in ((1, 1), (3, 5)):
            raw, oidn = _make_synthetic_pair(h, w, seed=11)
            self.assertIsNone(
                runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01)
            )
            padded = np.pad(raw, ((0, (-h) % 4), (0, (-w) % 4), (0, 0)), mode="edge")
            self.assertEqual(padded.shape, (4, ((w + 3) // 4) * 4, 3))
            self.assertTrue(np.isfinite(padded).all())


class TestCircuitBreakerAndRelease(unittest.TestCase):
    def test_breaker_recovers_after_transient_errors(self) -> None:
        runner = gw.WgpuChromaWavelets(device=object(), wgpu_mod=object())
        runner._pipelines = {"dummy": object()}
        runner._max_storage_bytes = 100_000_000
        runner._max_buffer_bytes = 100_000_000
        raw, oidn = _make_synthetic_pair(64, 64, seed=1)

        clock = [100.0]
        with mock.patch("bromidelab.adapters.gpu_wavelets.time.monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(
                 runner,
                 "_run_tile_locked",
                 side_effect=[RuntimeError("boom1"), RuntimeError("boom2"), (raw.copy(), 0.1, 0.1)],
             ) as spy, \
             self.assertLogs("bromidelab.gpu_wavelets", level="WARNING") as cm:
            self.assertIsNone(runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01))
            self.assertEqual(runner._consecutive_errors, 1)
            self.assertEqual(spy.call_count, 1)
            self.assertIsNone(runner._disabled_reason)

            # Immediate retry before cooldown elapses must be skipped
            clock[0] = 110.0
            self.assertIsNone(runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01))
            self.assertEqual(spy.call_count, 1)

            # After cooldown elapses, retry runs and hits error #2
            clock[0] = 131.0
            self.assertIsNone(runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01))
            self.assertEqual(runner._consecutive_errors, 2)
            self.assertEqual(spy.call_count, 2)
            self.assertIsNone(runner._disabled_reason)

            # After second cooldown, retry succeeds and resets breaker state
            clock[0] = 162.0
            out = runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01)
            self.assertIsNotNone(out)
            self.assertEqual(spy.call_count, 3)
            self.assertEqual(runner._consecutive_errors, 0)
            self.assertEqual(runner._last_error_time, 0.0)
            self.assertEqual(runner._retry_after_mono, 0.0)
            self.assertIsNone(runner._disabled_reason)

        self.assertTrue(any("1/3" in m for m in cm.output))
        self.assertTrue(any("2/3" in m for m in cm.output))

    def test_breaker_trips_after_3_consecutive_failures(self) -> None:
        runner = gw.WgpuChromaWavelets(device=object(), wgpu_mod=object())
        runner._pipelines = {"dummy": object()}
        runner._max_storage_bytes = 100_000_000
        runner._max_buffer_bytes = 100_000_000
        raw, oidn = _make_synthetic_pair(64, 64, seed=2)

        clock = [100.0]
        with mock.patch("bromidelab.adapters.gpu_wavelets.time.monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(runner, "_run_tile_locked", side_effect=RuntimeError("persistent")) as spy, \
             self.assertLogs("bromidelab.gpu_wavelets", level="WARNING") as cm:
            for step in range(3):
                clock[0] = 100.0 + step * (gw._BREAKER_COOLDOWN_S + 1.0)
                self.assertIsNone(runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01))
            self.assertIsNotNone(runner._disabled_reason)
            self.assertEqual(spy.call_count, 3)

            # Subsequent call must short-circuit without invoking GPU
            clock[0] = 500.0
            self.assertIsNone(runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01))
            self.assertEqual(spy.call_count, 3)

        self.assertTrue(any("Disabling wgpu chroma wavelets after 3 consecutive failures" in m for m in cm.output))

    def test_oom_clears_pool_and_applies_cooldown(self) -> None:
        runner = gw.WgpuChromaWavelets(device=object(), wgpu_mod=object())
        runner._pipelines = {"dummy": object()}
        runner._max_storage_bytes = 100_000_000
        runner._max_buffer_bytes = 100_000_000
        raw, oidn = _make_synthetic_pair(64, 64, seed=3)

        clock = [200.0]
        with mock.patch("bromidelab.adapters.gpu_wavelets.time.monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(runner, "_clear_pool_locked") as clear_spy, \
             mock.patch.object(runner, "_run_tile_locked", side_effect=RuntimeError("Out of memory")) as run_spy, \
             self.assertLogs("bromidelab.gpu_wavelets", level="WARNING") as cm:
            self.assertIsNone(runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01))
            self.assertEqual(clear_spy.call_count, 1)
            self.assertEqual(run_spy.call_count, 1)
            self.assertEqual(runner._consecutive_errors, 1)
            self.assertEqual(runner._retry_after_mono, 200.0 + gw._BREAKER_COOLDOWN_S)

            # Still in cooldown: must fall back to CPU without retrying GPU allocation
            clock[0] = 215.0
            self.assertIsNone(runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01))
            self.assertEqual(run_spy.call_count, 1)

            # Past cooldown: retries GPU
            clock[0] = 231.0
            self.assertIsNone(runner.apply(raw, oidn, chroma_s=0.5, luma_s=0.5, is_proxy=True, noise_sigma=0.01))
            self.assertEqual(run_spy.call_count, 2)
            self.assertEqual(clear_spy.call_count, 2)

        self.assertTrue(any("OOM" in m for m in cm.output))

    def test_toctou_release_race_does_not_cache_stale_wavelets_device(self) -> None:
        backend = _FakeBackend(device=object(), wgpu_mod=object())
        entered = threading.Event()
        release_done = threading.Event()
        lock_held_in_init: list[bool] = []
        orig_init = gw.WgpuChromaWavelets.__init__

        def _hooked_init(self_inst: gw.WgpuChromaWavelets, *args: object, **kwargs: object) -> None:
            lock_held_in_init.append(backend._lock.locked())
            entered.set()
            orig_init(self_inst, *args, **kwargs)

        def _releaser() -> None:
            entered.wait(timeout=2.0)
            with backend._lock:
                gw.release_gpu_wavelets(backend, _locked=True)
                backend._device = None
            release_done.set()

        t = threading.Thread(target=_releaser)
        try:
            with mock.patch.object(gw.WgpuChromaWavelets, "__init__", _hooked_init):
                t.start()
                gw.get_gpu_wavelets(wgpu_backend=backend)
                t.join(timeout=2.0)
            self.assertTrue(release_done.is_set())
            self.assertEqual(lock_held_in_init, [True])
            self.assertNotIn(backend, gw._BACKEND_CACHE)
            self.assertIsNone(gw.get_gpu_wavelets(wgpu_backend=backend))
        finally:
            gw.release_gpu_wavelets(backend)

    def test_toctou_release_race_does_not_cache_stale_demosaic_device(self) -> None:
        backend = _FakeBackend(device=object(), wgpu_mod=object())
        entered = threading.Event()
        release_done = threading.Event()
        lock_held_in_init: list[bool] = []
        orig_init = gd.WgpuBayerDemosaic.__init__

        def _hooked_init(self_inst: gd.WgpuBayerDemosaic, *args: object, **kwargs: object) -> None:
            lock_held_in_init.append(backend._lock.locked())
            entered.set()
            orig_init(self_inst, *args, **kwargs)

        def _releaser() -> None:
            entered.wait(timeout=2.0)
            with backend._lock:
                gd.release_gpu_demosaic(backend, _locked=True)
                backend._device = None
            release_done.set()

        t = threading.Thread(target=_releaser)
        try:
            with mock.patch.object(gd.WgpuBayerDemosaic, "__init__", _hooked_init):
                t.start()
                gd.get_gpu_demosaic(wgpu_backend=backend)
                t.join(timeout=2.0)
            self.assertTrue(release_done.is_set())
            self.assertEqual(lock_held_in_init, [True])
            self.assertNotIn(backend, gd._BACKEND_CACHE)
            self.assertIsNone(gd.get_gpu_demosaic(wgpu_backend=backend))
        finally:
            gd.release_gpu_demosaic(backend)

    def test_permanent_disable_when_adapter_unavailable(self) -> None:
        fake_wgpu = mock.Mock()
        fake_wgpu.gpu.request_adapter_sync.return_value = None
        runner = gw.WgpuChromaWavelets(wgpu_mod=fake_wgpu)
        with self.assertLogs("bromidelab.gpu_wavelets", level="WARNING"):
            with runner._lock:
                ok = runner._ensure_ready_locked()
        self.assertFalse(ok)
        self.assertEqual(runner._disabled_reason, "no WebGPU adapter available")

    def test_release_gpu_wavelets_none_clears_singleton_only(self) -> None:
        gw.release_gpu_wavelets(None)
        backend = _FakeBackend(device=object(), wgpu_mod=object())
        try:
            backend_runner = gw.get_gpu_wavelets(wgpu_backend=backend)
            singleton_runner = gw.get_gpu_wavelets(None)
            self.assertIsNotNone(backend_runner)
            self.assertIsNotNone(singleton_runner)
            self.assertIs(gw._SINGLETON, singleton_runner)

            with mock.patch.object(singleton_runner, "release") as s_rel, \
                 mock.patch.object(backend_runner, "release") as b_rel:
                gw.release_gpu_wavelets(None)
                s_rel.assert_called_once_with(locked=False)
                b_rel.assert_not_called()

            self.assertIsNone(gw._SINGLETON)
            self.assertIn(backend, gw._BACKEND_CACHE)
        finally:
            gw.release_gpu_wavelets(backend)
            gw.release_gpu_wavelets(None)

    def test_apply_wavelets_uses_backend_without_allocating_singleton(self) -> None:
        gw.release_gpu_wavelets(None)
        backend = _FakeBackend(device=object(), wgpu_mod=object())
        raw, oidn = _make_synthetic_pair(64, 64, seed=4)
        compute = ComputeProfile(device="auto", render_backend="wgpu", max_threads=4)
        dn = denoiser_mod.OidnSubgridDenoiser()
        try:
            with mock.patch("bromidelab.adapters.gpu_wavelets.WgpuChromaWavelets.apply", return_value=raw.copy()) as spy:
                out = dn.apply_wavelets(
                    raw,
                    oidn,
                    chroma_nr=50.0,
                    luma_nr=20.0,
                    noise_sigma=0.01,
                    is_proxy=True,
                    compute=compute,
                    wgpu_backend=backend,
                )
            self.assertEqual(out.shape, raw.shape)
            spy.assert_called_once()
            self.assertIsNone(gw._SINGLETON)
        finally:
            gw.release_gpu_wavelets(backend)
            gw.release_gpu_wavelets(None)

    def test_denoiser_logs_warnings_on_gpu_and_oidn_errors(self) -> None:
        raw, oidn = _make_synthetic_pair(64, 64, seed=5)
        compute = ComputeProfile(device="auto", render_backend="wgpu", max_threads=4)
        dn = denoiser_mod.OidnSubgridDenoiser()

        with mock.patch("bromidelab.adapters.gpu_wavelets.try_apply_wavelets_gpu", side_effect=RuntimeError("gpu boom")), \
             self.assertLogs("bromidelab.denoiser", level="WARNING") as cm_gpu:
            out = dn.apply_wavelets(
                raw,
                oidn,
                chroma_nr=50.0,
                luma_nr=20.0,
                noise_sigma=0.01,
                is_proxy=True,
                compute=compute,
            )
        self.assertEqual(out.shape, raw.shape)
        self.assertTrue(any("GPU chroma wavelets failed" in m for m in cm_gpu.output))

        with mock.patch.object(denoiser_mod, "pyoidn", object()), \
             mock.patch.object(dn, "_run_oidn_subgrid", side_effect=RuntimeError("oidn boom")), \
             self.assertLogs("bromidelab.denoiser", level="WARNING") as cm_oidn:
            res = dn.run_oidn_only(raw, is_proxy=True, compute=compute)
        self.assertIsNone(res)
        self.assertTrue(any("OIDN failed" in m for m in cm_oidn.output))

    def test_shadow_hue_stability_and_continuity_high_iso(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 256, 256
        # Dark cool-blue shadow with a bright warm neighbor to trigger cross-scale wavelet bleed if broken.
        clean = np.full((h, w, 3), (0.006, 0.005, 0.012), dtype=np.float32)
        clean[:, w // 2 :, :] = (0.08, 0.04, 0.01)
        raw_l0 = np.clip(clean + rng.normal(0.0, 0.018, size=(h, w, 3)).astype(np.float32), 0.0, 64.0)
        # 2x2 area-downsampled L1 proxy shares exact true mean with lower noise variance.
        raw_l1 = raw_l0.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3)).astype(np.float32)
        oidn_l1 = clean.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3)).astype(np.float32)

        # nr=(0, 0) must be a no-op.
        passthrough = denoiser_mod._apply_opponent_chroma_wavelets(
            raw_l0, clean, chroma_s=0.0, luma_s=0.0, is_proxy=False, noise_sigma=0.018
        )
        np.testing.assert_array_equal(passthrough, raw_l0)

        # Pure OIDN chroma (nr=100, 100) still runs wavelets on OIDN (suppressing high-ISO chroma
        # clouds) while keeping L0 and L1 shadow hue matched with no red cast.
        out_l0 = denoiser_mod._apply_opponent_chroma_wavelets(
            raw_l0, clean, chroma_s=1.0, luma_s=1.0, is_proxy=False, noise_sigma=0.018
        )
        out_l1 = denoiser_mod._apply_opponent_chroma_wavelets(
            raw_l1, oidn_l1, chroma_s=1.0, luma_s=1.0, is_proxy=True, noise_sigma=0.018
        )
        sh_interior = slice(None), slice(0, w // 4)
        sh_l1_interior = slice(None), slice(0, w // 8)
        np.testing.assert_allclose(out_l0[sh_interior].mean(axis=(0, 1)), clean[sh_interior].mean(axis=(0, 1)), atol=1.5e-3)
        np.testing.assert_allclose(
            out_l0[sh_interior].mean(axis=(0, 1)), out_l1[sh_l1_interior].mean(axis=(0, 1)), atol=1.5e-3
        )
        sh_mask = clean[..., 0] < 0.01
        sh_l1_mask = oidn_l1[..., 0] < 0.01

        # Verify chroma wavelets actually suppress residual OIDN high-ISO chroma blotches at nr=100.
        base_gray = np.full((h, w, 3), 0.04, dtype=np.float32)
        blotch = cv2.GaussianBlur(
            rng.normal(0.0, 0.06, size=(h, w, 3)).astype(np.float32), (0, 0), 3.0
        )
        blotchy_oidn = np.clip(base_gray + blotch, 0.0, 64.0)
        blotch_out = denoiser_mod._apply_opponent_chroma_wavelets(
            blotchy_oidn, blotchy_oidn, chroma_s=1.0, luma_s=1.0, is_proxy=False, noise_sigma=0.018
        )
        in_rb_std = float((blotchy_oidn[..., 0] - blotchy_oidn[..., 2]).std())
        out_rb_std = float((blotch_out[..., 0] - blotch_out[..., 2]).std())
        self.assertLess(out_rb_std, in_rb_std * 0.45)

        # Partial chroma NR (86 -> 87 -> 100) must stay continuous with no blue-channel jump.
        sh86 = denoiser_mod._apply_opponent_chroma_wavelets(
            raw_l0, clean, chroma_s=0.86, luma_s=1.0, is_proxy=False, noise_sigma=0.018
        )[sh_mask].mean(axis=0)
        sh87 = denoiser_mod._apply_opponent_chroma_wavelets(
            raw_l0, clean, chroma_s=0.87, luma_s=1.0, is_proxy=False, noise_sigma=0.018
        )[sh_mask].mean(axis=0)
        self.assertLess(float(np.max(np.abs(sh87 - sh86))), 0.001)

        # Luma-only NR (0, 100) must stay bounded (no 1/y_raw blowup) across L0 vs L1.
        l0_lnr = denoiser_mod._apply_opponent_chroma_wavelets(
            raw_l0, clean, chroma_s=0.0, luma_s=1.0, is_proxy=False, noise_sigma=0.018
        )
        l1_lnr = denoiser_mod._apply_opponent_chroma_wavelets(
            raw_l1, oidn_l1, chroma_s=0.0, luma_s=1.0, is_proxy=True, noise_sigma=0.018
        )
        self.assertLess(
            float(np.max(np.abs(l0_lnr[sh_mask].mean(axis=0) - l1_lnr[sh_l1_mask].mean(axis=0)))),
            0.005,
        )

        # GPU vs CPU parity check when WebGPU is available.
        if _has_wgpu():
            runner = gw.WgpuChromaWavelets()
            try:
                for cs, ls in ((0.5, 1.0), (0.85, 1.0), (1.0, 1.0), (1.0, 0.0)):
                    wg = runner.apply(raw_l0, clean, chroma_s=cs, luma_s=ls, is_proxy=False, noise_sigma=0.018)
                    wc = denoiser_mod._apply_opponent_chroma_wavelets(
                        raw_l0, clean, chroma_s=cs, luma_s=ls, is_proxy=False, noise_sigma=0.018
                    )
                    self.assertIsNotNone(wg)
                    self.assertLess(float(np.max(np.abs(wg - wc))), 1e-3)
            finally:
                runner.release()


if __name__ == "__main__":
    unittest.main()
