"""Unit and parity tests for WebGPU coarse bloom/halation delta computation."""

from __future__ import annotations

import math
import threading
import unittest
from unittest import mock

import numpy as np

from bromidelab.adapters import gpu_bloom as gb
from bromidelab.models import EditParams, get_stock_spec
from bromidelab.pipeline.context import CancelledError, CancelToken
from bromidelab.pipeline.export_gpu import _compute_coarse_bh_delta_for_patch
from bromidelab.pipeline.kernels import apply_bloom_and_halation
from bromidelab.pipeline.tile_engine import _get_or_compute_bh_delta


def _has_wgpu() -> bool:
    try:
        import wgpu  # type: ignore[import-not-found]

        return wgpu.gpu.request_adapter_sync(power_preference="high-performance") is not None
    except Exception:
        return False


def _psnr(a: np.ndarray, b: np.ndarray, peak: float | None = None) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return float("inf")
    if peak is None:
        peak = max(1.0, float(np.max(np.abs(b))))
    return 10.0 * math.log10((peak * peak) / mse)


def _make_dark_frame(h: int, w: int) -> np.ndarray:
    return np.full((h, w, 3), 0.05, dtype=np.float32)


def _make_midtone_frame(h: int, w: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack(
        [
            0.12 + 0.45 * (xx / max(w - 1, 1)),
            0.10 + 0.40 * (yy / max(h - 1, 1)),
            0.14 + 0.30 * (0.5 + 0.5 * np.sin(xx * 0.04) * np.cos(yy * 0.03)),
        ],
        axis=-1,
    ).astype(np.float32)
    noise = rng.normal(0.0, 0.01, size=(h, w, 3)).astype(np.float32)
    return np.clip(base + noise, 0.0, 4.0).astype(np.float32)


def _make_hdr_specular_frame(h: int, w: int) -> np.ndarray:
    img = _make_midtone_frame(h, w, seed=19) * np.float32(0.5)
    # Bright sharp rectangles / specular highlights to stress bloom + Sobel halation.
    img[h // 4 : h // 4 + 14, w // 3 : w // 3 + 18] = np.array([4.5, 4.2, 3.8], dtype=np.float32)
    img[h // 2 : h // 2 + 8, 2 * w // 3 : 2 * w // 3 + 10] = np.array([8.0, 6.5, 5.0], dtype=np.float32)
    # Edge highlight touching border to verify BORDER_REFLECT vs BORDER_REFLECT_101.
    img[:6, :12] = np.array([3.2, 2.8, 2.4], dtype=np.float32)
    img[-5:, -7:] = np.array([5.0, 4.0, 3.5], dtype=np.float32)
    return img


class _FakeBackend:
    def __init__(self, device: object, wgpu_mod: object) -> None:
        self._lock = threading.Lock()
        self._device = device
        self._wgpu = wgpu_mod


class TestGpuBloomUnitAndFallback(unittest.TestCase):
    def tearDown(self) -> None:
        gb.release_gpu_bloom()

    def test_inactive_and_film_base_return_zeros(self) -> None:
        spec = get_stock_spec("kodak_portra_400")
        img = _make_midtone_frame(32, 48)

        edits_off = EditParams(bloom=0.0, halation=0.0)
        res_off = gb.try_compute_bloom_halation_delta_gpu(img, spec, edits_off)
        self.assertIsNotNone(res_off)
        np.testing.assert_array_equal(res_off, np.zeros_like(img))

        edits_fb = EditParams(film_mode="film_base", bloom=80.0, halation=90.0)
        res_fb = gb.try_compute_bloom_halation_delta_gpu(img, spec, edits_fb)
        self.assertIsNotNone(res_fb)
        np.testing.assert_array_equal(res_fb, np.zeros_like(img))

    def test_tiny_dimensions_return_none_for_cpu_fallback(self) -> None:
        runner = gb.WgpuBloomHalation()
        spec = get_stock_spec("kodak_portra_400")
        edits = EditParams(bloom=50.0, halation=50.0)
        tiny = np.ones((4, 6, 3), dtype=np.float32)
        self.assertIsNone(runner.compute_delta(tiny, spec, edits, ref_width=6))

    def test_plan_blur_scales_rejects_oversized_sigma(self) -> None:
        plan = gb._plan_blur_scales(16, 16, 100.0, gb._BLOOM_SCALES)
        self.assertIsNone(plan)

    def test_circuit_breaker_cooldown_and_permanent_disable(self) -> None:
        runner = gb.WgpuBloomHalation()
        runner._cooldown_s = 60.0
        with runner._lock:
            runner._trip_breaker_locked("boom1", RuntimeError("err1"), permanent=False)
            self.assertEqual(runner._consecutive_errors, 1)
            self.assertTrue(runner._in_cooldown_locked())
            self.assertIsNone(runner._disabled_reason)

            runner._trip_breaker_locked("boom2", RuntimeError("err2"), permanent=False)
            self.assertEqual(runner._consecutive_errors, 2)
            self.assertIsNone(runner._disabled_reason)

            runner._trip_breaker_locked("boom3", RuntimeError("err3"), permanent=False)
            self.assertEqual(runner._disabled_reason, "boom3")

    def test_cancel_token_raises_cancelled_error(self) -> None:
        runner = gb.WgpuBloomHalation()
        spec = get_stock_spec("kodak_portra_400")
        edits = EditParams(bloom=50.0, halation=40.0)
        img = _make_midtone_frame(32, 32)
        token = CancelToken()
        token.cancel()
        with self.assertRaises(CancelledError):
            runner.compute_delta(img, spec, edits, ref_width=32, cancel=token)

    def test_tile_engine_none_backend_uses_cpu(self) -> None:
        spec = get_stock_spec("kodak_portra_400")
        edits = EditParams(bloom=60.0, halation=50.0)
        img = _make_hdr_specular_frame(64, 80)
        wb_gains = np.ones(3, dtype=np.float32)

        with mock.patch("bromidelab.pipeline.tile_engine.try_compute_bloom_halation_delta_gpu") as m_gpu:
            delta = _get_or_compute_bh_delta(
                img,
                photo_id="p1",
                src_fp_token="fp1",
                level=0,
                edits=edits,
                spec=spec,
                wb_gains=wb_gains,
                veil_oriented=None,
                t_oriented=None,
                veil_scale=1.0,
                tile_cache=None,
                wgpu_backend=None,
            )
            m_gpu.assert_not_called()

        expected = apply_bloom_and_halation(img, spec, edits, ref_width=80) - img
        np.testing.assert_allclose(delta, expected, atol=1e-5)

    def test_export_gpu_none_backend_uses_cpu(self) -> None:
        spec = get_stock_spec("kodak_portra_400")
        edits = EditParams(bloom=55.0, halation=45.0)
        img = _make_hdr_specular_frame(64, 80)
        wb_gains = np.ones(3, dtype=np.float32)

        with mock.patch("bromidelab.pipeline.export_gpu.try_compute_bloom_halation_delta_gpu") as m_gpu:
            delta = _compute_coarse_bh_delta_for_patch(
                img,
                edits=edits,
                spec=spec,
                wb_gains=wb_gains,
                veil_oriented=None,
                t_oriented=None,
                veil_scale=1.0,
                ref_width=80,
                sample_coarse_fn=lambda *a, **kw: None,
                wgpu_backend=None,
            )
            m_gpu.assert_not_called()

        expected = apply_bloom_and_halation(img, spec, edits, ref_width=80) - img
        np.testing.assert_allclose(delta, expected, atol=1e-5)

    def test_tile_engine_falls_back_when_gpu_returns_none(self) -> None:
        spec = get_stock_spec("kodak_portra_400")
        edits = EditParams(bloom=60.0, halation=50.0)
        img = _make_hdr_specular_frame(64, 80)
        wb_gains = np.ones(3, dtype=np.float32)

        with mock.patch(
            "bromidelab.pipeline.tile_engine.try_compute_bloom_halation_delta_gpu",
            return_value=None,
        ) as m_gpu:
            delta = _get_or_compute_bh_delta(
                img,
                photo_id="p2",
                src_fp_token="fp2",
                level=0,
                edits=edits,
                spec=spec,
                wb_gains=wb_gains,
                veil_oriented=None,
                t_oriented=None,
                veil_scale=1.0,
                tile_cache=None,
                wgpu_backend=object(),
            )
            m_gpu.assert_called_once()

        expected = apply_bloom_and_halation(img, spec, edits, ref_width=80) - img
        np.testing.assert_allclose(delta, expected, atol=1e-5)


@unittest.skipUnless(_has_wgpu(), "No WebGPU adapter available")
class TestGpuBloomParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import wgpu  # type: ignore[import-not-found]

        cls.wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        cls.device = adapter.request_device_sync()
        cls.backend = _FakeBackend(cls.device, wgpu)

    @classmethod
    def tearDownClass(cls) -> None:
        gb.release_gpu_bloom(cls.backend)
        gb.release_gpu_bloom()

    def _assert_parity(
        self,
        img: np.ndarray,
        edits: EditParams,
        *,
        ref_width: int | None = None,
        min_psnr: float = 48.0,
        max_mae: float = 1e-2,
    ) -> None:
        spec = get_stock_spec("kodak_portra_400")
        rw = ref_width if ref_width is not None else int(img.shape[1])
        cpu_delta = np.ascontiguousarray(
            apply_bloom_and_halation(img, spec, edits, ref_width=rw) - img,
            dtype=np.float32,
        )
        gpu_delta = gb.try_compute_bloom_halation_delta_gpu(
            img,
            spec,
            edits,
            ref_width=rw,
            wgpu_backend=self.backend,
        )
        self.assertIsNotNone(gpu_delta)
        assert gpu_delta is not None
        self.assertEqual(gpu_delta.shape, cpu_delta.shape)
        self.assertEqual(gpu_delta.dtype, np.float32)
        self.assertTrue(np.isfinite(gpu_delta).all())

        mae = float(np.mean(np.abs(gpu_delta - cpu_delta)))
        psnr = _psnr(gpu_delta, cpu_delta)
        self.assertLessEqual(mae, max_mae, f"MAE too high: {mae:.6f} (PSNR={psnr:.2f} dB)")
        self.assertGreaterEqual(psnr, min_psnr, f"PSNR too low: {psnr:.2f} dB (MAE={mae:.6f})")

    def test_bloom_only_parity_full_and_coarse_blur(self) -> None:
        img = _make_hdr_specular_frame(180, 240)
        # Small radius (direct full-res separable blur path)
        self._assert_parity(img, EditParams(bloom=70.0, bloom_radius=15.0, halation=0.0))
        # Large radius (coarse downsample + separable blur + bilinear upsample path)
        self._assert_parity(img, EditParams(bloom=85.0, bloom_radius=95.0, halation=0.0))

    def test_halation_only_parity(self) -> None:
        img = _make_hdr_specular_frame(180, 240)
        self._assert_parity(
            img,
            EditParams(bloom=0.0, halation=80.0, halation_threshold=25.0, halation_spread=65.0),
        )
        # High threshold where excess == 0 everywhere
        self._assert_parity(
            _make_dark_frame(64, 96),
            EditParams(bloom=0.0, halation=100.0, halation_threshold=90.0, halation_spread=80.0),
            min_psnr=70.0,
            max_mae=1e-5,
        )

    def test_combined_bloom_and_halation_scenes(self) -> None:
        for name, img in (
            ("dark", _make_dark_frame(120, 160)),
            ("midtone", _make_midtone_frame(180, 240)),
            ("hdr_specular", _make_hdr_specular_frame(200, 300)),
        ):
            with self.subTest(scene=name):
                self._assert_parity(
                    img,
                    EditParams(
                        bloom=65.0,
                        bloom_radius=55.0,
                        halation=75.0,
                        halation_threshold=20.0,
                        halation_spread=60.0,
                    ),
                )

    def test_odd_dimensions_parity(self) -> None:
        img = _make_hdr_specular_frame(137, 193)
        self._assert_parity(
            img,
            EditParams(
                bloom=60.0,
                bloom_radius=70.0,
                halation=70.0,
                halation_threshold=15.0,
                halation_spread=75.0,
            ),
        )

    def test_non_finite_input_sanitized(self) -> None:
        img = _make_hdr_specular_frame(64, 80).copy()
        img[10, 10, 0] = float("nan")
        img[20, 20, 1] = float("inf")
        img[30, 30, 2] = float("-inf")
        spec = get_stock_spec("kodak_portra_400")
        edits = EditParams(bloom=50.0, halation=50.0)
        res = gb.try_compute_bloom_halation_delta_gpu(img, spec, edits, wgpu_backend=self.backend)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertTrue(np.isfinite(res).all())

    def test_pool_trim_and_recreate(self) -> None:
        spec = get_stock_spec("kodak_portra_400")
        edits = EditParams(bloom=50.0, halation=50.0)
        img = _make_hdr_specular_frame(96, 128)
        res = gb.try_compute_bloom_halation_delta_gpu(img, spec, edits, wgpu_backend=self.backend)
        self.assertIsNotNone(res)
        trimmed = gb.trim_gpu_bloom_pool(self.backend)
        self.assertGreaterEqual(trimmed, 1)
        res2 = gb.try_compute_bloom_halation_delta_gpu(img, spec, edits, wgpu_backend=self.backend)
        self.assertIsNotNone(res2)
        assert res is not None and res2 is not None
        np.testing.assert_allclose(res, res2, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
