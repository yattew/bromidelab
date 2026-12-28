"""Tests for GPU coarse Clarity Gaussian blur and multi-tile orientation placement."""

from __future__ import annotations

import threading
import types
import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from bromidelab.adapters.gpu_clarity import (
    release_gpu_clarity,
    trim_gpu_clarity_pool,
    try_clarity_gaussian_gpu,
)
from bromidelab.adapters.gpu_demosaic import (
    _apply_flip,
    _oriented_shape,
    _write_oriented_tile,
)


class _FakeBackend:
    def __init__(self, device, wgpu_mod) -> None:
        self._device = device
        self._wgpu = wgpu_mod
        self._lock = threading.Lock()


def _make_fake_backend():
    """Return a lightweight wgpu_backend shim reusing the process WebGPU device if available."""
    import wgpu  # type: ignore[import-not-found]

    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        return None
    device = adapter.request_device_sync()
    return _FakeBackend(device, wgpu)


class TestGpuClarityParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.backend = None
        try:
            cls.backend = _make_fake_backend()
        except Exception:
            cls.backend = None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.backend is not None:
            release_gpu_clarity(cls.backend)

    def test_fallback_when_backend_is_none(self) -> None:
        arr = np.ones((16, 16), dtype=np.float32)
        self.assertIsNone(try_clarity_gaussian_gpu(arr, 3.5, wgpu_backend=None))

    def test_fallback_when_sigma_exceeds_shader_cap(self) -> None:
        if self.backend is None:
            self.skipTest("No WebGPU adapter available")
        arr = np.ones((16, 16), dtype=np.float32)
        self.assertIsNone(try_clarity_gaussian_gpu(arr, 20.0, wgpu_backend=self.backend))

    def test_parity_multiple_sigmas_and_shapes(self) -> None:
        if self.backend is None:
            self.skipTest("No WebGPU adapter available")
        rng = np.random.default_rng(42)
        cases = [
            ("rect_1.0", rng.random((37, 53), dtype=np.float32), 1.0),
            ("rect_3.5", rng.random((41, 29), dtype=np.float32), 3.5),
            ("rect_8.0", rng.random((48, 63), dtype=np.float32), 8.0),
            ("constant", np.full((31, 45), 0.73, dtype=np.float32), 3.5),
        ]
        impulse = np.zeros((33, 35), dtype=np.float32)
        impulse[16, 17] = 1.0
        cases.append(("impulse", impulse, 3.5))

        for name, src, sigma in cases:
            with self.subTest(case=name, sigma=sigma):
                ref = gaussian_filter(src, sigma=sigma, mode="reflect").astype(np.float32)
                got = try_clarity_gaussian_gpu(src, sigma, wgpu_backend=self.backend)
                self.assertIsNotNone(got, f"Expected GPU output for {name}")
                max_diff = float(np.max(np.abs(got - ref)))
                self.assertLess(max_diff, 1e-4, f"{name}: max_diff={max_diff:.3e}")

        self.assertGreaterEqual(trim_gpu_clarity_pool(self.backend), 0)


class TestOrientedTilePlacement(unittest.TestCase):
    def test_all_eight_flips_match_apply_flip_bit_exact(self) -> None:
        rng = np.random.default_rng(123)
        full_h, full_w = 19, 25
        full = rng.random((full_h, full_w, 3), dtype=np.float32)
        row_splits = [0, 7, 13, full_h]
        col_splits = [0, 8, 17, full_w]

        for flip in range(8):
            with self.subTest(flip=flip):
                ref = _apply_flip(full, flip)
                out_h, out_w = _oriented_shape(full_h, full_w, flip)
                self.assertEqual(ref.shape, (out_h, out_w, 3))
                out = np.empty((out_h, out_w, 3), dtype=np.float32)
                for y0, y1 in zip(row_splits[:-1], row_splits[1:]):
                    for x0, x1 in zip(col_splits[:-1], col_splits[1:]):
                        tile = full[y0:y1, x0:x1]
                        _write_oriented_tile(out, tile, full_h, full_w, y0, y1, x0, x1, flip)
                np.testing.assert_array_equal(out, ref)


if __name__ == "__main__":
    unittest.main()
