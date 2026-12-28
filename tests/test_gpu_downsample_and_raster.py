from __future__ import annotations

import unittest

import cv2
import numpy as np

from bromidelab.adapters.decoder import _SRGB_TO_BT2020
from bromidelab.adapters.gpu_downsample import (
    dispatch_area_downsample_buf,
    get_gpu_downsample,
    try_area_downsample_gpu,
)
from bromidelab.adapters.gpu_raster import (
    get_gpu_raster,
    try_linearize_srgb_to_rec2020_gpu,
)
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend


def _get_backend() -> WgpuRenderBackend | None:
    wb = WgpuRenderBackend()
    if not wb.is_available():
        return None
    return wb


def _cpu_linearize_srgb_to_rec2020(rgb_u8: np.ndarray) -> np.ndarray:
    srgb = np.asarray(rgb_u8, dtype=np.float32) / np.float32(255.0)
    lin_srgb = np.where(
        srgb <= np.float32(0.04045),
        srgb / np.float32(12.92),
        ((srgb + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4),
    )
    return np.ascontiguousarray(
        np.clip(lin_srgb @ _SRGB_TO_BT2020.T, 0.0, None),
        dtype=np.float32,
    )


class TestGpuDownsampleAndRaster(unittest.TestCase):
    def test_none_backend_fallback(self) -> None:
        img = np.zeros((32, 32, 3), dtype=np.float32)
        self.assertIsNone(try_area_downsample_gpu(img, 16, 16, wgpu_backend=None))
        self.assertIsNone(dispatch_area_downsample_buf(None, 32, 32, 16, 16, wgpu_backend=None))
        u8 = np.zeros((32, 32, 3), dtype=np.uint8)
        self.assertIsNone(try_linearize_srgb_to_rec2020_gpu(u8, wgpu_backend=None))

    def test_area_downsample_parity_integer_and_non_integer(self) -> None:
        wb = _get_backend()
        if wb is None:
            self.skipTest("WebGPU backend unavailable")
        rng = np.random.default_rng(42)
        cases = [
            (256, 256, 128, 128),  # 2x integer
            (256, 256, 64, 64),    # 4x integer
            (1023, 777, 320, 243), # non-integer odd dims
        ]
        for sw, sh, dw, dh in cases:
            src = rng.random((sh, sw, 3), dtype=np.float32)
            gpu = try_area_downsample_gpu(src, dw, dh, wgpu_backend=wb)
            self.assertIsNotNone(gpu, f"GPU downsample returned None for {sw}x{sh}->{dw}x{dh}")
            cpu = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA).astype(np.float32)
            diff = np.abs(gpu - cpu)
            self.assertEqual(gpu.shape, cpu.shape)
            self.assertLess(float(diff.max()), 1e-4, f"{sw}x{sh}->{dw}x{dh} max={diff.max()}")
            self.assertLess(float(diff.mean()), 1e-5, f"{sw}x{sh}->{dw}x{dh} mean={diff.mean()}")

    def test_area_downsample_vram_chain(self) -> None:
        wb = _get_backend()
        if wb is None:
            self.skipTest("WebGPU backend unavailable")
        runner = get_gpu_downsample(wb)
        self.assertIsNotNone(runner)
        assert runner is not None
        rng = np.random.default_rng(7)
        l0 = rng.random((128, 128, 3), dtype=np.float32)
        wgpu = wb._wgpu
        dev = wb._device
        l0_buf = dev.create_buffer(
            size=l0.nbytes,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
            label="test_l0_buf",
        )
        try:
            dev.queue.write_buffer(l0_buf, 0, np.ascontiguousarray(l0).tobytes())
            r1 = dispatch_area_downsample_buf(l0_buf, 128, 128, 64, 64, wgpu_backend=wb, readback=False)
            self.assertIsNotNone(r1)
            assert r1 is not None
            l1_buf, l1_arr = r1
            self.assertIsNotNone(l1_buf)
            self.assertIsNone(l1_arr)

            r2 = dispatch_area_downsample_buf(l1_buf, 64, 64, 32, 32, wgpu_backend=wb, readback=True)
            self.assertIsNotNone(r2)
            assert r2 is not None
            _, l2_gpu = r2
            self.assertIsNotNone(l2_gpu)
            assert l2_gpu is not None
            l1_cpu = cv2.resize(l0, (64, 64), interpolation=cv2.INTER_AREA)
            l2_cpu = cv2.resize(l1_cpu, (32, 32), interpolation=cv2.INTER_AREA)
            self.assertLess(float(np.abs(l2_gpu - l2_cpu).max()), 1e-4)
        finally:
            l0_buf.destroy()

    def test_raster_linearize_parity_and_strip_tiling(self) -> None:
        wb = _get_backend()
        if wb is None:
            self.skipTest("WebGPU backend unavailable")
        # Full 0..255 sweep across all channels + odd dimensions.
        vals = np.arange(256, dtype=np.uint8)
        sweep = np.stack([vals, vals[::-1], np.roll(vals, 85)], axis=-1).reshape((16, 16, 3))
        gpu_sweep = try_linearize_srgb_to_rec2020_gpu(sweep, wgpu_backend=wb)
        self.assertIsNotNone(gpu_sweep)
        cpu_sweep = _cpu_linearize_srgb_to_rec2020(sweep)
        self.assertLess(float(np.abs(gpu_sweep - cpu_sweep).max()), 1e-5)

        rng = np.random.default_rng(123)
        odd = rng.integers(0, 256, size=(37, 53, 3), dtype=np.uint8)
        runner = get_gpu_raster(wb)
        self.assertIsNotNone(runner)
        assert runner is not None
        orig_limit = runner._max_storage_bytes
        try:
            # Force strip tiling (~10 rows per strip).
            runner._max_storage_bytes = 53 * 3 * 4 * 10
            gpu_odd = runner.linearize(odd)
        finally:
            runner._max_storage_bytes = orig_limit
        self.assertIsNotNone(gpu_odd)
        cpu_odd = _cpu_linearize_srgb_to_rec2020(odd)
        self.assertLess(float(np.abs(gpu_odd - cpu_odd).max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
