"""Parity and fallback tests for GPU Stage 8 (inverse affine warp + vignette)."""

from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from bromidelab.adapters.gpu_stage8 import (
    release_gpu_stage8,
    trim_gpu_stage8_pool,
    try_apply_stage8_gpu,
)
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.models import EditParams
from bromidelab.pipeline.kernels import apply_vignette


def _make_test_rgb(w: int, h: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / float(max(1, w - 1))
    ny = yy / float(max(1, h - 1))
    r = np.clip((0.1 + 0.8 * nx + 0.1 * np.sin(ny * 18.0)) * 255.0, 0.0, 255.0)
    g = np.clip((0.15 + 0.7 * ny + 0.1 * np.cos(nx * 22.0)) * 255.0, 0.0, 255.0)
    b = np.clip((0.2 + 0.6 * (1.0 - nx) + 0.08 * np.sin((nx + ny) * 15.0)) * 255.0, 0.0, 255.0)
    img = np.stack([r, g, b], axis=-1)
    img += rng.normal(0.0, 3.0, size=img.shape)
    return np.clip(np.round(img), 0.0, 255.0).astype(np.uint8)


def _cpu_vignette(src_u8: np.ndarray, edits: EditParams, uv_box=None) -> np.ndarray:
    vig_f = apply_vignette(src_u8.astype(np.float32) / np.float32(255.0), edits, uv_box=uv_box)
    return np.clip(vig_f * np.float32(255.0) + np.float32(0.5), 0.0, 255.0).astype(np.uint8)


def _build_rot_scale_inv(in_w: int, in_h: int, out_w: int, out_h: int, deg: float, scale: float) -> np.ndarray:
    rad = math.radians(deg)
    c = math.cos(rad) / scale
    s = math.sin(rad) / scale
    ox_c = (out_w - 1) * 0.5
    oy_c = (out_h - 1) * 0.5
    ix_c = (in_w - 1) * 0.5
    iy_c = (in_h - 1) * 0.5
    m00 = c
    m01 = -s
    m02 = ix_c - (m00 * ox_c + m01 * oy_c)
    m10 = s
    m11 = c
    m12 = iy_c - (m10 * ox_c + m11 * oy_c)
    return np.array([[m00, m01, m02], [m10, m11, m12]], dtype=np.float64)


class TestGpuStage8(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.backend = WgpuRenderBackend(slot_count=1)
        if not cls.backend.is_available():
            raise unittest.SkipTest("wgpu backend unavailable")

    @classmethod
    def tearDownClass(cls) -> None:
        release_gpu_stage8(cls.backend)
        cls.backend.release_device()

    def test_vignette_only_parity(self) -> None:
        cases = [
            (257, 193, -45.0, 35.0, None),
            (320, 180, -60.0, 50.0, (0.1, 0.2, 0.9, 0.85)),
            (180, 320, 55.0, 40.0, None),
            (129, 129, 30.0, 75.0, (0.0, 0.0, 1.0, 1.0)),
        ]
        for w, h, vig, mid, uv_box in cases:
            src = _make_test_rgb(w, h)
            edits = EditParams(vignette=vig, vignette_midpoint=mid)
            cpu = _cpu_vignette(src, edits, uv_box=uv_box)
            gpu = try_apply_stage8_gpu(
                src,
                out_w=w,
                out_h=h,
                edits=edits,
                wgpu_backend=self.backend,
                is_exact_slice=True,
                crop_x0=0.0,
                crop_y0=0.0,
                uv_box=uv_box,
            )
            self.assertIsNotNone(gpu)
            diff = np.abs(gpu.astype(np.int16) - cpu.astype(np.int16))
            self.assertLess(float(diff.mean()), 1.0, f"mean diff too high for {(w, h, vig)}")
            self.assertLessEqual(int(diff.max()), 1, f"max diff too high for {(w, h, vig)}")

    def test_affine_rotate_scale_crop_parity(self) -> None:
        in_w, in_h = 259, 197
        out_w, out_h = 220, 160
        src = _make_test_rgb(in_w, in_h, seed=7)
        m_inv = _build_rot_scale_inv(in_w, in_h, out_w, out_h, deg=7.5, scale=1.12)
        edits = EditParams(vignette=0.0)
        cpu = cv2.warpAffine(
            src,
            m_inv,
            (out_w, out_h),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        gpu = try_apply_stage8_gpu(
            src,
            out_w=out_w,
            out_h=out_h,
            edits=edits,
            wgpu_backend=self.backend,
            m_inv=m_inv,
            is_exact_slice=False,
        )
        self.assertIsNotNone(gpu)
        diff = np.abs(gpu.astype(np.int16) - cpu.astype(np.int16))
        self.assertLess(float(diff.mean()), 1.0)
        self.assertLessEqual(int(diff.max()), 2)

    def test_combined_rotate_crop_vignette_and_strip_tiling(self) -> None:
        in_w, in_h = 240, 180
        out_w, out_h = 200, 150
        src = _make_test_rgb(in_w, in_h, seed=13)
        m_inv = _build_rot_scale_inv(in_w, in_h, out_w, out_h, deg=-5.25, scale=1.08)
        edits = EditParams(vignette=-50.0, vignette_midpoint=45.0)
        warped_cpu = cv2.warpAffine(
            src,
            m_inv,
            (out_w, out_h),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        cpu = _cpu_vignette(warped_cpu, edits, uv_box=(0.05, 0.05, 0.95, 0.95))
        gpu = try_apply_stage8_gpu(
            src,
            out_w=out_w,
            out_h=out_h,
            edits=edits,
            wgpu_backend=self.backend,
            m_inv=m_inv,
            is_exact_slice=False,
            uv_box=(0.05, 0.05, 0.95, 0.95),
            max_strip_rows=32,
        )
        self.assertIsNotNone(gpu)
        diff = np.abs(gpu.astype(np.int16) - cpu.astype(np.int16))
        self.assertLess(float(diff.mean()), 1.0)
        self.assertLessEqual(int(diff.max()), 2)
        freed = trim_gpu_stage8_pool(self.backend)
        self.assertGreater(freed, 0)

    def test_fallback_returns_none_when_unavailable(self) -> None:
        src = _make_test_rgb(32, 32)
        edits = EditParams(vignette=-30.0)
        out = try_apply_stage8_gpu(
            src,
            out_w=32,
            out_h=32,
            edits=edits,
            wgpu_backend=None,
            is_exact_slice=True,
        )
        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main()
