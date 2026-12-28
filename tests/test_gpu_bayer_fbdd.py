"""Unit tests for WGSL pre-ISP Bayer FBDD (Fake Before Demosaicing Denoising)."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
import rawpy

from bromidelab.adapters.gpu_demosaic import (
    FLAG_FBDD,
    FLAG_GREEN_EQ,
    FLAG_HIGHLIGHT_RECOVERY,
    FLAG_HOTPIXEL,
    WgpuBayerDemosaic,
    _estimate_bayer_noise_sigmas,
    _pack_f16_pair_to_f32,
)


def _make_synthetic_bayer_raw(
    img: np.ndarray,
    *,
    black: int = 512,
    white: int = 16380,
    wb: tuple[float, float, float, float] = (2.7, 1.0, 1.6, 1.0),
) -> SimpleNamespace:
    """Create a minimal rawpy.RawPy-compatible mock for RGGB Bayer uint16 input."""
    h, w = img.shape
    return SimpleNamespace(
        num_colors=3,
        raw_type=rawpy.RawType.Flat,
        raw_pattern=np.array([[0, 1], [3, 2]], dtype=np.uint8),
        color_desc=b"RGBG",
        sizes=SimpleNamespace(top_margin=0, left_margin=0, flip=0, iwidth=w, iheight=h, width=w, height=h),
        raw_image_visible=img.astype(np.uint16, copy=False),
        black_level_per_channel=(black, black, black, black),
        white_level=white,
        camera_white_level_per_channel=(white, white, white, white),
        camera_whitebalance=wb,
        rgb_xyz_matrix=np.eye(3, dtype=np.float32),
    )


class TestGpuBayerFbdd(unittest.TestCase):
    def setUp(self) -> None:
        self.demosaicer = WgpuBayerDemosaic()
        if not self.demosaicer._ensure_ready_locked():
            self.skipTest("WebGPU adapter unavailable")

    def test_pack_f16_pair_roundtrip(self) -> None:
        packed = _pack_f16_pair_to_f32(0.85, 0.0123)
        arr = np.array([packed], dtype=np.float32).view(np.float16)
        self.assertAlmostEqual(float(arr[0]), 0.85, places=3)
        self.assertAlmostEqual(float(arr[1]), 0.0123, places=4)

    def test_estimate_bayer_noise_sigmas_finite_and_wb_scaled(self) -> None:
        rng = np.random.default_rng(42)
        h, w = 128, 128
        raw_img = np.full((h, w), 700, dtype=np.float32) + rng.normal(0.0, 25.0, (h, w))
        raw_img = np.clip(raw_img, 0, 16380).astype(np.uint16)
        pattern = (0, 1, 1, 2)
        bl = (512.0, 512.0, 512.0, 512.0)
        ir = (1.0 / 15868.0,) * 4
        wb = (2.7, 1.0, 1.0, 1.6)
        sr, sg, sb = _estimate_bayer_noise_sigmas(raw_img, pattern, bl, ir, wb, iso=40000)
        self.assertTrue(all(np.isfinite(s) and s > 0.0 for s in (sr, sg, sb)))
        self.assertGreater(sr, sg * 1.8)

    def test_fbdd_zero_is_bit_identical_to_disabled(self) -> None:
        rng = np.random.default_rng(123)
        h, w = 96, 96
        raw_img = np.clip(700.0 + rng.normal(0.0, 40.0, (h, w)), 0, 16380).astype(np.uint16)
        raw = _make_synthetic_bayer_raw(raw_img)
        base_flags = FLAG_HOTPIXEL | FLAG_GREEN_EQ | FLAG_HIGHLIGHT_RECOVERY

        out_off = self.demosaicer.demosaic_raw(raw, flags_mask=base_flags, fbdd_strength=0.0)
        out_default = self.demosaicer.demosaic_raw(raw, flags_mask=base_flags, iso=100)
        self.assertIsNotNone(out_off)
        self.assertIsNotNone(out_default)
        assert out_off is not None and out_default is not None
        self.assertTrue(np.array_equal(out_off, out_default))

    def test_fbdd_suppresses_shadow_chroma_spikes_and_preserves_edge(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 128, 128
        # Flat dark shadow on left half (x < 64), bright flat patch on right half (x >= 64)
        base = np.full((h, w), 620.0, dtype=np.float32)
        base[:, 64:] = 8000.0
        noisy = base + rng.normal(0.0, 35.0, (h, w))

        # Inject sparse high-ISO red and blue chroma spikes in flat shadow region
        ys = rng.integers(8, h - 8, size=60)
        xs = rng.integers(8, 56, size=60)
        for y, x in zip(ys, xs):
            # Force onto R (even, even) or B (odd, odd) sites
            ry = int(y) & ~1
            rx = int(x) & ~1
            noisy[ry, rx] += 650.0  # red spike
            noisy[ry + 1, rx + 1] += 650.0  # blue spike

        raw_img = np.clip(noisy, 0, 16380).astype(np.uint16)
        raw = _make_synthetic_bayer_raw(raw_img)
        base_flags = FLAG_GREEN_EQ | FLAG_HIGHLIGHT_RECOVERY

        out_no_fbdd = self.demosaicer.demosaic_raw(raw, flags_mask=base_flags, fbdd_strength=0.0)
        out_fbdd = self.demosaicer.demosaic_raw(
            raw, flags_mask=base_flags | FLAG_FBDD, iso=40000, fbdd_strength=1.0
        )
        self.assertIsNotNone(out_no_fbdd)
        self.assertIsNotNone(out_fbdd)
        assert out_no_fbdd is not None and out_fbdd is not None

        self.assertTrue(np.all(np.isfinite(out_fbdd)))

        # Shadow region (away from border and edge)
        shadow_no = out_no_fbdd[10:h - 10, 10:54, :]
        shadow_fb = out_fbdd[10:h - 10, 10:54, :]

        var_no = float(np.var(shadow_no[:, :, 0] - shadow_no[:, :, 1]))
        var_fb = float(np.var(shadow_fb[:, :, 0] - shadow_fb[:, :, 1]))
        reduction = 1.0 - (var_fb / max(var_no, 1e-12))
        self.assertGreater(reduction, 0.60, f"Expected >60% chroma variance reduction, got {reduction:.1%}")

        # Verify sharp bright edge transition at x=64 is preserved
        edge_no = float(np.mean(out_no_fbdd[20:h - 20, 66, 1] - out_no_fbdd[20:h - 20, 61, 1]))
        edge_fb = float(np.mean(out_fbdd[20:h - 20, 66, 1] - out_fbdd[20:h - 20, 61, 1]))
        self.assertGreater(edge_fb, edge_no * 0.90)

    def test_fbdd_no_checkerboard_g1_g2_divergence(self) -> None:
        rng = np.random.default_rng(99)
        h, w = 128, 128
        # Flat noisy mid-shadow field with realistic WB ratios
        raw_img = np.clip(680.0 + rng.normal(0.0, 30.0, (h, w)), 0, 16380).astype(np.uint16)
        raw = _make_synthetic_bayer_raw(raw_img)
        base_flags = FLAG_HOTPIXEL | FLAG_GREEN_EQ | FLAG_HIGHLIGHT_RECOVERY

        out_no = self.demosaicer.demosaic_raw(raw, flags_mask=base_flags, fbdd_strength=0.0)
        out_fb = self.demosaicer.demosaic_raw(
            raw, flags_mask=base_flags | FLAG_FBDD, iso=40000, fbdd_strength=1.0
        )
        assert out_no is not None and out_fb is not None

        def _g1_g2_residual(arr: np.ndarray) -> float:
            g = arr[10:-10, 10:-10, 1]
            p00, p01 = g[0::2, 0::2], g[0::2, 1::2]
            p10, p11 = g[1::2, 0::2], g[1::2, 1::2]
            return float(np.abs(0.5 * (p01 + p10) - 0.5 * (p00 + p11)).mean())

        res_no = _g1_g2_residual(out_no)
        res_fb = _g1_g2_residual(out_fb)
        # FBDD must strictly reduce G1-vs-G2 checkerboard residual and introduce no lattice bias
        self.assertLess(res_fb, res_no, f"Expected G1/G2 residual drop, got fb={res_fb:.6f} vs no={res_no:.6f}")

        g = out_fb[10:-10, 10:-10, 1]
        p00, p01, p10, p11 = g[0::2, 0::2], g[0::2, 1::2], g[1::2, 0::2], g[1::2, 1::2]
        box = 0.25 * (p00 + p01 + p10 + p11)
        max_phase_bias = max(abs(float((p - box).mean())) for p in (p00, p01, p10, p11))
        self.assertLess(max_phase_bias, 1e-3, f"Checkerboard phase bias too high: {max_phase_bias:.6f}")

    def test_fbdd_shadow_mean_unbiased(self) -> None:
        rng = np.random.default_rng(2026)
        h, w = 128, 128
        # Build neutral post-WB shadow (R=G=B ~= 0.025 pre-scale) with realistic WB gains
        wb = (2.7, 1.0, 1.6, 1.0)
        base = np.empty((h, w), dtype=np.float32)
        base[0::2, 0::2] = 512.0 + 400.0 / wb[0]
        base[0::2, 1::2] = 512.0 + 400.0 / wb[1]
        base[1::2, 0::2] = 512.0 + 400.0 / wb[3]
        base[1::2, 1::2] = 512.0 + 400.0 / wb[2]
        raw_img = np.clip(base + rng.normal(0.0, 28.0, (h, w)), 0, 16380).astype(np.uint16)
        raw = _make_synthetic_bayer_raw(raw_img, wb=wb)
        base_flags = FLAG_HOTPIXEL | FLAG_GREEN_EQ | FLAG_HIGHLIGHT_RECOVERY

        out_no = self.demosaicer.demosaic_raw(raw, flags_mask=base_flags, fbdd_strength=0.0)
        out_fb = self.demosaicer.demosaic_raw(
            raw, flags_mask=base_flags | FLAG_FBDD, iso=40000, fbdd_strength=1.0
        )
        assert out_no is not None and out_fb is not None

        mean_no = out_no[10:-10, 10:-10].mean(axis=(0, 1))
        mean_fb = out_fb[10:-10, 10:-10].mean(axis=(0, 1))
        for ch, name in enumerate(("R", "G", "B")):
            rel_shift = abs(float(mean_fb[ch] - mean_no[ch])) / max(float(mean_no[ch]), 1e-6)
            self.assertLess(
                rel_shift,
                0.10,
                f"Channel {name} shadow mean shifted {rel_shift:.1%} (no={mean_no[ch]:.5f}, fb={mean_fb[ch]:.5f})",
            )

    def test_disabled_demosaicer_returns_none(self) -> None:
        d = WgpuBayerDemosaic()
        d._disabled_reason = "forced_disabled_for_test"
        raw_img = np.full((32, 32), 1000, dtype=np.uint16)
        raw = _make_synthetic_bayer_raw(raw_img)
        self.assertIsNone(d.demosaic_raw(raw, iso=40000))


if __name__ == "__main__":
    unittest.main()
