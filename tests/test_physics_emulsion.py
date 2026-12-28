"""Comprehensive unittest suite for the standalone photochemical spectral emulsion engine."""

from __future__ import annotations

import math
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from bromidelab.pipeline.physics_emulsion import (
    M_REC2020_TO_XYZ,
    M_SRGB_TO_XYZ,
    M_XYZ_TO_REC2020,
    PAPER_FILES,
    EmulsionModel,
    PhysicsParams,
)


def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _srgb_to_lab_d65(srgb: np.ndarray) -> np.ndarray:
    lin = _srgb_to_linear(srgb)
    xyz = lin @ M_SRGB_TO_XYZ.T
    wp = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
    xr = np.maximum(xyz / wp, 0.0)
    eps = (6.0 / 29.0) ** 3
    kappa = (29.0 / 3.0) ** 3
    f = np.where(xr > eps, np.cbrt(xr), (kappa * xr + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _delta_e_00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Exact CIEDE2000 color difference (Sharma, Wu, Dalal 2005) in NumPy."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    C1 = np.sqrt(a1 * a1 + b1 * b1)
    C2 = np.sqrt(a2 * a2 + b2 * b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7)))

    ap1 = (1.0 + G) * a1
    ap2 = (1.0 + G) * a2
    Cp1 = np.sqrt(ap1 * ap1 + b1 * b1)
    Cp2 = np.sqrt(ap2 * ap2 + b2 * b2)

    hp1 = np.degrees(np.arctan2(b1, ap1)) % 360.0
    hp2 = np.degrees(np.arctan2(b2, ap2)) % 360.0

    dLp = L2 - L1
    dCp = Cp2 - Cp1

    prod = Cp1 * Cp2
    dhp_raw = hp2 - hp1
    dhp = np.where(
        prod == 0.0,
        0.0,
        np.where(
            np.abs(dhp_raw) <= 180.0,
            dhp_raw,
            np.where(dhp_raw > 180.0, dhp_raw - 360.0, dhp_raw + 360.0),
        ),
    )
    dHp = 2.0 * np.sqrt(np.maximum(prod, 0.0)) * np.sin(np.radians(0.5 * dhp))

    Lp_bar = 0.5 * (L1 + L2)
    Cp_bar = 0.5 * (Cp1 + Cp2)
    hp_sum = hp1 + hp2
    hp_bar = np.where(
        prod == 0.0,
        hp_sum,
        np.where(
            np.abs(hp1 - hp2) <= 180.0,
            0.5 * hp_sum,
            np.where(hp_sum < 360.0, 0.5 * (hp_sum + 360.0), 0.5 * (hp_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hp_bar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hp_bar))
        + 0.32 * np.cos(np.radians(3.0 * hp_bar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hp_bar - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((hp_bar - 275.0) / 25.0) ** 2))
    Cp_bar7 = Cp_bar**7
    R_C = 2.0 * np.sqrt(Cp_bar7 / (Cp_bar7 + 25.0**7))
    lm50 = (Lp_bar - 50.0) ** 2
    S_L = 1.0 + (0.015 * lm50) / np.sqrt(20.0 + lm50)
    S_C = 1.0 + 0.045 * Cp_bar
    S_H = 1.0 + 0.015 * Cp_bar * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    tL = dLp / S_L
    tC = dCp / S_C
    tH = dHp / S_H
    return np.sqrt(np.maximum(tL * tL + tC * tC + tH * tH + R_T * tC * tH, 0.0))


def _psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-16:
        return float("inf")
    return 10.0 * math.log10(1.0 / mse)


def _srgb_lin_to_rec2020_lin(srgb_lin: np.ndarray) -> np.ndarray:
    return (srgb_lin @ M_SRGB_TO_XYZ.T) @ M_XYZ_TO_REC2020.T


def _build_test_patches() -> np.ndarray:
    """Diverse linear Rec.2020 patches: neutrals, gradients, skin, sky, foliage, primaries."""
    rng = np.random.default_rng(2026)
    neutrals = np.geomspace(0.002, 12.0, 24)
    neutral_rgb = np.repeat(neutrals[:, None], 3, axis=1)

    srgb_named = np.array(
        [
            [0.55, 0.30, 0.20],  # light skin
            [0.24, 0.11, 0.07],  # dark skin
            [0.14, 0.34, 0.72],  # blue sky
            [0.09, 0.26, 0.06],  # foliage
            [0.72, 0.55, 0.12],  # goldenrod
            [0.65, 0.10, 0.12],  # crimson
            [0.10, 0.50, 0.45],  # teal
            [0.35, 0.15, 0.45],  # purple
            [0.85, 0.85, 0.85],  # light gray
            [0.03, 0.03, 0.03],  # shadow gray
            [0.95, 0.05, 0.05],  # saturated red
            [0.05, 0.90, 0.08],  # saturated green
            [0.05, 0.10, 0.95],  # saturated blue
        ],
        dtype=np.float64,
    )
    named_2020 = _srgb_lin_to_rec2020_lin(srgb_named)
    # Random interior HDR colors (0..8 linear).
    rand_srgb = rng.uniform(0.02, 0.95, (128, 3)) * np.geomspace(0.05, 4.0, 128)[:, None]
    rand_2020 = _srgb_lin_to_rec2020_lin(rand_srgb)
    # Smooth gradient sweep.
    t = np.linspace(0.0, 1.0, 64)
    grad_srgb = np.stack([t, 0.5 * (1.0 - t) + 0.18, 0.2 + 0.6 * t * t], axis=-1)
    grad_2020 = _srgb_lin_to_rec2020_lin(grad_srgb)

    return np.concatenate([neutral_rgb, named_2020, rand_2020, grad_2020], axis=0).astype(np.float32)


class TestPhysicsEmulsion(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = EmulsionModel.cached("Gold200")
        cls.default_params = PhysicsParams()
        cls.patches = _build_test_patches()

    def test_01_datasheet_loading_and_midscale_reconstruction(self) -> None:
        diag = self.model.calibration_diagnostics("endura_premier")
        print(
            f"\n[Diag] midscale RMSE={diag['midscale_rmse_density']:.6f} D, "
            f"max_abs={diag['midscale_max_abs_density']:.6f} D, "
            f"logH_mid={[round(v, 4) for v in diag['logH_mid']]}, "
            f"white_d65_xyz_err={diag['white_d65_flat_xyz_error']:.2e}, "
            f"cc_gains={[round(v, 4) for v in diag['enlarger_cc_gains']]}, "
            f"paper_mid_lab={[round(v, 3) for v in diag['paper_mid_lab_d65']]}, "
            f"wgpu={diag['wgpu_available']}"
        )
        self.assertLess(diag["midscale_rmse_density"], 0.015)
        self.assertLess(diag["white_d65_flat_xyz_error"], 1e-6)
        self.assertAlmostEqual(diag["paper_mid_lab_d65"][1], 0.0, delta=0.1)
        self.assertAlmostEqual(diag["paper_mid_lab_d65"][2], 0.0, delta=0.1)

    def test_02_neutral_gray_ramp_monotonic_and_balanced(self) -> None:
        ramp_vals = np.array([0.001, 0.005, 0.02, 0.05, 0.18, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float32)
        ramp = np.repeat(ramp_vals[:, None], 3, axis=1)
        out_srgb = self.model.apply_linear_rec2020(ramp, self.default_params, backend="cpu")
        self.assertTrue(np.all(np.isfinite(out_srgb)))

        lum = out_srgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        # Strictly monotonically increasing luminance across 0.001..16.0.
        diffs = np.diff(lum)
        self.assertTrue(np.all(diffs > 0.0), f"Non-monotonic luminance diffs: {diffs}")

        mid_idx = int(np.where(np.isclose(ramp_vals, 0.18))[0][0])
        mid_srgb = out_srgb[mid_idx]
        mid_lab = _srgb_to_lab_d65(mid_srgb)
        print(
            f"\n[Neutral Ramp] 0.18 -> sRGB={np.round(mid_srgb, 4).tolist()}, "
            f"Lab={np.round(mid_lab, 3).tolist()}, "
            f"0.001->{lum[0]:.4f}, 16.0->{lum[-1]:.4f}"
        )
        self.assertGreaterEqual(float(lum[mid_idx]), 0.40)
        self.assertLessEqual(float(lum[mid_idx]), 0.56)
        self.assertLess(abs(float(mid_lab[1])), 1.0)
        self.assertLess(abs(float(mid_lab[2])), 1.0)

    def test_03_all_papers_and_pure_scanner(self) -> None:
        for pname in PAPER_FILES:
            p = PhysicsParams(paper_name=pname, paper_blend=1.0)
            out = self.model.apply_linear_rec2020(self.patches, p, backend="cpu")
            self.assertTrue(np.all(np.isfinite(out)), f"NaN/Inf for paper={pname}")
            self.assertGreaterEqual(float(out.min()), 0.0)
            self.assertLessEqual(float(out.max()), 1.0)
            diag = self.model.calibration_diagnostics(pname)
            print(
                f"  paper={pname:24s} hd_src={diag['paper_hd_source']:42s} "
                f"mid_lin={np.round(diag['mid_print_linear_srgb'], 4).tolist()}"
            )

        # Pure scanner path (paper_blend = 0.0).
        p_scan = PhysicsParams(paper_blend=0.0)
        out_scan = self.model.apply_linear_rec2020(self.patches, p_scan, backend="cpu")
        self.assertTrue(np.all(np.isfinite(out_scan)))
        self.assertGreaterEqual(float(out_scan.min()), 0.0)
        self.assertLessEqual(float(out_scan.max()), 1.0)

    def test_04_direct_vs_baked_lut_parity(self) -> None:
        t0 = time.perf_counter()
        lut1d, lut3d = self.model.bake_lut(self.default_params, size=33, backend="cpu")
        cpu_bake_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(lut1d.shape, (4096, 4))
        self.assertEqual(lut3d.shape, (33, 33, 33, 4))
        self.assertEqual(lut3d.dtype, np.float32)
        self.assertFalse(lut3d.flags.writeable)

        direct = self.model.apply_linear_rec2020(self.patches, self.default_params, backend="cpu")
        looked = self.model.apply_baked_lut(self.patches, lut3d, backend="cpu")
        de = _delta_e_00(_srgb_to_lab_d65(direct), _srgb_to_lab_d65(looked))
        mean_de = float(np.mean(de))
        p95_de = float(np.percentile(de, 95))
        max_de = float(np.max(de))
        print(
            f"\n[Direct vs 33^3 LUT] CPU bake={cpu_bake_ms:.1f} ms | "
            f"mean dE00={mean_de:.4f}, p95={p95_de:.4f}, max={max_de:.4f}"
        )
        self.assertLess(mean_de, 0.5)
        self.assertLess(p95_de, 1.5)
        self.assertLess(cpu_bake_ms, 200.0)

        # Also verify .cube export produces valid header and exact line count.
        with tempfile.TemporaryDirectory() as td:
            cube_path = Path(td) / "gold200.cube"
            self.model.export_cube(lut3d, cube_path, title="Gold 200 Test")
            lines = cube_path.read_text(encoding="utf-8").splitlines()
            self.assertIn("LUT_3D_SIZE 33", lines)
            data_lines = [ln for ln in lines if ln and not ln[0].isalpha()]
            self.assertEqual(len(data_lines), 33**3)

    def test_05_film_base_preserves_superwhite_slope(self) -> None:
        hdr = np.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [4.0, 4.0, 4.0]], dtype=np.float32)
        p_base = PhysicsParams(paper_blend=0.0, paper_gamma=0.88)
        p_print = PhysicsParams(paper_blend=1.0, paper_gamma=1.0)
        lin_base = self.model.apply_to_linear_srgb(hdr, p_base, film_base=True, backend="cpu")
        lin_print = self.model.apply_to_linear_srgb(hdr, p_print, film_base=False, backend="cpu")

        slope_base_1_2 = float(np.mean(lin_base[1] - lin_base[0]))
        slope_base_2_4 = float(np.mean(lin_base[2] - lin_base[1]))
        slope_print_1_2 = float(np.mean(lin_print[1] - lin_print[0]))
        slope_print_2_4 = float(np.mean(lin_print[2] - lin_print[1]))
        print(
            f"\n[Film Base HDR] base lin={np.round(lin_base.mean(1), 4).tolist()} "
            f"print lin={np.round(lin_print.mean(1), 4).tolist()}"
        )
        self.assertGreater(slope_base_1_2, slope_print_1_2 * 2.0)
        self.assertGreater(slope_base_2_4, slope_print_2_4 * 2.0)

    def test_06_out_of_gamut_and_hdr_safety(self) -> None:
        extremes = np.array(
            [
                [0.0, 0.0, 0.0],
                [32.0, 32.0, 32.0],
                [-1.0, -0.5, -2.0],
                [10.0, -0.5, 0.0],
                [1.0, 0.0, 0.0],  # pure Rec.2020 red
                [0.0, 1.0, 0.0],  # pure Rec.2020 green
                [0.0, 0.0, 1.0],  # pure Rec.2020 blue
                [32.0, 0.0, 0.0],
                [0.0, 32.0, 0.0],
                [0.0, 0.0, 32.0],
                [float("nan"), 0.18, 0.18],
            ],
            dtype=np.float32,
        )
        out = self.model.apply_linear_rec2020(extremes, self.default_params, backend="cpu")
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        # Also test WGPU handles extreme values safely if available.
        out_gpu = self.model.apply_linear_rec2020(extremes, self.default_params, backend="auto")
        self.assertTrue(np.all(np.isfinite(out_gpu)))
        self.assertGreaterEqual(float(out_gpu.min()), 0.0)
        self.assertLessEqual(float(out_gpu.max()), 1.0)

    def test_07_cpu_wgpu_parity_and_speed(self) -> None:
        diag = self.model.calibration_diagnostics("endura_premier")
        if not diag["wgpu_available"]:
            self.skipTest(f"WGPU unavailable: {diag['wgpu_unavailable_reason']}")

        # 1. Direct emulsion_forward CPU vs WGPU parity (including mixed paper_blend, print, scanner).
        test_img = np.random.default_rng(7).uniform(0.0, 4.0, (256, 256, 3)).astype(np.float32)
        for label, params in [
            ("default_blend0.6", self.default_params),
            ("print_only", PhysicsParams(paper_blend=1.0, paper_name="crystal_archive_dp_ii")),
            ("scanner_only", PhysicsParams(paper_blend=0.0)),
            ("portra_wb", PhysicsParams(paper_blend=1.0, paper_name="portra_endura", wb_shift_r_log=0.08, wb_shift_b_log=-0.06, ev_offset=0.5)),
        ]:
            # Warmup once before timing.
            if label == "default_blend0.6":
                _ = self.model.apply_linear_rec2020(self.patches[:8], params, backend="wgpu")
            t0 = time.perf_counter()
            cpu_out = self.model.apply_linear_rec2020(test_img, params, backend="cpu")
            cpu_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            gpu_out = self.model.apply_linear_rec2020(test_img, params, backend="wgpu")
            gpu_ms = (time.perf_counter() - t1) * 1000.0

            max_diff = float(np.max(np.abs(cpu_out - gpu_out)))
            psnr = _psnr_db(cpu_out, gpu_out)
            de = _delta_e_00(_srgb_to_lab_d65(cpu_out[::4, ::4]), _srgb_to_lab_d65(gpu_out[::4, ::4]))
            mean_de = float(np.mean(de))
            print(
                f"\n[Parity {label:16s}] 256x256 CPU={cpu_ms:.1f} ms WGPU={gpu_ms:.1f} ms | "
                f"max|diff|={max_diff:.2e}, PSNR={psnr:.1f} dB, mean dE00={mean_de:.5f}"
            )
            self.assertLess(mean_de, 0.001)
            self.assertGreater(psnr, 120.0)

        # 2. bake_lut 33^3 CPU vs WGPU parity + speed.
        t0 = time.perf_counter()
        lut1d_c, lut3d_c = self.model.bake_lut(self.default_params, size=33, backend="cpu")
        cpu_bake_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        lut1d_g, lut3d_g = self.model.bake_lut(self.default_params, size=33, backend="wgpu")
        gpu_bake_ms = (time.perf_counter() - t1) * 1000.0
        bake_max_diff = float(np.max(np.abs(lut3d_c - lut3d_g)))
        bake_psnr = _psnr_db(lut3d_c[..., :3], lut3d_g[..., :3])
        lut1d_max_diff = float(np.max(np.abs(lut1d_c - lut1d_g)))
        print(
            f"[Bake 33^3 Parity] CPU={cpu_bake_ms:.1f} ms WGPU={gpu_bake_ms:.1f} ms | "
            f"lut3d max|diff|={bake_max_diff:.2e}, PSNR={bake_psnr:.1f} dB, lut1d max|diff|={lut1d_max_diff:.2e}"
        )
        self.assertGreater(bake_psnr, 60.0)
        self.assertLess(bake_max_diff, 1e-3)

        # 3. apply_baked_lut CPU vs WGPU parity.
        t0 = time.perf_counter()
        app_c = self.model.apply_baked_lut(test_img, lut3d_c, backend="cpu")
        cpu_app_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        app_g = self.model.apply_baked_lut(test_img, lut3d_g, backend="wgpu")
        gpu_app_ms = (time.perf_counter() - t1) * 1000.0
        app_max_diff = float(np.max(np.abs(app_c - app_g)))
        app_psnr = _psnr_db(app_c, app_g)
        print(
            f"[Apply LUT3D Parity] 256x256 CPU={cpu_app_ms:.1f} ms WGPU={gpu_app_ms:.1f} ms | "
            f"max|diff|={app_max_diff:.2e}, PSNR={app_psnr:.1f} dB"
        )
        self.assertGreater(app_psnr, 60.0)
        self.assertLess(app_max_diff, 1e-3)

    def test_08_real_patch_color_and_contrast_quality(self) -> None:
        srgb_named = {
            "blk": [0.002, 0.002, 0.002],
            "mid": [0.18, 0.18, 0.18],
            "wht": [1.0, 1.0, 1.0],
            "RED": [0.50, 0.05, 0.05],
            "YEL": [0.60, 0.40, 0.10],
            "SKIN": [0.35, 0.20, 0.15],
        }
        keys = list(srgb_named)
        patches_2020 = _srgb_lin_to_rec2020_lin(np.array([srgb_named[k] for k in keys], dtype=np.float64)).astype(np.float32)
        lum_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

        configs = [
            ("scanner_0.0", PhysicsParams(paper_blend=0.0), True),
            ("default_b0.6_endura", PhysicsParams(), True),
            ("b0.6_dp_ii", PhysicsParams(paper_blend=0.6, paper_name="crystal_archive_dp_ii"), True),
            ("endura_1.0", PhysicsParams(paper_blend=1.0, paper_name="endura_premier"), True),
            ("dp_ii_1.0", PhysicsParams(paper_blend=1.0, paper_name="crystal_archive_dp_ii"), False),
            ("portra_1.0", PhysicsParams(paper_blend=1.0, paper_name="portra_endura"), False),
            ("type_ca_1.0", PhysicsParams(paper_blend=1.0, paper_name="crystal_archive_type_ca"), False),
        ]
        print("")
        for label, params, strict_white in configs:
            out = self.model.apply_linear_rec2020(patches_2020, params, backend="cpu")
            res = {k: out[i] for i, k in enumerate(keys)}
            blk = res["blk"]
            mid = res["mid"]
            wht = res["wht"]
            red = res["RED"]
            yel = res["YEL"]
            skin = res["SKIN"]
            blk_l = float(blk @ lum_w)
            mid_l = float(mid @ lum_w)
            wht_l = float(wht @ lum_w)
            contrast = wht_l - blk_l
            print(
                f"  [Patch {label:19s}] blk={np.round(blk,3).tolist()} mid={mid_l:.3f} "
                f"wht={wht_l:.3f} C={contrast:.3f} RED={np.round(red,3).tolist()} "
                f"YEL={np.round(yel,3).tolist()} SKIN={np.round(skin,3).tolist()}"
            )
            # Crisp deep neutral black (no gray/cyan milk).
            self.assertLess(blk_l, 0.045, f"{label}: lifted black {blk}")
            self.assertLessEqual(float(blk.max() - blk.min()), 0.015, f"{label}: cast black {blk}")
            # Anchored mid-gray.
            self.assertGreaterEqual(mid_l, 0.42, f"{label}: dark mid {mid}")
            self.assertLessEqual(mid_l, 0.50, f"{label}: bright mid {mid}")
            # Clean bright white & contrast (soft portrait papers have slightly lower physical D-min rolloff).
            if strict_white:
                self.assertGreaterEqual(wht_l, 0.88, f"{label}: dull white {wht}")
                self.assertGreaterEqual(contrast, 0.86, f"{label}: low contrast {contrast:.3f}")
            else:
                self.assertGreaterEqual(wht_l, 0.855, f"{label}: dull white {wht}")
                self.assertGreaterEqual(contrast, 0.85, f"{label}: low contrast {contrast:.3f}")
            # Warm clean red (never pink B > G + 0.08).
            self.assertGreater(float(red[0]), float(red[1]), f"{label}: red R<=G {red}")
            self.assertGreater(float(red[0]), float(red[2]), f"{label}: red R<=B {red}")
            self.assertLessEqual(float(red[2] - red[1]), 0.08, f"{label}: pink red {red}")
            # Rich golden yellow.
            self.assertTrue(float(yel[0]) > float(yel[1]) > float(yel[2]), f"{label}: bad yellow {yel}")
            if params.paper_name == "endura_premier" and params.paper_blend >= 0.6:
                self.assertLess(float(yel[2]), 0.22, f"{label}: muddy yellow {yel}")
            # Healthy warm skin.
            self.assertTrue(float(skin[0]) > float(skin[1]) > float(skin[2]), f"{label}: bad skin {skin}")

    def test_09_all_tier1_negative_stocks_and_kodak2393(self) -> None:
        ramp_vals = np.array([0.002, 0.01, 0.04, 0.18, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float32)
        ramp = np.repeat(ramp_vals[:, None], 3, axis=1)
        lum_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        test_img = np.random.default_rng(19).uniform(0.0, 4.0, (128, 128, 3)).astype(np.float32)
        wgpu_ok = self.model.calibration_diagnostics("endura_premier")["wgpu_available"]

        specs = [
            ("Portra400", None, PhysicsParams(paper_name="endura_premier", paper_blend=0.6)),
            ("Ektar100", None, PhysicsParams(paper_name="crystal_archive_dp_ii", paper_blend=0.6)),
            ("Pro400H", None, PhysicsParams(paper_name="portra_endura", paper_blend=0.6)),
            ("Vision3_500T", "cinema_negative", PhysicsParams(paper_name="kodak_2393", paper_blend=1.0)),
            ("Vision3_500T", "cinema_negative", PhysicsParams(paper_name="neutral_scan")),
            ("Gold200", None, PhysicsParams(paper_name="direct_scan")),
        ]
        print("")
        for stock, proc, params in specs:
            mdl = EmulsionModel.cached(stock, process=proc)
            diag = mdl.calibration_diagnostics(params.paper_name)
            out_ramp = mdl.apply_linear_rec2020(ramp, params, backend="cpu")
            self.assertTrue(np.all(np.isfinite(out_ramp)), f"{stock}/{params.paper_name}: NaN/Inf")
            lum = out_ramp @ lum_w
            self.assertTrue(np.all(np.diff(lum) > 0.0), f"{stock}/{params.paper_name}: non-monotonic ramp {lum}")
            mid_srgb = out_ramp[3]
            mid_lab = _srgb_to_lab_d65(mid_srgb)
            print(
                f"  [{stock:12s} | {params.paper_name:21s} | {mdl.process:15s} | ssf={mdl.ssf_source:22s}] "
                f"mid_L={mid_lab[0]:.2f} a={mid_lab[1]:+.2f} b={mid_lab[2]:+.2f} "
                f"blk={lum[0]:.3f} wht={lum[-1]:.3f}"
            )
            self.assertGreaterEqual(float(lum[3]), 0.35, f"{stock}/{params.paper_name}: dark mid {mid_srgb}")
            self.assertLessEqual(float(lum[3]), 0.60, f"{stock}/{params.paper_name}: bright mid {mid_srgb}")

            if wgpu_ok:
                cpu_out = mdl.apply_linear_rec2020(test_img, params, backend="cpu")
                gpu_out = mdl.apply_linear_rec2020(test_img, params, backend="wgpu")
                psnr = _psnr_db(cpu_out, gpu_out)
                de = _delta_e_00(_srgb_to_lab_d65(cpu_out[::2, ::2]), _srgb_to_lab_d65(gpu_out[::2, ::2]))
                mean_de = float(np.mean(de))
                self.assertGreater(psnr, 120.0, f"{stock}/{params.paper_name}: PSNR={psnr:.1f}")
                self.assertLess(mean_de, 0.001, f"{stock}/{params.paper_name}: mean dE00={mean_de:.5f}")
                print(f"    -> WGPU parity PSNR={psnr:.1f} dB, mean dE00={mean_de:.5f}")

        # Verify neutral_scan / direct_scan match paper_blend=0.0 exactly.
        p_alias = self.model.apply_linear_rec2020(ramp, PhysicsParams(paper_name="neutral_scan", paper_blend=1.0), backend="cpu")
        p_zero = self.model.apply_linear_rec2020(ramp, PhysicsParams(paper_blend=0.0), backend="cpu")
        self.assertLess(float(np.max(np.abs(p_alias - p_zero))), 1e-6)

    def test_10_e6_reversal_provia100f_and_velvia50(self) -> None:
        ramp_vals = np.array([0.002, 0.01, 0.04, 0.18, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float32)
        ramp = np.repeat(ramp_vals[:, None], 3, axis=1)
        lum_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        test_img = np.random.default_rng(23).uniform(0.0, 4.0, (128, 128, 3)).astype(np.float32)
        wgpu_ok = self.model.calibration_diagnostics("endura_premier")["wgpu_available"]

        print("")
        for stock in ("Provia100F", "Velvia50"):
            mdl = EmulsionModel.cached(stock)
            self.assertEqual(mdl.process, "e6_reversal")
            params = PhysicsParams(tone_contrast=0.08, black_lift=0.002, warmth_b=0.03)
            out_ramp = mdl.apply_linear_rec2020(ramp, params, backend="cpu")
            self.assertTrue(np.all(np.isfinite(out_ramp)))
            lum = out_ramp @ lum_w
            # Positive transparency: bright input MUST produce bright output (non-decreasing everywhere, strict through 1.0 before E-6 highlight clip).
            self.assertTrue(np.all(np.diff(lum) >= 0.0), f"{stock}: non-monotonic reversal ramp {lum}")
            self.assertTrue(np.all(np.diff(lum[:6]) > 0.0), f"{stock}: flat mid reversal ramp {lum}")
            self.assertGreater(float(lum[-1]), float(lum[0]) + 0.70)
            mid_lab = _srgb_to_lab_d65(out_ramp[3])
            print(
                f"  [E-6 {stock:10s} | ssf={mdl.ssf_source:22s}] "
                f"mid_L={mid_lab[0]:.2f} a={mid_lab[1]:+.2f} b={mid_lab[2]:+.2f} "
                f"blk={lum[0]:.3f} wht={lum[-1]:.3f}"
            )
            # Neutral mid-gray sanity (without warmth shift).
            mid_neutral = mdl.apply_linear_rec2020(ramp[3:4], PhysicsParams(), backend="cpu")[0]
            mn_lab = _srgb_to_lab_d65(mid_neutral)
            self.assertGreaterEqual(float(mn_lab[0]), 40.0)
            self.assertLessEqual(float(mn_lab[0]), 58.0)
            self.assertLess(abs(float(mn_lab[1])), 1.5)
            self.assertLess(abs(float(mn_lab[2])), 1.5)

            if wgpu_ok:
                cpu_out = mdl.apply_linear_rec2020(test_img, params, backend="cpu")
                gpu_out = mdl.apply_linear_rec2020(test_img, params, backend="wgpu")
                psnr = _psnr_db(cpu_out, gpu_out)
                de = _delta_e_00(_srgb_to_lab_d65(cpu_out[::2, ::2]), _srgb_to_lab_d65(gpu_out[::2, ::2]))
                mean_de = float(np.mean(de))
                self.assertGreater(psnr, 120.0, f"{stock}: PSNR={psnr:.1f}")
                self.assertLess(mean_de, 0.001, f"{stock}: mean dE00={mean_de:.5f}")
                print(f"    -> WGPU parity PSNR={psnr:.1f} dB, mean dE00={mean_de:.5f}")

    def test_11_bw_panchromatic_and_bake_lut_all_processes(self) -> None:
        ramp_vals = np.array([0.001, 0.005, 0.02, 0.05, 0.18, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float32)
        ramp = np.repeat(ramp_vals[:, None], 3, axis=1)
        test_img = np.random.default_rng(31).uniform(0.0, 4.0, (128, 128, 3)).astype(np.float32)
        wgpu_ok = self.model.calibration_diagnostics("endura_premier")["wgpu_available"]

        bw = EmulsionModel.from_bw("TriX_400", gamma=0.70, dmax=2.5, dmin=0.08)
        self.assertEqual(bw.process, "bw_panchromatic")
        out_ramp = bw.apply_linear_rec2020(ramp, PhysicsParams(), backend="cpu")
        self.assertTrue(np.all(np.isfinite(out_ramp)))
        self.assertTrue(np.all(np.diff(out_ramp[:, 0]) > 0.0))
        # Exact achromaticity when tint=(1,1,1) and warmth_b=0.
        out_color = bw.apply_linear_rec2020(test_img, PhysicsParams(), backend="cpu")
        spread = float(np.max(np.max(out_color, axis=-1) - np.min(out_color, axis=-1)))
        self.assertLess(spread, 1e-6)
        if wgpu_ok:
            p_tone = PhysicsParams(tone_contrast=0.1, black_lift=0.005, warmth_b=0.04)
            cpu_out = bw.apply_linear_rec2020(test_img, p_tone, backend="cpu")
            gpu_out = bw.apply_linear_rec2020(test_img, p_tone, backend="wgpu")
            psnr = _psnr_db(cpu_out, gpu_out)
            de = _delta_e_00(_srgb_to_lab_d65(cpu_out[::2, ::2]), _srgb_to_lab_d65(gpu_out[::2, ::2]))
            mean_de = float(np.mean(de))
            self.assertGreater(psnr, 120.0, f"B&W: PSNR={psnr:.1f}")
            self.assertLess(mean_de, 0.001, f"B&W: mean dE00={mean_de:.5f}")
            print(f"\n  [B&W TriX_400] spread={spread:.2e}, WGPU parity PSNR={psnr:.1f} dB, mean dE00={mean_de:.5f}")

        # Verify bake_lut(size=33) works cleanly for all 4 processes.
        for label, mdl, params in [
            ("c41_negative", EmulsionModel.cached("Gold200"), PhysicsParams()),
            ("cinema_negative", EmulsionModel.cached("Vision3_500T"), PhysicsParams(paper_name="kodak_2393", paper_blend=1.0)),
            ("e6_reversal", EmulsionModel.cached("Provia100F"), PhysicsParams()),
            ("bw_panchromatic", bw, PhysicsParams()),
        ]:
            lut1d, lut3d = mdl.bake_lut(params, size=33, backend="auto")
            self.assertEqual(lut1d.shape, (4096, 4), label)
            self.assertEqual(lut3d.shape, (33, 33, 33, 4), label)
            self.assertTrue(np.all(np.isfinite(lut3d)), label)
            self.assertGreaterEqual(float(lut3d[..., :3].min()), 0.0, label)
            self.assertLessEqual(float(lut3d[..., :3].max()), 1.0, label)


if __name__ == "__main__":
    unittest.main()
