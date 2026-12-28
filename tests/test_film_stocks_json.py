"""Unit tests for JSON-backed film stock presets, hot-reload, caches, and DR invariants."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest

import numpy as np

from bromidelab import models
from bromidelab.models import (
    EditParams,
    FilmStockSpec,
    get_film_base_profile,
    get_stock_spec,
    get_stocks_content_hash,
    get_stocks_dir,
    reload_stock_specs,
)
from bromidelab.pipeline import fast_lut, kernels

DROPPED_LEGACY_FIELDS: tuple[str, ...] = (
    "halation_threshold_lin",
    "halation_strength",
    "halation_radius_pct",
    "halation_rgb_weights",
    "bloom_strength",
    "bloom_radius_pct",
)


def _copy_default_stocks(dst: Path) -> None:
    src = get_stocks_dir()
    shutil.copytree(src, dst)


class TestFilmStocksJson(unittest.TestCase):
    def tearDown(self) -> None:
        # Always restore the default packaged stock directory after any temp reload test.
        reload_stock_specs()

    def test_all_29_json_files_load_and_drop_legacy_fields(self) -> None:
        self.assertEqual(len(models.STOCK_SPECS), 11)
        self.assertEqual(len(models.STOCK_ORDER), 11)
        self.assertIn("neutral", models.STOCK_SPECS)

        stocks_dir = get_stocks_dir()
        stock_files = sorted(p for p in stocks_dir.glob("*.json") if not p.name.startswith("_"))
        self.assertEqual(len(stock_files), 29)

        model_fields = set(FilmStockSpec.model_fields.keys())
        for legacy in DROPPED_LEGACY_FIELDS:
            self.assertNotIn(legacy, model_fields, f"Dropped field still in FilmStockSpec: {legacy}")

        for path in stock_files:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data.get("stock_id"), path.stem, f"stock_id mismatch in {path.name}")
            for legacy in DROPPED_LEGACY_FIELDS:
                self.assertNotIn(legacy, data, f"Dropped field {legacy!r} found in {path.name}")

        self.assertEqual(set(models.STOCK_ORDER), set(models.STOCK_SPECS.keys()))

    def test_temp_custom_stock_adds_dynamically_and_changes_hash(self) -> None:
        orig_hash = get_stocks_content_hash()
        orig_count = len(models.STOCK_SPECS)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp) / "stocks"
            _copy_default_stocks(tmp_dir)

            base_payload = json.loads((tmp_dir / "neutral.json").read_text(encoding="utf-8"))
            base_payload["stock_id"] = "custom_test_100"
            base_payload["display_name"] = "Custom Test 100"
            (tmp_dir / "custom_test_100.json").write_text(
                json.dumps(base_payload, indent=2),
                encoding="utf-8",
            )

            new_hash = reload_stock_specs(tmp_dir)
            self.assertNotEqual(new_hash, orig_hash)
            self.assertEqual(get_stocks_content_hash(), new_hash)
            # Legacy override dir loads 29 base stocks + 1 custom = 30
            self.assertEqual(len(models.STOCK_SPECS), 30)
            self.assertIn("custom_test_100", models.STOCK_SPECS)
            self.assertIn("custom_test_100", models.STOCK_ORDER)
            self.assertTrue(models.STOCKS_IS_OVERRIDE)

        restored_hash = reload_stock_specs()
        self.assertEqual(restored_hash, orig_hash)
        self.assertEqual(len(models.STOCK_SPECS), orig_count)
        self.assertNotIn("custom_test_100", models.STOCK_SPECS)
        self.assertFalse(models.STOCKS_IS_OVERRIDE)

    def test_missing_neutral_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp) / "stocks"
            _copy_default_stocks(tmp_dir)
            (tmp_dir / "neutral.json").unlink()
            with self.assertRaises(ValueError):
                reload_stock_specs(tmp_dir)

    def test_mismatched_stock_id_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp) / "stocks"
            _copy_default_stocks(tmp_dir)
            gold_path = tmp_dir / "kodak_gold_200.json"
            payload = json.loads(gold_path.read_text(encoding="utf-8"))
            payload["stock_id"] = "wrong_id"
            gold_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                reload_stock_specs(tmp_dir)

    def test_reload_busts_curve_and_lut_caches(self) -> None:
        spec = models.STOCK_SPECS["fine_portrait"]
        edits = EditParams(stock_id=spec.stock_id, film_mode="film_sim")

        # Populate all three caches.
        kernels._get_stock_curve_lut(spec)
        fast_lut.get_float_luts(spec, edits, 0.0)
        fast_lut._get_luts(spec, edits, 0.0)

        self.assertGreater(len(kernels._STOCK_CURVE_CACHE), 0)
        self.assertGreater(len(fast_lut._FLOAT_LUT_CACHE), 0)
        self.assertGreater(len(fast_lut._LUT_CACHE), 0)

        reload_stock_specs()

        self.assertEqual(len(kernels._STOCK_CURVE_CACHE), 0)
        self.assertEqual(len(fast_lut._FLOAT_LUT_CACHE), 0)
        self.assertEqual(len(fast_lut._LUT_CACHE), 0)

    def test_lomochrome_purple_matrix_rows_sum_to_one(self) -> None:
        p = get_stocks_dir() / "lomochrome_purple.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        spec = FilmStockSpec.model_validate(data)
        self.assertIsNotNone(spec.channel_mix_matrix)
        assert spec.channel_mix_matrix is not None
        for r_idx, row in enumerate(spec.channel_mix_matrix):
            self.assertAlmostEqual(
                sum(row),
                1.0,
                delta=1e-3,
                msg=f"lomochrome_purple row {r_idx} sum={sum(row)} != 1.0",
            )

    def test_bw_stocks_have_zero_tint_strengths(self) -> None:
        bw_specs = [s for s in models.STOCK_SPECS.values() if s.is_monochrome]
        self.assertEqual(len(bw_specs), 2)
        for spec in bw_specs:
            self.assertEqual(spec.shadows_strength, 0.0, spec.stock_id)
            self.assertEqual(spec.midtones_strength, 0.0, spec.stock_id)
            self.assertEqual(spec.highlights_strength, 0.0, spec.stock_id)

    def test_neutral_white_point_not_capped(self) -> None:
        neutral = models.STOCK_SPECS["neutral"]
        white = np.ones((1, 1, 3), dtype=np.float32)  # linear 1.0 (sRGB 255)
        out = kernels.apply_hd_tone_curve(white, neutral, 1.0, film_base_w=0.0)
        out_u8 = np.clip(out * 255.0 + 0.5, 0.0, 255.0)
        self.assertGreaterEqual(
            float(np.min(out_u8)),
            254.0,
            f"Neutral white point capped too low: {out_u8.tolist()}",
        )

    def test_film_base_dr_invariant_across_all_29_stocks(self) -> None:
        evs = np.linspace(-6.0, 4.0, 128, dtype=np.float32)
        lin = (0.18 * (2.0 ** evs)).astype(np.float32)
        ramp = np.repeat(lin[None, :, None], 3, axis=2)  # (1, 128, 3)

        # 1. Bloom/halation must be bypassed completely in film_base mode.
        bh_edits = EditParams(film_mode="film_base", bloom=80.0, halation=90.0)
        bh_sample = np.full((16, 16, 3), 2.5, dtype=np.float32)

        for sid in models.STOCK_ORDER:
            spec = models.STOCK_SPECS[sid]
            with self.subTest(stock_id=sid):
                bh_out = kernels.apply_bloom_and_halation(bh_sample, spec, bh_edits, ref_width=16)
                np.testing.assert_array_equal(bh_out, bh_sample)

                sim_curve = kernels.apply_hd_tone_curve(ramp, spec, 1.0, film_base_w=0.0)
                base_curve = kernels.apply_hd_tone_curve(ramp, spec, 1.0, film_base_w=1.0)

                sim_y = np.mean(sim_curve[0], axis=1)
                base_y = np.mean(base_curve[0], axis=1)

                # Highlight rolloff: film_base never clips highlights earlier than film_sim.
                hi_mask = evs >= 1.5
                self.assertLessEqual(
                    float(np.max(base_y[hi_mask])),
                    float(np.max(sim_y[hi_mask])) + 0.03,
                    f"{sid}: film_base clipped highlights higher than film_sim",
                )

                # Shadow preservation: film_base widens the EV span (+0.85 EV headroom)
                # without crushing shadows to black or losing shadow separation.
                sh_mask = evs <= -2.5
                self.assertGreaterEqual(
                    float(np.mean(base_y[sh_mask])),
                    float(np.mean(sim_y[sh_mask])) - 0.02,
                    f"{sid}: film_base crushed shadows excessively below film_sim",
                )
                self.assertGreater(
                    float(base_y[int(np.argmin(np.abs(evs + 2.0)))] - base_y[int(np.argmin(np.abs(evs + 4.0)))]),
                    0.05,
                    f"{sid}: film_base lost shadow tonal separation between -4 EV and -2 EV",
                )

                # Dynamic range span check: film_base remains finite and non-collapsed.
                self.assertTrue(np.isfinite(base_y).all())
                self.assertGreaterEqual(float(base_y[-1] - base_y[0]), float(sim_y[-1] - sim_y[0]) - 0.15)

                # Shadow slope wedge invariant (matches suite_film_sim.py -6..-3 EV check).
                sh_slope_mask = evs <= -3.0
                sh_ev_span = max(1e-5, float(evs[sh_slope_mask][-1] - evs[sh_slope_mask][0]))
                sim_sh_slope = float((sim_y[sh_slope_mask][-1] - sim_y[sh_slope_mask][0]) / sh_ev_span)
                base_sh_slope = float((base_y[sh_slope_mask][-1] - base_y[sh_slope_mask][0]) / sh_ev_span)
                self.assertGreaterEqual(
                    base_sh_slope,
                    sim_sh_slope - 1e-4,
                    f"{sid}: base_sh_slope={base_sh_slope:.5f} < sim_sh_slope={sim_sh_slope:.5f} - 1e-4",
                )

        # 2. Tweaking a stock JSON spec dynamically changes film_base output (legacy override dir).
        target_id = "kodak_portra_400"
        before_spec = FilmStockSpec.model_validate(json.loads((get_stocks_dir() / f"{target_id}.json").read_text(encoding="utf-8")))
        before_base = kernels.apply_hd_tone_curve(ramp, before_spec, 1.0, film_base_w=1.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp) / "stocks"
            _copy_default_stocks(tmp_dir)
            p = tmp_dir / f"{target_id}.json"
            payload = json.loads(p.read_text(encoding="utf-8"))
            payload["shoulder_onset_ev"] = 2.0
            payload["tone_curve_nodes"] = [
                [0.0, 0.05],
                [0.25, 0.30],
                [0.5, 0.55],
                [0.75, 0.80],
                [1.0, 0.94],
            ]
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            reload_stock_specs(tmp_dir)
            after_spec = models.STOCK_SPECS[target_id]
            after_base = kernels.apply_hd_tone_curve(ramp, after_spec, 1.0, film_base_w=1.0)
            self.assertGreater(float(np.max(np.abs(after_base - before_base))), 1e-3)

    def test_neutral_srgb_oetf_ramp_regression(self) -> None:
        neutral = get_stock_spec("neutral")
        srgb_ramp = np.linspace(0.0, 1.0, 11, dtype=np.float32)
        lin_ramp = np.where(
            srgb_ramp <= 0.04045,
            srgb_ramp / 12.92,
            ((srgb_ramp + 0.055) / 1.055) ** 2.4,
        ).astype(np.float32)
        rgb_in = np.repeat(lin_ramp[None, :, None], 3, axis=2)
        out = kernels.apply_hd_tone_curve(rgb_in, neutral, 1.0, film_base_w=0.0)
        out_y = np.mean(out[0], axis=1)

        self.assertAlmostEqual(
            float(out_y[5]),
            0.500,
            delta=0.015,
            msg=f"neutral sRGB 0.50 mapped to {float(out_y[5]):.4f}",
        )
        self.assertAlmostEqual(
            float(out_y[10]),
            1.000,
            delta=0.005,
            msg=f"neutral sRGB 1.00 mapped to {float(out_y[10]):.4f}",
        )
        mae = float(np.mean(np.abs(out_y - srgb_ramp)))
        self.assertLess(mae, 0.03, f"neutral srgb_oetf 11-point ramp MAE={mae:.4f} >= 0.03")

    def test_reload_stock_specs_thread_safety(self) -> None:
        errors: list[BaseException] = []
        stop_event = threading.Event()
        iterations = 50
        expected_hash = get_stocks_content_hash()

        def writer() -> None:
            try:
                for _ in range(iterations):
                    h = reload_stock_specs()
                    if len(h) != 12 or h != expected_hash:
                        raise AssertionError(f"Unexpected content hash during reload: {h!r} != {expected_hash!r}")
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)
            finally:
                stop_event.set()

        def reader() -> None:
            try:
                for _ in range(iterations):
                    neutral = get_stock_spec("neutral")
                    portra = get_stock_spec("fine_portrait")
                    h = get_stocks_content_hash()
                    if neutral.stock_id != "neutral":
                        raise AssertionError(f"Unexpected neutral stock_id: {neutral.stock_id!r}")
                    if portra.stock_id != "fine_portrait":
                        raise AssertionError(f"Unexpected portra stock_id: {portra.stock_id!r}")
                    if h != expected_hash:
                        raise AssertionError(f"Inconsistent hash during concurrent read: {h!r} != {expected_hash!r}")
                    if stop_event.is_set():
                        continue
            except BaseException as exc:  # pragma: no cover - captured for assertion
                errors.append(exc)

        threads = [threading.Thread(target=writer)]
        threads.extend(threading.Thread(target=reader) for _ in range(4))
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)
            self.assertFalse(t.is_alive(), "Thread-safety test thread hung")

        self.assertEqual(errors, [], f"Concurrent reload/lookup raised: {errors!r}")

    def test_film_base_overrides_propagate_to_clarity_and_gpu_params(self) -> None:
        target_id = "kodak_portra_400"
        overrides = {
            "shadow_lift_pts": 55.0,
            "clarity_boost_pts": 40.0,
            "clarity_shadow_edge0": 0.12,
            "clarity_shadow_edge1": 0.38,
        }
        edits = EditParams(stock_id=target_id, film_mode="film_base", clarity=0.0, shadows=0.0)
        base_spec = get_stock_spec(target_id)
        base_params = kernels.compute_film_base_gpu_params(base_spec, edits, film_base_w=1.0)
        base_eff_clarity = kernels.effective_clarity(edits, base_spec)

        # Build a small deterministic gradient image for coarse clarity precomputation.
        xs = np.linspace(0.02, 0.90, 32, dtype=np.float32)
        img = np.repeat(xs[None, :, None], 32, axis=0)
        img = np.repeat(img, 3, axis=2)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp) / "stocks"
            _copy_default_stocks(tmp_dir)
            p = tmp_dir / f"{target_id}.json"
            payload = json.loads(p.read_text(encoding="utf-8"))
            payload["film_base_overrides"] = overrides
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            reload_stock_specs(tmp_dir)
            mod_spec = get_stock_spec(target_id)
            fb = get_film_base_profile(mod_spec)

            self.assertEqual(fb.shadow_lift_pts, 55.0)
            self.assertEqual(fb.clarity_boost_pts, 40.0)
            self.assertEqual(fb.clarity_shadow_edge0, 0.12)
            self.assertEqual(fb.clarity_shadow_edge1, 0.38)

            mod_params = kernels.compute_film_base_gpu_params(mod_spec, edits, film_base_w=1.0)
            self.assertAlmostEqual(mod_params["eff_sh"], 55.0, places=4)
            self.assertNotAlmostEqual(mod_params["eff_sh"], base_params["eff_sh"], places=2)
            self.assertAlmostEqual(mod_params["clarity_shadow_edge0"], 0.12, places=4)
            self.assertAlmostEqual(mod_params["clarity_shadow_edge1"], 0.38, places=4)
            self.assertNotAlmostEqual(
                mod_params["clarity_shadow_edge0"],
                base_params["clarity_shadow_edge0"],
                places=3,
            )
            self.assertNotAlmostEqual(
                mod_params["clarity_shadow_edge1"],
                base_params["clarity_shadow_edge1"],
                places=3,
            )

            mod_eff_clarity = kernels.effective_clarity(edits, mod_spec)
            self.assertAlmostEqual(mod_eff_clarity, 40.0, places=4)
            self.assertNotAlmostEqual(mod_eff_clarity, base_eff_clarity, places=2)

            coarse = kernels.precompute_clarity_coarse(img, mod_spec, edits, ref_width=32)
            self.assertIsNotNone(coarse)
            assert coarse is not None
            luma_blur, h, w = coarse
            self.assertEqual((h, w), (32, 32))
            self.assertTrue(np.isfinite(luma_blur).all())

            # Zeroing clarity_boost_pts via overrides should suppress coarse clarity when edits.clarity == 0.
            payload["film_base_overrides"] = {**overrides, "clarity_boost_pts": 0.0}
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            reload_stock_specs(tmp_dir)
            zero_spec = get_stock_spec(target_id)
            self.assertAlmostEqual(kernels.effective_clarity(edits, zero_spec), 0.0, places=4)
            self.assertIsNone(kernels.precompute_clarity_coarse(img, zero_spec, edits, ref_width=32))


if __name__ == "__main__":
    unittest.main()
