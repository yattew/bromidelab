"""Focused unit tests for the `film_mode` contract (`film_sim` vs `film_base`)."""

from __future__ import annotations

import unittest

import numpy as np

from bromidelab.contracts import (
    EditParams,
    SourceFingerprint,
    build_cache_key,
    recommend_nr_for_sigma,
)
from bromidelab.models import get_stock_spec
from bromidelab.pipeline.kernels import (
    apply_bloom_and_halation,
    apply_vignette,
    bloom_halation_active,
)


class TestFilmModeContract(unittest.TestCase):
    def test_defaults_and_legacy_modern_film_ignored(self) -> None:
        default_edits = EditParams()
        self.assertEqual(default_edits.film_mode, "film_sim")
        self.assertNotIn("modern_film", EditParams.model_fields)

        sanitized_default = EditParams.sanitize({})
        self.assertEqual(sanitized_default.film_mode, "film_sim")

        legacy_sanitized = EditParams.sanitize({"stock_id": "kodak_gold_200", "modern_film": True})
        self.assertEqual(legacy_sanitized.film_mode, "film_sim")
        self.assertEqual(legacy_sanitized.stock_id, "kodak_gold_200")

        legacy_validated = EditParams.model_validate({"modern_film": True})
        self.assertEqual(legacy_validated.film_mode, "film_sim")

        explicit_base = EditParams.sanitize({"film_mode": "film_base"})
        self.assertEqual(explicit_base.film_mode, "film_base")

        invalid_mode = EditParams.sanitize({"film_mode": "invalid_mode"})
        self.assertEqual(invalid_mode.film_mode, "film_sim")

    def test_bloom_halation_active(self) -> None:
        sim_off = EditParams(film_mode="film_sim", bloom=0.0, halation=0.0)
        sim_bloom = EditParams(film_mode="film_sim", bloom=20.0, halation=0.0)
        sim_hal = EditParams(film_mode="film_sim", bloom=0.0, halation=15.0)
        base_on = EditParams(film_mode="film_base", bloom=40.0, halation=35.0)

        self.assertFalse(bloom_halation_active(sim_off))
        self.assertTrue(bloom_halation_active(sim_bloom))
        self.assertTrue(bloom_halation_active(sim_hal))
        self.assertFalse(bloom_halation_active(base_on))

    def test_apply_bloom_and_halation_bypassed_in_film_base(self) -> None:
        spec = get_stock_spec("kodak_gold_200")
        img = np.full((32, 32, 3), 0.15, dtype=np.float32)
        img[12:20, 12:20, :] = 1.6

        edits_base = EditParams(film_mode="film_base", bloom=45.0, halation=40.0)
        out_base = apply_bloom_and_halation(img, spec, edits_base, ref_width=32)
        np.testing.assert_array_equal(out_base, img)

        edits_sim = EditParams(film_mode="film_sim", bloom=45.0, halation=40.0)
        out_sim = apply_bloom_and_halation(img, spec, edits_sim, ref_width=32)
        self.assertGreater(float(np.max(np.abs(out_sim - img))), 1e-3)

    def test_vignette_still_active_in_film_base(self) -> None:
        img = np.full((32, 32, 3), 0.5, dtype=np.float32)
        edits_base = EditParams(film_mode="film_base", vignette=-50.0)
        out = apply_vignette(img, edits_base)
        corner_mean = float(np.mean(out[0:4, 0:4]))
        center_mean = float(np.mean(out[14:18, 14:18]))
        self.assertLess(corner_mean, center_mean - 0.01)

    def test_recommend_nr_for_sigma_film_mode(self) -> None:
        sigma = 0.008
        sim_c, sim_l = recommend_nr_for_sigma(sigma, film_mode="film_sim")
        base_c, base_l = recommend_nr_for_sigma(sigma, film_mode="film_base")
        self.assertGreater(base_c, sim_c)
        self.assertGreater(base_l, sim_l)

        def_c, def_l = recommend_nr_for_sigma(sigma)
        self.assertEqual((def_c, def_l), (sim_c, sim_l))

    def test_cache_key_differs_between_film_base_and_film_sim(self) -> None:
        fp = SourceFingerprint(size_bytes=12345, mtime_ns=67890)
        ed_sim = EditParams(stock_id="kodak_portra_400", film_mode="film_sim")
        ed_base = EditParams(stock_id="kodak_portra_400", film_mode="film_base")

        key_sim = build_cache_key(
            kind="preview",
            photo_id="p_test",
            source_fp=fp,
            edits=ed_sim,
            quality_edge=960,
        )
        key_base = build_cache_key(
            kind="preview",
            photo_id="p_test",
            source_fp=fp,
            edits=ed_base,
            quality_edge=960,
        )
        self.assertNotEqual(key_sim, key_base)


if __name__ == "__main__":
    unittest.main()
