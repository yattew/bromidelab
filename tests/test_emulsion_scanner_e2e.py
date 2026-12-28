"""End-to-end tests for the Phase 4 brand-free JSON-driven Emulsion x Scanner engine."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import numpy as np

from bromidelab import models
from bromidelab.models import (
    EditParams,
    SCANNER_ORDER,
    SCANNER_SPECS,
    STOCK_ORDER,
    STOCK_SPECS,
    get_stock_spec,
    resolve_scanner_id,
)
from bromidelab.pipeline.fast_lut import fast_film_sim, get_float_luts

REPO_ROOT = Path(__file__).resolve().parents[1]
_BRAND_RE = re.compile(
    r"kodak|fuji|\bportra\b|gold.?200|ektar|provia|velvia|cinestill|vision3|\btrix\b|\btri-x\b|ilford|hp5|endura|crystal.?archive|2393",
    re.IGNORECASE,
)


class TestEmulsionScannerE2E(unittest.TestCase):
    def test_01_roster_and_scanners_loaded(self) -> None:
        self.assertEqual(len(STOCK_ORDER), 11)
        self.assertEqual(STOCK_ORDER[0], "neutral")
        self.assertEqual(STOCK_SPECS["neutral"].engine, "legacy")
        for sid in STOCK_ORDER[1:]:
            spec = STOCK_SPECS[sid]
            self.assertEqual(spec.engine, "physics", sid)
            self.assertIsNotNone(spec.default_scanner, sid)
            self.assertIn(spec.default_scanner, SCANNER_SPECS, sid)
        self.assertEqual(len(SCANNER_ORDER), 5)
        self.assertEqual(
            list(SCANNER_ORDER),
            ["flat", "matte", "gloss", "lustre", "cinema"],
        )
        for sc_id in SCANNER_ORDER:
            sc = SCANNER_SPECS[sc_id]
            for txt in (sc.scanner_id, sc.display_name, sc.tagline):
                self.assertNotRegex(txt.lower(), r"\b(scan|paper|print)\b", f"Forbidden word in {sc_id}: {txt!r}")

    def test_02_zero_brand_strings_in_runtime_files(self) -> None:
        targets: list[Path] = [
            REPO_ROOT / "src" / "bromidelab" / "pipeline" / "physics_emulsion.py",
            REPO_ROOT / "src" / "bromidelab" / "pipeline" / "shaders" / "physics_emulsion.wgsl",
        ]
        targets += sorted((REPO_ROOT / "src" / "bromidelab" / "data" / "emulsions").glob("*.json"))
        targets += sorted((REPO_ROOT / "src" / "bromidelab" / "data" / "scanners").glob("*.json"))
        for p in targets:
            text = p.read_text(encoding="utf-8")
            m = _BRAND_RE.search(text)
            if m is not None:
                self.fail(f"Brand string {m.group(0)!r} found in {p}")

    def test_03_all_55_combos_bake_valid_and_distinct(self) -> None:
        ramp = np.linspace(0.0, 1.0, 17, dtype=np.float32)
        patch = np.stack([ramp, ramp, ramp], axis=-1)[None, :, :]
        for sid in STOCK_ORDER:
            spec = STOCK_SPECS[sid]
            want_n = 33 if spec.engine == "physics" else 17
            sigs = set()
            for sc_id in SCANNER_ORDER:
                edits = EditParams(stock_id=sid, scanner_id=sc_id, stock_strength=1.0)
                lut1d, lut3d = get_float_luts(spec, edits, 0.0)
                self.assertEqual(lut1d.shape, (4096, 4))
                self.assertEqual(lut3d.shape, (want_n, want_n, want_n, 4), f"{sid}/{sc_id}")
                self.assertTrue(np.all(np.isfinite(lut3d)), f"{sid}/{sc_id}")
                self.assertGreaterEqual(float(lut3d[..., :3].min()), 0.0)
                self.assertLessEqual(float(lut3d[..., :3].max()), 1.0)
                if sid in ("neutral", "gold_negative", "neutral_slide", "classic_mono"):
                    out = fast_film_sim(patch, spec, edits, film_base_w=0.0)
                    sigs.add(tuple(np.round(out[0, [2, 8, 14]].mean(axis=0), 1).tolist()))
            if sid in ("neutral", "gold_negative", "neutral_slide", "classic_mono"):
                self.assertGreaterEqual(len(sigs), 4, f"Expected distinct outputs across 5 finishes for {sid}, got {len(sigs)}")

    def test_04_neutral_stays_17_cube_and_strength_zero_matches_neutral(self) -> None:
        n_spec = get_stock_spec("neutral")
        n_edits = EditParams(stock_id="neutral")
        _, n_lut3d = get_float_luts(n_spec, n_edits, 0.0)
        self.assertEqual(n_lut3d.shape, (17, 17, 17, 4))

        # Test stock_strength=0.0 matches neutral sRGB OETF on mid-gray + ramp
        ramp = np.linspace(0.0, 1.0, 17, dtype=np.float32)
        patch = np.stack([ramp, ramp, ramp], axis=-1)[None, :, :]
        g_spec = get_stock_spec("gold_negative")
        g_edits = EditParams(stock_id="gold_negative", stock_strength=0.0)
        out_u8 = fast_film_sim(patch, g_spec, g_edits, film_base_w=0.0)
        expected = np.where(ramp <= 0.0031308, ramp * 12.92, 1.055 * np.power(ramp, 1.0 / 2.4) - 0.055)
        exp_u8 = np.clip(expected * 255.0 + 0.5, 0, 255).astype(np.float32)
        # x=1.0 hits neutral.json's gentle highlight rolloff (~250 vs 255)
        max_err = float(np.max(np.abs(out_u8[0, :, 0].astype(np.float32) - exp_u8)))
        self.assertLessEqual(max_err, 6.0, f"strength=0 drift: {max_err}")
        mid_err = float(np.max(np.abs(out_u8[0, :15, 0].astype(np.float32) - exp_u8[:15])))
        self.assertLessEqual(mid_err, 3.0, f"strength=0 mid drift: {mid_err}")

    def test_05_edit_params_sanitize_scanner_and_legacy_fallback(self) -> None:
        ed_ok = EditParams.sanitize({"stock_id": "fine_portrait", "scanner_id": "matte"})
        self.assertEqual(ed_ok.stock_id, "fine_portrait")
        self.assertEqual(ed_ok.scanner_id, "matte")

        for removed in ("warm_matte", "neutral", "nonexistent_scanner"):
            ed_bad_sc = EditParams.sanitize({"stock_id": "fine_portrait", "scanner_id": removed})
            self.assertIsNone(ed_bad_sc.scanner_id, removed)
        self.assertEqual(resolve_scanner_id(STOCK_SPECS["fine_portrait"], None), "matte")
        self.assertEqual(resolve_scanner_id(STOCK_SPECS["neutral_slide"], None), "lustre")
        self.assertEqual(resolve_scanner_id(STOCK_SPECS["neutral"], None), "flat")

        ed_legacy = EditParams.sanitize({"stock_id": "removed_legacy_id"})
        self.assertEqual(ed_legacy.stock_id, "neutral")

    def test_06_physics_33_cpu_vs_wgpu_tile_shader_parity(self) -> None:
        from bromidelab.adapters.wgpu_backend import _FILM_STRUCT, WgpuRenderBackend

        backend = WgpuRenderBackend()
        with backend._lock:
            if not backend._ensure_device_locked():
                self.skipTest("WGPU unavailable")
        # Directly dispatch film_lut_pack_pass on a 64x64 Rec.2020 tile with 33^3 physics LUT
        rng = np.random.default_rng(7)
        lin = rng.uniform(0.0, 1.2, size=(64, 64, 3)).astype(np.float32)
        spec = get_stock_spec("cinema_tungsten")
        edits = EditParams(stock_id="cinema_tungsten", scanner_id="cinema", sharpening=0.0, bloom=0.0, dehaze=0.0)
        cpu_u8 = fast_film_sim(lin, spec, edits, film_base_w=0.0)

        lut1d_f32, lut3d_f32 = get_float_luts(spec, edits, 0.0)
        self.assertEqual(lut3d_f32.shape, (33, 33, 33, 4))
        with backend._lock:
            wgpu = backend._wgpu
            dev = backend._device
            q = dev.queue
            lin4 = np.zeros((64, 64, 4), dtype=np.float32)
            lin4[..., :3] = lin
            b_in = dev.create_buffer_with_data(data=lin4, usage=wgpu.BufferUsage.STORAGE)
            b_l1 = dev.create_buffer_with_data(data=lut1d_f32, usage=wgpu.BufferUsage.STORAGE)
            b_l3 = dev.create_buffer_with_data(data=lut3d_f32, usage=wgpu.BufferUsage.STORAGE)
            out_bytes = 64 * 64 * 4
            b_out = dev.create_buffer(size=out_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
            b_clar = dev.create_buffer_with_data(data=np.zeros((1,), dtype=np.float32), usage=wgpu.BufferUsage.STORAGE)
            b_u = dev.create_buffer_with_data(
                data=_FILM_STRUCT.pack(
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    64, 64, 0, 33,
                    0.0, 0.0, 1.0, 1.0,
                    0, 0, 64, 64,
                    1, 1, 0, 0,
                    0.0, 0.0, 0.0, 0.0,
                ),
                usage=wgpu.BufferUsage.UNIFORM,
            )
            b_read = dev.create_buffer(size=out_bytes, usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST)
            enc = dev.create_command_encoder()
            p = enc.begin_compute_pass()
            p.set_pipeline(backend._pipelines["film_lut_pack_pass"])
            p.set_bind_group(0, backend._bg("film_lut_pack_pass", [b_u, b_in, b_l1, b_l3, b_out, b_clar]))
            p.dispatch_workgroups(4, 4, 1)
            p.end()
            enc.copy_buffer_to_buffer(b_out, 0, b_read, 0, out_bytes)
            q.submit([enc.finish()])
            b_read.map_sync(wgpu.MapMode.READ)
            bgra = np.frombuffer(b_read.read_mapped(), dtype=np.uint8).reshape(64, 64, 4).copy()
            b_read.unmap()

        gpu_rgb = bgra[..., [2, 1, 0]]
        max_diff = int(np.max(np.abs(cpu_u8.astype(np.int32) - gpu_rgb.astype(np.int32))))
        self.assertLessEqual(max_diff, 1, f"CPU vs WGPU 33^3 tile shader max_diff={max_diff}")


if __name__ == "__main__":
    unittest.main()
