"""Tests for export EXIF/GPS metadata extraction, filtering, settings, and codecs."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from bromidelab.adapters.codec import PillowCodec, build_export_exif
from bromidelab.adapters.decoder import MetadataExtractor, resolve_export_exif_bytes
from bromidelab.contracts import ExportMetadataOptions, ExportStartRequest
from bromidelab.models import AppSettings


def _make_sample_exif() -> bytes:
    ex = Image.Exif()
    ex[0x010F] = "SONY"
    ex[0x0110] = "ILCE-6400"
    ex[0x0112] = 6  # must normalize to 1 on export
    ex[0x0131] = "CameraFirmware v2.0"
    ex[0x0132] = "2026:12:25 22:38:28"

    ifd = ex.get_ifd(0x8769)
    ifd[0x829A] = 0.0125
    ifd[0x829D] = 3.8
    ifd[0x8827] = 10000
    ifd[0x9003] = "2026:12:25 22:38:28"
    ifd[0x920A] = 24.0
    ifd[0xA405] = 36
    ifd[0xA434] = "TTARTISAN 24mm F3.8 FE"

    gps = ex.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = (12.0, 58.0, 17.76)
    gps[3] = "E"
    gps[4] = (77.0, 35.0, 40.56)
    return ex.tobytes()


class ExportMetadataTests(unittest.TestCase):
    def test_settings_defaults_and_sanitize(self) -> None:
        s = AppSettings()
        self.assertTrue(s.export_include_metadata)
        self.assertTrue(s.export_meta_camera)
        self.assertTrue(s.export_meta_exposure)
        self.assertTrue(s.export_meta_location)
        self.assertTrue(s.export_meta_software)

        san = AppSettings.sanitize(
            {
                "export_include_metadata": False,
                "export_meta_location": "false",
                "export_meta_camera": 0,
            }
        )
        self.assertFalse(san.export_include_metadata)
        self.assertFalse(san.export_meta_location)
        self.assertFalse(san.export_meta_camera)
        self.assertTrue(san.export_meta_exposure)
        self.assertTrue(san.export_meta_software)

        req_default = ExportStartRequest()
        self.assertIsNone(req_default.include_metadata)
        req_off = ExportStartRequest(include_metadata=False)
        self.assertFalse(req_off.include_metadata)

    def test_filter_groups_and_master_off(self) -> None:
        src = _make_sample_exif()
        self.assertIsNone(
            build_export_exif(
                src,
                options=ExportMetadataOptions(include_metadata=False),
                stock_label="Gold Negative",
                scanner_label="Matte",
            )
        )

        only_sw = build_export_exif(
            src,
            options=ExportMetadataOptions(
                include_metadata=True,
                include_camera=False,
                include_exposure=False,
                include_location=False,
                include_software=True,
            ),
            stock_label="Gold Negative",
            scanner_label="Matte",
        )
        assert only_sw is not None
        ex = Image.Exif()
        ex.load(only_sw)
        self.assertEqual(ex.get(0x0112), 1)
        self.assertEqual(ex.get(0x0131), "BromideLab")
        self.assertEqual(ex.get(0x010E), "Processed with BromideLab (Gold Negative / Matte)")
        self.assertIsNone(ex.get(0x0110))
        self.assertEqual(dict(ex.get_ifd(0x8769)), {})
        self.assertEqual(dict(ex.get_ifd(0x8825)), {})

        no_gps = build_export_exif(
            src,
            options=ExportMetadataOptions(
                include_metadata=True,
                include_camera=True,
                include_exposure=True,
                include_location=False,
                include_software=False,
            ),
        )
        assert no_gps is not None
        ex2 = Image.Exif()
        ex2.load(no_gps)
        self.assertEqual(ex2.get(0x0110), "ILCE-6400")
        self.assertEqual(ex2.get_ifd(0x8769).get(0x8827), 10000)
        self.assertEqual(dict(ex2.get_ifd(0x8825)), {})
        self.assertIsNone(ex2.get(0x0131))

        # No source EXIF still writes BromideLab processing tag when enabled.
        sw_only_no_src = build_export_exif(
            None,
            options=ExportMetadataOptions(include_software=True),
            stock_label="Fine Portrait",
            scanner_label="Gloss",
        )
        assert sw_only_no_src is not None
        ex3 = Image.Exif()
        ex3.load(sw_only_no_src)
        self.assertEqual(ex3.get(0x0131), "BromideLab")
        self.assertEqual(ex3.get(0x010E), "Processed with BromideLab (Fine Portrait / Gloss)")

    def test_codec_round_trip_all_formats(self) -> None:
        codec = PillowCodec()
        rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
        built = build_export_exif(
            _make_sample_exif(),
            options=ExportMetadataOptions(),
            stock_label="Gold Negative",
            scanner_label="Matte",
        )
        assert built is not None

        for fmt, max_edge in (("jpeg", None), ("jpeg", 24), ("png", None), ("webp", None), ("tiff", None)):
            raw, _mime, _w, _h = codec.encode(
                rgb,
                fmt=fmt,
                quality=95,
                exif_bytes=built,
                max_edge=max_edge,
            )
            with Image.open(io.BytesIO(raw)) as im:
                ex = im.getexif()
                self.assertEqual(ex.get(0x010F), "SONY", fmt)
                self.assertEqual(ex.get(0x0110), "ILCE-6400", fmt)
                self.assertEqual(ex.get(0x0112), 1, fmt)
                self.assertEqual(ex.get(0x0131), "BromideLab", fmt)
                self.assertIn("BromideLab", str(ex.get(0x010E)), fmt)
                if fmt != "tiff":
                    ifd = ex.get_ifd(0x8769)
                    gps = ex.get_ifd(0x8825)
                    self.assertEqual(ifd.get(0x8827), 10000, fmt)
                    self.assertAlmostEqual(float(ifd.get(0x829D)), 3.8, places=2)
                    self.assertEqual(ifd.get(0xA434), "TTARTISAN 24mm F3.8 FE", fmt)
                    self.assertEqual(gps.get(1), "N", fmt)
                    self.assertEqual(gps.get(3), "E", fmt)

    def test_real_arw_header_extraction_and_lazy_resolve(self) -> None:
        sample = Path("/Users/yattew/Desktop/weekend 25-12-2026 raw/DSC06117.ARW")
        if not sample.exists():
            self.skipTest("Sample ARW not present")

        exif_bytes, summary = MetadataExtractor().extract(sample)
        assert exif_bytes is not None
        self.assertLess(len(exif_bytes), 4096)
        self.assertIn("ILCE-6400", summary)
        self.assertIn("ISO 10000", summary)

        job = SimpleNamespace(
            kind="export",
            source_path=str(sample),
            metadata_options=ExportMetadataOptions(),
        )
        decoded = SimpleNamespace(exif_bytes=None)
        edits = SimpleNamespace(stock_id="gold_negative", scanner_id="matte")
        resolved = resolve_export_exif_bytes(job, decoded, edits)
        assert resolved is not None
        ex = Image.Exif()
        ex.load(resolved)
        self.assertEqual(ex.get(0x0110), "ILCE-6400")
        self.assertEqual(ex.get(0x0131), "BromideLab")
        self.assertEqual(ex.get_ifd(0x8769).get(0x8827), 10000)
        self.assertIn("Gold Negative", str(ex.get(0x010E)))
        self.assertIn("Matte", str(ex.get(0x010E)))
        # Never leak raw structural tags or MakerNote.
        self.assertNotIn(0x0201, ex)
        self.assertNotIn(0x014A, ex)
        self.assertNotIn(0x927C, ex.get_ifd(0x8769))

        # Non-export jobs keep decoded.exif_bytes untouched.
        prev_job = SimpleNamespace(kind="preview", source_path=str(sample), metadata_options=ExportMetadataOptions())
        self.assertIsNone(resolve_export_exif_bytes(prev_job, decoded, edits))


if __name__ == "__main__":
    unittest.main()
