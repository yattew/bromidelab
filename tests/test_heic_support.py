"""Self-contained HEIC/HEIF import, thumbnail, and Display P3 ICC conversion tests."""

from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageCms

from bromidelab.adapters.decoder import (
    _convert_to_srgb_rgb,
    decode_image,
    extract_fast_thumb_bytes,
)
from bromidelab.contracts import ALLOWED_IMAGE_EXTENSIONS
from bromidelab.orchestrator.projects import _DIRECT_MIME_MAP


class TestHeicSupport(unittest.TestCase):
    def test_extensions_allowed_but_not_served_raw_to_chromium(self) -> None:
        self.assertIn(".heic", ALLOWED_IMAGE_EXTENSIONS)
        self.assertIn(".heif", ALLOWED_IMAGE_EXTENSIONS)
        self.assertNotIn(".heic", _DIRECT_MIME_MAP)
        self.assertNotIn(".heif", _DIRECT_MIME_MAP)

    def test_decode_and_jpeg_thumbnail_for_heic_and_heif(self) -> None:
        arr = np.zeros((160, 240, 3), dtype=np.uint8)
        arr[:, :, 0] = 220
        arr[:, :, 1] = 120
        arr[:, :, 2] = 60
        im = Image.fromarray(arr, mode="RGB")
        srgb_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

        with tempfile.TemporaryDirectory() as td:
            for ext in (".heic", ".heif"):
                path = Path(td) / f"sample{ext}"
                im.save(path, format="HEIF", quality=90, icc_profile=srgb_bytes)

                decoded = decode_image(path)
                self.assertEqual(decoded.linear_rec2020.dtype, np.float32)
                self.assertEqual((decoded.width, decoded.height), (240, 160))
                self.assertFalse(decoded.is_raw)
                self.assertTrue(np.isfinite(decoded.linear_rec2020).all())
                self.assertGreater(float(decoded.linear_rec2020.mean()), 0.05)

                thumb = extract_fast_thumb_bytes(path, max_edge=128)
                self.assertTrue(thumb.startswith(b"\xff\xd8\xff"))
                with Image.open(io.BytesIO(thumb)) as ti:
                    self.assertEqual(ti.format, "JPEG")
                    self.assertEqual(max(ti.size), 128)

    def test_display_p3_icc_profile_converts_to_srgb(self) -> None:
        p3_path = Path("/System/Library/ColorSync/Profiles/Display P3.icc")
        if not p3_path.exists():
            self.skipTest("macOS Display P3 ICC profile not available")
        p3_bytes = p3_path.read_bytes()

        arr = np.full((64, 64, 3), [0, 180, 0], dtype=np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        im.info["icc_profile"] = p3_bytes

        converted = _convert_to_srgb_rgb(im)
        conv_arr = np.asarray(converted)
        self.assertGreater(int(np.abs(conv_arr.astype(int) - arr.astype(int)).max()), 0)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "p3_sample.heic"
            im.save(path, format="HEIF", quality=95, icc_profile=p3_bytes)
            decoded = decode_image(path)
            self.assertEqual((decoded.width, decoded.height), (64, 64))
            self.assertTrue(np.isfinite(decoded.linear_rec2020).all())


if __name__ == "__main__":
    unittest.main()
