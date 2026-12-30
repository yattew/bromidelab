"""Unit tests for edited filmstrip thumbnail JPEG q=80 4:2:0 optimization."""

from __future__ import annotations

import io
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from bromidelab.adapters.codec import PillowCodec
from bromidelab.contracts import (
    EditParams,
    JobSpec,
    SourceFingerprint,
    build_cache_key,
)
from bromidelab.orchestrator.projects import PhotoEntry
from bromidelab.orchestrator.service import OrchestratorService
from bromidelab.pipeline.context import DecodedSource
from bromidelab.pipeline.runner import analyze_full_frame, render_job


def _jpeg_sof0_sampling_factors(data: bytes) -> list[int]:
    """Return list of HV sampling-factor bytes from SOF0 (0xFFC0) or SOF2 (0xFFC2)."""
    pos = 2
    n = len(data)
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        length = struct.unpack(">H", data[pos : pos + 2])[0]
        if marker in (0xC0, 0xC2):
            num_components = data[pos + 7]
            return [data[pos + 8 + i * 3 + 1] for i in range(num_components)]
        pos += length
    raise AssertionError("No SOF0/SOF2 marker found in JPEG")


class TestThumbJpegOptimization(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        y, x = np.mgrid[0:214, 0:320]
        base = np.stack(
            [(x * 0.7) % 255, (y * 1.1) % 255, ((x + y) * 0.5) % 255], axis=-1
        ).astype(np.float32)
        self.rgb = np.clip(base + rng.normal(0, 12, base.shape), 0, 255).astype(np.uint8)
        self.codec = PillowCodec()

    def test_codec_default_is_444_and_subsampling_2_is_420(self) -> None:
        jpg_444, mime_444, w1, h1 = self.codec.encode(
            self.rgb, fmt="jpeg", quality=92, max_edge=320
        )
        jpg_420, mime_420, w2, h2 = self.codec.encode(
            self.rgb, fmt="jpeg", quality=80, max_edge=320, subsampling=2
        )
        self.assertEqual(mime_444, "image/jpeg")
        self.assertEqual(mime_420, "image/jpeg")
        self.assertEqual((w1, h1), (320, 214))
        self.assertEqual((w2, h2), (320, 214))
        self.assertEqual(_jpeg_sof0_sampling_factors(jpg_444), [0x11, 0x11, 0x11])
        self.assertEqual(_jpeg_sof0_sampling_factors(jpg_420), [0x22, 0x11, 0x11])
        self.assertLess(len(jpg_420), len(jpg_444))
        with Image.open(io.BytesIO(jpg_420)) as im:
            self.assertEqual(im.size, (320, 214))

    def test_codec_pillow_fallback_respects_subsampling_2(self) -> None:
        with patch.dict("sys.modules", {"cv2": None}):
            jpg_444, _, _, _ = self.codec.encode(
                self.rgb, fmt="jpeg", quality=92, max_edge=320
            )
            jpg_420, _, _, _ = self.codec.encode(
                self.rgb, fmt="jpeg", quality=80, max_edge=320, subsampling=2
            )
        self.assertEqual(_jpeg_sof0_sampling_factors(jpg_444), [0x11, 0x11, 0x11])
        self.assertEqual(_jpeg_sof0_sampling_factors(jpg_420), [0x22, 0x11, 0x11])
        self.assertLess(len(jpg_420), len(jpg_444))

    def test_render_job_uses_420_only_for_thumb(self) -> None:
        linear = np.full((64, 96, 3), 0.18, dtype=np.float32)
        decoded = DecodedSource(
            linear_rec2020=linear,
            width=96,
            height=64,
            native_width=96,
            native_height=64,
        )
        analysis = analyze_full_frame(decoded.linear_rec2020, orig_w=96, orig_h=64)
        fp = SourceFingerprint(size_bytes=100, mtime_ns=1)

        for kind, expected_q, expected_factors in [
            ("thumb", 80, [0x22, 0x11, 0x11]),
            ("preview", 92, [0x11, 0x11, 0x11]),
            ("switching_preview", 92, [0x11, 0x11, 0x11]),
            ("export", 92, [0x11, 0x11, 0x11]),
        ]:
            job = JobSpec(
                job_id=f"j_{kind}",
                kind=kind,  # type: ignore[arg-type]
                lane="thumb" if kind == "thumb" else "interactive",  # type: ignore[arg-type]
                project_id="p1",
                photo_id="ph1",
                photo_name="test.jpg",
                source_path="/tmp/test.jpg",
                source_fp=fp,
                cache_key=f"ck_{kind}",
                artifact_path="",
                worker_epoch=1,
                session_epoch=1,
                photo_rev=1,
                edits=EditParams(exposure=0.5),
                quality_edge=320 if kind == "thumb" else 1280,
                fmt="jpeg",
                fmt_quality=expected_q,
                max_edge=320 if kind == "thumb" else None,
            )
            out = render_job(job, decoded=decoded, analysis=analysis, codec=self.codec)
            self.assertEqual(
                _jpeg_sof0_sampling_factors(out.encoded_bytes),
                expected_factors,
                msg=f"Unexpected chroma subsampling for kind={kind}",
            )

    def test_service_thumb_cache_key_matches_job_spec_quality_80(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = OrchestratorService(
                export_dir=Path(tmp) / "export",
                cache_dir=Path(tmp) / "cache",
            )
            fp = SourceFingerprint(size_bytes=100, mtime_ns=1)
            entry = PhotoEntry(
                photo_id="ph1",
                project_id="p1",
                rel_name="photo.jpg",
                source_path="/tmp/photo.jpg",
                is_raw=False,
                ext=".jpg",
                source_fp=fp,
            )
            edits = EditParams(exposure=0.5)

            from bromidelab.orchestrator.service import _THUMB_FMT_QUALITY, _THUMB_QUALITY_EDGE

            thumb_ck = svc._job_cache_key(entry, "thumb", edits, quality_edge=_THUMB_QUALITY_EDGE)
            expected_thumb_ck = build_cache_key(
                kind="thumb",
                photo_id=entry.photo_id,
                source_fp=fp,
                edits=edits,
                quality_edge=_THUMB_QUALITY_EDGE,
                apply_crop=True,
                fmt="jpeg",
                fmt_quality=_THUMB_FMT_QUALITY,
            )
            self.assertEqual(thumb_ck, expected_thumb_ck)

            thumb_spec = svc._make_job_spec(
                entry=entry,
                kind="thumb",
                lane="thumb",
                edits=edits,
                photo_rev=1,
                session_epoch=1,
                quality_edge=_THUMB_QUALITY_EDGE,
            )
            self.assertEqual(thumb_spec.fmt_quality, _THUMB_FMT_QUALITY)
            self.assertEqual(thumb_spec.cache_key, thumb_ck)

            for other_kind in (
                "preview",
                "preview_uncropped",
                "original_preview",
                "switching_preview",
                "roi",
                "tile",
                "export",
            ):
                other_spec = svc._make_job_spec(
                    entry=entry,
                    kind=other_kind,  # type: ignore[arg-type]
                    lane="interactive",
                    edits=edits,
                    photo_rev=1,
                    session_epoch=1,
                )
                self.assertEqual(
                    other_spec.fmt_quality,
                    92,
                    msg=f"Non-thumb kind={other_kind} should stay at q=92",
                )


def _make_minimal_jpeg(size_pad: int = 256) -> bytes:
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + (b"\x00" * size_pad) + b"\xff\xd9"


def _make_jpeg_with_exif_thumb(
    thumb_bytes: bytes,
    *,
    orient0: int = 1,
    orient1: int | None = None,
    prepend_xmp: bool = False,
    body_pad: int = 4096,
) -> bytes:
    import struct

    # TIFF little-endian layout:
    # 0..8 header, 8..26 IFD0 (1 entry + next_ifd=26), 26.. IFD1 (2 or 3 entries + next_ifd=0), then thumb bytes
    ifd0 = struct.pack("<H", 1) + struct.pack("<HHII", 274, 3, 1, orient0) + struct.pack("<I", 26)
    entries1 = 3 if orient1 is not None else 2
    thumb_off = 26 + 2 + entries1 * 12 + 4
    ifd1_body = (
        struct.pack("<HHII", 513, 4, 1, thumb_off)
        + struct.pack("<HHII", 514, 4, 1, len(thumb_bytes))
        + (struct.pack("<HHII", 274, 3, 1, orient1) if orient1 is not None else b"")
    )
    ifd1 = struct.pack("<H", entries1) + ifd1_body + struct.pack("<I", 0)
    tiff = b"II" + struct.pack("<HI", 42, 8) + ifd0 + ifd1 + thumb_bytes
    exif_payload = b"Exif\x00\x00" + tiff
    exif_seg = b"\xff\xe1" + struct.pack(">H", len(exif_payload) + 2) + exif_payload
    xmp_seg = b""
    if prepend_xmp:
        xmp_payload = b"http://ns.adobe.com/xap/1.0/\x00<xmp/>"
        xmp_seg = b"\xff\xe1" + struct.pack(">H", len(xmp_payload) + 2) + xmp_payload
    return b"\xff\xd8" + xmp_seg + exif_seg + (b"\xff\xda\x00\x08" + b"\x00" * 6 + b"\x11" * body_pad) + b"\xff\xd9"


class ExifThumbExtractionTests(unittest.TestCase):
    def test_prefers_exif_ifd1_thumb_and_separates_lru_keys(self) -> None:
        from bromidelab.orchestrator.projects import (
            ProjectRegistry,
            _jpeg_has_exif_orientation,
            extract_embedded_preview_bytes,
        )

        with tempfile.TemporaryDirectory(prefix="blab_exif_thumb_") as td:
            root = Path(td)
            thumb = _make_minimal_jpeg(1200)
            jpg = root / "IMG_BIG.JPG"
            jpg.write_bytes(
                _make_jpeg_with_exif_thumb(thumb, orient0=6, orient1=None, prepend_xmp=True, body_pad=25_000)
            )

            # prefer_exif_thumb=True extracts the small IFD1 thumbnail even when full file > max_direct_bytes.
            small = extract_embedded_preview_bytes(jpg, prefer_exif_thumb=True, max_direct_bytes=4096)
            self.assertIsNotNone(small)
            assert small is not None
            self.assertEqual(small[1], "image/jpeg")
            self.assertLess(len(small[0]), 2000)
            self.assertTrue(_jpeg_has_exif_orientation(small[0]))

            # Full preview and small thumb do not poison each other in the LRU.
            reg = ProjectRegistry(root / "cache")
            proj_thumb = reg.get_project_thumb_bytes(root, "IMG_BIG.JPG")
            full = reg.get_fast_embedded_jpeg(jpg, prefer_exif_thumb=False)
            self.assertIsNotNone(proj_thumb)
            self.assertIsNotNone(full)
            assert proj_thumb is not None and full is not None
            self.assertLess(len(proj_thumb[0]), 2000)
            self.assertGreater(len(full[0]), 25_000)

    def test_no_ifd1_respects_max_direct_bytes_after_project_thumb_cache(self) -> None:
        from bromidelab.orchestrator.projects import ProjectRegistry

        with tempfile.TemporaryDirectory(prefix="blab_no_ifd1_") as td:
            root = Path(td)
            plain = root / "NO_EXIF.jpg"
            plain.write_bytes(_make_minimal_jpeg(10_000))

            reg = ProjectRegistry(root / "cache")
            # Project picker caches the full bytes fallback (<24MB).
            picker_hit = reg.get_project_thumb_bytes(root, "NO_EXIF.jpg")
            self.assertIsNotNone(picker_hit)
            assert picker_hit is not None
            self.assertGreater(len(picker_hit[0]), 10_000)

            # Filmstrip fallback with smaller cap must NOT return the oversized cached entry.
            filmstrip_hit = reg.get_fast_embedded_jpeg(
                plain, prefer_exif_thumb=True, max_direct_bytes=2048
            )
            self.assertIsNone(filmstrip_hit)

    def test_large_no_exif_jpeg_uses_cached_downscaler(self) -> None:
        import io
        from PIL import Image
        from bromidelab.orchestrator.projects import ProjectRegistry

        with tempfile.TemporaryDirectory(prefix="blab_picker_downscale_") as td:
            root = Path(td)
            src = root / "BIG_NO_EXIF.jpg"
            # Generate a noisy >256 KB JPEG with no EXIF thumbnail.
            rng = __import__("numpy").random.default_rng(7)
            arr = rng.integers(0, 256, size=(1000, 1500, 3), dtype="uint8")
            buf = io.BytesIO()
            Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=95)
            raw_bytes = buf.getvalue()
            self.assertGreater(len(raw_bytes), 256 * 1024)
            src.write_bytes(raw_bytes)

            reg = ProjectRegistry(root / "cache")
            res1 = reg.get_project_thumb_bytes(root, "BIG_NO_EXIF.jpg")
            self.assertIsNotNone(res1)
            assert res1 is not None
            blob1, mime1 = res1
            self.assertEqual(mime1, "image/jpeg")
            self.assertLess(len(blob1), 100 * 1024)
            with Image.open(io.BytesIO(blob1)) as im:
                self.assertLessEqual(max(im.size), 320)

            cached_files = list((root / "cache" / "picker_thumbs").glob("*.jpg"))
            self.assertEqual(len(cached_files), 1)

            # Fresh registry with empty in-memory LRU must serve directly from disk cache without subprocess.
            reg2 = ProjectRegistry(root / "cache")
            from unittest import mock

            with mock.patch("bromidelab.orchestrator.projects.subprocess.run") as run_spy:
                res2 = reg2.get_project_thumb_bytes(root, "BIG_NO_EXIF.jpg")
                run_spy.assert_not_called()
            self.assertEqual(res2, (blob1, "image/jpeg"))


if __name__ == "__main__":
    unittest.main()
