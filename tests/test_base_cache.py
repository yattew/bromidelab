"""Tests for BaseFrameDiskCache and its integration with LiveWorker and ExportWorker."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from bromidelab.adapters.base_cache import BaseFrameDiskCache, compute_demosaic_tag
from bromidelab.caches.state_store import ProjectStateStore
from bromidelab.contracts import ComputeProfile, EditParams, JobSpec, SourceFingerprint
from bromidelab.pipeline.context import CancelToken, DecodedSource
from bromidelab.workers.export_worker import ExportWorkerApp
from bromidelab.workers.frame_cache import FrameCache
from bromidelab.workers.live_worker import LiveWorkerApp
from tests._helpers import make_analysis, make_job


def _make_hdr_decoded(
    w: int = 32,
    h: int = 24,
    *,
    seed: int = 1,
    half_size: bool = False,
    is_raw: bool = True,
    exif_bytes: bytes | None = b"Exif\x00\x00\x01\x02",
    exif_summary: str = "Sony ILCE-7M4, ISO 400, 1/125s, f/2.8, 35mm",
    native_width: int = 64,
    native_height: int = 48,
) -> DecodedSource:
    rng = np.random.default_rng(seed)
    arr = rng.uniform(0.0, 2.5, size=(h, w, 3)).astype(np.float32)
    # Force exact HDR highlight and deep shadow values to verify zero float16 quantization.
    arr[0, 0] = np.array([1.8000012, 0.00012345, 2.4999976], dtype=np.float32)
    return DecodedSource(
        linear_rec2020=arr,
        width=w,
        height=h,
        exif_bytes=exif_bytes,
        exif_summary=exif_summary,
        is_raw=is_raw,
        half_size=half_size,
        native_width=native_width,
        native_height=native_height,
    )


def _make_job(
    *,
    kind: str = "preview",
    lane: str = "interactive",
    photo_id: str = "p1",
    source_path: str = "/tmp/sample.arw",
    source_fp: SourceFingerprint | None = None,
    artifact_path: str | None = "/tmp/out.png",
    export_mode: str = "gpu",
    force_reanalyze: bool = False,
    quality_edge: int = 2048,
) -> JobSpec:
    return make_job(
        kind=kind,
        lane=lane,
        project_id="proj1",
        photo_id=photo_id,
        source_path=source_path,
        source_fp=source_fp,
        artifact_path=artifact_path or "/tmp/out.png",
        quality_edge=quality_edge,
        export_mode=export_mode,
        force_reanalyze=force_reanalyze,
    )


class TestComputeDemosaicTag(unittest.TestCase):
    def test_tags_distinguish_modes(self) -> None:
        self.assertEqual(
            compute_demosaic_tag("a.arw", half_size=False, fast_demosaic=False, use_gpu_demosaic=True),
            "gpu_rcd",
        )
        self.assertEqual(
            compute_demosaic_tag("a.arw", half_size=True, fast_demosaic=True, use_gpu_demosaic=True),
            "libraw_fast",
        )
        self.assertEqual(
            compute_demosaic_tag("a.arw", half_size=False, fast_demosaic=True, use_gpu_demosaic=False),
            "libraw_fast",
        )
        self.assertEqual(
            compute_demosaic_tag("a.arw", half_size=False, fast_demosaic=False, use_gpu_demosaic=False),
            "libraw_hq",
        )
        self.assertEqual(
            compute_demosaic_tag("a.jpg", half_size=False, fast_demosaic=True, use_gpu_demosaic=True),
            "raster",
        )


class TestBaseFrameDiskCache(unittest.TestCase):
    def test_round_trip_decoded_lossless_float32_and_readonly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = BaseFrameDiskCache(cache_dir=td, max_bytes=16 * 1024 * 1024)
            src = _make_hdr_decoded()
            ok = cache.put_decoded("tok-1", src, half_size=False, demosaic_tag="libraw_hq")
            self.assertTrue(ok)

            got = cache.get_decoded("tok-1", half_size=False, demosaic_tag="libraw_hq")
            self.assertIsNotNone(got)
            assert got is not None
            self.assertEqual(got.linear_rec2020.dtype, np.float32)
            self.assertFalse(got.linear_rec2020.flags.writeable)
            np.testing.assert_array_equal(got.linear_rec2020, src.linear_rec2020)
            self.assertEqual(got.exif_bytes, src.exif_bytes)
            self.assertEqual(got.exif_summary, src.exif_summary)
            self.assertEqual(got.is_raw, src.is_raw)
            self.assertEqual(got.half_size, src.half_size)
            self.assertEqual(got.native_width, src.native_width)
            self.assertEqual(got.native_height, src.native_height)
            self.assertEqual(cache.stats()["hits"], 1)

    def test_round_trip_oidn_l0_and_l1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = BaseFrameDiskCache(cache_dir=td, max_bytes=16 * 1024 * 1024)
            l0 = _make_hdr_decoded(w=32, h=24, seed=10).linear_rec2020
            l1 = _make_hdr_decoded(w=16, h=12, seed=11).linear_rec2020
            self.assertTrue(cache.put_oidn("tok-oidn", l0, level=0, demosaic_tag="libraw_fast"))
            self.assertTrue(cache.put_oidn("tok-oidn", l1, level=1, demosaic_tag="libraw_fast"))

            got_l0 = cache.get_oidn("tok-oidn", level=0, demosaic_tag="libraw_fast")
            got_l1 = cache.get_oidn("tok-oidn", level=1, demosaic_tag="libraw_fast")
            self.assertIsNotNone(got_l0)
            self.assertIsNotNone(got_l1)
            assert got_l0 is not None and got_l1 is not None
            self.assertFalse(got_l0.flags.writeable)
            self.assertFalse(got_l1.flags.writeable)
            np.testing.assert_array_equal(got_l0, l0)
            np.testing.assert_array_equal(got_l1, l1)

    def test_key_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = BaseFrameDiskCache(cache_dir=td, max_bytes=16 * 1024 * 1024)
            src = _make_hdr_decoded()
            self.assertTrue(cache.put_decoded("tok-A", src, half_size=False, demosaic_tag="gpu_rcd"))

            self.assertIsNone(cache.get_decoded("tok-B", half_size=False, demosaic_tag="gpu_rcd"))
            self.assertIsNone(cache.get_decoded("tok-A", half_size=True, demosaic_tag="gpu_rcd"))
            self.assertIsNone(cache.get_decoded("tok-A", half_size=False, demosaic_tag="libraw_hq"))
            self.assertIsNone(cache.get_decoded("tok-A", half_size=False, demosaic_tag="libraw_fast"))
            self.assertIsNone(cache.get_oidn("tok-A", level=0, demosaic_tag="gpu_rcd"))
            self.assertIsNone(cache.get_oidn("tok-A", level=1, demosaic_tag="gpu_rcd"))
            self.assertIsNotNone(cache.get_decoded("tok-A", half_size=False, demosaic_tag="gpu_rcd"))

    def test_lru_eviction_and_oversized_skip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Each 8x8x3 float32 entry is 768 bytes raw (~900 bytes .npy + ~260 bytes .json ≈ 1160 bytes).
            # max_bytes=5200 allows entry size <= 1300 (max_bytes // 4), holds ~4 entries.
            cache = BaseFrameDiskCache(cache_dir=td, max_bytes=5200)
            for idx in range(5):
                src = _make_hdr_decoded(w=8, h=8, seed=idx, exif_bytes=None, exif_summary="s")
                ok = cache.put_decoded(f"tok-{idx}", src, half_size=False, demosaic_tag="raster")
                self.assertTrue(ok, f"entry {idx} should fit")
                time.sleep(0.02)

            # Touch tok-1 so tok-0 stays oldest.
            self.assertIsNotNone(cache.get_decoded("tok-1", half_size=False, demosaic_tag="raster"))
            self.assertIsNone(cache.get_decoded("tok-0", half_size=False, demosaic_tag="raster"))
            self.assertGreaterEqual(int(cache.stats()["evictions"]), 1)

            # Oversized entry (> max_bytes // 4) must be skipped cleanly.
            big = _make_hdr_decoded(w=32, h=32, seed=99)
            self.assertFalse(cache.put_decoded("tok-big", big, half_size=False, demosaic_tag="raster"))
            self.assertIsNone(cache.get_decoded("tok-big", half_size=False, demosaic_tag="raster"))

    def test_disabled_and_zero_budget_noop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = _make_hdr_decoded()
            zero_cache = BaseFrameDiskCache(cache_dir=td, max_bytes=0)
            self.assertFalse(zero_cache.enabled)
            self.assertFalse(zero_cache.put_decoded("tok", src, half_size=False, demosaic_tag="raster"))
            self.assertIsNone(zero_cache.get_decoded("tok", half_size=False, demosaic_tag="raster"))

            with mock.patch.dict(os.environ, {"BROMIDELAB_DISABLE_BASE_CACHE": "1"}):
                env_cache = BaseFrameDiskCache(cache_dir=td, max_bytes=16 * 1024 * 1024)
                self.assertFalse(env_cache.enabled)
                self.assertFalse(env_cache.put_decoded("tok", src, half_size=False, demosaic_tag="raster"))

    def test_corrupt_entry_returns_none_and_cleans_up(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = BaseFrameDiskCache(cache_dir=td, max_bytes=16 * 1024 * 1024)
            src = _make_hdr_decoded()
            self.assertTrue(cache.put_decoded("tok-bad", src, half_size=False, demosaic_tag="raster"))

            npy_files = list(Path(td).glob("*.npy"))
            self.assertEqual(len(npy_files), 1)
            # Corrupt middle payload byte (single-pass CRC32 must catch it cleanly).
            data = bytearray(npy_files[0].read_bytes())
            data[len(data) // 2] ^= 0x5A
            npy_files[0].write_bytes(bytes(data))

            self.assertIsNone(cache.get_decoded("tok-bad", half_size=False, demosaic_tag="raster"))
            self.assertEqual(list(Path(td).glob("*.npy")), [])
            self.assertEqual(list(Path(td).glob("*.json")), [])

    def test_source_path_prevents_collision_with_same_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = BaseFrameDiskCache(cache_dir=td, max_bytes=16 * 1024 * 1024)
            p_a = Path(td) / "dir_a" / "IMG_0001.ARW"
            p_b = Path(td) / "dir_b" / "IMG_0001.ARW"
            src_a = _make_hdr_decoded(seed=1)
            src_b = _make_hdr_decoded(seed=2)
            tok = SourceFingerprint(size_bytes=1000, mtime_ns=2000).token()

            self.assertTrue(
                cache.put_decoded(tok, src_a, half_size=False, demosaic_tag="libraw_hq", source_path=p_a)
            )
            self.assertIsNone(
                cache.get_decoded(tok, half_size=False, demosaic_tag="libraw_hq", source_path=p_b)
            )
            self.assertTrue(
                cache.put_decoded(tok, src_b, half_size=False, demosaic_tag="libraw_hq", source_path=p_b)
            )
            got_a = cache.get_decoded(tok, half_size=False, demosaic_tag="libraw_hq", source_path=p_a)
            got_b = cache.get_decoded(tok, half_size=False, demosaic_tag="libraw_hq", source_path=p_b)
            self.assertIsNotNone(got_a)
            self.assertIsNotNone(got_b)
            assert got_a is not None and got_b is not None
            np.testing.assert_array_equal(got_a.linear_rec2020, src_a.linear_rec2020)
            np.testing.assert_array_equal(got_b.linear_rec2020, src_b.linear_rec2020)

    def test_orphan_npy_and_stale_tmp_sweep(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = BaseFrameDiskCache(cache_dir=td, max_bytes=16 * 1024 * 1024)
            now = time.time()
            old_orphan = Path(td) / "deadbeef_old.npy"
            fresh_orphan = Path(td) / "deadbeef_fresh.npy"
            old_tmp = Path(td) / "deadbeef.npy.tmp.1.2.abcd"
            fresh_tmp = Path(td) / "deadbeef.npy.tmp.1.2.ef01"

            for p in (old_orphan, fresh_orphan, old_tmp, fresh_tmp):
                p.write_bytes(b"junk")
            os.utime(old_orphan, (now - 120.0, now - 120.0))
            os.utime(fresh_orphan, (now - 5.0, now - 5.0))
            os.utime(old_tmp, (now - 600.0, now - 600.0))
            os.utime(fresh_tmp, (now - 10.0, now - 10.0))

            cache._evict_if_needed()
            self.assertFalse(old_orphan.exists())
            self.assertTrue(fresh_orphan.exists())
            self.assertFalse(old_tmp.exists())
            self.assertTrue(fresh_tmp.exists())

    def test_symlink_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            real_dir = Path(td) / "real"
            real_dir.mkdir()
            link_dir = Path(td) / "link"
            try:
                link_dir.symlink_to(real_dir, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks unavailable on this platform")

            cache = BaseFrameDiskCache(cache_dir=link_dir, max_bytes=16 * 1024 * 1024)
            src = _make_hdr_decoded()
            self.assertFalse(cache.put_decoded("tok-sym", src, half_size=False, demosaic_tag="raster"))
            self.assertIsNone(cache.get_decoded("tok-sym", half_size=False, demosaic_tag="raster"))

    def test_cancel_before_rename(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = BaseFrameDiskCache(cache_dir=td, max_bytes=16 * 1024 * 1024)
            src = _make_hdr_decoded()
            tok = CancelToken()
            tok.cancel()
            ok = cache.put_decoded(
                "tok-cancel", src, half_size=False, demosaic_tag="raster", cancel=tok
            )
            self.assertFalse(ok)
            self.assertEqual(list(Path(td).glob("*.npy")), [])
            self.assertEqual(list(Path(td).glob("*.json")), [])
            self.assertEqual(list(Path(td).glob("*.tmp.*")), [])

    def test_async_put_decoded_inflight_hit_and_flush(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache = BaseFrameDiskCache(cache_dir=td, max_bytes=16 * 1024 * 1024)
            src = _make_hdr_decoded(seed=7)
            ok = cache.put_decoded(
                "tok-async", src, half_size=False, demosaic_tag="raster", async_write=True
            )
            self.assertTrue(ok)
            # Immediate read must hit either in-flight memory or flushed disk entry.
            got_fast = cache.get_decoded("tok-async", half_size=False, demosaic_tag="raster")
            self.assertIsNotNone(got_fast)
            assert got_fast is not None
            np.testing.assert_array_equal(got_fast.linear_rec2020, src.linear_rec2020)

            cache.flush(timeout=5.0)
            cache.close()
            self.assertEqual(len(list(Path(td).glob("*.npy"))), 1)
            got_disk = cache.get_decoded("tok-async", half_size=False, demosaic_tag="raster")
            self.assertIsNotNone(got_disk)
            assert got_disk is not None
            np.testing.assert_array_equal(got_disk.linear_rec2020, src.linear_rec2020)


class TestWorkerBaseCacheIntegration(unittest.TestCase):
    def test_live_worker_decode_and_warm_base_hit_disk_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disk_dir = Path(td) / "base_cache"
            cache = BaseFrameDiskCache(cache_dir=disk_dir, max_bytes=64 * 1024 * 1024)
            profile = ComputeProfile(device="cpu", render_backend="cpu")
            decoded = _make_hdr_decoded(w=32, h=24, seed=42)
            analysis = make_analysis(w=32, h=24)

            def _make_worker() -> LiveWorkerApp:
                w = LiveWorkerApp(
                    socket_path="/tmp/unused-live.sock",
                    worker_epoch=1,
                    session_epoch=1,
                    project_id="proj1",
                    profile=profile,
                    base_cache=cache,
                )
                w._emit_result = mock.Mock()
                w._analyze_full_frame = mock.Mock(return_value=analysis)
                return w

            # First worker: cold miss -> decodes & runs OIDN, writes both to disk.
            w1 = _make_worker()
            w1._decode_image = mock.Mock(return_value=decoded)
            w1._denoiser = mock.Mock()
            oidn_arr = _make_hdr_decoded(w=32, h=24, seed=99).linear_rec2020
            w1._denoiser.run_oidn_only = mock.Mock(return_value=oidn_arr)

            job = _make_job(kind="warm_base", lane="prep").model_copy(
                update={"artifact_path": None}
            )
            w1._run_job_thread(job, mock.Mock(), w1._CancelToken())
            self.assertEqual(w1._decode_image.call_count, 1)
            self.assertEqual(w1._denoiser.run_oidn_only.call_count, 1)

            # Second fresh worker (empty memory FrameCache & TileIntermediateCache): hits disk!
            w2 = _make_worker()
            w2._decode_image = mock.Mock(side_effect=AssertionError("should hit disk decode cache"))
            w2._denoiser = mock.Mock()
            w2._denoiser.run_oidn_only = mock.Mock(
                side_effect=AssertionError("should hit disk OIDN cache")
            )

            w2._run_job_thread(job, mock.Mock(), w2._CancelToken())
            w2._decode_image.assert_not_called()
            w2._denoiser.run_oidn_only.assert_not_called()
            w2._analyze_full_frame.assert_called_once()
            cached_l0 = w2._tile_cache.get_full_oidn(job.photo_id, job.source_fp.token(), 0)
            cached_l1 = w2._tile_cache.get_full_oidn(job.photo_id, job.source_fp.token(), 1)
            self.assertIsNotNone(cached_l0)
            self.assertIsNotNone(cached_l1)
            assert cached_l0 is not None
            np.testing.assert_array_equal(cached_l0, oidn_arr)

    def test_export_worker_stage_decode_uses_hq_tag_and_avoids_fast_collision(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disk_dir = Path(td) / "base_cache"
            cache = BaseFrameDiskCache(cache_dir=disk_dir, max_bytes=64 * 1024 * 1024)
            fp = SourceFingerprint(size_bytes=555, mtime_ns=999)
            fast_decoded = _make_hdr_decoded(w=32, h=24, seed=1)
            hq_decoded = _make_hdr_decoded(w=32, h=24, seed=2)
            # Pre-seed libraw_fast — ExportWorker CPU HQ must NOT reuse it.
            cache.put_decoded(
                fp.token(),
                fast_decoded,
                half_size=False,
                demosaic_tag="libraw_fast",
                source_path="/tmp/sample.arw",
            )

            ew = ExportWorkerApp(
                socket_path="/tmp/unused-export.sock",
                worker_epoch=1,
                session_epoch=1,
                project_id="proj1",
                profile=ComputeProfile(device="cpu", render_backend="cpu"),
                base_cache=cache,
            )
            ew._emit_result = mock.Mock()
            ew._decode_image = mock.Mock(return_value=hq_decoded)
            ew._analyze_full_frame = mock.Mock(return_value=make_analysis(32, 24))
            ew._render_pool = mock.Mock()

            job = _make_job(
                kind="export",
                lane="export",
                source_path="/tmp/sample.arw",
                source_fp=fp,
                artifact_path=str(Path(td) / "export.png"),
                export_mode="cpu",
            )
            ew._stage_decode(job, mock.Mock(job_id=job.job_id, t0=0.0), ew._CancelToken())
            self.assertEqual(ew._decode_image.call_count, 1)

            # Second ExportWorker decode should now HIT libraw_hq from disk cache!
            ew._decode_image.reset_mock()
            ew._stage_decode(job, mock.Mock(job_id=job.job_id, t0=0.0), ew._CancelToken())
            ew._decode_image.assert_not_called()

            submitted_decoded = ew._render_pool.submit.call_args.args[5]
            np.testing.assert_array_equal(submitted_decoded.linear_rec2020, hq_decoded.linear_rec2020)
            ew._decode_pool.shutdown(wait=False)
            cache.flush()
            ew._encode_pool.shutdown(wait=False)

    def test_gpu_fallback_demosaic_used_does_not_poison_gpu_rcd_tag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disk_dir = Path(td) / "base_cache"
            cache = BaseFrameDiskCache(cache_dir=disk_dir, max_bytes=64 * 1024 * 1024)
            fp = SourceFingerprint(size_bytes=777, mtime_ns=888)
            src_path = "/tmp/fallback.arw"
            fallback_decoded = _make_hdr_decoded(w=32, h=24, seed=5)
            fallback_decoded.demosaic_used = "libraw_hq"

            ew = ExportWorkerApp(
                socket_path="/tmp/unused-export-fb.sock",
                worker_epoch=1,
                session_epoch=1,
                project_id="proj1",
                profile=ComputeProfile(device="auto", render_backend="wgpu"),
                base_cache=cache,
            )
            ew._emit_result = mock.Mock()
            fake_backend = mock.Mock()
            fake_backend.is_available.return_value = True
            ew._wgpu_backend = fake_backend
            ew._decode_image = mock.Mock(return_value=fallback_decoded)
            ew._analyze_full_frame = mock.Mock(return_value=make_analysis(32, 24))
            ew._render_pool = mock.Mock()

            job = _make_job(
                kind="export",
                lane="export",
                source_path=src_path,
                source_fp=fp,
                artifact_path=str(Path(td) / "export.png"),
                export_mode="gpu",
            )
            ew._stage_decode(job, mock.Mock(job_id=job.job_id, t0=0.0), ew._CancelToken())

            self.assertIsNone(
                cache.get_decoded(
                    fp.token(), half_size=False, demosaic_tag="gpu_rcd", source_path=src_path
                )
            )
            self.assertIsNotNone(
                cache.get_decoded(
                    fp.token(), half_size=False, demosaic_tag="libraw_hq", source_path=src_path
                )
            )
            ew._decode_pool.shutdown(wait=False)
            cache.flush()
            ew._encode_pool.shutdown(wait=False)

    def test_warm_base_l0_hit_evicted_l1_repersists_and_force_reanalyze_bypasses(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            disk_dir = Path(td) / "base_cache"
            cache = BaseFrameDiskCache(cache_dir=disk_dir, max_bytes=64 * 1024 * 1024)
            profile = ComputeProfile(device="cpu", render_backend="cpu")
            decoded = _make_hdr_decoded(w=32, h=24, seed=42)
            analysis = make_analysis(w=32, h=24)
            oidn_l0 = _make_hdr_decoded(w=32, h=24, seed=77).linear_rec2020
            oidn_l0_fresh = _make_hdr_decoded(w=32, h=24, seed=88).linear_rec2020

            job = _make_job(kind="warm_base", lane="prep").model_copy(
                update={"artifact_path": None}
            )
            source_tok = job.source_fp.token()
            # Pre-seed decoded + OIDN L0 only (simulate evicted L1).
            self.assertTrue(
                cache.put_decoded(
                    source_tok,
                    decoded,
                    half_size=False,
                    demosaic_tag="libraw_fast",
                    source_path=job.source_path,
                )
            )
            self.assertTrue(
                cache.put_oidn(
                    source_tok,
                    oidn_l0,
                    level=0,
                    demosaic_tag="libraw_fast",
                    source_path=job.source_path,
                )
            )
            self.assertIsNone(
                cache.get_oidn(
                    source_tok, level=1, demosaic_tag="libraw_fast", source_path=job.source_path
                )
            )

            w = LiveWorkerApp(
                socket_path="/tmp/unused-live-l1.sock",
                worker_epoch=1,
                session_epoch=1,
                project_id="proj1",
                profile=profile,
                base_cache=cache,
            )
            w._emit_result = mock.Mock()
            w._analyze_full_frame = mock.Mock(return_value=analysis)
            w._decode_image = mock.Mock(side_effect=AssertionError("should hit decoded cache"))
            w._denoiser = mock.Mock()
            w._denoiser.run_oidn_only = mock.Mock(
                side_effect=AssertionError("should hit OIDN L0 cache")
            )
            w._run_job_thread(job, mock.Mock(), w._CancelToken())

            # L1 must now be regenerated AND re-persisted to disk!
            repersisted_l1 = cache.get_oidn(
                source_tok, level=1, demosaic_tag="libraw_fast", source_path=job.source_path
            )
            self.assertIsNotNone(repersisted_l1)

            # force_reanalyze=True must bypass OIDN disk cache and recompute.
            w2 = LiveWorkerApp(
                socket_path="/tmp/unused-live-force.sock",
                worker_epoch=1,
                session_epoch=1,
                project_id="proj1",
                profile=profile,
                base_cache=cache,
            )
            w2._emit_result = mock.Mock()
            w2._analyze_full_frame = mock.Mock(return_value=analysis)
            w2._decode_image = mock.Mock(return_value=decoded)
            w2._denoiser = mock.Mock()
            w2._denoiser.run_oidn_only = mock.Mock(return_value=oidn_l0_fresh)

            force_job = job.model_copy(update={"force_reanalyze": True})
            w2._run_job_thread(force_job, mock.Mock(), w2._CancelToken())
            w2._decode_image.assert_called_once()
            w2._denoiser.run_oidn_only.assert_called_once()
            cached_l0 = w2._tile_cache.get_full_oidn(job.photo_id, source_tok, 0)
            self.assertIsNotNone(cached_l0)
            assert cached_l0 is not None
            np.testing.assert_array_equal(cached_l0, oidn_l0_fresh)

    def test_frame_cache_stats(self) -> None:
        fc = FrameCache(max_frames=3, max_half_frames=5)
        self.assertEqual(
            fc.stats(),
            {"entries": 0, "inflight": 0, "max_frames": 3, "max_half_frames": 5},
        )


class TestStateStoreExportMark(unittest.TestCase):
    def test_set_export_mark_persists_only_on_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ProjectStateStore(Path(td), project_id="proj1")
            store.set_cull_batch(["p1", "p2"], "picked")
            with mock.patch.object(
                store, "_persist_state_locked", wraps=store._persist_state_locked
            ) as persist_spy:
                st1 = store.set_export_mark("p1", True)
                self.assertTrue(st1.marked_for_export)
                self.assertEqual(persist_spy.call_count, 1)

                # Unpicked photos cannot be marked for export.
                st_unpicked = store.set_export_mark("p3", True)
                self.assertFalse(st_unpicked.marked_for_export)
                self.assertEqual(persist_spy.call_count, 1)

                # Repeating the same value must not trigger another write.
                st2 = store.set_export_mark("p1", True)
                self.assertTrue(st2.marked_for_export)
                self.assertEqual(persist_spy.call_count, 1)

                # Deferred write stays in memory until flush_state().
                st3 = store.set_export_mark("p2", True, persist=False)
                self.assertTrue(st3.marked_for_export)
                self.assertEqual(persist_spy.call_count, 1)
                store.flush_state()
                self.assertEqual(persist_spy.call_count, 2)

                st4 = store.set_export_mark("p1", False)
                self.assertFalse(st4.marked_for_export)
                self.assertEqual(persist_spy.call_count, 3)

            reloaded = ProjectStateStore(Path(td), project_id="proj1")
            self.assertFalse(reloaded.get_state("p1").marked_for_export)
            self.assertTrue(reloaded.get_state("p2").marked_for_export)


class TestStateStoreBatchUndoRedo(unittest.TestCase):
    def test_sync_all_undo_redo_from_unchanged_source_photo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ProjectStateStore(Path(td), project_id="proj1")
            store.apply_edit("p1", EditParams(exposure_ev=1.25, contrast=20.0))
            rows = store.apply_batch(
                [
                    ("p1", EditParams(exposure_ev=1.25, contrast=20.0)),
                    ("p2", EditParams(exposure_ev=1.25, contrast=20.0)),
                    ("p3", EditParams(exposure_ev=1.25, contrast=20.0)),
                ],
                label="Sync All",
            )
            self.assertEqual([r[0] for r in rows], ["p2", "p3"])
            self.assertEqual(store.undo_redo_labels("p1"), ("Sync All", None))
            self.assertEqual(store.can_undo_redo("p1"), (True, False))

            # Undo triggered while viewing unchanged source photo p1 reverts p2 & p3 only.
            res = store.undo_step("p1")
            self.assertTrue(res.is_batch)
            self.assertEqual(res.batch_label, "Sync All")
            self.assertFalse(res.active_changed)
            self.assertEqual({r[0] for r in res.changed}, {"p2", "p3"})
            self.assertEqual(store.get_state("p1").edits.exposure_ev, 1.25)
            self.assertEqual(store.get_state("p2").edits.exposure_ev, 0.0)
            self.assertEqual(store.get_state("p3").edits.contrast, 0.0)
            self.assertEqual(store.undo_redo_labels("p1"), ("Exposure, Contrast", "Sync All"))

            # Redo re-applies Sync All to p2 & p3.
            rres = store.redo_step("p1")
            self.assertTrue(rres.is_batch)
            self.assertEqual(rres.batch_label, "Sync All")
            self.assertFalse(rres.active_changed)
            self.assertEqual(store.get_state("p2").edits.exposure_ev, 1.25)
            self.assertEqual(store.get_state("p3").edits.contrast, 20.0)

    def test_reset_all_undo_redo_preserves_marks_telemetry_and_monotonic_rev(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ProjectStateStore(Path(td), project_id="proj1")
            store.apply_edit("p1", EditParams(exposure_ev=0.75))
            store.apply_edit("p2", EditParams(saturation=-30.0))
            store.set_cull_batch(["p1"], "picked")
            store.set_export_mark("p1", True)
            tel = make_analysis(100, 80).telemetry.model_copy(update={"iso": 800})
            store.save_telemetry("p1", tel)
            rev_before = store.get_photo_rev("p1")

            rows = store.reset_all_edits(["p1", "p2", "p3"], label="Reset All")
            self.assertEqual({r[0] for r in rows}, {"p1", "p2"})
            rev_after_reset = store.get_photo_rev("p1")
            self.assertGreater(rev_after_reset, rev_before)
            self.assertEqual(store.get_state("p1").edits.exposure_ev, 0.0)
            self.assertEqual(store.get_state("p2").edits.saturation, 0.0)
            self.assertTrue(store.get_state("p1").marked_for_export)
            self.assertEqual(store.load_telemetry("p1").iso, 800)
            self.assertEqual(store.undo_redo_labels("p3"), ("Reset All", None))

            # Undo across reload verifies batch_history.json persistence.
            reloaded = ProjectStateStore(Path(td), project_id="proj1")
            self.assertEqual(reloaded.undo_redo_labels("p1"), ("Reset All", None))
            ures = reloaded.undo_step("p1")
            self.assertTrue(ures.is_batch)
            self.assertTrue(ures.active_changed)
            self.assertGreater(reloaded.get_photo_rev("p1"), rev_after_reset)
            self.assertEqual(reloaded.get_state("p1").edits.exposure_ev, 0.75)
            self.assertEqual(reloaded.get_state("p2").edits.saturation, -30.0)
            self.assertTrue(reloaded.get_state("p1").marked_for_export)
            self.assertEqual(reloaded.undo_redo_labels("p1"), ("Exposure", "Reset All"))

            # New edit after Undo of Reset All clears batch redo.
            self.assertTrue(reloaded.has_batch_redo())
            reloaded.apply_edit("p1", EditParams(exposure_ev=1.5))
            self.assertFalse(reloaded.has_batch_redo())
            self.assertEqual(reloaded.can_undo_redo("p2"), (True, False))

    def test_interleaved_ordering_and_conflict_safe_partial_batch_undo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ProjectStateStore(Path(td), project_id="proj1")
            store.apply_edit("p1", EditParams(exposure_ev=1.0))
            store.apply_batch(
                [
                    ("p1", EditParams(exposure_ev=1.0, contrast=25.0)),
                    ("p2", EditParams(contrast=25.0)),
                    ("p3", EditParams(contrast=25.0)),
                ],
                label="Sync All",
            )
            store.apply_edit("p2", EditParams(contrast=25.0, vibrance=15.0))

            # Undo on p2 pops p2's vibrance first, then Sync All, leaving p1's exposure intact.
            s1 = store.undo_step("p2")
            self.assertFalse(s1.is_batch)
            self.assertEqual(store.get_state("p2").edits.vibrance, 0.0)
            self.assertEqual(store.get_state("p2").edits.contrast, 25.0)

            s2 = store.undo_step("p2")
            self.assertTrue(s2.is_batch)
            self.assertEqual(store.get_state("p1").edits.exposure_ev, 1.0)
            self.assertEqual(store.get_state("p1").edits.contrast, 0.0)
            self.assertEqual(store.get_state("p2").edits.contrast, 0.0)
            self.assertEqual(store.get_state("p3").edits.contrast, 0.0)

            # Undo on p1 now pops p1's earlier exposure edit; redo walks forward in reverse order.
            s3 = store.undo_step("p1")
            self.assertFalse(s3.is_batch)
            self.assertEqual(store.get_state("p1").edits.exposure_ev, 0.0)
            r1 = store.redo_step("p1")
            self.assertFalse(r1.is_batch)
            self.assertEqual(store.get_state("p1").edits.exposure_ev, 1.0)
            r2 = store.redo_step("p1")
            self.assertTrue(r2.is_batch)
            self.assertEqual(store.get_state("p2").edits.contrast, 25.0)

            # Overwrite p2's contrast after Sync All; undo from p3 skips p2 so p2 is not clobbered.
            store.apply_edit("p2", EditParams(contrast=50.0))
            s4 = store.undo_step("p3")
            self.assertTrue(s4.is_batch)
            self.assertEqual(store.get_state("p2").edits.contrast, 50.0)
            self.assertEqual(store.get_state("p3").edits.contrast, 0.0)

    def test_noop_batch_does_not_push_undo_entry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = ProjectStateStore(Path(td), project_id="proj1")
            self.assertEqual(store.reset_all_edits(["p1", "p2"], label="Reset All"), [])
            self.assertEqual(store.can_undo_redo("p1"), (False, False))
            self.assertEqual(store.apply_batch([("p1", EditParams())], label="Sync All"), [])
            self.assertEqual(store.can_undo_redo("p1"), (False, False))

    def test_restart_preserves_batch_order_over_prior_photo_history(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            s1 = ProjectStateStore(Path(td), project_id="proj1")
            s1.apply_edit("p1", EditParams(exposure_ev=2.0))

            s2 = ProjectStateStore(Path(td), project_id="proj1")
            s2.apply_batch(
                [("p1", EditParams(exposure_ev=2.0)), ("p2", EditParams(exposure_ev=2.0))],
                label="Sync All",
            )
            self.assertEqual(s2.undo_redo_labels("p1"), ("Sync All", None))
            res = s2.undo_step("p1")
            self.assertTrue(res.is_batch)
            self.assertEqual(s2.get_state("p2").edits.exposure_ev, 0.0)
            self.assertEqual(s2.get_state("p1").edits.exposure_ev, 2.0)


if __name__ == "__main__":
    unittest.main()
