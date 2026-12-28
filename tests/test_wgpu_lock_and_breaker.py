"""Tests for wgpu lock contention (#4), retry/cooldown circuit breakers (#7), and unified-memory trimming (#10)."""

from __future__ import annotations

import concurrent.futures
import threading
import unittest
from unittest.mock import patch

import numpy as np

from bromidelab.adapters import gpu_demosaic as gpu_demosaic_mod
from bromidelab.adapters import wgpu_backend as wgpu_backend_mod
from bromidelab.adapters.gpu_demosaic import WgpuBayerDemosaic
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.models import EditParams, get_stock_spec
from bromidelab.pipeline.fast_lut import get_float_luts as real_get_float_luts


class _DummyBuffer:
    def __init__(self, label: str = "") -> None:
        self.label = label
        self.destroyed = False

    def destroy(self) -> None:
        self.destroyed = True


class _FakeRaw:
    num_colors = 3
    color_desc = b"RGBG"
    raw_pattern = np.array([[0, 1], [3, 2]], dtype=np.uint8)
    raw_type = gpu_demosaic_mod.rawpy.RawType.Flat
    rgb_xyz_matrix = np.eye(3, dtype=np.float64)
    black_level_per_channel = [0, 0, 0, 0]
    white_level = 65535
    camera_white_level_per_channel = [65535, 65535, 65535, 65535]
    camera_whitebalance = [1.0, 1.0, 1.0, 1.0]

    class sizes:
        flip = 0
        top_margin = 0
        left_margin = 0

    def __init__(self, shape: tuple[int, int] = (32, 32)) -> None:
        self.raw_image_visible = np.full(shape, 1024, dtype=np.uint16)


def _make_render_kwargs(
    *,
    photo_id: str,
    seed: int = 1,
    edits: EditParams | None = None,
    bh_delta_fn=None,
    clarity_grid_fn=None,
    tile_w: int = 64,
    tile_h: int = 64,
    tx: int = 0,
    ty: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    halo = 6
    sw = tile_w + halo * 2
    sh = tile_h + halo * 2
    dn_s = rng.uniform(0.05, 0.75, size=(sh, sw, 3)).astype(np.float32)
    veil = np.full((16, 16), 0.01, dtype=np.float32)
    tmap = np.full((16, 16), 0.9, dtype=np.float32)
    bh_d = np.full((16, 16, 3), 0.005, dtype=np.float32)
    clar_g = np.full((16, 16), 0.02, dtype=np.float32)
    eff_edits = edits or EditParams(
        stock_id="neutral",
        sharpening=25.0,
        bloom=15.0,
        dehaze=15.0,
        clarity=20.0,
    )
    lc_key = (photo_id, "fp1", tx, ty, "lc")
    po_key = (photo_id, "fp1", tx, ty, "po")
    return dict(
        photo_id=photo_id,
        dn_s=dn_s,
        lin_core_key=lc_key,
        post_optics_key=po_key,
        spec=get_stock_spec(eff_edits.stock_id),
        edits=eff_edits,
        mod_w=0.0,
        noise_sigma=0.002,
        is_proxy=False,
        wb_gains=np.array([1.05, 1.0, 0.95], dtype=np.float32),
        veil_oriented=veil,
        t_oriented=tmap,
        veil_scale=1.0,
        bh_key=(photo_id, "fp1", "bh"),
        bh_delta_fn=bh_delta_fn or (lambda d=bh_d: d),
        full_w=tile_w * 2,
        full_h=tile_h * 2,
        sx0=0,
        sy0=0,
        sx1=sw,
        sy1=sh,
        x0=halo,
        y0=halo,
        cx0=halo,
        cy0=halo,
        tw=tile_w,
        th=tile_h,
        src_fp_token="fp1",
        flip_h=False,
        norm_rot90=0,
        clarity_key=(photo_id, "fp1", "clar"),
        clarity_grid_fn=clarity_grid_fn or (lambda c=clar_g: c),
    )


class TestWgpuLockAndConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = WgpuRenderBackend(slot_count=2)
        if not self.backend.is_available():
            self.skipTest("No WebGPU adapter available")

    def tearDown(self) -> None:
        self.backend.release_device()

    def test_cpu_callbacks_run_outside_lock(self) -> None:
        bh_lock_free: list[bool] = []
        clarity_lock_free: list[bool] = []
        lut_lock_free: list[bool] = []
        bh_d = np.full((16, 16, 3), 0.005, dtype=np.float32)
        clar_g = np.full((16, 16), 0.02, dtype=np.float32)

        def _assert_unlocked(bucket: list[bool]) -> None:
            acquired = self.backend._lock.acquire(blocking=False)
            if acquired:
                self.backend._lock.release()
            bucket.append(acquired)

        def _bh_fn():
            _assert_unlocked(bh_lock_free)
            return bh_d

        def _clar_fn():
            _assert_unlocked(clarity_lock_free)
            return clar_g

        def _wrapped_luts(spec, edits, mod_w, **_kw):
            _assert_unlocked(lut_lock_free)
            return real_get_float_luts(spec, edits, mod_w, **_kw)

        kwargs = _make_render_kwargs(
            photo_id="p_lock",
            seed=7,
            bh_delta_fn=_bh_fn,
            clarity_grid_fn=_clar_fn,
        )
        with patch.object(wgpu_backend_mod, "get_float_luts", side_effect=_wrapped_luts):
            out = self.backend.render_tile_bgra(**kwargs)

        self.assertIsNotNone(out)
        self.assertEqual(bh_lock_free, [True])
        self.assertEqual(clarity_lock_free, [True])
        self.assertEqual(lut_lock_free, [True])

    def test_two_concurrent_threads_match_single_threaded(self) -> None:
        # Use distinct photo IDs & seeds for reference vs concurrent run.
        kw0 = _make_render_kwargs(photo_id="p_ref0", seed=101, tx=0, ty=0)
        kw1 = _make_render_kwargs(photo_id="p_ref1", seed=202, tx=1, ty=0)
        ref0 = self.backend.render_tile_bgra(**kw0)
        ref1 = self.backend.render_tile_bgra(**kw1)
        self.assertIsNotNone(ref0)
        self.assertIsNotNone(ref1)
        ref0_copy = ref0.copy()
        ref1_copy = ref1.copy()

        self.backend.invalidate_photo("p_ref0")
        self.backend.invalidate_photo("p_ref1")

        # Force both threads to enter CPU compute concurrently with a barrier.
        barrier = threading.Barrier(2, timeout=5.0)
        bh_d = np.full((16, 16, 3), 0.005, dtype=np.float32)

        def _bh_wait():
            barrier.wait()
            return bh_d

        ckw0 = _make_render_kwargs(photo_id="p_c0", seed=101, tx=0, ty=0, bh_delta_fn=_bh_wait)
        ckw1 = _make_render_kwargs(photo_id="p_c1", seed=202, tx=1, ty=0, bh_delta_fn=_bh_wait)

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(self.backend.render_tile_bgra, **ckw0)
            f1 = pool.submit(self.backend.render_tile_bgra, **ckw1)
            out0 = f0.result(timeout=10.0)
            out1 = f1.result(timeout=10.0)

        self.assertIsNotNone(out0)
        self.assertIsNotNone(out1)
        np.testing.assert_array_equal(out0, ref0_copy)
        np.testing.assert_array_equal(out1, ref1_copy)

        # Also test same-key concurrent miss race (both threads share bh_key, clarity_key, lut_key).
        shared_edits = EditParams(
            stock_id="kodak_portra_400",
            sharpening=20.0,
            bloom=12.0,
            dehaze=10.0,
            clarity=18.0,
        )
        skw0 = _make_render_kwargs(photo_id="p_shared", seed=303, edits=shared_edits, tx=0, ty=0)
        skw1 = _make_render_kwargs(photo_id="p_shared", seed=404, edits=shared_edits, tx=1, ty=0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(self.backend.render_tile_bgra, **skw0)
            f1 = pool.submit(self.backend.render_tile_bgra, **skw1)
            s0 = f0.result(timeout=10.0)
            s1 = f1.result(timeout=10.0)
        self.assertIsNotNone(s0)
        self.assertIsNotNone(s1)
        self.assertEqual(s0.shape, (64, 64, 4))
        self.assertEqual(s1.shape, (64, 64, 4))


class TestCircuitBreakers(unittest.TestCase):
    def test_render_backend_recovers_after_transient_and_trips_on_repeated(self) -> None:
        backend = WgpuRenderBackend(slot_count=1)
        if not backend.is_available():
            self.skipTest("No WebGPU adapter available")
        try:
            backend._cooldown_s = 0.05
            base_time = 100.0
            now = [base_time]

            with patch.object(wgpu_backend_mod.time, "monotonic", side_effect=lambda: now[0]):
                with self.assertLogs("bromidelab.wgpu", level="WARNING") as cm:
                    with patch.object(backend, "_bg", side_effect=RuntimeError("boom transient")):
                        res = backend.render_tile_bgra(**_make_render_kwargs(photo_id="p_err"))
                self.assertIsNone(res)
                self.assertIsNone(backend._disabled_reason)
                self.assertEqual(backend._consecutive_errors, 1)
                self.assertFalse(backend.is_available())
                self.assertTrue(any("Transient wgpu error (1/3)" in m for m in cm.output))

                # After cooldown elapses, retry succeeds and resets counter.
                now[0] = base_time + 1.0
                self.assertTrue(backend.is_available())
                ok = backend.render_tile_bgra(**_make_render_kwargs(photo_id="p_ok"))
                self.assertIsNotNone(ok)
                self.assertEqual(backend._consecutive_errors, 0)
                self.assertEqual(backend._retry_after_mono, 0.0)

                # Three consecutive transient errors trip permanent breaker.
                for i in range(3):
                    now[0] += 1.0
                    with patch.object(backend, "_bg", side_effect=RuntimeError(f"boom {i}")):
                        self.assertIsNone(
                            backend.render_tile_bgra(**_make_render_kwargs(photo_id=f"p_fail_{i}"))
                        )
                self.assertIsNotNone(backend._disabled_reason)
                self.assertIn("3 consecutive failures", backend._disabled_reason)
                now[0] += 1000.0
                self.assertFalse(backend.is_available())
        finally:
            backend.release_device()

    def test_render_backend_hard_unavailability_disables_permanently(self) -> None:
        backend = WgpuRenderBackend(slot_count=1)
        with backend._lock:
            backend._trip_breaker_locked("no WebGPU adapter available")
        self.assertEqual(backend._disabled_reason, "no WebGPU adapter available")
        self.assertFalse(backend.is_available())

    def test_demosaic_recovers_after_transient_and_trips_on_repeated(self) -> None:
        dem = WgpuBayerDemosaic()
        dem._cooldown_s = 0.05
        dem._pipelines = {"norm_wb_pass": object()}  # avoid real shader init
        now = [200.0]
        raw = _FakeRaw()
        expected = np.zeros((32, 32, 3), dtype=np.float32)

        with (
            patch.object(gpu_demosaic_mod.time, "monotonic", side_effect=lambda: now[0]),
            patch.object(gpu_demosaic_mod, "_compute_cam_to_rec2020", return_value=np.eye(3)),
        ):
            with self.assertLogs("bromidelab.gpu_demosaic", level="WARNING") as cm:
                with patch.object(dem, "_run_tile_locked", side_effect=RuntimeError("transient")):
                    self.assertIsNone(dem.demosaic_raw(raw))
            self.assertIsNone(dem._disabled_reason)
            self.assertEqual(dem._consecutive_errors, 1)
            self.assertTrue(any("1/3" in m for m in cm.output))

            # During cooldown, returns None without calling _run_tile_locked.
            with patch.object(dem, "_run_tile_locked") as spy:
                self.assertIsNone(dem.demosaic_raw(raw))
                spy.assert_not_called()

            # After cooldown, retry succeeds and resets counter.
            now[0] += 1.0
            with patch.object(dem, "_run_tile_locked", return_value=(expected, 0.1, 0.2)):
                out = dem.demosaic_raw(raw)
            self.assertIsNotNone(out)
            self.assertEqual(dem._consecutive_errors, 0)

            # 3 consecutive transient errors trip permanent breaker.
            for i in range(3):
                now[0] += 1.0
                with patch.object(dem, "_run_tile_locked", side_effect=RuntimeError(f"fail {i}")):
                    self.assertIsNone(dem.demosaic_raw(raw))
            self.assertIsNotNone(dem._disabled_reason)
            self.assertIn("3 consecutive failures", dem._disabled_reason)


class TestMemorySizingAndTrimming(unittest.TestCase):
    def test_vram_default_scales_by_host_ram(self) -> None:
        with (
            patch("bromidelab.hardware.is_low_ram_host", return_value=True),
            patch("bromidelab.adapters.wgpu_backend.is_low_ram_host", return_value=True),
        ):
            low = WgpuRenderBackend()
            low_dem = WgpuBayerDemosaic()
        self.assertEqual(low._max_vram_bytes, 256_000_000)
        self.assertEqual(low._bh_bufs.max_bytes, 32_000_000)
        self.assertEqual(low._dehaze_bufs.max_bytes, 16_000_000)
        self.assertEqual(low._clarity_bufs.max_bytes, 8_000_000)
        self.assertTrue(low_dem._low_ram_host)

        with (
            patch("bromidelab.hardware.is_low_ram_host", return_value=False),
            patch("bromidelab.adapters.wgpu_backend.is_low_ram_host", return_value=False),
        ):
            high = WgpuRenderBackend()
            high_dem = WgpuBayerDemosaic()
        self.assertEqual(high._max_vram_bytes, 512_000_000)
        self.assertEqual(high._bh_bufs.max_bytes, 64_000_000)
        self.assertEqual(high._dehaze_bufs.max_bytes, 32_000_000)
        self.assertEqual(high._clarity_bufs.max_bytes, 16_000_000)
        self.assertFalse(high_dem._low_ram_host)

    def test_trim_other_photos_evicts_non_kept_and_protects_inflight(self) -> None:
        backend = WgpuRenderBackend(max_vram_bytes=256_000_000)
        bufs: dict[str, _DummyBuffer] = {}

        def _put(lru, key, nbytes=1024):
            b = _DummyBuffer(str(key))
            bufs[str(key)] = b
            lru.put(key, b, nbytes)

        for pid in ("keep_a", "drop_b", "inflight_c"):
            _put(backend._lin_core, (pid, "fp", 0, 0, "lc"))
            _put(backend._post_optics, (pid, "fp", 0, 0, "po"))
            _put(backend._bh_bufs, (pid, "fp", "bh"))
            _put(backend._dehaze_bufs, (pid, "fp", False, 0, "veil"))
            _put(backend._clarity_bufs, (pid, "fp", "clar"))
            backend._bh_shapes[(pid, "fp", "bh")] = (16, 16)
            backend._clarity_shapes[(pid, "fp", "clar")] = (16, 16)

        backend._inflight_photos["inflight_c"] = 1
        removed = backend.trim_other_photos({"keep_a"})
        self.assertEqual(removed, 5)

        for name, b in bufs.items():
            if "'drop_b'" in name:
                self.assertTrue(b.destroyed, f"expected {name} destroyed")
            else:
                self.assertFalse(b.destroyed, f"expected {name} preserved")

        self.assertNotIn(("drop_b", "fp", "bh"), backend._bh_shapes)
        self.assertIn(("keep_a", "fp", "bh"), backend._bh_shapes)
        self.assertIn(("inflight_c", "fp", "bh"), backend._bh_shapes)

        # Once inflight drains, trimming removes inflight_c as well.
        backend._inflight_photos.clear()
        self.assertEqual(backend.trim_other_photos({"keep_a"}), 5)

    def test_demosaic_trim_pool_and_low_ram_cap(self) -> None:
        class _FakeWgpu:
            class BufferUsage:
                STORAGE = 1
                COPY_DST = 2
                COPY_SRC = 4
                MAP_READ = 8

        class _FakeDevice:
            def create_buffer(self, *, size, usage, label=""):
                return _DummyBuffer(label)

            def create_bind_group(self, *, layout, entries, label=""):
                return object()

        with patch("bromidelab.hardware.detect_total_ram_gb", return_value=16.0):
            dem = WgpuBayerDemosaic(device=_FakeDevice(), wgpu_mod=_FakeWgpu())
        dem._bgl = {ep: object() for ep in gpu_demosaic_mod._PASS_NAMES}
        dem._params_buf = _DummyBuffer("params")

        # Low-RAM host caps pool at 1 slot even for tiny frames.
        with dem._lock:
            s1 = dem._get_or_create_slot_locked(32, 32, 32, 32, True, 512)
            s2 = dem._get_or_create_slot_locked(64, 64, 64, 64, True, 2048)
        self.assertEqual(len(dem._pool), 1)
        self.assertTrue(s1["b_raw"].destroyed)
        self.assertFalse(s2["b_raw"].destroyed)

        # trim_pool refuses to clear while inflight.
        dem._inflight = 1
        self.assertEqual(dem.trim_pool(), 0)
        self.assertEqual(len(dem._pool), 1)

        # trim_pool clears cleanly when idle.
        dem._inflight = 0
        self.assertEqual(dem.trim_pool(), 1)
        self.assertEqual(len(dem._pool), 0)
        self.assertTrue(s2["b_raw"].destroyed)


class TestReviewFixes(unittest.TestCase):
    def test_oversized_bh_and_core_buffers_render_without_uaf_and_cleanup(self) -> None:
        backend_ref = WgpuRenderBackend(slot_count=1)
        backend_small = WgpuRenderBackend(slot_count=1)
        if not backend_ref.is_available() or not backend_small.is_available():
            backend_ref.release_device()
            backend_small.release_device()
            self.skipTest("No WebGPU adapter available")
        try:
            kw = _make_render_kwargs(photo_id="p_big", seed=42)
            ref = backend_ref.render_tile_bgra(**kw)
            self.assertIsNotNone(ref)
            ref_copy = ref.copy()

            # Force bh_buf, lin_core, and post_optics to exceed max_bytes.
            backend_small._bh_bufs.max_bytes = 16
            backend_small._lin_core.max_bytes = 16
            backend_small._post_optics.max_bytes = 16

            created_bufs: list[tuple[int, object]] = []
            orig_create_data = backend_small._device.create_buffer_with_data
            destroyed_ids: set[int] = set()
            orig_safe_destroy = wgpu_backend_mod._safe_destroy

            def _spy_create_data(*args, **kwargs):
                buf = orig_create_data(*args, **kwargs)
                data = kwargs.get("data")
                if data is not None and getattr(data, "shape", None) == (16, 16, 3):
                    created_bufs.append((id(buf), buf))
                return buf

            def _spy_destroy(buf):
                if buf is not None:
                    destroyed_ids.add(id(buf))
                orig_safe_destroy(buf)

            with (
                patch.object(
                    backend_small._device, "create_buffer_with_data", side_effect=_spy_create_data
                ),
                patch.object(wgpu_backend_mod, "_safe_destroy", side_effect=_spy_destroy),
            ):
                out = backend_small.render_tile_bgra(**kw)

            self.assertIsNotNone(out)
            np.testing.assert_array_equal(out, ref_copy)
            self.assertNotIn(kw["bh_key"], backend_small._bh_shapes)
            self.assertIsNone(backend_small._bh_bufs.get(kw["bh_key"]))
            self.assertIsNone(backend_small._lin_core.get(kw["lin_core_key"]))
            self.assertIsNone(backend_small._post_optics.get(kw["post_optics_key"]))
            self.assertEqual(len(created_bufs), 1)
            self.assertIn(created_bufs[0][0], destroyed_ids)
        finally:
            backend_ref.release_device()
            backend_small.release_device()

    def test_bh_and_clarity_shapes_bounded_after_eviction_and_oom(self) -> None:
        backend = WgpuRenderBackend(max_vram_bytes=256_000_000)
        backend._bh_bufs.max_bytes = 200
        backend._clarity_bufs.max_bytes = 200

        with backend._lock:
            b1 = _DummyBuffer("bh1")
            b2 = _DummyBuffer("bh2")
            b3 = _DummyBuffer("bh3")
            backend._bh_shapes[("p1", "bh")] = (16, 16)
            self.assertTrue(
                backend._put_lru_locked(backend._bh_bufs, ("p1", "bh"), b1, 100, shapes=backend._bh_shapes)
            )
            backend._bh_shapes[("p2", "bh")] = (16, 16)
            self.assertTrue(
                backend._put_lru_locked(backend._bh_bufs, ("p2", "bh"), b2, 100, shapes=backend._bh_shapes)
            )
            # Adding p3 evicts p1 from both LRU and _bh_shapes.
            backend._bh_shapes[("p3", "bh")] = (16, 16)
            self.assertTrue(
                backend._put_lru_locked(backend._bh_bufs, ("p3", "bh"), b3, 100, shapes=backend._bh_shapes)
            )
            self.assertNotIn(("p1", "bh"), backend._bh_shapes)
            self.assertTrue(b1.destroyed)
            self.assertIn(("p2", "bh"), backend._bh_shapes)
            self.assertIn(("p3", "bh"), backend._bh_shapes)

            c1 = _DummyBuffer("c1")
            c2 = _DummyBuffer("c2")
            c3 = _DummyBuffer("c3")
            backend._clarity_shapes[("p1", "c")] = (8, 8)
            self.assertTrue(
                backend._put_lru_locked(backend._clarity_bufs, ("p1", "c"), c1, 100, shapes=backend._clarity_shapes)
            )
            backend._clarity_shapes[("p2", "c")] = (8, 8)
            self.assertTrue(
                backend._put_lru_locked(backend._clarity_bufs, ("p2", "c"), c2, 100, shapes=backend._clarity_shapes)
            )
            backend._clarity_shapes[("p3", "c")] = (8, 8)
            self.assertTrue(
                backend._put_lru_locked(backend._clarity_bufs, ("p3", "c"), c3, 100, shapes=backend._clarity_shapes)
            )
            self.assertNotIn(("p1", "c"), backend._clarity_shapes)
            self.assertTrue(c1.destroyed)

            # OOM clear drops remaining buffers AND clears shape dicts.
            backend._record_transient_error_locked("oom test", RuntimeError("Out of memory"))
            self.assertEqual(backend._bh_shapes, {})
            self.assertEqual(backend._clarity_shapes, {})
            self.assertTrue(b2.destroyed)
            self.assertTrue(b3.destroyed)
            self.assertTrue(c2.destroyed)
            self.assertTrue(c3.destroyed)

    def test_invalidate_photo_and_release_defer_while_inflight(self) -> None:
        backend = WgpuRenderBackend(slot_count=1)
        if not backend.is_available():
            self.skipTest("No WebGPU adapter available")
        entered = threading.Event()
        proceed = threading.Event()
        sentinel = _DummyBuffer("inflight_sentinel")

        def _consume(bgra_view):
            entered.set()
            proceed.wait(timeout=5.0)
            return bgra_view.copy()

        kw = _make_render_kwargs(photo_id="p_inf", seed=13)
        with backend._lock:
            backend._bh_bufs.put(("p_inf", "sentinel"), sentinel, 64)
            backend._bh_shapes[("p_inf", "sentinel")] = (4, 4)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(backend.render_tile_bgra, consume_fn=_consume, **kw)
            self.assertTrue(entered.wait(timeout=5.0))

            # Invalidate while p_inf is in flight: key removed, buffer NOT destroyed yet.
            backend.invalidate_photo("p_inf")
            self.assertIsNone(backend._bh_bufs.get(("p_inf", "sentinel")))
            self.assertNotIn(("p_inf", "sentinel"), backend._bh_shapes)
            self.assertFalse(sentinel.destroyed)

            # release_device() while sibling is in flight must defer instead of crashing it.
            backend.release_device()
            self.assertTrue(backend._deferred_release)
            self.assertIsNotNone(backend._device)

            proceed.set()
            out = fut.result(timeout=10.0)

        self.assertIsNotNone(out)
        self.assertEqual(out.shape, (64, 64, 4))
        self.assertTrue(sentinel.destroyed)
        self.assertIsNone(backend._device)
        self.assertFalse(backend._deferred_release)

    def test_pin_photo_protects_from_trim_other_photos(self) -> None:
        backend = WgpuRenderBackend(max_vram_bytes=256_000_000)
        exp_buf = _DummyBuffer("export_tok")
        oth_buf = _DummyBuffer("other_tok")
        backend._lin_core.put(("export_tok", "fp", 0, 0, "lc"), exp_buf, 1024)
        backend._lin_core.put(("other_tok", "fp", 0, 0, "lc"), oth_buf, 1024)

        # Nested pin: unpinning once still keeps export_tok protected.
        backend.pin_photo("export_tok")
        backend.pin_photo("export_tok")
        self.assertEqual(backend.trim_other_photos({"active"}), 1)
        self.assertTrue(oth_buf.destroyed)
        self.assertFalse(exp_buf.destroyed)

        backend.unpin_photo("export_tok")
        self.assertEqual(backend.trim_other_photos({"active"}), 0)
        self.assertFalse(exp_buf.destroyed)

        backend.unpin_photo("export_tok")
        self.assertEqual(backend.trim_other_photos({"active"}), 1)
        self.assertTrue(exp_buf.destroyed)

    def test_staging_unmap_exception_destroys_staging_read(self) -> None:
        backend = WgpuRenderBackend(slot_count=1)
        if not backend.is_available():
            self.skipTest("No WebGPU adapter available")
        try:
            slot = backend._all_slots[0]
            target_buf = slot.get_staging_read(backend._device, backend._wgpu, 64 * 64 * 4)
            buf_cls = type(target_buf)
            orig_unmap = buf_cls.unmap
            orig_destroy = buf_cls.destroy
            destroyed = [False]

            def _failing_unmap(buf_self):
                if buf_self is target_buf:
                    raise RuntimeError("unmap boom")
                return orig_unmap(buf_self)

            def _spy_destroy(buf_self):
                if buf_self is target_buf:
                    destroyed[0] = True
                return orig_destroy(buf_self)

            with (
                self.assertLogs("bromidelab.wgpu", level="WARNING") as cm,
                patch.object(buf_cls, "unmap", _failing_unmap),
                patch.object(buf_cls, "destroy", _spy_destroy),
            ):
                out = backend.render_tile_bgra(**_make_render_kwargs(photo_id="p_unmap"))

            self.assertIsNone(out)
            self.assertTrue(any("unmap boom" in m for m in cm.output), cm.output)
            self.assertTrue(destroyed[0])
            self.assertIsNone(slot.staging_read)
        finally:
            backend.release_device()

    def test_render_tile_survives_four_sequential_miss_rechecks(self) -> None:
        backend = WgpuRenderBackend(slot_count=1)
        if not backend.is_available():
            self.skipTest("No WebGPU adapter available")
        try:
            kw = _make_render_kwargs(photo_id="p_evict4", seed=99)
            bh_d = np.full((16, 16, 3), 0.005, dtype=np.float32)
            clar_g = np.full((16, 16), 0.02, dtype=np.float32)
            stage = [0]

            # Simulate sibling evictions forcing 4 sequential CPU miss rounds:
            # 0: bh, 1: lut, 2: clarity, 3: veil -> submit on attempt 4 (would fail old range(3)).
            orig_bh_get = backend._bh_bufs.get
            orig_lut_get = backend._lut_pairs.get
            orig_clar_get = backend._clarity_bufs.get
            orig_dehaze_get = backend._dehaze_bufs.get

            def _bh_get(key):
                return orig_bh_get(key)

            def _lut_get(key):
                if stage[0] < 1:
                    return object()
                return orig_lut_get(key)

            def _clar_get(key):
                if stage[0] < 2:
                    return object()
                return orig_clar_get(key)

            def _dehaze_get(key):
                if stage[0] < 3:
                    return object()
                return orig_dehaze_get(key)

            def _bh_fn():
                stage[0] = max(stage[0], 1)
                return bh_d

            def _wrapped_luts(spec, edits, mod_w, **_kw):
                stage[0] = max(stage[0], 2)
                return real_get_float_luts(spec, edits, mod_w, **_kw)

            def _clar_fn():
                stage[0] = max(stage[0], 3)
                return clar_g

            kw["bh_delta_fn"] = _bh_fn
            kw["clarity_grid_fn"] = _clar_fn

            with (
                patch.object(backend._bh_bufs, "get", side_effect=_bh_get),
                patch.object(backend._lut_pairs, "get", side_effect=_lut_get),
                patch.object(backend._clarity_bufs, "get", side_effect=_clar_get),
                patch.object(backend._dehaze_bufs, "get", side_effect=_dehaze_get),
                patch.object(wgpu_backend_mod, "get_float_luts", side_effect=_wrapped_luts),
            ):
                out = backend.render_tile_bgra(**kw)

            self.assertIsNotNone(out)
            self.assertEqual(out.shape, (64, 64, 4))
            self.assertEqual(stage[0], 3)
        finally:
            backend.release_device()


if __name__ == "__main__":
    unittest.main()
