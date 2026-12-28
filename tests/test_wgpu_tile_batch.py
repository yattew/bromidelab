"""Tests for batched wgpu tile submission and optional coalescing on WgpuRenderBackend."""

from __future__ import annotations

import concurrent.futures
import threading
import unittest
from unittest.mock import patch

import numpy as np

from bromidelab.adapters import wgpu_backend as wgpu_backend_mod
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.models import EditParams, get_stock_spec
from bromidelab.pipeline.context import CancelledError


def _make_tile_req(
    *,
    photo_id: str,
    seed: int = 1,
    edits: EditParams | None = None,
    tile_w: int = 64,
    tile_h: int = 64,
    halo: int = 6,
    sx0: int = 0,
    sy0: int = 0,
    cx0: int | None = None,
    cy0: int | None = None,
    x0: int | None = None,
    y0: int | None = None,
    full_w: int = 256,
    full_h: int = 256,
    tx: int = 0,
    ty: int = 0,
    consume_fn=None,
    dn_s_fn=None,
    use_dn_s: bool = True,
    cache_checkpoints: bool | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    sw = tile_w + halo * 2
    sh = tile_h + halo * 2
    dn_s = rng.uniform(0.05, 0.75, size=(sh, sw, 3)).astype(np.float32) if use_dn_s else None
    veil = np.full((16, 16), 0.01, dtype=np.float32)
    tmap = np.full((16, 16), 0.9, dtype=np.float32)
    bh_d = np.full((16, 16, 3), 0.004 + (tx * 0.001), dtype=np.float32)
    clar_g = np.full((16, 16), 0.02 + (ty * 0.002), dtype=np.float32)
    eff_edits = edits or EditParams(
        stock_id="neutral",
        sharpening=25.0,
        bloom=15.0,
        dehaze=15.0,
        clarity=20.0,
    )
    eff_cx0 = halo if cx0 is None else cx0
    eff_cy0 = halo if cy0 is None else cy0
    eff_x0 = halo if x0 is None else x0
    eff_y0 = halo if y0 is None else y0
    req: dict = dict(
        photo_id=photo_id,
        dn_s=dn_s,
        lin_core_key=(photo_id, "fp1", tx, ty, tile_w, tile_h, "lc"),
        post_optics_key=(photo_id, "fp1", tx, ty, tile_w, tile_h, "po"),
        spec=get_stock_spec(eff_edits.stock_id),
        edits=eff_edits,
        mod_w=0.0,
        noise_sigma=0.002,
        is_proxy=False,
        wb_gains=np.array([1.05, 1.0, 0.95], dtype=np.float32),
        veil_oriented=veil,
        t_oriented=tmap,
        veil_scale=1.0,
        bh_key=(photo_id, "fp1", tx, ty, "bh"),
        bh_delta_fn=lambda d=bh_d: d,
        full_w=full_w,
        full_h=full_h,
        sx0=sx0,
        sy0=sy0,
        sx1=sx0 + sw,
        sy1=sy0 + sh,
        x0=eff_x0,
        y0=eff_y0,
        cx0=eff_cx0,
        cy0=eff_cy0,
        tw=tile_w,
        th=tile_h,
        src_fp_token="fp1",
        flip_h=False,
        norm_rot90=0,
        clarity_key=(photo_id, "fp1", tx, ty, "clar"),
        clarity_grid_fn=lambda c=clar_g: c,
    )
    if consume_fn is not None:
        req["consume_fn"] = consume_fn
    if dn_s_fn is not None:
        req["dn_s_fn"] = dn_s_fn
    if cache_checkpoints is not None:
        req["cache_checkpoints"] = cache_checkpoints
    return req


class _SpyBuffer:
    def __init__(self, size: int, usage: int = 0, label: str = "") -> None:
        self.size = int(size)
        self.usage = int(usage)
        self.label = label
        self.destroyed = False
        self.data = bytearray(self.size)
        self.unmap_calls = 0
        self.map_sync_calls = 0

    def destroy(self) -> None:
        self.destroyed = True

    def map_sync(self, mode: int, offset: int, size: int) -> None:
        self.map_sync_calls += 1

    def read_mapped(self, offset: int, size: int, copy: bool = False) -> memoryview:
        if copy:
            return memoryview(bytes(self.data[offset : offset + size]))
        return memoryview(self.data)[offset : offset + size]

    def unmap(self) -> None:
        self.unmap_calls += 1


class _SpyPassEncoder:
    def __init__(self) -> None:
        self.dispatches = 0
        self.ended = False

    def set_pipeline(self, pipe) -> None:
        pass

    def set_bind_group(self, idx: int, bg) -> None:
        pass

    def dispatch_workgroups(self, x: int, y: int, z: int) -> None:
        self.dispatches += 1

    def end(self) -> None:
        self.ended = True


class _SpyCommandEncoder:
    def __init__(self, label: str = "") -> None:
        self.label = label
        self.copies: list[tuple[_SpyBuffer, int, _SpyBuffer, int, int]] = []
        self.passes: list[_SpyPassEncoder] = []

    def begin_compute_pass(self, label: str = "") -> _SpyPassEncoder:
        p = _SpyPassEncoder()
        self.passes.append(p)
        return p

    def copy_buffer_to_buffer(self, src, src_off, dst, dst_off, size) -> None:
        self.copies.append((src, int(src_off), dst, int(dst_off), int(size)))

    def finish(self):
        return ("cmd_buf", self)


class _SpyQueue:
    def __init__(self) -> None:
        self.submits: list[list] = []
        self.writes: list[tuple[_SpyBuffer, int, bytes]] = []

    def write_buffer(self, buf: _SpyBuffer, offset: int, data) -> None:
        raw = bytes(data)
        self.writes.append((buf, int(offset), raw))
        if offset + len(raw) <= len(buf.data):
            buf.data[offset : offset + len(raw)] = raw

    def submit(self, cmd_bufs: list) -> None:
        self.submits.append(list(cmd_bufs))


class _SpyWgpu:
    class BufferUsage:
        STORAGE = 1
        COPY_DST = 2
        COPY_SRC = 4
        MAP_READ = 8
        UNIFORM = 16

    class MapMode:
        READ = 1


class _SpyDevice:
    def __init__(self, max_buffer_size: int = 1024 * 1024 * 1024) -> None:
        self.queue = _SpyQueue()
        self.encoders: list[_SpyCommandEncoder] = []
        self.limits = {"max-buffer-size": max_buffer_size}
        self._buf_seq = 0

    def create_buffer(self, *, size: int, usage: int = 0, label: str = "") -> _SpyBuffer:
        self._buf_seq += 1
        return _SpyBuffer(size, usage, label or f"buf_{self._buf_seq}")

    def create_buffer_with_data(self, *, data, usage: int, label: str = "") -> _SpyBuffer:
        raw = np.ascontiguousarray(data).tobytes()
        buf = self.create_buffer(size=max(16, len(raw)), usage=usage, label=label)
        buf.data[: len(raw)] = raw
        return buf

    def create_bind_group(self, *, layout, entries) -> dict:
        return {"layout": layout, "entries": entries}

    def create_command_encoder(self, label: str = "") -> _SpyCommandEncoder:
        enc = _SpyCommandEncoder(label)
        self.encoders.append(enc)
        return enc


def _make_spy_backend(
    *,
    slot_count: int = 1,
    max_buffer_size: int = 1024 * 1024 * 1024,
) -> tuple[WgpuRenderBackend, _SpyDevice]:
    backend = WgpuRenderBackend(slot_count=slot_count)
    dev = _SpyDevice(max_buffer_size=max_buffer_size)
    wgpu = _SpyWgpu()
    entries = [
        "tone_dehaze_pass",
        "sharp_init_pass",
        "sep_blur_h_pass",
        "sep_blur_v_pass",
        "sharp_mask_pass",
        "rl_v_ratio_pass",
        "rl_v_update_pass",
        "sharp_est_sqrt_pass",
        "sharp_finish_pass",
        "optics_apply_pass",
        "film_lut_pack_pass",
    ]
    backend._wgpu = wgpu
    backend._device = dev
    backend._pipelines = {ep: ep for ep in entries}
    backend._bgls = {ep: ep for ep in entries}
    backend._dummy_f32 = dev.create_buffer(size=16, label="dummy_f32")
    backend._dummy_clarity_buf = dev.create_buffer(size=16, label="dummy_clarity")
    backend._all_slots = [wgpu_backend_mod._TileSlot(dev, wgpu, i) for i in range(slot_count)]
    for s in backend._all_slots:
        backend._free_slots.put(s)
    return backend, dev


class TestWgpuBatchSpy(unittest.TestCase):
    def test_batch_uses_single_encoder_submit_and_map_with_distinct_uniforms(self) -> None:
        for n_tiles in (4, 24):
            with self.subTest(n_tiles=n_tiles):
                backend, dev = _make_spy_backend(slot_count=1)
                reqs = [
                    _make_tile_req(
                        photo_id="p_spy",
                        seed=100 + i,
                        tile_w=32,
                        tile_h=32,
                        sx0=i * 8,
                        sy0=i * 4,
                        x0=6 + i * 2,
                        y0=6 + i,
                        tx=i,
                        ty=0,
                    )
                    for i in range(n_tiles)
                ]
                out = backend.render_tiles_batch(reqs)
                self.assertEqual(len(out), n_tiles)
                for arr in out:
                    self.assertIsNotNone(arr)
                    self.assertEqual(arr.shape, (32, 32, 4))

                # Strictly 1 CommandEncoder, 1 queue.submit, 1 map_sync, 1 unmap.
                self.assertEqual(len(dev.encoders), 1)
                self.assertEqual(len(dev.queue.submits), 1)
                self.assertEqual(len(dev.encoders[0].copies), n_tiles)
                staging_buf = backend._all_slots[0].staging_read[0]
                self.assertEqual(staging_buf.map_sync_calls, 1)
                self.assertEqual(staging_buf.unmap_calls, 1)

                # Each tile's copy destination offset must be distinct and 256-byte aligned.
                offsets = [c[3] for c in dev.encoders[0].copies]
                self.assertEqual(len(set(offsets)), n_tiles)
                for off in offsets:
                    self.assertEqual(off % 256, 0)

                # Each tile must write to its OWN distinct tone uniform buffer with distinct bytes.
                tone_writes = [
                    (id(buf), raw)
                    for buf, _off, raw in dev.queue.writes
                    if buf.label.endswith("_u_tone")
                ]
                self.assertEqual(len(tone_writes), n_tiles)
                self.assertEqual(len({bid for bid, _ in tone_writes}), n_tiles)
                self.assertEqual(len({raw for _, raw in tone_writes}), n_tiles)

                # Each tile must also write to its OWN distinct film uniform buffer.
                film_writes = [
                    (id(buf), raw)
                    for buf, _off, raw in dev.queue.writes
                    if buf.label.endswith("_u_film")
                ]
                self.assertEqual(len(film_writes), n_tiles)
                self.assertEqual(len({bid for bid, _ in film_writes}), n_tiles)
                self.assertEqual(len({raw for _, raw in film_writes}), n_tiles)

                # Deferred destruction counter returns cleanly to 0.
                self.assertEqual(backend._inflight_count, 0)
                self.assertEqual(backend._inflight_photos, {})
                backend.release_device()

    def test_oversized_batch_falls_back_per_tile(self) -> None:
        backend, dev = _make_spy_backend(slot_count=1)
        reqs = [
            _make_tile_req(photo_id="p_over", seed=i, tile_w=16, tile_h=16, tx=i)
            for i in range(25)  # > _BATCH_MAX_TILES (24)
        ]
        fallback_calls = []
        orig_render = backend.render_tile_bgra

        def _spy_render(**kwargs):
            fallback_calls.append(kwargs.get("lin_core_key"))
            return orig_render(**kwargs)

        with patch.object(backend, "render_tile_bgra", side_effect=_spy_render):
            out = backend.render_tiles_batch(reqs)

        self.assertEqual(len(out), 25)
        self.assertEqual(len(fallback_calls), 25)
        self.assertTrue(all(x is not None for x in out))
        self.assertEqual(backend._inflight_count, 0)
        backend.release_device()

    def test_device_limit_exceeded_falls_back_per_tile(self) -> None:
        backend, _dev = _make_spy_backend(slot_count=1, max_buffer_size=1024)
        reqs = [
            _make_tile_req(photo_id="p_lim", seed=i, tile_w=32, tile_h=32, tx=i)
            for i in range(4)
        ]
        lock_states: list[bool] = []

        def _spy_render(**_kwargs):
            lock_states.append(backend._lock.locked())
            return np.zeros((32, 32, 4), dtype=np.uint8)

        with patch.object(backend, "render_tile_bgra", side_effect=_spy_render) as spy:
            out = backend.render_tiles_batch(reqs)
        self.assertEqual(len(out), 4)
        self.assertEqual(spy.call_count, 4)
        self.assertEqual(lock_states, [False, False, False, False])
        self.assertEqual(backend._inflight_count, 0)
        backend.release_device()

    def test_unmap_failure_after_consume_does_not_double_call_consume_fn(self) -> None:
        backend, _dev = _make_spy_backend(slot_count=1)
        consume_calls: list[int] = []
        reqs = [
            _make_tile_req(
                photo_id="p_unmap",
                seed=i,
                tile_w=16,
                tile_h=16,
                tx=i,
                consume_fn=lambda view, idx=i: (consume_calls.append(idx) or idx),
            )
            for i in range(3)
        ]
        orig_unmap = _SpyBuffer.unmap

        def _fail_unmap(buf_self) -> None:
            orig_unmap(buf_self)
            raise RuntimeError("synthetic unmap failure")

        with (
            self.assertLogs("bromidelab.wgpu", level="WARNING") as cm,
            patch.object(_SpyBuffer, "unmap", _fail_unmap),
            patch.object(backend, "render_tile_bgra") as fallback_spy,
        ):
            out = backend.render_tiles_batch(reqs)

        self.assertTrue(any("skipping per-tile fallback" in m for m in cm.output))
        self.assertEqual(consume_calls, [0, 1, 2])
        self.assertEqual(out, [0, 1, 2])
        fallback_spy.assert_not_called()
        self.assertIsNone(backend._all_slots[0].staging_read)
        self.assertEqual(backend._inflight_count, 0)
        backend.release_device()

    def test_release_device_calls_release_gpu_bloom(self) -> None:
        backend, _dev = _make_spy_backend(slot_count=1)
        with patch("bromidelab.adapters.gpu_bloom.release_gpu_bloom") as spy:
            backend.release_device()
        spy.assert_called_once_with(backend, _locked=True)

    def test_trim_other_photos_trims_idle_batch_slots_and_bloom_pool(self) -> None:
        backend, _dev = _make_spy_backend(slot_count=1)
        reqs = [
            _make_tile_req(photo_id="p_trim", seed=i, tile_w=16, tile_h=16, tx=i)
            for i in range(4)
        ]
        backend.render_tiles_batch(reqs)
        self.assertEqual(len(backend._all_slots[0]._batch_slots), 3)

        with patch("bromidelab.adapters.gpu_bloom.trim_gpu_bloom_pool", return_value=2) as spy:
            removed = backend.trim_other_photos(frozenset())

        spy.assert_called_once_with(backend)
        self.assertEqual(len(backend._all_slots[0]._batch_slots), 0)
        self.assertGreaterEqual(removed, 5)  # 3 batch slots + 2 from bloom pool
        backend.release_device()

    def test_batch_submit_failure_falls_back_and_resets_inflight(self) -> None:
        backend, dev = _make_spy_backend(slot_count=1)
        reqs = [
            _make_tile_req(photo_id="p_err", seed=i, tile_w=16, tile_h=16, tx=i)
            for i in range(3)
        ]
        orig_submit = dev.queue.submit
        calls = [0]

        def _fail_first_submit(cmd_bufs):
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("synthetic batch submit failure")
            return orig_submit(cmd_bufs)

        with (
            self.assertLogs("bromidelab.wgpu", level="WARNING") as cm,
            patch.object(dev.queue, "submit", side_effect=_fail_first_submit),
        ):
            out = backend.render_tiles_batch(reqs)

        self.assertTrue(any("falling back per-tile" in m for m in cm.output))
        self.assertEqual(len(out), 3)
        self.assertTrue(all(a is not None and a.shape == (16, 16, 4) for a in out))
        self.assertEqual(calls[0], 4)  # 1 failed batch + 3 fallback tiles
        self.assertEqual(backend._inflight_count, 0)
        self.assertEqual(backend._inflight_photos, {})
        backend.release_device()

    def test_cancelled_error_reraises_and_empty_batch(self) -> None:
        backend, _dev = _make_spy_backend(slot_count=1)
        self.assertEqual(backend.render_tiles_batch([]), [])

        def _cancel():
            raise CancelledError("user cancelled")

        reqs = [
            _make_tile_req(photo_id="p_c", seed=1, tile_w=16, tile_h=16, tx=0),
            _make_tile_req(photo_id="p_c", seed=2, tile_w=16, tile_h=16, tx=1, use_dn_s=False, dn_s_fn=_cancel),
        ]
        with self.assertRaises(CancelledError):
            backend.render_tiles_batch(reqs)
        self.assertEqual(backend._inflight_count, 0)
        backend.release_device()

    def test_concurrent_batch_coalesce_single_submission_no_deadlock(self) -> None:
        backend, dev = _make_spy_backend(slot_count=1)
        n_threads = 6
        reqs = [
            _make_tile_req(photo_id="p_coal", seed=50 + i, tile_w=16, tile_h=16, tx=i)
            for i in range(n_threads)
        ]

        # Give each tile a unique sentinel returned by consume_fn to verify exact routing.
        def _run(i: int):
            req = reqs[i]
            return backend.render_tile_bgra(
                batch_coalesce=True,
                batch_window_ms=40.0,
                consume_fn=lambda view, idx=i: (idx, view.shape),
                **req,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as pool:
            futs = [pool.submit(_run, i) for i in range(n_threads)]
            results = [f.result(timeout=10.0) for f in futs]

        self.assertEqual(results, [(i, (16, 16, 4)) for i in range(n_threads)])
        self.assertEqual(len(dev.queue.submits), 1)
        self.assertEqual(backend._inflight_count, 0)
        backend.release_device()

    def test_coalesce_isolates_per_tile_cancelled_error(self) -> None:
        backend, _dev = _make_spy_backend(slot_count=1)

        def _cancel():
            raise CancelledError("tile 1 cancelled")

        def _run(i: int):
            req = _make_tile_req(
                photo_id="p_ciso",
                seed=70 + i,
                tile_w=16,
                tile_h=16,
                tx=i,
                use_dn_s=(i != 1),
                dn_s_fn=_cancel if i == 1 else None,
            )
            return backend.render_tile_bgra(
                batch_coalesce=True,
                batch_window_ms=30.0,
                **req,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_run, i) for i in range(4)]
            self.assertIsNotNone(futs[0].result(timeout=10.0))
            with self.assertRaises(CancelledError):
                futs[1].result(timeout=10.0)
            self.assertIsNotNone(futs[2].result(timeout=10.0))
            self.assertIsNotNone(futs[3].result(timeout=10.0))

        self.assertEqual(backend._inflight_count, 0)
        backend.release_device()


class TestWgpuBatchRealGpuParity(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = WgpuRenderBackend(slot_count=1)
        if not self.backend.is_available():
            self.skipTest("No WebGPU adapter available")

    def tearDown(self) -> None:
        self.backend.release_device()

    def test_batch_matches_single_tile_exact_across_mixed_sizes_and_options(self) -> None:
        edits_full = EditParams(
            stock_id="kodak_portra_400",
            sharpening=30.0,
            bloom=18.0,
            dehaze=16.0,
            clarity=22.0,
        )
        edits_fast = EditParams(
            stock_id="neutral",
            sharpening=0.0,
            bloom=0.0,
            dehaze=0.0,
            clarity=0.0,
        )
        reqs = [
            _make_tile_req(
                photo_id="p_par",
                seed=11,
                edits=edits_full,
                tile_w=64,
                tile_h=64,
                sx0=0,
                sy0=0,
                cx0=6,
                cy0=6,
                x0=0,
                y0=0,
                tx=0,
                ty=0,
                cache_checkpoints=True,
            ),
            _make_tile_req(
                photo_id="p_par",
                seed=22,
                edits=edits_full,
                tile_w=48,
                tile_h=32,
                sx0=16,
                sy0=24,
                cx0=6,
                cy0=6,
                x0=64,
                y0=16,
                tx=1,
                ty=0,
                cache_checkpoints=False,
            ),
            _make_tile_req(
                photo_id="p_par",
                seed=33,
                edits=edits_fast,
                tile_w=40,
                tile_h=40,
                sx0=8,
                sy0=12,
                cx0=4,
                cy0=4,
                x0=32,
                y0=64,
                tx=0,
                ty=1,
                cache_checkpoints=True,
            ),
            _make_tile_req(
                photo_id="p_par",
                seed=44,
                edits=edits_full,
                tile_w=64,
                tile_h=48,
                sx0=32,
                sy0=8,
                cx0=6,
                cy0=6,
                x0=96,
                y0=80,
                tx=1,
                ty=1,
                cache_checkpoints=False,
            ),
        ]

        refs = [self.backend.render_tile_bgra(**r) for r in reqs]
        self.assertTrue(all(r is not None for r in refs))
        ref_copies = [r.copy() for r in refs]

        self.backend.invalidate_photo("p_par")

        # Spy on our batch create_command_encoder/queue.submit/map_sync on real device.
        # Note: wgpu-py's map_sync() internally creates 1 extra unlabeled encoder+submit.
        dev = self.backend._device
        batch_enc_count = [0]
        submit_before_map = [0]
        map_sync_count = [0]
        orig_enc = dev.create_command_encoder
        orig_submit = dev.queue.submit
        orig_map_sync = None

        def _spy_enc(*args, **kwargs):
            if str(kwargs.get("label", "")).startswith("tile_batch_"):
                batch_enc_count[0] += 1
            return orig_enc(*args, **kwargs)

        def _spy_submit(*args, **kwargs):
            if map_sync_count[0] == 0:
                submit_before_map[0] += 1
            return orig_submit(*args, **kwargs)

        slot_staging = self.backend._all_slots[0].get_staging_read(dev, self.backend._wgpu, 256)
        buf_cls = type(slot_staging)
        orig_map_sync = buf_cls.map_sync

        def _spy_map_sync(buf_self, *args, **kwargs):
            map_sync_count[0] += 1
            return orig_map_sync(buf_self, *args, **kwargs)

        consumed: list[np.ndarray] = []
        batch_reqs = []
        for i, r in enumerate(reqs):
            rc = dict(r)
            if i == 1:
                rc["consume_fn"] = lambda view: (consumed.append(view.copy()) or view.copy())
            batch_reqs.append(rc)

        with (
            patch.object(dev, "create_command_encoder", side_effect=_spy_enc),
            patch.object(dev.queue, "submit", side_effect=_spy_submit),
            patch.object(buf_cls, "map_sync", _spy_map_sync),
        ):
            batched = self.backend.render_tiles_batch(batch_reqs)

        self.assertEqual(batch_enc_count[0], 1)
        self.assertEqual(submit_before_map[0], 1)
        self.assertEqual(map_sync_count[0], 1)
        self.assertEqual(len(consumed), 1)
        self.assertEqual(len(batched), len(refs))
        for i, (b_arr, r_arr) in enumerate(zip(batched, ref_copies)):
            self.assertIsNotNone(b_arr)
            np.testing.assert_array_equal(b_arr, r_arr, err_msg=f"Mismatch on tile {i}")
        self.assertEqual(self.backend._inflight_count, 0)
        self.assertEqual(self.backend._inflight_photos, {})

    def test_real_gpu_concurrent_coalesce_parity(self) -> None:
        reqs = [
            _make_tile_req(photo_id="p_rc", seed=200 + i, tile_w=48, tile_h=48, tx=i, ty=0)
            for i in range(4)
        ]
        refs = [self.backend.render_tile_bgra(**r).copy() for r in reqs]
        self.backend.invalidate_photo("p_rc")

        barrier = threading.Barrier(4, timeout=5.0)
        dev = self.backend._device
        batch_enc_count = [0]
        map_sync_count = [0]
        orig_enc = dev.create_command_encoder
        slot_staging = self.backend._all_slots[0].get_staging_read(dev, self.backend._wgpu, 256)
        buf_cls = type(slot_staging)
        orig_map_sync = buf_cls.map_sync

        def _spy_enc(*args, **kwargs):
            if str(kwargs.get("label", "")).startswith("tile_batch_"):
                batch_enc_count[0] += 1
            return orig_enc(*args, **kwargs)

        def _spy_map_sync(buf_self, *args, **kwargs):
            map_sync_count[0] += 1
            return orig_map_sync(buf_self, *args, **kwargs)

        def _worker(i: int):
            barrier.wait()
            return self.backend.render_tile_bgra(
                batch_coalesce=True,
                batch_window_ms=30.0,
                **reqs[i],
            )

        with (
            patch.object(dev, "create_command_encoder", side_effect=_spy_enc),
            patch.object(buf_cls, "map_sync", _spy_map_sync),
            concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,
        ):
            outs = [f.result(timeout=10.0) for f in [pool.submit(_worker, i) for i in range(4)]]

        self.assertEqual(batch_enc_count[0], 1)
        self.assertEqual(map_sync_count[0], 1)
        for i, (got, exp) in enumerate(zip(outs, refs)):
            np.testing.assert_array_equal(got, exp, err_msg=f"Coalesced mismatch on tile {i}")
        self.assertEqual(self.backend._inflight_count, 0)


if __name__ == "__main__":
    unittest.main()
