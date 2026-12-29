"""Focused parity and GPU-path tests for live Clarity / Film-Base zoomed tile rendering."""

from __future__ import annotations

import time
import unittest

import numpy as np

from bromidelab.adapters.codec import PillowCodec
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.contracts import ComputeProfile, JobSpec, SourceFingerprint, TileSpec
from bromidelab.models import EditParams
from bromidelab.pipeline.context import DecodedSource, FullFrameAnalysis
from bromidelab.pipeline.tile_engine import TileIntermediateCache, render_tile
from tests._helpers import decode_rgb, make_analysis, make_job, make_synthetic_frame, psnr


class _SpyWgpuBackend:
    """Thin proxy around WgpuRenderBackend recording GPU calls and non-None returns."""

    def __init__(self, inner: WgpuRenderBackend) -> None:
        self._inner = inner
        self.bgra_calls = 0
        self.bgra_hits = 0
        self.u8_calls = 0
        self.u8_hits = 0
        self.clarity_keys_seen: list[tuple | None] = []
        self.clarity_grid_shapes: list[tuple[int, ...] | None] = []

    def reset_counts(self) -> None:
        self.bgra_calls = 0
        self.bgra_hits = 0
        self.u8_calls = 0
        self.u8_hits = 0
        self.clarity_keys_seen.clear()
        self.clarity_grid_shapes.clear()

    def is_available(self) -> bool:
        return self._inner.is_available()

    def has_checkpoint(self, *args, **kwargs) -> bool:
        return self._inner.has_checkpoint(*args, **kwargs)

    def render_tile_bgra(self, *, consume_fn=None, **kwargs):
        self.bgra_calls += 1
        self.clarity_keys_seen.append(kwargs.get("clarity_key"))
        fn = kwargs.get("clarity_grid_fn")
        grid = fn() if callable(fn) else None
        arr = grid[0] if isinstance(grid, tuple) else grid
        self.clarity_grid_shapes.append(tuple(arr.shape) if arr is not None else None)
        res = self._inner.render_tile_bgra(consume_fn=consume_fn, **kwargs)
        if res is not None:
            self.bgra_hits += 1
        return res

    def render_tile_u8(self, **kwargs):
        self.u8_calls += 1
        self.clarity_keys_seen.append(kwargs.get("clarity_key"))
        fn = kwargs.get("clarity_grid_fn")
        grid = fn() if callable(fn) else None
        arr = grid[0] if isinstance(grid, tuple) else grid
        self.clarity_grid_shapes.append(tuple(arr.shape) if arr is not None else None)
        res = self._inner.render_tile_u8(**kwargs)
        if res is not None:
            self.u8_hits += 1
        return res

    def invalidate_photo(self, photo_id: str) -> None:
        self._inner.invalidate_photo(photo_id)


def _psnr_and_max_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    max_diff = int(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return psnr(a, b, peak=255.0), max_diff


def _make_job(
    *,
    photo_id: str,
    edits: EditParams,
    level: int,
    tx: int,
    ty: int,
    tile_size: int = 512,
    fmt: str = "png",
    backend_mode: str = "wgpu",
    w: int = 1024,
    h: int = 1024,
) -> JobSpec:
    return make_job(
        job_id=f"test-{photo_id}-L{level}-{tx}-{ty}",
        kind="tile",
        lane="interactive",
        photo_id=photo_id,
        source_fp=SourceFingerprint(size_bytes=w * h, mtime_ns=123456789),
        cache_key=f"ck-{photo_id}-L{level}-{tx}-{ty}-{edits.film_mode}-{edits.clarity}",
        artifact_path="/tmp/out.bin",
        edits=edits,
        tile=TileSpec(level=level, tx=tx, ty=ty, tile_size=tile_size),
        fmt=fmt,
        compute=ComputeProfile(render_backend=backend_mode),
    )


class TestLiveClarityWgpu(unittest.TestCase):
    wgpu_backend: WgpuRenderBackend | None = None
    spy: _SpyWgpuBackend | None = None
    decoded_1k: DecodedSource
    analysis_1k: FullFrameAnalysis

    @classmethod
    def setUpClass(cls) -> None:
        cls.decoded_1k = DecodedSource(
            linear_rec2020=make_synthetic_frame(1024, 1024, seed=42),
            width=1024,
            height=1024,
        )
        cls.analysis_1k = make_analysis(1024, 1024, noise_sigma=0.002)
        backend = WgpuRenderBackend()
        if not backend.is_available():
            raise unittest.SkipTest("wgpu backend unavailable on this host")
        backend.warmup()
        cls.wgpu_backend = backend
        cls.spy = _SpyWgpuBackend(backend)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.wgpu_backend is not None:
            cls.wgpu_backend.release_device()
            cls.wgpu_backend = None
            cls.spy = None

    def _run_parity_case(
        self,
        *,
        name: str,
        edits: EditParams,
        level: int,
        tx: int,
        ty: int,
        tile_size: int = 512,
    ) -> None:
        assert self.spy is not None
        self.spy.reset_counts()
        gpu_cache = TileIntermediateCache()
        cpu_cache = TileIntermediateCache()
        photo_id = f"parity-{name}-L{level}"
        try:
            job_gpu = _make_job(
                photo_id=photo_id,
                edits=edits,
                level=level,
                tx=tx,
                ty=ty,
                tile_size=tile_size,
                fmt="png",
                backend_mode="wgpu",
            )
            job_cpu = _make_job(
                photo_id=photo_id,
                edits=edits,
                level=level,
                tx=tx,
                ty=ty,
                tile_size=tile_size,
                fmt="png",
                backend_mode="cpu",
            )
            out_gpu = render_tile(
                job_gpu,
                decoded=self.decoded_1k,
                analysis=self.analysis_1k,
                tile_cache=gpu_cache,
                render_backend=self.spy,
            )
            out_cpu = render_tile(
                job_cpu,
                decoded=self.decoded_1k,
                analysis=self.analysis_1k,
                tile_cache=cpu_cache,
                render_backend=None,
            )
            self.assertEqual(
                self.spy.u8_hits,
                1,
                f"{name} L{level}: expected wgpu u8 hit (no CPU fallback)",
            )
            self.assertIsNotNone(
                self.spy.clarity_keys_seen[0],
                f"{name} L{level}: expected non-None clarity_key",
            )
            self.assertIsNotNone(
                self.spy.clarity_grid_shapes[0],
                f"{name} L{level}: expected non-None clarity_grid",
            )

            rgb_gpu = decode_rgb(out_gpu.encoded_bytes)
            rgb_cpu = decode_rgb(out_cpu.encoded_bytes)
            psnr, max_diff = _psnr_and_max_diff(rgb_gpu, rgb_cpu)
            print(f"[PARITY] {name:24s} L{level} tx={tx} ty={ty} | PSNR={psnr:.2f} dB | max_diff={max_diff}")
            self.assertGreaterEqual(
                psnr,
                40.0,
                f"{name} L{level}: PSNR {psnr:.2f} dB < 40 dB (max_diff={max_diff})",
            )
        finally:
            self.spy.invalidate_photo(photo_id)
            gpu_cache.clear()
            cpu_cache.clear()

    def test_parity_film_base_clarity_zero_L0_and_L1(self) -> None:
        edits = EditParams(stock_id="neutral", film_mode="film_base", clarity=0.0)
        self._run_parity_case(name="film_base_c0", edits=edits, level=0, tx=1, ty=1)
        self._run_parity_case(name="film_base_c0", edits=edits, level=1, tx=0, ty=0)

    def test_parity_film_sim_clarity_pos35_L0_and_L1(self) -> None:
        edits = EditParams(stock_id="neutral", film_mode="film_sim", clarity=35.0)
        self._run_parity_case(name="film_sim_c+35", edits=edits, level=0, tx=1, ty=0)
        self._run_parity_case(name="film_sim_c+35", edits=edits, level=1, tx=0, ty=0)

    def test_parity_film_sim_clarity_neg35_L0_and_L1(self) -> None:
        edits = EditParams(stock_id="neutral", film_mode="film_sim", clarity=-35.0)
        self._run_parity_case(name="film_sim_c-35", edits=edits, level=0, tx=0, ty=1)
        self._run_parity_case(name="film_sim_c-35", edits=edits, level=1, tx=0, ty=0)

    def test_jpeg_bgra_fast_path_and_mode_switch(self) -> None:
        assert self.spy is not None
        self.spy.reset_counts()
        codec = PillowCodec()
        cache = TileIntermediateCache()
        photo_id = "switch-photo"
        try:
            e_sim = EditParams(stock_id="neutral", film_mode="film_sim", clarity=0.0)
            e_base = EditParams(stock_id="neutral", film_mode="film_base", clarity=0.0)
            e_pos = EditParams(stock_id="neutral", film_mode="film_sim", clarity=35.0)
            e_neg = EditParams(stock_id="neutral", film_mode="film_sim", clarity=-35.0)

            outs = []
            for edits in (e_sim, e_base, e_pos, e_neg):
                job = _make_job(
                    photo_id=photo_id,
                    edits=edits,
                    level=0,
                    tx=0,
                    ty=0,
                    fmt="jpeg",
                    backend_mode="wgpu",
                )
                out = render_tile(
                    job,
                    decoded=self.decoded_1k,
                    analysis=self.analysis_1k,
                    codec=codec,
                    tile_cache=cache,
                    render_backend=self.spy,
                )
                outs.append(decode_rgb(out.encoded_bytes))

            self.assertEqual(self.spy.bgra_hits, 4)
            # First edit (film_sim, clarity=0) has no clarity key; remaining 3 do.
            self.assertIsNone(self.spy.clarity_keys_seen[0])
            self.assertIsNotNone(self.spy.clarity_keys_seen[1])
            self.assertIsNotNone(self.spy.clarity_keys_seen[2])
            self.assertIsNotNone(self.spy.clarity_keys_seen[3])
            # film_mode changes clarity key (invalidates film_sim vs film_base)
            self.assertNotEqual(self.spy.clarity_keys_seen[1], self.spy.clarity_keys_seen[2])
            # Outputs must actually differ visually across edits
            self.assertGreater(int(np.max(np.abs(outs[0].astype(np.int16) - outs[1].astype(np.int16)))), 1)
            self.assertGreater(int(np.max(np.abs(outs[2].astype(np.int16) - outs[3].astype(np.int16)))), 1)
        finally:
            self.spy.invalidate_photo(photo_id)
            cache.clear()

    def test_timing_24_tiles_512_gpu_vs_cpu(self) -> None:
        assert self.spy is not None
        w, h = 3072, 2048  # 6 x 4 = 24 tiles of 512x512
        decoded = DecodedSource(
            linear_rec2020=make_synthetic_frame(w, h, seed=42),
            width=w,
            height=h,
        )
        analysis = make_analysis(w, h, noise_sigma=0.002)
        codec = PillowCodec()
        edits = EditParams(stock_id="neutral", film_mode="film_base", clarity=0.0)
        photo_id = "bench-24"
        gpu_cache = TileIntermediateCache()
        cpu_cache = TileIntermediateCache()
        self.spy.reset_counts()
        try:
            tiles = [(tx, ty) for ty in range(4) for tx in range(6)]

            t0 = time.perf_counter()
            for tx, ty in tiles:
                job = _make_job(
                    photo_id=photo_id,
                    edits=edits,
                    level=0,
                    tx=tx,
                    ty=ty,
                    fmt="jpeg",
                    backend_mode="wgpu",
                    w=w,
                    h=h,
                )
                render_tile(
                    job,
                    decoded=decoded,
                    analysis=analysis,
                    codec=codec,
                    tile_cache=gpu_cache,
                    render_backend=self.spy,
                )
            gpu_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            for tx, ty in tiles:
                job = _make_job(
                    photo_id=photo_id,
                    edits=edits,
                    level=0,
                    tx=tx,
                    ty=ty,
                    fmt="jpeg",
                    backend_mode="cpu",
                    w=w,
                    h=h,
                )
                render_tile(
                    job,
                    decoded=decoded,
                    analysis=analysis,
                    codec=codec,
                    tile_cache=cpu_cache,
                    render_backend=None,
                )
            cpu_ms = (time.perf_counter() - t1) * 1000.0

            self.assertEqual(self.spy.bgra_hits, 24)
            speedup = cpu_ms / max(gpu_ms, 1e-6)
            print(f"[TIMING] 24x 512x512 film_base (eff clarity +14): GPU={gpu_ms:.1f} ms | CPU={cpu_ms:.1f} ms | speedup={speedup:.2f}x")
            self.assertLess(gpu_ms, cpu_ms, f"Expected GPU ({gpu_ms:.1f}ms) faster than CPU ({cpu_ms:.1f}ms)")
        finally:
            self.spy.invalidate_photo(photo_id)
            gpu_cache.clear()
            cpu_cache.clear()
            del decoded

    def test_physics_stock_clarity_gpu_cpu_parity(self) -> None:
        assert self.spy is not None
        w, h = 1024, 1024
        decoded = DecodedSource(
            linear_rec2020=make_synthetic_frame(w, h, seed=42),
            width=w,
            height=h,
        )
        analysis = make_analysis(w, h, noise_sigma=0.002)
        codec = PillowCodec()
        photo_id = "phys-clar"
        gpu_cache = TileIntermediateCache()
        cpu_cache = TileIntermediateCache()
        try:
            for clar in (20.0, -20.0):
                edits = EditParams(stock_id="bare_tungsten", scanner_id="cinema", clarity=clar)
                j_gpu = _make_job(
                    photo_id=photo_id, edits=edits, level=0, tx=0, ty=0, fmt="png", backend_mode="wgpu", w=w, h=h
                )
                j_cpu = _make_job(
                    photo_id=photo_id, edits=edits, level=0, tx=0, ty=0, fmt="png", backend_mode="cpu", w=w, h=h
                )
                out_g = render_tile(j_gpu, decoded=decoded, analysis=analysis, codec=codec, tile_cache=gpu_cache, render_backend=self.spy)
                out_c = render_tile(j_cpu, decoded=decoded, analysis=analysis, codec=codec, tile_cache=cpu_cache, render_backend=None)
                psnr_val, max_diff = _psnr_and_max_diff(decode_rgb(out_g.encoded_bytes), decode_rgb(out_c.encoded_bytes))
                self.assertLessEqual(max_diff, 2, f"physics clarity={clar}: max_diff={max_diff} psnr={psnr_val:.2f}")
                self.assertGreaterEqual(psnr_val, 50.0)
        finally:
            self.spy.invalidate_photo(photo_id)
            gpu_cache.clear()
            cpu_cache.clear()


if __name__ == "__main__":
    unittest.main()
