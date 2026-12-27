"""Focused parity, safety, and timing tests for parallel GPU tiled export."""

from __future__ import annotations

import io
import threading
import time
import unittest

import numpy as np
from PIL import Image

from bromidelab.adapters.codec import PillowCodec
from bromidelab.adapters.wgpu_backend import WgpuRenderBackend
from bromidelab.contracts import (
    ComputeProfile,
    JobSpec,
    SceneTelemetry,
    SourceFingerprint,
)
from bromidelab.models import EditParams
from bromidelab.pipeline.context import (
    CancelledError,
    CancelToken,
    DecodedSource,
    FullFrameAnalysis,
)
from bromidelab.pipeline.export_gpu import render_export_gpu


def _make_synthetic_frame(w: int, h: int) -> np.ndarray:
    """Create a deterministic linear Rec.2020 frame with gradients, texture, and highlights."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xx / float(max(1, w - 1))
    ny = yy / float(max(1, h - 1))

    base = 0.04 + 0.72 * (0.65 * nx + 0.35 * ny)
    checker = (((xx // 24).astype(np.int32) + (yy // 24).astype(np.int32)) & 1).astype(
        np.float32
    )
    waves = 0.10 * np.sin(nx * 28.0) * np.cos(ny * 20.0)
    fine = 0.06 * (checker - 0.5) + waves

    r = np.clip(base * 1.15 + fine, 0.005, 1.9)
    g = np.clip(base * 0.96 + fine * 0.85, 0.005, 1.9)
    b = np.clip(base * 0.82 - fine * 0.45 + 0.12 * ny, 0.005, 1.9)
    img = np.stack([r, g, b], axis=-1).astype(np.float32)
    img += rng.normal(0.0, 0.003, size=img.shape).astype(np.float32)
    return np.clip(img, 0.001, 2.0)


def _make_job(photo_id: str, edits: EditParams, w: int, h: int, fmt: str = "png") -> JobSpec:
    return JobSpec(
        job_id=f"export-{photo_id}",
        kind="export",
        lane="export",
        project_id="proj-test",
        photo_id=photo_id,
        photo_name="synthetic.dng",
        source_path="/tmp/synthetic.dng",
        source_fp=SourceFingerprint(size_bytes=w * h * 12, mtime_ns=987654321),
        cache_key=f"ck-{photo_id}-{edits.film_mode}-{edits.clarity}",
        artifact_path="/tmp/export.bin",
        worker_epoch=1,
        session_epoch=1,
        photo_rev=1,
        edits=edits,
        fmt=fmt,
        fmt_quality=92,
        compute=ComputeProfile(render_backend="wgpu"),
    )


def _make_analysis(w: int, h: int) -> FullFrameAnalysis:
    veil = np.full((32, 32), 0.015, dtype=np.float32)
    tmap = np.full((32, 32), 0.85, dtype=np.float32)
    return FullFrameAnalysis(
        telemetry=SceneTelemetry(
            width=w,
            height=h,
            p5_luma=0.05,
            p50_luma=0.22,
            p95_luma=0.72,
            p99_luma=0.88,
            mean_luma=0.25,
            estimated_ev_from_midgray=0.0,
            clipped_highlight_pct=0.0,
            crushed_shadow_pct=0.0,
            mean_a_star=0.0,
            mean_b_star=0.0,
            noise_sigma=0.002,
        ),
        noise_sigma=0.002,
        dehaze_veil=veil,
        dehaze_t_coarse=tmap,
        orig_w=w,
        orig_h=h,
    )


def _decode_rgb(encoded_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(encoded_bytes)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


class _SerializedProxy:
    """Forces sequential execution around a real WgpuRenderBackend for parity/timing baseline."""

    def __init__(self, inner: WgpuRenderBackend) -> None:
        self._inner = inner
        self._serial = threading.Lock()
        self.calls = 0

    def is_available(self) -> bool:
        return self._inner.is_available()

    def render_tile_bgra(self, *, consume_fn=None, **kwargs):
        with self._serial:
            self.calls += 1
            return self._inner.render_tile_bgra(consume_fn=consume_fn, **kwargs)

    def invalidate_photo(self, photo_id: str) -> None:
        self._inner.invalidate_photo(photo_id)


class _ConcurrencySpy:
    """Tracks max simultaneous calls into a real WgpuRenderBackend."""

    def __init__(self, inner: WgpuRenderBackend) -> None:
        self._inner = inner
        self._lock = threading.Lock()
        self._in_flight = 0
        self.max_in_flight = 0
        self.calls = 0
        self.invalidated: list[str] = []

    def is_available(self) -> bool:
        return self._inner.is_available()

    def render_tile_bgra(self, *, consume_fn=None, **kwargs):
        with self._lock:
            self.calls += 1
            self._in_flight += 1
            if self._in_flight > self.max_in_flight:
                self.max_in_flight = self._in_flight
        try:
            return self._inner.render_tile_bgra(consume_fn=consume_fn, **kwargs)
        finally:
            with self._lock:
                self._in_flight -= 1

    def invalidate_photo(self, photo_id: str) -> None:
        self.invalidated.append(photo_id)
        self._inner.invalidate_photo(photo_id)


class _MockBackend:
    """Configurable mock backend for cancellation, None-fallback, and exception tests."""

    def __init__(
        self,
        *,
        fail_on_call: int | None = None,
        return_none: bool = False,
        raise_exc: Exception | None = None,
        cancel_token: CancelToken | None = None,
        delay_s: float = 0.0,
        single_lock: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._single_lock = threading.Lock() if single_lock else None
        self.calls = 0
        self.invalidated: list[str] = []
        self._fail_on_call = fail_on_call
        self._return_none = return_none
        self._raise_exc = raise_exc
        self._cancel_token = cancel_token
        self._delay_s = delay_s

    def is_available(self) -> bool:
        return True

    def render_tile_bgra(self, *, consume_fn=None, tw: int, th: int, **kwargs):
        if self._single_lock is not None:
            with self._single_lock:
                return self._do_tile(tw, th)
        return self._do_tile(tw, th)

    def _do_tile(self, tw: int, th: int):
        with self._lock:
            self.calls += 1
            idx = self.calls
        if self._delay_s > 0.0:
            time.sleep(self._delay_s)
        if self._fail_on_call is not None and idx == self._fail_on_call:
            if self._cancel_token is not None:
                self._cancel_token.cancel()
            if self._raise_exc is not None:
                raise self._raise_exc
            if self._return_none:
                return None
        return np.full((th, tw, 4), 128, dtype=np.uint8)

    def invalidate_photo(self, photo_id: str) -> None:
        self.invalidated.append(photo_id)


class TestExportGpuParallel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.backend_2 = WgpuRenderBackend(slot_count=2)
        if not cls.backend_2.is_available():
            raise unittest.SkipTest("wgpu backend unavailable")
        cls.backend_2.warmup()
        cls.codec = PillowCodec()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.backend_2.release_device()

    def _assert_parallel_matches_sequential(self, edits: EditParams, label: str) -> None:
        w, h = 1536, 1024  # 3x2 = 6 tiles at EXPORT_TILE_SIZE=512
        decoded = DecodedSource(linear_rec2020=_make_synthetic_frame(w, h), width=w, height=h)
        analysis = _make_analysis(w, h)
        job = _make_job(f"parity-{label}", edits, w, h, fmt="png")

        seq_proxy = _SerializedProxy(self.backend_2)
        seq_out = render_export_gpu(
            job,
            decoded=decoded,
            analysis=analysis,
            codec=self.codec,
            wgpu_backend=seq_proxy,
        )
        self.assertIsNotNone(seq_out, f"sequential export returned None for {label}")

        progress_values: list[float] = []
        par_spy = _ConcurrencySpy(self.backend_2)
        par_out = render_export_gpu(
            job,
            decoded=decoded,
            analysis=analysis,
            on_progress=lambda pct, stage: progress_values.append(pct)
            if stage == "film_sim"
            else None,
            codec=self.codec,
            wgpu_backend=par_spy,
        )
        self.assertIsNotNone(par_out, f"parallel export returned None for {label}")
        self.assertEqual(seq_proxy.calls, 6)
        self.assertEqual(par_spy.calls, 6)
        self.assertGreaterEqual(par_spy.max_in_flight, 2, f"expected 2-slot overlap for {label}")
        self.assertEqual(len(par_spy.invalidated), 1)

        # Progress must be strictly monotonic from 0.50 to 0.84.
        self.assertEqual(len(progress_values), 7)
        self.assertAlmostEqual(progress_values[0], 0.50, places=6)
        self.assertAlmostEqual(progress_values[-1], 0.84, places=6)
        for prev, curr in zip(progress_values, progress_values[1:]):
            self.assertGreater(curr, prev, f"non-monotonic progress: {progress_values}")

        seq_rgb = _decode_rgb(seq_out.encoded_bytes)
        par_rgb = _decode_rgb(par_out.encoded_bytes)
        max_diff = int(np.max(np.abs(seq_rgb.astype(np.int16) - par_rgb.astype(np.int16))))
        self.assertEqual(max_diff, 0, f"{label} max_diff={max_diff} != 0")

    def test_parity_film_sim_with_optics_and_clarity(self) -> None:
        edits = EditParams(
            stock_id="kodak_gold_200",
            film_mode="film_sim",
            stock_strength=1.0,
            highlights=-25.0,
            shadows=20.0,
            dehaze=18.0,
            sharpening=35.0,
            bloom=25.0,
            halation=20.0,
            clarity=30.0,
        )
        self._assert_parallel_matches_sequential(edits, "film_sim")

    def test_parity_film_base_with_clarity(self) -> None:
        edits = EditParams(
            stock_id="kodak_gold_200",
            film_mode="film_base",
            stock_strength=1.0,
            sharpening=25.0,
            bloom=15.0,
            clarity=40.0,
        )
        self._assert_parallel_matches_sequential(edits, "film_base")

    def test_single_slot_backend_no_deadlock_and_byte_identical(self) -> None:
        single_backend = WgpuRenderBackend(slot_count=1)
        try:
            self.assertTrue(single_backend.is_available())
            w, h = 1536, 1024
            decoded = DecodedSource(linear_rec2020=_make_synthetic_frame(w, h), width=w, height=h)
            analysis = _make_analysis(w, h)
            edits = EditParams(stock_id="kodak_gold_200", sharpening=25.0, clarity=20.0)
            job = _make_job("single-slot", edits, w, h, fmt="png")

            out_1 = render_export_gpu(
                job, decoded=decoded, analysis=analysis, codec=self.codec, wgpu_backend=single_backend
            )
            out_2 = render_export_gpu(
                job, decoded=decoded, analysis=analysis, codec=self.codec, wgpu_backend=self.backend_2
            )
            self.assertIsNotNone(out_1)
            self.assertIsNotNone(out_2)
            max_diff = int(
                np.max(
                    np.abs(
                        _decode_rgb(out_1.encoded_bytes).astype(np.int16)
                        - _decode_rgb(out_2.encoded_bytes).astype(np.int16)
                    )
                )
            )
            self.assertEqual(max_diff, 0)
        finally:
            single_backend.release_device()

    def test_cancel_inside_tile_propagates_and_aborts_remaining(self) -> None:
        w, h = 2048, 1024  # 4x2 = 8 tiles
        decoded = DecodedSource(linear_rec2020=_make_synthetic_frame(w, h), width=w, height=h)
        analysis = _make_analysis(w, h)
        job = _make_job("cancel-tile", EditParams(stock_id="neutral"), w, h, fmt="png")
        token = CancelToken()
        mock = _MockBackend(
            fail_on_call=2,
            cancel_token=token,
            raise_exc=CancelledError("Cancelled during tile"),
            delay_s=0.01,
        )
        with self.assertRaises(CancelledError):
            render_export_gpu(
                job,
                decoded=decoded,
                analysis=analysis,
                cancel=token,
                codec=self.codec,
                wgpu_backend=mock,
            )
        self.assertLess(mock.calls, 8)
        self.assertEqual(len(mock.invalidated), 1)

    def test_tile_returning_none_falls_back_cleanly_with_warning(self) -> None:
        w, h = 2048, 1024  # 8 tiles
        decoded = DecodedSource(linear_rec2020=_make_synthetic_frame(w, h), width=w, height=h)
        analysis = _make_analysis(w, h)
        job = _make_job("none-tile", EditParams(stock_id="neutral"), w, h, fmt="png")
        mock = _MockBackend(fail_on_call=2, return_none=True, delay_s=0.01)
        with self.assertLogs("bromidelab.export_gpu", level="WARNING") as cm:
            out = render_export_gpu(
                job, decoded=decoded, analysis=analysis, codec=self.codec, wgpu_backend=mock
            )
        self.assertIsNone(out)
        self.assertLess(mock.calls, 8)
        self.assertEqual(len(mock.invalidated), 1)
        self.assertTrue(any("falling back to CPU" in m for m in cm.output))

    def test_tile_raising_runtime_error_falls_back_cleanly_with_warning(self) -> None:
        w, h = 1536, 1024
        decoded = DecodedSource(linear_rec2020=_make_synthetic_frame(w, h), width=w, height=h)
        analysis = _make_analysis(w, h)
        job = _make_job("exc-tile", EditParams(stock_id="neutral"), w, h, fmt="png")
        mock = _MockBackend(
            fail_on_call=1,
            raise_exc=RuntimeError("boom"),
            delay_s=0.005,
        )
        with self.assertLogs("bromidelab.export_gpu", level="WARNING") as cm:
            out = render_export_gpu(
                job, decoded=decoded, analysis=analysis, codec=self.codec, wgpu_backend=mock
            )
        self.assertIsNone(out)
        self.assertEqual(len(mock.invalidated), 1)
        self.assertTrue(any("RuntimeError: boom" in m for m in cm.output))

    def test_unavailable_backend_logs_warning_while_none_is_silent(self) -> None:
        w, h = 512, 512
        decoded = DecodedSource(linear_rec2020=_make_synthetic_frame(w, h), width=w, height=h)
        analysis = _make_analysis(w, h)
        job = _make_job("unavail", EditParams(stock_id="neutral"), w, h, fmt="png")

        with self.assertNoLogs("bromidelab.export_gpu", level="WARNING"):
            self.assertIsNone(
                render_export_gpu(
                    job, decoded=decoded, analysis=analysis, codec=self.codec, wgpu_backend=None
                )
            )

        class _Unavailable:
            def is_available(self) -> bool:
                return False

        with self.assertLogs("bromidelab.export_gpu", level="WARNING") as cm:
            self.assertIsNone(
                render_export_gpu(
                    job,
                    decoded=decoded,
                    analysis=analysis,
                    codec=self.codec,
                    wgpu_backend=_Unavailable(),
                )
            )
        self.assertTrue(any("unavailable" in m for m in cm.output))

    def test_timing_sequential_vs_parallel_real_wgpu(self) -> None:
        w, h = 3072, 2048  # 6x4 = 24 tiles
        decoded = DecodedSource(linear_rec2020=_make_synthetic_frame(w, h), width=w, height=h)
        analysis = _make_analysis(w, h)
        edits = EditParams(
            stock_id="kodak_gold_200",
            film_mode="film_sim",
            stock_strength=1.0,
            highlights=-20.0,
            shadows=20.0,
            dehaze=15.0,
            sharpening=40.0,
            bloom=25.0,
            halation=20.0,
            clarity=30.0,
        )
        job = _make_job("bench-3072", edits, w, h, fmt="jpeg")

        # Warm shader/LUT paths on the target dimensions.
        render_export_gpu(
            job, decoded=decoded, analysis=analysis, codec=self.codec, wgpu_backend=self.backend_2
        )

        seq_proxy = _SerializedProxy(self.backend_2)
        seq_times: list[float] = []
        par_times: list[float] = []
        for _ in range(3):
            out_s = render_export_gpu(
                job, decoded=decoded, analysis=analysis, codec=self.codec, wgpu_backend=seq_proxy
            )
            self.assertIsNotNone(out_s)
            seq_times.append(out_s.stage_ms["film_sim"])

            out_p = render_export_gpu(
                job,
                decoded=decoded,
                analysis=analysis,
                codec=self.codec,
                wgpu_backend=self.backend_2,
            )
            self.assertIsNotNone(out_p)
            par_times.append(out_p.stage_ms["film_sim"])

        seq_med = sorted(seq_times)[1]
        par_med = sorted(par_times)[1]
        speedup = seq_med / max(par_med, 1e-6)
        print(
            f"\n[bench 3072x2048 24-tile film_sim on {self.backend_2.adapter_name}] "
            f"seq={seq_med:.1f} ms {seq_times} | par2={par_med:.1f} ms {par_times} | "
            f"speedup={speedup:.2f}x"
        )


if __name__ == "__main__":
    unittest.main()
