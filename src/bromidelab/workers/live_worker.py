"""Isolated LiveWorker subprocess for BromideLab v5.

Serves interactive, prep, and thumb lanes over an epoch-stamped AF_UNIX socket with:
- Zero internal job queue (executes Orchestrator-granted lane slots immediately).
- Cancelled-job_id tombstone LRU (max 512) checked at entry, between stages, and pre-rename.
- Single-flight FrameCache acquired strictly OUTSIDE PriorityComputeGate.
- Clean exit on SHUTDOWN (+ SHUTDOWN_ACK), control-socket EOF, or os.getppid() == 1.

Run via:
    python -m bromidelab.workers.live_worker --socket <path> --worker-epoch <int>
        --session-epoch <int> --project-id <id> --device <auto|metal|cpu> --max-threads <int>
"""

from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import io
import os
from pathlib import Path
try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]
import secrets
import sys
import threading
import time
import traceback
from typing import Any

from bromidelab.contracts import (
    ComputeProfile,
    EditParams,
    JobResult,
    JobSpec,
    canonicalize_edits,
    crop_pixel_dims,
)
from bromidelab.hardware import get_hardware_profile
from bromidelab.ipc.protocol import IpcEnvelope, MsgType
from bromidelab.ipc.transport import TransportError, UdsConnection, connect_uds, make_envelope

LANE_LIMITS: dict[str, int] = {
    "interactive": 1,
    "prep": 1,
    "thumb": 2,
}
_TOMBSTONE_MAX = 512
_HEARTBEAT_INTERVAL_S = 2.0
_DEFAULT_CANONICAL_EDITS = canonicalize_edits(EditParams())


class _CancelTombstones:
    """Thread-safe bounded LRU tracking cancelled job_ids (handles pre-registration KILL_JOB)."""

    def __init__(self, max_size: int = _TOMBSTONE_MAX) -> None:
        self._max_size = max(1, int(max_size))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, None] = OrderedDict()

    def mark(self, job_id: str) -> None:
        if not job_id:
            return
        with self._lock:
            self._entries[job_id] = None
            self._entries.move_to_end(job_id)
            while len(self._entries) > self._max_size:
                self._entries.popitem(last=False)

    def is_cancelled(self, job_id: str) -> bool:
        if not job_id:
            return False
        with self._lock:
            return job_id in self._entries


def _rss_mb() -> float:
    if resource is None:
        return 0.0
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return round(float(raw) / divisor, 1)


def _is_default_edits(edits: EditParams) -> bool:
    return canonicalize_edits(edits) == _DEFAULT_CANONICAL_EDITS


def _atomic_write_checked(
    dest: Path,
    data: bytes,
    *,
    job_id: str,
    cancel: Any,
    tombstones: _CancelTombstones,
    cancelled_exc: type[BaseException],
) -> int:
    """Write data to unique temp file, verify >0 bytes, re-check tombstone, then os.replace()."""
    if not data:
        raise ValueError(f"Refusing to write empty artifact for job {job_id}: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(6)
    tmp = dest.parent / f"{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}.{nonce}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        size = int(tmp.stat().st_size)
        if size <= 0:
            raise ValueError(f"Artifact temp file is empty for job {job_id}: {tmp}")
        # Re-check cancellation tombstone immediately BEFORE atomic rename.
        if cancel.is_cancelled() or tombstones.is_cancelled(job_id):
            raise cancelled_exc(f"Cancelled before rename for job {job_id}")
        os.replace(tmp, dest)
        return size
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@dataclass
class _ActiveJob:
    job_id: str
    lane: str
    cancel: Any
    thread: threading.Thread | None = None


class LiveWorkerApp:
    """Async IPC loop + bounded thread-lane executor for LiveWorker."""

    def __init__(
        self,
        *,
        socket_path: str,
        worker_epoch: int,
        session_epoch: int,
        project_id: str,
        profile: ComputeProfile,
    ) -> None:
        self.socket_path = socket_path
        self.worker_epoch = int(worker_epoch)
        self.session_epoch = int(session_epoch)
        self.project_id = project_id

        # Seed BLAS/OpenMP thread-cap env vars BEFORE importing cv2/numpy/pyoidn modules.
        if profile.max_threads > 0:
            val = str(int(profile.max_threads))
            os.environ["OMP_NUM_THREADS"] = val
            os.environ["VECLIB_MAXIMUM_THREADS"] = val
            os.environ["OPENBLAS_NUM_THREADS"] = val

        from bromidelab.adapters.codec import PillowCodec
        from bromidelab.adapters.compute import apply_thread_cap, set_default_cv2_threads
        from bromidelab.adapters.decoder import decode_image
        from bromidelab.adapters.denoiser import make_denoiser
        from bromidelab.pipeline.context import CancelledError, CancelToken
        from bromidelab.pipeline.runner import (
            analyze_full_frame,
            render_fast_thumb,
            render_job,
        )
        from bromidelab.pipeline.tile_engine import TileIntermediateCache, render_tile
        from bromidelab.workers.frame_cache import FrameCache, PriorityComputeGate

        hw = get_hardware_profile()
        self._hw = hw
        self._lane_limits: dict[str, int] = {
            **LANE_LIMITS,
            "interactive": max(1, int(hw.tile_workers)),
        }

        self._apply_thread_cap = apply_thread_cap
        # Cap OpenCV threads so concurrent tile workers never oversubscribe CPU cores,
        # without touching OMP/VECLIB/OPENBLAS env vars used by numpy/OIDN.
        set_default_cv2_threads(int(self._hw.cv2_threads))
        self._apply_thread_cap(profile)
        self._CancelledError = CancelledError
        self._CancelToken = CancelToken
        self._decode_image = decode_image
        self._analyze_full_frame = analyze_full_frame
        self._render_fast_thumb = render_fast_thumb
        self._render_job = render_job
        self._render_tile = render_tile
        self._codec = PillowCodec()
        self._denoiser = make_denoiser("oidn_subgrid")
        self._render_backend: Any = None
        if profile.render_backend == "wgpu" or (
            profile.render_backend == "auto" and profile.device != "cpu"
        ):
            from bromidelab.adapters.wgpu_backend import WgpuRenderBackend

            self._render_backend = WgpuRenderBackend()

        self._profile_lock = threading.Lock()
        self._profile = profile
        self._tombstones = _CancelTombstones(_TOMBSTONE_MAX)
        self._frame_cache = FrameCache(
            max_frames=hw.max_full_frames,
            max_half_frames=hw.max_half_frames,
        )
        self._tile_cache = TileIntermediateCache()
        self._gate = PriorityComputeGate(interactive_permits=hw.tile_workers, bg_permits=1)

        self._jobs_lock = threading.Lock()
        self._active_jobs: dict[str, _ActiveJob] = {}
        self._shutting_down = False

        self._loop: asyncio.AbstractEventLoop | None = None
        self._send_queue: asyncio.Queue[IpcEnvelope | None] | None = None
        self._shutdown_event: asyncio.Event | None = None
        self._shutdown_reason = ""

    def _get_profile(self) -> ComputeProfile:
        with self._profile_lock:
            return self._profile

    def _set_profile(self, profile: ComputeProfile) -> None:
        with self._profile_lock:
            self._profile = profile
        self._apply_thread_cap(profile)
        if profile.device == "cpu":
            try:
                self._denoiser.release_device()
            except Exception:
                pass
        if profile.render_backend == "cpu" or (
            profile.render_backend == "auto" and profile.device == "cpu"
        ):
            if self._render_backend is not None:
                try:
                    self._render_backend.release_device()
                except Exception:
                    pass
        elif self._render_backend is None:
            from bromidelab.adapters.wgpu_backend import WgpuRenderBackend

            self._render_backend = WgpuRenderBackend()

    def _enqueue_threadsafe(self, env: IpcEnvelope) -> None:
        loop = self._loop
        queue = self._send_queue
        if loop is None or queue is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(queue.put_nowait, env)
        except RuntimeError:
            pass

    def _emit_result(self, msg_type: MsgType, result: JobResult) -> None:
        env = make_envelope(
            msg_type,
            result.model_dump(mode="json"),
            worker_epoch=self.worker_epoch,
            session_epoch=result.session_epoch,
        )
        self._enqueue_threadsafe(env)

    def _make_base_result(self, job: JobSpec, status: str, **kwargs: Any) -> JobResult:
        return JobResult(
            job_id=job.job_id,
            kind=job.kind,
            lane=job.lane,
            project_id=job.project_id,
            photo_id=job.photo_id,
            worker_epoch=self.worker_epoch,
            session_epoch=job.session_epoch,
            photo_rev=job.photo_rev,
            cache_key=job.cache_key,
            status=status,
            export_id=job.export_id,
            **kwargs,
        )

    def _request_shutdown(self, reason: str, *, set_event: bool = True) -> None:
        if not self._shutting_down:
            self._shutting_down = True
            self._shutdown_reason = reason
            with self._jobs_lock:
                active = list(self._active_jobs.values())
            for entry in active:
                self._tombstones.mark(entry.job_id)
                entry.cancel.cancel()
        if set_event and self._shutdown_event is not None:
            self._shutdown_event.set()

    def _cancel_job(self, job_id: str) -> None:
        self._tombstones.mark(job_id)
        with self._jobs_lock:
            entry = self._active_jobs.get(job_id)
        if entry is not None:
            entry.cancel.cancel()

    def _dispatch_job(self, job: JobSpec) -> None:
        if self._shutting_down or self._tombstones.is_cancelled(job.job_id):
            self._emit_result(
                MsgType.CANCELLED,
                self._make_base_result(job, "cancelled", message="cancelled_before_start"),
            )
            return

        limit = self._lane_limits.get(job.lane)
        if limit is None:
            self._emit_result(
                MsgType.FAILED,
                self._make_base_result(
                    job,
                    "failed",
                    error=f"Unsupported lane for live_worker: {job.lane!r}",
                    message="unsupported_lane",
                ),
            )
            return

        cancel = self._CancelToken(predicate=lambda: self._tombstones.is_cancelled(job.job_id))
        active = _ActiveJob(job_id=job.job_id, lane=job.lane, cancel=cancel)

        with self._jobs_lock:
            # Count only non-cancelled jobs in this lane (no internal queue).
            busy = sum(
                1
                for item in self._active_jobs.values()
                if item.lane == job.lane and not item.cancel.is_cancelled()
            )
            if busy >= limit:
                self._emit_result(
                    MsgType.FAILED,
                    self._make_base_result(
                        job,
                        "failed",
                        error=f"Lane {job.lane!r} busy ({busy}/{limit})",
                        message="lane_busy",
                    ),
                )
                return
            self._active_jobs[job.job_id] = active

        t = threading.Thread(
            target=self._run_job_thread,
            args=(job, active, cancel),
            name=f"live-{job.lane}-{job.job_id[:10]}",
            daemon=True,
        )
        active.thread = t
        t.start()

    def _release_active_job(self, job_id: str, active: _ActiveJob) -> None:
        with self._jobs_lock:
            if self._active_jobs.get(job_id) is active:
                self._active_jobs.pop(job_id, None)

    def _run_job_thread(self, job: JobSpec, active: _ActiveJob, cancel: Any) -> None:
        t0 = time.perf_counter()
        try:
            cancel.raise_if_cancelled("entry")
            if self._tombstones.is_cancelled(job.job_id):
                raise self._CancelledError(f"Cancelled tombstone for {job.job_id}")

            profile = self._get_profile()
            effective_job = job.model_copy(update={"compute": profile})
            dest = Path(job.artifact_path) if job.artifact_path else None

            if job.kind == "thumb" and _is_default_edits(job.edits) and job.fmt == "jpeg":
                try:
                    thumb_bytes = self._render_fast_thumb(
                        job.source_path,
                        max_edge=int(job.max_edge or job.quality_edge),
                    )
                    cancel.raise_if_cancelled("fast_thumb")
                    width, height = _jpeg_dims(thumb_bytes)
                    size_bytes = 0
                    if dest is not None:
                        size_bytes = _atomic_write_checked(
                            dest,
                            thumb_bytes,
                            job_id=job.job_id,
                            cancel=cancel,
                            tombstones=self._tombstones,
                            cancelled_exc=self._CancelledError,
                        )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self._release_active_job(job.job_id, active)
                    self._emit_result(
                        MsgType.DONE,
                        self._make_base_result(
                            job,
                            "done",
                            artifact_path=str(dest) if dest is not None else None,
                            mime="image/jpeg",
                            size_bytes=size_bytes,
                            width=width,
                            height=height,
                            elapsed_ms=round(elapsed_ms, 2),
                            progress=1.0,
                        ),
                    )
                    return
                except self._CancelledError:
                    raise
                except Exception:
                    # Fall through to full decode/render if embedded thumb extraction fails.
                    pass

            if job.kind in ("export", "roi", "warm_base"):
                half_size = False
            elif job.kind == "tile":
                half_size = bool(job.tile is not None and job.tile.level >= 1)
            elif job.kind in ("thumb", "switching_preview", "decode_info", "preview_uncropped"):
                half_size = True
            elif job.kind in ("preview", "original_preview"):
                # Even a 16:9 crop of a 6024x4024 RAW is 2012px on the half-size long edge
                # (>1.5x medium=1280px), decoding in ~110ms instead of ~3900ms!
                # Export and zoomed ROI always decode full 1:1 sensor resolution.
                crop_max = max(job.edits.crop_w, job.edits.crop_h)
                half_size = (
                    job.quality_edge <= 1920
                    and (not job.apply_crop or (crop_max >= 0.35 and min(job.edits.crop_w, job.edits.crop_h) >= 0.20))
                )
            else:
                half_size = False
            frame_key = (job.photo_id, job.source_fp.token(), half_size)

            def _load_frame():
                self._apply_thread_cap(profile)
                cancel.raise_if_cancelled("decode")
                decoded = self._decode_image(
                    job.source_path,
                    half_size=half_size,
                    cancel=cancel,
                    fast_demosaic=True,
                    use_gpu_demosaic=(profile.render_backend == "wgpu" and not half_size),
                    wgpu_backend=self._render_backend if profile.render_backend == "wgpu" else None,
                )
                cancel.raise_if_cancelled("analyze")
                analysis = self._analyze_full_frame(
                    decoded.linear_rec2020,
                    exif_summary=decoded.exif_summary,
                    cancel=cancel,
                    orig_w=decoded.native_width,
                    orig_h=decoded.native_height,
                )
                return decoded, analysis

            if job.force_reanalyze:
                self._frame_cache.invalidate_photo(job.photo_id)
                self._tile_cache.invalidate_photo(job.photo_id)
                if self._render_backend is not None:
                    self._render_backend.invalidate_photo(job.photo_id)

            # CRITICAL: Acquire FrameCache strictly OUTSIDE PriorityComputeGate to prevent deadlock.
            with self._frame_cache.acquire(frame_key, _load_frame, cancel=cancel) as lease:
                cancel.raise_if_cancelled("post_decode")

                if job.kind == "decode_info":
                    native_dims = (
                        int(lease.analysis.orig_w or lease.decoded.width),
                        int(lease.analysis.orig_h or lease.decoded.height),
                    )
                    full_crop_w, full_crop_h = crop_pixel_dims(
                        native_dims[0], native_dims[1], job.edits, apply_crop=job.apply_crop
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self._release_active_job(job.job_id, active)
                    self._emit_result(
                        MsgType.DONE,
                        self._make_base_result(
                            job,
                            "done",
                            artifact_path=None,
                            mime="application/json",
                            size_bytes=0,
                            width=native_dims[0],
                            height=native_dims[1],
                            elapsed_ms=round(elapsed_ms, 2),
                            progress=1.0,
                            telemetry=lease.analysis.telemetry,
                            full_crop_w=full_crop_w,
                            full_crop_h=full_crop_h,
                            native_dims=native_dims,
                        ),
                    )
                    return

                if job.kind == "warm_base":
                    source_tok = job.source_fp.token()
                    with self._gate.acquire(job.lane, cancel=cancel):
                        cancel.raise_if_cancelled("pre_warm_oidn")
                        if self._tile_cache.get_full_oidn(job.photo_id, source_tok, 0) is None:
                            run_oidn = getattr(self._denoiser, "run_oidn_only", None)
                            if callable(run_oidn):
                                oidn_full = run_oidn(
                                    lease.decoded.linear_rec2020,
                                    is_proxy=False,
                                    compute=profile,
                                    cancel=cancel,
                                )
                                cancel.raise_if_cancelled("post_warm_oidn")
                                if oidn_full is not None:
                                    self._tile_cache.put_full_oidn(
                                        job.photo_id,
                                        source_tok,
                                        0,
                                        oidn_full,
                                    )
                                    h, w = oidn_full.shape[:2]
                                    if min(h, w) >= 2:
                                        import cv2

                                        oidn_l1 = cv2.resize(
                                            oidn_full,
                                            (max(1, w >> 1), max(1, h >> 1)),
                                            interpolation=cv2.INTER_AREA,
                                        )
                                        cancel.raise_if_cancelled("warm_base")
                                        self._tile_cache.put_full_oidn(
                                            job.photo_id,
                                            source_tok,
                                            1,
                                            oidn_l1,
                                        )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self._release_active_job(job.job_id, active)
                    self._emit_result(
                        MsgType.DONE,
                        self._make_base_result(
                            job,
                            "done",
                            artifact_path=None,
                            mime="application/octet-stream",
                            size_bytes=0,
                            width=int(lease.decoded.width),
                            height=int(lease.decoded.height),
                            elapsed_ms=round(elapsed_ms, 2),
                            progress=1.0,
                            telemetry=None,
                        ),
                    )
                    return

                with self._gate.acquire(job.lane, cancel=cancel):
                    cancel.raise_if_cancelled("pre_render")
                    if job.kind == "tile":
                        out = self._render_tile(
                            effective_job,
                            decoded=lease.decoded,
                            analysis=lease.analysis,
                            denoiser=self._denoiser,
                            codec=self._codec,
                            tile_cache=self._tile_cache,
                            cancel=cancel,
                            render_backend=(
                                self._render_backend
                                if profile.render_backend != "cpu"
                                else None
                            ),
                        )
                    elif job.kind == "export":
                        def _on_export_progress(pct: float, stage: str) -> None:
                            if cancel.is_cancelled() or self._tombstones.is_cancelled(job.job_id):
                                return
                            mapped = min(0.96, 0.20 + 0.76 * max(0.0, min(1.0, float(pct))))
                            self._emit_result(
                                MsgType.PROGRESS,
                                self._make_base_result(
                                    job, "progress", progress=round(mapped, 3), message=stage
                                ),
                            )

                        # Do NOT pass raw unoriented/pre-wavelet full_oidn as pre_denoised;
                        # LiveWorker still reuses warm FrameCache + FullFrameAnalysis + Metal wgpu/OIDN devices.
                        wgpu_backend = (
                            self._render_backend
                            if (profile.render_backend != "cpu" and job.export_mode != "cpu")
                            else None
                        )
                        export_profile = (
                            profile.model_copy(update={"device": "cpu", "render_backend": "cpu"})
                            if job.export_mode == "cpu"
                            else profile
                        )
                        export_job = (
                            effective_job
                            if export_profile == profile
                            else job.model_copy(update={"compute": export_profile})
                        )
                        out = self._render_job(
                            export_job,
                            decoded=lease.decoded,
                            analysis=lease.analysis,
                            cancel=cancel,
                            on_progress=_on_export_progress,
                            denoiser=self._denoiser,
                            wgpu_backend=wgpu_backend,
                        )
                    else:
                        out = self._render_job(
                            effective_job,
                            decoded=lease.decoded,
                            analysis=lease.analysis,
                            cancel=cancel,
                            denoiser=self._denoiser,
                        )

            cancel.raise_if_cancelled("post_render")
            size_bytes = 0
            if dest is not None:
                size_bytes = _atomic_write_checked(
                    dest,
                    out.encoded_bytes,
                    job_id=job.job_id,
                    cancel=cancel,
                    tombstones=self._tombstones,
                    cancelled_exc=self._CancelledError,
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._release_active_job(job.job_id, active)
            self._emit_result(
                MsgType.DONE,
                self._make_base_result(
                    job,
                    "done",
                    artifact_path=str(dest) if dest is not None else None,
                    mime=out.mime,
                    size_bytes=size_bytes,
                    width=out.width,
                    height=out.height,
                    elapsed_ms=round(elapsed_ms, 2),
                    progress=1.0,
                    telemetry=(
                        None
                        if job.kind == "thumb"
                        else out.telemetry
                    ),
                    actual_roi_box=out.actual_roi_box,
                    full_crop_w=out.full_crop_w,
                    full_crop_h=out.full_crop_h,
                    native_dims=out.native_dims,
                ),
            )
        except self._CancelledError as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._release_active_job(job.job_id, active)
            self._emit_result(
                MsgType.CANCELLED,
                self._make_base_result(
                    job,
                    "cancelled",
                    elapsed_ms=round(elapsed_ms, 2),
                    message=str(exc) or "cancelled",
                ),
            )
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._release_active_job(job.job_id, active)
            self._emit_result(
                MsgType.FAILED,
                self._make_base_result(
                    job,
                    "failed",
                    elapsed_ms=round(elapsed_ms, 2),
                    error=f"{type(exc).__name__}: {exc}",
                    message=str(exc),
                ),
            )
        finally:
            self._release_active_job(job.job_id, active)

    async def _sender_loop(self, conn: UdsConnection, queue: asyncio.Queue[IpcEnvelope | None]) -> None:
        while True:
            env = await queue.get()
            if env is None:
                return
            try:
                await conn.send(env)
            except (TransportError, ConnectionResetError, BrokenPipeError, OSError):
                self._request_shutdown("send_error")
                return

    async def _heartbeat_loop(self, shutdown_event: asyncio.Event) -> None:
        while not shutdown_event.is_set():
            try:
                await asyncio.wait_for(shutdown_event.wait(), timeout=_HEARTBEAT_INTERVAL_S)
                return
            except asyncio.TimeoutError:
                pass
            with self._jobs_lock:
                active_count = len(self._active_jobs)
            prof = self._get_profile()
            self._enqueue_threadsafe(
                make_envelope(
                    MsgType.HEARTBEAT,
                    {
                        "pid": os.getpid(),
                        "active_jobs": active_count,
                        "device": prof.device,
                        "max_threads": prof.max_threads,
                        "rss_mb": _rss_mb(),
                    },
                    worker_epoch=self.worker_epoch,
                    session_epoch=self.session_epoch,
                )
            )

    async def _parent_watchdog(self, shutdown_event: asyncio.Event) -> None:
        while not shutdown_event.is_set():
            if os.getppid() == 1:
                self._request_shutdown("orphan_ppid_1")
                return
            try:
                await asyncio.wait_for(shutdown_event.wait(), timeout=0.5)
                return
            except asyncio.TimeoutError:
                continue

    async def _recv_loop(self, conn: UdsConnection, shutdown_event: asyncio.Event) -> None:
        try:
            while not shutdown_event.is_set():
                env = await conn.recv()
                if env is None:
                    self._request_shutdown("eof")
                    return
                if env.session_epoch:
                    self.session_epoch = int(env.session_epoch)
                if env.type == MsgType.JOB:
                    try:
                        job = JobSpec.model_validate(env.payload)
                    except Exception as exc:
                        print(f"Invalid JOB payload: {exc}", file=sys.stderr, flush=True)
                        continue
                    self._dispatch_job(job)
                elif env.type == MsgType.KILL_JOB:
                    job_id = str(env.payload.get("job_id", ""))
                    if job_id:
                        self._cancel_job(job_id)
                elif env.type == MsgType.SET_COMPUTE_PROFILE:
                    try:
                        raw = env.payload.get("compute", env.payload)
                        prof = ComputeProfile.model_validate(raw)
                        self._set_profile(prof)
                    except Exception as exc:
                        print(f"Invalid SET_COMPUTE_PROFILE payload: {exc}", file=sys.stderr, flush=True)
                elif env.type == MsgType.PING:
                    self._enqueue_threadsafe(
                        make_envelope(
                            MsgType.HEARTBEAT,
                            {"pid": os.getpid(), "pong": True},
                            worker_epoch=self.worker_epoch,
                            session_epoch=self.session_epoch,
                        )
                    )
                elif env.type == MsgType.SHUTDOWN:
                    self._request_shutdown("shutdown_cmd", set_event=False)
                    try:
                        await conn.send(
                            make_envelope(
                                MsgType.SHUTDOWN_ACK,
                                {"pid": os.getpid()},
                                worker_epoch=self.worker_epoch,
                                session_epoch=self.session_epoch,
                            )
                        )
                    finally:
                        if self._shutdown_event is not None:
                            self._shutdown_event.set()
                    return
        except (TransportError, ConnectionResetError, BrokenPipeError, OSError):
            self._request_shutdown("disconnect")

    async def run(self) -> int:
        self._loop = asyncio.get_running_loop()
        self._send_queue = asyncio.Queue()
        self._shutdown_event = asyncio.Event()

        conn = await connect_uds(self.socket_path)
        sender_task = asyncio.create_task(self._sender_loop(conn, self._send_queue), name="live-sender")
        hb_task = asyncio.create_task(self._heartbeat_loop(self._shutdown_event), name="live-hb")
        wd_task = asyncio.create_task(self._parent_watchdog(self._shutdown_event), name="live-ppid")

        prof = self._get_profile()
        await conn.send(
            make_envelope(
                MsgType.READY,
                {
                    "pid": os.getpid(),
                    "project_id": self.project_id,
                    "device": prof.device,
                    "max_threads": prof.max_threads,
                    "lanes": dict(self._lane_limits),
                },
                worker_epoch=self.worker_epoch,
                session_epoch=self.session_epoch,
            )
        )

        recv_task = asyncio.create_task(self._recv_loop(conn, self._shutdown_event), name="live-recv")
        await self._shutdown_event.wait()

        # Brief grace period for active threads to unwind cleanly after cancellation.
        with self._jobs_lock:
            threads = [item.thread for item in self._active_jobs.values() if item.thread is not None]
        for th in threads:
            th.join(timeout=0.5)

        for task in (recv_task, hb_task, wd_task):
            task.cancel()
        await asyncio.gather(recv_task, hb_task, wd_task, return_exceptions=True)

        self._send_queue.put_nowait(None)
        try:
            await asyncio.wait_for(sender_task, timeout=1.0)
        except asyncio.TimeoutError:
            sender_task.cancel()
            await asyncio.gather(sender_task, return_exceptions=True)

        try:
            self._tile_cache.clear()
        except Exception:
            pass
        try:
            self._denoiser.release_device()
        except Exception:
            pass
        if self._render_backend is not None:
            try:
                self._render_backend.release_device()
            except Exception:
                pass
        await conn.close()
        return 0


def _jpeg_dims(data: bytes) -> tuple[int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return int(im.width), int(im.height)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BromideLab LiveWorker subprocess")
    parser.add_argument("--socket", required=True, help="AF_UNIX control socket path")
    parser.add_argument("--worker-epoch", type=int, required=True)
    parser.add_argument("--session-epoch", type=int, default=0)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--device", choices=("auto", "metal", "cpu"), default="auto")
    parser.add_argument(
        "--render-backend", choices=("auto", "cpu", "wgpu"), default="auto"
    )
    parser.add_argument("--max-threads", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    profile = ComputeProfile(
        device=args.device,
        max_threads=max(0, int(args.max_threads)),
        render_backend=args.render_backend,
    )
    worker = LiveWorkerApp(
        socket_path=args.socket,
        worker_epoch=args.worker_epoch,
        session_epoch=args.session_epoch,
        project_id=args.project_id,
        profile=profile,
    )
    return asyncio.run(worker.run())


if __name__ == "__main__":
    raise SystemExit(main())
