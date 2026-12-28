"""Isolated ExportWorker subprocess for BromideLab v5.

Guarantees:
- Applies ComputeProfile thread cap at startup (especially CPU half-core export budgets).
- Runs ONLY from frozen JobSpec.edits (never touches ProjectStateStore or state DBs).
- Exits ONLY on Orchestrator SHUTDOWN (+ SHUTDOWN_ACK), control-socket EOF, or os.getppid() == 1
  (NO self-idle timeout — zero split-brain race).
- Honors KILL_JOB with a cancelled-job_id tombstone LRU checked before atomic os.replace().

Run via:
    python -m bromidelab.workers.export_worker --socket <path> --worker-epoch <int>
        --session-epoch <int> --project-id <id> --device <auto|metal|cpu> --max-threads <int>
"""

from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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

from bromidelab.contracts import ComputeProfile, JobResult, JobSpec
from bromidelab.hardware import get_hardware_profile
from bromidelab.ipc.protocol import IpcEnvelope, MsgType
from bromidelab.ipc.transport import TransportError, UdsConnection, connect_uds, make_envelope

_TOMBSTONE_MAX = 512
_HEARTBEAT_INTERVAL_S = 2.0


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
    divisor = (1024.0 * 1024.0) if get_hardware_profile().os_name == "macos" else 1024.0
    return round(float(raw) / divisor, 1)


def _atomic_write_checked(
    dest: Path,
    data: bytes,
    *,
    job_id: str,
    cancel: Any,
    tombstones: _CancelTombstones,
    cancelled_exc: type[BaseException],
) -> int:
    """Write export bytes to unique temp file, verify >0 bytes, re-check tombstone, then rename."""
    if not data:
        raise ValueError(f"Refusing to write empty export artifact for job {job_id}: {dest}")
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
            raise ValueError(f"Export temp file is empty for job {job_id}: {tmp}")
        # Re-check cancellation tombstone immediately BEFORE atomic rename.
        if cancel.is_cancelled() or tombstones.is_cancelled(job_id):
            raise cancelled_exc(f"Cancelled before rename for export job {job_id}")
        os.replace(tmp, dest)
        return size
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@dataclass
class _ActiveExport:
    job_id: str
    cancel: Any
    t0: float = 0.0


class ExportWorkerApp:
    """Overlapped 3-stage full-resolution export subprocess driven strictly by frozen JobSpec.edits."""

    def __init__(
        self,
        *,
        socket_path: str,
        worker_epoch: int,
        session_epoch: int,
        project_id: str,
        profile: ComputeProfile,
        base_cache: Any | None = None,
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

        from bromidelab.adapters.base_cache import BaseFrameDiskCache, compute_demosaic_tag
        from bromidelab.adapters.compute import apply_thread_cap
        from bromidelab.adapters.decoder import decode_image
        from bromidelab.adapters.denoiser import make_denoiser
        from bromidelab.pipeline.context import CancelledError, CancelToken
        from bromidelab.pipeline.runner import analyze_full_frame, render_job

        self._apply_thread_cap = apply_thread_cap
        self._apply_thread_cap(profile)
        self._CancelledError = CancelledError
        self._CancelToken = CancelToken
        self._compute_demosaic_tag = compute_demosaic_tag
        self._base_cache = base_cache if base_cache is not None else BaseFrameDiskCache()
        self._decode_image = decode_image
        self._analyze_full_frame = analyze_full_frame
        self._render_job = render_job
        self._denoiser = make_denoiser("oidn_subgrid")

        # Lazy WebGPU backend (initialized only on first GPU-mode export, circuit-breaker fallback to CPU).
        self._wgpu_backend: Any = None
        self._wgpu_lock = threading.Lock()
        self._wgpu_disabled = False

        self._profile_lock = threading.Lock()
        self._profile = profile
        self._tombstones = _CancelTombstones(_TOMBSTONE_MAX)
        self._jobs_lock = threading.Lock()
        self._max_concurrent = 2
        self._active_jobs: dict[str, _ActiveExport] = {}
        self._render_lock = threading.Lock()
        self._decode_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export-decode")
        self._render_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export-render")
        self._encode_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export-encode")
        self._shutting_down = False

        self._loop: asyncio.AbstractEventLoop | None = None
        self._send_queue: asyncio.Queue[IpcEnvelope | None] | None = None
        self._shutdown_event: asyncio.Event | None = None

    def _get_wgpu_backend(self, *, export_mode: str, profile: ComputeProfile) -> Any:
        if (
            export_mode == "cpu"
            or profile.device == "cpu"
            or profile.render_backend == "cpu"
            or self._wgpu_disabled
        ):
            return None
        with self._wgpu_lock:
            if self._wgpu_disabled:
                return None
            if self._wgpu_backend is None:
                try:
                    from bromidelab.adapters.wgpu_backend import WgpuRenderBackend

                    self._wgpu_backend = WgpuRenderBackend()
                    try:
                        from bromidelab.adapters.compute import probe_gpu_profile

                        gpu_profile = probe_gpu_profile(register=True)
                        print(
                            f"GPU profile: backend={gpu_profile.backend} "
                            f"device={gpu_profile.device_name!r} "
                            f"oidn={gpu_profile.oidn_devices}",
                            file=sys.stderr,
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"GPU probe failed: {exc}", file=sys.stderr, flush=True)
                except Exception as exc:
                    print(
                        f"WgpuRenderBackend init failed; falling back to CPU export: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._wgpu_disabled = True
                    return None
            return self._wgpu_backend

    def _get_profile(self) -> ComputeProfile:
        with self._profile_lock:
            return self._profile

    def _set_profile(self, profile: ComputeProfile, *, background_release: bool = False) -> None:
        with self._profile_lock:
            self._profile = profile
        self._apply_thread_cap(profile)
        release_denoiser = profile.device == "cpu"
        release_gpu = profile.device == "cpu" or profile.render_backend == "cpu"
        backend: Any = None
        if release_gpu:
            with self._wgpu_lock:
                backend = self._wgpu_backend
        if release_denoiser or (release_gpu and backend is not None):
            def _do_release() -> None:
                if release_denoiser:
                    try:
                        self._denoiser.release_device()
                    except Exception:
                        pass
                if release_gpu and backend is not None:
                    try:
                        backend.release_device()
                    except Exception:
                        pass

            if background_release:
                threading.Thread(
                    target=_do_release,
                    name="export-release-device",
                    daemon=True,
                ).start()
            else:
                _do_release()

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

    def _request_shutdown(self, *, set_event: bool = True) -> None:
        if not self._shutting_down:
            self._shutting_down = True
            with self._jobs_lock:
                active = list(self._active_jobs.values())
            for item in active:
                self._tombstones.mark(item.job_id)
                item.cancel.cancel()
        if set_event and self._shutdown_event is not None:
            self._shutdown_event.set()

    def _cancel_job(self, job_id: str) -> None:
        self._tombstones.mark(job_id)
        with self._jobs_lock:
            active = self._active_jobs.get(job_id)
        if active is not None:
            active.cancel.cancel()

    def _dispatch_job(self, job: JobSpec) -> None:
        if self._shutting_down or self._tombstones.is_cancelled(job.job_id):
            self._emit_result(
                MsgType.CANCELLED,
                self._make_base_result(job, "cancelled", message="cancelled_before_start"),
            )
            return

        cancel = self._CancelToken(predicate=lambda: self._tombstones.is_cancelled(job.job_id))
        active = _ActiveExport(job_id=job.job_id, cancel=cancel, t0=time.perf_counter())
        with self._jobs_lock:
            busy = sum(1 for item in self._active_jobs.values() if not item.cancel.is_cancelled())
            total = len(self._active_jobs)
            if busy >= self._max_concurrent or total >= self._max_concurrent + 1:
                self._emit_result(
                    MsgType.FAILED,
                    self._make_base_result(
                        job,
                        "failed",
                        error=f"Export worker busy ({busy}/{self._max_concurrent}, total={total})",
                        message="export_busy",
                    ),
                )
                return
            self._active_jobs[job.job_id] = active

        try:
            self._decode_pool.submit(self._stage_decode, job, active, cancel)
        except RuntimeError:
            self._release_active(active)
            self._emit_result(
                MsgType.CANCELLED,
                self._make_base_result(job, "cancelled", message="worker_shutting_down"),
            )

    def _release_active(self, active: _ActiveExport) -> None:
        with self._jobs_lock:
            if self._active_jobs.get(active.job_id) is active:
                self._active_jobs.pop(active.job_id, None)

    def _finish_cancelled(self, job: JobSpec, active: _ActiveExport, exc: BaseException) -> None:
        elapsed_ms = (time.perf_counter() - active.t0) * 1000.0
        self._release_active(active)
        self._emit_result(
            MsgType.CANCELLED,
            self._make_base_result(
                job,
                "cancelled",
                elapsed_ms=round(elapsed_ms, 2),
                message=str(exc) or "cancelled",
            ),
        )

    def _finish_failed(self, job: JobSpec, active: _ActiveExport, exc: BaseException) -> None:
        traceback.print_exc(file=sys.stderr)
        elapsed_ms = (time.perf_counter() - active.t0) * 1000.0
        self._release_active(active)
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

    def _job_compute_profile(self, job: JobSpec) -> ComputeProfile:
        base_profile = self._get_profile()
        if job.export_mode == "cpu":
            cpu_threads = (
                base_profile.max_threads
                if base_profile.max_threads > 0
                else max(2, (os.cpu_count() or 4) // 2)
            )
            return ComputeProfile(device="cpu", max_threads=cpu_threads, render_backend="cpu")
        return base_profile

    def _stage_decode(self, job: JobSpec, active: _ActiveExport, cancel: Any) -> None:
        """Stage A: Full-resolution decode + scene analysis (overlaps with Stage B of photo N-1)."""
        try:
            cancel.raise_if_cancelled("entry")
            if self._tombstones.is_cancelled(job.job_id):
                raise self._CancelledError(f"Cancelled tombstone for {job.job_id}")
            if not job.artifact_path:
                raise ValueError(f"Export job {job.job_id} missing artifact_path")

            job_profile = self._job_compute_profile(job)
            wgpu_backend = self._get_wgpu_backend(export_mode=job.export_mode, profile=job_profile)
            if wgpu_backend is not None and not wgpu_backend.is_available():
                wgpu_backend = None
            if wgpu_backend is not None and job_profile.render_backend == "auto":
                job_profile = job_profile.model_copy(update={"render_backend": "wgpu"})
            elif wgpu_backend is None and job_profile.render_backend != "cpu":
                job_profile = job_profile.model_copy(update={"render_backend": "cpu"})

            self._emit_result(
                MsgType.PROGRESS,
                self._make_base_result(job, "progress", progress=0.05, message="decode"),
            )
            # Only apply thread cap when render stage isn't holding a different active profile.
            if self._render_lock.acquire(blocking=False):
                try:
                    self._apply_thread_cap(job_profile)
                finally:
                    self._render_lock.release()
            cancel.raise_if_cancelled("decode")
            from bromidelab.adapters.decoder import is_high_iso_raw

            high_iso_fbdd = is_high_iso_raw(job.source_path)
            use_gpu_demosaic = (
                job_profile.render_backend == "wgpu"
                or (job_profile.render_backend == "auto" and wgpu_backend is not None)
            )
            demosaic_tag = self._compute_demosaic_tag(
                job.source_path,
                half_size=False,
                fast_demosaic=False,
                use_gpu_demosaic=use_gpu_demosaic,
            )
            if use_gpu_demosaic and high_iso_fbdd:
                demosaic_tag = "gpu_rcd_fbdd"
            source_tok = job.source_fp.token()
            decoded = self._base_cache.get_decoded(
                source_tok,
                half_size=False,
                demosaic_tag=demosaic_tag,
                source_path=job.source_path,
            )
            if decoded is None:
                decoded = self._decode_image(
                    job.source_path,
                    half_size=False,
                    cancel=cancel,
                    use_gpu_demosaic=use_gpu_demosaic,
                    wgpu_backend=wgpu_backend,
                )
                cancel.raise_if_cancelled("decode_cache_put")
                self._base_cache.put_decoded(
                    source_tok,
                    decoded,
                    half_size=False,
                    demosaic_tag=(decoded.demosaic_used or demosaic_tag),
                    source_path=job.source_path,
                    cancel=cancel,
                    async_write=True,
                )

            cancel.raise_if_cancelled("analyze")
            self._emit_result(
                MsgType.PROGRESS,
                self._make_base_result(job, "progress", progress=0.14, message="analyze"),
            )
            analysis = self._analyze_full_frame(
                decoded.linear_rec2020,
                exif_summary=decoded.exif_summary,
                cancel=cancel,
                orig_w=decoded.width,
                orig_h=decoded.height,
                wgpu_backend=wgpu_backend,
            )
            cancel.raise_if_cancelled("pre_render_submit")
            try:
                self._render_pool.submit(
                    self._stage_render, job, active, cancel, job_profile, decoded, analysis
                )
            except RuntimeError:
                raise self._CancelledError("worker_shutting_down")
        except self._CancelledError as exc:
            self._finish_cancelled(job, active, exc)
        except Exception as exc:
            self._finish_failed(job, active, exc)

    def _stage_render(
        self,
        job: JobSpec,
        active: _ActiveExport,
        cancel: Any,
        job_profile: ComputeProfile,
        decoded: Any,
        analysis: Any,
    ) -> None:
        """Stage B: Single render lane (OIDN + wgpu/CPU + encode bytes)."""
        def _on_progress(pct: float, stage: str) -> None:
            if cancel.is_cancelled() or self._tombstones.is_cancelled(job.job_id):
                return
            mapped = min(0.96, 0.20 + 0.76 * max(0.0, min(1.0, float(pct))))
            self._emit_result(
                MsgType.PROGRESS,
                self._make_base_result(job, "progress", progress=round(mapped, 3), message=stage),
            )

        try:
            cancel.raise_if_cancelled("pre_render")
            job_profile = self._job_compute_profile(job)
            wgpu_backend = self._get_wgpu_backend(export_mode=job.export_mode, profile=job_profile)
            if wgpu_backend is not None and not wgpu_backend.is_available():
                wgpu_backend = None
            if wgpu_backend is not None and job_profile.render_backend == "auto":
                job_profile = job_profile.model_copy(update={"render_backend": "wgpu"})
            elif wgpu_backend is None and job_profile.render_backend != "cpu":
                job_profile = job_profile.model_copy(update={"render_backend": "cpu"})
            effective_job = job.model_copy(update={"compute": job_profile})

            with self._render_lock:
                self._apply_thread_cap(job_profile)
                out = self._render_job(
                    effective_job,
                    decoded=decoded,
                    analysis=analysis,
                    cancel=cancel,
                    on_progress=_on_progress,
                    denoiser=self._denoiser,
                    wgpu_backend=wgpu_backend,
                )

            cancel.raise_if_cancelled("post_render")
            try:
                self._encode_pool.submit(self._stage_encode, job, active, cancel, out)
            except RuntimeError:
                raise self._CancelledError("worker_shutting_down")
        except self._CancelledError as exc:
            self._finish_cancelled(job, active, exc)
        except Exception as exc:
            self._finish_failed(job, active, exc)

    def _stage_encode(self, job: JobSpec, active: _ActiveExport, cancel: Any, out: Any) -> None:
        """Stage C: Atomic temp -> fsync -> tombstone check -> os.replace() + DONE."""
        try:
            cancel.raise_if_cancelled("pre_write")
            dest = Path(job.artifact_path)
            size_bytes = _atomic_write_checked(
                dest,
                out.encoded_bytes,
                job_id=job.job_id,
                cancel=cancel,
                tombstones=self._tombstones,
                cancelled_exc=self._CancelledError,
            )
            elapsed_ms = (time.perf_counter() - active.t0) * 1000.0
            self._release_active(active)
            self._emit_result(
                MsgType.DONE,
                self._make_base_result(
                    job,
                    "done",
                    artifact_path=str(dest),
                    mime=out.mime,
                    size_bytes=size_bytes,
                    width=out.width,
                    height=out.height,
                    elapsed_ms=round(elapsed_ms, 2),
                    progress=1.0,
                    telemetry=out.telemetry,
                    actual_roi_box=out.actual_roi_box,
                    full_crop_w=out.full_crop_w,
                    full_crop_h=out.full_crop_h,
                    native_dims=out.native_dims,
                ),
            )
        except self._CancelledError as exc:
            self._finish_cancelled(job, active, exc)
        except Exception as exc:
            self._finish_failed(job, active, exc)

    async def _sender_loop(self, conn: UdsConnection, queue: asyncio.Queue[IpcEnvelope | None]) -> None:
        while True:
            env = await queue.get()
            if env is None:
                return
            try:
                await conn.send(env)
            except (TransportError, ConnectionResetError, BrokenPipeError, OSError):
                self._request_shutdown()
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
                busy = active_count > 0
            prof = self._get_profile()
            self._enqueue_threadsafe(
                make_envelope(
                    MsgType.HEARTBEAT,
                    {
                        "pid": os.getpid(),
                        "busy": busy,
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
                self._request_shutdown()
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
                    self._request_shutdown()
                    return
                if env.session_epoch:
                    self.session_epoch = int(env.session_epoch)
                if env.type == MsgType.JOB:
                    try:
                        job = JobSpec.model_validate(env.payload)
                    except Exception as exc:
                        print(f"Invalid export JOB payload: {exc}", file=sys.stderr, flush=True)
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
                        self._set_profile(prof, background_release=True)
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
                    self._request_shutdown(set_event=False)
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
            self._request_shutdown()

    async def run(self) -> int:
        self._loop = asyncio.get_running_loop()
        self._send_queue = asyncio.Queue()
        self._shutdown_event = asyncio.Event()

        conn = await connect_uds(self.socket_path)
        sender_task = asyncio.create_task(self._sender_loop(conn, self._send_queue), name="export-sender")
        hb_task = asyncio.create_task(self._heartbeat_loop(self._shutdown_event), name="export-hb")
        wd_task = asyncio.create_task(self._parent_watchdog(self._shutdown_event), name="export-ppid")

        prof = self._get_profile()
        await conn.send(
            make_envelope(
                MsgType.READY,
                {
                    "pid": os.getpid(),
                    "project_id": self.project_id,
                    "device": prof.device,
                    "max_threads": prof.max_threads,
                    "role": "export",
                },
                worker_epoch=self.worker_epoch,
                session_epoch=self.session_epoch,
            )
        )

        recv_task = asyncio.create_task(self._recv_loop(conn, self._shutdown_event), name="export-recv")
        await self._shutdown_event.wait()

        for pool in (self._decode_pool, self._render_pool, self._encode_pool):
            try:
                pool.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass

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
            self._base_cache.flush()
        except Exception:
            pass
        with self._wgpu_lock:
            backend = self._wgpu_backend
        if backend is not None:
            try:
                backend.release_device()
            except Exception:
                pass
        try:
            self._denoiser.release_device()
        except Exception:
            pass
        await conn.close()
        return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BromideLab ExportWorker subprocess")
    parser.add_argument("--socket", required=True, help="AF_UNIX control socket path")
    parser.add_argument("--worker-epoch", type=int, required=True)
    parser.add_argument("--session-epoch", type=int, default=0)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--device", choices=("auto", "metal", "cpu"), default="auto")
    parser.add_argument("--max-threads", type=int, default=0)
    parser.add_argument(
        "--render-backend",
        choices=("auto", "cpu", "wgpu"),
        default="auto",
        help="Preferred render backend.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    profile = ComputeProfile(
        device=args.device,
        max_threads=max(0, int(args.max_threads)),
        render_backend=args.render_backend,
    )
    worker = ExportWorkerApp(
        socket_path=args.socket,
        worker_epoch=args.worker_epoch,
        session_epoch=args.session_epoch,
        project_id=args.project_id,
        profile=profile,
    )
    return asyncio.run(worker.run())


if __name__ == "__main__":
    raise SystemExit(main())
