"""Isolated ExportWorker subprocess for BromideLab.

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

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any

from bromidelab.contracts import ComputeProfile, JobSpec
from bromidelab.ipc.protocol import MsgType
from bromidelab.workers.base import BaseWorkerApp, parse_worker_args, seed_thread_env


@dataclass
class _ActiveExport:
    job_id: str
    cancel: Any
    t0: float = 0.0


class ExportWorkerApp(BaseWorkerApp):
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
        super().__init__(
            role_name="export",
            socket_path=socket_path,
            worker_epoch=worker_epoch,
            session_epoch=session_epoch,
            project_id=project_id,
            profile=profile,
        )
        # Seed BLAS/OpenMP thread-cap env vars BEFORE importing cv2/numpy/pyoidn modules.
        seed_thread_env(profile)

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

        self._max_concurrent = 2
        self._render_lock = threading.Lock()
        self._decode_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export-decode")
        self._render_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export-render")
        self._encode_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="export-encode")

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
                    except Exception as exc:
                        self._logger.debug("Denoiser release failed: %s", exc)
                if release_gpu and backend is not None:
                    try:
                        backend.release_device()
                    except Exception as exc:
                        self._logger.debug("WebGPU release failed: %s", exc)

            if background_release:
                threading.Thread(
                    target=_do_release,
                    name="export-release-device",
                    daemon=True,
                ).start()
            else:
                _do_release()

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

    def _resolve_job_backend(self, job: JobSpec) -> tuple[ComputeProfile, Any | None]:
        job_profile = self._job_compute_profile(job)
        wgpu_backend = self._get_wgpu_backend(export_mode=job.export_mode, profile=job_profile)
        if wgpu_backend is not None and not wgpu_backend.is_available():
            wgpu_backend = None
        if wgpu_backend is not None and job_profile.render_backend == "auto":
            job_profile = job_profile.model_copy(update={"render_backend": "wgpu"})
        elif wgpu_backend is None and job_profile.render_backend != "cpu":
            job_profile = job_profile.model_copy(update={"render_backend": "cpu"})
        return job_profile, wgpu_backend

    def _stage_decode(self, job: JobSpec, active: _ActiveExport, cancel: Any) -> None:
        """Stage A: Full-resolution decode + scene analysis (overlaps with Stage B of photo N-1)."""
        try:
            cancel.raise_if_cancelled("entry")
            if self._tombstones.is_cancelled(job.job_id):
                raise self._CancelledError(f"Cancelled tombstone for {job.job_id}")
            if not job.artifact_path:
                raise ValueError(f"Export job {job.job_id} missing artifact_path")

            job_profile, wgpu_backend = self._resolve_job_backend(job)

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
            from bromidelab.adapters.codec import extract_stamp_fields

            _stamp_meta = extract_stamp_fields(decoded.exif_bytes, job.source_path)
            analysis = self._analyze_full_frame(
                decoded.linear_rec2020,
                exif_summary=decoded.exif_summary,
                cancel=cancel,
                orig_w=decoded.width,
                orig_h=decoded.height,
                wgpu_backend=wgpu_backend,
                as_shot_kelvin=decoded.as_shot_kelvin,
                capture_timestamp=_stamp_meta.get("timestamp", ""),
                location_label=_stamp_meta.get("location", ""),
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
            job_profile, wgpu_backend = self._resolve_job_backend(job)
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
            size_bytes = self._write_checked(dest, out.encoded_bytes, job_id=job.job_id, cancel=cancel)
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

    def _ready_payload(self) -> dict[str, Any]:
        return {**super()._ready_payload(), "role": "export"}

    def _stop_executors(self) -> bool:
        pools = (self._decode_pool, self._render_pool, self._encode_pool)
        for pool in pools:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except Exception as exc:
                self._logger.debug("Pool shutdown failed: %s", exc)
        pool_threads = [th for pool in pools for th in list(getattr(pool, "_threads", ()))]
        deadline = time.monotonic() + 2.5
        for th in pool_threads:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            th.join(timeout=rem)
        return any(th.is_alive() for th in pool_threads)

    def _cleanup_resources(self, *, threads_alive: bool) -> None:
        try:
            self._base_cache.flush()
        except Exception as exc:
            self._logger.warning("ExportWorker base_cache flush failed: %s", exc)
        if threads_alive:
            print(
                "Skipping GPU/OIDN device release on ExportWorker shutdown: worker thread still alive",
                file=sys.stderr,
                flush=True,
            )
            return
        with self._wgpu_lock:
            backend = self._wgpu_backend
        if backend is not None:
            try:
                backend.release_device()
            except Exception as exc:
                self._logger.debug("ExportWorker WebGPU release failed: %s", exc)
        try:
            self._denoiser.release_device()
        except Exception as exc:
            self._logger.debug("ExportWorker denoiser release failed: %s", exc)


def main(argv: list[str] | None = None) -> int:
    args = parse_worker_args("BromideLab ExportWorker subprocess", argv)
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
