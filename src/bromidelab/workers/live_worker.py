"""Isolated LiveWorker subprocess for BromideLab.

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

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import io
import logging
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any

from bromidelab.contracts import (
    RAW_EXTENSIONS,
    ComputeProfile,
    EditParams,
    JobSpec,
    canonicalize_edits,
    crop_pixel_dims,
)
from bromidelab.hardware import get_hardware_profile
from bromidelab.ipc.protocol import MsgType
from bromidelab.workers.base import (
    BaseWorkerApp,
    parse_worker_args,
    rss_mb as _rss_mb,
    seed_thread_env,
)

logger = logging.getLogger("bromidelab.worker.live")

LANE_LIMITS: dict[str, int] = {
    "interactive": 1,
    "prep": 1,
    "thumb": 2,
}
_DEFAULT_CANONICAL_EDITS = canonicalize_edits(EditParams())


def _release_singleton_gpu_wavelets() -> None:
    try:
        from bromidelab.adapters.gpu_wavelets import release_gpu_wavelets

        release_gpu_wavelets(None)
    except Exception as exc:
        logger.debug("release_gpu_wavelets failed: %s", exc)
    try:
        from bromidelab.adapters.gpu_bloom import release_gpu_bloom

        release_gpu_bloom(None)
    except Exception as exc:
        logger.debug("release_gpu_bloom failed: %s", exc)


def _is_default_edits(edits: EditParams) -> bool:
    return canonicalize_edits(edits) == _DEFAULT_CANONICAL_EDITS


@dataclass
class _ActiveJob:
    job_id: str
    lane: str
    cancel: Any
    thread: threading.Thread | None = None


class LiveWorkerApp(BaseWorkerApp):
    """Async IPC loop + bounded thread-lane executor for LiveWorker."""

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
            role_name="live",
            socket_path=socket_path,
            worker_epoch=worker_epoch,
            session_epoch=session_epoch,
            project_id=project_id,
            profile=profile,
        )
        # Seed BLAS/OpenMP thread-cap env vars BEFORE importing cv2/numpy/pyoidn modules.
        seed_thread_env(profile)

        from bromidelab.adapters.base_cache import BaseFrameDiskCache, compute_demosaic_tag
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
        self._compute_demosaic_tag = compute_demosaic_tag
        self._base_cache = base_cache if base_cache is not None else BaseFrameDiskCache()
        self._decode_image = decode_image
        self._analyze_full_frame = analyze_full_frame
        self._render_fast_thumb = render_fast_thumb
        self._render_job = render_job
        self._render_tile = render_tile
        self._codec = PillowCodec()
        self._denoiser = make_denoiser("oidn_subgrid")
        self._render_backend_lock = threading.Lock()
        self._render_backend: Any = None
        if profile.render_backend == "wgpu" or (
            profile.render_backend == "auto" and profile.device != "cpu"
        ):
            try:
                from bromidelab.adapters.wgpu_backend import WgpuRenderBackend

                self._render_backend = WgpuRenderBackend()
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
                    f"WgpuRenderBackend init failed; falling back to CPU: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                self._render_backend = None

        self._frame_cache = FrameCache(
            max_frames=hw.max_full_frames,
            max_half_frames=hw.max_half_frames,
        )
        self._tile_cache = TileIntermediateCache()
        self._preview_dn_lock = threading.Lock()
        self._preview_dn_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._preview_dn_bytes = 0
        self._gate = PriorityComputeGate(interactive_permits=hw.tile_workers, bg_permits=1)

        self._recent_photos_lock = threading.Lock()
        self._recent_photo_ids: OrderedDict[str, None] = OrderedDict()

    def _preview_dn_get(self, key: tuple[Any, ...]) -> Any | None:
        with self._preview_dn_lock:
            arr = self._preview_dn_cache.get(key)
            if arr is not None:
                self._preview_dn_cache.move_to_end(key)
            return arr

    def _preview_dn_put(self, key: tuple[Any, ...], arr: Any) -> None:
        max_bytes = 256 * 1024 * 1024
        max_entries = 8
        nbytes = int(getattr(arr, "nbytes", 0))
        if nbytes <= 0 or nbytes > max_bytes:
            return
        import numpy as np

        snap = np.array(arr, dtype=np.float32, copy=True)
        snap.setflags(write=False)
        with self._preview_dn_lock:
            prev = self._preview_dn_cache.pop(key, None)
            if prev is not None:
                self._preview_dn_bytes -= int(prev.nbytes)
            self._preview_dn_cache[key] = snap
            self._preview_dn_bytes += int(snap.nbytes)
            self._preview_dn_cache.move_to_end(key)
            while (
                len(self._preview_dn_cache) > max_entries
                or self._preview_dn_bytes > max_bytes
            ) and self._preview_dn_cache:
                _, evicted = self._preview_dn_cache.popitem(last=False)
                self._preview_dn_bytes = max(0, self._preview_dn_bytes - int(evicted.nbytes))

    def _preview_dn_invalidate_photo(self, photo_id: str) -> None:
        with self._preview_dn_lock:
            stale = [k for k in self._preview_dn_cache if k[0] == photo_id]
            for k in stale:
                prev = self._preview_dn_cache.pop(k, None)
                if prev is not None:
                    self._preview_dn_bytes = max(0, self._preview_dn_bytes - int(prev.nbytes))

    def _resolve_backend_and_profile(
        self, profile: ComputeProfile
    ) -> tuple[ComputeProfile, Any | None]:
        with self._render_backend_lock:
            current_backend = self._render_backend
        backend = (
            current_backend
            if (
                profile.render_backend == "wgpu"
                or (profile.render_backend == "auto" and profile.device != "cpu")
            )
            else None
        )
        if backend is not None:
            is_avail = getattr(backend, "is_available", None)
            if callable(is_avail) and not is_avail():
                backend = None
        if backend is not None and profile.render_backend == "auto":
            return profile.model_copy(update={"render_backend": "wgpu"}), backend
        if backend is None and profile.render_backend != "cpu":
            return profile.model_copy(update={"render_backend": "cpu"}), None
        return profile, backend

    def _touch_active_photo(self, photo_id: str) -> None:
        if not photo_id:
            return
        with self._recent_photos_lock:
            changed = (
                not self._recent_photo_ids
                or next(reversed(self._recent_photo_ids)) != photo_id
            )
            self._recent_photo_ids[photo_id] = None
            self._recent_photo_ids.move_to_end(photo_id)
            while len(self._recent_photo_ids) > 2:
                self._recent_photo_ids.popitem(last=False)
            keep_ids = set(self._recent_photo_ids.keys())
        with self._render_backend_lock:
            backend = self._render_backend
        if changed and backend is not None:
            trim_fn = getattr(backend, "trim_other_photos", None)
            if callable(trim_fn):
                try:
                    trim_fn(keep_ids)
                except Exception as exc:
                    self._logger.debug("trim_other_photos failed: %s", exc)

    def _set_profile(self, profile: ComputeProfile, *, background_release: bool = False) -> None:
        with self._profile_lock:
            self._profile = profile
        self._apply_thread_cap(profile)
        release_denoiser = profile.device == "cpu"
        release_gpu = profile.render_backend == "cpu" or (
            profile.render_backend == "auto" and profile.device == "cpu"
        )
        backend_to_release: Any = None
        if release_gpu:
            with self._render_backend_lock:
                backend_to_release = self._render_backend
        else:
            with self._render_backend_lock:
                if self._render_backend is None:
                    try:
                        from bromidelab.adapters.wgpu_backend import WgpuRenderBackend

                        self._render_backend = WgpuRenderBackend()
                    except Exception as exc:
                        print(
                            f"WgpuRenderBackend init failed; falling back to CPU: {exc}",
                            file=sys.stderr,
                            flush=True,
                        )
                        self._render_backend = None

        if release_denoiser or release_gpu:
            def _do_release() -> None:
                if release_denoiser:
                    try:
                        self._denoiser.release_device()
                    except Exception as exc:
                        self._logger.debug("Denoiser release failed: %s", exc)
                if release_gpu:
                    if backend_to_release is not None:
                        try:
                            backend_to_release.release_device()
                        except Exception as exc:
                            self._logger.debug("WebGPU release failed: %s", exc)
                    _release_singleton_gpu_wavelets()

            if background_release:
                threading.Thread(
                    target=_do_release,
                    name="live-release-device",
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
            # Count only non-cancelled jobs for concurrency, plus a hard cap on unwinding threads.
            busy = sum(
                1
                for item in self._active_jobs.values()
                if item.lane == job.lane and not item.cancel.is_cancelled()
            )
            total_in_lane = sum(1 for item in self._active_jobs.values() if item.lane == job.lane)
            if busy >= limit or total_in_lane >= limit + 1:
                self._emit_result(
                    MsgType.FAILED,
                    self._make_base_result(
                        job,
                        "failed",
                        error=f"Lane {job.lane!r} busy ({busy}/{limit}, total={total_in_lane})",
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

    def _finish_result(
        self,
        job: JobSpec,
        active: _ActiveJob,
        msg_type: MsgType,
        status: str,
        t0: float,
        **kwargs: Any,
    ) -> None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._release_active_job(job.job_id, active)
        self._emit_result(
            msg_type,
            self._make_base_result(job, status, elapsed_ms=round(elapsed_ms, 2), **kwargs),
        )

    def _run_job_thread(self, job: JobSpec, active: _ActiveJob, cancel: Any) -> None:
        t0 = time.perf_counter()
        try:
            cancel.raise_if_cancelled("entry")
            if self._tombstones.is_cancelled(job.job_id):
                raise self._CancelledError(f"Cancelled tombstone for {job.job_id}")

            profile = self._get_profile()
            effective_profile, active_backend = self._resolve_backend_and_profile(profile)
            effective_job = job.model_copy(update={"compute": effective_profile})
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
                        size_bytes = self._write_checked(dest, thumb_bytes, job_id=job.job_id, cancel=cancel)
                    self._finish_result(
                        job,
                        active,
                        MsgType.DONE,
                        "done",
                        t0,
                        artifact_path=str(dest) if dest is not None else None,
                        mime="image/jpeg",
                        size_bytes=size_bytes,
                        width=width,
                        height=height,
                        progress=1.0,
                    )
                    return
                except self._CancelledError:
                    raise
                except Exception as exc:
                    # Fall through to full decode/render if embedded thumb extraction fails.
                    self._logger.debug("Fast thumb failed for %s: %s", job.photo_id, exc)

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
                # Assume ~3000px half-size long edge (24MP baseline) so crops don't drop below quality_edge.
                half_size = (
                    job.quality_edge <= 1920
                    and (
                        not job.apply_crop
                        or (
                            crop_max >= max(0.35, job.quality_edge / 3000.0)
                            and min(job.edits.crop_w, job.edits.crop_h) >= 0.20
                        )
                    )
                )
            else:
                half_size = False
            # In GPU mode, always decode RAWs at full resolution via custom GPU RCD so Fit,
            # Before, Crop, tiles, and export share one color pipeline (avoids LibRaw 0-clip purple cast).
            is_raw_file = Path(job.source_path).suffix.lower() in RAW_EXTENSIONS
            if (
                half_size
                and is_raw_file
                and effective_profile.render_backend == "wgpu"
                and job.export_mode != "cpu"
                and active_backend is not None
            ):
                half_size = False
            source_tok = job.source_fp.token()
            frame_key = (job.photo_id, source_tok, half_size)
            from bromidelab.adapters.decoder import is_high_iso_raw

            high_iso_fbdd = is_raw_file and not half_size and is_high_iso_raw(job.source_path)
            use_fast_demosaic = not high_iso_fbdd
            use_gpu_demosaic = (
                effective_profile.render_backend == "wgpu"
                and not half_size
                and job.export_mode != "cpu"
            )
            demosaic_tag = self._compute_demosaic_tag(
                job.source_path,
                half_size=half_size,
                fast_demosaic=use_fast_demosaic,
                use_gpu_demosaic=use_gpu_demosaic,
            )
            if use_gpu_demosaic and high_iso_fbdd:
                demosaic_tag = "gpu_rcd_fbdd"

            def _load_frame():
                self._apply_thread_cap(effective_profile)
                cancel.raise_if_cancelled("decode")
                decoded = None
                if not job.force_reanalyze:
                    decoded = self._base_cache.get_decoded(
                        source_tok,
                        half_size=half_size,
                        demosaic_tag=demosaic_tag,
                        source_path=job.source_path,
                    )
                if decoded is None:
                    decoded = self._decode_image(
                        job.source_path,
                        half_size=half_size,
                        cancel=cancel,
                        fast_demosaic=use_fast_demosaic,
                        use_gpu_demosaic=use_gpu_demosaic,
                        wgpu_backend=active_backend,
                    )
                    cancel.raise_if_cancelled("decode_cache_put")
                    self._base_cache.put_decoded(
                        source_tok,
                        decoded,
                        half_size=half_size,
                        demosaic_tag=(decoded.demosaic_used or demosaic_tag),
                        source_path=job.source_path,
                        cancel=cancel,
                        async_write=True,
                    )
                cancel.raise_if_cancelled("analyze")
                from bromidelab.adapters.codec import extract_stamp_fields

                _stamp_meta = extract_stamp_fields(decoded.exif_bytes, job.source_path)
                analysis = self._analyze_full_frame(
                    decoded.linear_rec2020,
                    exif_summary=decoded.exif_summary,
                    cancel=cancel,
                    orig_w=decoded.native_width,
                    orig_h=decoded.native_height,
                    wgpu_backend=active_backend,
                    as_shot_kelvin=decoded.as_shot_kelvin,
                    capture_timestamp=_stamp_meta.get("timestamp", ""),
                    location_label=_stamp_meta.get("location", ""),
                )
                return decoded, analysis

            if job.kind not in ("thumb", "warm_base", "decode_info"):
                self._touch_active_photo(job.photo_id)

            if job.force_reanalyze:
                self._frame_cache.invalidate_photo(job.photo_id)
                self._tile_cache.invalidate_photo(job.photo_id)
                self._preview_dn_invalidate_photo(job.photo_id)
                with self._render_backend_lock:
                    backend_to_inv = self._render_backend
                if backend_to_inv is not None:
                    backend_to_inv.invalidate_photo(job.photo_id)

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
                    self._finish_result(
                        job,
                        active,
                        MsgType.DONE,
                        "done",
                        t0,
                        artifact_path=None,
                        mime="application/json",
                        size_bytes=0,
                        width=native_dims[0],
                        height=native_dims[1],
                        progress=1.0,
                        telemetry=lease.analysis.telemetry,
                        full_crop_w=full_crop_w,
                        full_crop_h=full_crop_h,
                        native_dims=native_dims,
                    )
                    return

                if job.kind == "warm_base":
                    oidn_tag = lease.decoded.demosaic_used or demosaic_tag
                    with self._gate.acquire(job.lane, cancel=cancel):
                        cancel.raise_if_cancelled("pre_warm_oidn")
                        if self._tile_cache.get_full_oidn(job.photo_id, source_tok, 0) is None:
                            oidn_full = None
                            oidn_l1 = None
                            if not job.force_reanalyze:
                                oidn_full = self._base_cache.get_oidn(
                                    source_tok,
                                    level=0,
                                    demosaic_tag=oidn_tag,
                                    source_path=job.source_path,
                                )
                            l0_from_disk = oidn_full is not None
                            if l0_from_disk:
                                oidn_l1 = self._base_cache.get_oidn(
                                    source_tok,
                                    level=1,
                                    demosaic_tag=oidn_tag,
                                    source_path=job.source_path,
                                )
                            else:
                                run_oidn = getattr(self._denoiser, "run_oidn_only", None)
                                if callable(run_oidn):
                                    oidn_full = run_oidn(
                                        lease.decoded.linear_rec2020,
                                        is_proxy=False,
                                        compute=effective_profile,
                                        cancel=cancel,
                                    )
                                    cancel.raise_if_cancelled("post_warm_oidn")
                            l1_from_disk = oidn_l1 is not None

                            if oidn_full is not None:
                                h, w = oidn_full.shape[:2]
                                import cv2

                                if oidn_l1 is None and min(h, w) >= 2:
                                    tw1, th1 = max(1, w >> 1), max(1, h >> 1)
                                    if active_backend is not None:
                                        from bromidelab.adapters.gpu_downsample import (
                                            try_area_downsample_gpu,
                                        )

                                        oidn_l1 = try_area_downsample_gpu(
                                            oidn_full,
                                            tw1,
                                            th1,
                                            wgpu_backend=active_backend,
                                            cancel=cancel,
                                        )
                                    if oidn_l1 is None:
                                        oidn_l1 = cv2.resize(
                                            oidn_full,
                                            (tw1, th1),
                                            interpolation=cv2.INTER_AREA,
                                        )
                                oidn_l2 = None
                                if oidn_l1 is not None and min(h, w) >= 4:
                                    tw2, th2 = max(1, w >> 2), max(1, h >> 2)
                                    if active_backend is not None:
                                        from bromidelab.adapters.gpu_downsample import (
                                            try_area_downsample_gpu,
                                        )

                                        oidn_l2 = try_area_downsample_gpu(
                                            oidn_l1,
                                            tw2,
                                            th2,
                                            wgpu_backend=active_backend,
                                            cancel=cancel,
                                        )
                                    if oidn_l2 is None:
                                        oidn_l2 = cv2.resize(
                                            oidn_l1,
                                            (tw2, th2),
                                            interpolation=cv2.INTER_AREA,
                                        )
                                cancel.raise_if_cancelled("warm_base")
                                if oidn_l2 is not None:
                                    self._tile_cache.put_full_oidn(
                                        job.photo_id,
                                        source_tok,
                                        2,
                                        oidn_l2,
                                    )
                                if oidn_l1 is not None:
                                    self._tile_cache.put_full_oidn(
                                        job.photo_id,
                                        source_tok,
                                        1,
                                        oidn_l1,
                                    )
                                    if not l1_from_disk:
                                        self._base_cache.put_oidn(
                                            source_tok,
                                            oidn_l1,
                                            level=1,
                                            demosaic_tag=oidn_tag,
                                            source_path=job.source_path,
                                            cancel=cancel,
                                        )
                                # Insert L0 last so it stays MRU if L0 + L1 exceed the cache cap.
                                if oidn_full.nbytes <= self._hw.full_oidn_max_bytes:
                                    self._tile_cache.put_full_oidn(
                                        job.photo_id,
                                        source_tok,
                                        0,
                                        oidn_full,
                                    )
                                if not l0_from_disk:
                                    self._base_cache.put_oidn(
                                        source_tok,
                                        oidn_full,
                                        level=0,
                                        demosaic_tag=oidn_tag,
                                        source_path=job.source_path,
                                        cancel=cancel,
                                    )
                    self._finish_result(
                        job,
                        active,
                        MsgType.DONE,
                        "done",
                        t0,
                        artifact_path=None,
                        mime="application/octet-stream",
                        size_bytes=0,
                        width=int(lease.decoded.width),
                        height=int(lease.decoded.height),
                        progress=1.0,
                        telemetry=None,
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
                            render_backend=active_backend,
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
                            active_backend
                            if (active_backend is not None and job.export_mode != "cpu")
                            else None
                        )
                        export_profile = (
                            effective_profile.model_copy(
                                update={"device": "cpu", "render_backend": "cpu"}
                            )
                            if job.export_mode == "cpu"
                            else effective_profile
                        )
                        export_job = (
                            effective_job
                            if export_profile == effective_profile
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
                        dn_key: tuple[Any, ...] | None = None
                        pre_dn: Any = None
                        ed = effective_job.edits
                        if (
                            effective_job.kind in ("preview", "preview_uncropped", "switching_preview")
                            and effective_job.roi is None
                            and (ed.chroma_nr > 1e-3 or ed.luma_nr > 1e-3)
                        ):
                            dn_key = (
                                effective_job.photo_id,
                                source_tok,
                                lease.decoded.demosaic_used or demosaic_tag,
                                effective_job.kind,
                                int(effective_job.quality_edge),
                                effective_job.max_edge,
                                bool(effective_job.apply_crop),
                                round(float(ed.rotate_deg), 4),
                                int(ed.rotate_90),
                                bool(ed.flip_h),
                                round(float(ed.crop_x), 4),
                                round(float(ed.crop_y), 4),
                                round(float(ed.crop_w), 4),
                                round(float(ed.crop_h), 4),
                                round(float(ed.chroma_nr), 2),
                                round(float(ed.luma_nr), 2),
                                round(float(lease.analysis.noise_sigma), 6),
                            )
                            pre_dn = self._preview_dn_get(dn_key)

                        def _store_dn(arr: Any, _key: tuple[Any, ...] | None = dn_key) -> None:
                            if _key is not None and not cancel.is_cancelled():
                                self._preview_dn_put(_key, arr)

                        out = self._render_job(
                            effective_job,
                            decoded=lease.decoded,
                            analysis=lease.analysis,
                            cancel=cancel,
                            denoiser=self._denoiser,
                            wgpu_backend=active_backend,
                            pre_denoised=pre_dn,
                            on_denoised=_store_dn if (dn_key is not None and pre_dn is None) else None,
                        )

            cancel.raise_if_cancelled("post_render")
            size_bytes = 0
            if dest is not None:
                size_bytes = self._write_checked(dest, out.encoded_bytes, job_id=job.job_id, cancel=cancel)

            self._finish_result(
                job,
                active,
                MsgType.DONE,
                "done",
                t0,
                artifact_path=str(dest) if dest is not None else None,
                mime=out.mime,
                size_bytes=size_bytes,
                width=out.width,
                height=out.height,
                progress=1.0,
                telemetry=None if job.kind == "thumb" else out.telemetry,
                actual_roi_box=out.actual_roi_box,
                full_crop_w=out.full_crop_w,
                full_crop_h=out.full_crop_h,
                native_dims=out.native_dims,
            )
        except self._CancelledError as exc:
            self._finish_result(
                job, active, MsgType.CANCELLED, "cancelled", t0, message=str(exc) or "cancelled"
            )
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._finish_result(
                job,
                active,
                MsgType.FAILED,
                "failed",
                t0,
                error=f"{type(exc).__name__}: {exc}",
                message=str(exc),
            )
        finally:
            self._release_active_job(job.job_id, active)

    def _ready_payload(self) -> dict[str, Any]:
        prof = self._get_profile()
        eff_prof, active_backend = self._resolve_backend_and_profile(prof)
        resolved_backend = (
            "wgpu"
            if (active_backend is not None and eff_prof.render_backend == "wgpu")
            else "cpu"
        )
        gpu_caps_dict: dict[str, Any] = {
            "available": False,
            "adapter_name": "",
            "vendor": "",
            "backend": "",
            "device_type": "",
            "slot_count": 0,
        }
        with self._render_backend_lock:
            rb = self._render_backend
        if rb is not None:
            get_caps = getattr(rb, "get_gpu_capabilities", None)
            if callable(get_caps):
                try:
                    gpu_caps_dict = get_caps().to_dict()
                except Exception as exc:
                    self._logger.debug("get_gpu_capabilities failed: %s", exc)
        return {
            **super()._ready_payload(),
            "lanes": dict(self._lane_limits),
            "render_backend": resolved_backend,
            "gpu": gpu_caps_dict,
        }

    def _stop_executors(self) -> bool:
        # Brief grace period for active threads to unwind cleanly after cancellation.
        with self._jobs_lock:
            threads = [item.thread for item in self._active_jobs.values() if item.thread is not None]
        for th in threads:
            th.join(timeout=0.5)
        return any(th.is_alive() for th in threads)

    def _cleanup_resources(self, *, threads_alive: bool) -> None:
        try:
            self._base_cache.flush()
        except Exception as exc:
            self._logger.warning("LiveWorker base_cache flush failed: %s", exc)
        try:
            self._tile_cache.clear()
        except Exception as exc:
            self._logger.debug("LiveWorker tile_cache clear failed: %s", exc)
        with self._preview_dn_lock:
            self._preview_dn_cache.clear()
            self._preview_dn_bytes = 0
        if threads_alive:
            print(
                "Skipping GPU/OIDN singleton release on LiveWorker shutdown: worker thread still alive",
                file=sys.stderr,
                flush=True,
            )
            return
        try:
            self._denoiser.release_device()
        except Exception as exc:
            self._logger.debug("LiveWorker denoiser release failed: %s", exc)
        with self._render_backend_lock:
            backend_to_close = self._render_backend
        if backend_to_close is not None:
            try:
                backend_to_close.release_device()
            except Exception as exc:
                self._logger.debug("LiveWorker WebGPU release failed: %s", exc)
        _release_singleton_gpu_wavelets()


def _jpeg_dims(data: bytes) -> tuple[int, int]:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        return int(im.width), int(im.height)


def main(argv: list[str] | None = None) -> int:
    args = parse_worker_args("BromideLab LiveWorker subprocess", argv)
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
