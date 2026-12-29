"""Shared IPC loop, cancellation tombstones, RSS probe, and CLI helpers for worker subprocesses."""

from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
from collections.abc import Callable
import logging
import os
from pathlib import Path
try:
    import psutil  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional dependency
    psutil = None  # type: ignore[assignment]
try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]
import threading
from typing import Any

from bromidelab.contracts import ComputeProfile, JobResult, JobSpec
from bromidelab.fs_utils import atomic_write_bytes
from bromidelab.hardware import get_hardware_profile
from bromidelab.ipc.protocol import IpcEnvelope, MsgType
from bromidelab.ipc.transport import TransportError, UdsConnection, connect_uds, make_envelope

TOMBSTONE_MAX = 512
HEARTBEAT_INTERVAL_S = 2.0


class CancelTombstones:
    """Thread-safe bounded LRU tracking cancelled job_ids (handles pre-registration KILL_JOB)."""

    def __init__(self, max_size: int = TOMBSTONE_MAX) -> None:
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


def rss_mb() -> float:
    """Return current process RSS in MiB (or peak RSS fallback when psutil is unavailable)."""
    if psutil is not None:
        try:
            rss = psutil.Process().memory_info().rss
            return round(float(rss) / (1024.0 * 1024.0), 1)
        except Exception:
            pass
    if resource is None:
        return 0.0
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports kilobytes.
    divisor = (1024.0 * 1024.0) if get_hardware_profile().os_name == "macos" else 1024.0
    return round(float(raw) / divisor, 1)


def seed_thread_env(profile: ComputeProfile) -> None:
    """Seed BLAS/OpenMP thread-cap env vars before importing cv2/numpy/pyoidn."""
    if profile.max_threads > 0:
        val = str(int(profile.max_threads))
        os.environ["OMP_NUM_THREADS"] = val
        os.environ["VECLIB_MAXIMUM_THREADS"] = val
        os.environ["OPENBLAS_NUM_THREADS"] = val


def parse_worker_args(description: str, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse shared worker subprocess CLI arguments."""
    parser = argparse.ArgumentParser(description=description)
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


class BaseWorkerApp:
    """Shared async IPC lifecycle, heartbeat, cancellation, and atomic artifact writes."""

    def __init__(
        self,
        *,
        role_name: str,
        socket_path: str,
        worker_epoch: int,
        session_epoch: int,
        project_id: str,
        profile: ComputeProfile,
    ) -> None:
        self._role_name = role_name
        self._logger = logging.getLogger(f"bromidelab.worker.{role_name}")
        self.socket_path = socket_path
        self.worker_epoch = int(worker_epoch)
        self.session_epoch = int(session_epoch)
        self.project_id = project_id

        self._profile_lock = threading.Lock()
        self._profile = profile
        self._tombstones = CancelTombstones(TOMBSTONE_MAX)
        self._jobs_lock = threading.Lock()
        self._active_jobs: dict[str, Any] = {}
        self._shutting_down = False
        self._CancelledError: type[BaseException] = RuntimeError

        self._loop: asyncio.AbstractEventLoop | None = None
        self._send_queue: asyncio.Queue[IpcEnvelope | None] | None = None
        self._shutdown_event: asyncio.Event | None = None

    def _get_profile(self) -> ComputeProfile:
        with self._profile_lock:
            return self._profile

    def _write_checked(self, dest: Path, data: bytes, *, job_id: str, cancel: Any) -> int:
        """Write non-empty artifact bytes, checking cancellation right before os.replace()."""
        def _check_not_cancelled() -> bool:
            if cancel.is_cancelled() or self._tombstones.is_cancelled(job_id):
                raise self._CancelledError(f"Cancelled before rename for job {job_id}")
            return True

        return atomic_write_bytes(
            dest,
            data,
            before_replace=_check_not_cancelled,
            verify_nonempty=True,
            hidden_tmp=False,
        )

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
        raise NotImplementedError

    def _set_profile(self, profile: ComputeProfile, *, background_release: bool = False) -> None:
        raise NotImplementedError

    def _ready_payload(self) -> dict[str, Any]:
        prof = self._get_profile()
        return {
            "pid": os.getpid(),
            "project_id": self.project_id,
            "device": prof.device,
            "max_threads": prof.max_threads,
        }

    def _stop_executors(self) -> bool:
        """Stop background threads/pools; return True if any worker thread is still alive."""
        return False

    def _cleanup_resources(self, *, threads_alive: bool) -> None:
        """Flush caches and release devices on shutdown."""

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
                await asyncio.wait_for(shutdown_event.wait(), timeout=HEARTBEAT_INTERVAL_S)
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
                        "busy": active_count > 0,
                        "active_jobs": active_count,
                        "device": prof.device,
                        "max_threads": prof.max_threads,
                        "rss_mb": rss_mb(),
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
                        self._logger.warning("Invalid JOB payload: %s", exc)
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
                        self._logger.warning("Invalid SET_COMPUTE_PROFILE payload: %s", exc)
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
        prefix = self._role_name
        sender_task = asyncio.create_task(self._sender_loop(conn, self._send_queue), name=f"{prefix}-sender")
        hb_task = asyncio.create_task(self._heartbeat_loop(self._shutdown_event), name=f"{prefix}-hb")
        wd_task = asyncio.create_task(self._parent_watchdog(self._shutdown_event), name=f"{prefix}-ppid")

        await conn.send(
            make_envelope(
                MsgType.READY,
                self._ready_payload(),
                worker_epoch=self.worker_epoch,
                session_epoch=self.session_epoch,
            )
        )

        recv_task = asyncio.create_task(self._recv_loop(conn, self._shutdown_event), name=f"{prefix}-recv")
        await self._shutdown_event.wait()

        threads_alive = self._stop_executors()
        for task in (recv_task, hb_task, wd_task):
            task.cancel()
        await asyncio.gather(recv_task, hb_task, wd_task, return_exceptions=True)

        self._send_queue.put_nowait(None)
        try:
            await asyncio.wait_for(sender_task, timeout=1.0)
        except asyncio.TimeoutError:
            sender_task.cancel()
            await asyncio.gather(sender_task, return_exceptions=True)

        self._cleanup_resources(threads_alive=threads_alive)
        await conn.close()
        return 0
