"""Pixel-blind worker subprocess supervisor with exclusive GPU-slot allocation and crash quarantine."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import shutil
import signal
import sys
import time
from typing import Any, Literal

from bromidelab.contracts import (
    ComputeDeviceMode,
    ComputeProfile,
    JobResult,
    JobSpec,
    make_socket_path,
    make_uds_dir,
)
from bromidelab.ipc.protocol import IpcEnvelope, MsgType
from bromidelab.ipc.transport import LocalUdsServer, TransportError, make_envelope
from bromidelab.orchestrator.queues import ProjectKey, WorkerRole

logger = logging.getLogger("bromidelab.supervisor")

_WORKER_MODULES: dict[WorkerRole, str] = {
    "live": "bromidelab.workers.live_worker",
    "export": "bromidelab.workers.export_worker",
}


class GpuSlotAllocator:
    """Exclusive GPU-slot allocator ensuring live editing always wins over background export."""

    def __init__(
        self,
        *,
        preferred_device: ComputeDeviceMode = "auto",
        render_backend: Literal["auto", "cpu", "wgpu"] = "auto",
        live_max_threads: int = 0,
        export_max_threads: int | None = None,
        gpu_slots: int = 1,
    ) -> None:
        self._preferred_device: ComputeDeviceMode = preferred_device
        self._render_backend: Literal["auto", "cpu", "wgpu"] = render_backend
        self._live_max_threads = max(0, int(live_max_threads))
        default_export_threads = max(2, (os.cpu_count() or 4) // 2)
        self._export_max_threads = (
            max(1, int(export_max_threads))
            if export_max_threads is not None and export_max_threads > 0
            else default_export_threads
        )
        self._total_gpu_slots = max(1, int(gpu_slots))
        self._holders: dict[tuple[ProjectKey, WorkerRole], int | None] = {}

    def acquire(
        self,
        project_key: ProjectKey,
        role: WorkerRole,
        *,
        export_mode: Literal["gpu", "cpu"] = "gpu",
        holder_epoch: int | None = None,
    ) -> ComputeProfile:
        slot_id = (project_key, role)
        if role == "live":
            if self._preferred_device == "cpu" or self._render_backend == "cpu":
                return ComputeProfile(
                    device="cpu" if self._preferred_device == "cpu" else self._preferred_device,
                    max_threads=self._live_max_threads,
                    render_backend="cpu",
                )
            # LiveWorker always owns the primary GPU slot; if saturated by another project on single-GPU,
            # prefer live cleanly when slot is free.
            if slot_id in self._holders or len(self._holders) < self._total_gpu_slots:
                self._holders[slot_id] = holder_epoch
                return ComputeProfile(
                    device=self._preferred_device,
                    max_threads=self._live_max_threads,
                    render_backend=self._render_backend,
                )
            return ComputeProfile(
                device="cpu",
                max_threads=self._live_max_threads or self._export_max_threads,
                render_backend="cpu",
            )

        # ExportWorker: honor explicit CPU mode or CPU-only global config with half-core budget.
        if (
            export_mode == "cpu"
            or self._preferred_device == "cpu"
            or self._render_backend == "cpu"
        ):
            return ComputeProfile(
                device="cpu",
                max_threads=self._export_max_threads,
                render_backend="cpu",
            )
        # Default GPU export: allow GPU OIDN + wgpu + full CPU cores.
        # On unified-memory macOS / single-GPU hosts, wgpu + OIDN GPU execute safely serialized
        # inside driver queues when exporting while idle; do not starve LiveWorker's slot record.
        return ComputeProfile(
            device=self._preferred_device,
            max_threads=0,
            render_backend="wgpu",
        )

    def release(
        self,
        project_key: ProjectKey,
        role: WorkerRole,
        *,
        holder_epoch: int | None = None,
    ) -> None:
        slot_id = (project_key, role)
        if slot_id not in self._holders:
            return
        if holder_epoch is not None:
            current_holder = self._holders.get(slot_id)
            if current_holder is not None and current_holder != holder_epoch:
                return
        self._holders.pop(slot_id, None)


@dataclass(slots=True)
class CrashDecision:
    """Outcome of classifying jobs in flight when a worker exited unexpectedly."""

    rerun_solo: list[JobSpec] = field(default_factory=list)
    quarantined: list[JobSpec] = field(default_factory=list)


class CrashTracker:
    """Tracks per-photo suspect crash counts; re-runs solo and quarantines after 2 solo crashes."""

    def __init__(self, *, max_solo_crashes: int = 2) -> None:
        self.max_solo_crashes = max(1, int(max_solo_crashes))
        self._suspects: set[tuple[ProjectKey, str]] = set()
        self._solo_crashes: dict[tuple[ProjectKey, str], int] = {}

    def record_success(self, project_key: ProjectKey, photo_id: str) -> None:
        pkey = (project_key, photo_id)
        self._suspects.discard(pkey)
        self._solo_crashes.pop(pkey, None)

    def classify_exit(self, project_key: ProjectKey, in_flight: list[JobSpec]) -> CrashDecision:
        decision = CrashDecision()
        candidates = [spec for spec in in_flight if spec.kind != "warm_base"]
        if not candidates:
            return decision
        unique_pids = {spec.photo_id for spec in candidates}
        if len(unique_pids) == 1:
            pid = next(iter(unique_pids))
            pkey = (project_key, pid)
            count = self._solo_crashes.get(pkey, 0) + 1
            self._solo_crashes[pkey] = count
            if count >= self.max_solo_crashes:
                self._suspects.discard(pkey)
                decision.quarantined.extend(candidates)
            else:
                self._suspects.add(pkey)
                decision.rerun_solo.extend(candidates)
            return decision

        # Multiple photos in flight: mark suspects to re-run solo without punishing bystanders immediately.
        for spec in candidates:
            pkey = (project_key, spec.photo_id)
            self._suspects.add(pkey)
            decision.rerun_solo.append(spec)
        return decision

    def clear_photo(self, project_key: ProjectKey, photo_id: str) -> None:
        pkey = (project_key, photo_id)
        self._suspects.discard(pkey)
        self._solo_crashes.pop(pkey, None)


@dataclass(slots=True)
class WorkerHandle:
    project_key: ProjectKey
    role: WorkerRole
    worker_epoch: int
    session_epoch: int
    socket_path: str
    compute: ComputeProfile
    server: LocalUdsServer
    process: asyncio.subprocess.Process
    project_gen: int = 0
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    exited: asyncio.Event = field(default_factory=asyncio.Event)
    shutdown_ack: asyncio.Event = field(default_factory=asyncio.Event)
    last_heartbeat: float = field(default_factory=time.monotonic)
    last_activity: float = field(default_factory=time.monotonic)
    stopping: bool = False
    handled_exit: bool = False
    stderr_task: asyncio.Task[None] | None = None
    exit_task: asyncio.Task[None] | None = None
    spawned_at: float = field(default_factory=time.monotonic)
    active_device: str = ""
    active_render_backend: str = ""
    gpu_info: dict[str, Any] | None = None


ResultCallback = Callable[[ProjectKey, WorkerRole, JobResult], Awaitable[None]]
CrashCallback = Callable[[ProjectKey, WorkerRole, int, int, int | None, CrashDecision], Awaitable[None]]
InFlightProvider = Callable[[ProjectKey, WorkerRole], list[JobSpec]]
InFlightPeek = Callable[[ProjectKey, WorkerRole], bool]
WorkerFailedCallback = Callable[[ProjectKey, WorkerRole, str], Awaitable[None]]


class WorkerSupervisor:
    """Sole owner of spawning, heartbeating, idle-shutdown, and crash recovery for workers."""

    def __init__(
        self,
        *,
        on_result: ResultCallback,
        on_worker_recovered: CrashCallback,
        clear_in_flight: InFlightProvider,
        in_flight_peek: InFlightPeek | None = None,
        on_worker_failed: WorkerFailedCallback | None = None,
        preferred_device: ComputeDeviceMode = "auto",
        render_backend: Literal["auto", "cpu", "wgpu"] = "auto",
        live_max_threads: int = 0,
        export_max_threads: int | None = None,
        startup_timeout_s: float = 20.0,
        heartbeat_timeout_s: float = 45.0,
        live_idle_shutdown_s: float = 300.0,
        export_idle_shutdown_s: float = 120.0,
        shutdown_grace_s: float = 3.0,
        term_grace_s: float = 3.0,
        uds_tag: str = "orch",
    ) -> None:
        self._on_result = on_result
        self._on_worker_recovered = on_worker_recovered
        self._clear_in_flight = clear_in_flight
        self._in_flight_peek = in_flight_peek
        self._on_worker_failed = on_worker_failed
        self.gpu_allocator = GpuSlotAllocator(
            preferred_device=preferred_device,
            render_backend=render_backend,
            live_max_threads=live_max_threads,
            export_max_threads=export_max_threads,
        )
        self.crash_tracker = CrashTracker(max_solo_crashes=2)

        self._startup_timeout_s = startup_timeout_s
        self._heartbeat_timeout_s = heartbeat_timeout_s
        self._live_idle_shutdown_s = live_idle_shutdown_s
        self._export_idle_shutdown_s = export_idle_shutdown_s
        self._shutdown_grace_s = shutdown_grace_s
        self._term_grace_s = term_grace_s

        # Do NOT call Path.resolve() so macOS /tmp stays short (<=103B AF_UNIX limit).
        self.uds_dir: Path = make_uds_dir(tag=uds_tag)
        self._epoch_seq = 0
        self._workers: dict[tuple[ProjectKey, WorkerRole], WorkerHandle] = {}
        self._epochs: dict[tuple[ProjectKey, WorkerRole], int] = {}
        self._project_generations: dict[ProjectKey, int] = {}
        self._spawn_locks: dict[tuple[ProjectKey, WorkerRole], asyncio.Lock] = {}
        self._startup_failures: dict[tuple[ProjectKey, WorkerRole], list[float]] = {}
        self._last_gpu_info: dict[str, Any] | None = None
        self._monitor_task: asyncio.Task[None] | None = None
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._closing = False

    def _next_epoch(self, key: ProjectKey, role: WorkerRole) -> int:
        self._epoch_seq += 1
        ep = self._epoch_seq
        self._epochs[(key, role)] = ep
        return ep

    def current_epoch(self, key: ProjectKey, role: WorkerRole) -> int:
        return self._epochs.get((key, role), 0)

    def has_worker(self, key: ProjectKey, role: WorkerRole) -> bool:
        handle = self._workers.get((key, role))
        return handle is not None and not handle.stopping and handle.process.returncode is None

    def start_monitor(self) -> None:
        if self._monitor_task is None or self._monitor_task.done():
            self._closing = False
            self._monitor_task = asyncio.create_task(self._monitor_loop(), name="worker-supervisor-monitor")

    async def ensure_worker(
        self,
        key: ProjectKey,
        role: WorkerRole,
        *,
        session_epoch: int,
    ) -> WorkerHandle:
        slot = (key, role)
        lock = self._spawn_locks.setdefault(slot, asyncio.Lock())
        async with lock:
            existing = self._workers.get(slot)
            if existing is not None and not existing.stopping and existing.process.returncode is None:
                if existing.ready.is_set():
                    existing.last_activity = time.monotonic()
                    return existing
                await asyncio.wait_for(existing.ready.wait(), timeout=self._startup_timeout_s)
                return existing

            if self._closing:
                raise RuntimeError("Supervisor is shutting down")

            self.start_monitor()
            return await self._spawn_locked(key, role, session_epoch=session_epoch)

    async def _spawn_locked(
        self,
        key: ProjectKey,
        role: WorkerRole,
        *,
        session_epoch: int,
    ) -> WorkerHandle:
        _, project_id = key
        worker_epoch = self._next_epoch(key, role)
        project_gen = self._project_generations.get(key, 0)
        compute = self.gpu_allocator.acquire(key, role, holder_epoch=worker_epoch)
        sock_path = make_socket_path(self.uds_dir, role, worker_epoch)
        module = _WORKER_MODULES[role]

        handle_ref: list[WorkerHandle] = []

        async def _on_msg(env: IpcEnvelope, _conn) -> None:
            if not handle_ref:
                return
            await self._handle_message(handle_ref[0], env)

        async def _on_disc() -> None:
            if not handle_ref:
                return
            await self._handle_unexpected_exit(handle_ref[0], reason="disconnect")

        server = LocalUdsServer(sock_path, on_message=_on_msg, on_disconnect=_on_disc)
        await server.start()

        cmd = [
            sys.executable,
            "-m",
            module,
            "--socket",
            sock_path,
            "--worker-epoch",
            str(worker_epoch),
            "--session-epoch",
            str(session_epoch),
            "--project-id",
            project_id,
            "--device",
            compute.device,
            "--max-threads",
            str(compute.max_threads),
        ]
        if role in ("live", "export"):
            cmd.extend(["--render-backend", compute.render_backend])
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
        except Exception:
            await server.close()
            self.gpu_allocator.release(key, role, holder_epoch=worker_epoch)
            raise

        if self._closing or self._project_generations.get(key, 0) != project_gen:
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=self._term_grace_s)
            except (ProcessLookupError, asyncio.TimeoutError):
                try:
                    proc.kill()
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except (ProcessLookupError, asyncio.TimeoutError):
                    pass
            await server.close()
            self.gpu_allocator.release(key, role, holder_epoch=worker_epoch)
            raise RuntimeError("Supervisor closed or project shut down during spawn")

        handle = WorkerHandle(
            project_key=key,
            role=role,
            worker_epoch=worker_epoch,
            session_epoch=session_epoch,
            socket_path=sock_path,
            compute=compute,
            server=server,
            process=proc,
            project_gen=project_gen,
        )
        handle_ref.append(handle)
        self._workers[(key, role)] = handle
        handle.stderr_task = asyncio.create_task(
            self._drain_stderr(handle), name=f"stderr-{role}-{worker_epoch}"
        )
        handle.exit_task = asyncio.create_task(
            self._watch_process(handle), name=f"watch-{role}-{worker_epoch}"
        )

        logger.info(
            "Spawned %s worker epoch=%d project=%s device=%s threads=%d sock=%s",
            role,
            worker_epoch,
            project_id,
            compute.device,
            compute.max_threads,
            sock_path,
        )
        deadline = time.monotonic() + self._startup_timeout_s

        async def _wait_startup() -> None:
            rem = max(0.0, deadline - time.monotonic())
            await server.wait_connected(timeout=rem)
            rem = max(0.0, deadline - time.monotonic())
            await asyncio.wait_for(handle.ready.wait(), timeout=rem)

        startup_task = asyncio.create_task(_wait_startup())
        exited_task = asyncio.create_task(handle.exited.wait())
        try:
            done, pending = await asyncio.wait(
                {startup_task, exited_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if exited_task in done and not handle.ready.is_set():
                raise RuntimeError(
                    f"{role} worker epoch={worker_epoch} exited before READY (rc={proc.returncode})"
                )
            if startup_task in done:
                startup_task.result()
        except BaseException as exc:
            for task in (startup_task, exited_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(startup_task, exited_task, return_exceptions=True)
            if isinstance(exc, Exception):
                logger.warning("%s worker epoch=%d failed startup: %s", role, worker_epoch, exc)
            await self._stop_handle(handle)
            if isinstance(exc, Exception):
                failures = self._record_startup_failure((key, role))
                if failures >= 3 and self._on_worker_failed is not None:
                    await self._on_worker_failed(
                        key,
                        role,
                        f"{role} worker failed to start {failures} times (rc={proc.returncode})",
                    )
            raise
        self._startup_failures.pop((key, role), None)
        return handle

    async def _drain_stderr(self, handle: WorkerHandle) -> None:
        stream = handle.process.stderr
        if stream is None:
            return
        wlog = logging.getLogger(f"bromidelab.worker.{handle.role}")
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    wlog.warning("[ep=%d %s] %s", handle.worker_epoch, handle.project_key[1], text[:500])
        except Exception:
            pass

    async def _watch_process(self, handle: WorkerHandle) -> None:
        try:
            await handle.process.wait()
        except asyncio.CancelledError:
            return
        handle.exited.set()
        if not handle.stopping and not handle.handled_exit:
            await self._handle_unexpected_exit(handle, reason="process_exit")

    async def _handle_message(self, handle: WorkerHandle, env: IpcEnvelope) -> None:
        now = time.monotonic()
        handle.last_heartbeat = now
        if env.type == MsgType.READY:
            handle.last_activity = now
            handle.active_device = str(env.payload.get("device") or "")
            handle.active_render_backend = str(env.payload.get("render_backend") or "")
            gpu = env.payload.get("gpu")
            handle.gpu_info = dict(gpu) if isinstance(gpu, dict) else None
            if handle.gpu_info is not None:
                self._last_gpu_info = dict(handle.gpu_info)
            handle.ready.set()
            return
        if env.type == MsgType.HEARTBEAT:
            if (
                env.payload.get("busy")
                or env.payload.get("active_jobs", 0) > 0
                or self._clear_in_flight_peek(handle)
            ):
                handle.last_activity = now
            return
        if env.type == MsgType.SHUTDOWN_ACK:
            handle.shutdown_ack.set()
            return
        if env.type in (MsgType.PROGRESS, MsgType.DONE, MsgType.CANCELLED, MsgType.FAILED):
            handle.last_activity = now
            try:
                result = JobResult.model_validate(env.payload)
            except Exception as exc:
                logger.warning("Ignoring malformed worker result (%s): %s", env.type, exc)
                return
            if result.status == "done":
                self.crash_tracker.record_success(handle.project_key, result.photo_id)
            await self._on_result(handle.project_key, handle.role, result)

    def _record_startup_failure(self, slot: tuple[ProjectKey, WorkerRole]) -> int:
        now = time.monotonic()
        recent = [t for t in self._startup_failures.get(slot, []) if now - t < 15.0]
        recent.append(now)
        self._startup_failures[slot] = recent
        return len(recent)

    async def _handle_unexpected_exit(self, handle: WorkerHandle, *, reason: str) -> None:
        if handle.stopping or handle.handled_exit:
            return
        handle.handled_exit = True
        handle.exited.set()
        slot = (handle.project_key, handle.role)
        if self._workers.get(slot) is handle:
            self._workers.pop(slot, None)

        # Ensure zombie/hung worker is terminated cleanly before releasing slot.
        if handle.process.returncode is None:
            try:
                handle.process.terminate()
                await asyncio.wait_for(handle.process.wait(), timeout=self._term_grace_s)
            except (ProcessLookupError, asyncio.TimeoutError):
                try:
                    handle.process.kill()
                    await asyncio.wait_for(handle.process.wait(), timeout=2.0)
                except (ProcessLookupError, asyncio.TimeoutError):
                    pass
        await handle.server.close()
        self.gpu_allocator.release(
            handle.project_key, handle.role, holder_epoch=handle.worker_epoch
        )

        exit_code = handle.process.returncode
        in_flight = self._clear_in_flight(handle.project_key, handle.role)
        if exit_code in (-signal.SIGTERM, 128 + signal.SIGTERM):
            logger.info(
                "Skipping respawn for %s worker exit on SIGTERM (ep=%d project=%s reason=%s rc=%s)",
                handle.role,
                handle.worker_epoch,
                handle.project_key[1],
                reason,
                exit_code,
            )
            return
        decision = self.crash_tracker.classify_exit(handle.project_key, in_flight)
        logger.warning(
            "Unexpected %s worker exit (ep=%d project=%s reason=%s rc=%s in_flight=%d)",
            handle.role,
            handle.worker_epoch,
            handle.project_key[1],
            reason,
            exit_code,
            len(in_flight),
        )

        # Pre-READY exits must NOT recursively call ensure_worker() while _spawn_locks is held;
        # _spawn_locked wakes on handle.exited, records the failure, and reports fatal errors.
        if (
            not handle.ready.is_set()
            or self._closing
            or self._project_generations.get(handle.project_key, 0) != handle.project_gen
        ):
            return

        new_epoch = 0
        try:
            new_handle = await self.ensure_worker(
                handle.project_key,
                handle.role,
                session_epoch=handle.session_epoch,
            )
            new_epoch = new_handle.worker_epoch
        except Exception as exc:
            logger.error("Failed to respawn %s worker: %s", handle.role, exc)
            if self._on_worker_failed is not None:
                await self._on_worker_failed(handle.project_key, handle.role, str(exc))
            return

        await self._on_worker_recovered(
            handle.project_key,
            handle.role,
            handle.worker_epoch,
            new_epoch,
            exit_code,
            decision,
        )

    async def send_job(self, key: ProjectKey, role: WorkerRole, spec: JobSpec) -> bool:
        handle = await self.ensure_worker(key, role, session_epoch=spec.session_epoch)
        if handle.stopping or handle.process.returncode is not None:
            return False
        handle.last_activity = time.monotonic()
        env = make_envelope(
            MsgType.JOB,
            spec.model_dump(mode="json"),
            worker_epoch=handle.worker_epoch,
            session_epoch=spec.session_epoch,
        )
        try:
            await handle.server.send(env)
            return True
        except TransportError:
            await self._handle_unexpected_exit(handle, reason="send_failed")
            return False

    async def kill_job(
        self,
        key: ProjectKey,
        role: WorkerRole,
        job_id: str,
        *,
        worker_epoch: int | None = None,
    ) -> None:
        handle = self._workers.get((key, role))
        if handle is None or handle.stopping or handle.process.returncode is not None:
            return
        if worker_epoch is not None and handle.worker_epoch != worker_epoch:
            return
        try:
            await handle.server.send(
                make_envelope(
                    MsgType.KILL_JOB,
                    {"job_id": job_id},
                    worker_epoch=handle.worker_epoch,
                    session_epoch=handle.session_epoch,
                )
            )
        except TransportError:
            pass

    async def _stop_handle(self, handle: WorkerHandle) -> None:
        if handle.stopping:
            return
        handle.stopping = True
        handle.handled_exit = True
        slot = (handle.project_key, handle.role)
        if self._workers.get(slot) is handle:
            self._workers.pop(slot, None)

        # 1. SHUTDOWN handshake -> bounded wait
        if handle.process.returncode is None and handle.server.connection is not None:
            try:
                await handle.server.send(
                    make_envelope(
                        MsgType.SHUTDOWN,
                        {"reason": "supervisor_stop"},
                        worker_epoch=handle.worker_epoch,
                        session_epoch=handle.session_epoch,
                    )
                )
                await asyncio.wait_for(handle.shutdown_ack.wait(), timeout=self._shutdown_grace_s)
            except (TransportError, asyncio.TimeoutError, OSError):
                pass

        # 2. Wait for graceful exit, then SIGTERM, then SIGKILL escalation
        if handle.process.returncode is None:
            try:
                await asyncio.wait_for(handle.process.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                try:
                    handle.process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(handle.process.wait(), timeout=self._term_grace_s)
                except asyncio.TimeoutError:
                    try:
                        handle.process.kill()
                    except ProcessLookupError:
                        pass
                    try:
                        await asyncio.wait_for(handle.process.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        pass

        pending_tasks: list[asyncio.Task[None]] = []
        if handle.exit_task is not None and not handle.exit_task.done():
            handle.exit_task.cancel()
            pending_tasks.append(handle.exit_task)
        if handle.stderr_task is not None and not handle.stderr_task.done():
            handle.stderr_task.cancel()
            pending_tasks.append(handle.stderr_task)
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        await handle.server.close()
        self.gpu_allocator.release(
            handle.project_key, handle.role, holder_epoch=handle.worker_epoch
        )

    async def shutdown_project(self, key: ProjectKey) -> list[JobSpec]:
        self._project_generations[key] = self._project_generations.get(key, 0) + 1
        targets = [h for (pk, _), h in list(self._workers.items()) if pk == key]
        if targets:
            await asyncio.gather(*(self._stop_handle(h) for h in targets), return_exceptions=True)
        cleared: list[JobSpec] = []
        for role in ("live", "export"):
            cleared.extend(self._clear_in_flight(key, role))
        return cleared

    async def shutdown_all(self) -> None:
        self._closing = True
        if self._monitor_task is not None and not self._monitor_task.done():
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        if self._bg_tasks:
            bg = list(self._bg_tasks)
            for t in bg:
                t.cancel()
            await asyncio.gather(*bg, return_exceptions=True)
            self._bg_tasks.clear()
        targets = list(self._workers.values())
        if targets:
            await asyncio.gather(*(self._stop_handle(h) for h in targets), return_exceptions=True)
        shutil.rmtree(self.uds_dir, ignore_errors=True)

    async def _monitor_loop(self) -> None:
        try:
            while not self._closing:
                await asyncio.sleep(2.0)
                now = time.monotonic()
                for handle in list(self._workers.values()):
                    if handle.stopping or handle.handled_exit:
                        continue
                    if not handle.ready.is_set():
                        continue
                    if now - handle.last_heartbeat > self._heartbeat_timeout_s:
                        logger.warning(
                            "%s worker ep=%d heartbeat timeout (%.1fs); restarting",
                            handle.role,
                            handle.worker_epoch,
                            now - handle.last_heartbeat,
                        )
                        task = asyncio.create_task(
                            self._handle_unexpected_exit(handle, reason="heartbeat_timeout"),
                            name=f"heartbeat-exit-{handle.role}-{handle.worker_epoch}",
                        )
                        self._bg_tasks.add(task)
                        task.add_done_callback(self._bg_tasks.discard)
                        continue
                    idle_limit = (
                        self._export_idle_shutdown_s
                        if handle.role == "export"
                        else self._live_idle_shutdown_s
                    )
                    if (
                        idle_limit > 0
                        and not self._clear_in_flight_peek(handle)
                        and now - handle.last_activity > idle_limit
                    ):
                        logger.info(
                            "Idle-stopping %s worker ep=%d after %.0fs",
                            handle.role,
                            handle.worker_epoch,
                            now - handle.last_activity,
                        )
                        await self._stop_handle(handle)
        except asyncio.CancelledError:
            return

    def _clear_in_flight_peek(self, handle: WorkerHandle) -> bool:
        if self._in_flight_peek is not None:
            return bool(self._in_flight_peek(handle.project_key, handle.role))
        return False

    def runtime_backend_info(self, project_key: ProjectKey | None = None) -> dict[str, Any]:
        handle: WorkerHandle | None = None
        if project_key is not None:
            cand = self._workers.get((project_key, "live"))
            if cand is not None and not cand.stopping and cand.process.returncode is None:
                handle = cand
        else:
            for (_pk, role), cand in self._workers.items():
                if role != "live" or cand.stopping or cand.process.returncode is not None:
                    continue
                if cand.ready.is_set():
                    handle = cand
                    break
        worker_ready = bool(handle is not None and handle.ready.is_set())
        active_device = handle.active_device if handle is not None and worker_ready else ""
        active_render_backend = (
            handle.active_render_backend if handle is not None and worker_ready else ""
        )
        gpu: dict[str, Any] | None = None
        if handle is not None and handle.gpu_info is not None:
            gpu = dict(handle.gpu_info)
        elif self._last_gpu_info is not None:
            gpu = dict(self._last_gpu_info)
        return {
            "preferred_device": self.gpu_allocator._preferred_device,
            "configured_render_backend": self.gpu_allocator._render_backend,
            "active_device": active_device,
            "active_render_backend": active_render_backend,
            "worker_ready": worker_ready,
            "gpu": gpu,
        }

    def status(self, key: ProjectKey) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for role in ("live", "export"):
            h = self._workers.get((key, role))
            out[role] = {
                "alive": bool(h is not None and not h.stopping and h.process.returncode is None),
                "ready": bool(h is not None and h.ready.is_set()),
                "worker_epoch": h.worker_epoch if h is not None else self.current_epoch(key, role),
                "device": h.compute.device if h is not None else None,
                "render_backend": h.compute.render_backend if h is not None else None,
                "max_threads": h.compute.max_threads if h is not None else None,
            }
        return out
