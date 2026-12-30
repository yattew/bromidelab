"""Single pixel-blind Orchestrator brain: SessionGuard, SSE bus, Edit-State Fence, and Job Collector."""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass, field
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Literal
from uuid import uuid4

from bromidelab.caches.export_store import ExportOutputStore
from bromidelab.caches.preview_cache import PreviewCache
from bromidelab.caches.state_store import ProjectStateStore
from bromidelab.hardware import get_hardware_profile
from bromidelab.version import APP_VERSION
from bromidelab import models
from bromidelab.models import get_preset_version, get_stocks_content_hash
from bromidelab.contracts import (
    HSL_BANDS,
    PREVIEW_QUALITY_EDGES,
    STAGE_PIPELINE_VERSION,
    ComputeDeviceMode,
    EditMutation,
    EditParams,
    ExportMetadataOptions,
    ExportStartRequest,
    JobKind,
    JobResult,
    JobSpec,
    LaneName,
    PhotoState,
    RoiSpec,
    SceneTelemetry,
    SseEvent,
    TileSpec,
    _DEFAULT_CANONICAL_EDITS,
    _DEFAULT_EDIT_PARAMS,
    build_cache_key,
    canonicalize_edits,
    crop_pixel_dims,
    neutral_edits_preserving_geometry,
    oriented_dimensions,
    recommend_nr_for_sigma,
)
from bromidelab.orchestrator.metadata_index import MetadataIndexStore, assign_bursts
from bromidelab.orchestrator.projects import OpenedProject, PhotoEntry, ProjectRegistry
from bromidelab.orchestrator.queues import (
    LaneQueueManager,
    ProjectKey,
    QueueBackpressureError,
    WorkerRole,
    role_for_lane,
)
from bromidelab.orchestrator.settings import SettingsStore
from bromidelab.orchestrator.supervisor import CrashDecision, WorkerSupervisor

logger = logging.getLogger("bromidelab.orchestrator")

DEFAULT_USER_ID = "local"
SSE_RING_SIZE = 256
_MAX_REVOKED_TOKENS = 512
_ORPHAN_GC_INTERVAL_S = 600.0
_EXPORT_FENCE_TIMEOUT_S = 2.5
_MAX_TILE_BOXES = 4096
_MAX_COMPLETED_EXPORTS = 64
_MAX_SSE_CHANNELS = 64

_THUMB_QUALITY_EDGE = 768
_THUMB_FMT_QUALITY = 86

_MIME_BY_FMT: dict[str, str] = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "tiff": "image/tiff",
}

_MEDIA_KIND_TO_JOB: dict[str, JobKind] = {
    "thumb": "thumb",
    "switching": "switching_preview",
    "edited": "preview",
    "edited_uncropped": "preview_uncropped",
    "preview_uncropped": "preview_uncropped",
    "original": "original_preview",
    "original_uncropped": "original_preview",
}

_ABS_PATH_RE = re.compile(r"/(?:Users|Volumes|private|tmp|var|home|opt|etc)/[^\s:'\",)]+")


def _sanitize_error_message(message: str) -> str:
    """Strip host home and absolute filesystem paths from error strings returned to the UI."""
    text = str(message or "").strip()
    if not text:
        return "Operation failed"
    home = str(Path.home())
    if home and home != "/":
        text = text.replace(home, "~")
    text = _ABS_PATH_RE.sub(lambda m: Path(m.group(0)).name or "<path>", text)
    return text[:400]


def _mask_exported_state(state: PhotoState) -> dict[str, Any]:
    """Return PhotoState dict with exported_file and exports[*].path narrowed to basenames for FE safety."""
    data = state.model_dump()
    if data.get("exported_file"):
        data["exported_file"] = Path(str(data["exported_file"])).name
    if isinstance(data.get("exports"), list):
        masked_exports = []
        for rec in data["exports"]:
            if isinstance(rec, dict):
                p = rec.get("path")
                path_obj = Path(str(p)) if p else None
                dir_name = path_obj.parent.name if (path_obj and str(path_obj.parent) not in ("", ".")) else ""
                masked_exports.append(
                    {
                        **rec,
                        "path": path_obj.name if path_obj else "",
                        "dir": dir_name,
                    }
                )
        data["exports"] = masked_exports
    return data


class SessionConflictError(RuntimeError):
    """Raised when a caller violates the single active edit session invariant."""

    def __init__(self, message: str, *, code: str = "session_conflict") -> None:
        super().__init__(message)
        self.code = code


class NotFoundError(LookupError):
    """Raised when a requested project, photo, export, or artifact does not exist."""


class EditFenceTimeoutError(SessionConflictError):
    """Raised when export Edit-State Fence times out awaiting client_seq."""

    def __init__(self, min_client_seq: int, applied_client_seq: int) -> None:
        super().__init__(
            f"Edit-state fence timed out waiting for client_seq={min_client_seq} "
            f"(applied={applied_client_seq})",
            code="edit_fence_timeout",
        )


def _configure_file_logger(cache_root: Path) -> None:
    log_path = cache_root / "bromidelab.log"
    root_logger = logging.getLogger("bromidelab")
    for handler in root_logger.handlers:
        if isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == log_path:
            return
    root_logger.setLevel(logging.INFO)
    fh = RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root_logger.addHandler(fh)


@dataclass(slots=True)
class _SessionSlot:
    active_token: str | None = None
    session_epoch: int = 1
    applied_client_seq: int = 0
    in_flight_seqs: dict[int, int] = field(default_factory=dict)
    seq_waiters: list[tuple[int, asyncio.Future[None]]] = field(default_factory=list)


class SessionGuard:
    """Enforces a single active edit session per (user_id, project_id) plus Edit-State Fence."""

    def __init__(self) -> None:
        self._slots: dict[ProjectKey, _SessionSlot] = {}
        self._revoked_tokens: OrderedDict[str, None] = OrderedDict()

    def _slot(self, key: ProjectKey) -> _SessionSlot:
        slot = self._slots.get(key)
        if slot is None:
            slot = _SessionSlot()
            self._slots[key] = slot
        return slot

    def _revoke_token(self, token: str) -> None:
        if not token:
            return
        self._revoked_tokens[token] = None
        self._revoked_tokens.move_to_end(token)
        while len(self._revoked_tokens) > _MAX_REVOKED_TOKENS:
            self._revoked_tokens.popitem(last=False)

    def is_revoked(self, token: str) -> bool:
        return bool(token) and token in self._revoked_tokens

    def is_active(self, key: ProjectKey, token: str) -> bool:
        if not token or self.is_revoked(token):
            return False
        slot = self._slot(key)
        return slot.active_token == token

    def active_token(self, key: ProjectKey) -> str | None:
        return self._slot(key).active_token

    def session_epoch(self, key: ProjectKey) -> int:
        return self._slot(key).session_epoch

    def applied_client_seq(self, key: ProjectKey) -> int:
        return self._slot(key).applied_client_seq

    def claim_session(
        self,
        key: ProjectKey,
        *,
        requested_token: str | None = None,
        force: bool = False,
    ) -> tuple[str, int, str | None, int | None]:
        """Claim or force-takeover the active session.

        Returns (token, session_epoch, revoked_token_if_any, stale_epoch_if_any).
        """
        slot = self._slot(key)
        req_tok = (requested_token or "").strip()

        if req_tok and self.is_revoked(req_tok) and not force:
            raise SessionConflictError("Session token was revoked by another window", code="session_revoked")

        if slot.active_token is None:
            token = req_tok if (req_tok and not self.is_revoked(req_tok)) else uuid4().hex
            slot.active_token = token
            slot.applied_client_seq = 0
            return token, slot.session_epoch, None, None

        if req_tok and req_tok == slot.active_token:
            return slot.active_token, slot.session_epoch, None, None

        if not force:
            raise SessionConflictError(
                "Another tab or window currently holds the active edit session.",
                code="session_conflict",
            )

        old_token = slot.active_token
        stale_epoch = slot.session_epoch
        self._revoke_token(old_token)
        new_token = req_tok if (req_tok and req_tok != old_token and not self.is_revoked(req_tok)) else uuid4().hex
        slot.active_token = new_token
        slot.session_epoch += 1
        slot.applied_client_seq = 0
        self._cancel_seq_waiters(slot)
        return new_token, slot.session_epoch, old_token, stale_epoch

    @staticmethod
    def _cancel_seq_waiters(slot: _SessionSlot) -> None:
        """Cancel pending fence waiters from a revoked or removed session cleanly."""
        for _, fut in slot.seq_waiters:
            if not fut.done():
                fut.set_exception(
                    SessionConflictError("Session revoked during export fence", code="session_revoked")
                )
        slot.seq_waiters.clear()

    def require_active(self, key: ProjectKey, token: str) -> int:
        """Validate session token for mutating requests.

        Allows empty token only when no session has been claimed yet (CLI/test convenience).
        """
        slot = self._slot(key)
        tok = (token or "").strip()
        if tok and self.is_revoked(tok):
            raise SessionConflictError("Session has been revoked", code="session_revoked")
        if slot.active_token is not None:
            if tok != slot.active_token:
                raise SessionConflictError(
                    "Active edit session is held by another tab",
                    code="session_conflict",
                )
        return slot.session_epoch

    @staticmethod
    def _seq_barrier_met(slot: _SessionSlot, target: int) -> bool:
        if slot.applied_client_seq < target:
            return False
        return not any(s <= target for s in slot.in_flight_seqs)

    def _resolve_seq_waiters(self, slot: _SessionSlot) -> None:
        remaining: list[tuple[int, asyncio.Future[None]]] = []
        for target_seq, fut in slot.seq_waiters:
            if fut.done():
                continue
            if self._seq_barrier_met(slot, target_seq):
                fut.set_result(None)
            else:
                remaining.append((target_seq, fut))
        slot.seq_waiters = remaining

    def begin_client_seq(self, key: ProjectKey, client_seq: int) -> None:
        seq = int(client_seq)
        if seq <= 0:
            return
        slot = self._slot(key)
        slot.in_flight_seqs[seq] = slot.in_flight_seqs.get(seq, 0) + 1

    def end_client_seq(self, key: ProjectKey, client_seq: int, *, succeeded: bool = True) -> None:
        seq = int(client_seq)
        if seq <= 0:
            return
        slot = self._slot(key)
        count = slot.in_flight_seqs.get(seq, 0)
        if count <= 1:
            slot.in_flight_seqs.pop(seq, None)
        else:
            slot.in_flight_seqs[seq] = count - 1
        if succeeded and seq > slot.applied_client_seq:
            slot.applied_client_seq = seq
        self._resolve_seq_waiters(slot)

    def record_client_seq(self, key: ProjectKey, client_seq: int) -> None:
        seq = int(client_seq)
        if seq <= 0:
            return
        slot = self._slot(key)
        if seq > slot.applied_client_seq:
            slot.applied_client_seq = seq
        self._resolve_seq_waiters(slot)

    async def wait_for_client_seq(
        self,
        key: ProjectKey,
        min_client_seq: int,
        *,
        timeout_s: float = _EXPORT_FENCE_TIMEOUT_S,
    ) -> bool:
        target = int(min_client_seq)
        if target <= 0:
            return True
        slot = self._slot(key)
        if self._seq_barrier_met(slot, target):
            return True
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        slot.seq_waiters.append((target, fut))
        try:
            await asyncio.wait_for(asyncio.shield(fut), timeout=timeout_s)
            return True
        except asyncio.TimeoutError:
            slot.seq_waiters = [(s, f) for s, f in slot.seq_waiters if f is not fut]
            return self._seq_barrier_met(slot, target)


class _EventChannel:
    """Single session's monotonic 256-event SSE ring buffer and live subscriber fanout."""

    def __init__(self, *, max_events: int = SSE_RING_SIZE) -> None:
        self.seq: int = 0
        self.ring: deque[SseEvent] = deque(maxlen=max_events)
        self.subscribers: set[asyncio.Queue[SseEvent | None]] = set()
        self.revoked: bool = False

    @staticmethod
    def _drain_and_put(q: asyncio.Queue[SseEvent | None], item: SseEvent | None) -> None:
        if q.full():
            while not q.empty():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    def publish(self, event: str, data: dict[str, Any]) -> SseEvent:
        self.seq += 1
        ev = SseEvent(event_seq=self.seq, event=event, data=data)
        self.ring.append(ev)
        resync_ev: SseEvent | None = None
        for q in list(self.subscribers):
            if q.full():
                if resync_ev is None:
                    resync_data: dict[str, Any] = {"reason": "queue_overflow"}
                    if "boot_id" in data:
                        resync_data["boot_id"] = data["boot_id"]
                    if "project_id" in data:
                        resync_data["project_id"] = data["project_id"]
                    resync_ev = SseEvent(
                        event_seq=self.seq,
                        event="snapshot_resync",
                        data=resync_data,
                    )
                self._drain_and_put(q, resync_ev)
                continue
            try:
                q.put_nowait(ev)
            except asyncio.QueueFull:
                pass
        return ev

    def revoke(self, data: dict[str, Any]) -> SseEvent:
        ev = self.publish("session_revoked", data)
        self.revoked = True
        for q in list(self.subscribers):
            self._drain_and_put(q, None)
        return ev

    def replay_since(self, last_event_id: int | None) -> tuple[bool, list[SseEvent]]:
        """Return (needs_resync, events_to_replay)."""
        if last_event_id is None:
            return True, []
        if not self.ring:
            return last_event_id != self.seq, []
        oldest = self.ring[0].event_seq
        if last_event_id < oldest - 1 or last_event_id > self.seq:
            return True, []
        return False, [ev for ev in self.ring if ev.event_seq > last_event_id]


@dataclass(slots=True)
class ExportBatch:
    export_id: str
    project_id: str
    project_key: ProjectKey
    format: str
    quality: int
    max_edge: int | None
    out_dir: str
    color_space: str = "srgb"
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    status: str = "running"  # running | done | cancelled | failed
    items: dict[str, dict[str, Any]] = field(default_factory=dict)  # job_id -> item state

    def summary(self) -> dict[str, Any]:
        items_snapshot = [dict(it) for it in list(self.items.values())]
        total = len(items_snapshot)
        done = sum(1 for it in items_snapshot if it["status"] == "done")
        failed = sum(1 for it in items_snapshot if it["status"] == "failed")
        cancelled = sum(1 for it in items_snapshot if it["status"] == "cancelled")
        public_items: list[dict[str, Any]] = []
        for it in items_snapshot:
            raw_exp = it.get("exported_file")
            exp_name = Path(str(raw_exp)).name if raw_exp else None
            raw_dest = it.get("destination")
            dest_name = Path(str(raw_dest)).name if raw_dest else None
            pub = {k: v for k, v in it.items() if k != "destination"}
            pub["exported_file"] = exp_name
            pub["exported_name"] = exp_name
            pub["destination_name"] = dest_name
            public_items.append(pub)
        return {
            "export_id": self.export_id,
            "project_id": self.project_id,
            "status": self.status,
            "format": self.format,
            "quality": self.quality,
            "max_edge": self.max_edge,
            "out_dir": Path(self.out_dir).name if self.out_dir else "",
            "total": total,
            "completed": done,
            "failed": failed,
            "cancelled": cancelled,
            "progress": ((done + failed + cancelled) / total) if total > 0 else 1.0,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "items": public_items,
        }


def _recommended_nr_payload(telemetry: SceneTelemetry | None) -> dict[str, dict[str, float]] | None:
    if telemetry is None:
        return None
    fb_c, fb_l = recommend_nr_for_sigma(telemetry.noise_sigma, film_mode="film_base")
    fs_c, fs_l = recommend_nr_for_sigma(telemetry.noise_sigma, film_mode="film_sim")
    return {
        "film_base": {"chroma_nr": fb_c, "luma_nr": fb_l},
        "film_sim": {"chroma_nr": fs_c, "luma_nr": fs_l},
    }


class OrchestratorService:
    """Pixel-blind BromideLab Orchestrator coordinating state, caches, queues, SSE, and workers."""

    def __init__(
        self,
        *,
        raw_dir: Path | None = None,
        export_dir: Path = Path("out/ui"),
        cache_dir: Path | None = Path(".cache/ui"),
        preview_cache_max_bytes: int = 1_500_000_000,
        device: ComputeDeviceMode = "auto",
        render_backend: str = "auto",
        max_threads: int = 0,
        user_id: str = DEFAULT_USER_ID,
    ) -> None:
        self.boot_id = uuid4().hex[:12]
        self.user_id = user_id
        effective_cache_dir = cache_dir if cache_dir is not None else Path(".cache/ui")
        self.cache_root = effective_cache_dir.expanduser().resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        _configure_file_logger(self.cache_root)

        self.export_dir = export_dir.expanduser().resolve()
        self.settings = SettingsStore(self.cache_root)
        self.preview_cache = PreviewCache(self.cache_root / "previews", max_bytes=preview_cache_max_bytes)
        self.state_root = self.cache_root / "projects"
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.export_store = ExportOutputStore(self.export_dir, state_dir=self.cache_root)

        self._state_stores: dict[str, ProjectStateStore] = {}
        self._state_stores_lock = threading.Lock()
        self._meta_stores: dict[str, MetadataIndexStore] = {}
        self._meta_scan_tasks: dict[str, asyncio.Task[None]] = {}
        self._project_lock = asyncio.Lock()
        self.projects = ProjectRegistry(
            self.cache_root,
            state_lookup=self._lookup_photo_state,
            legacy_cache_dir=self.cache_root,
            seed_sample_dir=(Path.cwd() / "sample-raws").resolve(),
        )

        self.sessions = SessionGuard()
        self.queues = LaneQueueManager()
        self.supervisor = WorkerSupervisor(
            on_result=self._on_worker_result,
            on_worker_recovered=self._on_worker_recovered,
            clear_in_flight=self.queues.clear_worker_in_flight,
            in_flight_peek=lambda key, role: bool(self.queues.in_flight_specs(key, role)),
            on_worker_failed=self._on_worker_failed,
            preferred_device=device,
            render_backend=render_backend,  # type: ignore[arg-type]
            live_max_threads=max_threads,
            uds_tag=self.boot_id[:6],
        )

        self._active_project: OpenedProject | None = None
        self._opened_projects: dict[str, OpenedProject] = {}
        self._project_keys_by_id: dict[str, ProjectKey] = {}
        self._last_errors: dict[tuple[str, str], str] = {}
        self._backpressure_active: dict[ProjectKey, bool] = {}
        self._job_meta: dict[str, dict[str, Any]] = {}
        self._send_retried: OrderedDict[str, None] = OrderedDict()
        self._roi_waiters: dict[str, asyncio.Future[JobResult | None]] = {}
        self._tile_boxes: OrderedDict[str, tuple[float, float, float, float]] = OrderedDict()
        self._exports: dict[str, ExportBatch] = {}
        self._channels: dict[str, _EventChannel] = {}
        self._default_channel = _EventChannel()
        self._dispatch_locks: dict[tuple[ProjectKey, WorkerRole], asyncio.Lock] = {}
        self._dispatch_retry_tasks: dict[tuple[ProjectKey, WorkerRole], asyncio.Task[None]] = {}
        self._dispatch_failures: dict[tuple[ProjectKey, WorkerRole], int] = {}
        self._shutting_down: bool = False
        self._gc_task: asyncio.Task[None] | None = None
        self._meta_scan_gens: dict[str, int] = {}
        self._warm_window_gen: int = 0

        # Zero background decoding on startup! If raw_dir given, only index metadata.
        if raw_dir is not None:
            resolved = Path(raw_dir).expanduser().resolve()
            if resolved.is_dir():
                self._set_active_project(self.projects.open_project(resolved))

    # --- Lifecycle ---

    async def start(self) -> None:
        self.supervisor.start_monitor()
        if self._gc_task is None or self._gc_task.done():
            self._gc_task = asyncio.create_task(self._orphan_gc_loop(), name="preview-orphan-gc")
        if self._active_project is not None:
            self._start_metadata_scan(
                self._active_project,
                (self.user_id, self._active_project.project_id),
            )

    async def shutdown(self) -> None:
        self._shutting_down = True
        for task in list(self._meta_scan_tasks.values()):
            if not task.done():
                task.cancel()
        if self._meta_scan_tasks:
            await asyncio.gather(*self._meta_scan_tasks.values(), return_exceptions=True)
        self._meta_scan_tasks.clear()
        for task in list(self._dispatch_retry_tasks.values()):
            if not task.done():
                task.cancel()
        if self._dispatch_retry_tasks:
            await asyncio.gather(*self._dispatch_retry_tasks.values(), return_exceptions=True)
        self._dispatch_retry_tasks.clear()
        self._dispatch_failures.clear()
        if self._gc_task is not None and not self._gc_task.done():
            self._gc_task.cancel()
            try:
                await self._gc_task
            except asyncio.CancelledError:
                pass
        for fut in list(self._roi_waiters.values()):
            if not fut.done():
                fut.set_result(None)
        self._roi_waiters.clear()
        await self.supervisor.shutdown_all()
        self.preview_cache.flush()

    async def _orphan_gc_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(_ORPHAN_GC_INTERVAL_S)
                removed = await asyncio.to_thread(self.preview_cache.cleanup_orphans)
                if removed:
                    logger.info("Cleaned %d orphaned preview temp files", removed)
        except asyncio.CancelledError:
            return

    # --- Project & State Helpers ---

    def _state_store(self, project_id: str) -> ProjectStateStore:
        with self._state_stores_lock:
            store = self._state_stores.get(project_id)
            if store is None:
                store = ProjectStateStore(self.state_root, project_id=project_id)
                self._state_stores[project_id] = store
            return store

    def _lookup_photo_state(self, project_id: str, photo_id: str) -> PhotoState | None:
        try:
            return self._state_store(project_id).get_state(photo_id)
        except Exception:
            return None

    def _meta_store(self, project_id: str) -> MetadataIndexStore:
        with self._state_stores_lock:
            ms = self._meta_stores.get(project_id)
            if ms is None:
                ms = MetadataIndexStore(self.state_root, project_id)
                self._meta_stores[project_id] = ms
            return ms

    def _compute_project_tally(self, proj: OpenedProject, store: ProjectStateStore) -> dict[str, int]:
        total = len(proj.photos)
        picked = rejected = edited = exported = stale = 0
        for e in proj.photos:
            st = store.get_state(e.photo_id)
            rev = store.get_photo_rev(e.photo_id)
            if st.cull_status == "picked":
                picked += 1
            elif st.cull_status == "rejected":
                rejected += 1
            if canonicalize_edits(st.edits) != _DEFAULT_CANONICAL_EDITS:
                edited += 1
            if st.exports:
                max_exp_rev = max(r.photo_rev for r in st.exports)
                if max_exp_rev < rev:
                    stale += 1
                else:
                    exported += 1
            elif st.exported_file:
                exported += 1
        return {
            "total": total,
            "picked": picked,
            "rejected": rejected,
            "edited": edited,
            "exported": exported,
            "stale": stale,
        }

    def _refresh_project_tally(self, proj: OpenedProject, store: ProjectStateStore) -> dict[str, int]:
        tally = self._compute_project_tally(proj, store)
        primary_cover = next((p.rel_name for p in proj.photos if p.source_id == "primary"), None)
        cover_name = primary_cover or (proj.photos[0].rel_name if proj.photos else None)
        raw_c = sum(1 for p in proj.photos if p.is_raw)
        self.projects.update_project_tally(
            proj.project_id,
            tally,
            cover_name=cover_name,
            raw_count=raw_c,
            other_count=len(proj.photos) - raw_c,
        )
        return tally

    def _start_metadata_scan(self, proj: OpenedProject, key: ProjectKey) -> None:
        prev = self._meta_scan_tasks.pop(proj.project_id, None)
        if prev is not None and not prev.done():
            prev.cancel()
        gen = self._meta_scan_gens.get(proj.project_id, 0) + 1
        self._meta_scan_gens[proj.project_id] = gen
        loop = asyncio.get_running_loop()
        ms = self._meta_store(proj.project_id)
        entries = list(proj.photos)
        cancelled_flag = {"stopped": False}

        def _is_stale() -> bool:
            return (
                cancelled_flag["stopped"]
                or self._shutting_down
                or self._meta_scan_gens.get(proj.project_id) != gen
            )

        def _safe_emit(payload: dict[str, Any]) -> None:
            if _is_stale():
                return
            try:
                self._emit_project(key, "meta_index_progress", payload)
            except Exception:
                pass

        async def _runner() -> None:
            def _on_progress(done: int, total: int, updates: dict[str, dict[str, Any]]) -> None:
                if _is_stale():
                    return
                try:
                    loop.call_soon_threadsafe(
                        _safe_emit,
                        {"project_id": proj.project_id, "done": done, "total": total, "running": done < total, "updates": updates},
                    )
                except RuntimeError:
                    pass

            try:
                meta_map = await asyncio.to_thread(
                    ms.scan_entries,
                    entries,
                    on_progress=_on_progress,
                    cancel_check=_is_stale,
                )
                if _is_stale():
                    return
                bursts = assign_bursts(entries, meta_map)
                self._emit_project(
                    key,
                    "meta_index_progress",
                    {"project_id": proj.project_id, "done": len(entries), "total": len(entries), "running": False, "bursts": bursts},
                )
            except asyncio.CancelledError:
                cancelled_flag["stopped"] = True
            except Exception as exc:
                logger.warning("Metadata header scan failed for %s: %s", proj.project_id, exc)

        self._meta_scan_tasks[proj.project_id] = asyncio.create_task(_runner())

    def _set_active_project(self, opened: OpenedProject) -> ProjectKey:
        self._active_project = opened
        self._opened_projects[opened.project_id] = opened
        key: ProjectKey = (self.user_id, opened.project_id)
        self._project_keys_by_id[opened.project_id] = key
        store = self._state_store(opened.project_id)
        for photo in opened.photos:
            rev = store.get_photo_rev(photo.photo_id)
            self.queues.sync_photo_rev(key, photo.photo_id, rev)
        return key

    def active_project(self) -> OpenedProject | None:
        return self._active_project

    def _require_project(self) -> tuple[OpenedProject, ProjectKey, ProjectStateStore]:
        proj = self._active_project
        if proj is None:
            raise NotFoundError("No active project open")
        key = (self.user_id, proj.project_id)
        return proj, key, self._state_store(proj.project_id)

    def _require_photo(self, photo_id: str) -> tuple[OpenedProject, ProjectKey, ProjectStateStore, PhotoEntry]:
        proj, key, store = self._require_project()
        entry = proj.by_id.get(photo_id)
        if entry is None:
            raise NotFoundError(f"Photo not found: {photo_id}")
        return proj, key, store, entry

    def resolve_reveal_path(
        self,
        kind: str,
        photo_id: str | None = None,
        export_index: int | None = None,
    ) -> Path:
        """Resolve a safe server-side filesystem target to reveal in the OS file manager."""
        clean_kind = (kind or "").strip()
        if clean_kind not in ("project", "photo", "export", "themes"):
            raise ValueError(f"Invalid reveal kind: {kind!r}")

        if clean_kind == "themes":
            themes_dir = self.settings.custom_themes_dir.expanduser().resolve()
            themes_dir.mkdir(parents=True, exist_ok=True)
            return themes_dir

        if clean_kind == "project":
            proj, _key, _store = self._require_project()
            folder = Path(proj.folder_path).expanduser().resolve()
            if not folder.exists() or not folder.is_dir():
                raise NotFoundError("Active project folder does not exist on disk")
            return folder

        clean_photo_id = (photo_id or "").strip()
        if not clean_photo_id:
            raise ValueError(f"photo_id is required for reveal kind '{clean_kind}'")

        proj, _key, store, entry = self._require_photo(clean_photo_id)
        if clean_kind == "photo":
            project_root = Path(proj.folder_path).expanduser().resolve()
            photo_path = Path(entry.source_path).expanduser().resolve()
            if photo_path == project_root or project_root not in photo_path.parents:
                raise NotFoundError("Photo path is outside active project folder")
            if not photo_path.exists() or not photo_path.is_file():
                raise NotFoundError("Photo file does not exist on disk")
            return photo_path

        st = store.get_state(entry.photo_id)
        if not st.exports:
            raise NotFoundError("Photo has no export records")
        idx = -1 if export_index is None else int(export_index)
        if idx < -len(st.exports) or idx >= len(st.exports):
            raise NotFoundError(f"Export record index out of bounds: {idx}")
        raw_export = (st.exports[idx].path or "").strip()
        if not raw_export:
            raise NotFoundError("Export record has no file path")
        exp_path = Path(raw_export).expanduser()
        if not exp_path.is_absolute():
            exp_path = self.default_export_dir_for_project(proj) / exp_path
        resolved = exp_path.resolve()
        if resolved.exists():
            return resolved
        parent = resolved.parent
        if parent.exists() and parent.is_dir():
            return parent
        raise NotFoundError("Exported file and parent directory do not exist on disk")

    # --- SSE Event Bus ---

    def _channel_for_token(self, token: str) -> _EventChannel:
        tok = (token or "").strip()
        if not tok:
            return self._default_channel
        ch = self._channels.get(tok)
        if ch is None:
            ch = _EventChannel()
            self._channels[tok] = ch
        return ch

    def _emit_project(self, key: ProjectKey, event: str, data: dict[str, Any]) -> SseEvent:
        payload = {"boot_id": self.boot_id, "project_id": key[1], **data}
        tok = self.sessions.active_token(key)
        if tok:
            return self._channel_for_token(tok).publish(event, payload)
        return self._default_channel.publish(event, payload)

    def is_stream_revoked(self, session_token: str) -> bool:
        tok = (session_token or "").strip()
        if not tok:
            return False
        if self.sessions.is_revoked(tok):
            return True
        ch = self._channels.get(tok)
        return bool(ch is not None and ch.revoked)

    def open_sse_subscription(
        self,
        session_token: str,
        *,
        last_event_id: int | None = None,
        client_boot_id: str | None = None,
    ) -> tuple[asyncio.Queue[SseEvent | None], list[SseEvent], _EventChannel]:
        """Prepare an SSE subscription with monotonic replay or snapshot_resync."""
        channel = self._channel_for_token(session_token)
        q: asyncio.Queue[SseEvent | None] = asyncio.Queue(maxsize=SSE_RING_SIZE)
        channel.subscribers.add(q)

        boot_mismatch = bool(client_boot_id and client_boot_id != self.boot_id)
        needs_resync, replay = channel.replay_since(None if boot_mismatch else last_event_id)
        initial: list[SseEvent] = []
        if needs_resync:
            seq_snapshot = channel.seq
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                initial.append(
                    SseEvent(
                        event_seq=seq_snapshot,
                        event="snapshot_resync",
                        data=self.build_snapshot_payload(),
                    )
                )
            else:
                async def _push_resync() -> None:
                    try:
                        payload = await self.build_snapshot_payload_async()
                        if q not in channel.subscribers or channel.revoked:
                            return
                        _EventChannel._drain_and_put(
                            q,
                            SseEvent(
                                event_seq=seq_snapshot,
                                event="snapshot_resync",
                                data=payload,
                            ),
                        )
                    except Exception as exc:
                        logger.warning("Failed pushing initial snapshot_resync: %s", exc)

                loop.create_task(_push_resync())
        else:
            initial.extend(replay)
        return q, initial, channel

    def close_sse_subscription(self, channel: _EventChannel, q: asyncio.Queue[SseEvent | None]) -> None:
        channel.subscribers.discard(q)
        if channel.subscribers:
            return
        active_tokens = {
            tok
            for k in self._project_keys_by_id.values()
            if (tok := self.sessions.active_token(k))
        }
        for tok, ch in list(self._channels.items()):
            if ch is channel and (channel.revoked or tok not in active_tokens):
                self._channels.pop(tok, None)
                break
        if len(self._channels) > _MAX_SSE_CHANNELS:
            for tok, ch in list(self._channels.items()):
                if len(self._channels) <= _MAX_SSE_CHANNELS:
                    break
                if not ch.subscribers and tok not in active_tokens:
                    self._channels.pop(tok, None)

    def _build_snapshot_dict(self, photos: list[dict[str, Any]]) -> dict[str, Any]:
        proj = self._active_project
        key = (self.user_id, proj.project_id) if proj is not None else None
        return {
            "boot_id": self.boot_id,
            "project_id": proj.project_id if proj else None,
            "project_name": proj.name if proj else None,
            "has_active_project": proj is not None,
            "session_epoch": self.sessions.session_epoch(key) if key else 0,
            "photos": photos,
            "queues": self.queues.stats(key) if key else {},
            "workers": self.supervisor.status(key) if key else {},
            "exports": [b.summary() for b in self._exports.values() if b.status == "running"],
            "settings": self.settings.get_settings().model_dump(),
        }

    def build_snapshot_payload(self) -> dict[str, Any]:
        photos = self.list_photos_payload() if self._active_project is not None else []
        return self._build_snapshot_dict(photos)

    async def build_snapshot_payload_async(self) -> dict[str, Any]:
        photos = (
            await asyncio.to_thread(self.list_photos_payload)
            if self._active_project is not None
            else []
        )
        return self._build_snapshot_dict(photos)

    # --- Config & Session ---

    def get_runtime_payload(self) -> dict[str, Any]:
        proj = self._active_project
        key = (self.user_id, proj.project_id) if proj is not None else None
        return {
            "hardware": get_hardware_profile().to_runtime_dict(),
            "backend": self.supervisor.runtime_backend_info(key),
        }

    def default_export_dir_for_project(self, proj: OpenedProject | None) -> Path:
        if proj is None or not proj.folder_path:
            return self.export_dir
        saved = self.projects.get_project_export_dir(proj.project_id)
        if saved:
            return Path(saved)
        try:
            src = Path(proj.folder_path).expanduser().resolve()
            sibling = src.parent / f"{src.name}_exports"
            probe = src.parent
            if probe.exists() and probe.is_dir() and os.access(probe, os.W_OK):
                return sibling
        except OSError:
            pass
        return Path.home() / "Pictures" / "BromideLab" / (proj.name or "exports")

    def get_cache_info_payload(self) -> dict[str, Any]:
        """Compute total and per-subdirectory disk usage under cache_root."""
        root = self.cache_root
        total = 0
        buckets: list[dict[str, Any]] = []
        if root.exists():
            try:
                for child in sorted(root.iterdir()):
                    size = 0
                    if child.is_file():
                        size = child.stat().st_size
                    elif child.is_dir():
                        for dp, _, fns in os.walk(child):
                            for fn in fns:
                                try:
                                    size += os.path.getsize(os.path.join(dp, fn))
                                except OSError:
                                    pass
                    total += size
                    if child.name not in ("settings.json", "projects.json", "themes"):
                        buckets.append({"name": child.name, "bytes": size})
            except OSError:
                pass
        s = self.settings.get_settings()
        return {
            "cache_dir": str(root),
            "total_bytes": total,
            "cache_cap_gb": int(getattr(s, "cache_cap_gb", 10)),
            "buckets": buckets,
        }

    def clear_unused_cache(self) -> dict[str, Any]:
        """Delete stale cached preview/thumbnail artifacts without touching active project state."""
        removed_bytes = 0
        removed_files = 0
        active_pid = self._active_project.project_id if self._active_project else None
        keep_names = {"settings.json", "projects.json", "themes", "state", "telemetry", "history"}
        root = self.cache_root
        if root.exists():
            for child in list(root.iterdir()):
                if child.name in keep_names:
                    continue
                if child.name == "projects" and child.is_dir():
                    for pdir in list(child.iterdir()):
                        if active_pid and active_pid in pdir.name:
                            continue
                        if pdir.is_dir():
                            for sub in ("previews", "thumbs", "switching", "rois", "tiles"):
                                sd = pdir / sub
                                if sd.is_dir():
                                    for dp, _, fns in os.walk(sd):
                                        for fn in fns:
                                            fp = Path(dp) / fn
                                            try:
                                                removed_bytes += fp.stat().st_size
                                                fp.unlink()
                                                removed_files += 1
                                            except OSError:
                                                pass
                elif child.is_dir() and child.name in ("previews", "thumbs", "switching", "rois", "tiles"):
                    if active_pid is not None:
                        continue
                    for dp, _, fns in os.walk(child):
                        for fn in fns:
                            fp = Path(dp) / fn
                            try:
                                removed_bytes += fp.stat().st_size
                                fp.unlink()
                                removed_files += 1
                            except OSError:
                                pass
        return {"removed_bytes": removed_bytes, "removed_files": removed_files}

    def get_config_payload(self) -> dict[str, Any]:
        proj = self._active_project
        key = (self.user_id, proj.project_id) if proj is not None else (self.user_id, "")
        def_exp = self.default_export_dir_for_project(proj)
        return {
            "boot_id": self.boot_id,
            "user_id": self.user_id,
            "project_id": proj.project_id if proj else "",
            "project_name": proj.name if proj else "",
            "raw_dir": proj.folder_path if proj else "",
            "has_active_project": proj is not None,
            "sources": proj.sources if proj else [],
            "export_dir": str(def_exp),
            "tally": self._compute_project_tally(proj, self._state_store(proj.project_id)) if proj else None,
            "cull_history": self._state_store(proj.project_id).cull_undo_redo_meta() if proj else None,
            "hsl_bands": list(HSL_BANDS),
            "default_edits": _DEFAULT_EDIT_PARAMS.model_dump(),
            "stocks": [
                models.STOCK_SPECS[sid].model_dump()
                for sid in models.STOCK_ORDER
                if sid in models.STOCK_SPECS
            ],
            "scanners": [
                models.SCANNER_SPECS[sc_id].model_dump()
                for sc_id in models.SCANNER_ORDER
                if sc_id in models.SCANNER_SPECS
            ],
            "preset_version": get_preset_version(),
            "stocks_hash": get_stocks_content_hash(),
            "stocks_override": bool(models.STOCKS_IS_OVERRIDE),
            "settings": self.settings.get_settings().model_dump(),
            "themes": self.settings.list_themes(),
            "custom_themes_dir": str(self.settings.custom_themes_dir),
            "session_token": None,
            "session_epoch": self.sessions.session_epoch(key) if proj else 0,
            "capabilities": {
                "sse": True,
                "roi": True,
                "cancel": True,
                "undo_redo": True,
                "session_guard": True,
                "edit_fence": True,
                "preview_quality_edges": dict(PREVIEW_QUALITY_EDGES),
            },
            "runtime": self.get_runtime_payload(),
        }

    async def claim_session(
        self,
        *,
        requested_token: str | None = None,
        force: bool = False,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        target_pid = project_id or (self._active_project.project_id if self._active_project else "")
        key: ProjectKey = (self.user_id, target_pid)
        prev_epoch = self.sessions.session_epoch(key)
        token, session_epoch, revoked_tok, stale_epoch = self.sessions.claim_session(
            key, requested_token=requested_token, force=force
        )
        # Reset persisted per-photo applied_client_seq on a new session_epoch / takeover.
        if target_pid and (revoked_tok is not None or stale_epoch is not None or session_epoch != prev_epoch):
            store = self._state_store(target_pid)
            if hasattr(store, "reset_client_seqs"):
                store.reset_client_seqs()
        # Ensure new session has an event channel ready.
        self._channel_for_token(token)
        if revoked_tok:
            revoked_ch = self._channels.get(revoked_tok)
            if revoked_ch is not None:
                revoked_ch.revoke(
                    {
                        "reason": "force_takeover",
                        "project_id": target_pid,
                        "boot_id": self.boot_id,
                    }
                )
                if not revoked_ch.subscribers:
                    self._channels.pop(revoked_tok, None)
        if stale_epoch is not None and target_pid:
            to_kill = self.queues.cancel_session_jobs(
                key, stale_session_epoch=stale_epoch, lanes=("interactive",)
            )
            await self._kill_specs(key, to_kill)
            self._sweep_cancelled_job_meta()
        if revoked_tok:
            for other_key, other_slot in list(self.sessions._slots.items()):
                if other_key != key and other_slot.active_token == revoked_tok:
                    stale_other_epoch = other_slot.session_epoch
                    other_slot.active_token = None
                    other_slot.session_epoch += 1
                    other_slot.applied_client_seq = 0
                    self.sessions._cancel_seq_waiters(other_slot)
                    if other_key[1]:
                        other_store = self._state_store(other_key[1])
                        if hasattr(other_store, "reset_client_seqs"):
                            other_store.reset_client_seqs()
                    other_kill = self.queues.cancel_session_jobs(
                        other_key, stale_session_epoch=stale_other_epoch, lanes=("interactive",)
                    )
                    await self._kill_specs(other_key, other_kill)
            self._sweep_cancelled_job_meta()
        return {
            "session_token": token,
            "session_epoch": session_epoch,
            "project_id": target_pid,
            "boot_id": self.boot_id,
        }

    def health_payload(self) -> dict[str, Any]:
        proj = self._active_project
        key = (self.user_id, proj.project_id) if proj is not None else None
        return {
            "ok": True,
            "status": "ok",
            "product": "BromideLab",
            "version": APP_VERSION,
            "boot_id": self.boot_id,
            "project_id": proj.project_id if proj else None,
            "workers": self.supervisor.status(key) if key else {},
            "cache_bytes": self.preview_cache.total_bytes,
            "cache_entries": self.preview_cache.entry_count,
            "pinned_fds": self.preview_cache.pinned_count,
        }

    # --- Projects ---

    async def _shutdown_project(self, key: ProjectKey) -> None:
        mt = self._meta_scan_tasks.pop(key[1], None)
        if mt is not None and not mt.done():
            mt.cancel()
        for role in ("live", "export"):
            rtask = self._dispatch_retry_tasks.pop((key, role), None)
            if rtask is not None and not rtask.done():
                rtask.cancel()
            self._dispatch_failures.pop((key, role), None)
        cleared = await self.supervisor.shutdown_project(key)
        for spec in cleared:
            self.queues.cancel_job(spec.job_id)
            await self._abort_spec(key, spec, error="Project stopped", status="cancelled")

    async def open_project(
        self,
        folder_path: str,
        *,
        session_token: str = "",
        auto_warm_thumbs: bool = False,
        initial_limit: int | None = None,
    ) -> dict[str, Any]:
        async with self._project_lock:
            tok = (session_token or "").strip()
            prev_proj = self._active_project
            if prev_proj is not None:
                self.sessions.require_active((self.user_id, prev_proj.project_id), tok)
            opened = await asyncio.to_thread(self.projects.open_project, folder_path)
            new_key: ProjectKey = (self.user_id, opened.project_id)
            if self.sessions.active_token(new_key) is not None:
                self.sessions.require_active(new_key, tok)
            elif tok and self.sessions.is_revoked(tok):
                raise SessionConflictError("Session has been revoked", code="session_revoked")

            # Release the previous project's GPU slot BEFORE enqueueing jobs for the new project.
            if prev_proj is not None and prev_proj.project_id != opened.project_id:
                prev_key = (self.user_id, prev_proj.project_id)
                await self._shutdown_project(prev_key)

            key = self._set_active_project(opened)
            # Bind caller's active token to the newly opened project so other tabs get 409.
            if tok and self.sessions.active_token(key) is None:
                self.sessions.claim_session(key, requested_token=tok, force=False)

            self._start_metadata_scan(opened, key)

            if auto_warm_thumbs:
                self._enqueue_project_thumbs(opened, key, max_jobs=min(len(opened.photos), 240))

            store = self._state_store(opened.project_id)
            tally = self._refresh_project_tally(opened, store)
            return {
                "project_id": opened.project_id,
                "project_name": opened.name,
                "raw_dir": opened.folder_path,
                "sources": opened.sources,
                "export_dir": str(self.default_export_dir_for_project(opened)),
                "tally": tally,
                "count": len(opened.photos),
                "photos": await asyncio.to_thread(self.list_photos_payload, offset=0, limit=initial_limit),
            }

    async def remove_project(self, folder_path: str, *, session_token: str = "") -> dict[str, Any]:
        async with self._project_lock:
            tok = (session_token or "").strip()
            if tok and self.sessions.is_revoked(tok):
                raise SessionConflictError("Session has been revoked", code="session_revoked")
            target_resolved = (
                str(Path(folder_path).expanduser().resolve())
                if Path(folder_path).expanduser().exists()
                else folder_path
            )
            matched_pids: list[str] = []
            if self._active_project is not None and (
                self._active_project.folder_path == target_resolved
                or self._active_project.project_id == folder_path
            ):
                matched_pids.append(self._active_project.project_id)
            for pid, op in list(self._opened_projects.items()):
                if (op.folder_path == target_resolved or pid == folder_path) and pid not in matched_pids:
                    matched_pids.append(pid)
            for pid in matched_pids:
                key = (self.user_id, pid)
                if self.sessions.active_token(key) is not None:
                    self.sessions.require_active(key, tok)

            self.projects.remove_project(folder_path)
            cleared_active = False
            if self._active_project is not None and (
                self._active_project.folder_path == target_resolved
                or self._active_project.project_id == folder_path
            ):
                old_pid = self._active_project.project_id
                old_key = (self.user_id, old_pid)
                self._active_project = None
                cleared_active = True
                await self._shutdown_project(old_key)
            for pid in matched_pids:
                self._opened_projects.pop(pid, None)
                self._project_keys_by_id.pop(pid, None)
                removed_slot = self.sessions._slots.pop((self.user_id, pid), None)
                if removed_slot is not None:
                    self.sessions._cancel_seq_waiters(removed_slot)
                for err_key in [k for k in self._last_errors if k[0] == pid]:
                    self._last_errors.pop(err_key, None)
                with self._state_stores_lock:
                    self._state_stores.pop(pid, None)
                    self._meta_stores.pop(pid, None)
                self._meta_scan_gens[pid] = self._meta_scan_gens.get(pid, 0) + 1
            active_pid = self._active_project.project_id if self._active_project else None
            projects_list = await asyncio.to_thread(self.projects.list_projects, active_project_id=active_pid)
            return {
                "removed": True,
                "cleared_active": cleared_active,
                "projects": projects_list,
            }

    # --- Media URLs & Payloads ---

    def _job_cache_key(
        self,
        entry: PhotoEntry,
        kind: JobKind,
        edits: EditParams,
        *,
        quality_edge: int | None = None,
        roi: RoiSpec | None = None,
        tile: TileSpec | None = None,
        apply_crop: bool = True,
        fmt: str = "jpeg",
        fmt_quality: int | None = None,
    ) -> str:
        if fmt_quality is None:
            fmt_quality = _THUMB_FMT_QUALITY if kind == "thumb" else 92
        if quality_edge is None:
            if kind == "thumb":
                quality_edge = _THUMB_QUALITY_EDGE
            elif kind == "switching_preview":
                quality_edge = 640
            elif kind == "roi" and roi is not None:
                quality_edge = int(roi.max_edge)
            elif kind == "tile" and tile is not None:
                quality_edge = int(tile.tile_size)
            else:
                quality_edge = self.settings.preview_quality_edge()
        return build_cache_key(
            kind=kind,
            photo_id=entry.photo_id,
            source_fp=entry.source_fp,
            edits=edits,
            quality_edge=quality_edge,
            roi=roi,
            tile=tile,
            apply_crop=apply_crop,
            stage_ver=STAGE_PIPELINE_VERSION,
            fmt=fmt,
            fmt_quality=fmt_quality,
        )

    def _photo_urls(
        self,
        entry: PhotoEntry,
        edits: EditParams,
        *,
        q_edge: int | None = None,
        known_keys: set[str] | None = None,
    ) -> dict[str, str]:
        if known_keys is not None:
            if not known_keys:
                return {}
        elif self.preview_cache.entry_count == 0:
            return {}
        urls: dict[str, str] = {}
        if q_edge is None:
            q_edge = self.settings.preview_quality_edge()
        checks: tuple[tuple[str, JobKind, int, bool], ...] = (
            ("thumb", "thumb", _THUMB_QUALITY_EDGE, True),
            ("switching", "switching_preview", 640, True),
            ("edited", "preview", q_edge, True),
            ("edited_uncropped", "preview_uncropped", q_edge, False),
            ("original", "original_preview", q_edge, True),
            ("original_uncropped", "original_preview", q_edge, False),
        )
        for url_name, job_kind, edge, apply_crop in checks:
            ck = self._job_cache_key(
                entry,
                job_kind,
                edits,
                quality_edge=edge,
                apply_crop=apply_crop,
            )
            hit = (ck in known_keys) if known_keys is not None else self.preview_cache.exists(ck)
            if hit:
                urls[url_name] = f"/api/media/{ck}"
        return urls

    def _photo_payload(
        self,
        entry: PhotoEntry,
        store: ProjectStateStore,
        key: ProjectKey,
        *,
        q_edge: int | None = None,
        meta_override: dict[str, Any] | None = None,
        snap: dict[str, Any] | None = None,
        known_keys: set[str] | None = None,
    ) -> dict[str, Any]:
        if snap is not None:
            state = snap["state"]
            photo_rev = snap["photo_rev"]
            telemetry = snap["telemetry"]
            can_undo = snap["can_undo"]
            can_redo = snap["can_redo"]
            undo_label = snap["undo_label"]
            redo_label = snap["redo_label"]
            quarantined = snap["quarantined"]
        else:
            state = store.get_state(entry.photo_id)
            photo_rev = store.get_photo_rev(entry.photo_id)
            telemetry = store.load_telemetry(entry.photo_id)
            can_undo, can_redo = store.can_undo_redo(entry.photo_id)
            undo_label, redo_label = store.undo_redo_labels(entry.photo_id)
            quarantined = store.is_quarantined(entry.photo_id)
        self.queues.sync_photo_rev(key, entry.photo_id, photo_rev)
        native_dims = (telemetry.width, telemetry.height) if telemetry is not None else None
        meta = meta_override if meta_override is not None else self._meta_store(entry.project_id).get(entry.photo_id)
        is_edited = canonicalize_edits(state.edits) != _DEFAULT_CANONICAL_EDITS
        if state.exports:
            max_exp_rev = max(r.photo_rev for r in state.exports)
            exp_status = "stale" if max_exp_rev < photo_rev else "exported"
        else:
            exp_status = "exported" if state.exported_file else "none"
        return {
            "photo_id": entry.photo_id,
            "project_id": entry.project_id,
            "name": entry.rel_name,
            "source_id": entry.source_id,
            "source_label": entry.source_label,
            "is_raw": entry.is_raw,
            "ext": entry.ext,
            "photo_rev": photo_rev,
            "state": _mask_exported_state(state),
            "edited": is_edited,
            "export_status": exp_status,
            "meta": meta,
            "telemetry": telemetry.model_dump() if telemetry is not None else None,
            "recommended_nr": _recommended_nr_payload(telemetry),
            "native_dims": list(native_dims) if native_dims else None,
            "can_undo": can_undo,
            "can_redo": can_redo,
            "undo_label": undo_label,
            "redo_label": redo_label,
            "cached": telemetry is not None,
            "quarantined": quarantined,
            "error": self._last_errors.get((entry.project_id, entry.photo_id)),
            "urls": self._photo_urls(entry, state.edits, q_edge=q_edge, known_keys=known_keys),
        }

    def list_photos_payload(self, *, offset: int = 0, limit: int | None = None) -> list[dict[str, Any]]:
        proj = self._active_project
        if proj is None:
            return []
        start = max(0, int(offset))
        target_entries = proj.photos[start:] if limit is None else proj.photos[start : start + max(0, int(limit))]
        if not target_entries:
            return []
        key = (self.user_id, proj.project_id)
        store = self._state_store(proj.project_id)
        q_edge = self.settings.preview_quality_edge()
        meta_map = self._meta_store(proj.project_id).get_all()
        snaps = store.snapshot_photos_meta([e.photo_id for e in target_entries])
        known_keys = self.preview_cache.snapshot_keys("jpeg")
        bursts = assign_bursts(proj.photos, meta_map)
        out: list[dict[str, Any]] = []
        for entry in target_entries:
            row = self._photo_payload(
                entry,
                store,
                key,
                q_edge=q_edge,
                meta_override=meta_map.get(entry.photo_id) or {},
                snap=snaps.get(entry.photo_id),
                known_keys=known_keys,
            )
            if entry.photo_id in bursts:
                row["burst_id"] = bursts[entry.photo_id]
            out.append(row)
        return out

    # --- Job Creation & Dispatch ---

    def _make_job_spec(
        self,
        *,
        entry: PhotoEntry,
        kind: JobKind,
        lane: LaneName,
        edits: EditParams,
        photo_rev: int,
        session_epoch: int,
        quality_edge: int | None = None,
        roi: RoiSpec | None = None,
        tile: TileSpec | None = None,
        apply_crop: bool = True,
        fmt: str = "jpeg",
        fmt_quality: int | None = None,
        max_edge: int | None = None,
        artifact_path: Path | None = None,
        force_reanalyze: bool = False,
        export_id: str | None = None,
        export_mode: Literal["gpu", "cpu"] = "gpu",
        color_space: Literal["srgb", "display_p3", "adobe_rgb"] | None = None,
        metadata_options: ExportMetadataOptions | None = None,
    ) -> JobSpec:
        if fmt_quality is None:
            fmt_quality = _THUMB_FMT_QUALITY if kind == "thumb" else 92
        if kind == "original_preview":
            edits = neutral_edits_preserving_geometry(edits)
        elif kind in ("preview_uncropped", "tile"):
            apply_crop = False
        q_edge = quality_edge
        if q_edge is None:
            if kind == "thumb":
                q_edge = _THUMB_QUALITY_EDGE
            elif kind == "switching_preview":
                q_edge = 640
            elif kind == "roi" and roi is not None:
                q_edge = int(roi.max_edge)
            elif kind == "tile" and tile is not None:
                q_edge = int(tile.tile_size)
            else:
                q_edge = self.settings.preview_quality_edge()

        cache_key = self._job_cache_key(
            entry,
            kind,
            edits,
            quality_edge=q_edge,
            roi=roi,
            tile=tile,
            apply_crop=apply_crop,
            fmt=fmt,
            fmt_quality=fmt_quality,
        )
        if kind == "warm_base":
            dest_str = ""
        elif artifact_path is not None:
            dest_str = str(artifact_path)
        else:
            dest_str = str(self.preview_cache.path_for(cache_key, fmt=fmt))
        role = role_for_lane(lane)
        worker_epoch = max(1, self.supervisor.current_epoch((self.user_id, entry.project_id), role))
        return JobSpec(
            job_id=f"j_{uuid4().hex[:14]}",
            kind=kind,
            lane=lane,
            user_id=self.user_id,
            project_id=entry.project_id,
            photo_id=entry.photo_id,
            photo_name=entry.rel_name,
            source_path=entry.source_path,
            source_fp=entry.source_fp,
            cache_key=cache_key,
            artifact_path=dest_str,
            worker_epoch=worker_epoch,
            session_epoch=session_epoch,
            photo_rev=photo_rev,
            edits=edits.model_copy(deep=True),
            quality_edge=int(q_edge),
            roi=roi,
            tile=tile,
            apply_crop=bool(apply_crop),
            fmt=fmt,  # type: ignore[arg-type]
            fmt_quality=int(fmt_quality),
            max_edge=max_edge,
            force_reanalyze=force_reanalyze,
            export_id=export_id,
            export_mode=export_mode,
            color_space=color_space,
            metadata_options=metadata_options or ExportMetadataOptions(),
        )

    def _record_job_meta(self, spec: JobSpec) -> None:
        self._job_meta[spec.job_id] = {
            "fmt": spec.fmt,
            "kind": spec.kind,
            "project_id": spec.project_id,
            "role": role_for_lane(spec.lane),
            "lane": spec.lane,
            "photo_id": spec.photo_id,
            "cache_key": spec.cache_key,
            "apply_crop": spec.apply_crop,
            "force_reanalyze": spec.force_reanalyze,
            "export_id": spec.export_id,
        }

    def _sweep_cancelled_job_meta(self) -> None:
        for jid in list(self._job_meta):
            if self.queues.is_cancelled(jid):
                self._job_meta.pop(jid, None)
                self._send_retried.pop(jid, None)
                self._resolve_roi_cancelled(jid)

    def _cleanup_dropped_job_ids(self, job_ids: list[str]) -> None:
        for jid in job_ids:
            self._job_meta.pop(jid, None)
            self._send_retried.pop(jid, None)
            self._resolve_roi_cancelled(jid)

    async def _cleanup_enqueue_outcome(self, key: ProjectKey, role: WorkerRole, outcome: Any) -> None:
        self._cleanup_dropped_job_ids(outcome.superseded_pending_ids)
        self._cleanup_dropped_job_ids(outcome.stale_in_flight_ids)
        for stale_id in outcome.stale_in_flight_ids:
            await self.supervisor.kill_job(key, role, stale_id)

    def _unlink_stale_preview_artifact(self, result: JobResult, fmt: str) -> None:
        if result.status != "done" or result.kind == "export" or not result.artifact_path:
            return
        try:
            target = Path(result.artifact_path).resolve()
            if target.parent == self.preview_cache.root.resolve() and not self.preview_cache.exists(result.cache_key, fmt=fmt):
                target.unlink(missing_ok=True)
        except OSError:
            pass

    async def _abort_spec(
        self,
        key: ProjectKey,
        spec: JobSpec,
        *,
        error: str,
        status: str = "failed",
    ) -> None:
        self._job_meta.pop(spec.job_id, None)
        self._send_retried.pop(spec.job_id, None)
        self._resolve_roi_cancelled(spec.job_id)
        if spec.kind == "warm_base":
            return
        safe_err = _sanitize_error_message(error)
        if spec.kind == "export" and spec.export_id:
            await self._finish_export_item(key, spec.export_id, spec.job_id, status=status, error=safe_err)
        event = "job_cancelled" if status == "cancelled" else "job_failed"
        if status == "failed":
            self._last_errors[(key[1], spec.photo_id)] = safe_err
        self._emit_project(
            key,
            event,
            {
                "job_id": spec.job_id,
                "photo_id": spec.photo_id,
                "kind": spec.kind,
                "lane": spec.lane,
                "photo_rev": spec.photo_rev,
                "error": safe_err,
            },
        )

    async def _submit_job(
        self,
        key: ProjectKey,
        spec: JobSpec,
        *,
        front: bool = False,
        silent_backpressure: bool = False,
    ) -> str | None:
        try:
            outcome = self.queues.enqueue(key, spec, front=front)
        except QueueBackpressureError as exc:
            if not silent_backpressure:
                self._backpressure_active[key] = True
                self._emit_project(
                    key,
                    "backpressure",
                    {
                        "lane": exc.lane,
                        "depth": exc.depth,
                        "limit": exc.limit,
                        "active": True,
                        "paused": True,
                        "message": str(exc),
                    },
                )
            return None

        self._record_job_meta(spec)
        # Resolve superseded ROI waiters and clear metadata immediately so old HTTP requests return 204.
        for sup_id in outcome.superseded_pending_ids:
            sup_meta = self._job_meta.pop(sup_id, None)
            self._send_retried.pop(sup_id, None)
            self._resolve_roi_cancelled(sup_id)
            if not (sup_meta and sup_meta.get("kind") == "warm_base"):
                self._emit_project(
                    key,
                    "job_cancelled",
                    {"job_id": sup_id, "photo_id": spec.photo_id, "lane": spec.lane, "reason": "superseded"},
                )
        for stale_id in outcome.stale_in_flight_ids:
            stale_meta = self._job_meta.pop(stale_id, None)
            self._send_retried.pop(stale_id, None)
            self._resolve_roi_cancelled(stale_id)
            await self.supervisor.kill_job(key, role_for_lane(spec.lane), stale_id)
            if not (stale_meta and stale_meta.get("kind") == "warm_base"):
                self._emit_project(
                    key,
                    "job_cancelled",
                    {"job_id": stale_id, "photo_id": spec.photo_id, "lane": spec.lane, "reason": "superseded"},
                )

        if outcome.preempted_same_photo_warm and not self.queues.is_backpressured(key, "prep"):
            warm_pid = outcome.preempted_same_photo_warm
            proj = self._opened_projects.get(key[1])
            if proj is None and self._active_project is not None and self._active_project.project_id == key[1]:
                proj = self._active_project
            entry = proj.by_id.get(warm_pid) if proj is not None else None
            if entry is not None:
                store = self._state_store(key[1])
                if not store.is_quarantined(warm_pid):
                    warm_spec = self._make_job_spec(
                        entry=entry,
                        kind="warm_base",
                        lane="prep",
                        edits=store.snapshot_edits(warm_pid),
                        photo_rev=store.get_photo_rev(warm_pid),
                        session_epoch=spec.session_epoch,
                        apply_crop=False,
                    )
                    try:
                        warm_outcome = self.queues.enqueue(key, warm_spec, front=True)
                        self._record_job_meta(warm_spec)
                        await self._cleanup_enqueue_outcome(key, "live", warm_outcome)
                    except QueueBackpressureError:
                        pass

        self._schedule_dispatch(key, role_for_lane(spec.lane))
        return spec.job_id

    def _enqueue_project_thumbs(self, proj: OpenedProject, key: ProjectKey, *, max_jobs: int = 200) -> int:
        store = self._state_store(proj.project_id)
        session_epoch = self.sessions.session_epoch(key)
        count = 0
        for entry in proj.photos[:max_jobs]:
            if store.is_quarantined(entry.photo_id):
                continue
            edits = store.snapshot_edits(entry.photo_id)
            ck = self._job_cache_key(entry, "thumb", edits, quality_edge=_THUMB_QUALITY_EDGE)
            if self.preview_cache.exists(ck):
                continue
            rev = store.get_photo_rev(entry.photo_id)
            spec = self._make_job_spec(
                entry=entry,
                kind="thumb",
                lane="thumb",
                edits=edits,
                photo_rev=rev,
                session_epoch=session_epoch,
                quality_edge=_THUMB_QUALITY_EDGE,
            )
            try:
                outcome = self.queues.enqueue(key, spec)
                self._record_job_meta(spec)
                self._cleanup_dropped_job_ids(outcome.superseded_pending_ids)
                self._cleanup_dropped_job_ids(outcome.stale_in_flight_ids)
                for stale_id in outcome.stale_in_flight_ids:
                    try:
                        asyncio.get_running_loop().create_task(self.supervisor.kill_job(key, "live", stale_id))
                    except RuntimeError:
                        pass
                count += 1
            except QueueBackpressureError:
                break
        if count > 0:
            self._schedule_dispatch(key, "live")
        return count

    async def warm_thumb_window(self, photo_ids: list[str], *, max_jobs: int = 240) -> dict[str, Any]:
        """Queue uncached thumbnails strictly for the visible + overscan window."""
        proj, key, store = self._require_project()
        session_epoch = self.sessions.session_epoch(key)
        self._warm_window_gen += 1
        my_gen = self._warm_window_gen
        cap = max(1, min(256, int(max_jobs)))
        ordered_unique: list[str] = []
        seen: set[str] = set()
        for raw_id in photo_ids:
            pid = str(raw_id or "").strip()
            if not pid or pid in seen or pid not in proj.by_id:
                continue
            seen.add(pid)
            ordered_unique.append(pid)
            if len(ordered_unique) >= cap:
                break

        keep_set = set(ordered_unique)
        dropped = self.queues.prune_pending_thumbs(key, keep_set)
        for dspec in dropped:
            self._job_meta.pop(dspec.job_id, None)
            self._send_retried.pop(dspec.job_id, None)

        def _find_uncached() -> list[tuple[PhotoEntry, EditParams, int]]:
            todo: list[tuple[PhotoEntry, EditParams, int]] = []
            for pid in ordered_unique:
                if store.is_quarantined(pid):
                    continue
                entry = proj.by_id[pid]
                edits = store.snapshot_edits(pid)
                ck = self._job_cache_key(entry, "thumb", edits, quality_edge=_THUMB_QUALITY_EDGE)
                if self.preview_cache.exists(ck):
                    continue
                todo.append((entry, edits, store.get_photo_rev(pid)))
            return todo

        uncached = await asyncio.to_thread(_find_uncached)
        queued = 0
        for entry, edits, rev in uncached:
            if my_gen != self._warm_window_gen or self._active_project is not proj:
                break
            spec = self._make_job_spec(
                entry=entry,
                kind="thumb",
                lane="thumb",
                edits=edits,
                photo_rev=rev,
                session_epoch=session_epoch,
                quality_edge=_THUMB_QUALITY_EDGE,
            )
            try:
                outcome = self.queues.enqueue(key, spec)
                self._record_job_meta(spec)
                await self._cleanup_enqueue_outcome(key, "live", outcome)
                queued += 1
            except QueueBackpressureError:
                break
        if queued > 0 and self._active_project is proj:
            self._schedule_dispatch(key, "live")
        return {
            "project_id": proj.project_id,
            "requested": len(ordered_unique),
            "queued_thumbs": queued,
            "pruned_thumbs": len(dropped),
        }

    async def warm_project(self) -> dict[str, Any]:
        proj, key, store = self._require_project()
        session_epoch = self.sessions.session_epoch(key)
        thumbs = self._enqueue_project_thumbs(proj, key, max_jobs=len(proj.photos))
        preps = 0
        for entry in proj.photos:
            if store.is_quarantined(entry.photo_id):
                continue
            edits = store.snapshot_edits(entry.photo_id)
            pv_ck = self._job_cache_key(entry, "preview", edits, apply_crop=True)
            if store.load_telemetry(entry.photo_id) is None or not self.preview_cache.exists(pv_ck):
                spec = self._make_job_spec(
                    entry=entry,
                    kind="preview",
                    lane="prep",
                    edits=edits,
                    photo_rev=store.get_photo_rev(entry.photo_id),
                    session_epoch=session_epoch,
                    apply_crop=True,
                )
                try:
                    outcome = self.queues.enqueue(key, spec)
                    self._record_job_meta(spec)
                    await self._cleanup_enqueue_outcome(key, "live", outcome)
                    preps += 1
                except QueueBackpressureError:
                    break
        if preps > 0:
            self._schedule_dispatch(key, "live")
        return {"project_id": proj.project_id, "queued_thumbs": thumbs, "queued_prep": preps}

    async def warm_photo_base(self, photo_id: str) -> dict[str, Any]:
        _, key, store, entry = self._require_photo(photo_id)
        if store.is_quarantined(photo_id):
            return {"status": "skipped", "reason": "quarantined"}
        edits = store.snapshot_edits(photo_id)
        rev = store.get_photo_rev(photo_id)
        session_epoch = self.sessions.session_epoch(key)
        spec = self._make_job_spec(
            entry=entry,
            kind="warm_base",
            lane="prep",
            edits=edits,
            photo_rev=rev,
            session_epoch=session_epoch,
            apply_crop=False,
        )
        try:
            job_id = await self._submit_job(key, spec, front=True, silent_backpressure=True)
        except QueueBackpressureError:
            return {"status": "skipped", "reason": "busy"}
        if job_id is None:
            return {"status": "skipped", "reason": "busy"}
        return {"status": "queued", "job_id": job_id}

    def _schedule_dispatch(self, key: ProjectKey, role: WorkerRole) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._dispatch_loop(key, role))
        except RuntimeError:
            pass

    def _schedule_dispatch_retry(self, key: ProjectKey, role: WorkerRole, delay_s: float) -> None:
        if self._shutting_down:
            return
        slot = (key, role)
        existing = self._dispatch_retry_tasks.get(slot)
        if existing is not None and not existing.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _retry() -> None:
            try:
                await asyncio.sleep(delay_s)
                if not self._shutting_down and self.queues.pending_count(key, role) > 0:
                    self._schedule_dispatch(key, role)
            except asyncio.CancelledError:
                return
            finally:
                if self._dispatch_retry_tasks.get(slot) is task:
                    self._dispatch_retry_tasks.pop(slot, None)

        task = loop.create_task(_retry(), name=f"dispatch-retry-{role}-{key[1]}")
        self._dispatch_retry_tasks[slot] = task

    async def _handle_dispatch_worker_error(
        self, key: ProjectKey, role: WorkerRole, spec: JobSpec, exc: Exception
    ) -> None:
        self.queues.complete_job(key, spec.job_id)
        if spec.job_id in self._job_meta:
            await self._abort_spec(key, spec, error=str(exc), status="failed")
        if self.queues.pending_count(key, role) <= 0:
            self._dispatch_failures.pop((key, role), None)
            return
        failures = self._dispatch_failures.get((key, role), 0) + 1
        self._dispatch_failures[(key, role)] = failures
        if self._shutting_down or failures >= 3:
            self._dispatch_failures.pop((key, role), None)
            await self._on_worker_failed(key, role, str(exc))
            return
        self._schedule_dispatch_retry(key, role, 0.5 * (2 ** (failures - 1)))

    async def _dispatch_loop(self, key: ProjectKey, role: WorkerRole) -> None:
        lock = self._dispatch_locks.setdefault((key, role), asyncio.Lock())
        if lock.locked():
            return
        async with lock:
            while True:
                dropped: list[str] = []
                spec = self.queues.pop_next_for_role(key, role, dropped_out=dropped)
                if dropped:
                    self._cleanup_dropped_job_ids(dropped)
                if spec is None:
                    self._dispatch_failures.pop((key, role), None)
                    if self._backpressure_active.get(key) and self.queues.pending_count(key, role) == 0:
                        self._backpressure_active[key] = False
                        self._emit_project(
                            key,
                            "backpressure",
                            {
                                "lane": "interactive" if role == "live" else "export",
                                "active": False,
                                "paused": False,
                                "depth": 0,
                                "limit": 0,
                                "message": "Queue drained",
                            },
                        )
                    break
                # Stamp actual worker epoch once ensured (inside send_job we send handle.worker_epoch).
                try:
                    handle = await self.supervisor.ensure_worker(key, role, session_epoch=spec.session_epoch)
                except Exception as exc:
                    await self._handle_dispatch_worker_error(key, role, spec, exc)
                    break
                if self.queues.is_cancelled(spec.job_id):
                    self.queues.complete_job(key, spec.job_id)
                    self._job_meta.pop(spec.job_id, None)
                    self._send_retried.pop(spec.job_id, None)
                    self._resolve_roi_cancelled(spec.job_id)
                    continue
                patched = self.queues.update_in_flight_epoch(key, spec.job_id, handle.worker_epoch) or spec.model_copy(
                    update={"worker_epoch": handle.worker_epoch}
                )
                try:
                    ok = await self.supervisor.send_job(key, role, patched)
                except Exception as exc:
                    await self._handle_dispatch_worker_error(key, role, patched, exc)
                    break
                if not ok:
                    still_in_flight = self.queues.complete_job(key, patched.job_id)
                    if still_in_flight is not None and not self.queues.is_cancelled(patched.job_id):
                        if patched.job_id not in self._send_retried:
                            self._send_retried[patched.job_id] = None
                            while len(self._send_retried) > 512:
                                self._send_retried.popitem(last=False)
                            try:
                                retry_outcome = self.queues.enqueue(key, patched, front=True)
                                await self._cleanup_enqueue_outcome(key, role, retry_outcome)
                                self._schedule_dispatch(key, role)
                            except QueueBackpressureError:
                                await self._abort_spec(key, patched, error="Worker send failed (queue full)", status="failed")
                        else:
                            await self._abort_spec(key, patched, error="Worker send failed", status="failed")
                    break
                self._dispatch_failures.pop((key, role), None)
                self._send_retried.pop(patched.job_id, None)

    async def _kill_specs(self, key: ProjectKey, specs: list[JobSpec]) -> None:
        for spec in specs:
            await self.supervisor.kill_job(key, role_for_lane(spec.lane), spec.job_id)

    # --- Result Collector & Crash Recovery ---

    async def _on_worker_result(self, key: ProjectKey, _role: WorkerRole, result: JobResult) -> None:
        project_id = key[1]
        if result.status == "progress":
            if result.kind == "warm_base":
                return
            if result.kind == "export" and result.export_id:
                if not self.queues.is_cancelled(result.job_id):
                    self._update_export_item(result.export_id, result.job_id, status="running", progress=result.progress, message=result.message)
                    batch = self._exports.get(result.export_id)
                    if batch:
                        self._emit_project(key, "export_progress", batch.summary())
            elif not self.queues.is_cancelled(result.job_id):
                self._emit_project(
                    key,
                    "render_progress",
                    {
                        "job_id": result.job_id,
                        "photo_id": result.photo_id,
                        "kind": result.kind,
                        "lane": result.lane,
                        "progress": result.progress,
                        "message": result.message,
                    },
                )
            return

        self.queues.complete_job(key, result.job_id)
        meta = self._job_meta.pop(result.job_id, {})
        self._send_retried.pop(result.job_id, None)
        if result.kind == "warm_base":
            if result.status == "done":
                self.queues.clear_suspect_solo(key, result.photo_id)
            self._schedule_dispatch(key, role_for_lane(result.lane))
            return
        fmt = str(meta.get("fmt") or "jpeg")

        if result.status == "cancelled" or self.queues.is_cancelled(result.job_id):
            self._resolve_roi_cancelled(result.job_id)
            self._unlink_stale_preview_artifact(result, fmt)
            if result.kind == "export" and result.export_id:
                await self._finish_export_item(key, result.export_id, result.job_id, status="cancelled", error="Cancelled")
            self._emit_project(
                key,
                "job_cancelled",
                {
                    "job_id": result.job_id,
                    "photo_id": result.photo_id,
                    "kind": result.kind,
                    "lane": result.lane,
                    "photo_rev": result.photo_rev,
                },
            )
            self._schedule_dispatch(key, role_for_lane(result.lane))
            return

        live_ep = self.supervisor.current_epoch(key, "live")
        export_ep = self.supervisor.current_epoch(key, "export")
        sess_ep = self.sessions.session_epoch(key)
        if self.queues.is_stale_result(key, result, live_epoch=live_ep, export_epoch=export_ep, session_epoch=sess_ep):
            self._resolve_roi_cancelled(result.job_id)
            self._unlink_stale_preview_artifact(result, fmt)
            self._schedule_dispatch(key, role_for_lane(result.lane))
            return

        store = self._state_store(project_id)
        accepted_telemetry: SceneTelemetry | None = None
        if result.telemetry is not None and result.kind != "thumb":
            existing_tel = store.load_telemetry(result.photo_id)
            new_area = max(0, result.telemetry.width) * max(0, result.telemetry.height)
            old_area = (
                max(0, existing_tel.width) * max(0, existing_tel.height)
                if existing_tel is not None
                else 0
            )
            if existing_tel is None or bool(meta.get("force_reanalyze")) or new_area >= old_area:
                accepted_telemetry = result.telemetry
                try:
                    await asyncio.to_thread(store.save_telemetry, result.photo_id, result.telemetry)
                    await asyncio.to_thread(self._meta_store(project_id).overlay_telemetry, result.photo_id, result.telemetry)
                except Exception as exc:
                    logger.warning("Failed saving telemetry for %s: %s", result.photo_id, exc)

        if result.status == "failed":
            safe_err = _sanitize_error_message(result.error or "Render failed")
            self._last_errors[(project_id, result.photo_id)] = safe_err
            sanitized_result = result.model_copy(update={"error": safe_err})
            self._resolve_roi_result(result.job_id, sanitized_result)
            if result.kind == "export" and result.export_id:
                await self._finish_export_item(key, result.export_id, result.job_id, status="failed", error=safe_err)
            self._emit_project(
                key,
                "job_failed",
                {
                    "job_id": result.job_id,
                    "photo_id": result.photo_id,
                    "kind": result.kind,
                    "lane": result.lane,
                    "photo_rev": result.photo_rev,
                    "error": safe_err,
                    "quarantined": store.is_quarantined(result.photo_id),
                },
            )
            self._schedule_dispatch(key, role_for_lane(result.lane))
            return

        # status == "done"
        self._last_errors.pop((project_id, result.photo_id), None)
        self.queues.clear_suspect_solo(key, result.photo_id)
        if result.kind == "export":
            out_path = result.artifact_path or ""
            out_name = Path(out_path).name if out_path else ""
            if out_path:
                batch_obj = self._exports.get(result.export_id) if result.export_id else None
                try:
                    await asyncio.to_thread(
                        store.record_exported_file,
                        result.photo_id,
                        out_name,
                        full_path=out_path,
                        fmt=batch_obj.format if batch_obj else fmt,
                        color_space=batch_obj.color_space if batch_obj else "srgb",
                        photo_rev=result.photo_rev,
                    )
                    proj_obj = self._opened_projects.get(project_id)
                except Exception as exc:
                    logger.warning("Failed recording exported file for %s: %s", result.photo_id, exc)
                await asyncio.to_thread(
                    self.export_store.record_export,
                    result.job_id,
                    {
                        "export_id": result.export_id,
                        "job_id": result.job_id,
                        "photo_id": result.photo_id,
                        "path": out_path,
                        "exported_name": out_name,
                        "size_bytes": result.size_bytes,
                        "width": result.width,
                        "height": result.height,
                        "elapsed_ms": result.elapsed_ms,
                    },
                    persist=not bool(result.export_id),
                )
            if result.export_id:
                await self._finish_export_item(
                    key,
                    result.export_id,
                    result.job_id,
                    status="done",
                    exported_file=out_name,
                    size_bytes=result.size_bytes,
                    width=result.width,
                    height=result.height,
                    elapsed_ms=result.elapsed_ms,
                )
            self._schedule_dispatch(key, role_for_lane(result.lane))
            return

        if result.kind != "decode_info" and result.artifact_path:
            try:
                self.preview_cache.register(
                    result.cache_key,
                    Path(result.artifact_path),
                    result.size_bytes,
                    fmt=fmt,
                    project_id=project_id,
                )
            except Exception as exc:
                logger.warning("PreviewCache register failed for %s: %s", result.cache_key, exc)

        if result.kind == "roi":
            self._resolve_roi_result(result.job_id, result)
            self._schedule_dispatch(key, "live")
            return

        if result.kind == "tile":
            if result.actual_roi_box is not None:
                self._record_tile_box(result.cache_key, result.actual_roi_box)
            self._resolve_roi_result(result.job_id, result)
            self._schedule_dispatch(key, role_for_lane(result.lane))
            return

        if result.kind == "preview" and result.elapsed_ms > 0:
            try:
                await asyncio.to_thread(store.set_last_render_ms, result.photo_id, result.elapsed_ms)
            except Exception as exc:
                logger.warning("Failed recording last render time for %s: %s", result.photo_id, exc)

        if result.kind == "original_preview":
            url_key = "original" if meta.get("apply_crop", True) else "original_uncropped"
        else:
            url_key = next((k for k, jk in _MEDIA_KIND_TO_JOB.items() if jk == result.kind), result.kind)
        urls_patch = (
            {url_key: f"/api/media/{result.cache_key}"}
            if result.kind != "decode_info" and result.cache_key
            else {}
        )
        self._emit_project(
            key,
            "render_done",
            {
                "job_id": result.job_id,
                "photo_id": result.photo_id,
                "kind": result.kind,
                "lane": result.lane,
                "photo_rev": result.photo_rev,
                "cache_key": result.cache_key,
                "media_url": f"/api/media/{result.cache_key}" if result.kind != "decode_info" else "",
                "urls": urls_patch,
                "width": result.width,
                "height": result.height,
                "elapsed_ms": result.elapsed_ms,
                "telemetry": accepted_telemetry.model_dump() if accepted_telemetry is not None else None,
                "recommended_nr": _recommended_nr_payload(accepted_telemetry),
            },
        )
        self._schedule_dispatch(key, role_for_lane(result.lane))

    async def _on_worker_recovered(
        self,
        key: ProjectKey,
        role: WorkerRole,
        old_epoch: int,
        new_epoch: int,
        exit_code: int | None,
        decision: CrashDecision,
    ) -> None:
        store = self._state_store(key[1])
        self._emit_project(
            key,
            "worker_recovered",
            {
                "role": role,
                "old_worker_epoch": old_epoch,
                "worker_epoch": new_epoch,
                "exit_code": exit_code,
                "loader_clear": True,
            },
        )
        quarantined_pids: set[str] = set()
        for spec in decision.quarantined:
            self._job_meta.pop(spec.job_id, None)
            self._send_retried.pop(spec.job_id, None)
            quar_err = f"Quarantined after repeated {role} worker crashes (rc={exit_code})"
            self._resolve_roi_cancelled(spec.job_id)
            if spec.kind == "export" and spec.export_id:
                await self._finish_export_item(key, spec.export_id, spec.job_id, status="failed", error="Photo quarantined after repeated crashes")
            if spec.photo_id not in quarantined_pids:
                quarantined_pids.add(spec.photo_id)
                store.quarantine_photo(spec.photo_id, reason=quar_err)
                self._last_errors[(key[1], spec.photo_id)] = quar_err
                q_kill = self.queues.cancel_photo_jobs(
                    key, spec.photo_id, lanes=("interactive", "prep", "thumb", "export")
                )
                await self._kill_specs(key, q_kill)
                for batch in list(self._exports.values()):
                    if batch.project_id == key[1] and batch.status == "running":
                        for ejid, eitem in list(batch.items.items()):
                            if eitem.get("photo_id") == spec.photo_id and eitem["status"] in ("queued", "running"):
                                await self._finish_export_item(
                                    key,
                                    batch.export_id,
                                    ejid,
                                    status="failed",
                                    error="Photo quarantined after repeated crashes",
                                )
                self.queues.clear_suspect_solo(key, spec.photo_id)
                self._sweep_cancelled_job_meta()
                self._emit_project(
                    key,
                    "photo_quarantined",
                    {
                        "photo_id": spec.photo_id,
                        "name": spec.photo_name,
                        "job_id": spec.job_id,
                        "kind": spec.kind,
                        "lane": spec.lane,
                        "reason": "Repeated worker crash",
                        "error": quar_err,
                    },
                )
            self._emit_project(
                key,
                "job_failed",
                {
                    "photo_id": spec.photo_id,
                    "job_id": spec.job_id,
                    "kind": spec.kind,
                    "lane": spec.lane,
                    "error": "Photo quarantined after repeated crashes",
                    "quarantined": True,
                },
            )
        if decision.rerun_solo:
            self.queues.mark_suspect_solo(key, [s.photo_id for s in decision.rerun_solo])
            for spec in decision.rerun_solo:
                try:
                    rerun_outcome = self.queues.enqueue(key, spec.model_copy(update={"worker_epoch": new_epoch}), front=True)
                    await self._cleanup_enqueue_outcome(key, role_for_lane(spec.lane), rerun_outcome)
                except QueueBackpressureError:
                    await self._abort_spec(key, spec, error="Queue full during crash recovery", status="failed")
        self._schedule_dispatch(key, role)

    async def _on_worker_failed(self, key: ProjectKey, role: WorkerRole, message: str) -> None:
        safe_msg = _sanitize_error_message(message)
        project_id = key[1]
        aborted_ids: set[str] = set()
        for spec in self.queues.clear_worker_in_flight(key, role) + self.queues.drain_role_pending(key, role):
            self.queues.cancel_job(spec.job_id)
            aborted_ids.add(spec.job_id)
            await self._abort_spec(key, spec, error=safe_msg, status="failed")
        # Also clean up any orphaned in-flight jobs previously cleared by supervisor crash handling.
        for jid, meta in list(self._job_meta.items()):
            if jid in aborted_ids:
                continue
            if meta.get("project_id") == project_id and meta.get("role") == role:
                self._job_meta.pop(jid, None)
                self._send_retried.pop(jid, None)
                self.queues.cancel_job(jid)
                self._resolve_roi_cancelled(jid)
                export_id = meta.get("export_id")
                if meta.get("kind") == "export" and export_id:
                    await self._finish_export_item(key, str(export_id), jid, status="failed", error=safe_msg)
        self._emit_project(
            key,
            "job_failed",
            {"role": role, "lane": "export" if role == "export" else "interactive", "error": safe_msg, "fatal": True},
        )

    def _record_tile_box(self, cache_key: str, box: tuple[float, float, float, float]) -> None:
        self._tile_boxes[cache_key] = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        self._tile_boxes.move_to_end(cache_key)
        while len(self._tile_boxes) > _MAX_TILE_BOXES:
            self._tile_boxes.popitem(last=False)

    def _resolve_roi_cancelled(self, job_id: str) -> None:
        fut = self._roi_waiters.pop(job_id, None)
        if fut is not None and not fut.done():
            fut.set_result(None)

    def _resolve_roi_result(self, job_id: str, result: JobResult) -> None:
        fut = self._roi_waiters.pop(job_id, None)
        if fut is not None and not fut.done():
            fut.set_result(result)

    # --- Photo Actions ---

    async def get_photo_info(self, photo_id: str, *, dispatch_jobs: bool = True) -> dict[str, Any]:
        proj, key, store, entry = self._require_photo(photo_id)
        payload = self._photo_payload(entry, store, key)
        if not dispatch_jobs or store.is_quarantined(photo_id):
            return payload

        # Prioritize active photo: drop/kill stale interactive renders belonging to other photos.
        dropped_ids, to_kill = self.queues.focus_interactive_photo(key, photo_id)
        for did in dropped_ids:
            self._job_meta.pop(did, None)
            self._send_retried.pop(did, None)
            self._resolve_roi_cancelled(did)
        for spec in to_kill:
            self._job_meta.pop(spec.job_id, None)
            self._send_retried.pop(spec.job_id, None)
            self._resolve_roi_cancelled(spec.job_id)
        if to_kill:
            await self._kill_specs(key, to_kill)

        session_epoch = self.sessions.session_epoch(key)
        edits = store.snapshot_edits(photo_id)
        rev = store.get_photo_rev(photo_id)
        preview_ck = self._job_cache_key(entry, "preview", edits, apply_crop=True)
        has_preview = self.preview_cache.exists(preview_ck)
        if not has_preview:
            spec = self._make_job_spec(
                entry=entry,
                kind="preview",
                lane="interactive",
                edits=edits,
                photo_rev=rev,
                session_epoch=session_epoch,
                apply_crop=True,
            )
            await self._submit_job(key, spec)
        elif payload["telemetry"] is None:
            spec = self._make_job_spec(
                entry=entry, kind="decode_info", lane="prep", edits=edits, photo_rev=rev, session_epoch=session_epoch
            )
            await self._submit_job(key, spec)
        orig_ck = self._job_cache_key(entry, "original_preview", edits, apply_crop=True)
        if not self.preview_cache.exists(orig_ck):
            spec = self._make_job_spec(
                entry=entry,
                kind="original_preview",
                lane="prep",
                edits=neutral_edits_preserving_geometry(edits),
                photo_rev=rev,
                session_epoch=session_epoch,
                apply_crop=True,
            )
            await self._submit_job(key, spec)
        thumb_ck = self._job_cache_key(entry, "thumb", edits, quality_edge=_THUMB_QUALITY_EDGE)
        if not self.preview_cache.exists(thumb_ck):
            spec = self._make_job_spec(
                entry=entry, kind="thumb", lane="thumb", edits=edits, photo_rev=rev, session_epoch=session_epoch, quality_edge=_THUMB_QUALITY_EDGE
            )
            await self._submit_job(key, spec)
        return payload

    async def apply_edit(self, photo_id: str, mutation: EditMutation) -> dict[str, Any]:
        proj, key, store, entry = self._require_photo(photo_id)
        session_epoch = self.sessions.require_active(key, mutation.session_token)
        self.sessions.begin_client_seq(key, mutation.client_seq)
        seq_ok = False
        had_batch_redo = store.has_batch_redo()
        try:
            state, photo_rev, applied = await asyncio.to_thread(
                store.apply_edit,
                photo_id,
                mutation.edits,
                client_seq=mutation.client_seq,
                gesture_id=mutation.gesture_id,
                commit_gesture=mutation.commit_gesture,
            )
            seq_ok = True
        finally:
            self.sessions.end_client_seq(key, mutation.client_seq, succeeded=seq_ok)
        self.queues.sync_photo_rev(key, photo_id, photo_rev)
        can_undo, can_redo = store.can_undo_redo(photo_id)
        undo_label, redo_label = store.undo_redo_labels(photo_id)
        urls = self._photo_urls(entry, state.edits)
        if not applied:
            return {
                "state": _mask_exported_state(state),
                "photo_rev": photo_rev,
                "ignored_stale": True,
                "can_undo": can_undo,
                "can_redo": can_redo,
                "undo_label": undo_label,
                "redo_label": redo_label,
                "urls": urls,
                "job_id": None,
            }

        ck = self._job_cache_key(entry, "preview", state.edits)
        job_id: str | None = None
        if self.preview_cache.exists(ck):
            stale_specs = self.queues.cancel_photo_jobs(
                key,
                photo_id,
                lanes=("interactive", "prep"),
                kinds=frozenset({"preview", "roi", "tile"}),
            )
            await self._kill_specs(key, stale_specs)
            self._sweep_cancelled_job_meta()
            urls["edited"] = f"/api/media/{ck}"
            self._emit_project(
                key,
                "render_done",
                {
                    "photo_id": photo_id,
                    "kind": "preview",
                    "lane": "interactive",
                    "photo_rev": photo_rev,
                    "cache_key": ck,
                    "media_url": f"/api/media/{ck}",
                    "urls": {"edited": f"/api/media/{ck}"},
                    "elapsed_ms": 0.0,
                    "cache_hit": True,
                },
            )
        elif mutation.defer_preview:
            stale_specs = self.queues.cancel_photo_jobs(
                key,
                photo_id,
                lanes=("interactive", "prep"),
                kinds=frozenset({"preview"}),
            )
            stale_ids = {s.job_id for s in stale_specs}
            for jid, meta in list(self._job_meta.items()):
                if (
                    meta.get("project_id") == entry.project_id
                    and meta.get("photo_id") == photo_id
                    and meta.get("kind") == "preview"
                    and jid not in stale_ids
                    and self.queues.is_cancelled(jid)
                ):
                    self._emit_project(
                        key,
                        "job_cancelled",
                        {
                            "job_id": jid,
                            "photo_id": photo_id,
                            "kind": "preview",
                            "lane": meta.get("lane", "interactive"),
                            "reason": "superseded",
                        },
                    )
            await self._kill_specs(key, stale_specs)
            self._sweep_cancelled_job_meta()
        elif not store.is_quarantined(photo_id):
            spec = self._make_job_spec(
                entry=entry,
                kind="preview",
                lane="interactive",
                edits=state.edits,
                photo_rev=photo_rev,
                session_epoch=session_epoch,
            )
            job_id = await self._submit_job(key, spec)

        if mutation.commit_gesture and not mutation.defer_preview and not store.is_quarantined(photo_id):
            thumb_ck = self._job_cache_key(entry, "thumb", state.edits, quality_edge=_THUMB_QUALITY_EDGE)
            if not self.preview_cache.exists(thumb_ck):
                thumb_spec = self._make_job_spec(
                    entry=entry,
                    kind="thumb",
                    lane="thumb",
                    edits=state.edits,
                    photo_rev=photo_rev,
                    session_epoch=session_epoch,
                    quality_edge=_THUMB_QUALITY_EDGE,
                )
                await self._submit_job(key, thumb_spec)
            orig_ck = self._job_cache_key(entry, "original_preview", state.edits, apply_crop=True)
            if not self.preview_cache.exists(orig_ck):
                orig_spec = self._make_job_spec(
                    entry=entry,
                    kind="original_preview",
                    lane="prep",
                    edits=neutral_edits_preserving_geometry(state.edits),
                    photo_rev=photo_rev,
                    session_epoch=session_epoch,
                    apply_crop=True,
                )
                await self._submit_job(key, orig_spec)

        resp: dict[str, Any] = {
            "state": _mask_exported_state(state),
            "photo_rev": photo_rev,
            "ignored_stale": False,
            "can_undo": can_undo,
            "can_redo": can_redo,
            "undo_label": undo_label,
            "redo_label": redo_label,
            "urls": urls,
            "job_id": job_id,
        }
        if had_batch_redo and not store.has_batch_redo():
            resp["history_updates"] = store.history_meta_map([e.photo_id for e in proj.photos])
        return resp

    async def _finish_history_step(
        self,
        key: ProjectKey,
        entry: PhotoEntry,
        store: ProjectStateStore,
        state: PhotoState,
        photo_rev: int,
        can_undo: bool,
        can_redo: bool,
        session_epoch: int,
        client_seq: int,
        *,
        record_seq: bool = True,
    ) -> dict[str, Any]:
        if record_seq:
            self.sessions.record_client_seq(key, client_seq)
        self.queues.sync_photo_rev(key, entry.photo_id, photo_rev)
        urls = self._photo_urls(entry, state.edits)
        ck = self._job_cache_key(entry, "preview", state.edits)
        job_id: str | None = None
        if self.preview_cache.exists(ck):
            stale_specs = self.queues.cancel_photo_jobs(
                key,
                entry.photo_id,
                lanes=("interactive", "prep"),
                kinds=frozenset({"preview", "roi", "tile"}),
            )
            await self._kill_specs(key, stale_specs)
            self._sweep_cancelled_job_meta()
            urls["edited"] = f"/api/media/{ck}"
            self._emit_project(
                key,
                "render_done",
                {
                    "photo_id": entry.photo_id,
                    "kind": "preview",
                    "lane": "interactive",
                    "photo_rev": photo_rev,
                    "cache_key": ck,
                    "media_url": f"/api/media/{ck}",
                    "urls": {"edited": f"/api/media/{ck}"},
                    "elapsed_ms": 0.0,
                    "cache_hit": True,
                },
            )
        elif not store.is_quarantined(entry.photo_id):
            spec = self._make_job_spec(
                entry=entry,
                kind="preview",
                lane="interactive",
                edits=state.edits,
                photo_rev=photo_rev,
                session_epoch=session_epoch,
            )
            job_id = await self._submit_job(key, spec)
        undo_label, redo_label = store.undo_redo_labels(entry.photo_id)
        return {
            "state": _mask_exported_state(state),
            "photo_rev": photo_rev,
            "can_undo": can_undo,
            "can_redo": can_redo,
            "undo_label": undo_label,
            "redo_label": redo_label,
            "urls": urls,
            "job_id": job_id,
        }

    async def _run_history_step(
        self,
        photo_id: str,
        *,
        is_undo: bool,
        session_token: str = "",
        client_seq: int = 0,
        scope: Literal["develop", "library"] = "develop",
    ) -> dict[str, Any]:
        proj, key, store, entry = self._require_photo(photo_id)
        session_epoch = self.sessions.require_active(key, session_token)
        if scope == "library":
            step = await asyncio.to_thread(
                store.undo_step if is_undo else store.redo_step,
                photo_id,
                client_seq=0,
                scope="library",
            )
            cull_hist = store.cull_undo_redo_meta()
            updated = [
                {
                    "photo_id": pid,
                    "name": proj.by_id[pid].rel_name,
                    "photo_rev": prev_rev,
                    "state": _mask_exported_state(pstate),
                }
                for pid, pstate, prev_rev in step.changed
                if pid in proj.by_id
            ]
            return {
                "is_batch": True,
                "is_cull_only": True,
                "batch_label": step.batch_label,
                "active_changed": False,
                "updated": updated,
                "cull_history": cull_hist,
                "tally": self._refresh_project_tally(proj, store),
                "job_id": None,
            }
        self.sessions.begin_client_seq(key, client_seq)
        seq_ok = False
        try:
            step = await asyncio.to_thread(
                store.undo_step if is_undo else store.redo_step,
                photo_id,
                client_seq=client_seq,
                scope="develop",
            )
            seq_ok = True
        finally:
            self.sessions.end_client_seq(key, client_seq, succeeded=seq_ok)
        if not step.is_batch:
            return await self._finish_history_step(
                key,
                entry,
                store,
                step.state,
                step.photo_rev,
                step.can_undo,
                step.can_redo,
                session_epoch,
                client_seq,
                record_seq=False,
            )

        q_edge = self.settings.preview_quality_edge()
        history_updates = store.history_meta_map([e.photo_id for e in proj.photos])
        updated: list[dict[str, Any]] = []
        for pid, pstate, prev_rev in step.changed:
            pentry = proj.by_id.get(pid)
            if pentry is None:
                continue
            self.queues.sync_photo_rev(key, pid, prev_rev)
            p_meta = history_updates.get(pid, {})
            updated.append(
                {
                    "photo_id": pid,
                    "name": pentry.rel_name,
                    "photo_rev": prev_rev,
                    "state": _mask_exported_state(pstate),
                    "urls": self._photo_urls(pentry, pstate.edits, q_edge=q_edge),
                    **p_meta,
                }
            )
            if pid != entry.photo_id and not store.is_quarantined(pid):
                thumb_ck = self._job_cache_key(pentry, "thumb", pstate.edits, quality_edge=_THUMB_QUALITY_EDGE)
                if not self.preview_cache.exists(thumb_ck):
                    spec = self._make_job_spec(
                        entry=pentry,
                        kind="thumb",
                        lane="thumb",
                        edits=pstate.edits,
                        photo_rev=prev_rev,
                        session_epoch=session_epoch,
                        quality_edge=_THUMB_QUALITY_EDGE,
                    )
                    await self._submit_job(key, spec)

        if step.active_changed and not step.is_cull_only:
            resp = await self._finish_history_step(
                key,
                entry,
                store,
                step.state,
                step.photo_rev,
                step.can_undo,
                step.can_redo,
                session_epoch,
                client_seq,
                record_seq=False,
            )
        else:
            active_meta = history_updates.get(entry.photo_id, {})
            resp = {
                "state": _mask_exported_state(step.state),
                "photo_rev": step.photo_rev,
                "can_undo": step.can_undo,
                "can_redo": step.can_redo,
                "undo_label": active_meta.get("undo_label"),
                "redo_label": active_meta.get("redo_label"),
                "urls": self._photo_urls(entry, step.state.edits, q_edge=q_edge),
                "job_id": None,
            }
        resp["is_batch"] = True
        resp["is_cull_only"] = step.is_cull_only
        resp["batch_label"] = step.batch_label
        resp["active_changed"] = step.active_changed and not step.is_cull_only
        resp["updated"] = updated
        resp["history_updates"] = history_updates
        resp["tally"] = self._refresh_project_tally(proj, store)
        return resp

    async def undo_photo(
        self,
        photo_id: str,
        *,
        session_token: str = "",
        client_seq: int = 0,
        scope: Literal["develop", "library"] = "develop",
    ) -> dict[str, Any]:
        return await self._run_history_step(
            photo_id, is_undo=True, session_token=session_token, client_seq=client_seq, scope=scope
        )

    async def redo_photo(
        self,
        photo_id: str,
        *,
        session_token: str = "",
        client_seq: int = 0,
        scope: Literal["develop", "library"] = "develop",
    ) -> dict[str, Any]:
        return await self._run_history_step(
            photo_id, is_undo=False, session_token=session_token, client_seq=client_seq, scope=scope
        )

    async def reanalyze_photo(self, photo_id: str, *, session_token: str = "") -> dict[str, Any]:
        _, key, store, entry = self._require_photo(photo_id)
        session_epoch = self.sessions.require_active(key, session_token)
        store.clear_quarantine(photo_id)
        self._last_errors.pop((key[1], photo_id), None)
        self.supervisor.crash_tracker.clear_photo(key, photo_id)
        self.queues.clear_suspect_solo(key, photo_id)
        stale_specs = self.queues.cancel_photo_jobs(
            key, photo_id, lanes=("interactive", "prep")
        )
        await self._kill_specs(key, stale_specs)
        self._sweep_cancelled_job_meta()
        state = store.get_state(photo_id)
        rev = store.get_photo_rev(photo_id)
        spec = self._make_job_spec(
            entry=entry,
            kind="decode_info",
            lane="interactive",
            edits=state.edits,
            photo_rev=rev,
            session_epoch=session_epoch,
            force_reanalyze=True,
        )
        job_id = await self._submit_job(key, spec, front=True)
        preview_spec = self._make_job_spec(
            entry=entry,
            kind="preview",
            lane="interactive",
            edits=state.edits,
            photo_rev=rev,
            session_epoch=session_epoch,
        )
        await self._submit_job(key, preview_spec)
        tel = store.load_telemetry(photo_id)
        return {
            "telemetry": tel.model_dump() if tel is not None else None,
            "recommended_nr": _recommended_nr_payload(tel),
            "state": _mask_exported_state(state),
            "photo_rev": rev,
            "job_id": job_id,
        }

    async def reset_photo(self, photo_id: str, *, session_token: str = "") -> dict[str, Any]:
        proj, key, store, entry = self._require_photo(photo_id)
        session_epoch = self.sessions.require_active(key, session_token)
        had_batch_redo = store.has_batch_redo()
        state, photo_rev = store.reset_photo(photo_id)
        self.queues.sync_photo_rev(key, photo_id, photo_rev)
        can_undo, can_redo = store.can_undo_redo(photo_id)
        resp = await self._finish_history_step(
            key,
            entry,
            store,
            state,
            photo_rev,
            can_undo,
            can_redo,
            session_epoch,
            0,
        )
        if had_batch_redo and not store.has_batch_redo():
            resp["history_updates"] = store.history_meta_map([e.photo_id for e in proj.photos])
        return resp

    def set_export_mark(self, photo_id: str, marked: bool, *, session_token: str = "") -> dict[str, Any]:
        proj, key, store, _ = self._require_photo(photo_id)
        self.sessions.require_active(key, session_token)
        state = store.set_export_mark(photo_id, marked)
        return {"state": _mask_exported_state(state), "tally": self._refresh_project_tally(proj, store)}

    def batch_cull(
        self, cull_status: str, target_ids: list[str], *, session_token: str = ""
    ) -> dict[str, Any]:
        proj, key, store = self._require_project()
        self.sessions.require_active(key, session_token)
        ids = [pid for pid in target_ids if pid in proj.by_id] if target_ids else [e.photo_id for e in proj.photos]
        rows = store.set_cull_batch(ids, cull_status)
        updated = [
            {
                "photo_id": pid,
                "photo_rev": rev,
                "state": _mask_exported_state(state),
            }
            for pid, state, rev in rows
        ]
        return {
            "count": len(updated),
            "updated": updated,
            "cull_history": store.cull_undo_redo_meta(),
            "tally": self._refresh_project_tally(proj, store),
        }

    def batch_export_mark(
        self, marked: bool, target_ids: list[str], *, session_token: str = ""
    ) -> dict[str, Any]:
        proj, key, store = self._require_project()
        self.sessions.require_active(key, session_token)
        entries = [proj.by_id[pid] for pid in target_ids if pid in proj.by_id] if target_ids else proj.photos
        updated = []
        any_changed = False
        for entry in entries:
            prev_mark = store.get_state(entry.photo_id).marked_for_export
            state = store.set_export_mark(entry.photo_id, marked, persist=False)
            if state.marked_for_export != prev_mark:
                any_changed = True
            updated.append({"photo_id": entry.photo_id, "name": entry.rel_name, "state": _mask_exported_state(state)})
        if any_changed:
            store.flush_state()
        return {"count": len(updated), "updated": updated}

    async def batch_apply(
        self,
        edits: EditParams,
        target_ids: list[str],
        *,
        session_token: str = "",
        client_seq: int = 0,
    ) -> dict[str, Any]:
        proj, key, store = self._require_project()
        session_epoch = self.sessions.require_active(key, session_token)
        self.sessions.begin_client_seq(key, client_seq)
        seq_ok = False
        try:
            clean_edits = EditParams.sanitize(edits.model_dump())
            entries = [proj.by_id[pid] for pid in target_ids if pid in proj.by_id] if target_ids else proj.photos
            updated = []

            def _apply_all() -> list[tuple[PhotoEntry, PhotoState, int]]:
                targets: list[tuple[str, EditParams]] = []
                for entry in entries:
                    prev = store.get_state(entry.photo_id)
                    per_photo = clean_edits.model_copy(
                        update={
                            "rotate_deg": prev.edits.rotate_deg,
                            "rotate_90": prev.edits.rotate_90,
                            "flip_h": prev.edits.flip_h,
                            "crop_x": prev.edits.crop_x,
                            "crop_y": prev.edits.crop_y,
                            "crop_w": prev.edits.crop_w,
                            "crop_h": prev.edits.crop_h,
                            "crop_aspect": prev.edits.crop_aspect,
                        }
                    )
                    targets.append((entry.photo_id, per_photo))
                applied = store.apply_batch(targets, label="Sync All")
                return [(proj.by_id[pid], state, rev) for pid, state, rev in applied if pid in proj.by_id]

            applied_rows = await asyncio.to_thread(_apply_all)
            history_updates = store.history_meta_map([e.photo_id for e in proj.photos])
            q_edge = self.settings.preview_quality_edge()
            for entry, state, rev in applied_rows:
                self.queues.sync_photo_rev(key, entry.photo_id, rev)
                updated.append(
                    {
                        "photo_id": entry.photo_id,
                        "name": entry.rel_name,
                        "photo_rev": rev,
                        "state": _mask_exported_state(state),
                        "urls": self._photo_urls(entry, state.edits, q_edge=q_edge),
                        **history_updates.get(entry.photo_id, {}),
                    }
                )
                if not store.is_quarantined(entry.photo_id):
                    spec = self._make_job_spec(
                        entry=entry,
                        kind="thumb",
                        lane="thumb",
                        edits=state.edits,
                        photo_rev=rev,
                        session_epoch=session_epoch,
                        quality_edge=_THUMB_QUALITY_EDGE,
                    )
                    await self._submit_job(key, spec)
            seq_ok = True
        finally:
            self.sessions.end_client_seq(key, client_seq, succeeded=seq_ok)
        tally = await asyncio.to_thread(self._refresh_project_tally, proj, store)
        return {"count": len(updated), "updated": updated, "history_updates": history_updates, "tally": tally}

    async def reset_all(self, *, session_token: str = "") -> dict[str, Any]:
        proj, key, store = self._require_project()
        self.sessions.require_active(key, session_token)
        count = len(proj.photos)
        to_kill = self.queues.reset_project(key)
        await self._kill_specs(key, to_kill)
        for jid, meta in list(self._job_meta.items()):
            if meta.get("project_id") == proj.project_id:
                self._job_meta.pop(jid, None)
                self._send_retried.pop(jid, None)
                self._resolve_roi_cancelled(jid)
        for batch in list(self._exports.values()):
            if batch.project_id == proj.project_id and batch.status == "running":
                for jid, item in list(batch.items.items()):
                    if item["status"] in ("queued", "running"):
                        await self._finish_export_item(key, batch.export_id, jid, status="cancelled", error="Project reset")
        changed_rows = await asyncio.to_thread(
            store.reset_all_edits,
            [entry.photo_id for entry in proj.photos],
            label="Reset All",
        )
        for entry in proj.photos:
            self._last_errors.pop((proj.project_id, entry.photo_id), None)
            if store.is_quarantined(entry.photo_id):
                store.clear_quarantine(entry.photo_id)
            self.queues.sync_photo_rev(key, entry.photo_id, store.get_photo_rev(entry.photo_id))
            self.supervisor.crash_tracker.clear_photo(key, entry.photo_id)
        tally = await asyncio.to_thread(self._refresh_project_tally, proj, store)
        self._emit_project(key, "snapshot_resync", await self.build_snapshot_payload_async())
        return {
            "reset_count": count,
            "changed_count": len(changed_rows),
            "history_updates": await asyncio.to_thread(store.history_meta_map, [e.photo_id for e in proj.photos]),
            "tally": tally,
        }

    # --- Cancellation ---

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        found, spec, was_in_flight = self.queues.cancel_job(job_id)
        meta = self._job_meta.pop(job_id, None) or {}
        self._send_retried.pop(job_id, None)
        self._resolve_roi_cancelled(job_id)
        if spec is not None:
            key = (spec.user_id, spec.project_id)
            if was_in_flight:
                await self.supervisor.kill_job(key, role_for_lane(spec.lane), job_id)
            if spec.kind == "export" and spec.export_id:
                await self._finish_export_item(key, spec.export_id, job_id, status="cancelled", error="Cancelled")
            if spec.kind != "warm_base" and meta.get("kind") != "warm_base":
                self._emit_project(
                    key,
                    "job_cancelled",
                    {"job_id": job_id, "photo_id": spec.photo_id, "kind": spec.kind, "lane": spec.lane},
                )
        return {"cancelled": found, "in_flight": was_in_flight, "job_id": job_id}

    # --- Fenced Exports ---

    def _update_export_item(self, export_id: str, job_id: str, **updates: Any) -> None:
        batch = self._exports.get(export_id)
        if batch is None or batch.status in ("done", "failed", "cancelled"):
            return
        item = batch.items.get(job_id)
        if item is not None and item["status"] not in ("done", "failed", "cancelled"):
            item.update(updates)

    def _prune_completed_exports(self) -> None:
        completed = [
            eid for eid, b in self._exports.items() if b.status in ("done", "failed", "cancelled")
        ]
        excess = len(completed) - _MAX_COMPLETED_EXPORTS
        if excess > 0:
            completed.sort(key=lambda eid: self._exports[eid].finished_at or 0.0)
            for eid in completed[:excess]:
                self._exports.pop(eid, None)

    async def _finish_export_item(self, key: ProjectKey, export_id: str, job_id: str, **updates: Any) -> None:
        batch = self._exports.get(export_id)
        if batch is None:
            return
        item = batch.items.get(job_id)
        if item is None or item["status"] in ("done", "failed", "cancelled"):
            return
        dest = item.get("destination")
        if dest:
            try:
                self.export_store.release_reservation(dest)
            except OSError:
                pass
        item.update(updates)
        item["progress"] = 1.0
        terminal = all(it["status"] in ("done", "failed", "cancelled") for it in batch.items.values())
        if terminal:
            batch.finished_at = time.time()
            statuses = {it["status"] for it in batch.items.values()}
            if statuses == {"cancelled"}:
                batch.status = "cancelled"
            elif "failed" in statuses and "done" not in statuses:
                batch.status = "failed"
            else:
                batch.status = "done"
            summary = batch.summary()
            await asyncio.to_thread(self.export_store.record_export, export_id, summary)
            proj_obj = self._opened_projects.get(batch.project_id)
            if proj_obj is not None:
                await asyncio.to_thread(self._refresh_project_tally, proj_obj, self._state_store(batch.project_id))
            self._emit_project(key, "export_done", summary)
            self._prune_completed_exports()
        else:
            self._emit_project(key, "export_progress", batch.summary())

    async def start_export(self, req: ExportStartRequest) -> dict[str, Any]:
        proj, key, store = self._require_project()
        session_epoch = self.sessions.require_active(key, req.session_token)

        # Edit-State Fence: wait until Orchestrator has applied client's flushed mutations!
        if req.min_client_seq > 0:
            ok = await self.sessions.wait_for_client_seq(
                key, req.min_client_seq, timeout_s=_EXPORT_FENCE_TIMEOUT_S
            )
            if not ok:
                raise EditFenceTimeoutError(req.min_client_seq, self.sessions.applied_client_seq(key))

        if req.photo_ids:
            targets = [proj.by_id[pid] for pid in req.photo_ids if pid in proj.by_id]
        else:
            marked = set(store.list_marked_photos())
            targets = [e for e in proj.photos if e.photo_id in marked]
        if not targets:
            raise NotFoundError("No photos selected or marked for export")

        raw_out_dir = (req.out_dir or "").strip()
        try:
            if raw_out_dir:
                out_path = Path(raw_out_dir).expanduser().resolve()
                if out_path.exists() and not out_path.is_dir():
                    raise ValueError(f"Export destination is not a directory: {raw_out_dir}")
                out_root = str(out_path)
                try:
                    self.projects.set_project_export_dir(proj.project_id, out_root)
                except Exception:
                    pass
            else:
                out_root = str(self.default_export_dir_for_project(proj))
        except (ValueError, OSError) as exc:
            raise ValueError(f"Invalid export directory: {_sanitize_error_message(str(exc))}") from exc

        export_id = f"exp_{uuid4().hex[:12]}"
        batch = ExportBatch(
            export_id=export_id,
            project_id=proj.project_id,
            project_key=key,
            format=req.format,
            quality=req.quality,
            max_edge=req.max_edge,
            out_dir=out_root,
            color_space=req.color_space or "srgb",
        )

        # Pre-allocate destinations and populate ALL batch.items before submitting or failing any item,
        # preventing premature export_done and leaking reservations on invalid out_dir.
        # Option C (single-photo warm fast path): route single-photo GPU exports through an already-ready
        # LiveWorker so warm full-res decode, OIDN base cache, and wgpu backend are reused immediately.
        live_ready = (
            self.supervisor.has_worker(key, "live")
            and bool(self.supervisor.status(key).get("live", {}).get("ready"))
        )
        export_lane: LaneName = (
            "interactive"
            if (len(targets) == 1 and req.export_mode == "gpu" and live_ready)
            else "export"
        )
        s = self.settings.get_settings()
        req_meta = req.metadata_options
        if req_meta is not None:
            meta_opts = ExportMetadataOptions(
                include_metadata=bool(req_meta.include_metadata) if req.include_metadata is None else bool(req.include_metadata),
                include_camera=bool(req_meta.include_camera),
                include_exposure=bool(req_meta.include_exposure),
                include_location=bool(req_meta.include_location),
                include_software=bool(req_meta.include_software),
            )
        else:
            meta_opts = ExportMetadataOptions(
                include_metadata=(
                    s.export_include_metadata if req.include_metadata is None else bool(req.include_metadata)
                ),
                include_camera=s.export_meta_camera,
                include_exposure=s.export_meta_exposure,
                include_location=s.export_meta_location,
                include_software=s.export_meta_software,
            )
        allocated_dests: list[Path] = []
        planned_specs: list[JobSpec] = []
        quarantined_job_ids: list[str] = []
        skipped_up_to_date = 0
        target_color_space = req.color_space or "srgb"
        try:
            for entry in targets:
                if store.is_quarantined(entry.photo_id):
                    qid = f"j_quar_{uuid4().hex[:10]}"
                    batch.items[qid] = {
                        "job_id": qid,
                        "photo_id": entry.photo_id,
                        "name": entry.rel_name,
                        "destination": None,
                        "status": "queued",
                        "progress": 0.0,
                        "error": None,
                        "exported_file": None,
                    }
                    quarantined_job_ids.append(qid)
                    continue
                frozen_edits = store.snapshot_edits(entry.photo_id)
                rev = store.get_photo_rev(entry.photo_id)
                stem = Path(entry.rel_name).stem
                dest = self.export_store.resolve_destination(
                    stem,
                    frozen_edits.stock_id,
                    req.format,
                    out_dir=out_root,
                    overwrite=bool(req.overwrite),
                )
                if req.overwrite and dest.is_file():
                    dest_norm = os.path.normcase(str(dest.resolve()))
                    st_rec = store.get_state(entry.photo_id)
                    is_up_to_date = False
                    for exp_rec in st_rec.exports:
                        raw_exp = (exp_rec.path or "").strip()
                        if not raw_exp:
                            continue
                        exp_p = Path(raw_exp).expanduser()
                        if not exp_p.is_absolute():
                            exp_p = self.default_export_dir_for_project(proj) / exp_p
                        if (
                            os.path.normcase(str(exp_p.resolve())) == dest_norm
                            and exp_rec.format == req.format
                            and (exp_rec.color_space or "srgb") == target_color_space
                            and int(exp_rec.photo_rev) >= int(rev)
                        ):
                            is_up_to_date = True
                            break
                    if is_up_to_date:
                        self.export_store.release_reservation(dest)
                        skipped_up_to_date += 1
                        continue
                allocated_dests.append(dest)
                spec = self._make_job_spec(
                    entry=entry,
                    kind="export",
                    lane=export_lane,
                    edits=frozen_edits,
                    photo_rev=rev,
                    session_epoch=session_epoch,
                    fmt=req.format,
                    fmt_quality=req.quality,
                    max_edge=req.max_edge,
                    artifact_path=dest,
                    export_id=export_id,
                    export_mode=req.export_mode,
                    color_space=req.color_space,
                    metadata_options=meta_opts,
                )
                batch.items[spec.job_id] = {
                    "job_id": spec.job_id,
                    "photo_id": entry.photo_id,
                    "name": entry.rel_name,
                    "destination": str(dest),
                    "status": "queued",
                    "progress": 0.0,
                    "error": None,
                    "exported_file": None,
                }
                planned_specs.append(spec)
        except (ValueError, OSError) as exc:
            for dest in allocated_dests:
                try:
                    self.export_store.release_reservation(dest)
                except OSError:
                    pass
            raise ValueError(f"Invalid export destination: {_sanitize_error_message(str(exc))}") from exc

        if not planned_specs and not quarantined_job_ids and skipped_up_to_date > 0:
            return {
                "export_id": export_id,
                "status": "done",
                "total": 0,
                "done": 0,
                "succeeded": 0,
                "failed": 0,
                "cancelled": 0,
                "skipped_up_to_date": skipped_up_to_date,
                "items": [],
            }

        self._exports[export_id] = batch
        deferred_failures: list[tuple[str, str]] = [
            (qid, "Photo is quarantined after repeated worker crashes") for qid in quarantined_job_ids
        ]
        for spec in planned_specs:
            job_id = await self._submit_job(key, spec)
            if job_id is None:
                deferred_failures.append((spec.job_id, "Export queue backpressured"))

        if deferred_failures:
            for jid, err in deferred_failures:
                await self._finish_export_item(key, export_id, jid, status="failed", error=err)
        else:
            summary = batch.summary()
            summary["skipped_up_to_date"] = skipped_up_to_date
            await asyncio.to_thread(self.export_store.record_export, export_id, summary)
            self._emit_project(key, "export_progress", summary)

        final_summary = batch.summary()
        final_summary["skipped_up_to_date"] = skipped_up_to_date
        return final_summary

    def get_export_status(self, export_id: str) -> dict[str, Any]:
        batch = self._exports.get(export_id)
        if batch is not None:
            return batch.summary()
        persisted = self.export_store.get_export(export_id)
        if persisted is not None:
            masked = dict(persisted)
            if masked.get("path"):
                masked["path"] = Path(str(masked["path"])).name
            if "destination" in masked:
                masked.pop("destination", None)
            if masked.get("artifact_path"):
                masked["artifact_path"] = Path(str(masked["artifact_path"])).name
            if isinstance(masked.get("items"), list):
                pub_items = []
                for it in masked["items"]:
                    if isinstance(it, dict):
                        pit = {k: v for k, v in it.items() if k != "destination"}
                        if pit.get("path"):
                            pit["path"] = Path(str(pit["path"])).name
                        pub_items.append(pit)
                    else:
                        pub_items.append(it)
                masked["items"] = pub_items
            return masked
        raise NotFoundError(f"Export not found: {export_id}")

    async def cancel_export(self, export_id: str) -> dict[str, Any]:
        batch = self._exports.get(export_id)
        if batch is None:
            raise NotFoundError(f"Export not found: {export_id}")
        to_kill = self.queues.cancel_export_batch(batch.project_key, export_id)
        await self._kill_specs(batch.project_key, to_kill)
        self._sweep_cancelled_job_meta()
        for job_id, item in list(batch.items.items()):
            if item["status"] in ("queued", "running"):
                await self._finish_export_item(batch.project_key, export_id, job_id, status="cancelled", error="Cancelled")
        return batch.summary()

    # --- Pinned Media Reads ---

    def open_media_pinned(self, cache_key: str) -> tuple[int, int, str] | None:
        for fmt in ("jpeg", "png", "webp", "tiff"):
            res = self.preview_cache.open_pinned(cache_key, fmt=fmt)
            if res is not None:
                fd, size = res
                return fd, size, _MIME_BY_FMT[fmt]
        return None

    def get_fast_embedded_thumb(self, photo_id: str) -> tuple[bytes, str] | None:
        """Pure-Python cached embedded JPEG preview for instant unedited stage placeholders."""
        _, _, _, entry = self._require_photo(photo_id)
        return self.projects.get_fast_embedded_jpeg(entry.source_path)

    def get_fast_filmstrip_thumb(self, photo_id: str) -> tuple[bytes, str] | None:
        """Pure-Python small thumbnail fallback (EXIF IFD1 / RAW preview; caps direct raster bytes)."""
        _, _, _, entry = self._require_photo(photo_id)
        return self.projects.get_fast_embedded_jpeg(
            entry.source_path,
            prefer_exif_thumb=True,
            max_direct_bytes=2 * 1024 * 1024,
        )

    def resolve_and_open_photo_media(
        self,
        photo_id: str,
        kind: str,
        *,
        uncropped: bool = False,
        match: bool = True,
    ) -> tuple[str, int, int, str] | None:
        cache_key = self.resolve_photo_media_key(photo_id, kind, uncropped=uncropped, match=match)
        if cache_key is None:
            return None
        opened = self.open_media_pinned(cache_key)
        if opened is None:
            return None
        fd, size, mime = opened
        return cache_key, fd, size, mime

    def is_photo_quarantined(self, photo_id: str) -> bool:
        try:
            _, _, store, _ = self._require_photo(photo_id)
            return store.is_quarantined(photo_id)
        except NotFoundError:
            return False

    def resolve_photo_media_key(
        self,
        photo_id: str,
        kind: str,
        *,
        uncropped: bool = False,
        match: bool = True,
    ) -> str | None:
        _, _, store, entry = self._require_photo(photo_id)
        if kind == "original" or kind == "original_uncropped":
            apply_crop = (kind == "original") and bool(match) and not bool(uncropped)
            job_kind: JobKind = "original_preview"
        elif kind in ("edited_uncropped", "preview_uncropped") or (kind == "edited" and uncropped):
            apply_crop = False
            job_kind = "preview_uncropped"
        elif kind == "edited":
            apply_crop = True
            job_kind = "preview"
        elif kind == "switching":
            apply_crop = True
            job_kind = "switching_preview"
        elif kind == "thumb":
            apply_crop = True
            job_kind = "thumb"
        else:
            return None
        edits = store.snapshot_edits(photo_id)
        q_edge = _THUMB_QUALITY_EDGE if job_kind == "thumb" else (640 if job_kind == "switching_preview" else self.settings.preview_quality_edge())
        exact = self._job_cache_key(entry, job_kind, edits, quality_edge=q_edge, apply_crop=apply_crop)
        if self.preview_cache.exists(exact):
            return exact
        return None

    async def dispatch_media_job(
        self,
        photo_id: str,
        kind: str,
        *,
        uncropped: bool = False,
        match: bool = True,
        prefetch: bool = False,
    ) -> str | None:
        """Enqueue a render job on cache miss for GET /api/photos/{photo_id}/media/{kind}."""
        _, key, store, entry = self._require_photo(photo_id)
        if store.is_quarantined(photo_id):
            return None
        edits = store.snapshot_edits(photo_id)
        rev = store.get_photo_rev(photo_id)
        session_epoch = self.sessions.session_epoch(key)
        if kind == "thumb":
            spec = self._make_job_spec(
                entry=entry,
                kind="thumb",
                lane="thumb",
                edits=edits,
                photo_rev=rev,
                session_epoch=session_epoch,
                quality_edge=_THUMB_QUALITY_EDGE,
            )
        elif kind == "switching":
            spec = self._make_job_spec(
                entry=entry,
                kind="switching_preview",
                lane="prep" if prefetch else "interactive",
                edits=edits,
                photo_rev=rev,
                session_epoch=session_epoch,
                quality_edge=640,
            )
        elif kind in ("original", "original_uncropped"):
            apply_crop = (kind == "original") and bool(match) and not bool(uncropped)
            spec = self._make_job_spec(
                entry=entry,
                kind="original_preview",
                lane="prep" if prefetch else "interactive",
                edits=neutral_edits_preserving_geometry(edits),
                photo_rev=rev,
                session_epoch=session_epoch,
                apply_crop=apply_crop,
            )
        elif kind in ("edited_uncropped", "preview_uncropped") or (kind == "edited" and uncropped):
            spec = self._make_job_spec(
                entry=entry,
                kind="preview_uncropped",
                lane="prep" if prefetch else "interactive",
                edits=edits,
                photo_rev=rev,
                session_epoch=session_epoch,
                apply_crop=False,
            )
            job_id = await self._submit_job(key, spec)
            if not prefetch and not store.is_quarantined(photo_id) and store.get_photo_rev(photo_id) == rev:
                thumb_ck = self._job_cache_key(entry, "thumb", edits, quality_edge=_THUMB_QUALITY_EDGE)
                if not self.preview_cache.exists(thumb_ck):
                    thumb_spec = self._make_job_spec(
                        entry=entry,
                        kind="thumb",
                        lane="thumb",
                        edits=edits,
                        photo_rev=rev,
                        session_epoch=session_epoch,
                        quality_edge=_THUMB_QUALITY_EDGE,
                    )
                    await self._submit_job(key, thumb_spec)
            return job_id
        elif kind == "edited":
            spec = self._make_job_spec(
                entry=entry,
                kind="preview",
                lane="prep" if prefetch else "interactive",
                edits=edits,
                photo_rev=rev,
                session_epoch=session_epoch,
                apply_crop=True,
            )
            job_id = await self._submit_job(key, spec)
            if not prefetch and not store.is_quarantined(photo_id) and store.get_photo_rev(photo_id) == rev:
                thumb_ck = self._job_cache_key(entry, "thumb", edits, quality_edge=_THUMB_QUALITY_EDGE)
                if not self.preview_cache.exists(thumb_ck):
                    thumb_spec = self._make_job_spec(
                        entry=entry,
                        kind="thumb",
                        lane="thumb",
                        edits=edits,
                        photo_rev=rev,
                        session_epoch=session_epoch,
                        quality_edge=_THUMB_QUALITY_EDGE,
                    )
                    await self._submit_job(key, thumb_spec)
            return job_id
        else:
            return None
        return await self._submit_job(key, spec)

    # --- Live ROI Render ---

    async def _await_waiter_result(
        self,
        key: ProjectKey,
        spec: JobSpec,
        *,
        front: bool = False,
        silent_backpressure: bool = False,
        timeout_s: float = 30.0,
    ) -> JobResult | None:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[JobResult | None] = loop.create_future()
        self._roi_waiters[spec.job_id] = fut
        try:
            job_id = await self._submit_job(
                key, spec, front=front, silent_backpressure=silent_backpressure
            )
        except QueueBackpressureError:
            self._roi_waiters.pop(spec.job_id, None)
            return None
        except asyncio.CancelledError:
            self._roi_waiters.pop(spec.job_id, None)
            try:
                await asyncio.shield(self.cancel_job(spec.job_id))
            except Exception:
                pass
            raise
        if job_id is None:
            self._roi_waiters.pop(spec.job_id, None)
            return None

        try:
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            self._roi_waiters.pop(spec.job_id, None)
            await self.cancel_job(spec.job_id)
            return None
        except asyncio.CancelledError:
            self._roi_waiters.pop(spec.job_id, None)
            try:
                await asyncio.shield(self.cancel_job(spec.job_id))
            except Exception:
                pass
            raise

    async def _read_cached_or_artifact_bytes(
        self,
        cache_key: str,
        *,
        fmt: str = "jpeg",
        artifact_path: str | None = None,
    ) -> bytes | None:
        pinned = self.preview_cache.open_pinned(cache_key, fmt=fmt)
        if pinned is not None:
            fd, size = pinned
            try:
                return await asyncio.to_thread(_read_fd_all, fd, size)
            finally:
                self.preview_cache.release(cache_key, fd)
        if artifact_path:
            path = Path(artifact_path)
            if await asyncio.to_thread(path.is_file):
                return await asyncio.to_thread(path.read_bytes)
        return None

    async def render_roi(
        self,
        photo_id: str,
        *,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        max_edge: int = 1280,
        apply_crop: bool = True,
        timeout_s: float = 30.0,
    ) -> dict[str, Any] | None:
        """Render or fetch cached ROI crop. Returns None if cancelled/superseded (HTTP 204)."""
        _, key, store, entry = self._require_photo(photo_id)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("ROI box must satisfy x1 > x0 and y1 > y0")
        edits = store.snapshot_edits(photo_id)
        rev = store.get_photo_rev(photo_id)
        roi = RoiSpec(x0=x0, y0=y0, x1=x1, y1=y1, max_edge=max_edge, apply_crop=apply_crop)
        ck = self._job_cache_key(entry, "roi", edits, quality_edge=max_edge, roi=roi)

        tel = store.load_telemetry(photo_id)
        nw, nh = (tel.width, tel.height) if tel is not None else (0, 0)
        cw, ch = crop_pixel_dims(nw, nh, edits, apply_crop=apply_crop) if (nw and nh) else (0, 0)

        data = await self._read_cached_or_artifact_bytes(ck, fmt="jpeg")
        if data is not None:
            return {
                "bytes": data,
                "cache_key": ck,
                "photo_rev": rev,
                "roi_box": (x0, y0, x1, y1),
                "crop_dims": (cw, ch),
                "native_dims": (nw, nh),
                "render_ms": 0.0,
            }

        if store.is_quarantined(photo_id):
            raise RuntimeError("Photo is quarantined after repeated worker crashes")

        spec = self._make_job_spec(
            entry=entry,
            kind="roi",
            lane="interactive",
            edits=edits,
            photo_rev=rev,
            session_epoch=self.sessions.session_epoch(key),
            quality_edge=max_edge,
            roi=roi,
            apply_crop=apply_crop,
        )
        result = await self._await_waiter_result(key, spec, timeout_s=timeout_s)

        if result is None:
            return None
        if result.status == "failed":
            raise RuntimeError(_sanitize_error_message(result.error or "ROI render failed"))

        data = await self._read_cached_or_artifact_bytes(
            result.cache_key, fmt="jpeg", artifact_path=result.artifact_path
        )
        if data is None:
            return None

        box = result.actual_roi_box or (x0, y0, x1, y1)
        rnw, rnh = result.native_dims or (nw, nh)
        rcw = result.full_crop_w if result.full_crop_w is not None else cw
        rch = result.full_crop_h if result.full_crop_h is not None else ch
        if (rcw == 0 or rch == 0) and (rnw and rnh):
            rcw, rch = crop_pixel_dims(rnw, rnh, edits, apply_crop=apply_crop)
        return {
            "bytes": data,
            "cache_key": result.cache_key,
            "photo_rev": result.photo_rev,
            "roi_box": box,
            "crop_dims": (rcw, rch),
            "native_dims": (rnw, rnh),
            "render_ms": result.elapsed_ms,
        }

    # --- Mipmap Tile Render ---

    async def render_tile(
        self,
        photo_id: str,
        *,
        level: int,
        tx: int,
        ty: int,
        tile_size: int = 512,
        prefetch: bool = False,
        timeout_s: float = 30.0,
    ) -> dict[str, Any] | None:
        """Render or fetch cached uncropped mipmap tile. Returns None if cancelled/superseded/backpressured (HTTP 204)."""
        _, key, store, entry = self._require_photo(photo_id)
        if not (0 <= level <= 3):
            raise ValueError("Tile level must be in [0, 3]")
        if tx < 0 or ty < 0:
            raise ValueError("Tile coordinates must be non-negative")
        if not (128 <= tile_size <= 1024):
            raise ValueError("Tile size must be in [128, 1024]")

        edits = store.snapshot_edits(photo_id)
        rev = store.get_photo_rev(photo_id)
        tile = TileSpec(level=level, tx=tx, ty=ty, tile_size=tile_size)
        ck = self._job_cache_key(
            entry,
            "tile",
            edits,
            quality_edge=tile_size,
            tile=tile,
            apply_crop=False,
        )

        tel = store.load_telemetry(photo_id)
        nw, nh = (tel.width, tel.height) if tel is not None else (0, 0)
        if nw > 0 and nh > 0:
            ow, oh = oriented_dimensions(nw, nh, edits.rotate_90)
            lw = max(1, ow >> level)
            lh = max(1, oh >> level)
            if tx * tile_size >= lw or ty * tile_size >= lh:
                raise ValueError(
                    f"Tile coordinates ({tx}, {ty}) out of bounds for level {level} ({lw}x{lh}, tile_size={tile_size})"
                )

        data = await self._read_cached_or_artifact_bytes(ck, fmt="jpeg")
        if data is not None:
            box = self._tile_boxes.get(ck) or _fallback_tile_box(nw, nh, edits, tile)
            return {
                "bytes": data,
                "cache_key": ck,
                "photo_rev": rev,
                "tile_box": box,
                "level": tile.level,
                "tx": tile.tx,
                "ty": tile.ty,
                "tile_size": tile.tile_size,
                "render_ms": 0.0,
                "cache_hit": True,
            }

        if store.is_quarantined(photo_id):
            raise RuntimeError("Photo is quarantined after repeated worker crashes")

        spec = self._make_job_spec(
            entry=entry,
            kind="tile",
            lane="prep" if prefetch else "interactive",
            edits=edits,
            photo_rev=rev,
            session_epoch=self.sessions.session_epoch(key),
            quality_edge=tile_size,
            tile=tile,
            apply_crop=False,
        )
        result = await self._await_waiter_result(
            key, spec, front=False, silent_backpressure=bool(prefetch), timeout_s=timeout_s
        )

        if result is None:
            return None
        if result.status == "failed":
            msg = _sanitize_error_message(result.error or "Tile render failed")
            if "ValueError:" in (result.error or ""):
                raise ValueError(msg)
            raise RuntimeError(msg)

        data = await self._read_cached_or_artifact_bytes(
            result.cache_key, fmt="jpeg", artifact_path=result.artifact_path
        )
        if data is None:
            return None

        rnw, rnh = result.native_dims or (nw, nh)
        box = (
            result.actual_roi_box
            or self._tile_boxes.get(result.cache_key)
            or _fallback_tile_box(rnw, rnh, edits, tile)
        )
        return {
            "bytes": data,
            "cache_key": result.cache_key,
            "photo_rev": result.photo_rev,
            "tile_box": box,
            "level": tile.level,
            "tx": tile.tx,
            "ty": tile.ty,
            "tile_size": tile.tile_size,
            "render_ms": result.elapsed_ms,
            "cache_hit": False,
        }


def _fallback_tile_box(
    nw: int,
    nh: int,
    edits: EditParams,
    tile: TileSpec,
) -> tuple[float, float, float, float] | None:
    """Pure-Python normalized tile bounds fallback using oriented_dimensions and >> level."""
    if nw <= 0 or nh <= 0:
        return None
    wo, ho = oriented_dimensions(nw, nh, edits.rotate_90)
    lw = max(1, wo >> int(tile.level))
    lh = max(1, ho >> int(tile.level))
    px0 = min(lw - 1, max(0, int(tile.tx) * int(tile.tile_size)))
    py0 = min(lh - 1, max(0, int(tile.ty) * int(tile.tile_size)))
    px1 = max(px0 + 1, min(lw, int(tile.tx) * int(tile.tile_size) + int(tile.tile_size)))
    py1 = max(py0 + 1, min(lh, int(tile.ty) * int(tile.tile_size) + int(tile.tile_size)))
    return (px0 / lw, py0 / lh, px1 / lw, py1 / lh)


def _read_fd_all(fd: int, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size if size > 0 else None
    while True:
        chunk_size = 65536 if remaining is None else min(65536, remaining)
        if chunk_size <= 0:
            break
        data = os.read(fd, chunk_size)
        if not data:
            break
        chunks.append(data)
        if remaining is not None:
            remaining -= len(data)
    return b"".join(chunks)
