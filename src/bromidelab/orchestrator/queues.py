"""Per-(user_id, project_id) priority lane queues with coalescing and scoped backpressure."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import threading
from typing import Any, Literal

from bromidelab.contracts import JobKind, JobResult, JobSpec, LaneName
from bromidelab.hardware import get_hardware_profile

ProjectKey = tuple[str, str]
WorkerRole = Literal["live", "export"]

LANE_IN_FLIGHT_CAPS: dict[LaneName, int] = {
    "interactive": 1,
    "prep": 1,
    "thumb": 2,
    "export": 2,
}

LANE_HIGH_WATER: dict[LaneName, int] = {
    "interactive": 0,  # NEVER backpressured
    "prep": 64,
    "thumb": 256,
    "export": 256,
}

_REV_SENSITIVE_KINDS: frozenset[JobKind] = frozenset(
    {"preview", "preview_uncropped", "switching_preview", "roi", "tile"}
)

CoalesceKey = tuple[Any, ...]


def _coalesce_key(spec: JobSpec) -> CoalesceKey:
    """Coalescing key: per-coord for tiles, per-job for exports, (photo_id, kind) otherwise."""
    if spec.kind == "export":
        return (spec.photo_id, spec.kind, spec.job_id)
    if spec.kind == "tile" and spec.tile is not None:
        return (
            spec.photo_id,
            spec.kind,
            int(spec.tile.level),
            int(spec.tile.tx),
            int(spec.tile.ty),
            int(spec.tile.tile_size),
        )
    return (spec.photo_id, spec.kind)

_MAX_CANCELLED_IDS = 4096


class QueueBackpressureError(RuntimeError):
    """Raised when a background lane hits high-water backpressure (never affects interactive)."""

    def __init__(self, lane: LaneName, depth: int, limit: int) -> None:
        super().__init__(f"Lane '{lane}' paused by backpressure ({depth}/{limit})")
        self.lane = lane
        self.depth = depth
        self.limit = limit


@dataclass(slots=True)
class EnqueueOutcome:
    """Result of placing a JobSpec onto a lane queue."""

    spec: JobSpec
    superseded_pending_ids: list[str] = field(default_factory=list)
    stale_in_flight_ids: list[str] = field(default_factory=list)
    backpressured: bool = False
    preempted_same_photo_warm: str | None = None


@dataclass(slots=True)
class _ProjectQueues:
    # interactive coalesces by _coalesce_key (per-coord for tiles, (photo_id, kind) otherwise).
    interactive_pending: OrderedDict[CoalesceKey, JobSpec] = field(default_factory=OrderedDict)
    prep_pending: deque[JobSpec] = field(default_factory=deque)
    thumb_pending: deque[JobSpec] = field(default_factory=deque)
    export_pending: deque[JobSpec] = field(default_factory=deque)
    in_flight: dict[LaneName, dict[str, JobSpec]] = field(
        default_factory=lambda: {
            "interactive": {},
            "prep": {},
            "thumb": {},
            "export": {},
        }
    )
    photo_revs: dict[str, int] = field(default_factory=dict)
    solo_pending: set[str] = field(default_factory=set)  # photos that must run solo after multi-crash


def lane_for_role(role: WorkerRole) -> tuple[LaneName, ...]:
    if role == "export":
        return ("export",)
    return ("interactive", "prep", "thumb")


def role_for_lane(lane: LaneName) -> WorkerRole:
    return "export" if lane == "export" else "live"


class LaneQueueManager:
    """Thread-safe per-(user_id, project_id) job queues enforcing lane isolation and staleness."""

    def __init__(
        self,
        *,
        caps: dict[LaneName, int] | None = None,
        high_water: dict[LaneName, int] | None = None,
    ) -> None:
        self._caps: dict[LaneName, int] = {**LANE_IN_FLIGHT_CAPS, **(caps or {})}
        if caps is not None and "interactive" in caps:
            self._tile_interactive_cap = max(1, int(caps["interactive"]))
        else:
            self._tile_interactive_cap = max(1, int(get_hardware_profile().tile_workers))
        self._high_water: dict[LaneName, int] = {**LANE_HIGH_WATER, **(high_water or {})}
        self._lock = threading.RLock()
        self._projects: dict[ProjectKey, _ProjectQueues] = {}
        self._cancelled: OrderedDict[str, None] = OrderedDict()

    def _pq(self, key: ProjectKey) -> _ProjectQueues:
        pq = self._projects.get(key)
        if pq is None:
            pq = _ProjectQueues()
            self._projects[key] = pq
        return pq

    def _mark_cancelled_locked(self, job_id: str) -> None:
        self._cancelled[job_id] = None
        self._cancelled.move_to_end(job_id)
        while len(self._cancelled) > _MAX_CANCELLED_IDS:
            self._cancelled.popitem(last=False)

    def get_photo_rev(self, key: ProjectKey, photo_id: str) -> int:
        with self._lock:
            return self._pq(key).photo_revs.get(photo_id, 0)

    def sync_photo_rev(self, key: ProjectKey, photo_id: str, rev: int) -> int:
        with self._lock:
            pq = self._pq(key)
            cur = max(pq.photo_revs.get(photo_id, 0), int(rev))
            pq.photo_revs[photo_id] = cur
            return cur

    def bump_photo_rev(self, key: ProjectKey, photo_id: str) -> int:
        with self._lock:
            pq = self._pq(key)
            nxt = pq.photo_revs.get(photo_id, 0) + 1
            pq.photo_revs[photo_id] = nxt
            return nxt

    def mark_suspect_solo(self, key: ProjectKey, photo_ids: list[str]) -> None:
        with self._lock:
            self._pq(key).solo_pending.update(photo_ids)

    def clear_suspect_solo(self, key: ProjectKey, photo_id: str) -> None:
        with self._lock:
            self._pq(key).solo_pending.discard(photo_id)

    def is_suspect_solo(self, key: ProjectKey, photo_id: str) -> bool:
        with self._lock:
            return photo_id in self._pq(key).solo_pending

    def _pending_queue_locked(self, pq: _ProjectQueues, lane: LaneName) -> deque[JobSpec]:
        if lane == "prep":
            return pq.prep_pending
        if lane == "thumb":
            return pq.thumb_pending
        return pq.export_pending

    def is_backpressured(self, key: ProjectKey, lane: LaneName) -> bool:
        limit = self._high_water.get(lane, 0)
        if lane == "interactive" or limit <= 0:
            return False
        with self._lock:
            pq = self._pq(key)
            depth = len(self._pending_queue_locked(pq, lane))
            return depth >= limit

    def enqueue(self, key: ProjectKey, spec: JobSpec, *, front: bool = False) -> EnqueueOutcome:
        """Enqueue a job; coalesces pending interactive/prep/thumb (photo_id, kind) and flags stale in-flight IDs."""
        with self._lock:
            pq = self._pq(key)
            pq.photo_revs[spec.photo_id] = max(pq.photo_revs.get(spec.photo_id, 0), spec.photo_rev)
            superseded: list[str] = []
            stale_in_flight: list[str] = []

            if spec.kind in _REV_SENSITIVE_KINDS:
                for ck, existing in list(pq.interactive_pending.items()):
                    if (
                        existing.photo_id == spec.photo_id
                        and existing.kind in _REV_SENSITIVE_KINDS
                        and existing.photo_rev < spec.photo_rev
                    ):
                        pq.interactive_pending.pop(ck, None)
                        superseded.append(existing.job_id)
                        self._mark_cancelled_locked(existing.job_id)
                kept_prep: deque[JobSpec] = deque()
                for existing in pq.prep_pending:
                    if (
                        existing.photo_id == spec.photo_id
                        and existing.kind in _REV_SENSITIVE_KINDS
                        and existing.photo_rev < spec.photo_rev
                    ):
                        superseded.append(existing.job_id)
                        self._mark_cancelled_locked(existing.job_id)
                    else:
                        kept_prep.append(existing)
                if len(kept_prep) != len(pq.prep_pending):
                    pq.prep_pending.clear()
                    pq.prep_pending.extend(kept_prep)
                for scan_lane in ("interactive", "prep"):
                    for fid, fspec in pq.in_flight[scan_lane].items():
                        if (
                            fid != spec.job_id
                            and fspec.photo_id == spec.photo_id
                            and fspec.kind in _REV_SENSITIVE_KINDS
                            and fspec.photo_rev < spec.photo_rev
                        ):
                            stale_in_flight.append(fid)
                            self._mark_cancelled_locked(fid)

            if spec.lane == "interactive":
                coal_key = _coalesce_key(spec)
                prev = pq.interactive_pending.pop(coal_key, None)
                if prev is not None:
                    superseded.append(prev.job_id)
                    self._mark_cancelled_locked(prev.job_id)
                # Drop any duplicate queued in prep so promoting a prefetched tile never runs it twice.
                # Also drop queued warm_base jobs for other photos when the user interacts with spec.photo_id.
                kept_prep_dup: deque[JobSpec] = deque()
                for existing in pq.prep_pending:
                    if _coalesce_key(existing) == coal_key or (
                        existing.kind == "warm_base" and existing.photo_id != spec.photo_id
                    ):
                        superseded.append(existing.job_id)
                        self._mark_cancelled_locked(existing.job_id)
                    else:
                        kept_prep_dup.append(existing)
                if len(kept_prep_dup) != len(pq.prep_pending):
                    pq.prep_pending.clear()
                    pq.prep_pending.extend(kept_prep_dup)
                if front:
                    pq.interactive_pending[coal_key] = spec
                    pq.interactive_pending.move_to_end(coal_key, last=False)
                else:
                    pq.interactive_pending[coal_key] = spec

                # Mark matching in-flight interactive job stale for immediate KILL_JOB.
                stale_seen = set(stale_in_flight)
                for fid, fspec in pq.in_flight["interactive"].items():
                    if fid == spec.job_id or fid in stale_seen:
                        continue
                    if _coalesce_key(fspec) == coal_key:
                        stale_in_flight.append(fid)
                        stale_seen.add(fid)
                        self._mark_cancelled_locked(fid)
                # Preempt any in-flight warm_base in prep so interactive work yields immediately.
                # Keep same-photo warm_base alive for L0 jobs (roi / L0 tile) so they join FrameCache._inflight.
                preempted_same_photo_warm: str | None = None
                for fid, fspec in pq.in_flight["prep"].items():
                    if fid == spec.job_id or fid in stale_seen:
                        continue
                    if fspec.kind == "warm_base":
                        shares_l0_decode = fspec.photo_id == spec.photo_id and (
                            spec.kind == "roi"
                            or (spec.kind == "tile" and spec.tile is not None and spec.tile.level == 0)
                        )
                        if shares_l0_decode:
                            continue
                        stale_in_flight.append(fid)
                        stale_seen.add(fid)
                        self._mark_cancelled_locked(fid)
                        if fspec.photo_id == spec.photo_id:
                            preempted_same_photo_warm = fspec.photo_id
                return EnqueueOutcome(
                    spec=spec,
                    superseded_pending_ids=superseded,
                    stale_in_flight_ids=stale_in_flight,
                    backpressured=False,
                    preempted_same_photo_warm=preempted_same_photo_warm,
                )

            limit = self._high_water.get(spec.lane, 0)
            q = self._pending_queue_locked(pq, spec.lane)
            # Deduplicate prep and thumb lanes by _coalesce_key so rapid switches/edits/prefetches never flood queues.
            if spec.lane in ("prep", "thumb"):
                coal_key = _coalesce_key(spec)
                kept: deque[JobSpec] = deque()
                for existing in q:
                    if _coalesce_key(existing) == coal_key or (
                        spec.lane == "prep"
                        and spec.kind == "warm_base"
                        and existing.kind == "warm_base"
                        and existing.photo_id != spec.photo_id
                    ):
                        superseded.append(existing.job_id)
                        self._mark_cancelled_locked(existing.job_id)
                    else:
                        kept.append(existing)
                if len(kept) != len(q):
                    q.clear()
                    q.extend(kept)
                if not front and limit > 0 and len(q) >= limit:
                    raise QueueBackpressureError(spec.lane, len(q), limit)
                if front:
                    q.appendleft(spec)
                else:
                    q.append(spec)
                return EnqueueOutcome(
                    spec=spec,
                    superseded_pending_ids=superseded,
                    stale_in_flight_ids=stale_in_flight,
                    backpressured=False,
                )

            if not front and limit > 0 and len(q) >= limit:
                raise QueueBackpressureError(spec.lane, len(q), limit)

            if front:
                q.appendleft(spec)
            else:
                q.append(spec)
            return EnqueueOutcome(spec=spec, backpressured=False)

    def _live_in_flight_count_locked(self, pq: _ProjectQueues) -> int:
        return (
            len(pq.in_flight["interactive"])
            + len(pq.in_flight["prep"])
            + len(pq.in_flight["thumb"])
        )

    def pop_next_for_role(
        self,
        key: ProjectKey,
        role: WorkerRole,
        *,
        dropped_out: list[str] | None = None,
    ) -> JobSpec | None:
        """Select the highest-priority dispatchable job for a worker role honoring lane caps & solo mode."""
        with self._lock:
            pq = self._pq(key)
            if role == "export":
                if len(pq.in_flight["export"]) >= self._caps["export"] or not pq.export_pending:
                    return None
                for fspec in pq.in_flight["export"].values():
                    if fspec.photo_id in pq.solo_pending:
                        return None
                return self._pop_next_export_locked(pq, dropped_out=dropped_out)

            # If a solo suspect photo is currently in flight on LiveWorker, wait for it to finish cleanly.
            for lane in ("interactive", "prep", "thumb"):
                for fspec in pq.in_flight[lane].values():
                    if fspec.photo_id in pq.solo_pending:
                        return None

            # 1. Interactive always has strict top priority.
            # Tiles run concurrently up to self._tile_interactive_cap, while non-tile
            # interactive jobs (preview/roi/switching_preview/...) run exclusively.
            if pq.interactive_pending:
                for ck, pending in list(pq.interactive_pending.items()):
                    if pending.job_id in self._cancelled:
                        pq.interactive_pending.pop(ck, None)
                        if dropped_out is not None:
                            dropped_out.append(pending.job_id)
                        continue
                    if (
                        pending.kind in _REV_SENSITIVE_KINDS
                        and pending.photo_rev < pq.photo_revs.get(pending.photo_id, 0)
                    ):
                        pq.interactive_pending.pop(ck, None)
                        self._mark_cancelled_locked(pending.job_id)
                        if dropped_out is not None:
                            dropped_out.append(pending.job_id)

            in_flight_inter = pq.in_flight["interactive"]
            non_tile_in_flight = any(fspec.kind != "tile" for fspec in in_flight_inter.values())
            if pq.interactive_pending and not non_tile_in_flight:
                urgent_waiting_key: CoalesceKey | None = None
                tile_waiting_key: CoalesceKey | None = None
                preview_waiting_key: CoalesceKey | None = None
                export_waiting_key: CoalesceKey | None = None
                for ck, pending in pq.interactive_pending.items():
                    if pending.kind not in ("tile", "preview", "export"):
                        if urgent_waiting_key is None:
                            urgent_waiting_key = ck
                            break
                    elif pending.kind == "tile":
                        if tile_waiting_key is None:
                            tile_waiting_key = ck
                    elif pending.kind == "preview":
                        if preview_waiting_key is None:
                            preview_waiting_key = ck
                    elif export_waiting_key is None:
                        export_waiting_key = ck

                if urgent_waiting_key is not None:
                    # Stop popping new tiles while an urgent non-tile job waits so it is never starved.
                    if len(in_flight_inter) == 0:
                        spec = pq.interactive_pending[urgent_waiting_key]
                        if spec.photo_id in pq.solo_pending and self._live_in_flight_count_locked(pq) > 0:
                            return None
                        pq.interactive_pending.pop(urgent_waiting_key, None)
                        in_flight_inter[spec.job_id] = spec
                        return spec
                    # Wait for in-flight tiles to drain before launching the urgent non-tile job.
                    return None

                if tile_waiting_key is not None:
                    if len(in_flight_inter) < self._tile_interactive_cap:
                        spec = pq.interactive_pending[tile_waiting_key]
                        if spec.photo_id in pq.solo_pending and self._live_in_flight_count_locked(pq) > 0:
                            return None
                        pq.interactive_pending.pop(tile_waiting_key, None)
                        in_flight_inter[spec.job_id] = spec
                        return spec
                elif preview_waiting_key is not None:
                    # Defer full-frame preview until no tile is waiting or in flight.
                    if len(in_flight_inter) == 0:
                        spec = pq.interactive_pending[preview_waiting_key]
                        if spec.photo_id in pq.solo_pending and self._live_in_flight_count_locked(pq) > 0:
                            return None
                        pq.interactive_pending.pop(preview_waiting_key, None)
                        in_flight_inter[spec.job_id] = spec
                        return spec
                    return None
                elif export_waiting_key is not None:
                    if len(in_flight_inter) == 0:
                        spec = pq.interactive_pending[export_waiting_key]
                        if spec.photo_id in pq.solo_pending and self._live_in_flight_count_locked(pq) > 0:
                            return None
                        pq.interactive_pending.pop(export_waiting_key, None)
                        in_flight_inter[spec.job_id] = spec
                        return spec
                    return None

            # 2. Thumb lane (cap 2) waits until no interactive job is in flight — edited thumbs
            # run half-size RAW decode and enter PriorityComputeGate, so running alongside an
            # interactive tile/preview would contend for compute.
            if (
                len(in_flight_inter) == 0
                and len(pq.in_flight["thumb"]) < self._caps["thumb"]
                and pq.thumb_pending
            ):
                while pq.thumb_pending:
                    spec = pq.thumb_pending.popleft()
                    if spec.job_id in self._cancelled:
                        if dropped_out is not None:
                            dropped_out.append(spec.job_id)
                        continue
                    if spec.photo_id in pq.solo_pending and self._live_in_flight_count_locked(pq) > 0:
                        pq.thumb_pending.appendleft(spec)
                        return None
                    pq.in_flight["thumb"][spec.job_id] = spec
                    return spec

            # Never launch heavy background prep while interactive work is active or pending.
            if pq.interactive_pending or in_flight_inter:
                return None

            # 3. Prep lane (cap 1).
            if len(pq.in_flight["prep"]) < self._caps["prep"] and pq.prep_pending:
                while pq.prep_pending:
                    spec = pq.prep_pending.popleft()
                    if spec.job_id in self._cancelled:
                        if dropped_out is not None:
                            dropped_out.append(spec.job_id)
                        continue
                    if spec.kind in _REV_SENSITIVE_KINDS and spec.photo_rev < pq.photo_revs.get(spec.photo_id, 0):
                        self._mark_cancelled_locked(spec.job_id)
                        if dropped_out is not None:
                            dropped_out.append(spec.job_id)
                        continue
                    if spec.photo_id in pq.solo_pending and self._live_in_flight_count_locked(pq) > 0:
                        pq.prep_pending.appendleft(spec)
                        return None
                    pq.in_flight["prep"][spec.job_id] = spec
                    return spec

            return None

    def focus_interactive_photo(self, key: ProjectKey, active_photo_id: str) -> tuple[list[str], list[JobSpec]]:
        """Cancel queued & in-flight interactive jobs belonging to photos other than active_photo_id."""
        dropped_pending: list[str] = []
        to_kill: list[JobSpec] = []
        with self._lock:
            pq = self._projects.get(key)
            if pq is None:
                return dropped_pending, to_kill
            for ck, spec in list(pq.interactive_pending.items()):
                if spec.kind != "export" and spec.photo_id != active_photo_id:
                    pq.interactive_pending.pop(ck, None)
                    self._mark_cancelled_locked(spec.job_id)
                    dropped_pending.append(spec.job_id)
            for fid, fspec in pq.in_flight["interactive"].items():
                if fspec.kind != "export" and fspec.photo_id != active_photo_id:
                    self._mark_cancelled_locked(fid)
                    to_kill.append(fspec)
        return dropped_pending, to_kill

    def _pop_next_export_locked(
        self, pq: _ProjectQueues, *, dropped_out: list[str] | None = None
    ) -> JobSpec | None:
        while pq.export_pending:
            spec = pq.export_pending.popleft()
            if spec.job_id in self._cancelled:
                if dropped_out is not None:
                    dropped_out.append(spec.job_id)
                continue
            if spec.photo_id in pq.solo_pending and pq.in_flight["export"]:
                pq.export_pending.appendleft(spec)
                return None
            pq.in_flight["export"][spec.job_id] = spec
            return spec
        return None

    def complete_job(self, key: ProjectKey, job_id: str) -> JobSpec | None:
        with self._lock:
            pq = self._pq(key)
            for lane_map in pq.in_flight.values():
                if job_id in lane_map:
                    return lane_map.pop(job_id)
        return None

    def update_in_flight_epoch(self, key: ProjectKey, job_id: str, worker_epoch: int) -> JobSpec | None:
        with self._lock:
            pq = self._pq(key)
            for lane_map in pq.in_flight.values():
                spec = lane_map.get(job_id)
                if spec is not None:
                    updated = spec.model_copy(update={"worker_epoch": int(worker_epoch)})
                    lane_map[job_id] = updated
                    return updated
        return None

    def clear_worker_in_flight(self, key: ProjectKey, role: WorkerRole) -> list[JobSpec]:
        with self._lock:
            pq = self._pq(key)
            cleared: list[JobSpec] = []
            for lane in lane_for_role(role):
                cleared.extend(pq.in_flight[lane].values())
                pq.in_flight[lane].clear()
            return cleared

    def prune_pending_thumbs(self, key: ProjectKey, keep_photo_ids: set[str]) -> list[JobSpec]:
        """Drop pending thumb jobs outside the active viewport+overscan window."""
        dropped: list[JobSpec] = []
        with self._lock:
            pq = self._projects.get(key)
            if pq is None or not pq.thumb_pending:
                return []
            kept: deque[JobSpec] = deque()
            while pq.thumb_pending:
                spec = pq.thumb_pending.popleft()
                if spec.photo_id in keep_photo_ids:
                    kept.append(spec)
                else:
                    self._mark_cancelled_locked(spec.job_id)
                    dropped.append(spec)
            pq.thumb_pending = kept
        return dropped

    def drain_role_pending(self, key: ProjectKey, role: WorkerRole) -> list[JobSpec]:
        """Cancel and remove all pending jobs for (key, role); returns drained specs."""
        drained: list[JobSpec] = []
        with self._lock:
            pq = self._projects.get(key)
            if pq is None:
                return []
            for lane in lane_for_role(role):
                if lane == "interactive":
                    for spec in pq.interactive_pending.values():
                        self._mark_cancelled_locked(spec.job_id)
                        drained.append(spec)
                    pq.interactive_pending.clear()
                else:
                    q = self._pending_queue_locked(pq, lane)
                    for spec in q:
                        self._mark_cancelled_locked(spec.job_id)
                        drained.append(spec)
                    q.clear()
        return drained

    def reset_project(self, key: ProjectKey) -> list[JobSpec]:
        """Cancel/clear all pending & in-flight jobs and reset photo_revs; returns in-flight specs to kill."""
        to_kill: list[JobSpec] = []
        with self._lock:
            pq = self._projects.get(key)
            if pq is None:
                return []
            for spec in pq.interactive_pending.values():
                self._mark_cancelled_locked(spec.job_id)
            pq.interactive_pending.clear()
            for lane in ("prep", "thumb", "export"):
                q = self._pending_queue_locked(pq, lane)
                for spec in q:
                    self._mark_cancelled_locked(spec.job_id)
                q.clear()
            for lane_map in pq.in_flight.values():
                for spec in lane_map.values():
                    self._mark_cancelled_locked(spec.job_id)
                    to_kill.append(spec)
                lane_map.clear()
            pq.photo_revs.clear()
            pq.solo_pending.clear()
        return to_kill

    def cancel_job(self, job_id: str) -> tuple[bool, JobSpec | None, bool]:
        """Cancel a pending or in-flight job. Returns (found, spec, was_in_flight)."""
        with self._lock:
            for pq in self._projects.values():
                for lane_map in pq.in_flight.values():
                    spec = lane_map.get(job_id)
                    if spec is not None:
                        self._mark_cancelled_locked(job_id)
                        return True, spec, True
                for ck, spec in list(pq.interactive_pending.items()):
                    if spec.job_id == job_id:
                        self._mark_cancelled_locked(job_id)
                        pq.interactive_pending.pop(ck, None)
                        return True, spec, False
                for lane in ("prep", "thumb", "export"):
                    q = self._pending_queue_locked(pq, lane)
                    kept = deque(s for s in q if s.job_id != job_id)
                    if len(kept) != len(q):
                        found_spec = next(s for s in q if s.job_id == job_id)
                        self._mark_cancelled_locked(job_id)
                        q.clear()
                        q.extend(kept)
                        return True, found_spec, False
            return False, None, False

    def cancel_session_jobs(
        self,
        key: ProjectKey,
        *,
        stale_session_epoch: int,
        lanes: tuple[LaneName, ...] = ("interactive",),
    ) -> list[JobSpec]:
        """Cancel pending and in-flight jobs matching an old session epoch; returns in-flight specs to kill."""
        to_kill: list[JobSpec] = []
        cancel_exports = "export" in lanes
        with self._lock:
            pq = self._pq(key)
            for lane in lanes:
                if lane == "interactive":
                    for ck, spec in list(pq.interactive_pending.items()):
                        if (cancel_exports or spec.kind != "export") and spec.session_epoch <= stale_session_epoch:
                            self._mark_cancelled_locked(spec.job_id)
                            pq.interactive_pending.pop(ck, None)
                else:
                    q = self._pending_queue_locked(pq, lane)
                    kept: deque[JobSpec] = deque()
                    for spec in q:
                        if (cancel_exports or spec.kind != "export") and spec.session_epoch <= stale_session_epoch:
                            self._mark_cancelled_locked(spec.job_id)
                        else:
                            kept.append(spec)
                    q.clear()
                    q.extend(kept)
                for fspec in pq.in_flight[lane].values():
                    if (cancel_exports or fspec.kind != "export") and fspec.session_epoch <= stale_session_epoch:
                        self._mark_cancelled_locked(fspec.job_id)
                        to_kill.append(fspec)
        return to_kill

    def cancel_photo_jobs(
        self,
        key: ProjectKey,
        photo_id: str,
        *,
        lanes: tuple[LaneName, ...] = ("interactive",),
        kinds: frozenset[JobKind] | None = None,
    ) -> list[JobSpec]:
        """Cancel pending/in-flight jobs for a photo; returns in-flight specs needing KILL_JOB."""
        to_kill: list[JobSpec] = []
        cancel_exports = ("export" in lanes) or (kinds is not None and "export" in kinds)
        with self._lock:
            pq = self._pq(key)
            for lane in lanes:
                if lane == "interactive":
                    for ck, spec in list(pq.interactive_pending.items()):
                        if (
                            spec.photo_id == photo_id
                            and (cancel_exports or spec.kind != "export")
                            and (kinds is None or spec.kind in kinds)
                        ):
                            self._mark_cancelled_locked(spec.job_id)
                            pq.interactive_pending.pop(ck, None)
                else:
                    q = self._pending_queue_locked(pq, lane)
                    kept: deque[JobSpec] = deque()
                    for spec in q:
                        if (
                            spec.photo_id == photo_id
                            and (cancel_exports or spec.kind != "export")
                            and (kinds is None or spec.kind in kinds)
                        ):
                            self._mark_cancelled_locked(spec.job_id)
                        else:
                            kept.append(spec)
                    q.clear()
                    q.extend(kept)
                for fspec in pq.in_flight[lane].values():
                    if (
                        fspec.photo_id == photo_id
                        and (cancel_exports or fspec.kind != "export")
                        and (kinds is None or fspec.kind in kinds)
                    ):
                        self._mark_cancelled_locked(fspec.job_id)
                        to_kill.append(fspec)
        return to_kill

    def cancel_export_batch(self, key: ProjectKey, export_id: str) -> list[JobSpec]:
        """Cancel all pending/in-flight export jobs belonging to export_id across export & live lanes."""
        to_kill: list[JobSpec] = []
        with self._lock:
            pq = self._pq(key)
            kept: deque[JobSpec] = deque()
            for spec in pq.export_pending:
                if spec.export_id == export_id:
                    self._mark_cancelled_locked(spec.job_id)
                else:
                    kept.append(spec)
            pq.export_pending.clear()
            pq.export_pending.extend(kept)
            for ck, spec in list(pq.interactive_pending.items()):
                if spec.export_id == export_id:
                    pq.interactive_pending.pop(ck, None)
                    self._mark_cancelled_locked(spec.job_id)
            for scan_lane in ("export", "interactive"):
                for fspec in pq.in_flight[scan_lane].values():
                    if fspec.export_id == export_id:
                        self._mark_cancelled_locked(fspec.job_id)
                        to_kill.append(fspec)
        return to_kill

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancelled

    def is_stale_result(
        self,
        key: ProjectKey,
        result: JobResult,
        *,
        live_epoch: int,
        export_epoch: int,
        session_epoch: int,
    ) -> bool:
        """Drop cancelled, wrong-epoch, or superseded-photo_rev results cleanly."""
        with self._lock:
            if result.job_id in self._cancelled:
                return True
            expected_worker_epoch = export_epoch if result.lane == "export" else live_epoch
            if expected_worker_epoch > 0 and result.worker_epoch != expected_worker_epoch:
                return True
            if result.lane == "interactive" and result.session_epoch != session_epoch:
                return True
            if result.kind in _REV_SENSITIVE_KINDS:
                pq = self._pq(key)
                if result.photo_rev < pq.photo_revs.get(result.photo_id, 0):
                    return True
            return False

    def pending_count(self, key: ProjectKey, role: WorkerRole | None = None) -> int:
        with self._lock:
            pq = self._pq(key)
            if role == "export":
                return len(pq.export_pending)
            if role == "live":
                return len(pq.interactive_pending) + len(pq.prep_pending) + len(pq.thumb_pending)
            return (
                len(pq.interactive_pending)
                + len(pq.prep_pending)
                + len(pq.thumb_pending)
                + len(pq.export_pending)
            )

    def in_flight_specs(self, key: ProjectKey, role: WorkerRole | None = None) -> list[JobSpec]:
        with self._lock:
            pq = self._pq(key)
            lanes = lane_for_role(role) if role is not None else ("interactive", "prep", "thumb", "export")
            out: list[JobSpec] = []
            for lane in lanes:
                out.extend(pq.in_flight[lane].values())
            return out

    def stats(self, key: ProjectKey) -> dict[str, Any]:
        with self._lock:
            pq = self._pq(key)
            return {
                "interactive": {
                    "pending": len(pq.interactive_pending),
                    "in_flight": len(pq.in_flight["interactive"]),
                    "cap": self._tile_interactive_cap,
                    "backpressured": False,
                },
                "prep": {
                    "pending": len(pq.prep_pending),
                    "in_flight": len(pq.in_flight["prep"]),
                    "cap": self._caps["prep"],
                    "backpressured": len(pq.prep_pending) >= self._high_water["prep"],
                },
                "thumb": {
                    "pending": len(pq.thumb_pending),
                    "in_flight": len(pq.in_flight["thumb"]),
                    "cap": self._caps["thumb"],
                    "backpressured": len(pq.thumb_pending) >= self._high_water["thumb"],
                },
                "export": {
                    "pending": len(pq.export_pending),
                    "in_flight": len(pq.in_flight["export"]),
                    "cap": self._caps["export"],
                    "backpressured": len(pq.export_pending) >= self._high_water["export"],
                },
            }
