"""Single-flight refcounted FrameCache and PriorityComputeGate for BromideLab workers.

DEADLOCK INVARIANT: Workers MUST call FrameCache.acquire() OUTSIDE PriorityComputeGate.acquire()
so a waiting decode never blocks an interactive render behind a background thread.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import threading

from bromidelab.pipeline.context import (
    CancelledError,
    CancelToken,
    DecodedSource,
    FullFrameAnalysis,
)

FrameKey = tuple[str, str, bool]  # (photo_id, source_fp.token(), half_size)


@dataclass
class _FrameEntry:
    key: FrameKey
    decoded: DecodedSource
    analysis: FullFrameAnalysis
    refcount: int = 0


@dataclass
class _InflightSlot:
    event: threading.Event = field(default_factory=threading.Event)
    waiters: int = 0
    done: bool = False
    invalidated: bool = False
    entry: _FrameEntry | None = None
    error: BaseException | None = None


class FrameLease:
    """Idempotent context-managed pin preventing LRU eviction while a frame is in use."""

    def __init__(self, cache: FrameCache, key: FrameKey, entry: _FrameEntry) -> None:
        self._cache: FrameCache | None = cache
        self.key: FrameKey = key
        self._entry: _FrameEntry = entry
        self.decoded: DecodedSource = entry.decoded
        self.analysis: FullFrameAnalysis = entry.analysis
        self._lock = threading.Lock()
        self._released = False

    @property
    def value(self) -> tuple[DecodedSource, FullFrameAnalysis]:
        return self.decoded, self.analysis

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            cache = self._cache
            entry = self._entry
            self._cache = None
        if cache is not None:
            cache._release_entry(self.key, entry)

    def __enter__(self) -> FrameLease:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.release()


class FrameCache:
    """Bounded, refcounted, single-flight LRU cache for (DecodedSource, FullFrameAnalysis)."""

    def __init__(self, max_frames: int = 6, max_half_frames: int = 12) -> None:
        self.max_frames = max(0, int(max_frames))
        self.max_half_frames = max(0, int(max_half_frames))
        self._lock = threading.Lock()
        self._entries: OrderedDict[FrameKey, _FrameEntry] = OrderedDict()
        self._inflight: dict[FrameKey, _InflightSlot] = {}

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    def stats(self) -> dict[str, int]:
        """Return a snapshot of current memory-cache occupancy and limits."""
        with self._lock:
            return {
                "entries": len(self._entries),
                "inflight": len(self._inflight),
                "max_frames": self.max_frames,
                "max_half_frames": self.max_half_frames,
            }

    def acquire(
        self,
        key: FrameKey,
        loader_fn: Callable[[], tuple[DecodedSource, FullFrameAnalysis]],
        *,
        cancel: CancelToken | None = None,
    ) -> FrameLease:
        """Acquire a pinned FrameLease, deduplicating concurrent decodes across threads.

        Waiters join an in-flight decode instead of double-decoding. If a leader is
        cancelled by its own token while a non-cancelled waiter is joined, the waiter
        retries and becomes the new leader.
        """
        while True:
            if cancel is not None:
                cancel.raise_if_cancelled("frame_cache")

            role: str
            slot: _InflightSlot | None = None
            with self._lock:
                existing = self._entries.get(key)
                if existing is not None:
                    self._entries.move_to_end(key)
                    existing.refcount += 1
                    return FrameLease(self, key, existing)

                inflight = self._inflight.get(key)
                if inflight is not None and not inflight.invalidated:
                    inflight.waiters += 1
                    slot = inflight
                    role = "waiter"
                else:
                    slot = _InflightSlot()
                    self._inflight[key] = slot
                    role = "leader"

            if role == "waiter":
                assert slot is not None
                retry = False
                while not slot.event.is_set():
                    if cancel is not None and cancel.is_cancelled():
                        with self._lock:
                            if not slot.done:
                                slot.waiters = max(0, slot.waiters - 1)
                                raise CancelledError("Cancelled while waiting for frame decode")
                            # Leader finished right as we checked cancel; reconcile handed-off pin.
                            if slot.error is None and not slot.invalidated and slot.entry is not None:
                                slot.entry.refcount = max(0, slot.entry.refcount - 1)
                                self._evict_tier_locked(key[2])
                            raise CancelledError("Cancelled while waiting for frame decode")
                    slot.event.wait(timeout=0.05)

                with self._lock:
                    if slot.error is not None:
                        if isinstance(slot.error, CancelledError) and (
                            cancel is None or not cancel.is_cancelled()
                        ):
                            retry = True
                        else:
                            raise slot.error
                    elif slot.invalidated:
                        if cancel is not None and cancel.is_cancelled():
                            raise CancelledError("Cancelled after invalidated frame decode")
                        retry = True
                    else:
                        assert slot.entry is not None
                        entry = slot.entry
                        if cancel is not None and cancel.is_cancelled():
                            entry.refcount = max(0, entry.refcount - 1)
                            self._evict_tier_locked(key[2])
                            raise CancelledError("Cancelled after joining frame decode")
                        if entry.key in self._entries:
                            self._entries.move_to_end(entry.key)
                        return FrameLease(self, key, entry)

                if retry:
                    continue

            # Leader path: decode OUTSIDE self._lock (and caller runs OUTSIDE PriorityComputeGate).
            assert slot is not None
            try:
                decoded, analysis = loader_fn()
            except BaseException as exc:
                with self._lock:
                    slot.error = exc
                    slot.done = True
                    if self._inflight.get(key) is slot:
                        self._inflight.pop(key, None)
                    slot.event.set()
                raise

            retry_leader = False
            with self._lock:
                if slot.invalidated:
                    slot.entry = None
                    slot.done = True
                    if self._inflight.get(key) is slot:
                        self._inflight.pop(key, None)
                    slot.event.set()
                    if cancel is not None and cancel.is_cancelled():
                        raise CancelledError("Cancelled after invalidated frame decode")
                    retry_leader = True
                else:
                    # Hand off 1 pin for leader + 1 pin per currently waiting thread atomically.
                    entry = _FrameEntry(
                        key=key,
                        decoded=decoded,
                        analysis=analysis,
                        refcount=1 + slot.waiters,
                    )
                    prev = self._entries.get(key)
                    if prev is not None:
                        entry.refcount += prev.refcount
                    self._entries[key] = entry
                    self._entries.move_to_end(key)
                    slot.entry = entry
                    slot.done = True
                    if self._inflight.get(key) is slot:
                        self._inflight.pop(key, None)
                    slot.event.set()

                    if cancel is not None and cancel.is_cancelled():
                        entry.refcount = max(0, entry.refcount - 1)
                        self._evict_tier_locked(key[2])
                        raise CancelledError("Cancelled after frame decode")

                    self._evict_tier_locked(key[2])
                    return FrameLease(self, key, entry)

            if retry_leader:
                continue

    def _release_entry(self, key: FrameKey, entry: _FrameEntry | None = None) -> None:
        with self._lock:
            current = self._entries.get(key)
            if current is None or (entry is not None and current is not entry):
                return
            current.refcount = max(0, current.refcount - 1)
            if current.refcount == 0:
                self._evict_tier_locked(key[2])

    def _evict_tier_locked(self, half_size: bool) -> None:
        limit = self.max_half_frames if half_size else self.max_frames
        tier_keys = [k for k in self._entries.keys() if bool(k[2]) is bool(half_size)]
        excess = len(tier_keys) - limit
        if excess <= 0:
            return
        for key in tier_keys:
            if excess <= 0:
                break
            entry = self._entries.get(key)
            if entry is None or entry.refcount > 0:
                continue
            self._entries.pop(key, None)
            excess -= 1

    def invalidate_photo(self, photo_id: str) -> int:
        """Remove cached frames for photo_id unconditionally (live FrameLeases keep direct refs)."""
        removed = 0
        with self._lock:
            for key in list(self._entries.keys()):
                if key[0] != photo_id:
                    continue
                self._entries.pop(key, None)
                removed += 1
            for key, slot in self._inflight.items():
                if key[0] == photo_id:
                    slot.invalidated = True
        return removed

    def clear(self) -> int:
        """Drop all unpinned cached frames."""
        removed = 0
        with self._lock:
            for key in list(self._entries.keys()):
                entry = self._entries.get(key)
                if entry is not None and entry.refcount == 0:
                    self._entries.pop(key, None)
                    removed += 1
        return removed


class PriorityComputeGate:
    """Priority-aware bounded gate ensuring interactive work always preempts background entry."""

    def __init__(self, interactive_permits: int = 1, bg_permits: int = 1) -> None:
        self._interactive_permits = max(1, int(interactive_permits))
        self._bg_permits = max(1, int(bg_permits))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active_interactive = 0
        self._active_bg = 0
        self._waiting_interactive = 0

    @contextmanager
    def acquire(
        self,
        lane: str,
        *,
        cancel: CancelToken | None = None,
    ) -> Iterator[None]:
        """Acquire a compute permit for lane; interactive always beats waiting bg threads."""
        is_interactive = lane == "interactive"
        acquired = False
        waiting_counted = False
        with self._cond:
            try:
                if is_interactive:
                    self._waiting_interactive += 1
                    waiting_counted = True
                    while self._active_interactive >= self._interactive_permits:
                        if cancel is not None:
                            cancel.raise_if_cancelled("compute_gate")
                        self._cond.wait(timeout=0.05)
                    if cancel is not None:
                        cancel.raise_if_cancelled("compute_gate")
                    self._waiting_interactive -= 1
                    waiting_counted = False
                    self._active_interactive += 1
                    acquired = True
                else:
                    while (
                        self._active_bg >= self._bg_permits
                        or self._waiting_interactive > 0
                        or self._active_interactive > 0
                    ):
                        if cancel is not None:
                            cancel.raise_if_cancelled("compute_gate")
                        self._cond.wait(timeout=0.05)
                    if cancel is not None:
                        cancel.raise_if_cancelled("compute_gate")
                    self._active_bg += 1
                    acquired = True
            except BaseException:
                if waiting_counted:
                    self._waiting_interactive = max(0, self._waiting_interactive - 1)
                    self._cond.notify_all()
                raise

        try:
            yield
        finally:
            if acquired:
                with self._cond:
                    if is_interactive:
                        self._active_interactive = max(0, self._active_interactive - 1)
                    else:
                        self._active_bg = max(0, self._active_bg - 1)
                    self._cond.notify_all()
