"""Pixel-blind Orchestrator-local per-project state store with gesture-boundary Undo/Redo.

Stores state strictly under <root>/<project_id>/ using atomic temp -> fsync -> os.replace().

STRICT INVARIANT: This module MUST NOT import numpy, cv2, PIL, rawpy, pyoidn,
scipy, colour, bromidelab.adapters, or bromidelab.pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any

from bromidelab.contracts import (
    EditParams,
    PhotoState,
    SceneTelemetry,
    canonicalize_edits,
)
from bromidelab.fs_utils import atomic_write_json as _fs_atomic_write_json

logger = logging.getLogger("bromidelab.state_store")

MAX_UNDO_ENTRIES = 40
MAX_BATCH_UNDO_ENTRIES = 20
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_DEFAULT_STATE = PhotoState()


def _diff_edit_dicts(before: EditParams, after: EditParams) -> tuple[dict[str, Any], dict[str, Any]]:
    b = before.model_dump(mode="json")
    a = after.model_dump(mode="json")
    b_diff: dict[str, Any] = {}
    a_diff: dict[str, Any] = {}
    for key in a:
        bv = b.get(key)
        av = a.get(key)
        if bv != av:
            b_diff[key] = bv
            a_diff[key] = av
    return b_diff, a_diff


def _apply_edit_diff(base: EditParams, diff: dict[str, Any]) -> EditParams:
    merged = base.model_dump(mode="json")
    merged.update(diff)
    return EditParams.sanitize(merged)


_VALID_CULL = frozenset({"unflagged", "picked", "rejected"})
_CULL_LABELS = {"picked": "Pick", "rejected": "Reject", "unflagged": "Unflag"}


@dataclass
class _BatchEntry:
    label: str
    seq: int
    changes: dict[str, tuple[dict[str, Any], dict[str, Any]]]
    cull_changes: dict[str, tuple[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "label": self.label,
            "seq": self.seq,
            "changes": {pid: [b, a] for pid, (b, a) in self.changes.items()},
        }
        if self.cull_changes:
            out["cull_changes"] = {pid: [b, a] for pid, (b, a) in self.cull_changes.items()}
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> _BatchEntry | None:
        if not isinstance(raw, dict):
            return None
        label = str(raw.get("label") or "").strip()
        if not label:
            return None
        try:
            seq = max(0, int(raw.get("seq", 0)))
        except (TypeError, ValueError):
            return None
        changes: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        changes_raw = raw.get("changes")
        if isinstance(changes_raw, dict):
            for pid, pair in changes_raw.items():
                if not isinstance(pid, str) or not _SAFE_ID_RE.fullmatch(pid):
                    continue
                if not isinstance(pair, list) or len(pair) != 2:
                    continue
                if not isinstance(pair[0], dict) or not isinstance(pair[1], dict):
                    continue
                changes[pid] = (dict(pair[0]), dict(pair[1]))
        cull_changes: dict[str, tuple[str, str]] = {}
        cull_raw = raw.get("cull_changes")
        if isinstance(cull_raw, dict):
            for pid, pair in cull_raw.items():
                if not isinstance(pid, str) or not _SAFE_ID_RE.fullmatch(pid):
                    continue
                if not isinstance(pair, list) or len(pair) != 2:
                    continue
                b_val, a_val = str(pair[0]), str(pair[1])
                if b_val in _VALID_CULL and a_val in _VALID_CULL:
                    cull_changes[pid] = (b_val, a_val)
        if not changes and not cull_changes:
            return None
        return cls(label=label, seq=seq, changes=changes, cull_changes=cull_changes)


@dataclass
class HistoryStepResult:
    state: PhotoState
    photo_rev: int
    can_undo: bool
    can_redo: bool
    is_batch: bool = False
    is_cull_only: bool = False
    batch_label: str | None = None
    active_changed: bool = False
    changed: list[tuple[str, PhotoState, int]] = field(default_factory=list)


def _validate_id(raw: str, label: str) -> str:
    if not raw or raw in (".", "..") or not _SAFE_ID_RE.fullmatch(raw):
        raise ValueError(f"Unsafe {label}: {raw!r}")
    return raw


def _atomic_write_json(dest: Path, obj: Any) -> None:
    _fs_atomic_write_json(dest, obj, indent=None, hidden_tmp=False)


def _load_json_or_quarantine(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        backup = path.with_name(f"{path.name}.corrupt.{int(time.time())}")
        logger.warning("Corrupt state file %s (%s); renaming to %s", path, exc, backup)
        try:
            path.replace(backup)
        except OSError:
            pass
        return None


def _sanitize_edits(edits: EditParams | dict[str, Any]) -> EditParams:
    if isinstance(edits, EditParams):
        return EditParams.sanitize(edits.model_dump())
    return EditParams.sanitize(dict(edits))


@dataclass
class _PhotoRecord:
    state: PhotoState = field(default_factory=PhotoState)
    photo_rev: int = 0
    applied_client_seq: int = 0
    quarantined: bool = False
    crash_count: int = 0
    last_error: str = ""
    undo_stack: list[EditParams] = field(default_factory=list)
    redo_stack: list[EditParams] = field(default_factory=list)
    undo_seqs: list[int] = field(default_factory=list)
    redo_seqs: list[int] = field(default_factory=list)
    active_gesture_id: str | None = None
    history_loaded: bool = False

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.model_dump(mode="json"),
            "photo_rev": self.photo_rev,
            "quarantined": self.quarantined,
            "crash_count": self.crash_count,
            "last_error": self.last_error,
        }

    def to_history_dict(self) -> dict[str, Any]:
        return {
            "undo": [item.model_dump(mode="json") for item in self.undo_stack],
            "redo": [item.model_dump(mode="json") for item in self.redo_stack],
            "undo_seqs": list(self.undo_seqs),
            "redo_seqs": list(self.redo_seqs),
        }


@dataclass
class _ProjectBucket:
    project_id: str
    directory: Path
    photos: dict[str, _PhotoRecord] = field(default_factory=dict)
    telemetry: dict[str, SceneTelemetry] = field(default_factory=dict)
    batch_undo: list[_BatchEntry] = field(default_factory=list)
    batch_redo: list[_BatchEntry] = field(default_factory=list)
    cull_undo: list[_BatchEntry] = field(default_factory=list)
    cull_redo: list[_BatchEntry] = field(default_factory=list)
    op_seq: int = 0
    loaded: bool = False
    telemetry_loaded: bool = False
    batch_history_loaded: bool = False


class ProjectStateStore:
    """Thread-safe atomic JSON store for per-project photo state, telemetry, and Undo/Redo."""

    def __init__(
        self,
        root: Path,
        project_id: str = "default",
        *,
        max_undo: int = MAX_UNDO_ENTRIES,
    ) -> None:
        self.root = Path(root)
        self.max_undo = max(1, int(max_undo))
        self.max_batch_undo = min(self.max_undo, MAX_BATCH_UNDO_ENTRIES)
        self._lock = threading.RLock()
        self._project_id = _validate_id(project_id, "project_id")
        self._projects: dict[str, _ProjectBucket] = {}
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def project_id(self) -> str:
        with self._lock:
            return self._project_id

    def apply_edit(
        self,
        photo_id: str,
        edits: EditParams | dict[str, Any],
        *,
        client_seq: int = 0,
        gesture_id: str | None = None,
        commit_gesture: bool = True,
        persist: bool = True,
    ) -> tuple[PhotoState, int, bool]:
        """Apply monotonic edit mutation with gesture-boundary Undo coalescing.

        Returns (state_copy, photo_rev, applied). If client_seq > 0 and
        client_seq <= applied_client_seq, returns (state_copy, photo_rev, False).
        """
        pid = _validate_id(photo_id, "photo_id")
        seq = int(client_seq)
        clean_edits = _sanitize_edits(edits)

        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            rec = self._get_record_locked(bucket, pid, load_history=True)

            if seq > 0 and seq <= rec.applied_client_seq:
                return rec.state.model_copy(deep=True), rec.photo_rev, False

            prev_edits = rec.state.edits.model_copy(deep=True)
            prev_canon = canonicalize_edits(prev_edits)
            next_canon = canonicalize_edits(clean_edits)
            changed = prev_canon != next_canon
            history_dirty = False
            batch_dirty = False

            if gesture_id:
                if rec.active_gesture_id != gesture_id:
                    if changed:
                        # Snapshot pre_gesture_edits on the FIRST changing frame of a new
                        # gesture so Export before pointerup never loses the undo boundary,
                        # and no-op gestures never wipe redo_stack.
                        self._push_undo_locked(bucket, rec, prev_edits)
                        self._clear_redo_locked(rec)
                        if bucket.batch_redo:
                            bucket.batch_redo.clear()
                            batch_dirty = True
                        rec.active_gesture_id = gesture_id
                        history_dirty = True
                if commit_gesture and rec.active_gesture_id == gesture_id:
                    rec.active_gesture_id = None
                    # Drop no-op gesture if user dragged right back to starting value.
                    if rec.undo_stack and canonicalize_edits(rec.undo_stack[-1]) == next_canon:
                        rec.undo_stack.pop()
                        if rec.undo_seqs:
                            rec.undo_seqs.pop()
                    history_dirty = True
            else:
                if rec.active_gesture_id is not None:
                    rec.active_gesture_id = None
                    history_dirty = True
                if changed:
                    self._push_undo_locked(bucket, rec, prev_edits)
                    self._clear_redo_locked(rec)
                    if bucket.batch_redo:
                        bucket.batch_redo.clear()
                        batch_dirty = True
                    history_dirty = True

            if changed:
                rec.state.edits = clean_edits
                rec.photo_rev += 1
            if seq > 0:
                rec.applied_client_seq = seq

            if persist and changed:
                self._persist_state_locked(bucket)
            if history_dirty:
                self._persist_history_locked(bucket, pid, rec)
            if batch_dirty:
                self._persist_batch_history_locked(bucket)

            return rec.state.model_copy(deep=True), rec.photo_rev, True

    def apply_batch(
        self,
        targets: list[tuple[str, EditParams]],
        *,
        label: str = "Sync All",
    ) -> list[tuple[str, PhotoState, int]]:
        """Apply per-photo edits as one project-wide undoable batch entry."""
        clean_targets = [(_validate_id(pid, "photo_id"), _sanitize_edits(edits)) for pid, edits in targets]
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            max_seen_seq = bucket.op_seq
            changes: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
            rows: list[tuple[str, PhotoState, int]] = []
            dirty_history: list[tuple[str, _PhotoRecord]] = []

            for pid, next_edits in clean_targets:
                rec = self._get_record_locked(bucket, pid, load_history=(bucket.op_seq == 0))
                if rec.undo_seqs:
                    max_seen_seq = max(max_seen_seq, rec.undo_seqs[-1])
                if rec.redo_seqs:
                    max_seen_seq = max(max_seen_seq, rec.redo_seqs[-1])
                prev_edits = rec.state.edits.model_copy(deep=True)
                if canonicalize_edits(prev_edits) == canonicalize_edits(next_edits):
                    continue
                b_diff, a_diff = _diff_edit_dicts(prev_edits, next_edits)
                if not a_diff:
                    continue
                had_history_dirty = rec.active_gesture_id is not None or bool(rec.redo_stack)
                rec.active_gesture_id = None
                self._clear_redo_locked(rec)
                if had_history_dirty:
                    dirty_history.append((pid, rec))
                rec.state.edits = next_edits
                rec.photo_rev += 1
                changes[pid] = (b_diff, a_diff)
                rows.append((pid, rec.state.model_copy(deep=True), rec.photo_rev))

            if changes:
                bucket.op_seq = max_seen_seq + 1
                bucket.batch_undo.append(_BatchEntry(label=label, seq=bucket.op_seq, changes=changes))
                if len(bucket.batch_undo) > self.max_batch_undo:
                    del bucket.batch_undo[: len(bucket.batch_undo) - self.max_batch_undo]
                bucket.batch_redo.clear()
                self._persist_state_locked(bucket)
                for pid, rec in dirty_history:
                    self._persist_history_locked(bucket, pid, rec)
                self._persist_batch_history_locked(bucket)
            return rows

    def reset_all_edits(
        self,
        photo_ids: list[str],
        *,
        label: str = "Reset All",
    ) -> list[tuple[str, PhotoState, int]]:
        """Reset develop edits across photo_ids to defaults as one undoable batch."""
        defaults = EditParams()
        targets = [(pid, defaults) for pid in photo_ids]
        return self.apply_batch(targets, label=label)

    def _step_history(
        self,
        photo_id: str,
        *,
        is_undo: bool,
        client_seq: int = 0,
        scope: str = "develop",
    ) -> HistoryStepResult:
        pid = _validate_id(photo_id, "photo_id")
        seq = int(client_seq)
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            rec = self._get_record_locked(bucket, pid, load_history=True)
            if scope == "library":
                cull_src = bucket.cull_undo if is_undo else bucket.cull_redo
                cull_dst = bucket.cull_redo if is_undo else bucket.cull_undo
                cull_dirty = False
                while cull_src:
                    entry = cull_src.pop()
                    cull_dirty = True
                    changed_rows, _, applied_culls, _ = self._apply_batch_entry_locked(
                        bucket, entry, is_undo=is_undo
                    )
                    if not applied_culls:
                        continue
                    cull_dst.append(
                        _BatchEntry(
                            label=entry.label,
                            seq=entry.seq,
                            changes={},
                            cull_changes=applied_culls,
                        )
                    )
                    if len(cull_dst) > self.max_batch_undo:
                        del cull_dst[: len(cull_dst) - self.max_batch_undo]
                    self._persist_state_locked(bucket)
                    self._persist_batch_history_locked(bucket)
                    return HistoryStepResult(
                        state=rec.state.model_copy(deep=True),
                        photo_rev=rec.photo_rev,
                        can_undo=bool(bucket.cull_undo),
                        can_redo=bool(bucket.cull_redo),
                        is_batch=True,
                        is_cull_only=True,
                        batch_label=entry.label,
                        active_changed=False,
                        changed=changed_rows,
                    )
                if cull_dirty:
                    self._persist_batch_history_locked(bucket)
                return HistoryStepResult(
                    state=rec.state.model_copy(deep=True),
                    photo_rev=rec.photo_rev,
                    can_undo=bool(bucket.cull_undo),
                    can_redo=bool(bucket.cull_redo),
                    is_batch=True,
                    is_cull_only=True,
                )

            if seq > 0 and seq <= rec.applied_client_seq:
                can_u, can_r = self._can_undo_redo_locked(bucket, rec)
                return HistoryStepResult(
                    state=rec.state.model_copy(deep=True),
                    photo_rev=rec.photo_rev,
                    can_undo=can_u,
                    can_redo=can_r,
                )
            rec.active_gesture_id = None
            if seq > 0:
                rec.applied_client_seq = max(rec.applied_client_seq, seq)

            photo_stack = rec.undo_stack if is_undo else rec.redo_stack
            photo_seqs = rec.undo_seqs if is_undo else rec.redo_seqs
            other_stack = rec.redo_stack if is_undo else rec.undo_stack
            other_seqs = rec.redo_seqs if is_undo else rec.undo_seqs
            batch_src = bucket.batch_undo if is_undo else bucket.batch_redo
            batch_dst = bucket.batch_redo if is_undo else bucket.batch_undo
            batch_dirty = False

            while batch_src:
                p_seq = photo_seqs[-1] if photo_seqs else None
                b_seq = batch_src[-1].seq
                batch_wins = p_seq is None or (b_seq >= p_seq if is_undo else b_seq <= p_seq)
                if not batch_wins:
                    break
                entry = batch_src.pop()
                batch_dirty = True
                changed_rows, applied_changes, applied_culls, dirty_history = self._apply_batch_entry_locked(
                    bucket, entry, is_undo=is_undo
                )
                if not applied_changes and not applied_culls:
                    # All photos in this batch were overwritten afterwards; skip stale entry.
                    continue
                batch_dst.append(
                    _BatchEntry(
                        label=entry.label,
                        seq=entry.seq,
                        changes=applied_changes,
                        cull_changes=applied_culls,
                    )
                )
                if len(batch_dst) > self.max_batch_undo:
                    del batch_dst[: len(batch_dst) - self.max_batch_undo]
                self._persist_state_locked(bucket)
                for dpid, drec in dirty_history:
                    self._persist_history_locked(bucket, dpid, drec)
                self._persist_batch_history_locked(bucket)
                can_u, can_r = self._can_undo_redo_locked(bucket, rec)
                active_changed = any(cpid == pid for cpid, _, _ in changed_rows)
                return HistoryStepResult(
                    state=rec.state.model_copy(deep=True),
                    photo_rev=rec.photo_rev,
                    can_undo=can_u,
                    can_redo=can_r,
                    is_batch=True,
                    is_cull_only=bool(applied_culls) and not applied_changes,
                    batch_label=entry.label,
                    active_changed=active_changed,
                    changed=changed_rows,
                )

            if batch_dirty:
                self._persist_batch_history_locked(bucket)

            if not photo_stack:
                can_u, can_r = self._can_undo_redo_locked(bucket, rec)
                return HistoryStepResult(
                    state=rec.state.model_copy(deep=True),
                    photo_rev=rec.photo_rev,
                    can_undo=can_u,
                    can_redo=can_r,
                )
            current = rec.state.edits.model_copy(deep=True)
            target = photo_stack.pop()
            step_seq = photo_seqs.pop() if photo_seqs else 0
            other_stack.append(current)
            other_seqs.append(step_seq)
            if len(other_stack) > self.max_undo:
                overflow = len(other_stack) - self.max_undo
                del other_stack[:overflow]
                del other_seqs[:overflow]
            rec.state.edits = target.model_copy(deep=True)
            rec.photo_rev += 1
            self._persist_state_locked(bucket)
            self._persist_history_locked(bucket, pid, rec)
            can_u, can_r = self._can_undo_redo_locked(bucket, rec)
            return HistoryStepResult(
                state=rec.state.model_copy(deep=True),
                photo_rev=rec.photo_rev,
                can_undo=can_u,
                can_redo=can_r,
                active_changed=True,
            )

    def _apply_batch_entry_locked(
        self,
        bucket: _ProjectBucket,
        entry: _BatchEntry,
        *,
        is_undo: bool,
    ) -> tuple[
        list[tuple[str, PhotoState, int]],
        dict[str, tuple[dict[str, Any], dict[str, Any]]],
        dict[str, tuple[str, str]],
        list[tuple[str, _PhotoRecord]],
    ]:
        changed_rows: list[tuple[str, PhotoState, int]] = []
        applied_changes: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        applied_culls: dict[str, tuple[str, str]] = {}
        dirty_history: list[tuple[str, _PhotoRecord]] = []
        changed_pids: set[str] = set()
        for pid, (b_diff, a_diff) in entry.changes.items():
            expected_diff = a_diff if is_undo else b_diff
            target_diff = b_diff if is_undo else a_diff
            rec = self._get_record_locked(bucket, pid)
            cur = rec.state.edits
            expected = _apply_edit_diff(cur, expected_diff)
            if canonicalize_edits(cur) != canonicalize_edits(expected):
                continue
            target = _apply_edit_diff(cur, target_diff)
            if canonicalize_edits(cur) == canonicalize_edits(target):
                continue
            if rec.active_gesture_id is not None:
                if not rec.history_loaded:
                    self._load_history_locked(bucket, pid, rec)
                rec.active_gesture_id = None
                dirty_history.append((pid, rec))
            rec.state.edits = target
            rec.photo_rev += 1
            applied_changes[pid] = (b_diff, a_diff)
            changed_pids.add(pid)
        for pid, (b_cull, a_cull) in entry.cull_changes.items():
            expected_cull = a_cull if is_undo else b_cull
            target_cull = b_cull if is_undo else a_cull
            rec = self._get_record_locked(bucket, pid)
            if rec.state.cull_status != expected_cull or target_cull == expected_cull:
                continue
            rec.state.cull_status = target_cull  # type: ignore[assignment]
            applied_culls[pid] = (b_cull, a_cull)
            changed_pids.add(pid)
        for pid in changed_pids:
            rec = bucket.photos[pid]
            changed_rows.append((pid, rec.state.model_copy(deep=True), rec.photo_rev))
        return changed_rows, applied_changes, applied_culls, dirty_history

    def undo_step(self, photo_id: str, *, client_seq: int = 0, scope: str = "develop") -> HistoryStepResult:
        """Step one gesture or batch boundary backward within the given scope ('develop' or 'library')."""
        return self._step_history(photo_id, is_undo=True, client_seq=client_seq, scope=scope)

    def redo_step(self, photo_id: str, *, client_seq: int = 0, scope: str = "develop") -> HistoryStepResult:
        """Step one gesture or batch boundary forward within the given scope ('develop' or 'library')."""
        return self._step_history(photo_id, is_undo=False, client_seq=client_seq, scope=scope)

    def cull_undo_redo_meta(self) -> dict[str, Any]:
        """Return Library-only cull undo/redo availability and labels."""
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            return {
                "can_undo": bool(bucket.cull_undo),
                "can_redo": bool(bucket.cull_redo),
                "undo_label": bucket.cull_undo[-1].label if bucket.cull_undo else None,
                "redo_label": bucket.cull_redo[-1].label if bucket.cull_redo else None,
            }

    def undo(self, photo_id: str, *, client_seq: int = 0) -> tuple[PhotoState, int, bool, bool]:
        """Step one boundary backward. Returns (state, photo_rev, can_undo, can_redo)."""
        res = self.undo_step(photo_id, client_seq=client_seq)
        return res.state, res.photo_rev, res.can_undo, res.can_redo

    def redo(self, photo_id: str, *, client_seq: int = 0) -> tuple[PhotoState, int, bool, bool]:
        """Step one boundary forward. Returns (state, photo_rev, can_undo, can_redo)."""
        res = self.redo_step(photo_id, client_seq=client_seq)
        return res.state, res.photo_rev, res.can_undo, res.can_redo

    def _can_undo_redo_locked(self, bucket: _ProjectBucket, rec: _PhotoRecord | None) -> tuple[bool, bool]:
        has_u = bool((rec and rec.undo_stack) or bucket.batch_undo)
        has_r = bool((rec and rec.redo_stack) or bucket.batch_redo)
        return has_u, has_r

    def _undo_redo_labels_locked(self, bucket: _ProjectBucket, rec: _PhotoRecord | None) -> tuple[str | None, str | None]:
        cur = rec.state.edits if rec is not None else EditParams()
        p_u_seq = rec.undo_seqs[-1] if (rec and rec.undo_stack and rec.undo_seqs) else None
        b_u_seq = bucket.batch_undo[-1].seq if bucket.batch_undo else None
        if b_u_seq is not None and (p_u_seq is None or b_u_seq >= p_u_seq):
            u_lbl: str | None = bucket.batch_undo[-1].label
        elif rec is not None and rec.undo_stack:
            u_lbl = _diff_edits_label(rec.undo_stack[-1], cur)
        else:
            u_lbl = None

        p_r_seq = rec.redo_seqs[-1] if (rec and rec.redo_stack and rec.redo_seqs) else None
        b_r_seq = bucket.batch_redo[-1].seq if bucket.batch_redo else None
        if b_r_seq is not None and (p_r_seq is None or b_r_seq <= p_r_seq):
            r_lbl: str | None = bucket.batch_redo[-1].label
        elif rec is not None and rec.redo_stack:
            r_lbl = _diff_edits_label(cur, rec.redo_stack[-1])
        else:
            r_lbl = None
        return u_lbl, r_lbl

    def _peek_record_with_history_locked(self, bucket: _ProjectBucket, pid: str) -> _PhotoRecord | None:
        rec = bucket.photos.get(pid)
        if rec is None:
            if not self._history_path(bucket, pid).is_file():
                return None
            rec = self._get_record_locked(bucket, pid, load_history=True)
        elif not rec.history_loaded:
            self._load_history_locked(bucket, pid, rec)
        return rec

    def can_undo_redo(self, photo_id: str) -> tuple[bool, bool]:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            rec = self._peek_record_with_history_locked(bucket, pid)
            return self._can_undo_redo_locked(bucket, rec)

    def undo_redo_labels(self, photo_id: str) -> tuple[str | None, str | None]:
        """Return human labels describing the top undo and redo steps via snapshot diff or batch."""
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            rec = self._peek_record_with_history_locked(bucket, pid)
            return self._undo_redo_labels_locked(bucket, rec)

    def snapshot_photos_meta(self, photo_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Read state, rev, telemetry, quarantine, and undo/redo metadata in one lock acquisition."""
        clean_ids = [_validate_id(pid, "photo_id") for pid in photo_ids]
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_telemetry_locked(bucket)
            self._load_batch_history_locked(bucket)
            out: dict[str, dict[str, Any]] = {}
            for pid in clean_ids:
                rec = self._peek_record_with_history_locked(bucket, pid)
                state = rec.state.model_copy(deep=True) if rec is not None else PhotoState()
                photo_rev = rec.photo_rev if rec is not None else 0
                quarantined = bool(rec.quarantined) if rec is not None else False
                tel = bucket.telemetry.get(pid)
                can_u, can_r = self._can_undo_redo_locked(bucket, rec)
                u_lbl, r_lbl = self._undo_redo_labels_locked(bucket, rec)
                out[pid] = {
                    "state": state,
                    "photo_rev": photo_rev,
                    "quarantined": quarantined,
                    "telemetry": tel.model_copy(deep=True) if tel is not None else None,
                    "can_undo": can_u,
                    "can_redo": can_r,
                    "undo_label": u_lbl,
                    "redo_label": r_lbl,
                }
            return out

    def history_meta_map(self, photo_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Return undo/redo flags and labels for every requested photo in one lock acquisition."""
        clean_ids = [_validate_id(pid, "photo_id") for pid in photo_ids]
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            out: dict[str, dict[str, Any]] = {}
            for pid in clean_ids:
                rec = self._peek_record_with_history_locked(bucket, pid)
                can_u, can_r = self._can_undo_redo_locked(bucket, rec)
                u_lbl, r_lbl = self._undo_redo_labels_locked(bucket, rec)
                out[pid] = {
                    "can_undo": can_u,
                    "can_redo": can_r,
                    "undo_label": u_lbl,
                    "redo_label": r_lbl,
                }
            return out

    def has_batch_redo(self) -> bool:
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            return bool(bucket.batch_redo)

    def save_telemetry(self, photo_id: str, telemetry: SceneTelemetry) -> None:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_telemetry_locked(bucket)
            bucket.telemetry[pid] = telemetry.model_copy(deep=True)
            self._persist_telemetry_locked(bucket)

    def load_telemetry(self, photo_id: str) -> SceneTelemetry | None:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_telemetry_locked(bucket)
            tel = bucket.telemetry.get(pid)
            return tel.model_copy(deep=True) if tel is not None else None

    def set_export_mark(self, photo_id: str, marked: bool, *, persist: bool = True) -> PhotoState:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = self._get_record_locked(bucket, pid)
            flag = bool(marked)
            # Only picked photos may be marked for export; clearing is always allowed.
            if flag and rec.state.cull_status != "picked":
                flag = False
            changed = rec.state.marked_for_export != flag
            rec.state.marked_for_export = flag
            if persist and changed:
                self._persist_state_locked(bucket)
            return rec.state.model_copy(deep=True)

    def set_cull_batch(
        self,
        photo_ids: list[str],
        cull_status: str,
        *,
        label: str | None = None,
    ) -> list[tuple[str, PhotoState, int]]:
        """Set cull_status across photo_ids as one undoable batch without bumping photo_rev."""
        target = str(cull_status or "").strip().lower()
        if target not in _VALID_CULL:
            raise ValueError(f"Invalid cull_status: {cull_status!r}")
        clean_ids = [_validate_id(pid, "photo_id") for pid in photo_ids]
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            max_seen_seq = bucket.op_seq
            cull_changes: dict[str, tuple[str, str]] = {}
            rows: list[tuple[str, PhotoState, int]] = []
            seen: set[str] = set()
            for pid in clean_ids:
                if pid in seen:
                    continue
                seen.add(pid)
                rec = self._get_record_locked(bucket, pid, load_history=(bucket.op_seq == 0))
                if rec.undo_seqs:
                    max_seen_seq = max(max_seen_seq, rec.undo_seqs[-1])
                if rec.redo_seqs:
                    max_seen_seq = max(max_seen_seq, rec.redo_seqs[-1])
                prev_cull = rec.state.cull_status
                if prev_cull == target:
                    continue
                rec.state.cull_status = target  # type: ignore[assignment]
                if target != "picked" and rec.state.marked_for_export:
                    rec.state.marked_for_export = False
                cull_changes[pid] = (prev_cull, target)
                rows.append((pid, rec.state.model_copy(deep=True), rec.photo_rev))
            if cull_changes:
                bucket.op_seq = max_seen_seq + 1
                lbl = label or _CULL_LABELS.get(target, "Cull")
                bucket.cull_undo.append(_BatchEntry(label=lbl, seq=bucket.op_seq, changes={}, cull_changes=cull_changes))
                if len(bucket.cull_undo) > self.max_batch_undo:
                    del bucket.cull_undo[: len(bucket.cull_undo) - self.max_batch_undo]
                bucket.cull_redo.clear()
                self._persist_state_locked(bucket)
                self._persist_batch_history_locked(bucket)
            return rows

    def flush_state(self) -> None:
        """Persist the active project's state.json atomically (after batched mutations)."""
        with self._lock:
            self._persist_state_locked(self._get_bucket_locked())

    def record_exported_file(
        self,
        photo_id: str,
        exported_file: str,
        *,
        full_path: str | None = None,
        fmt: str = "jpeg",
        color_space: str = "srgb",
        photo_rev: int | None = None,
    ) -> PhotoState:
        from datetime import datetime, timezone
        from bromidelab.edit_models import ExportRecord

        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = self._get_record_locked(bucket, pid)
            rec.state.exported_file = str(exported_file)
            exp_path = str(full_path or exported_file)
            rev = rec.photo_rev if photo_rev is None else int(photo_rev)
            rec.state.exports.append(
                ExportRecord(
                    path=exp_path,
                    format=str(fmt),
                    color_space=str(color_space),
                    exported_at=datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M"),
                    photo_rev=rev,
                )
            )
            if len(rec.state.exports) > 10:
                del rec.state.exports[:-10]
            self._persist_state_locked(bucket)
            return rec.state.model_copy(deep=True)

    def set_last_render_ms(self, photo_id: str, elapsed_ms: float, *, persist: bool = False) -> None:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = self._get_record_locked(bucket, pid)
            rec.state.last_render_ms = float(elapsed_ms)
            if persist:
                self._persist_state_locked(bucket)

    def list_marked_photos(self) -> list[str]:
        with self._lock:
            bucket = self._get_bucket_locked()
            return [
                pid
                for pid, rec in bucket.photos.items()
                if rec.state.marked_for_export and rec.state.cull_status == "picked"
            ]

    def reset_photo(self, photo_id: str) -> tuple[PhotoState, int]:
        """Reset develop edits to defaults while keeping undoable history and export marks."""
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            self._load_batch_history_locked(bucket)
            rec = self._get_record_locked(bucket, pid, load_history=True)
            defaults = EditParams()
            prev = rec.state.edits.model_copy(deep=True)
            rec.active_gesture_id = None
            if canonicalize_edits(prev) != canonicalize_edits(defaults):
                self._push_undo_locked(bucket, rec, prev)
                self._clear_redo_locked(rec)
                if bucket.batch_redo:
                    bucket.batch_redo.clear()
                    self._persist_batch_history_locked(bucket)
                self._persist_history_locked(bucket, pid, rec)
                rec.state.edits = defaults
                rec.photo_rev += 1
                self._persist_state_locked(bucket)
            return rec.state.model_copy(deep=True), rec.photo_rev

    def reset_project(self, project_id: str | None = None) -> None:
        """Delete persisted state, telemetry, and undo history for a project."""
        with self._lock:
            pid = _validate_id(project_id, "project_id") if project_id is not None else self._project_id
            self._projects.pop(pid, None)
            proj_dir = self.root / pid
            if proj_dir.exists():
                shutil.rmtree(proj_dir, ignore_errors=True)

    def quarantine_photo(self, photo_id: str, reason: str = "") -> int:
        """Increment crash count and mark photo quarantined. Returns updated crash_count."""
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = self._get_record_locked(bucket, pid)
            rec.crash_count += 1
            rec.quarantined = True
            rec.last_error = str(reason)
            self._persist_state_locked(bucket)
            return rec.crash_count

    def is_quarantined(self, photo_id: str) -> bool:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = bucket.photos.get(pid)
            return bool(rec.quarantined) if rec is not None else False

    def clear_quarantine(self, photo_id: str) -> None:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = self._get_record_locked(bucket, pid)
            rec.quarantined = False
            rec.crash_count = 0
            rec.last_error = ""
            self._persist_state_locked(bucket)

    def snapshot_edits(self, photo_id: str) -> EditParams:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = bucket.photos.get(pid)
            if rec is None:
                return EditParams()
            return rec.state.edits.model_copy(deep=True)

    def get_state(self, photo_id: str) -> PhotoState:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = bucket.photos.get(pid)
            if rec is None:
                return PhotoState()
            return rec.state.model_copy(deep=True)

    def get_photo_rev(self, photo_id: str) -> int:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = bucket.photos.get(pid)
            return rec.photo_rev if rec is not None else 0

    def reset_client_seqs(self) -> None:
        """Zero all in-memory per-photo applied_client_seq counters on session claim/takeover."""
        with self._lock:
            for bucket in self._projects.values():
                for rec in bucket.photos.values():
                    rec.applied_client_seq = 0

    # --- Internal helpers ---

    def _get_bucket_locked(self, project_id: str | None = None) -> _ProjectBucket:
        pid = self._project_id if project_id is None else _validate_id(project_id, "project_id")
        bucket = self._projects.get(pid)
        if bucket is None:
            bucket = _ProjectBucket(project_id=pid, directory=self.root / pid)
            self._projects[pid] = bucket
        if not bucket.loaded:
            self._load_state_locked(bucket)
        return bucket

    def _get_record_locked(
        self,
        bucket: _ProjectBucket,
        photo_id: str,
        *,
        load_history: bool = False,
    ) -> _PhotoRecord:
        rec = bucket.photos.get(photo_id)
        if rec is None:
            rec = _PhotoRecord()
            bucket.photos[photo_id] = rec
        if load_history and not rec.history_loaded:
            self._load_history_locked(bucket, photo_id, rec)
        return rec

    def _next_op_seq_locked(self, bucket: _ProjectBucket) -> int:
        bucket.op_seq += 1
        return bucket.op_seq

    def _clear_redo_locked(self, rec: _PhotoRecord) -> None:
        rec.redo_stack.clear()
        rec.redo_seqs.clear()

    def _push_undo_locked(self, bucket: _ProjectBucket, rec: _PhotoRecord, edits: EditParams) -> None:
        rec.undo_stack.append(edits.model_copy(deep=True))
        rec.undo_seqs.append(self._next_op_seq_locked(bucket))
        if len(rec.undo_stack) > self.max_undo:
            overflow = len(rec.undo_stack) - self.max_undo
            del rec.undo_stack[:overflow]
            del rec.undo_seqs[:overflow]

    def _state_path(self, bucket: _ProjectBucket) -> Path:
        return bucket.directory / "state.json"

    def _telemetry_path(self, bucket: _ProjectBucket) -> Path:
        return bucket.directory / "telemetry.json"

    def _history_path(self, bucket: _ProjectBucket, photo_id: str) -> Path:
        return bucket.directory / "history" / f"{photo_id}.json"

    def _batch_history_path(self, bucket: _ProjectBucket) -> Path:
        return bucket.directory / "batch_history.json"

    def _load_state_locked(self, bucket: _ProjectBucket) -> None:
        bucket.loaded = True
        path = self._state_path(bucket)
        if not path.is_file():
            return
        raw = _load_json_or_quarantine(path)
        if raw is None:
            return
        photos_raw = raw.get("photos") if isinstance(raw, dict) else None
        if not isinstance(photos_raw, dict):
            return
        for photo_id, entry in photos_raw.items():
            if not isinstance(photo_id, str) or not _SAFE_ID_RE.fullmatch(photo_id):
                continue
            if not isinstance(entry, dict):
                continue
            try:
                state_raw = entry.get("state") or {}
                edits = _sanitize_edits(state_raw.get("edits") or {})
                merged_state = {**state_raw, "edits": edits.model_dump()}
                if merged_state.get("cull_status") not in _VALID_CULL:
                    merged_state["cull_status"] = "unflagged"
                raw_exports = merged_state.get("exports")
                if isinstance(raw_exports, list):
                    valid_exports = []
                    for exp_item in raw_exports:
                        if not isinstance(exp_item, dict):
                            continue
                        try:
                            rev_val = max(0, int(exp_item.get("photo_rev", 0)))
                            valid_exports.append({**exp_item, "photo_rev": rev_val})
                        except (TypeError, ValueError):
                            continue
                    merged_state["exports"] = valid_exports
                else:
                    merged_state["exports"] = []
                state = PhotoState.model_validate(merged_state)
                bucket.photos[photo_id] = _PhotoRecord(
                    state=state,
                    photo_rev=max(0, int(entry.get("photo_rev", 0))),
                    quarantined=bool(entry.get("quarantined", False)),
                    crash_count=max(0, int(entry.get("crash_count", 0))),
                    last_error=str(entry.get("last_error", "")),
                )
            except Exception:
                continue

    def _load_telemetry_locked(self, bucket: _ProjectBucket) -> None:
        if bucket.telemetry_loaded:
            return
        bucket.telemetry_loaded = True
        path = self._telemetry_path(bucket)
        if not path.is_file():
            return
        raw = _load_json_or_quarantine(path)
        if not isinstance(raw, dict):
            return
        for photo_id, entry in raw.items():
            if not isinstance(photo_id, str) or not _SAFE_ID_RE.fullmatch(photo_id):
                continue
            if not isinstance(entry, dict):
                continue
            try:
                bucket.telemetry[photo_id] = SceneTelemetry.model_validate(entry)
            except Exception:
                continue

    def _load_history_locked(
        self,
        bucket: _ProjectBucket,
        photo_id: str,
        rec: _PhotoRecord,
    ) -> None:
        rec.history_loaded = True
        path = self._history_path(bucket, photo_id)
        if not path.is_file():
            return
        raw = _load_json_or_quarantine(path)
        if not isinstance(raw, dict):
            return
        for target, seq_target, key, seq_key in (
            (rec.undo_stack, rec.undo_seqs, "undo", "undo_seqs"),
            (rec.redo_stack, rec.redo_seqs, "redo", "redo_seqs"),
        ):
            items = raw.get(key)
            if not isinstance(items, list):
                continue
            raw_seqs = raw.get(seq_key) if isinstance(raw.get(seq_key), list) else []
            parsed: list[EditParams] = []
            parsed_seqs: list[int] = []
            start = max(0, len(items) - self.max_undo)
            for idx in range(start, len(items)):
                item = items[idx]
                if not isinstance(item, dict):
                    continue
                try:
                    parsed.append(_sanitize_edits(item))
                except Exception:
                    continue
                seq_val = 0
                if idx < len(raw_seqs):
                    try:
                        seq_val = max(0, int(raw_seqs[idx]))
                    except (TypeError, ValueError):
                        seq_val = 0
                parsed_seqs.append(seq_val)
                if seq_val > bucket.op_seq:
                    bucket.op_seq = seq_val
            target.clear()
            target.extend(parsed)
            seq_target.clear()
            seq_target.extend(parsed_seqs)

    def _load_batch_history_locked(self, bucket: _ProjectBucket) -> None:
        if bucket.batch_history_loaded:
            return
        bucket.batch_history_loaded = True
        path = self._batch_history_path(bucket)
        if not path.is_file():
            return
        raw = _load_json_or_quarantine(path)
        if not isinstance(raw, dict):
            return
        try:
            saved_seq = max(0, int(raw.get("op_seq", 0)))
            if saved_seq > bucket.op_seq:
                bucket.op_seq = saved_seq
        except (TypeError, ValueError):
            pass
        for target, cull_target, key in (
            (bucket.batch_undo, bucket.cull_undo, "undo"),
            (bucket.batch_redo, bucket.cull_redo, "redo"),
        ):
            items = raw.get(key)
            if not isinstance(items, list):
                continue
            parsed_edit: list[_BatchEntry] = []
            parsed_cull: list[_BatchEntry] = []
            for item in items[-self.max_batch_undo :]:
                entry = _BatchEntry.from_dict(item)
                if entry is None:
                    continue
                if entry.seq > bucket.op_seq:
                    bucket.op_seq = entry.seq
                # Migrate legacy mixed batch_history.json cull entries into dedicated Library buffer.
                if entry.cull_changes and not entry.changes:
                    parsed_cull.append(entry)
                else:
                    parsed_edit.append(entry)
            target.clear()
            target.extend(parsed_edit)
            cull_target.clear()
            cull_target.extend(parsed_cull)
        for cull_target, key in ((bucket.cull_undo, "cull_undo"), (bucket.cull_redo, "cull_redo")):
            items = raw.get(key)
            if not isinstance(items, list):
                continue
            parsed_cull = []
            for item in items[-self.max_batch_undo :]:
                entry = _BatchEntry.from_dict(item)
                if entry is not None:
                    parsed_cull.append(entry)
                    if entry.seq > bucket.op_seq:
                        bucket.op_seq = entry.seq
            cull_target.clear()
            cull_target.extend(parsed_cull)

    @staticmethod
    def _is_default_record(rec: _PhotoRecord) -> bool:
        return (
            rec.photo_rev == 0
            and not rec.quarantined
            and rec.crash_count == 0
            and not rec.last_error
            and rec.state == _DEFAULT_STATE
        )

    def _persist_state_locked(self, bucket: _ProjectBucket) -> None:
        payload = {
            "version": 1,
            "project_id": bucket.project_id,
            "photos": {
                pid: rec.to_state_dict()
                for pid, rec in bucket.photos.items()
                if not self._is_default_record(rec)
            },
        }
        _atomic_write_json(self._state_path(bucket), payload)

    def _persist_telemetry_locked(self, bucket: _ProjectBucket) -> None:
        payload = {pid: tel.model_dump(mode="json") for pid, tel in bucket.telemetry.items()}
        _atomic_write_json(self._telemetry_path(bucket), payload)

    def _persist_history_locked(
        self,
        bucket: _ProjectBucket,
        photo_id: str,
        rec: _PhotoRecord,
    ) -> None:
        _atomic_write_json(self._history_path(bucket, photo_id), rec.to_history_dict())

    def _persist_batch_history_locked(self, bucket: _ProjectBucket) -> None:
        payload = {
            "version": 2,
            "op_seq": bucket.op_seq,
            "undo": [entry.to_dict() for entry in bucket.batch_undo],
            "redo": [entry.to_dict() for entry in bucket.batch_redo],
            "cull_undo": [entry.to_dict() for entry in bucket.cull_undo],
            "cull_redo": [entry.to_dict() for entry in bucket.cull_redo],
        }
        _atomic_write_json(self._batch_history_path(bucket), payload)


_EDIT_FIELD_LABELS = {
    "stock_id": "Emulsion",
    "scanner_id": "Finish",
    "stock_strength": "Strength",
    "film_mode": "Film Mode",
    "exposure_ev": "Exposure",
    "contrast": "Contrast",
    "highlights": "Highlights",
    "shadows": "Shadows",
    "whites": "Whites",
    "blacks": "Blacks",
    "wb_temp_k": "White Balance",
    "wb_tint": "Tint",
    "vibrance": "Vibrance",
    "saturation": "Saturation",
    "clarity": "Clarity",
    "dehaze": "Dehaze",
    "vignette": "Vignette",
    "vignette_midpoint": "Vignette Midpoint",
    "sharpening": "Sharpen",
    "chroma_nr": "Color Noise Reduction",
    "luma_nr": "Noise Reduction",
    "bloom": "Lens Bloom",
    "bloom_radius": "Bloom Spread",
    "halation": "Halation",
    "halation_threshold": "Halation Threshold",
    "halation_spread": "Halation Spread",
    "hsl": "HSL Mixer",
    "grade_shadows_hue": "Color Grading",
    "grade_shadows_sat": "Color Grading",
    "grade_midtones_hue": "Color Grading",
    "grade_midtones_sat": "Color Grading",
    "grade_highlights_hue": "Color Grading",
    "grade_highlights_sat": "Color Grading",
    "grade_shadows_lum": "Color Grading",
    "grade_midtones_lum": "Color Grading",
    "grade_highlights_lum": "Color Grading",
    "grade_balance": "Color Grading",
    "grade_blending": "Color Grading",
    "border_width_pct": "Border",
    "border_top_pct": "Border Top",
    "border_right_pct": "Border Right",
    "border_bottom_pct": "Border Bottom",
    "border_left_pct": "Border Left",
    "border_linked": "Border Link",
    "border_color": "Border Color",
    "border_stamp_enabled": "Border Stamp",
    "border_stamp_timestamp": "Border Stamp",
    "border_stamp_location": "Border Stamp",
    "border_stamp_camera": "Border Stamp",
    "border_stamp_emulsion": "Border Stamp",
    "border_stamp_filename": "Border Stamp",
    "border_stamp_custom": "Border Stamp Text",
    "border_stamp_position": "Border Stamp Position",
    "border_stamp_size": "Border Stamp Size",
    "border_stamp_color": "Border Stamp Color",
    "border_stamp_font": "Border Stamp Font",
    "border_stamp_date_format": "Border Stamp Date Format",
    "border_stamp_style": "Border Stamp Style",
    "border_stamp_tracking": "Border Stamp Spacing",
    "grain_density": "Film Grain",
    "grain_size": "Grain Size",
    "grain_roughness": "Grain Roughness",
    "grain_curve": "Grain Curve",
    "curve_points": "Tone Curve",
    "curve_points_r": "Tone Curve (R)",
    "curve_points_g": "Tone Curve (G)",
    "curve_points_b": "Tone Curve (B)",
    "rotate_deg": "Straighten",
    "rotate_90": "Rotate 90°",
    "flip_h": "Flip",
    "crop_x": "Crop",
    "crop_y": "Crop",
    "crop_w": "Crop",
    "crop_h": "Crop",
    "crop_aspect": "Crop Aspect",
}


def _diff_edits_label(before: EditParams, after: EditParams) -> str | None:
    b = before.model_dump()
    a = after.model_dump()
    labels: list[str] = []
    for key in a:
        if b.get(key) == a.get(key):
            continue
        lbl = _EDIT_FIELD_LABELS.get(key, key.replace("_", " ").title())
        if lbl not in labels:
            labels.append(lbl)
    if not labels:
        return None
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]}, {labels[1]}"
    return f"{labels[0]} + {len(labels) - 1} more"
