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
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_DEFAULT_STATE = PhotoState()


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
        }


@dataclass
class _ProjectBucket:
    project_id: str
    directory: Path
    photos: dict[str, _PhotoRecord] = field(default_factory=dict)
    telemetry: dict[str, SceneTelemetry] = field(default_factory=dict)
    loaded: bool = False
    telemetry_loaded: bool = False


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
            rec = self._get_record_locked(bucket, pid, load_history=True)

            if seq > 0 and seq <= rec.applied_client_seq:
                return rec.state.model_copy(deep=True), rec.photo_rev, False

            prev_edits = rec.state.edits.model_copy(deep=True)
            prev_canon = canonicalize_edits(prev_edits)
            next_canon = canonicalize_edits(clean_edits)
            changed = prev_canon != next_canon
            history_dirty = False

            if gesture_id:
                if rec.active_gesture_id != gesture_id:
                    if changed:
                        # Snapshot pre_gesture_edits on the FIRST changing frame of a new
                        # gesture so Export before pointerup never loses the undo boundary,
                        # and no-op gestures never wipe redo_stack.
                        self._push_undo_locked(rec, prev_edits)
                        rec.redo_stack.clear()
                        rec.active_gesture_id = gesture_id
                        history_dirty = True
                if commit_gesture and rec.active_gesture_id == gesture_id:
                    rec.active_gesture_id = None
                    # Drop no-op gesture if user dragged right back to starting value.
                    if rec.undo_stack and canonicalize_edits(rec.undo_stack[-1]) == next_canon:
                        rec.undo_stack.pop()
                    history_dirty = True
            else:
                if rec.active_gesture_id is not None:
                    rec.active_gesture_id = None
                    history_dirty = True
                if changed:
                    self._push_undo_locked(rec, prev_edits)
                    rec.redo_stack.clear()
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

            return rec.state.model_copy(deep=True), rec.photo_rev, True

    def undo(self, photo_id: str, *, client_seq: int = 0) -> tuple[PhotoState, int, bool, bool]:
        """Step one gesture boundary backward. Returns (state, photo_rev, can_undo, can_redo)."""
        pid = _validate_id(photo_id, "photo_id")
        seq = int(client_seq)
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = self._get_record_locked(bucket, pid, load_history=True)
            if seq > 0 and seq <= rec.applied_client_seq:
                return (
                    rec.state.model_copy(deep=True),
                    rec.photo_rev,
                    bool(rec.undo_stack),
                    bool(rec.redo_stack),
                )
            rec.active_gesture_id = None
            if seq > 0:
                rec.applied_client_seq = max(rec.applied_client_seq, seq)
            if not rec.undo_stack:
                return (
                    rec.state.model_copy(deep=True),
                    rec.photo_rev,
                    False,
                    bool(rec.redo_stack),
                )
            current = rec.state.edits.model_copy(deep=True)
            target = rec.undo_stack.pop()
            rec.redo_stack.append(current)
            if len(rec.redo_stack) > self.max_undo:
                del rec.redo_stack[: len(rec.redo_stack) - self.max_undo]
            rec.state.edits = target.model_copy(deep=True)
            rec.photo_rev += 1
            self._persist_state_locked(bucket)
            self._persist_history_locked(bucket, pid, rec)
            return (
                rec.state.model_copy(deep=True),
                rec.photo_rev,
                bool(rec.undo_stack),
                bool(rec.redo_stack),
            )

    def redo(self, photo_id: str, *, client_seq: int = 0) -> tuple[PhotoState, int, bool, bool]:
        """Step one gesture boundary forward. Returns (state, photo_rev, can_undo, can_redo)."""
        pid = _validate_id(photo_id, "photo_id")
        seq = int(client_seq)
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = self._get_record_locked(bucket, pid, load_history=True)
            if seq > 0 and seq <= rec.applied_client_seq:
                return (
                    rec.state.model_copy(deep=True),
                    rec.photo_rev,
                    bool(rec.undo_stack),
                    bool(rec.redo_stack),
                )
            rec.active_gesture_id = None
            if seq > 0:
                rec.applied_client_seq = max(rec.applied_client_seq, seq)
            if not rec.redo_stack:
                return (
                    rec.state.model_copy(deep=True),
                    rec.photo_rev,
                    bool(rec.undo_stack),
                    False,
                )
            current = rec.state.edits.model_copy(deep=True)
            target = rec.redo_stack.pop()
            rec.undo_stack.append(current)
            if len(rec.undo_stack) > self.max_undo:
                del rec.undo_stack[: len(rec.undo_stack) - self.max_undo]
            rec.state.edits = target.model_copy(deep=True)
            rec.photo_rev += 1
            self._persist_state_locked(bucket)
            self._persist_history_locked(bucket, pid, rec)
            return (
                rec.state.model_copy(deep=True),
                rec.photo_rev,
                bool(rec.undo_stack),
                bool(rec.redo_stack),
            )

    def can_undo_redo(self, photo_id: str) -> tuple[bool, bool]:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = bucket.photos.get(pid)
            if rec is None:
                if not self._history_path(bucket, pid).is_file():
                    return False, False
                rec = self._get_record_locked(bucket, pid, load_history=True)
            elif not rec.history_loaded:
                self._load_history_locked(bucket, pid, rec)
            return bool(rec.undo_stack), bool(rec.redo_stack)

    def undo_redo_labels(self, photo_id: str) -> tuple[str | None, str | None]:
        """Return human labels describing the top undo and redo steps via snapshot diff."""
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = bucket.photos.get(pid)
            if rec is None:
                if not self._history_path(bucket, pid).is_file():
                    return None, None
                rec = self._get_record_locked(bucket, pid, load_history=True)
            elif not rec.history_loaded:
                self._load_history_locked(bucket, pid, rec)
            cur = rec.state.edits
            u_lbl = _diff_edits_label(rec.undo_stack[-1], cur) if rec.undo_stack else None
            r_lbl = _diff_edits_label(cur, rec.redo_stack[-1]) if rec.redo_stack else None
            return u_lbl, r_lbl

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
            changed = rec.state.marked_for_export != flag
            rec.state.marked_for_export = flag
            if persist and changed:
                self._persist_state_locked(bucket)
            return rec.state.model_copy(deep=True)

    def flush_state(self) -> None:
        """Persist the active project's state.json atomically (after batched mutations)."""
        with self._lock:
            self._persist_state_locked(self._get_bucket_locked())

    def record_exported_file(self, photo_id: str, exported_file: str) -> PhotoState:
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = self._get_record_locked(bucket, pid)
            rec.state.exported_file = str(exported_file)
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
            return [pid for pid, rec in bucket.photos.items() if rec.state.marked_for_export]

    def reset_photo(self, photo_id: str) -> tuple[PhotoState, int]:
        """Reset develop edits to defaults while keeping undoable history and export marks."""
        pid = _validate_id(photo_id, "photo_id")
        with self._lock:
            bucket = self._get_bucket_locked()
            rec = self._get_record_locked(bucket, pid, load_history=True)
            defaults = EditParams()
            prev = rec.state.edits.model_copy(deep=True)
            rec.active_gesture_id = None
            if canonicalize_edits(prev) != canonicalize_edits(defaults):
                self._push_undo_locked(rec, prev)
                rec.redo_stack.clear()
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

    def _push_undo_locked(self, rec: _PhotoRecord, edits: EditParams) -> None:
        rec.undo_stack.append(edits.model_copy(deep=True))
        if len(rec.undo_stack) > self.max_undo:
            del rec.undo_stack[: len(rec.undo_stack) - self.max_undo]

    def _state_path(self, bucket: _ProjectBucket) -> Path:
        return bucket.directory / "state.json"

    def _telemetry_path(self, bucket: _ProjectBucket) -> Path:
        return bucket.directory / "telemetry.json"

    def _history_path(self, bucket: _ProjectBucket, photo_id: str) -> Path:
        return bucket.directory / "history" / f"{photo_id}.json"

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
                state = PhotoState.model_validate({**state_raw, "edits": edits.model_dump()})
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
        for target, key in ((rec.undo_stack, "undo"), (rec.redo_stack, "redo")):
            items = raw.get(key)
            if not isinstance(items, list):
                continue
            parsed: list[EditParams] = []
            for item in items[-self.max_undo :]:
                if isinstance(item, dict):
                    try:
                        parsed.append(_sanitize_edits(item))
                    except Exception:
                        continue
            target.clear()
            target.extend(parsed)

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
