"""Pipeline execution context, cancellation token, and immutable stage data envelopes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import threading

import numpy as np

from bromidelab.contracts import SceneTelemetry


class CancelledError(Exception):
    """Raised when a pipeline stage observes cancellation."""


class CancelToken:
    """Thread-safe cooperative cancellation token with optional external predicate."""

    def __init__(self, predicate: Callable[[], bool] | None = None) -> None:
        self._event = threading.Event()
        self._predicate = predicate

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        if self._event.is_set():
            return True
        if self._predicate is not None:
            try:
                return bool(self._predicate())
            except Exception:
                return False
        return False

    def raise_if_cancelled(self, stage: str = "") -> None:
        if self.is_cancelled():
            msg = f"Cancelled during stage '{stage}'" if stage else "Cancelled"
            raise CancelledError(msg)


@dataclass
class DecodedSource:
    """Immutable decoded scene-linear Rec.2020 image normalized to EXIF Orientation = 1."""

    linear_rec2020: np.ndarray  # read-only float32 (H, W, 3), 0.18 = midgray
    width: int
    height: int
    exif_bytes: bytes | None = None
    exif_summary: str = "unavailable"
    is_raw: bool = False
    half_size: bool = False
    native_width: int = 0
    native_height: int = 0
    demosaic_used: str = ""

    def __post_init__(self) -> None:
        arr = np.asarray(self.linear_rec2020, dtype=np.float32)
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr, dtype=np.float32)
        if arr.flags.writeable:
            arr = arr.view()
            arr.setflags(write=False)
        self.linear_rec2020 = arr
        self.height, self.width = int(arr.shape[0]), int(arr.shape[1])
        if self.native_width <= 0:
            self.native_width = self.width
        if self.native_height <= 0:
            self.native_height = self.height


@dataclass
class FullFrameAnalysis:
    """Full-frame telemetry and coarse unrotated spatial context computed once per photo."""

    telemetry: SceneTelemetry
    noise_sigma: float
    dehaze_veil: np.ndarray | None = None
    dehaze_t_coarse: np.ndarray | None = None
    orig_w: int = 0
    orig_h: int = 0


@dataclass
class StageOutput:
    """Encoded output artifact and aligned geometry metadata emitted by render_job."""

    encoded_bytes: bytes
    mime: str
    width: int
    height: int
    actual_roi_box: tuple[float, float, float, float] | None
    full_crop_w: int
    full_crop_h: int
    native_dims: tuple[int, int]
    telemetry: SceneTelemetry | None
    stage_ms: dict[str, float] = field(default_factory=dict)
