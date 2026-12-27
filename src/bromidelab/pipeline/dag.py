"""Static render-engine DAG primitives and thread-safe island compiler."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
import threading
from typing import Any, Literal, Protocol

from bromidelab.contracts import JobSpec
from bromidelab.models import EditParams, FilmStockSpec
from bromidelab.pipeline.context import CancelToken

__all__ = [
    "FrameRef",
    "TileCtx",
    "RenderEngine",
    "CompiledIsland",
    "GraphCompiler",
]

CheckpointName = Literal["none", "post_dn", "lin_core", "post_optics"]
BackendName = Literal["cpu", "wgpu"]


@dataclass(slots=True)
class FrameRef:
    """Handle to an intermediate image frame living on CPU or WebGPU."""

    location: BackendName
    data: Any
    shape: tuple[int, ...]
    stage: str = ""


@dataclass
class TileCtx:
    """Mutable per-tile execution context passed through DAG engines."""

    job: JobSpec
    spec: FilmStockSpec
    mod_w: float
    noise_sigma: float
    is_proxy: bool
    frame: Any
    h: int
    w: int
    x0: int
    y0: int
    x1: int
    y1: int
    sx0: int
    sy0: int
    sx1: int
    sy1: int
    cx0: int
    cy0: int
    th: int
    tw: int
    norm_rot90: int
    src_fp_token: str
    wb_gains: Any
    veil_oriented: Any
    t_oriented: Any
    veil_scale: float
    tile_cache: Any
    denoiser: Any
    codec: Any
    cancel: CancelToken | None
    on_progress: Callable[[float, str], None] | None
    stage_ms: dict[str, float] = field(default_factory=dict)
    render_backend: Any = None
    lin_core_key: tuple[Any, ...] = ()
    post_optics_key: tuple[Any, ...] = ()
    chroma_sigmas: tuple[float, float] | None = None


class RenderEngine(Protocol):
    """Atomic render stage with static dependencies and optional backend selection."""

    engine_id: str
    domain: str
    checkpoint: CheckpointName
    deps: tuple[str, ...]

    def is_active(self, edits: EditParams, ctx: TileCtx) -> bool: ...

    def backend(self, ctx: TileCtx) -> BackendName: ...

    def run(self, frame: FrameRef, edits: EditParams, ctx: TileCtx) -> FrameRef: ...


@dataclass(frozen=True, slots=True)
class CompiledIsland:
    """Contiguous sequence of active engines executing on the same backend."""

    backend: str
    engines: tuple[RenderEngine, ...]


class GraphCompiler:
    """Compiles a static ordered tuple of RenderEngines per (active_mask, backends)."""

    def __init__(
        self,
        engines: tuple[RenderEngine, ...],
        *,
        max_cache_entries: int = 128,
    ) -> None:
        self._engines = tuple(engines)
        self._engine_idx = {eng.engine_id: idx for idx, eng in enumerate(self._engines)}
        self._max_cache_entries = max(1, int(max_cache_entries))
        self._lock = threading.Lock()
        self._cache: OrderedDict[
            tuple[tuple[bool, ...], tuple[BackendName, ...]],
            tuple[CompiledIsland, ...],
        ] = OrderedDict()

    @property
    def engines(self) -> tuple[RenderEngine, ...]:
        return self._engines

    def compile(self, edits: EditParams, ctx: TileCtx) -> tuple[CompiledIsland, ...]:
        active_mask = tuple(bool(eng.is_active(edits, ctx)) for eng in self._engines)
        backends = tuple(eng.backend(ctx) for eng in self._engines)
        key = (active_mask, backends)

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached

        islands: list[CompiledIsland] = []
        cur_backend: str | None = None
        cur_group: list[RenderEngine] = []
        for eng, active, be in zip(self._engines, active_mask, backends):
            if not active:
                continue
            if cur_backend is None or be == cur_backend:
                cur_backend = be
                cur_group.append(eng)
            else:
                islands.append(CompiledIsland(backend=cur_backend, engines=tuple(cur_group)))
                cur_backend = be
                cur_group = [eng]
        if cur_backend is not None and cur_group:
            islands.append(CompiledIsland(backend=cur_backend, engines=tuple(cur_group)))

        compiled = tuple(islands)
        with self._lock:
            self._cache[key] = compiled
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)
        return compiled

    def execute(
        self,
        frame: FrameRef,
        edits: EditParams,
        ctx: TileCtx,
        *,
        resume_from: CheckpointName = "none",
    ) -> FrameRef:
        islands = self.compile(edits, ctx)
        skip_until = -1
        if resume_from != "none":
            found = False
            for eng in self._engines:
                if eng.checkpoint == resume_from:
                    skip_until = self._engine_idx[eng.engine_id]
                    found = True
                    break
            if not found:
                raise ValueError(f"Unknown checkpoint name for resume_from: {resume_from!r}")

        cur = frame
        for island in islands:
            for eng in island.engines:
                if self._engine_idx[eng.engine_id] <= skip_until:
                    continue
                cur = eng.run(cur, edits, ctx)
        return cur
