# BromideLab v5 Architecture

BromideLab separates UI responsiveness, scheduling, and pixel computation across isolated processes communicating over local IPC (`AF_UNIX` on macOS). For project state, history, design rationale, and cross-machine workflow, see [context.md](./context.md).

## High-Level Flow

```text
Electron Shell (electron/main.js)
  └─ loads http://127.0.0.1:8765
       └─ FastAPI Orchestrator (src/bromidelab/orchestrator/)  [100% pixel-blind]
            ├─ LaneQueueManager (interactive / prep / thumb / export)
            ├─ WorkerSupervisor (spawns, heartbeats, crash recovery, GPU slot)
            ├─ PreviewCache / ProjectStateStore / SettingsStore / ExportOutputStore
            ├─ SSE event stream (/api/events) + immutable media routes
            ├─ AF_UNIX IPC ──► LiveWorker (src/bromidelab/workers/live_worker.py)
            │                    ├─ FrameCache (decoded linear Rec.2020 frames)
            │                    ├─ TileIntermediateCache (OIDN, DN, lin_core, post_optics, BH, clarity)
            │                    ├─ 8-Engine Static CPU DAG (pipeline/dag.py, pipeline/engines.py)
            │                    └─ Optional WgpuRenderBackend (adapters/wgpu_backend.py)
            └─ AF_UNIX IPC ──► ExportWorker (src/bromidelab/workers/export_worker.py)
                                 └─ Always uses full-resolution CPU reference pipeline
```

## Key Invariants

- **Pixel-blind Orchestrator & Caches**: `orchestrator/`, `caches/`, `contracts.py`, `hardware.py`, and `version.py` never import pixel libraries (`numpy`, `cv2`, `PIL`, `rawpy`, `pyoidn`, `scipy`, `colour`, `wgpu`) or `pipeline`/`adapters`.
- **No legacy imports**: `src/bromidelab/` has zero imports from `src/film_sim/`.
- **Deterministic Exports**: `ExportWorker` always runs on the CPU reference pipeline regardless of `--gpu` / `--cpu`.
- **Graceful Fallback**: Any `wgpu` initialization, shader validation, or runtime error trips a circuit breaker and falls back to the CPU DAG automatically.
- **No User Data Mutation**: Original RAW/image files are read-only; edits and caches live under `.cache/ui` (or `BROMIDELAB_CACHE_DIR`).

## Static Engine DAG & Checkpoints (`render_tile`)

Each uncropped world-space mipmap tile executes through 8 ordered engines with three selective tile-scoped checkpoints:

1. `WaveletNREngine` (`denoise`) → `post_dn` checkpoint (OIDN base + opponent wavelet chroma NR)
2. `ExposureWBEngine` (`tone_color`)
3. `ToneRecoveryEngine` (`tone_color`) — Highlights / Shadows / Whites (pruned when zero)
4. `DehazeEngine` (`tone_color`) — dark-channel dehaze / mist (pruned when zero)
5. `SharpenEngine` (`optics`) — damped 4-iter Richardson-Lucy + `SHARP_HALO` trim → **`lin_core`** checkpoint
6. `OpticsApplyEngine` (`optics`) — coarse bloom/halation delta → **`post_optics`** checkpoint
7. `FilmSimEngine` (`film_sim`) — fused 1D sqrt-shaper + 17³ 3D LUT (or spatial clarity path)
8. `EncodeEngine` (`encode`) — JPEG/PNG/TIFF/WebP encoding via `CodecPort`

Checkpoints resume deepest-first (`post_optics` → `lin_core` → `post_dn` → `input`). Changing a film stock or contrast/color grading skips denoise, tone recovery, sharpening, and bloom/halation.

## Headless `wgpu` Metal Backend (`adapters/wgpu_backend.py`)

- Pure **storage-buffer WGSL compute shaders** ([tile_film_island.wgsl](../src/bromidelab/adapters/shaders/tile_film_island.wgsl)) with explicit bilinear/trilinear interpolation — no optional WebGPU features (like `float32-filterable`) required.
- Uses **2-slot double-buffering (`_TileSlot`)**: short lock around cache lookup, uniform writes, encoder build, and `queue.submit()`; `map_sync()` runs outside the lock; `BGRA8` output feeds OpenCV `cv2.imencode` directly on parallel worker threads outside all GPU locks.
- Initializes **lazily** on the first GPU render request in `LiveWorker` (eager startup warmup was removed in `e4343bb` to avoid cold-preview races).
- Bounded VRAM LRUs mirror `lin_core`, `post_optics`, `bh_delta`, `dehaze` maps, and baked float32 1D/3D LUT pairs.
- `has_checkpoint(...)` skips running `WaveletNREngine` on CPU whenever the tile's `lin_core` or `post_optics` checkpoint is already resident in VRAM.
- Clarity (`abs(effective_clarity(edits)) >= 1e-3`) currently falls back to the CPU DAG path.

## Hardware Scaling (`src/bromidelab/hardware.py`)

Automatically probes CPU cores and RAM to size tile workers, OpenCV thread caps, frame cache capacity, and byte-bounded intermediate/checkpoint LRUs (defaults stay conservative for 4-core / 16 GB machines and scale up on larger hosts).

## Directory Layout

| Path | Responsibility |
|---|---|
| `src/bromidelab/cli.py` | Typer CLI (`app`, `ui`, `render`, `stocks`) with `--gpu` / `--cpu` flags |
| `src/bromidelab/contracts.py` | Shared Pydantic schemas, `ComputeProfile`, `EditParams`, cache keys |
| `src/bromidelab/hardware.py` | Core/RAM auto-scaling profile |
| `src/bromidelab/version.py` | Runtime version reader from repo-root `VERSION` |
| `src/bromidelab/orchestrator/` | FastAPI app, service, lane queues, supervisor, settings, projects |
| `src/bromidelab/workers/` | Isolated `live_worker`, `export_worker`, `frame_cache` |
| `src/bromidelab/pipeline/` | `dag.py`, `engines.py`, `tile_engine.py`, `runner.py`, `kernels.py`, `fast_lut.py` |
| `src/bromidelab/adapters/` | `wgpu_backend.py`, `shaders/tile_film_island.wgsl`, `decoder.py`, `denoiser.py`, `codec.py`, `compute.py` |
| `src/bromidelab/caches/` | Disk preview cache, project state store, export output store |
| `src/bromidelab/web/` | Vanilla JS darkroom UI (`index.html`, `styles.css`, `app.js`, `api.js`, `state.js`, `events.js`, `cache.js`) |
| `electron/` | Electron desktop wrapper (`main.js`, splash screen, macOS branding script) |
| `src/film_sim/` | Legacy v4 package kept for reference |
| `tests/test_v5_integration.py` | Static invariants + end-to-end Orchestrator/worker/RAW integration tests |
