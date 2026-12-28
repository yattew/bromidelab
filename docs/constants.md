# BromideLab Hard Constants Reference

Catalog of hardcoded limits, budgets, shader constraints, cache caps, and timeouts across BromideLab, with the exact reasoning behind each value and whether it is safe to tune.

> **Source of truth:** If a value below diverges from code after a future change, update this file alongside the code.

---

## 1. Host RAM, Frame & Pipeline Cache Budgets

Defined in [`src/bromidelab/hardware.py`](../src/bromidelab/hardware.py).

| Constant / Tier | Value | Reasoning |
| --- | --- | --- |
| `_MIN_CPU_CORES` | `4` | Floor for worker/thread calculations when `os.cpu_count()` is unavailable or tiny. |
| `_MIN_RAM_GB` | `16.0` | Minimum assumed system RAM tier; also fallback when OS RAM probing fails. |
| `tile_workers` | `min(8, max(2, cores))` | Bounds concurrent live tile threads so CPU/OpenCV/Python lock contention stays low while keeping interactive pan/zoom saturated. |
| `cv2_threads` | `max(1, cores // tile_workers)` | Prevents OpenCV oversubscription across concurrent tile worker threads. |
| `ram_gb <= 16.5` — `max_full_frames` / `max_half_frames` | `4` / `8` | Holds ~1.15 GB full (24 MP) + ~0.58 GB half-size frames in RAM. Raised from `2`/`4` after confirming ~7–8 GB combined RSS on 16 GB hosts is acceptable. |
| `ram_gb <= 16.5` — `full_oidn_max_bytes` | `1_800_000_000` (~1.8 GB) | Fits a 61 MP float32 L0+L1 pair (`~902 MB`) plus a second photo without thrashing `warm_base`. |
| `ram_gb <= 16.5` — `oidn_tile_max_bytes` / `dn_tile_max_bytes` | `768_000_000` (~768 MB each) | Caches OIDN and denoised tile intermediates across slider adjustments without re-running denoising. |
| `ram_gb <= 16.5` — `lin_core_max_bytes` / `post_optics_max_bytes` | `384_000_000` (~384 MB each) | Holds linear-core and post-optics tile checkpoints for fast film-look/tone iteration. |
| `ram_gb > 16.5` scaling | `max_full_frames = clamp(ram*0.25, 4..16)`, `full_oidn = clamp(ram*0.12, 1.2..6.0) GB`, etc. | Linearly scales memory caches on 32 GB+ workstations while staying bounded on 128 GB+ machines. |
| `bh_max_entries` / `clarity_max_entries` | `clamp(int(ram_gb), 16..48)` | Entry count caps for coarse bloom/halation delta maps and coarse clarity luminance grids. |
| `level2_max_entries` | `clamp(int(ram_gb * 0.4), 6..16)` | Entry count cap for coarse Level-2 working frames. |

---

## 2. Disk Base Cache (Decode & OIDN)

Defined in [`src/bromidelab/adapters/base_cache.py`](../src/bromidelab/adapters/base_cache.py).

| Constant | Value | Reasoning |
| --- | --- | --- |
| `SCHEMA_VERSION` | `1` | Invalidates incompatible sidecar/key layouts cleanly on upgrade. |
| `DEFAULT_MAX_MB` | `4096` (4 GB) | Disk LRU cap for lossless float32 decode/OIDN entries. Override via `BROMIDELAB_BASE_CACHE_MAX_MB` (`0` disables); disable entirely via `BROMIDELAB_DISABLE_BASE_CACHE=1`; relocate via `BROMIDELAB_BASE_CACHE_DIR`. |
| `max_entry_bytes` | `max_bytes // 4` (`1024 MB` default) | Prevents one huge file from evicting the entire cache. At 4 GB default, 45–61 MP float32 L0 frames (`537–722 MB`) fit comfortably. |
| `_CRC_CHUNK_BYTES` | `1 MiB` | Streaming chunk size for incremental CRC32 calculation during writes (avoids large temp copies or post-write re-reads). |
| `_KEY_LOCK_STRIPES` | `64` | Striped per-key in-process locks preventing concurrent read/unlink/write races on `.npy` + `.json` pairs without a single global bottleneck. |
| `_ORPHAN_NPY_MAX_AGE_S` | `60.0 s` | Grace window before sweeping `.npy` files lacking a matching `.json` sidecar (crashed writers). |
| `_STALE_TMP_MAX_AGE_S` | `300.0 s` | Grace window before sweeping crashed `*.tmp.*` files outside the LRU accounting. |

---

## 3. WebGPU Backend & Tile Batching

Defined in [`src/bromidelab/adapters/wgpu_backend.py`](../src/bromidelab/adapters/wgpu_backend.py).

| Constant | Value | Reasoning |
| --- | --- | --- |
| `_WG_SIZE` | `16` | `16×16` compute workgroup size (256 invocations); well-supported across Metal, Vulkan, and DX12. |
| `_MAX_BLUR_RADIUS` | `15` | Fixed WGSL uniform kernel array capacity (`16` half-kernel floats, `ksize <= 31`) for Island C blurs. |
| `_DEFAULT_SLOT_COUNT` | `2` | Allows pipelining `queue.submit()` and `map_sync()` across concurrent callers. Asserted by tests. |
| `_LOW_RAM_THRESHOLD_GB` | `16.5` | Distinguishes 16 GB unified-memory laptops from 24–32 GB+ hosts. |
| `_MAX_VRAM_LOW_RAM` / `_MAX_VRAM_HIGH_RAM` | `256 MB` / `512 MB` | VRAM checkpoint LRU caps (`bh`, `dehaze`, `clarity`, `lin_core`, `post_optics` derive sub-budgets from these). `_MAX_VRAM_LOW_RAM` is asserted in `tests/test_wgpu_lock_and_breaker.py`. |
| `_BATCH_MAX_TILES` | `24` | Max tiles packed into one `CommandEncoder` + `map_sync()` (matches a typical zoomed viewport grid). |
| `_BATCH_STAGING_ALIGN` | `256` bytes | WebGPU `COPY_BUFFER_ALIGNMENT` / offset requirement for non-overlapping slices in the shared staging buffer. |
| `_BATCH_STAGING_MAX_LOW_RAM` / `_HIGH_RAM` | `32 MB` / `64 MB` | Bounds single batched `MAP_READ` staging buffer size; oversized batches fall back per-tile. |
| `_BATCH_SCRATCH_MAX_LOW_RAM` / `_HIGH_RAM` | `96 MB` / `192 MB` | Bounds per-batch child `_TileSlot` scratch VRAM (`in_rgb` + working buffers). Idle child slots trim on `trim_other_photos()`. |
| `_MAX_CONSECUTIVE_ERRORS` / `_RETRY_COOLDOWN_S` | `3` / `30.0 s` | Circuit breaker: tolerates transient errors with cooldown before tripping permanently to CPU fallback. |
| `_MAX_PREP_ATTEMPTS` | `10` | Safety cap on retry loop when preparing/reallocating pooled buffers under concurrent eviction. |

---

## 4. GPU Adapters: Demosaic, Wavelets & Bloom/Halation

### Bayer RCD Demosaic ([`gpu_demosaic.py`](../src/bromidelab/adapters/gpu_demosaic.py))

| Constant | Value | Reasoning |
| --- | --- | --- |
| `_WG_SIZE` | `16` | `16×16` compute workgroups across all 8 passes. |
| `_MAX_POOLED_SLOTS` | `4` | Caps cached demosaic buffer slots for smaller frames. |
| `_LOW_RAM_THRESHOLD_GB` | `16.5` | Same 16 GB tier boundary used across GPU adapters. |
| `_LOW_RAM_SLOT_CAP_BYTES` / `_DEFAULT_SLOT_CAP_BYTES` | `512 MB` / `2 GB` | Triggers parity-preserving multi-tile demosaic when one full-frame slot (`~44 B/px`) exceeds this cap. |
| `_TILE_MAX_DIM` / `_TILE_MAX_PIXELS` / `_TILE_OVERLAP` | `4096` / `16 MP` / `16 px` | Max fallback tile size and even-aligned overlap (`16 px >=` max combined pass stencil radius `~14 px`) so tiled output keeps Bayer phase parity. |
| `_DEFAULT_ISP_PARAMS` | `(0.25, 0.015, 0.04, 0.75)` | Tuned defaults for hotpixel relative/abs thresholds, green equilibration threshold, and PDAF row-band suppression strength. |
| `_DEFAULT_DEFRINGE_STRENGTH` / `_EDGE_THRESH` | `0.65` / `0.03` | Tuned post-demosaic purple-fringe suppression defaults (edge-localized to avoid desaturating solid purple objects). |
| `_MAX_CONSECUTIVE_ERRORS` / `_RETRY_COOLDOWN_S` | `3` / `30.0 s` | Circuit breaker fallback to LibRaw. |

### Chroma Wavelets ([`gpu_wavelets.py`](../src/bromidelab/adapters/gpu_wavelets.py))

| Constant | Value | Reasoning |
| --- | --- | --- |
| `_MAX_RADIUS` / `_KERNEL_SLOTS` | `18` / `20` | WGSL uniform array bound (`5 × vec4<f32>`). |
| `_TILE_MAX_DIM` / `_TILE_MIN_STEP` / `_TILE_ALIGN` | `4096` / `32` / `4` | Aligns fallback tiles to max downsample factor `ds=4` for phase parity across wavelets. |
| `_UNIFIED_MEM_SLOT_CAP_BYTES` / `_DEFAULT_SLOT_CAP_BYTES` | `512 MB` / `2 GB` | Caps single-slot VRAM (`~78 B/px`) before tiling. |
| `_PROXY_SIGMAS` / `_FULL_SIGMAS` / `_MULTS` | `(1.2, 2.8, 6.2, 13.5)` / `(1.6, 4.0, 9.5, 22.0)` / `(2.0, 1.75, 1.50, 1.25)` | Fixed 4-scale opponent-chroma wavelet band sigmas and per-band gain multipliers; **must match CPU denoiser parity**. |
| `_MAX_UNIFORM_SLOTS` | `20` | Max uniform slots per dispatch (`prep + edge + 4×4 scales + recombine`). |
| `_BREAKER_MAX_CONSECUTIVE` / `_BREAKER_COOLDOWN_S` | `3` / `30.0 s` | Circuit breaker fallback to CPU wavelets. |

### Bloom & Halation ([`gpu_bloom.py`](../src/bromidelab/adapters/gpu_bloom.py))

| Constant | Value | Reasoning |
| --- | --- | --- |
| `_MAX_RADIUS` / `_KERNEL_SLOTS` | `23` / `24` | WGSL uniform array bound (`6 × vec4<f32>`). |
| `_MAX_SIGMA_SUPPORTED` | `5.75 px` (`_MAX_RADIUS / 4.0`) | Exact 4-sigma OpenCV Gaussian support. Extreme aspect ratios exceeding `5.75 px` on the coarse grid fall back to CPU `apply_bloom_and_halation`. |
| `_MAX_UNIFORM_SLOTS` | `32` | Worst-case pass count per dispatch (`bloom 1+12+1` + `halation 2+12+1` = 29). |
| `_C_RED` / `_C_AMBER` / `_C_MID` | `(1.0, 0.12, 0.015)` / `(0.95, 0.38, 0.06)` / film tint matrix | Halation chromatic tint curves; **must match `kernels.py` CPU reference**. |
| `_BREAKER_MAX_CONSECUTIVE` / `_BREAKER_COOLDOWN_S` | `3` / `30.0 s` | Circuit breaker fallback to CPU. |

---

## 5. Color Science, Tiling & Pipeline Parity

| Constant | Value | File | Reasoning |
| --- | --- | --- | --- |
| `SCENE_LINEAR_SCALE` | `1.80` | `decoder.py`, `kernels.py` | Calibrates normalized sensor `[0..1]` so saturation sits `~3.32 stops` above `0.18` middle gray (`0.18 × 2^3.3219 ≈ 1.80`). Load-bearing for exposure/film curves. |
| `STAGE_PIPELINE_VERSION` | `"v5.6.0"` | `contracts.py` | Cache-busts stale rendered previews whenever pipeline math changes. |
| `CURVE_DOMAIN` | `domain_mode: "srgb_oetf"`, `fb_knee_srgb: 0.78`, `min_ev: -4.5`, `max_ev: 2.474`, `shoulder_headroom_min_ev: 0.5`, `midgray_lin: 0.18` | `data/film_stocks/_defaults.json`, `models.py` | Default `srgb_oetf` maps linear sRGB through the sRGB OETF into normalized tone-curve `u ∈ [0..1]`; `film_base` applies a `tanh` shoulder knee starting at `fb_knee_srgb` (`0.78`) to roll off HDR highlights without clipping. `ev_midgray_pw` and `ev_linear` remain available as fallback modes. |
| `BROMIDELAB_STOCKS_DIR` | `src/bromidelab/data/film_stocks/` (default) | `models.py` | Directory holding `_defaults.json` and 29 per-stock JSON presets (`STOCKS_CONTENT_HASH` is 12-char SHA-256 of sorted `(filename, raw_bytes)` for all `*.json`). |
| `EXPORT_TILE_SIZE` | `512` | `export_gpu.py` | Export GPU film/optics tile size. Subject to future tiling-vs-full-frame benchmark (`docs/todo.md`). |
| `OIDN_TILE_HALO` | `24` | `tile_engine.py` | Context border around tile cores to avoid OIDN seam artifacts. |
| `SHARP_HALO` / `EXPORT_SHARP_HALO` | `16` | `tile_engine.py`, `export_gpu.py` | Context border covering sharpening/deconvolution kernel radius with margin against edge seams. |
| `COARSE_BH_SCALE` | `8` | `tile_engine.py` | Baseline downscale factor for global bloom/halation delta computation (adaptive `8/4/2/1` by long edge). |
| `_LUT1D_SIZE` / `_LUT3D_SIZE` | `4096` / `17` | `fast_lut.py` | 1D shaper + 3D tone/grade LUT resolution balancing build speed and color accuracy. |
| `_LUT_MAX_LIN` / `_SHAPER_HALF` | `32.0` / `0.5` | `fast_lut.py` | Covers +5 stops over 1.0 linear headroom with square-root shadow shaping. |
| `_CACHE_MAX` / `_STOCK_CURVE_MAX` / `_USER_CURVE_MAX` | `16` / `64` / `128` | `fast_lut.py`, `kernels.py` | Small bounded LRU caps for compiled LUTs and tone curves. |
| `_META_CACHE_MAX` | `512` | `decoder.py` | Bounded in-process EXIF summary cache (`(resolved_path, size, mtime_ns)`). |
| `PREVIEW_QUALITY_EDGES` | `low: 960`, `medium: 1280`, `high: 1920` | `contracts.py` | Live Fit preview long-edge pixel targets; zoom 1:1, crop, and export stay full-res. |

---

## 6. Orchestrator, Workers, IPC & Caches

| Constant | Value | File | Reasoning |
| --- | --- | --- | --- |
| `MAX_IPC_FRAME_BYTES` | `1 MiB` | `ipc/protocol.py` | Hard frame size guard on control-plane JSON messages (pixel payloads never cross control IPC). |
| `_TOMBSTONE_MAX` | `512` | `live_worker.py`, `export_worker.py` | Bounded set of recently cancelled job IDs preventing late-arriving cancel races without unbounded growth. |
| `_HEARTBEAT_INTERVAL_S` | `2.0 s` | `live_worker.py`, `export_worker.py` | Worker liveness beacon interval. |
| `SSE_RING_SIZE` | `256` | `orchestrator/service.py` | Reconnect replay buffer per SSE channel. |
| `_MAX_SSE_CHANNELS` / `_MAX_COMPLETED_EXPORTS` / `_MAX_REVOKED_TOKENS` | `64` / `64` / `512` | `orchestrator/service.py` | Memory bounds preventing leaks across long sessions and repeated reconnects/exports. |
| `_MAX_TILE_BOXES` / `_MAX_CANCELLED_IDS` | `4096` / `4096` | `service.py`, `queues.py` | Request/queue hygiene bounds. |
| `_ORPHAN_GC_INTERVAL_S` | `600.0 s` | `orchestrator/service.py` | Periodic orphan temp/cache artifact cleanup every 10 minutes. |
| `_EXPORT_FENCE_TIMEOUT_S` | `2.5 s` | `orchestrator/service.py` | Wait bound for pending edit flush before snapshotting export edits. |
| `MAX_RECENT_PROJECTS` | `25` | `orchestrator/projects.py` | Recent projects list cap. |
| `PREVIEW_THUMB_LRU_LIMIT` / `_MAX_BYTES` | `128` / `96 MB` | `orchestrator/projects.py` | Orchestrator in-memory JPEG thumbnail LRU (capped to prevent 10k-photo memory bloat). |
| `_MAX_DIRECT_PREVIEW_BYTES` | `24 MB` | `orchestrator/projects.py` | Skips reading huge raw files directly into memory during preview thumb extraction. |
| `_RAW_SCAN_BYTES` / `_MIN_`/`_MAX_EMBEDDED_JPEG_BYTES` | `12 MB` / `4 KB` / `16 MB` | `orchestrator/projects.py` | Bounds embedded-JPEG header scanning inside RAW files. |
| `MAX_UNDO_ENTRIES` | `40` | `caches/state_store.py` | Per-photo undo history depth persisted in project state. |

---

## 7. Electron Shell & Web Frontend

| Constant | Value | File | Reasoning |
| --- | --- | --- | --- |
| `HEALTH_TIMEOUT_MS` / `INITIAL_SETTINGS_TIMEOUT_MS` | `800 ms` / `600 ms` | `electron/main.js` | Keeps startup health probing snappy on loopback. |
| `STARTUP_TIMEOUT_MS` | `90_000 ms` | `electron/main.js` | Upper wait for cold Python/backend startup (first run / shader compile / antivirus scan). |
| `POLL_INTERVAL_MS` / `MIN_SPLASH_MS` | `250 ms` / `1000 ms` | `electron/main.js` | Health poll cadence and minimum splash display to avoid instant flash. |
| `SIGKILL_GRACE_MS` / `PGID_POLL_MS` | `4000 ms` / `100 ms` | `electron/main.js` | Graceful shutdown window for backend process tree before forced kill. |
| `MAX_LINE_BUFFER_CHARS` / `MAX_LOG_LINE_CHARS` | `16 KB` / `1024 chars` | `electron/main.js` | Caps stdout/stderr line buffering from child processes. |
| `TILE_SIZE` | `512` | `web/app.js` | Matches backend/export GPU tile dimension for live zoomed viewport tiling. |
| `MAX_STALE_SIG_TILES` | `48` | `web/app.js` | Caps retained stale-signature tiles shown briefly during slider edits before eviction. |
| `FILMSTRIP_OVERSCAN` | `100` | `web/app.js` | Renders ±100 cards outside the visible filmstrip window so rapid scrolling stays smooth on 10k-photo folders. |
| `FILMSTRIP_GAP_PX` / `FILMSTRIP_WARM_DEBOUNCE_MS` | `8` / `100 ms` | `web/app.js` | Layout gap and scroll debounce before enqueueing thumbnail warming jobs. |
| `MediaCache` (`maxThumbs` / `maxSwitching` / `maxTiles`) | `240` / `72` / `480` | `web/app.js` | Browser-side blob URL LRU caps balancing instant switching vs Chromium memory usage. |
