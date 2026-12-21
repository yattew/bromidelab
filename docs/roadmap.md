# BromideLab Roadmap & Deferred Optimizations

Captured at **`v0.1beta`** (macOS Apple Silicon verified). Items below are intentionally deferred so `v0.1beta` stays clean and testable across Macs first.

## Deferred Performance / GPU Optimizations

Why current `wgpu` speedups are `1.2–4.0×` instead of `10×+`: cached tile shading is already `41–58 ms` for 24× `512×512` tiles (6.3 MP), where nearly half of that time is CPU JPEG encoding (`~21 ms`) and per-tile submission overhead rivals shader compute time.

1. **Move `render_job` (`preview_fit_1280`, `crop_fullres_roi_1280`) onto `wgpu`** — non-tiled fit and crop previews (`97–139 ms`) still run 100% on CPU.
2. **Move `clarity` and `bloom`/`halation` coarse blurs onto `wgpu`** — `clarity != 0` (`~588 ms`) currently falls back to CPU DAG.
3. **Batch all visible tiles into 1 GPU submission** — encode all requested viewport tiles in a single `CommandEncoder` + single `map_sync()` instead of 24 per-tile fences and ~400 `create_bind_group` calls.
4. **Skip CPU JPEG encode for live viewport** — stream raw BGRA/RGB (e.g., binary WebSocket or shared canvas) when rendering interactively to cut `~21 ms` per 24 tiles.
5. **Pre-cache `decode` + `OIDN` base on disk/memory** — addresses the two largest remaining cold costs: full RAW decode (`~680 ms`) and cold OIDN denoising (`~3.5 s`).
6. **Tune `defer` destruction for evicted VRAM checkpoints** — guard against destroying an evicted `lin_core`/`post_optics` buffer while another slot's in-flight command buffer still references it under extreme LRU pressure.

## Known `v0.1beta` Issues

- **`fgBusy` spinner can get stuck**: Observed in an earlier 39.7-minute automated soak test after heavy export/reload sequences; unrelated to the CPU DAG / `wgpu` migration.
- **macOS only**: Tested on Apple Silicon (Apple M4). Needs validation on Intel Macs, Linux (Vulkan), and Windows (DX12/Vulkan), including non-`osascript` folder picker alternatives for Linux/Windows.
- **No release artifacts / installers yet**: `v0.1beta` runs from source via `uv` and `npm`.
