# BromideLab Roadmap & Deferred Optimizations

Captured at **`v0.1-beta`** (macOS Apple Silicon verified). Items below are intentionally deferred so `v0.1-beta` stays clean and testable across platforms first.

## Deferred Performance / GPU Optimizations

Why current `wgpu` speedups are `1.2–4.0×` instead of `10×+`: cached tile shading is already `41–58 ms` for 24× `512×512` tiles (6.3 MP), where nearly half of that time is CPU JPEG encoding (`~21 ms`) and per-tile submission overhead rivals shader compute time.

1. **Move `render_job` (`preview_fit_1280`, `crop_fullres_roi_1280`) onto `wgpu`** — non-tiled fit and crop previews (`97–139 ms`) still run 100% on CPU.
2. **Move `clarity` and `bloom`/`halation` coarse blurs onto `wgpu`** — `clarity != 0` (`~588 ms`) currently falls back to CPU DAG.
3. **Batch all visible tiles into 1 GPU submission** — encode all requested viewport tiles in a single `CommandEncoder` + single `map_sync()` instead of 24 per-tile fences and ~400 `create_bind_group` calls.
4. **Skip CPU JPEG encode for live viewport** — stream raw BGRA/RGB (e.g., binary WebSocket or shared canvas) when rendering interactively to cut `~21 ms` per 24 tiles.
5. **Pre-cache `decode` + `OIDN` base on disk/memory** — addresses the two largest remaining cold costs: full RAW decode (`~680 ms`) and cold OIDN denoising (`~3.5 s`).
6. **Tune `defer` destruction for evicted VRAM checkpoints** — guard against destroying an evicted `lin_core`/`post_optics` buffer while another slot's in-flight command buffer still references it under extreme LRU pressure.
7. **Benchmark tiling vs full-frame single-pass everywhere in export** — measure fidelity (`PSNR`/edge seams/halo accuracy), peak VRAM, and wall-clock speed for tiling vs single-pass across every export stage (`pipeline/export_gpu.py` `512×512` film/optics tiles and `adapters/gpu_demosaic.py` buffer-limit fallback tiling, including 24–61 MP+ RAWs and 16 GB unified-memory hosts).

## Backlog / TODO

- **Launch-time hardware & capability detection**: Resolve OS/runtime capabilities (`os_name`, `arch`, `ipc_mode`, `single_gpu_host`, `has_posix_resource`, `use_binary_open`) once at startup in `src/bromidelab/hardware.py` (pixel-blind), and probe GPU adapter capabilities (`vendor`, `backend`, `slot_count`, `available`) once on lazy `wgpu` init inside `wgpu_backend.py`. Eliminates repeated `sys.platform` and GPU-availability checks across runtime paths.
- **HEIC / HEIF import (and optional export)**: Add `pillow-heif`, allow `.heic`/`.heif` in `contracts.py`, register opener in `adapters/decoder.py` (and `codec.py` if exporting), serve JPEG thumbnails (since Electron Chromium cannot natively render raw `.heic`), and convert Display P3 ICC profile to sRGB. (~15 lines, ~5–10 MB zip size increase.)
- **macOS close-to-Dock lifecycle (new launcher on reopen)**: On macOS, clicking the red close button closes the active window/project instance while keeping the app alive in the Dock (instead of exiting). Clicking the Dock icon (`activate`) opens a fresh **Select Project** launcher window. `Cmd+Q` / Dock → Quit performs the full graceful backend shutdown. (~25 lines in `electron/main.js`.)
- **Windows support**: Validate `wgpu` (DX12/Vulkan), `pyoidn`, `rawpy`, and replace `osascript` folder picker with a cross-platform dialog.
- **Windows `.zip` download**: Standalone Windows bundle with embedded Python + Electron + 1-command CLI.
- **Windows 1-line install**: PowerShell installer setting up app shortcut, cache dir, and `PATH`.
- **Linux support**: Validate `wgpu` (Vulkan), `pyoidn`, `rawpy`, and non-`osascript` folder picker.
- **Linux one-click generic install**: Generic installer script creating `.desktop` launcher + CLI symlink.

## Known `v0.1-beta` Issues

- **`fgBusy` spinner can get stuck**: Observed in an earlier 39.7-minute automated soak test after heavy export/reload sequences; unrelated to the CPU DAG / `wgpu` migration.
- **macOS only**: Tested on Apple Silicon (Apple M4). Needs validation on Intel Macs, Linux (Vulkan), and Windows (DX12/Vulkan), including non-`osascript` folder picker alternatives and Windows IPC transport verification. See [context.md](./context.md#7-windows-deployment--release-agent-checklist).
- **Windows / Linux installers pending**: Standalone `macos-arm64` zip + `install.sh`/`uninstall.sh` are live under `v0.1-beta`; Windows and Linux packages are not built yet.
