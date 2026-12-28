# BromideLab TODO & Deferred Optimizations

Updated during **`v0.2-beta`** / **`v5.6.0`** (macOS Apple Silicon verified). Items below are intentionally deferred or queued next.

## Active Film Engine Plan — 10-Stock Physics-Grounded Roster (2026-12-28)

UI and live backend wiring are paused until the standalone GPU-native photochemical engine (`src/bromidelab/pipeline/physics_emulsion.py` + `shaders/physics_emulsion.wgsl`, `33³` baked HDR LUT, ~4 ms on M4 Metal, 132–137 dB CPU≡WGPU parity) is calibrated and approved across the **initial 10 Tier 1 stocks** (zero-number, trademark-safe names; physics-grounded curated looks per Fujifilm playbook, NOT blind ΔE lab-scan cloning):

- **Hero Trio:**
  1. **Solstice** (`kodak_gold_200`, 24 pairs, E-7022) — **V2 R2 APPROVED (`7.9/10`, `crystal_archive_type_ca`, `LOOCV gap +0.11 ΔE`)**.
  2. **Vellum** (`kodak_portra_400`, 46 pairs, full E-4050) — next up.
  3. **Nocturne** (`cinestill_800t`, 21 pairs, `Vision3_500T` minus remjet + red halation) — next up.
- **Remaining 7 Tier 1 Launch Stocks:**
  4. **Cobalt** (`kodak_ektar_100`, 10 pairs, full E-4046)
  5. **Verdigris** (`fujifilm_pro_400h`, 15 pairs, AF3-176E)
  6. **Lucid** (`fujifilm_provia_100f`, 13 pairs, AF3-036E reversal)
  7. **Chroma** (`fujifilm_velvia_50`, 8 pairs, AF3-0221E2 reversal)
  8. **Celluloid** (`kodak_vision3_500t`, 13 pairs + 1 quarantined, full H-1-5219 remjet-on)
  9. **Press** (`kodak_trix_400`, 22 pairs, B&W H&D + clumped grain — no corpus datasheet)
  10. **Silver** (`ilford_hp5_plus_400`, 7 usable pairs, B&W H&D + clumped grain — no corpus datasheet)
- **Finishing paper layer (later toggle):** `Warm Rag` (`PortraEndura`), `Lustre` (`EnduraPremier`), `Gloss` (`CrystalArchiveDPII`), `Matte` (`CrystalArchiveTypeCA`), `Projection` (`Kodak2393`).
- **Corpus rules:** All `328` pairs / `31` stocks kept intact in gitignored `.bench/corpus/paired_library/`; active manifest cut to `>=5` usable pairs (`299` / `18` in `tools/bench/film_ref_manifest.json`); **0** Fuji film-sim/recipe comparisons (`81` deleted). Deferred/Tier 2/3 stocks stay in corpus/manifests until post-Tier-1.
- **Next steps after compaction:** (1) Calibrate **Vellum** (`Portra 400`) + **Nocturne** (`CineStill 800T`, remjet-off halation) with VLM Judge loop; (2) Calibrate remaining 7 Tier 1 stocks (reversal path for `Lucid`/`Chroma`, B&W H&D path for `Press`/`Silver`); (3) Optional red-orange shoulder micro-tweak on `Solstice` (`#23 red_cliffs`); (4) Wire `33³` baked physics LUTs + `Film-Base` wide-DR LUTs + new names into `models.py` / `fast_lut.py` / `wgpu_backend.py` / `tile_film_island.wgsl` + UI.

## Deferred Performance / GPU Optimizations

1. **Skip CPU JPEG encode for live viewport** — stream raw BGRA/RGB (e.g., binary WebSocket or shared canvas) when rendering interactively to cut `~21 ms` per 24 tiles.
2. **Benchmark tiling vs full-frame single-pass everywhere in export** — measure fidelity (`PSNR`/edge seams/halo accuracy), peak VRAM, and wall-clock speed for tiling vs single-pass across every export stage (`pipeline/export_gpu.py` `512×512` film/optics tiles and `adapters/gpu_demosaic.py` buffer-limit fallback tiling, including 24–61 MP+ RAWs and 16 GB unified-memory hosts).
3. **Eliminate remaining pre-curve downsampling color shift (Jensen's inequality)** — after unifying NR proxy parameters and vignette precision (`v5.5.0`), residual `1.17–2.00 ΔE00` remains between `Fit`/`L2`/`L1` and `L0`/`Export` on high-ISO RAWs (`DSC05925.ARW`) and textured JPEGs (`09_apple_iphone15_24mp.jpg` `L2 = 2.13 ΔE00`) because `cv2.INTER_AREA` averages noisy pixels before WB gains, negative clamping, and the film toe curve. Two options to benchmark before choosing:
   - **Option 3A:** Cache full-res denoised `dn_full` when NR > 0 and downsample `L1`/`L2`/`Fit` from it (`0 ms` slider cost, ~280 MB RAM per 24 MP frame; does not fix NR-off RAW or textured JPEG shift).
   - **Option 3B:** Keep fast `Fit`/`L1` proxy during slider drag (`27–71 ms`), then run one debounced background full-res GPU post-curve pass (reusing cached `oidn_full`) and downsample its linear/sRGB output to update `Fit`/`L2`/`L1` for exact `~0.00 ΔE00` parity across every zoom stop.

## Backlog / TODO

- **Windows support**: Validate `wgpu` (DX12/Vulkan), `pyoidn`, `rawpy`, and replace `osascript` folder picker with a cross-platform dialog.
- **Windows `.zip` download**: Standalone Windows bundle with embedded Python + Electron + 1-command CLI.
- **Windows 1-line install**: PowerShell installer setting up app shortcut, cache dir, and `PATH`.
- **Linux support**: Validate `wgpu` (Vulkan), `pyoidn`, `rawpy`, and non-`osascript` folder picker.
- **Linux one-click generic install**: Generic installer script creating `.desktop` launcher + CLI symlink.
- **Window transparency & blur (macOS + Windows)**: Re-implement cross-platform translucent window chrome cleanly inside Theme settings (macOS native vibrancy vs CSS frost + Windows 11 Acrylic/Mica). Removed temporarily from macOS and Windows due to cross-platform blur/material glitches.
- **Custom Film-Base presets**: Allow users to build and save their own custom film bases (deferred follow-up to the `Film-Sim` / `Film-Base` split).
- **Uniform UI & stage animations**: Design one cohesive, flicker-free animation system across the app (filmstrip/photo switching, film-sim switching, panels, dialogs, controls) plus an opt-in Performance setting toggle. Earlier experimental view-transition animations and toggle were removed.

## Completed (`v0.2-beta`)

- **HEIC / HEIF import**: `pillow-heif`, Display P3 → sRGB ICC, JPEG thumbnails.
- **macOS close-to-Dock lifecycle**: Fresh Select Project launcher on Dock reopen.
- **Launch-time hardware & capability detection**: OS/runtime flags in `hardware.py`, cached GPU adapter caps in `wgpu_backend.py`, `GET /api/runtime`, and Settings → Performance readout.
- **Move `render_job` fit/ROI previews onto `wgpu`**: `preview`, `original_preview`, `roi`, `switching_preview`, and `preview_uncropped` now route through `render_export_gpu`.
- **Move `clarity` onto `wgpu`**: Live zoomed tiles and exports run clarity on GPU (`clarity_grid_fn`).
- **Move `bloom`/`halation` coarse blurs onto `wgpu`**: Clean-room `bloom_halation.wgsl` + `gpu_bloom.py` wired into `tile_engine.py` and `export_gpu.py` with CPU fallback, lifecycle trim/release, and ~115–153 dB PSNR vs CPU.
- **Batch visible tiles into 1 GPU submission**: `WgpuRenderBackend.render_tiles_batch()` + deadlock-free `batch_coalesce=True` (wired in `tile_engine.py`) encode tiles into 1 `CommandEncoder`, 1 `queue.submit()`, and 1 `map_sync()`.
- **Pre-cache `decode` + `OIDN` base on disk/memory**: Lossless float32 `BaseFrameDiskCache` (`adapters/base_cache.py`, zero pickle, single-pass CRC32, `source_path` + `demosaic_used` isolation, 4 GB bounded LRU) wired into `live_worker.py` and `export_worker.py`.
- **Deferred VRAM buffer destruction**: `_inflight_count`, `_deferred_destroy`, `_deferred_photo_destroy`, and `_deferred_release` protect evicted checkpoints while sibling commands are in flight.
- **Film-Sim / Film-Base split**: Renamed `modern_film` → `film_mode` (`film_sim` default/first tab; `film_base` bypasses bloom/halation).
- **10k filmstrip virtualization & 4:2:0 thumbs**: `±100` overscan window + faster JPEG `q=80 4:2:0` edited thumbs.
- **Stability, security & UI uniformity sweep**: 6-domain `XHigh` audit fixes (81/81 tests passing), Windows IPC secret + process-tree kill, loopback `Host`/`Origin` CSRF guard, state/fsync batching, and unified button/input/segmented/dialog sizing.

## Known Issues / Needs Verification

- **Re-verify `fgBusy` spinner stability**: Multiple stuck-spinner paths were fixed in `v0.2-beta`; needs confirmation in a fresh 1-hour 10k soak run.
- **Re-run `v0.2-beta` benchmark & 1-hour 10k soak**: Fresh benchmark dashboard and 10k stress run were paused for the audit/fix sweep and have not been run on the updated code yet.
- **12 unverified film stocks in Suite 4**: `kodak_ultramax_400`, `kodak_portra_800`, `agfa_vista_200`, `kodak_ektachrome_e100`, `kodachrome_64`, `fujifilm_astia_100f`, `cinestill_400d`, `cinestill_50d`, `kodak_vision3_500t`, `lomography_cn_800`, `ilford_hp5_plus_400`, `kodak_doublex_5222` have `0` verified real digital-vs-analog pairs (plus 5 single-pair and 2 two-pair stocks need expansion toward 10+ diverse lighting/color scenes). See [benchmark_registry.md](./benchmark_registry.md#unverified--thin-film-stocks-target-10-diverse-pairs-each).
- **Shared `apply_hd_tone_curve` white-cap & Suite 4 optimization findings**:
  - `apply_hd_tone_curve` (`src/bromidelab/pipeline/kernels.py:661-715`) maps linear `1.0` (`sRGB 255`) to `u = 0.775` on `[-4.5, +4.5] EV`, capping pure white at `L* 82–87` on raster (`L* 90–93` on RAW ×`1.80`).
  - `gamma_rgb` is mean-normalized (tint slope only, zero contrast effect); `shoulder_onset_ev` is unreachable on raster for all 29 stocks and on RAW for 11/29 stocks.
  - `lomochrome_purple` `channel_mix_matrix` row 0 sums to `1.15` (`+7.88 L*` inflation).
  - Pre-existing test bug: 5 test files pass `"portra400"` which silently falls back to `neutral` (`test_gpu_bloom.py`, `test_live_clarity_wgpu.py`, `test_worker_auto_and_memory.py`, `test_wgpu_lock_and_breaker.py`, `test_wgpu_tile_batch.py`).
  - Unused `FilmStockSpec` fields: `halation_threshold_lin`, `halation_strength`, `halation_radius_pct`, `halation_rgb_weights`, `bloom_strength`, `bloom_radius_pct`.
- **macOS only**: Tested on Apple Silicon (Apple M4). Needs validation on Intel Macs, Linux (Vulkan), and Windows (DX12/Vulkan), including non-`osascript` folder picker alternatives and Windows IPC transport verification. See [context.md](./context.md#7-windows-deployment--release-agent-checklist).
- **Windows / Linux installers pending**: Standalone `macos-arm64` zip + `install.sh`/`uninstall.sh` are live under `v0.1-beta`; Windows and Linux packages are not built yet.
