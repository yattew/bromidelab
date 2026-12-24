# BromideLab (`v0.1beta`)

> **Beta Status (`v0.1beta`, no release published yet)** — **Tested on macOS only** (developed and verified on Apple Silicon / Apple M4). Linux, Windows, and Intel Macs have not been tested yet.

Local, grain-free photochemical RAW darkroom built around **29 calibrated film simulations** (`Camera Neutral` + 28 color negative, reversal slide, cinema, creative, and B&W stocks), **Accurate Film** and **Modern Film** modes, a pixel-blind Orchestrator with isolated worker processes, and a dual **CPU DAG / headless `wgpu` (Metal)** live tile renderer.

## Features

- **29 Film Simulations**: C-41 color negative, E-6 slide, cinema (`Vision3`, `Double-X`, `800T`), creative (`LomoChrome Purple`), and B&W emulsions with spectral coupler mixing and H&D tone curves.
- **Accurate vs. Modern Film**: Toggle authentic analog curves against a refined modern dynamic-range/chroma look.
- **Non-Destructive Darkroom**: Simple and Complete editor modes, Exposure/WB, Highlights/Shadows/Whites, Clarity/Dehaze, Capture Sharpen (Richardson-Lucy), Lens Bloom & Halation, 3-stage Denoising (OIDN Metal/CPU + wavelet chroma NR), Point Curve, 8-band OKLab HSL, 3-way Color Grading, Vignette, Crop & Straighten, Undo/Redo, Copy/Paste/Sync.
- **Comparison & Workflow**: Split Wipe and Side-by-Side (crop-aligned), Mark for Export, Batch Export (`jpeg`, `png`, `tiff`, `webp` with normalized EXIF orientation), customizable JSON themes, and a 2-pane Settings dialog.
- **Decoupled Event-Driven Engine**: FastAPI Orchestrator stays 100% pixel-blind and supervises isolated `LiveWorker` and `ExportWorker` subprocesses over AF_UNIX IPC.
- **Swappable Live Render Backends**:
  - `--gpu`: Headless double-buffered `wgpu` (`0.33+`, Metal on macOS) fused compute island with `BGRA4` JPEG encode and automatic CPU fallback.
  - `--cpu`: 8-engine static CPU DAG with selective tile-scoped ROI checkpoints (`post_dn`, `lin_core`, `post_optics`).
  - Default (`auto`): Uses `wgpu` when available on LiveWorker; **`ExportWorker` always runs the CPU reference pipeline** for consistent exports.

## Install on macOS (`v0.1-beta`, Apple Silicon)

No Python, Node.js, `uv`, or `npm` required. Installs `BromideLab.app` to `~/Applications` (Spotlight / Launchpad / Finder) and symlinks the `bromidelab` CLI to `~/.local/bin/bromidelab`. No `sudo` required.

### Option 1 — 1-Line Install (Recommended)

```bash
curl -fsSL https://raw.githubusercontent.com/yattew/bromidelab/main/scripts/install.sh | bash
```

### Option 2 — Manual `.zip` Download

1. Download `bromidelab-v0.1-beta-macos-arm64.zip` from [GitHub Releases](https://github.com/yattew/bromidelab/releases/tag/v0.1-beta) and unzip it.
2. Open Terminal in the unzipped `bromidelab/` folder and run:

```bash
./install.sh
```

`install.sh` moves the runtime to `~/Applications/.bromidelab-runtime/`, creates `~/Applications/BromideLab.app` with the custom `BETA` icon, clears macOS quarantine (`xattr -dr com.apple.quarantine`), and symlinks `~/.local/bin/bromidelab`. Edits and caches are stored in `~/Library/Application Support/BromideLab`.

### Uninstall

```bash
curl -fsSL https://raw.githubusercontent.com/yattew/bromidelab/main/scripts/uninstall.sh | bash
```

Pass `--purge` (or run `./uninstall.sh --purge`) to also delete `~/Library/Application Support/BromideLab`.

## Quick Start (From Source)

Full clean-Mac walkthrough and troubleshooting: [docs/setup-macos.md](docs/setup-macos.md).

### Prerequisites

- **macOS** (tested on Apple Silicon macOS)
- **[uv](https://docs.astral.sh/uv/)** (manages Python `>=3.12,<3.14` and all Python dependencies automatically)
- **Node.js 20+** and `npm` (for the Electron desktop shell)

```bash
# Install uv and Node.js if you do not already have them (Homebrew)
brew install uv node
```

### Install

```bash
git clone https://github.com/yattew/bromidelab.git
cd bromidelab

# 1. Install Python dependencies (auto-fetches Python 3.12/3.13 if needed)
uv sync

# 2. Install Electron desktop shell dependencies (once)
npm --prefix electron install
```

### Run

```bash
# Launch the Electron desktop app (opens project folder picker)
uv run bromidelab app

# Open a folder of RAW/image files directly
uv run bromidelab app --source /path/to/your/photos

# Choose live tile backend explicitly (default: auto)
uv run bromidelab app --gpu --source /path/to/your/photos
uv run bromidelab app --cpu --source /path/to/your/photos
```

### Web Server & Headless CLI

```bash
# Start backend Orchestrator + web UI without Electron (http://127.0.0.1:8765)
uv run bromidelab ui --source /path/to/your/photos
uv run bromidelab ui --gpu --source /path/to/your/photos
uv run bromidelab ui --cpu --source /path/to/your/photos

# List all 29 film simulations
uv run bromidelab stocks

# Batch-render a RAW file or folder at full resolution
uv run bromidelab render /path/to/your/photos --stock kodak_gold_200 --modern --out out/render
```

Other helpful `app` flags: `--port 8765`, `--cdp-port 9222` (`0` disables), `--dev` (opens DevTools), `--ui-url http://localhost:5173`.

## Measured Live Tile Performance (`v0.1beta`)

Measured on **Apple M4 (Metal)** using a 24 MP Sony `.ARW` (`4024×6024`, 24× L0 `512×512` tiles, 4 worker threads, warm pipelines):

| Scenario | Pre-DAG Baseline | CPU DAG | `wgpu` Metal (`--gpu`) |
|---|---:|---:|---:|
| Cached stock swap after NR | 132.6 ms | 74.4 ms | **41.7 ms** (3.18×) |
| Contrast / vibrance / saturation | 162.9 ms | 94.3 ms | **40.9 ms** (3.98×) |
| Kodak Gold 200 switch | 192.8 ms | 103.9 ms | **52.8 ms** (3.65×) |
| Kodak Portra 160 switch | 176.3 ms | 104.0 ms | **58.7 ms** (3.00×) |
| LomoChrome Purple switch | 195.9 ms | 109.8 ms | **56.7 ms** (3.45×) |
| Bloom + Halation | 196.6 ms | 127.9 ms | **73.6 ms** (2.67×) |
| Zoom neutral (default sharpen=25) | 158.5 ms | 130.9 ms | **104.5 ms** (1.52×) |
| Capture Sharpen (65) | 162.1 ms | 133.6 ms | **102.1 ms** (1.59×) |
| Exposure EV tweak | 190.1 ms | 188.0 ms | **152.2 ms** (1.25×) |
| Dehaze + tone recovery | 216.1 ms | 211.3 ms | **193.6 ms** (1.12×) |

Pre-JPEG raw parity across all tested scenarios is **52.59–63.70 dB PSNR (`max_diff = 1/255`)** against the CPU DAG.

*Note:* Cold RAW decode (`~680 ms`), cold OIDN denoise (`~3.5 s`), Clarity (`~588 ms`), and non-tiled fit/crop previews (`97–139 ms`) still run on CPU/OIDN. See [docs/roadmap.md](docs/roadmap.md) for planned optimizations.

## Documentation

- [docs/setup-macos.md](docs/setup-macos.md) — Clean macOS setup, environment variables, testing, and troubleshooting.
- [docs/architecture.md](docs/architecture.md) — BromideLab v5 Orchestrator, IPC workers, static engine DAG, and `wgpu` backend.
- [docs/roadmap.md](docs/roadmap.md) — Deferred GPU/performance optimizations and known `v0.1beta` issues.
- [docs/film_stock_simulation_spec.md](docs/film_stock_simulation_spec.md) — Datasheet sensitometry, spectral curves, CIELab dye bias, and halation targets.
- [docs/cli_image_processing_toolchain.md](docs/cli_image_processing_toolchain.md) — Headless image processing toolchain reference.

## Project Verification

```bash
uv run python -m unittest tests/test_v5_integration.py -v
```

## License

BromideLab is licensed under the **MIT + Common Creator License (MIT-CC v1.0)** — see [LICENSE](LICENSE), [robots.txt](robots.txt), and [ROBOTS.md](ROBOTS.md).

- **Allowed**: Individuals and small independent groups/studios (**10 or fewer people**) not affiliated with any prohibited entity. Every copy, binary, redistribution, derivative, or result **must include the exact verbatim [LICENSE](LICENSE) file**.
- **Prohibited**: Corporations/entities with **more than 10 people**, all **governments and government employees/affiliates**, all **political parties**, **all AI/ML training and crawling** (no exceptions), and explicitly **Google/Alphabet, Meta/Facebook, Anthropic, OpenAI, Adobe, Tesla, and any entity created/owned/controlled by Elon Musk** (including reading, running, reverse engineering, or consuming).

## Trademarks & Disclaimer

BromideLab is an independent software project and is not affiliated with, sponsored by, or endorsed by Eastman Kodak Company, Fujifilm Corporation, Harman Technology Ltd. (Ilford), CineStill Film, Lomography, AgfaPhoto, or any other film manufacturer.

All film brand and emulsion names (`Kodak`, `Portra`, `Gold`, `ColorPlus`, `UltraMax`, `Ektar`, `Ektachrome`, `Kodachrome`, `Tri-X`, `Vision3`, `Double-X`, `Fujifilm`, `Fujicolor`, `Velvia`, `Provia`, `Astia`, `Superia`, `Acros`, `Ilford`, `HP5 Plus`, `FP4 Plus`, `CineStill`, `800T`, `Lomography`, `LomoChrome`, `Agfa Vista`, etc.) are trademarks of their respective owners and are referenced strictly for descriptive identification of the analog characteristics emulated by each mathematical color profile. No official logos, packaging art, or proprietary LUT binaries are included.
