# BromideLab (`v0.2-beta`)

> **Beta Status (`v0.2-beta`)** — **Tested on macOS (Apple Silicon / M4) and Windows x64.** Linux and Intel Macs have not been tested yet.

Local, grain-free photochemical RAW darkroom built around **11 brand-free film profiles** (`Camera Neutral` + 10 physics emulsions across color negative, reversal slide, cinema, and B&W) with **5 print/scan finishes** (`flat`, `matte`, `gloss`, `lustre`, `cinema`), **Film-Sim** and **Film-Base** modes, a pixel-blind Orchestrator with isolated worker processes, and a dual **CPU DAG / headless `wgpu` (Metal)** live tile renderer.

## Features

- **11 Film Profiles & 5 Finishes**: Brand-free C-41 color negative, E-6 slide, ECN-2/tungsten cinema, and B&W physics emulsions paired with interchangeable print/scan finishes (`flat`, `matte`, `gloss`, `lustre`, `cinema`).
- **Film-Sim vs. Film-Base**: Toggle authentic analog curves against a refined modern dynamic-range/chroma look.
- **Non-Destructive Darkroom**: Exposure/WB, Highlights/Shadows/Whites, Clarity/Dehaze, Capture Sharpen (Richardson-Lucy), Lens Bloom & Halation, 3-stage Denoising (OIDN Metal/CPU + wavelet chroma NR), Point Curve, 8-band OKLab HSL, 3-way Color Grading, Vignette, Crop & Straighten, Undo/Redo, Copy/Paste/Sync.
- **Comparison & Workflow**: Split Wipe and Side-by-Side (crop-aligned), Mark for Export, Batch Export (`jpeg`, `png`, `tiff`, `webp` with normalized EXIF orientation), customizable JSON themes, and a 2-pane Settings dialog.
- **Decoupled Event-Driven Engine**: FastAPI Orchestrator stays 100% pixel-blind and supervises isolated `LiveWorker` and `ExportWorker` subprocesses over AF_UNIX IPC.
- **Swappable Live Render Backends**:
  - `--gpu`: Headless double-buffered `wgpu` (`0.33+`, Metal on macOS) fused compute island with `BGRA4` JPEG encode and automatic CPU fallback.
  - `--cpu`: 8-engine static CPU DAG with selective tile-scoped ROI checkpoints (`post_dn`, `lin_core`, `post_optics`).
  - Default (`auto`): Uses `wgpu` when available on LiveWorker; **`ExportWorker` always runs the CPU reference pipeline** for consistent exports.

## Install on macOS (`v0.2-beta`, Apple Silicon)

No Python, Node.js, `uv`, or `npm` required. Installs `BromideLab.app` to `~/Applications` (Spotlight / Launchpad / Finder) and symlinks the `bromidelab` CLI to `~/.local/bin/bromidelab`. No `sudo` required.

### Option 1 — 1-Line Install (Recommended)

```bash
curl -fsSL https://raw.githubusercontent.com/yattew/bromidelab/main/scripts/install.sh | bash
```

### Option 2 — Manual `.zip` Download

1. Download `bromidelab-v0.2-beta-macos-arm64.zip` from [GitHub Releases](https://github.com/yattew/bromidelab/releases/tag/v0.2-beta) and unzip it.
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

### Headless CLI

```bash
# List all 11 film profiles
uv run bromidelab stocks

# Batch-render a RAW file or folder at full resolution
uv run bromidelab render /path/to/your/photos --stock gold_negative --film-base --out out/render
```

Other helpful `app` flags: `--port 8765`, `--cdp-port 9222` (`0` disables), `--dev` (opens DevTools).

## Documentation

- [docs/context.md](docs/context.md) — Evergreen project context, design rationale, invariants, and cross-platform notes.
- [docs/setup-macos.md](docs/setup-macos.md) — Clean macOS setup, environment variables, testing, and troubleshooting.
- [docs/architecture.md](docs/architecture.md) — BromideLab v5 Orchestrator, IPC workers, static engine DAG, and `wgpu` backend.
- [docs/todo.md](docs/todo.md) — Deferred GPU/performance optimizations, backlog TODOs, and items needing verification.
- [docs/film_stock_simulation_spec.md](docs/film_stock_simulation_spec.md) — Datasheet sensitometry, spectral curves, CIELab dye bias, and halation targets.
- [docs/cli_image_processing_toolchain.md](docs/cli_image_processing_toolchain.md) — Headless image processing toolchain reference.

## Project Verification

```bash
uv run python -m unittest tests/test_v5_integration.py -v
```

## TODO

Upcoming items tracked for future beta builds (full details & GPU optimization notes in [docs/todo.md](docs/todo.md)):

- **Windows support & installers** (`.zip` standalone bundle + 1-line PowerShell installer with Start Menu shortcut & CLI on `PATH`).
- **Linux support & one-click generic install** (Vulkan via `wgpu`, native folder picker, `.desktop` entry + CLI symlink).
- **Window transparency & blur** (macOS + Windows, cleanly inside Theme settings).
- **Custom Film-Base presets** (build and save custom film bases).

## License

BromideLab is licensed under the **MIT + Common Creator License (MIT-CC v1.0)** — see [LICENSE](LICENSE), [robots.txt](robots.txt), and [ROBOTS.md](ROBOTS.md).

- **Allowed**: Individuals and small independent groups/studios (**10 or fewer people**) not affiliated with any prohibited entity. Every copy, binary, redistribution, derivative, or result **must include the exact verbatim [LICENSE](LICENSE) file**.
- **Prohibited**: Corporations/entities with **more than 10 people**, all **governments and government employees/affiliates**, all **political parties**, **all AI/ML training and crawling** (no exceptions), and explicitly **Google/Alphabet, Meta/Facebook, Anthropic, OpenAI, Adobe, Tesla, and any entity created/owned/controlled by Elon Musk** (including reading, running, reverse engineering, or consuming).

## Trademarks & Disclaimer

BromideLab is an independent software project and is not affiliated with, sponsored by, or endorsed by Eastman Kodak Company, Fujifilm Corporation, Harman Technology Ltd. (Ilford), CineStill Film, Lomography, AgfaPhoto, or any other film manufacturer.

All film brand and emulsion names (`Kodak`, `Portra`, `Gold`, `ColorPlus`, `UltraMax`, `Ektar`, `Ektachrome`, `Kodachrome`, `Tri-X`, `Vision3`, `Double-X`, `Fujifilm`, `Fujicolor`, `Velvia`, `Provia`, `Astia`, `Superia`, `Acros`, `Ilford`, `HP5 Plus`, `FP4 Plus`, `CineStill`, `800T`, `Lomography`, `LomoChrome`, `Agfa Vista`, etc.) are trademarks of their respective owners and are referenced strictly for descriptive identification of the analog characteristics emulated by each mathematical color profile. No official logos, packaging art, or proprietary LUT binaries are included.
