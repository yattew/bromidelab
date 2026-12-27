# macOS Setup Guide (`v0.1beta`)

> **Platform Support**: BromideLab `v0.1beta` has been **tested on macOS only** (Apple Silicon / Apple M4). Intel Macs, Linux, and Windows are untested.

This guide walks through setting up BromideLab from scratch on a clean Mac.

## 1. Prerequisites

| Tool | Requirement | Notes |
|---|---|---|
| macOS | Apple Silicon recommended | Uses Metal for `pyoidn` and `wgpu` (`0.33+`). |
| `uv` | Latest | Installs Python `3.12`/`3.13` and syncs `uv.lock` automatically. |
| Node.js | 20+ (includes `npm`) | Installs Electron (`^45.8.2`) for the desktop shell. |
| Git | Any recent version | Bundled with Xcode Command Line Tools (`xcode-select --install`). |

Install prerequisites with [Homebrew](https://brew.sh/):

```bash
xcode-select --install   # skip if git is already installed
brew install uv node
```

Verify:

```bash
uv --version
node --version
npm --version
```

## 2. Clone & Install

```bash
git clone https://github.com/yattew/bromidelab.git
cd bromidelab

# Sync exact locked Python environment (creates .venv/ automatically)
uv sync

# Install Electron desktop dependencies
npm --prefix electron install
```

Notes:
- `uv sync` installs both `bromidelab` (v5) and legacy `film_sim` packages, plus `wgpu`, `pyoidn`, `rawpy`, `opencv-python-headless`, `fastapi`, and `uvicorn`.
- `npm --prefix electron install` automatically runs `scripts/brand-macos.js` to label the macOS menu bar as **BromideLab**.
- No RAW sample files are committed to git (`.ARW`/`.DNG` are ignored). Point `--source` at any local folder of Sony `.ARW`, `.DNG`, JPEG, PNG, TIFF, or WebP files.

## 3. Launch BromideLab

### Desktop App (Electron)

```bash
# Open launcher and choose a folder via macOS Finder picker
uv run bromidelab app

# Open a folder directly
uv run bromidelab app --source ~/Pictures/my-raw-shoot

# Force WebGPU (Metal) or CPU live tile rendering
uv run bromidelab app --gpu --source ~/Pictures/my-raw-shoot
uv run bromidelab app --cpu --source ~/Pictures/my-raw-shoot
```

### Browser / Headless Server Mode

```bash
uv run bromidelab ui --source ~/Pictures/my-raw-shoot
# Open http://127.0.0.1:8765 in Chrome or Safari
```

Useful flags for `ui`:
- `--host 127.0.0.1` / `--port 8765`
- `--gpu` / `--cpu` (default `auto`)
- `--no-warm` (skip queueing background thumbnail/prep jobs on startup)
- `--export-dir out/ui`
- `--device auto|metal|cpu`
- `--max-threads N` (`0` = automatic hardware profile)

### CLI Batch Export

```bash
uv run bromidelab stocks
uv run bromidelab render ~/Pictures/my-raw-shoot --stock kodak_portra_400 --film-base --auto-nr --out out/portra
```

## 4. Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `BROMIDELAB_CACHE_DIR` | `.cache/ui` | Cache location for previews, project state, themes, and logs. |
| `BROMIDELAB_RENDER_BACKEND` | `auto` | Default backend when neither `--gpu` nor `--cpu` is passed (`auto`, `wgpu`, `cpu`). |
| `BROMIDELAB_PORT` | `8765` | Backend HTTP port for the Electron wrapper. |
| `BROMIDELAB_CDP_PORT` | `0` (`9222` in `--dev`) | Chromium DevTools remote debugging port. |
| `BROMIDELAB_SOURCE` | *(empty)* | Default project folder path for Electron. |
| `BROMIDELAB_DEV` | `0` | Set to `1` to open DevTools automatically. |

## 5. Verify Your Setup

Run the integration test suite and verify WebGPU adapter detection:

```bash
# Confirm Metal/WebGPU adapter is visible to Python
uv run python -c "from bromidelab.adapters.compute import probe_wgpu_adapter; print('wgpu adapter:', probe_wgpu_adapter())"

# Run full BromideLab v5 integration & boundary tests
uv run python -m unittest tests/test_v5_integration.py -v
```

You should see your GPU printed (e.g., `Apple M4 (Metal)`) and `Ran 9 tests ... OK`.

## 6. Troubleshooting on macOS

- **Electron binary not found**: Run `npm --prefix electron install`.
- **Native folder picker fails or is blank**: Ensure Terminal / Electron has permission to automate `System Events` / Finder when macOS prompts, or pass `--source /path/to/folder` directly.
- **`wgpu` unavailable or falls back to CPU**: Check `probe_wgpu_adapter()` above. On any init/shader/runtime error, `WgpuRenderBackend` trips a circuit breaker and falls back cleanly to the CPU DAG so editing keeps working. You can also pass `--cpu`.
- **Port `8765` already in use**: Pass `--port 8770` to `app` or `ui`.
- **First launch feels slower than subsequent launches**: Cold shader compilation runs in the background on `LiveWorker` startup, and decoded/preview caches are persisted locally under `.cache/ui`.
- **Reset local cache / state**: Stop BromideLab and delete `.cache/ui` (this clears cached previews and saved project edit state — your original RAW files are never modified).
- **Check backend health & active backend**: While running, visit `http://127.0.0.1:8765/api/health` and inspect `workers.live.render_backend` (`wgpu` or `cpu`).
