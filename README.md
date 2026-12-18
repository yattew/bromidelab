# BromideLab

Local, grain-free photochemical RAW darkroom built around **29 film simulations** (`Camera Neutral` + 28 researched color negative, reversal slide, cinema, creative, and B&W emulsions) with **Accurate Film** and **✦ Modern Film** modes plus a 3-stage Metal-accelerated denoising pipeline.

## Reference & Color Science Docs

- [docs/film_stock_simulation_spec.md](docs/film_stock_simulation_spec.md) — Datasheet sensitometry, spectral sensitivity curves, CIELab dye bias, and physical halation targets.
- [docs/cli_image_processing_toolchain.md](docs/cli_image_processing_toolchain.md) — Headless image processing toolchain reference.

## Architecture

- `src/film_sim/models.py` — `FilmStockSpec`, `STOCK_SPECS` (29 calibrated stocks), `SceneTelemetry`, `EditParams`, and `PhotoState`.
- `src/film_sim/raw_io.py` — Full-resolution Sony `.ARW` / DNG / image decode (`rawpy` `DHT` + `FBDD.Full` -> linear Rec.2020), EXIF extraction, OpenCV `INTER_AREA` proxy downsampling, and linear telemetry.
- `src/film_sim/denoise.py` — 3-stage hybrid RAW denoiser combining Intel **OIDN** (`v2.5.1` Metal/CPU subgrid `3×3` / `2×2`), Anscombe noise floor estimation, and 4-scale shadow-aware Garrote wavelet chroma cloud shrinkage.
- `src/film_sim/engine.py` — Linear WB/exposure, multi-stage denoising, noise-masked Richardson-Lucy capture sharpening, triple-scale MTF lens bloom, dual-stage Crimson→Amber halation, spectral coupler mixing, **Modern Film** dynamic-range/chroma refinement, H&D tone curves, interactive point curve, seam-free Clarity/Dehaze, 8-band OKLab HSL, 3-way Color Grading, radial vignette, and non-destructive Crop/Straighten.
- `src/film_sim/pipeline.py` — Full-resolution single-image export (`jpeg`, `png`, `tiff`, `webp`) preserving camera EXIF.
- `src/film_sim/server.py` & `src/film_sim/static/{index.html,styles.css,app.js}` — FastAPI backend + 2-column darkroom UI with lazy OIDN proxy caching, live RGB histogram, EXIF bar below canvas, family-filtered Film Simulation selector, **Accurate vs. Modern Film** toggle, **Presence, Detail & Noise** quick presets, Split Wipe / Side-by-Side view, Undo/Redo, Copy/Paste/Sync, and batch export.

## Commands

```bash
# List all 29 available film simulations
uv run bromidelab stocks

# Batch-render a RAW file or folder at full resolution (or --modern with auto-NR)
uv run bromidelab render sample-raws --stock kodak_gold_200 --modern --out out/render

# Launch BromideLab darkroom UI
uv run bromidelab ui --source sample-raws
```

## Desktop App (Electron)

Install the Electron shell dependencies once, then launch the desktop darkroom:

```bash
# Install Electron dependencies (once)
npm --prefix electron install

# Launch the Electron desktop darkroom (opens Select Project picker)
uv run bromidelab app

# Or open directly into a specific project folder
uv run bromidelab app --source sample-raws

# Open DevTools on startup, or swap the loaded frontend URL (e.g., Vite dev server)
uv run bromidelab app --dev
uv run bromidelab app --ui-url http://localhost:5173
```

- Chromium remote debugging (CDP) runs on port `9222` by default (`--cdp-port 9222`, or `--cdp-port 0` to disable).

## Trademarks & Disclaimer

BromideLab is an independent software project and is not affiliated with, sponsored by, or endorsed by Eastman Kodak Company, Fujifilm Corporation, Harman Technology Ltd. (Ilford), CineStill Film, Lomography, AgfaPhoto, or any other film manufacturer.

All film brand and emulsion names (`Kodak`, `Portra`, `Gold`, `ColorPlus`, `UltraMax`, `Ektar`, `Ektachrome`, `Kodachrome`, `Tri-X`, `Vision3`, `Double-X`, `Fujifilm`, `Fujicolor`, `Velvia`, `Provia`, `Astia`, `Superia`, `Acros`, `Ilford`, `HP5 Plus`, `FP4 Plus`, `CineStill`, `800T`, `Lomography`, `LomoChrome`, `Agfa Vista`, etc.) are trademarks of their respective owners and are referenced strictly for descriptive identification of the analog characteristics emulated by each mathematical color profile. No official logos, packaging art, or proprietary LUT binaries are included.
