# Lumen Studio (`film-sim`)

Local, grain-free, AI-free RAW photo editor and darkroom workbench built around **29 photochemical film simulations** (`Camera Neutral` + 28 researched color negative, reversal slide, cinema, creative, and B&W emulsions).

## Reference & Color Science Docs

- [docs/film_stock_simulation_spec.md](docs/film_stock_simulation_spec.md) — Datasheet sensitometry, spectral sensitivity curves, CIELab dye bias, and physical halation targets.
- [docs/cli_image_processing_toolchain.md](docs/cli_image_processing_toolchain.md) — Headless image processing toolchain reference.

## Architecture

- `src/film_sim/models.py` — `FilmStockSpec`, `STOCK_SPECS` (29 calibrated stocks), `SceneTelemetry`, `EditParams`, and `PhotoState`.
- `src/film_sim/raw_io.py` — Full-resolution Sony `.ARW` / DNG / image decode (`rawpy` -> linear Rec.2020), EXIF extraction, OpenCV `INTER_AREA` proxy downsampling, and linear telemetry.
- `src/film_sim/engine.py` — Linear WB/exposure, noise-masked Richardson-Lucy capture sharpening, triple-scale MTF lens bloom, dual-stage Crimson→Amber halation, spectral coupler mixing, H&D tone curves, interactive point curve, seam-free Clarity/Dehaze, 8-band OKLab HSL, 3-way Color Grading, radial vignette, and non-destructive Crop/Straighten.
- `src/film_sim/pipeline.py` — Full-resolution single-image export (`jpeg`, `png`, `tiff`, `webp`) preserving camera EXIF.
- `src/film_sim/server.py` & `src/film_sim/static/{index.html,styles.css,app.js}` — FastAPI backend + 2-column Lightroom-style UI with live RGB histogram, EXIF bar below canvas, family-filtered Film Simulation selector, Split Wipe / Side-by-Side view, Undo/Redo, Copy/Paste/Sync, and batch export.

## Commands

```bash
# List all 29 available film simulations
uv run film-sim stocks

# Batch-render a RAW file or folder at full resolution
uv run film-sim render sample-raws --stock kodak_gold_200 --out out/render

# Launch Lumen Studio darkroom UI
uv run film-sim ui --source sample-raws
```
