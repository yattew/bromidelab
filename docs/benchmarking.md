# BromideLab Benchmarking Guide

This document defines BromideLab's manual-only benchmarking, UI health verification, and export fidelity suite. For the full inventory of active, legacy, soak, ad-hoc, and planned suites, see [benchmark_registry.md](./benchmark_registry.md).

## Purpose & Manual-Only Policy

Benchmarks exist to measure real-world performance, CPU vs GPU (`wgpu`) speedups, Electron UI responsiveness, and pixel/perceptual fidelity across camera formats, versions, and machines.

- **Manual-only execution**: Benchmarks **never** run automatically in CI, pre-commit hooks, package builds, or app startup.
- Developers invoke benchmark scripts explicitly when evaluating a change, cutting a release, or testing a new machine.
- All benchmark scripts and report artifacts follow a strict **OSI open-source / zero external CDN** policy. The generated HTML dashboard (`benchmarks/index.html`) is 100% self-contained and works offline.

## The 3 Benchmark Suites

1. **Suite 1 · Live Render (`live_cpu.json`, `live_wgpu.json`)**
   - Benchmarks interactive preview rendering across 26 scenarios on both CPU and GPU (`wgpu`) backends.
   - Reports `p50_ms` / `p95_ms` latency, GPU speedup ratios, per-stage breakdowns, pre-JPEG and JPEG parity PSNR (dB), and scrub-burst FPS.
2. **Suite 2 · Export**
   - **Suite 2A · CLI Export (`export_cli_cpu.json`, `export_cli_wgpu.json`)**: Measures throughput (`photos/min`), average `s/photo`, stacked stage timings (`decode`, `analyze`, `denoise`, `film_sim`, `encode`), per-photo wall time across all cameras, EXIF preservation, and temp-file cleanup.
   - **Suite 2B · Electron/CDP UI Export (`export_ui_cpu.json`, `export_ui_wgpu.json`)**: Verifies UI health during real batch exports—broken thumbnail count, `fgBusy` stuck detection, max main-thread longtask (ms), SSE progress monotonicity, cancel safety, RSS memory (`before` / `peak` / `after`), and **CLI ≡ UI parity**.
3. **Suite 3 · Export Fidelity & 12 Artifact Detectors (`fidelity.json`)**
   - Compares outputs across three modes (`gpu_vs_cpu`, `rcd_vs_libraw`, `format_roundtrip`), per-camera strata, synthetic targets, and 12 artifact detectors.
   - Captures `worst_patches` (`a_b64` / `b_b64` PNG pairs) for interactive inspection in the dashboard's Visual QA Diff Inspector (Split Wipe, Flicker A/B via Spacebar, Bipolar Diff at 2×/4×/8×/16× gain, and Heatmap).

## Public Downloadable Corpus

Benchmark inputs are legally clean, publicly downloadable photos defined in `tools/bench/corpus_manifest.json`. **Binary image files are never committed to git**; they are downloaded into gitignored `.bench/corpus/` and verified with SHA-256 via `tools/bench/fetch_corpus.py`.

- **Sources & Licenses**:
  - `raw.pixls.us` — `CC0-1.0`
  - Wikimedia Commons — `CC-BY-SA-4.0`
- **Core Tier (default, `--tier core`)**: 12 files, 12.2–44.8 MP (~268 MB). Safe for 8–16 GB laptops. Covers Apple iPhone 8/12 Pro/13/15, Nikon D700/Z 6, Canon EOS M10/R5, Olympus E-M1 Mark II (ColorChecker), Leica M10, Fujifilm X-T3 (X-Trans fallback), and Sony A7R II.
- **Ultra Tier (`--tier ultra`)**: 5 files, 49.9–199.8 MP (~507 MB). Stress-tests high-MP tiling and GPU buffer limits: Samsung Galaxy S23 Ultra (50 MP DNG), Sony A7R IV (61 MP ARW), Fujifilm GFX 100 (103 MP RAF), Panasonic DC-S1RM2 (177 MP RW2), and Samsung 200 MP JPEG (`16320×12240`, 64 px under `max_edge=16384`).

> **Memory-cliff warning (200 MP):** A single 177–200 MP float32 RGB buffer requires ~2.1–2.4 GB of RAM before pipeline intermediates. Only run `--tier ultra` on machines with sufficient headroom; expect hardware fallback tiling on 16 GB laptops.

## Strict OSI Open-Source Licensing Policy

All core tooling uses OSI-approved open-source packages (Python stdlib, `wgpu`, `numpy`, `scipy`, etc.).

- **Optional Tier 3 OSI metrics** (reported as installed badges in Suite 3 when present in the environment) may be added only if OSI-licensed.
- **Explicitly excluded (non-commercial / proprietary)** tools must never be added as dependencies or invoked by the suite: `pyiqa`, `PieAPP`, `TOPIQ`, Imatest, and DXOMARK Analyzer.

## CPU vs GPU Benchmarking & Dashboard Generation

Fetch the corpus first (Core tier by default):

```bash
# Download and SHA-256 verify Core 12 cameras (~268 MB)
uv run python tools/bench/fetch_corpus.py --tier core

# Optional: verify cached files without re-downloading
uv run python tools/bench/fetch_corpus.py --tier core --verify-only

# Optional: fetch Ultra 5 high-MP cameras (~507 MB)
uv run python tools/bench/fetch_corpus.py --tier ultra
```

Run the full CPU vs GPU benchmark suite and open the self-contained dashboard:

```bash
# Full run (Core tier, CPU + GPU, generate and open dashboard)
uv run python tools/bench/run_all.py --run-cpu --run-gpu --open

# High-MP tiling & OOM stress run
uv run python tools/bench/run_all.py --tier ultra --run-cpu --run-gpu --open
```

Regenerate the offline HTML dashboard directly from any run directory or history store:

```bash
uv run python tools/bench/report_html.py \
  --run-dir .bench/runs/<version>/<run_id> \
  --runs-root .bench/runs \
  --history-dir benchmarks/history \
  --out benchmarks/index.html
```

Individual suite flags can also be passed to `run_all.py` when iterating on a single area (for example, running only Live Render or only Fidelity).

## Storage, Retention & Promotion Workflow

1. **Immutable Intermediate Runs (`.bench/runs/<version>/<run_id>/`)**
   - Every local run creates a new timestamped directory (`YYYYMMDDTHHMMSSZ_<git_sha>`, with numeric collision suffix if needed).
   - Intermediate runs are **append-only** and gitignored so earlier measurements within a version are never overwritten.
2. **Promoting Final Release Snapshots (`benchmarks/history/<version>/`)**
   - Only final, verified snapshots are promoted to git using `tools/bench/promote.py`.
   - Promoted JSON files live under `benchmarks/history/<version>/` on `main` and feed cross-version, cross-machine trend charts.
3. **Regenerating `benchmarks/index.html`**
   - Run `tools/bench/report_html.py --out benchmarks/index.html` after each run or promotion. The **Version & Machine History** tab merges both promoted snapshots and local intermediate runs.

## Machine Fingerprinting

`tools/bench/common.py` automatically records machine metadata inside every run's `meta.json`:

- OS name and version
- Hardware model and chip/CPU name
- CPU core count and architecture
- GPU adapter and backend (via `wgpu`)
- Total RAM (GB) and disk size (GB)
- Python version
- Formatted display label (for example, `MacBook Air Apple M4 · 16GB RAM · 245GB SSD` vs future Windows x64 discrete-GPU machines)

Use `--machine-label "<custom label>"` when recording a run to override the auto-detected display label.

## Fidelity Methodology & Regression Gates

Suite 3 evaluates image fidelity systematically:

- **3 Modes**: `gpu_vs_cpu` (backend parity), `rcd_vs_libraw` (demosaic comparison), and `format_roundtrip` (encode/decode stability).
- **4 Metric Tiers**:
  - Tier 1: Pixel-level error metrics (e.g., PSNR, MSE/MAE, spatial `p`-norms).
  - Tier 2: Perceptual & color metrics (e.g., SSIM, ΔE00 / Oklab color error).
  - Tier 3: Optional installed OSI perceptual metrics (badged in the report when present).
  - Tier 4: Domain-specific artifact detectors (12 detectors covering zippering, chroma moiré, halos, clipping, banding, PDAF artifacts, and similar defects).
- **OIIO-Style Dual Gates**: Thresholds evaluate both aggregate error and spatial worst-case norms (`p`-norms / worst patches) to catch localized defects that averages hide.
- **Statistical Regression Gate**: Paired Wilcoxon signed-rank test combined with a 5,000-resample bootstrap 95% confidence interval on median delta.
- **Noise-vs-Detail Pareto**: Tracks denoising changes so noise reduction gains are weighed against high-frequency detail retention.

## Exit Codes & Troubleshooting

| Exit Code | Meaning |
| --- | --- |
| `0` | `PASS` — All executed suites and regression gates passed. |
| `1` | `FAIL` — One or more suites, integrity checks, or regression gates failed. |
| `2` | `WARN` — Completed without hard failure, but one or more warnings triggered. |

**Troubleshooting notes:**

- **Missing JSON files in report**: `report_html.py` handles missing optional suite files gracefully (for example, GPU-only runs or Suite-1-only runs) and renders placeholder messages instead of failing.
- **SHA-256 mismatch during fetch**: `fetch_corpus.py` removes the partial download and re-fetches automatically when cached files fail verification. Verify upstream availability if a file repeatedly fails.
- **GPU adapter reported as `unavailable` or `unknown`**: Confirm `wgpu` is installed in the active environment and GPU drivers are available; CPU-only suites can still run independently.
- **No Visual QA patches shown**: The interactive diff inspector activates whenever `fidelity.json` contains `worst_patches` entries with `a_b64` or `b_b64` PNG payloads.
