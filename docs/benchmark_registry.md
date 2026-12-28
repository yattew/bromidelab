# BromideLab Benchmark & Stress-Test Registry

Single registry of every benchmark, fidelity suite, stress/soak harness, and ad-hoc audit in BromideLab. All suites are **manual-only** (never run in CI, pre-commit, packaging, or app startup).

See [benchmarking.md](./benchmarking.md) for methodology, machine fingerprinting, and licensing rules.

## Registered Suites

| ID | Name | Category | Status | Entry Point | Git Status | Corpus / Inputs | Primary Output | Latest Recorded Artifact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `live` | Suite 1 · Live Render | Performance + Parity | Active | `tools/bench/suite_live.py` (via `run_all.py`) | Tracked | `core` (12 RAW/JPEG, 12–45 MP) or `ultra` (5 files, 50–200 MP) | `live_cpu.json`, `live_wgpu.json` (26 scenarios: p50/p95, speedup, PSNR, scrub FPS) | `.bench/runs/v0-1-beta/20261225T092120Z_6012981/`, `.bench/runs/v0-2-beta/20261225T100247Z_6012981/` |
| `export_cli` | Suite 2A · CLI Export | Throughput | Active | `tools/bench/suite_export_cli.py` (via `run_all.py`) | Tracked | `core` or `ultra` via `fetch_corpus.py` | `export_cli_cpu.json`, `export_cli_wgpu.json` (photos/min, stage timings, EXIF check) | Same as `live` |
| `export_ui` | Suite 2B · Electron/CDP UI Export | UI Health + Parity | Active | `tools/bench/suite_export_ui.mjs` (via `run_all.py`) | Tracked | `core` or `ultra` via Electron + CDP | `export_ui_cpu.json`, `export_ui_wgpu.json` (longtask, `fgBusy`, SSE, RSS, CLI≡UI) | Same as `live` |
| `fidelity` | Suite 3 · Export Fidelity & 12 Detectors | Numerical / Perceptual QA | Active | `tools/bench/suite_fidelity.py`, `artifact_detectors.py`, `fidelity_metrics.py`, `synthetic_targets.py` | Tracked | `core` / `ultra` + synthetic targets | `fidelity.json` (`gpu_vs_cpu`, `rcd_vs_libraw`, `format_roundtrip`, `worst_patches`, Wilcoxon/bootstrap gates) | Same as `live` |
| `report` | Dashboard Builder & Promoter | Reporting | Active | `tools/bench/run_all.py`, `report_html.py`, `promote.py` | Tracked | `.bench/runs/` + `benchmarks/history/` | Offline `dashboard.html` / `benchmarks/index.html` (`benchmarks/history/` not yet populated) | `.bench/latest_dashboard.html` |
| `pipeline_legacy` | Legacy Pipeline Micro-Bench | Performance + Parity | Legacy (untracked) | `tools/bench_pipeline.py`, `tools/bench_report.py` | Untracked | Local sample + `.bench/ref_tiles/` (16 ref JPEGs) | `.bench/{baseline,cpu_dag,cpu_dag_opt,wgpu_v1,wgpu_opt1..5}.json` | `.bench/wgpu_opt5.json` (2026-12-21) |
| `soak` | Electron + CDP Soak / Stability Harness | Stress / Stability | Active (ready to track) | `tools/soak/soak.mjs`, `tools/soak/report.mjs` | Local in `tools/soak/` (uncommitted) | `SOAK_SOURCE` folder (`steak lunch day` default; 10k project via env) | `.soak/<stamp>/{samples,ops,events}.jsonl`, `status.json`, `report.html` | `.soak/smoke/` (`done`, 8.2m, 109 ops, 0 opFails, 2 `backendLogErr`); `.soak/run-3h/` (stopped 39.7/180m, 735 ops, 0 errors, RSS 2024 MB) |
| `color_deviation` | Suite 5 · Zoom Color Deviation Audit | Perceptual Parity | Active (ready to track) | `tools/bench/suite_color_deviation.py` | Local in `tools/bench/` (uncommitted) | `core` corpus (or `--image` custom paths) | `.bench/color_deviation.json`, `.bench/color_deviation.html` (`Fit` vs `100%–600%` `10%` steps vs `Export` CIE ΔE2000) | Verified before/after `v5.5.0` NR/vignette fixes |
| `fit_vs_tile_bench` | Option 1 vs Option 2 Fit Strategy Bench | Architecture Tradeoff | Ad-hoc (external scratch) | Conversation scratch `bench_opt1.py`, `bench_opt2.py` | Not in repo | 5 images (`DSC05925.ARW`, Nikon Z6, A7R II, R5, 48 MP JPEG) | Cold/warm latency + shadow color parity HTML report | Selected Option 1 (`v5.4.0`) |
| `film_sim_accuracy` | Suite 4 · Digital-vs-Film Stock Accuracy | Photochemical Fidelity | Active (`>=5`-sample cut applied) | `tools/bench/suite_film_sim.py` + `tools/bench/film_ref_manifest.json` | Tracked (updated) | Reference-only manifests: **`299` active pairs / `18` qualifying stocks (`>=5`)** in `film_ref_manifest.json` · `9` deferred `<5` BromideLab pairs in `film_ref_deferred_manifest.json` · `20` extra/hold/marginal in `film_ref_extra_stocks_manifest.json` (full `328`/`31` intact in `.bench/corpus/paired_library/`) | `.bench/film_sim_accuracy.json`, `.bench/film_sim_report.html` (paired luminance-zone ΔE00, bounded linear EV alignment, chroma ΔE, per-`scene_bucket`, `-6..+4 EV` `Film-Base` DR wedge, diagnostic caveat section) | **`v5.6.0` (`stocks_hash=2d966f405a0c`, `72.93s` on prior 115-pair set):** `mean_paired_zone_de` **9.558** · `mean_ev_aligned_de` **7.395** · `RawDig→Film` **10.571** · **`DR wedge 18/18 PASS`** |
| `tune_film_stocks` | Film Stock Tuning & LOOCV Gate Pipeline | Photochemical Calibration | Active (R1+R2 completed) | `tools/bench/tune_film_stocks.py` (reads/applies [`src/bromidelab/data/film_stocks/`](../src/bromidelab/data/film_stocks/)) | Tracked (new) | Clean non-flagged Suite 4 pairs + `.bench/corpus/film_datasheets/` curve/slope priors + VLM Judge 4-panel sheets | `.bench/candidates/<stamp>/` (`<stock_id>.json`, `summary.json`, `diff_report.html`, `vlm_sheets/`, `latest` symlink); `--apply` backs up to `.bench/history/stocks_<stamp>/` | R1 Powell + R2 VLM-guided promoted **15/18** stocks (backup `.bench/history/stocks_20261227T103147Z`), honest `HOLD` on `kodak_portra_400`, `kodak_colorplus_200`, `ilford_hp5_plus_400` |

## Corpus Registry

| Tier / ID | Manifest | Files | Size / Resolution | License Policy | Local Cache |
| --- | --- | --- | --- | --- | --- |
| `core` | `tools/bench/corpus_manifest.json` | 12 | ~268 MB (12.2–44.8 MP) | `CC0-1.0` (`raw.pixls.us`), `CC-BY-SA-4.0` (Wikimedia) | `.bench/corpus/core/` (fetched, gitignored) |
| `ultra` | `tools/bench/corpus_manifest.json` | 5 | ~507 MB (49.9–199.8 MP) | Same public licenses | Not fetched locally |
| `film_ref` | `tools/bench/film_ref_manifest.json` + `tools/bench/film_ref_extra_stocks_manifest.json` | **328 unique pairs / 31 stocks** (`308` active BromideLab + `20` extra/hold/marginal; `1` quarantined) | Mixed digital (incl. `.ARW`/`.RW2`/`.CR3` RAW) + film scan pairs (`1.66 GiB` unique hardlinked) | Public/permissive reference-only URLs cached in gitignored `.bench/corpus/paired_library/` — **do not commit copyrighted images to this public repo** | `.bench/corpus/paired_library/<stock_id>/<NNN>_<pair_id>/{digital.<ext>, film.<ext>, meta.json}` (gitignored; 0 Fuji-sim) |

## Tracked Film Stocks (28 + `neutral`)

- **C-41 (11):** `kodak_gold_200`, `kodak_colorplus_200`, `kodak_ultramax_400`, `kodak_portra_160`, `kodak_portra_400`, `kodak_portra_800`, `kodak_ektar_100`, `fujifilm_pro_400h`, `fujifilm_superia_400`, `fujifilm_c200`, `agfa_vista_200`
- **Slide (5):** `kodak_ektachrome_e100`, `kodachrome_64`, `fujifilm_provia_100f`, `fujifilm_astia_100f`, `fujifilm_velvia_50`
- **Cinema (4):** `cinestill_800t`, `cinestill_400d`, `cinestill_50d`, `kodak_vision3_500t`
- **Creative / Lomo (3):** `lomography_cn_800`, `lomochrome_metropolis`, `lomochrome_purple`
- **B&W (5):** `kodak_trix_400`, `ilford_hp5_plus_400`, `fujifilm_acros_100`, `ilford_fp4_plus_125`, `kodak_doublex_5222`

## Suite 4 Verified Coverage (Expanded 2026-12-27 — 328 Unique Pairs / 31 Stocks)

Unified flat local browsable archive: `.bench/corpus/paired_library/<stock_id>/<NNN>_<pair_id>/{digital.<ext>, film.<ext>, meta.json}` (APFS hardlinked, gitignored; see `.bench/corpus/paired_library/inventory.json` and `README.md` for full per-stock tables and provenance).

- **Fuji film-simulation / recipe comparisons removed:** All 81 previously collected Fuji-sim comparisons (`31` in `thin_color_hunter`, `34` in `existing_bw_hunter`, `16` in prior `film_ref_manifest.json`) were deleted per user preference (**0** retained).
- **Tracked manifests (cut to `>= 5` usable non-hold/non-marginal pairs per stock):**
  - `tools/bench/film_ref_manifest.json`: **299** active pairs across **18** qualifying BromideLab stocks (+1 quarantined `fm_500t_sofa_print2383`).
  - `tools/bench/film_ref_deferred_manifest.json`: **9** deferred `<5`-pair BromideLab pairs (`kodak_portra_800`: 4 usable [+4 hold/marg in extra], `lomochrome_metropolis`: 3, `kodachrome_64`: 1, `lomography_cn_800`: 1).
  - `tools/bench/film_ref_extra_stocks_manifest.json`: **20** extra non-BromideLab stock pairs + `hold_edited_digital`/`marginal` audit pairs (incl. `ilford_fp4_plus_125`: 1 held).
  - Local active view index: `.bench/corpus/paired_library/active_dataset.json` (all `328` pairs / `31` stocks kept intact in `.bench/corpus/paired_library/`).
- **Zero-pair BromideLab stocks (5 / 28):** `agfa_vista_200`, `cinestill_50d`, `fujifilm_acros_100` (after removing all Acros-sim comparisons), `fujifilm_astia_100f`, `kodak_doublex_5222`.
- **Master/RAW archives kept under `.bench/corpus/film_ref_staging/thin_color_hunter/images/`:** EPFL `cs-413-cinestill/800t-emulation` (`.TIF`/`.RW2`), Anthonygansauer PIXLS `t/48209` (`.RW2`/`.tif`/Noritsu/RA4), Dhaliwal Gold 200 (`.ARW`), CML `Skin` 10-bit `.dpx` masters, plus Valvula 2013 PNGs in `databases_hunter/`.
- **Previous baseline note:** `v5.6.0` Suite 4 numbers above (`9.558` / `7.395`) were measured on the earlier 115-pair set before this corpus expansion and Fuji-sim removal; no tuning or re-benchmark has been run on the 328-pair set yet.

## Reference Open Datasets & Physics Sources (Fetched, Gitignored)

External open calibration and paired-scan repositories stored under gitignored `.bench/corpus/` (`1.9 GB` total; zero binaries committed):

| Source | Local Path | Exact Ref / SHA-256 | License | Contents & Notes |
| --- | --- | --- | --- | --- |
| [`OwlMightyCh/film-scan-calibration`](https://github.com/OwlMightyCh/film-scan-calibration) | `.bench/corpus/film_datasheets/` (77 MB) | Commit `9efdadf88b483108d78471508af23d5a5773c3e3` | Dual: **MIT** (`engine/`, docs) + **CC BY 4.0** (`data/`) | 74 film JSONs (`datasheet_curves`, `dye_density`, `spectral_sensitivity`, `mtf` across Portra 160/400/800, Gold 200, Ultramax 400, Ektar 100, Pro 400H, Superia Premium 400, Provia 100F, Velvia 50/100, Ektachrome E100, Vision3 50D/200T/250D/500T, Fujifilm 200/400, Kodak 2393), 4 print papers, 46 camera SSFs, 10 standards. Primary physics prior for Phase 3 H&D curve & unverified stock anchoring. |
| [`DhaliwalX/gold200-dataset`](https://github.com/DhaliwalX/gold200-dataset) | `.bench/corpus/gold200_dataset/` (1.1 GB incl. zip) | `v1.0` zip (`555,013,710 B`, SHA-256 `07b2ab7e81cb2e4397cde501cff4ec18652a67210829a24fa149d40e5b773684`) | **CC BY-SA 4.0** | 3 Sony A7C II RAWs (`frame13` Barn, `frame17` Sunflowers, `frame18` Gladiolus) + 3-channel narrowband RGB-LED film ARWs (B≈455, G≈522, R≈625 nm) + 3 clear-base flat-fields. Film scans are **horizontally mirrored** (emulsion side) and require RGB registration + density inversion — photochemical / `Film-Base` calibration source, not drop-in JPEG. |
| [`mikasenghaas/sillystill`](https://github.com/mikasenghaas/sillystill) (`table_cafe`) | `.bench/corpus/film_ref/sillystill_table_cafe_{digital.ARW,film.JPG}` (31.2 MB) | `master` raw URLs; ARW SHA-256 `d1252bc9c2ccda6180e84f73257d1ba7bf40c3ab547e3840abe3d2c245e07b45`, JPG SHA-256 `41c2b914c51dcad6f13dcbf45e11959bcfeba7dc623b279d88e76ca000e4d358` | No license stated (research ref only) | Drop-in Sony A7 RAW (`6000×4000`) ↔ real CineStill 800T scan (`3637×2433`), same orientation, visible red halation. Ready to add alongside the 5 paper JPEG pairs in `film_ref_manifest.json`. |
| [`ttgroup/blueneg-release`](https://huggingface.co/datasets/ttgroup/blueneg-release) | Not fetched locally | HF dataset (491 aged 1988–2000s negs ↔ 398 lab prints) | Free w/ credit (`Tien-Tsin Wong`) | Negative↔print paired archive (`preview`/`pseudogt` samples staged under `.bench/corpus/film_ref_staging/datasets_hunter/`); skip 274 GB 16-bit DNGs. |

## Manual Grabs Checklist (User Follow-Up)

Items blocked by rate limits, bot/login walls (HTTP 403/429), author outreach, or requiring original captures:

- [ ] **Twin Lens Life (`kodak_ektar_100`):** `https://twinlenslife.com/2011/01/digital-vs-film-canon-5d-mark-ii-vs.html` (Canon 5D MkII vs Kodak Ektar 100; Flickr returned HTTP 429 on photo IDs `5383521927`, `5384126510`, `5384126848`).
- [ ] **Reddit (`kodak_portra_800`, HTTP 403):** `https://www.reddit.com/r/analog/comments/1jty5eh/three_analogdigital_comparisons/`, `https://www.reddit.com/r/filmphotography/comments/ohqtw0/film_vs_digital/`.
- [ ] **DPReview & Reddit (`kodak_ektachrome_e100`, HTTP 403):** DPReview threads `4569565`, `4576356`, `4808304`, `4862590`; Reddit posts `1iyg5j7`, `1i3b72p`.
- [ ] **`sillystill` author email outreach (`cinestill_800t`):** Contact `p.r.lardet@sms.ed.ac.uk` / Mika Senghaas regarding unreleased 41 raw / 38 processed CineStill 800T pairs.
- [ ] **Personal camera + film shots wishlist (8 zero-pair stocks):** `kodak_portra_800`, `agfa_vista_200`, `kodachrome_64`, `fujifilm_astia_100f`, `cinestill_50d`, `kodak_vision3_500t`, `lomography_cn_800`, `kodak_doublex_5222`.

## Open Registry Actions

1. Promote verified `v0.1-beta` and fresh `v0.2-beta` (`v5.5.0+`) runs into `benchmarks/history/` via `tools/bench/promote.py`.
2. Decide whether to commit or retire untracked `tools/bench_pipeline.py`, `tools/bench_report.py`, and `tools/soak/`.
3. Re-run `v0.2-beta` full benchmark (`core`, CPU + GPU) and fresh 1-hour 10k soak (currently paused in [todo.md](./todo.md)).
4. Complete Suite 4 dataset expansion (target 10+ diverse lighting/color pairs per stock across blogs & dataset providers) and fix `apply_hd_tone_curve` endpoint domain (`u=0.775` white cap) + Suite 4 metrics before tuning stock math.
