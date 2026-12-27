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
| `film_sim_accuracy` | Suite 4 · Digital-vs-Film Stock Accuracy | Photochemical Fidelity | Active (manifest expanded; re-run pending) | `tools/bench/suite_film_sim.py` + `tools/bench/film_ref_manifest.json` | Local in `tools/bench/` (uncommitted) | Reference-only manifest fetched into gitignored `.bench/corpus/film_ref/` (**20 / 28 stocks**, **114 verified pairs**, +1 quarantined cinema-print pair `fm_500t_sofa_print2383` excluded from scoring) | `.bench/film_sim_accuracy.json`, `.bench/film_sim_report.html` (per-stock closest + worst pair, Lab zone deltas, improvement vs raw digital) | Prior 42-pair / 16-stock baseline: 24.68s · Mean `Sim→Film ΔE00` 9.482 · `RawDig→Film ΔE00` 9.716 · net +0.234 (3 improved, 6 flat, 7 regressed) · 2794.3 KB report (re-run pending after open dataset fetch + tweak plan) |

## Corpus Registry

| Tier / ID | Manifest | Files | Size / Resolution | License Policy | Local Cache |
| --- | --- | --- | --- | --- | --- |
| `core` | `tools/bench/corpus_manifest.json` | 12 | ~268 MB (12.2–44.8 MP) | `CC0-1.0` (`raw.pixls.us`), `CC-BY-SA-4.0` (Wikimedia) | `.bench/corpus/core/` (fetched, gitignored) |
| `ultra` | `tools/bench/corpus_manifest.json` | 5 | ~507 MB (49.9–199.8 MP) | Same public licenses | Not fetched locally |
| `film_ref` | `tools/bench/film_ref_manifest.json` | 114 verified pairs / 20 stocks (+1 quarantined) | Mixed digital + film scan pairs | Public/permissive URLs fetched into gitignored cache — **do not commit copyrighted images to this public repo** | `.bench/corpus/film_ref/` (42/42 prior SHA-256 verified; 72 newly merged pending fetch/re-run, gitignored) |

## Tracked Film Stocks (28 + `neutral`)

- **C-41 (11):** `kodak_gold_200`, `kodak_colorplus_200`, `kodak_ultramax_400`, `kodak_portra_160`, `kodak_portra_400`, `kodak_portra_800`, `kodak_ektar_100`, `fujifilm_pro_400h`, `fujifilm_superia_400`, `fujifilm_c200`, `agfa_vista_200`
- **Slide (5):** `kodak_ektachrome_e100`, `kodachrome_64`, `fujifilm_provia_100f`, `fujifilm_astia_100f`, `fujifilm_velvia_50`
- **Cinema (4):** `cinestill_800t`, `cinestill_400d`, `cinestill_50d`, `kodak_vision3_500t`
- **Creative / Lomo (3):** `lomography_cn_800`, `lomochrome_metropolis`, `lomochrome_purple`
- **B&W (5):** `kodak_trix_400`, `ilford_hp5_plus_400`, `fujifilm_acros_100`, `ilford_fp4_plus_125`, `kodak_doublex_5222`

## Suite 4 Verified Coverage & Gaps (Target: 10+ Diverse Pairs Each)

Updated after visual QA merge of `expander_10plus` (60/64 approved; 4 rejected) and `deep_hunter` (12 core pairs approved + 1 cinema-print caveat pair quarantined): **114 verified pairs across 20 / 28 non-`neutral` stocks** (plus 1 quarantined pair in `quarantined_pairs`). Target per stock is **10+ diverse same-scene digital-vs-analog pairs** spanning `daylight_balanced`, `dark_low_light`, `bright_highlight`, `mixed_weird_color`, `portrait_skin`, `overcast_flat`, `color_chart`, and `high_contrast` buckets.

**Visual QA Rejections (not merged):** `hb_lcp_rooftop_portrait`, `hb_lcm_rooftop_portrait` (Lomography #352726 Example 4 / `ex4_terrace` — camera position/angle mismatch, plus harsh sun vs overcast mismatch on Metropolis), and `hb_lcp_hat_portrait`, `hb_lcm_hat_portrait` (Lomography #352726 Example 5 / `ex5_portrait` — direct sunlight vs overcast shade, different background/location, pose & jacket mismatch).

### Verified Stock Counts (20 / 28 Non-`neutral` Stocks — 114 Pairs)

| Stock ID | Family | Verified Pairs | Flags / Caveats |
| --- | --- | ---: | --- |
| `kodak_trix_400` | B&W | 22 | 19 PetaPixel (`pp_trix_*`, bottom 7% label crop; #26–#36 pushed +1 stop), 1 Leicaphilia M2, 1 Leicaphilia M6 SFW portrait, 1 MOJA Platas |
| `fujifilm_pro_400h` | C-41 | 12 | 12 Rebecca Lily Fuji X-E1 side-by-side composites |
| `kodak_portra_400` | C-41 | 11 | 3 Street Silhouettes + 8 GotFilm OM-4 (`thorium_lens_caveat: true`, OM 50/1.4) |
| `fujifilm_acros_100` | B&W | 10 | All 10 Fuji X Passion (`double_simmed: true`, digital uses Fuji X-Pro2 Acros) |
| `lomochrome_purple` | Creative | 9 | 3 Lomography #352726 Vienna + 6 Burnt Embers |
| `fujifilm_c200` | C-41 | 7 | 7 Hatena (`tabing`, scan border crop) |
| `ilford_fp4_plus_125` | B&W | 6 | 6 Barbano (scan border crop; `lShift` spread noted on prior 5 pairs) |
| `kodak_portra_160` | C-41 | 6 | 1 Julia Trotti, 3 Analog Reference Substack (Venice), 2 Jörg Bergs (EI 100) |
| `cinestill_800t` | Cinema | 5 | 5 arXiv:2411.15967v1 (`sillystill` subset) |
| `fujifilm_superia_400` | C-41 | 4 | 3 Street Silhouettes + 1 35mmc sunset |
| `kodak_ektar_100` | C-41 | 4 | 1 Moraine Lake outlier, 2 Valdosta in Film, 1 35mmc sunset |
| `kodak_ektachrome_e100` | Slide | 3 | 3 EMULSIVE (sprocket/rebate crop on stairs/reception; umbrella pushed +1 stop) |
| `kodak_gold_200` | C-41 | 3 | 1 pixls.us #48707 (`pixls_gold_pond_digital.jpg` = MPO 0V2A7101, `_film.jpg` = JPEG 0V2A7304) + 2 analoge-fotografie.net |
| `lomochrome_metropolis` | Creative | 3 | 3 Lomography #352726 Vienna (shares scenes with `lomochrome_purple`) |
| `fujifilm_provia_100f` | Slide | 2 | 2 Wide Bright Pass (`lr_autotone_baseline: true`, LR 3.6 Auto Tone digital) |
| `ilford_hp5_plus_400` | B&W | 2 | 1 Rob Nguyen sink + 1 muada.com museum reflection |
| `kodak_colorplus_200` | C-41 | 2 | 2 note.com dailynotebook (`lShift=+10/+17`, `aspect_diff=0.116`) |
| `cinestill_400d` | Cinema | 1 | 1 MOJA Platas (Route 66 daylight) |
| `fujifilm_velvia_50` | Slide | 1 | 1 Land and Colors Slovakia trees |
| `kodak_ultramax_400` | C-41 | 1 | 1 Sana Hayakawa Yokohama (matched bottom `[0,0,1,0.86]` date-stamp crop) |

*Quarantined (not in `pairs`, excluded from Suite 4 baseline mean):* `fm_500t_sofa_print2383` (`kodak_vision3_500t` — real Vision3 500T negative scan printed via custom Kodak 2383 LUT, compared against Sony FX3 S-Log3→Rec.709; stored under `quarantined_pairs`).

### Unverified Stocks (8 Stocks, 0 Verified Pairs — Do Not Tune Yet)

| Stock ID | Family | Status | Known Dead Ends / Blockers |
| --- | --- | --- | --- |
| `kodak_portra_800` | C-41 | Unverified (0/10+) | Only Reddit threads found (HTTP 403 to direct fetch); public blogs mostly Portra 400/160 |
| `agfa_vista_200` | C-41 | Unverified (0/10+) | `austerityphoto.co.uk` rejected (tiny labeled 3×2 grids, framing shift, rebranded C200); `streetsilhouettes` is Vista 400 |
| `kodachrome_64` | Slide | Unverified (0/10+) | `gurneyjourney` rejected (digital explicitly retouched to imitate Kodachrome; variant unconfirmed) |
| `fujifilm_astia_100f` | Slide | Unverified (0/10+) | Discontinued ~2011–2012; search results dominated by Fuji digital `ASTIA/Soft` simulations |
| `cinestill_50d` | Cinema | Unverified (0/10+) | No clean real same-scene digital-vs-50D scan pair located yet |
| `kodak_vision3_500t` | Cinema | Unverified (0/10+) | `kristoffertrolle.com` is film-vs-film (no digital reference); `fm_500t_sofa_print2383` is quarantined (custom 2383 print LUT) |
| `lomography_cn_800` | Creative | Unverified (0/10+) | No clean real same-scene digital-vs-CN-800 scan pair located yet |
| `kodak_doublex_5222` | B&W | Unverified (0/10+) | No clean real same-scene digital-vs-5222 scan pair located yet |

### Thin / Confounded Verified Stocks (Need Expansion Before Heavy Tuning)

- **1 pair only (zero variance estimate):** `cinestill_400d`, `fujifilm_velvia_50`, `kodak_ultramax_400`.
- **2–3 pairs only:** `kodak_colorplus_200` (2), `ilford_hp5_plus_400` (2), `fujifilm_provia_100f` (2, `lr_autotone_baseline: true`), `kodak_ektachrome_e100` (3, umbrella +1 stop), `kodak_gold_200` (3), `lomochrome_metropolis` (3, single source shared with Purple).
- **4–9 pairs:** `fujifilm_superia_400` (4), `kodak_ektar_100` (4), `cinestill_800t` (5, single source), `kodak_portra_160` (6), `ilford_fp4_plus_125` (6, single source), `fujifilm_c200` (7, single source), `lomochrome_purple` (9).
- **Single-source / caveat flags at 10+:** `fujifilm_acros_100` (10, all `double_simmed: true`), `kodak_portra_400` (11, 8 marked `thorium_lens_caveat: true`), `fujifilm_pro_400h` (12, single source), `kodak_trix_400` (22, 19 from PetaPixel; #26–#36 pushed +1 stop).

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
