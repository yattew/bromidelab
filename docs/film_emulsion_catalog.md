# Film Emulsion & Scanner Catalog

## Brand-Free Runtime Architecture

Runtime configuration files under `src/bromidelab/data/emulsions/` and `src/bromidelab/data/scanners/` contain **zero** film manufacturer names, trademarked stock names, or branded paper names. All brand references and physical datasheet mappings are strictly isolated to:

- This documentation file (`docs/film_emulsion_catalog.md`)
- The offline calibration mapping (`tools/bench/calibration_sources.json`), which is never imported by `src/bromidelab/`

All UI labels, preset IDs, and runtime loaders operate exclusively on generic, descriptive emulsion and scanner identifiers.

> **Trademark note:** `Fine Portrait` and `Cool Portrait` are used as trademark-safe display labels pending final user confirmation.

---

## Tier 1 Emulsions (10)

| `emulsion_id` | `display_name` | Inspired By | Process | Datasheet Code | Corpus Pairs | Default Scanner | Calibration Status |
|---|---|---|---|---|---:|---|---|
| `gold_negative` | Gold Negative | Kodak Gold 200 | `c41_negative` | `Gold200` | 24 (23 scorable) | `matte` | **Approved** (V2 R2, 7.9/10, pΔE00 12.22, LOOCV 12.33) |
| `fine_portrait` | Fine Portrait* | Kodak Portra 400 | `c41_negative` | `Portra400` | 46 (43 scorable) | `warm_matte` | **Approved** (R2, 7.8/10, pΔE00 8.72, LOOCV 8.83) |
| `bare_tungsten` | Bare Tungsten | CineStill 800T | `cinema_negative` | `Vision3_500T` (`V3500T`, no remjet) | 21 (17 scorable) | `cinema` | **Approved** (R2, 7.8/10, pΔE00 10.15, LOOCV 10.28) |
| `fine_chroma` | Fine Chroma | Kodak Ektar 100 | `c41_negative` | `Ektar100` | 10 (6 scorable / 7 QA-kept) | `neutral` | **Approved** (R1, 7.6/10, pΔE00 11.68, LOOCV 12.61) |
| `cool_portrait` | Cool Portrait* | Fujifilm Pro 400H | `c41_negative` | `Pro400H` (SSF fallback: `Fujifilm400`) | 15 (15 scorable) | `warm_matte` | **Approved** (R1, 8.2/10, pΔE00 5.87, LOOCV 6.08) |
| `neutral_slide` | Neutral Slide | Fujifilm Provia 100F | `e6_reversal` | `Provia100F` (SSF fallback: `Fujifilm200`) | 13 (13 scorable) | `neutral` | **Approved** (R2, 7.9/10, pΔE00 10.86, LOOCV 11.52) |
| `saturated_slide` | Saturated Slide | Fujifilm Velvia 50 | `e6_reversal` | `Velvia50` (SSF fallback: `Fujifilm200`) | 8 (6 scorable) | `neutral` | **Approved** (R1, 7.6/10, pΔE00 13.98, LOOCV 14.46) |
| `cinema_tungsten` | Cinema Tungsten | Kodak Vision3 500T | `cinema_negative` | `Vision3_500T` (`V3500T`, remjet) | 13 (10 scorable) | `neutral` | **Approved** (R2, 8.6/10, pΔE00 6.37, LOOCV 6.70) |
| `classic_mono` | Classic Mono | Kodak Tri-X 400 | `bw_panchromatic` | Empirical (`BwConfig`: γ=1.12, toe=0.18, knee=0.72) | 22 (22 scorable) | `neutral` | **Approved** (R3, 8.7/10, pΔE00 4.01, evΔE00 2.01, LOOCV 4.16) |
| `neutral_panchromatic` | Neutral Panchromatic | Ilford HP5 Plus 400 | `bw_panchromatic` | Empirical (`BwConfig`: γ=0.92, toe=0.28, knee=0.75) | 8 (7 scorable) | `neutral` | **Approved** (R2, 8.8/10, pΔE00 6.68, LOOCV 7.52) |

\* *Trademark-safe label pending user confirmation.*

**Total Tier 1 corpus:** **180** paired frames across 10 emulsions (**163/180** QA-kept, **162** scorable after auto-flagging `fl_tll_ektar3_face_crop`, **0** camera-sim fakes). All **10/10 emulsions** approved (**mean 8.1/10**) with zero brand strings in `src/bromidelab/data/`.

---

## Finishes (7)

| `scanner_id` | `display_name` | Mode | Physical Target | Compatible Processes | Default Blend | Status |
|---|---|---|---|---|---:|---|
| `neutral` | Neutral | `direct` | Direct linear inversion | All 5 (`neutral` + 4 film) | 0.00 | Ready |
| `flat` | Flat | `film_base` | Wide dynamic range base (replaces Film-Base toggle) | All 5 (`neutral` + 4 film) | 0.00 | Ready |
| `matte` | Matte | `optical_print` | Fujicolor Crystal Archive Type CA (H&D fallback: DP II) | All 5 (`neutral` + 4 film) | 0.46 | Ready (V2 R2 winner for `gold_negative`) |
| `gloss` | Gloss | `optical_print` | Fujicolor Crystal Archive DP II | All 5 (`neutral` + 4 film) | 0.50 | Ready |
| `lustre` | Lustre | `optical_print` | Kodak Endura Premier | All 5 (`neutral` + 4 film) | 0.48 | Ready |
| `warm_matte` | Warm Matte | `optical_print` | Kodak Portra Endura | All 5 (`neutral` + 4 film) | 0.48 | Ready (R2 winner for `fine_portrait`) |
| `cinema` | Cinema | `optical_print` | Kodak Vision Premier 2393 Color Print Film | All 5 (`neutral` + 4 film) | 0.50 | Ready (R2 winner for `bare_tungsten`) |

For non-negative processes (`neutral`, `e6_reversal`, and `bw_panchromatic`), optical print density curves are bypassed (`paper_blend = 0.0`) and finish character is expressed via each profile's additive `tone_shift_for_non_neg` (`contrast`, `black_lift`, `warmth_b`).

---

## Calibration & QA Tooling

- `tools/bench/calibration_sources.json` — Offline mapping from generic runtime IDs to corpus stock IDs, datasheet codes, and print paper keys.
- `tools/bench/calibrate_emulsion.py` — Reusable CLI for baseline caching (`--cache-only`), scanner A/B sweeps (`--paper-ab`), grouped-by-source weighted fitting + LOOCV (`--fit`), QA override application (`--qa-overrides`, auto-loading `.bench/tier1_qa/qa_overrides_all.json` when present), and persisting approved parameters back to `src/bromidelab/data/emulsions/<emulsion_id>.json` (`--write-json`).
- `tools/bench/build_emulsion_report.py` — Generates self-contained dark/light HTML reports with scanner A/B strips, inline SVG ΔE00 rankings, LOOCV stats, and best→worst ordered pair comparisons.
