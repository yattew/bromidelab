# BromideLab Agent Invariants

## Locked / Immutable Settings (User Mandate 2026-12-28)

- **Neighbor Preview Preloading (`src/bromidelab/web/app.js` — `prefetchNeighborSwitchingPreviews`)**:
  - Keep `switching` prefetch window locked at `[-1, 1, -2, 2]`.
  - Keep full `edited` prefetch window locked at `[-1, 1, 2, -2, 3]`.
  - Keep `editedPrefetchInFlight` deduplication, `X-Cache-Key` persistence into `nb.urls.edited`, and `.blob()` cache warming.
  - Do NOT widen, narrow, or remove this preloading logic unless the user explicitly asks to change it.

## Loader / Paint Completion Contract (User Mandate 2026-12-28)

- **Never clear foreground loading state or stop the action timer before the final film emulsion preview finishes decoding and painting** (`src/bromidelab/web/loader_guard.js`, `app.js`, `state.js`):
  - Only `classifyRenderDoneEvent` matches an active render job. When `activeRenderJobId` is `null` (e.g. `POST /state` still in flight), only an `interactive` `render_done` for the active photo, non-stale `photo_rev`, and expected preview kind (`cropMode ? "preview_uncropped" : "preview"`) may match — never `switching_preview`, `original_preview`, wrong `cropMode`, or stale `photo_rev`.
  - Always gate `render_done` on `store.applyPhotoRevUpdate(...) === true` and `!cls.isStaleRev`; never let a stale event clear `activeRenderJobId`, `render`, `paint`, or `photo-load`.
  - In `render_done`, call `store.beginActionWork("paint", doneActionSeq)` before `refreshStageSources`, and keep the loader alive until `waitForImgPaint` (`decode()` + 2 `requestAnimationFrame` ticks) confirms compositor paint of a final `/api/media/` URL (or hard `"error"`).
  - Never clear `photo-load` or `render` from `switching_preview`, `original_preview`, or non-`/api/media/` swaps, and never drop `"paint"` on `reason === "pending"` when `activeRenderJobId` is unset.
  - Keep target-level zoom tiles (`decoding = "sync"`) and ROI overlays awaiting `waitForImgPaint` before ending `"tiles"` / `"roi"`.
  - Verify changes against `tests/test_loader_paint_contract.mjs` (also executed by `tests/test_loader_paint_contract.py`).

## UI Debugging Target (User Mandate 2026-12-29)

- **Debug BromideLab UI in Electron via Chrome DevTools Protocol (CDP)**, not in a standalone Chrome browser tab.
  - Check `electron/main.js` `--remote-debugging-port` (`cdpPort`) and attach via CDP when verifying UI changes.

## Library & Developer UX Decisions (User Mandate 2026-12-30)

Read [docs/library_ux_decisions.md](docs/library_ux_decisions.md) before changing Library, Projects, Inspector, Burst stacks, Quick Preview, or Developer filmstrip scope bar. Key invariants:
- Copy uses **Developer** (not "Develop"); app lands in **Library**; `Tab`/`Shift+Tab` disabled; 1 project = 1 folder (folder name locked, no link-folder, no project rename).
- Projects sort **latest-to-oldest by `added_at`** (re-opening never moves a project); slim 1-per-row cards with no progress bar, no active shading/inset left bar, and inline `N picked · N rejected · N exported` (always show `0`). Opening a project never pre-selects a photo.
- `cull_status` and `marked_for_export` stay separate (with `marked_for_export` requiring `cull_status === "picked"`); Library and Developer undo/redo buffers stay separate; hide Pick/Reject on `Exported` tab; omit `EXPORT` card when unexported.
- Collapsed burst cards match single-card **2-row footer height** (start time only, no ISO, no `.btn .btn-xs` on `▸ Expand`).
- Right Inspector uses static messy 4-card top-down decks (no slideshow timers) reused in-place (`dataset.pid` / `dataset.burstId` / `dataset.sig`, `loading="eager"`) to prevent 10k-project flickering.
- Quick Preview sits **below `.topbar`**, upgrades to `4096px` `/roi` with global loader, matches Developer trackpad pinch/pan controls, and clears `img.src` only after exit transition.
- Hover actions use `:has(:focus-visible)` (never `:focus-within`), compact inside `132px` tiles via `lib-thumb` container query, and never restore focus onto `.lib-hover-acts` on close.
- `#stripScopeBar` stays 1 flat `var(--bg-bar-solid)` row in bottom/left/right strip modes; About dialog shows Version + GitHub `Contribute` link only; `POST /api/reveal` resolves paths server-side only.
