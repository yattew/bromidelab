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
