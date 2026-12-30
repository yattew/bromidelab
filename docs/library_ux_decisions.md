# Library & Developer UX Design Decisions

Durable UI, state, and architecture decisions settled during the Library & Developer workspace refinement (December 2026). Future agents must preserve these behaviors and avoid re-introducing rejected patterns.

## Naming & Navigation
- Use **Developer** (never "Develop") in all user-facing copy (`Developer`, `Open in Developer`, `Pick for Developer`, `No Photos Picked` / `Open Library`). Internal DOM/API identifiers may remain unchanged.
- App launches directly into **Library** (no startup modal popup).
- Tab / Shift+Tab Chromium focus traversal is disabled globally (`keydown` capture-phase `preventDefault()`).
- Top-bar `Open Project` and Library top-bar `Inspector` toggle are removed. Do not re-add them.

## Projects Model & Sidebar (`projects.py`, `library.js`, `library.css`)
- **1 project = 1 folder.** No link-folder / multi-source UI, no project renaming (project name strictly matches the on-disk folder name), and no Library-visible export output-dir picker (the backend silently records `export_dir` on export to track exported artifacts).
- **Ordering:** Sort projects **latest-to-oldest by `added_at`**. Selecting or re-opening a project updates `last_opened` in-place and must **never** change `added_at` or jump the project to the top. Legacy entries lacking `added_at` migrate with descending timestamps to preserve existing order.
- **Remove button (`×`):** Deregisters the project from `projects.json` without touching files on disk.
- **Sidebar layout & styling:**
  - Strictly **1 project per row**. Adapt layout reactively using CSS container queries (`container-type: inline-size; container-name: proj-card`).
  - Slim cards with **no progress bar** and **no amber background shading** or **inset left-edge bar** on the active card — active state uses the same neutral background as siblings with an amber border only.
  - Show frame count, `Added <date>`, and a single compact inline stat row: `N picked · N rejected · N exported` (always show counts, including `0`, tinted sage/crimson/teal only when `> 0`).
- **Initial selection on project open:** Clicking or opening a project must **never** pre-select a photo from `localStorage`. Start with zero selection and show the `Project` overview in the right Inspector.

## State Separation & Undo/Redo
- `cull_status` (`unflagged | picked | rejected`, Library/Developer scope) and `marked_for_export` (`bool`, Export scope) are **separate** fields in `state.json`, with one prerequisite: **an image must be `picked` to be `marked_for_export`**. Setting `marked_for_export = True` on unpicked/rejected photos is ignored, unpicking/rejecting clears `marked_for_export`, and `list_marked_photos()` / `getMarkedPhotos()` filter strictly on `cull_status === "picked"`.
- Double-clicking a photo card in Library toggles `picked` (disabled on the `Exported` tab). Double-clicking a filmstrip card in Developer toggles `marked_for_export`.
- Library (`cull_undo` / `cull_redo`) and Developer (`batch_undo` / `batch_redo` + per-photo stacks) use **separate** undo/redo buffers in `batch_history.json` v2. Native Edit-menu `Cmd+Z` / `Cmd+Shift+Z` and topbar Undo/Redo must always route by active `workspaceMode` scope (`library` vs `develop`).
- `#resetAllBtn` is disabled in Library (it writes to Developer `batch_undo`). `#resetPhotoBtn` lives in the Developer bottom photo bar (`#exifBar`) beside `#reanalyzeBtn` — never in the project-wide top bar or inside Film Emulsion Core.
- `Pick`, `Reject`, and `Clear` batch actions must keep `#libGridWrap` scroll stable and display a brief toast with undo hint. `Clear Picks` / `Clear Rejects` disable while `photosComplete === false` and confirm when clearing `>= 10` items.
- `Select All` intentionally selects **everything in the project** (including collapsed groups/bursts).

## Library Toolbar, Grouping & Bottom Bar
- Single-row `24px`-uniform toolbar (`flex-wrap: nowrap; overflow-x: auto`): status tabs (`All | Picked | Rejected | Exported` using shared `.segmented` / `.seg-btn` anchor-positioned styling), `Group`, `Sort` (Time ↑ / Time ↓ / Name — **no ISO sorter**), `Filters` (with inline `×` reset when active), `Select All`, and `Size` slider. No search bar.
- Slider label must stay static `"Size"` (no raw pixel number readout, no hover `title` tooltip covering the slider). Always keep `--slider-progress` synced to the slider value.
- Form controls share global `accent-color: var(--amber)` on checkboxes and a shared `@supports (appearance: base-select)` block in `styles.css` covering `.lib-sel`, `.dlg-field select`, `.crop-grid-select`, and `.border-stamp-select`. All 11 themes maintain `>= 4.5:1` contrast on `--crimson-text` over `--crimson-dim`/`--bg-card-solid` and `--muted` over `--bg-input-solid`.
- Export dialog (`#exportDialog`): keep `cull_status` and `marked_for_export` separate; offer read-only `Picked in Library (N)` (and `Stale Exports (N)` when `> 0`), resolve `Selected Photo Only` to single Library selection when in Library, disable `Export` at `0` targets, label `Mark All (N)`, use neutral `Include Metadata` card + solid sage `Export` CTA, and use inline close confirm (`#expCloseConfirm`).
- Library/Quick Preview hotkeys (`UX-06` and Arrow/P/X inside Quick Preview) are intentionally deferred to a future shortcuts pass.
- Day/Month group headers (`.lib-group-head`) are collapsible `<button aria-expanded>` toggles backed by `collapsedGroups`.
- Bottom bar (`#libBottomBar`): left side shows selection actions (`N selected`, `Pick`, `Reject`, `Clear`); right side shows `N picked`, `Clear Picks` (when `> 0`), `N rejected`, `Clear Rejects` (when `> 0`), and `Open in Developer`.
- On the **`Exported`** tab, hide all Pick/Reject controls (hover bar, bottom selection bar, Quick Preview header, card double-click, and multi-select mini-thumb click cycling). Keep `Preview` / `⤢` and `Clear`.

## Cards, Hover Controls & Burst Stacks
- **Card badges:** Call `card.appendChild(thumb)` **before** `applyCardCullState()` so `.lib-tl` exists and initial `PICKED` / `REJECT` / `ERR` badges render reliably (never cache `dataset.cull` before the badge container is attached).
- **Hover actions (`.lib-hover-acts`):**
  - Reveal on `:hover` and `:has(:focus-visible)` — **never** `:focus-within` — and do not restore focus back into `.lib-hover-acts` after closing Quick Preview, so the bar never stays stuck visible.
  - Size `.lib-thumb` as a CSS container (`container-name: lib-thumb`) with compact rules below `175px` and `145px` and `max-inline-size: calc(100% - 8px)` so `Pick / Reject / View` and `Pick all / Reject all` never overflow at `132px` zoom.
- **Collapsed burst stack card:**
  - Exact same **2-row footer height** as single photo cards (`grid-template-rows: 15px 14px` on `.lib-meta`, `47px` total).
  - Row 1: `Burst · N` (plus optional `Np` picked pill).
  - Row 2: start timestamp only (**no ISO**, no time range that truncates) + compact `▸ Expand` chip (do **not** apply global `.btn .btn-xs` classes — they leak min-height and bloat the grid row).
  - Expand/collapse bursts in-place as `.lib-burst-band` (no popup modal).
- **Rubber-band marquee drag:** Must suppress hover buttons (`body.is-marquee-drag`), skip cards inside collapsed `.lib-grid[hidden]`, and ignore clicks originating on interactive buttons/controls.

## Right Inspector & Decks
- **Static messy top-down decks (`.lib-insp-deck`):**
  - Use the static rotated 4-card print stack (no slideshow timers or fade animations) for **both** the `Project` overview (4 randomly sampled project frames, cached per `projectId`) and collapsed `Burst Stack` selection (up to 4 frames from the burst).
  - **Zero-flicker rule for large projects (10k+):** Never rebuild `#libProjInspDeck` or `#libInspDeck` inside `renderInspector()` when the matching `projectId` / `burstId` deck is already mounted. Update text/KPI/legend nodes in-place, guard `renderStaticDeck()` with `dataset.sig`, use `loading = "eager"` on deck images, and pass `skipSidebar: true` with throttled refreshes (`750ms`) during background EXIF/chunk loading.
- **Project overview:** Show `Reveal in Finder` in header, progress bar whose legend uses **actual counts** (`Exported N`, `Stale N`, `Picked N`, never percentages), KPI tiles, and Metadata card.
- **Collapsed Burst Stack view:** Show the messy deck, `Burst · N shots`, `Select Entire Stack (N)` only, and `Stack Info` (`Frames`, `Picked`, `Rejected`, optional `Edited`/`Exported`, `Time`, `Camera`, `Location` — no ISO). No `Preview`, `Open in Developer`, `Reveal in Finder`, or `Export` card.
- **Single photo view:** Compact side-by-side `.lib-insp-act-row` (`⤢ Preview` + `Open in Developer`; never `"Preview & Zoom"` stacked full-width bricks). Put `Reveal in Finder` in `METADATA` for all photos and in `EXPORT` for exported/stale photos (which also display `Dir: <parent_dir_name>`). **Omit the `EXPORT` card completely** for unexported photos (never render `"Not exported"`).

## Quick Preview Overlay (`#libLightbox`)
- Render as an in-workspace fixed overlay positioned **below `.topbar`** (`--lib-lb-top`), never as a top-layer `showModal()` dialog covering the global `#activityStatus` header indicator.
- On close, wait for the opacity transition (`transitionend` / `160ms` timeout, guarded by `lbGen`) **before** setting `hidden = true` and clearing `img.src` to avoid exit flicker.
- Always upgrade instant cached preview by requesting `/api/photos/{id}/roi?x0=0&y0=0&x1=1&y1=1&max_edge=4096&apply_crop=1` (`RoiSpec.max_edge` cap), showing `#libLbLoading` and `store.setFgBusy("preview", ...)` until offscreen `decode()` completes. Guard `onRenderDone` on `lbPendingJobId` so background `preview` events cannot abort the ROI fetch.
- Mouse controls must match Developer (`app.js`): `ev.ctrlKey` pinch zooms toward cursor; non-pinch two-finger trackpad scroll pans when zoomed (never zooms); drag pans; double-click toggles Fit/zoom.

## Library Pinch-to-Zoom & Scrolling
- Trap `ctrlKey` / `metaKey` `wheel` events on `#libGridWrap` (`preventDefault` + `stopPropagation`), coalesce updates through one `requestAnimationFrame` with persistent card/fractional-Y anchor tracking, and add `.is-zooming` (`pointer-events: none; transition: none;`) during active zoom.
- Avoid `content-visibility: auto` / `contain-intrinsic-size` on `.lib-card` (`GRID_PAGE = 120` already chunks the DOM); use `contain: layout style` so scrollbars and pinch anchoring do not stutter or jump.

## Developer Scope Bar, About Dialog & Reveal API
- Developer filmstrip scope bar (`#stripScopeBar`): always **1 compact horizontal row** in `bottom`, `left`, and `right` strip positions (`var(--bg-bar-solid)` flat background — no green gradient tint).
- Developer empty picked state: title `"No Photos Picked"`, CTA `"Open Library"` (switches to Library instead of opening folder picker).
- About dialog (`#aboutDialog`): Version only (no `Pipeline` or `Originals / Never modified on disk` rows), plus `Contribute` link (`https://github.com/yattew/bromidelab`) next to `Close` allowed via exact-URL `shell.openExternal` allowlist in `electron/lib/windows.js`.
- `POST /api/reveal`: accepts `{ kind: "project" | "photo" | "export" | "themes", photo_id?, export_index? }` only; backend resolves paths inside the active project / export record / custom themes dir, opens OS file manager via non-blocking `subprocess.Popen`, and returns `{ ok: true }` without leaking paths.
- Unpicked photo opened in Developer displays an `"Unpicked preview"` indicator with a 1-click `Pick` button (`#stripPickActiveBtn`) grouped on the left of `#stripScopeBar`; vertical left/right strip mode uses compact `"← Picks"`.
