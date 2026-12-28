# BromideLab Agent Invariants

## Locked / Immutable Settings (User Mandate 2026-12-28)

- **Neighbor Preview Preloading (`src/bromidelab/web/app.js` — `prefetchNeighborSwitchingPreviews`)**:
  - Keep `switching` prefetch window locked at `[-1, 1, -2, 2]`.
  - Keep full `edited` prefetch window locked at `[-1, 1, 2, -2, 3]`.
  - Keep `editedPrefetchInFlight` deduplication, `X-Cache-Key` persistence into `nb.urls.edited`, and `.blob()` cache warming.
  - Do NOT widen, narrow, or remove this preloading logic unless the user explicitly asks to change it.
