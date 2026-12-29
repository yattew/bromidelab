import assert from "node:assert/strict";
import test from "node:test";
import {
  isFinalMediaUrl,
  expectedPreviewKind,
  classifyRenderDoneEvent,
  shouldEndPaintOnSwap,
  waitForImgPaint,
} from "../src/bromidelab/web/loader_guard.js";
import { createStore } from "../src/bromidelab/web/state.js";

test("isFinalMediaUrl only accepts immutable /api/media/ URLs", () => {
  assert.equal(isFinalMediaUrl("/api/media/preview_abc"), true);
  assert.equal(isFinalMediaUrl("http://127.0.0.1:8765/api/media/preview_abc"), true);
  assert.equal(isFinalMediaUrl("/api/photos/p1/media/edited?rev=3"), false);
  assert.equal(isFinalMediaUrl("/api/photos/p1/fast-preview"), false);
  assert.equal(isFinalMediaUrl(""), false);
  assert.equal(isFinalMediaUrl(null), false);
});

test("expectedPreviewKind matches cropMode", () => {
  assert.equal(expectedPreviewKind(false), "preview");
  assert.equal(expectedPreviewKind(true), "preview_uncropped");
});

test("classifyRenderDoneEvent rejects stale rev, wrong photo, wrong kind, and non-preview interactive events", () => {
  const base = {
    activePhotoId: "p1",
    activePhotoRev: 10,
    activeRenderJobId: null,
    cropMode: false,
  };

  // switching_preview or original_preview on interactive lane must NEVER clear active render
  for (const kind of ["switching_preview", "original_preview", "thumb"]) {
    const cls = classifyRenderDoneEvent(
      { photo_id: "p1", photo_rev: 10, kind, lane: "interactive" },
      base
    );
    assert.equal(cls.isActiveJob, false, kind);
    assert.equal(cls.shouldClearRenderJob, false, kind);
    assert.equal(cls.shouldClearPhotoLoad, false, kind);
  }

  // Wrong cropMode preview must not clear active preview
  const wrongCrop = classifyRenderDoneEvent(
    { photo_id: "p1", photo_rev: 10, kind: "preview_uncropped", lane: "interactive" },
    base
  );
  assert.equal(wrongCrop.isActiveJob, false);
  assert.equal(wrongCrop.shouldClearRenderJob, false);
  assert.equal(wrongCrop.shouldClearPhotoLoad, false);

  // Stale photo_rev must never clear active render or photo-load even if job_id matches
  const stale = classifyRenderDoneEvent(
    { photo_id: "p1", photo_rev: 9, kind: "preview", lane: "interactive", job_id: "j9" },
    { ...base, activeRenderJobId: "j9" }
  );
  assert.equal(stale.isStaleRev, true);
  assert.equal(stale.shouldClearRenderJob, false);
  assert.equal(stale.shouldClearPhotoLoad, false);
  assert.equal(stale.shouldDeferClearForPaint, false);

  // Different photo must never clear active render
  const wrongPhoto = classifyRenderDoneEvent(
    { photo_id: "p2", photo_rev: 10, kind: "preview", lane: "interactive" },
    base
  );
  assert.equal(wrongPhoto.isActiveJob, false);
  assert.equal(wrongPhoto.shouldClearRenderJob, false);
  assert.equal(wrongPhoto.shouldClearPhotoLoad, false);

  // Exact matching active job_id mismatch must be rejected
  const otherJob = classifyRenderDoneEvent(
    { photo_id: "p1", photo_rev: 10, kind: "preview", lane: "interactive", job_id: "j_old" },
    { ...base, activeRenderJobId: "j_new" }
  );
  assert.equal(otherJob.isActiveJob, false);
  assert.equal(otherJob.shouldClearRenderJob, false);

  // Valid matching preview while activeRenderJobId is null (cache hit / SSE beat POST)
  const validNoId = classifyRenderDoneEvent(
    { photo_id: "p1", photo_rev: 10, kind: "preview", lane: "interactive" },
    base
  );
  assert.equal(validNoId.isActiveJob, true);
  assert.equal(validNoId.shouldDeferClearForPaint, true);
  assert.equal(validNoId.shouldClearRenderJob, true);
  assert.equal(validNoId.shouldClearPhotoLoad, true);
});

test("shouldEndPaintOnSwap never ends paint on non-final swap or pending without activeRenderJobId", () => {
  assert.equal(shouldEndPaintOnSwap({ didSwap: true, reason: "swapped", isFinalPreview: false, activeRenderJobId: null }), false);
  assert.equal(shouldEndPaintOnSwap({ didSwap: true, reason: "swapped", isFinalPreview: true, activeRenderJobId: null }), true);
  assert.equal(shouldEndPaintOnSwap({ didSwap: false, reason: "pending", isFinalPreview: false, activeRenderJobId: null }), false);
  assert.equal(shouldEndPaintOnSwap({ didSwap: false, reason: "pending", isFinalPreview: false, activeRenderJobId: "j1" }), true);
  assert.equal(shouldEndPaintOnSwap({ didSwap: false, reason: "superseded", isFinalPreview: true, activeRenderJobId: null }), false);
  assert.equal(shouldEndPaintOnSwap({ didSwap: false, reason: "error", isFinalPreview: false, activeRenderJobId: null }), true);
});

test("waitForImgPaint waits for decode() and two requestAnimationFrame ticks", async () => {
  let resolveDecode;
  const decodePromise = new Promise((res) => { resolveDecode = res; });
  const rafQueue = [];
  const fakeRaf = (cb) => rafQueue.push(cb);
  const img = { isConnected: true, decode: () => decodePromise };

  let settled = false;
  let result = null;
  const p = waitForImgPaint(img, { isStillCurrent: () => true, raf: fakeRaf }).then((v) => {
    settled = true;
    result = v;
  });

  await Promise.resolve();
  assert.equal(settled, false);
  assert.equal(rafQueue.length, 0);

  resolveDecode();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(settled, false);
  assert.equal(rafQueue.length, 1);

  rafQueue.shift()();
  assert.equal(settled, false);
  assert.equal(rafQueue.length, 1);

  rafQueue.shift()();
  await p;
  assert.equal(settled, true);
  assert.equal(result, true);
});

test("store stays fgBusy until both render job and final paint complete", () => {
  let lastActivity = null;
  const store = createStore({
    onActivityChange(info) { lastActivity = info; },
  });
  store.state.photos = [{ photo_id: "p1", photo_rev: 1, state: { edits: {} }, urls: {} }];
  store.state.activePhotoId = "p1";

  const seq = store.startAction("p1", ["sync-state"]);
  store.setFgBusy("sync-state", "Rendering preview…");
  assert.equal(lastActivity.fgBusy, true);

  store.state.activeRenderJobId = "j1";
  store.setFgBusy("render", "Rendering…");
  store.beginActionWork("render", seq);
  store.endActionWork("sync-state", seq);
  store.clearFgBusy("sync-state");
  assert.equal(lastActivity.fgBusy, true);

  // Render finishes, paint begins before clearing render
  store.state.activeRenderJobId = null;
  store.beginActionWork("paint", seq);
  store.endActionWork("render", seq);
  store.clearFgBusy("render");
  assert.equal(lastActivity.fgBusy, true, "must remain busy while final emulsion image is painting");
  assert.equal(lastActivity.text, "Rendering…");

  // Final decode + 2 rAF paint completes
  store.endActionWork("paint", seq);
  assert.equal(lastActivity.fgBusy, false);
  assert.match(lastActivity.text, /^\d+ ms$/);
});
