/**
 * Pure loader/paint completion guards shared by app.js and automated Node tests.
 * Invariant: never clear foreground loading state or finish the action timer until
 * the matching final /api/media/ preview (or target-level tile/ROI) finishes decoding
 * and painting on the compositor (decode() + two requestAnimationFrame ticks).
 */

export function isFinalMediaUrl(url) {
  return Boolean(typeof url === "string" && url.includes("/api/media/"));
}

export function expectedPreviewKind(cropMode) {
  return cropMode ? "preview_uncropped" : "preview";
}

export function classifyRenderDoneEvent(
  data,
  {
    activePhotoId = null,
    activePhotoRev = null,
    activeRenderJobId = null,
    cropMode = false,
  } = {}
) {
  const kind = data?.kind || "";
  const isMatchingPhoto = Boolean(data?.photo_id && data.photo_id === activePhotoId);
  const isPreviewKind = kind === "preview" || kind === "preview_uncropped";
  const isExpectedPreviewKind = kind === expectedPreviewKind(cropMode);
  const isStaleRev =
    Number.isFinite(data?.photo_rev) &&
    Number.isFinite(activePhotoRev) &&
    data.photo_rev < activePhotoRev;
  const hasJobId = Boolean(data?.job_id);
  const exactJobMatch = Boolean(activeRenderJobId && hasJobId && data.job_id === activeRenderJobId);

  // While POST /state is in flight (activeRenderJobId === null), only an interactive
  // render_done for the active photo, expected preview kind, and non-stale rev may match.
  // Never let switching_preview, original_preview, wrong cropMode, or stale revs clear state.
  const isActiveJob = activeRenderJobId
    ? exactJobMatch
    : Boolean(isMatchingPhoto && !isStaleRev && isExpectedPreviewKind && data?.lane === "interactive");

  const shouldDeferClearForPaint = Boolean(isMatchingPhoto && isExpectedPreviewKind && !isStaleRev && isActiveJob);
  const shouldClearRenderJob = Boolean(!isStaleRev && isActiveJob && (exactJobMatch || isExpectedPreviewKind));
  const shouldClearPhotoLoad = Boolean(isMatchingPhoto && isExpectedPreviewKind && !isStaleRev);

  return {
    isMatchingPhoto,
    isPreviewKind,
    isExpectedPreviewKind,
    isStaleRev,
    exactJobMatch,
    isActiveJob,
    shouldDeferClearForPaint,
    shouldClearRenderJob,
    shouldClearPhotoLoad,
  };
}

export function shouldEndPaintOnSwap({
  didSwap = false,
  reason = "",
  isFinalPreview = false,
  activeRenderJobId = null,
} = {}) {
  if (didSwap && isFinalPreview) return true;
  if (reason === "error") return true;
  if (reason === "pending" && activeRenderJobId) return true;
  return false;
}

export function waitForImgPaint(imgEl, { isStillCurrent = () => true, raf = null } = {}) {
  const scheduleRaf = typeof raf === "function"
    ? raf
    : (typeof requestAnimationFrame === "function" ? (cb) => requestAnimationFrame(cb) : (cb) => setTimeout(cb, 16));

  return new Promise((resolve) => {
    const afterDecode = () => {
      if (!isStillCurrent()) {
        resolve(false);
        return;
      }
      // Two rAF ticks after live DOM imgEl decode guarantees compositor paint commit.
      scheduleRaf(() => {
        if (!isStillCurrent()) {
          resolve(false);
          return;
        }
        scheduleRaf(() => resolve(Boolean(isStillCurrent())));
      });
    };

    if (imgEl && imgEl.isConnected && typeof imgEl.decode === "function") {
      imgEl.decode().then(afterDecode, afterDecode);
    } else {
      afterDecode();
    }
  });
}
