/**
 * BromideLab Control & Media API client.
 * Zero Date.now() cache-busting on immutable versioned media URLs.
 */

class ApiError extends Error {
  constructor(message, { status = 0, payload = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.payload = payload;
  }

  get isFenceTimeout() {
    return this.status === 409 && this.payload?.code === "edit_fence_timeout";
  }

  get isConflict() {
    return this.status === 409 && this.payload?.code !== "edit_fence_timeout";
  }

  get isUnauthorized() {
    return this.status === 401 || this.status === 403;
  }

  get isCancelled() {
    return this.status === 204;
  }
}

async function requestJson(path, { method = "GET", body = undefined, signal = undefined } = {}) {
  const headers = { Accept: "application/json" };
  let payloadBody;
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payloadBody = JSON.stringify(body);
  }

  const resp = await fetch(path, {
    method,
    headers,
    body: payloadBody,
    signal,
    cache: method === "GET" ? "no-cache" : "no-store",
  });

  if (resp.status === 204) return null;

  let data = null;
  const ct = resp.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    try {
      data = await resp.json();
    } catch {
      data = null;
    }
  } else {
    const text = await resp.text().catch(() => "");
    data = text ? { detail: text } : null;
  }

  if (!resp.ok) {
    const msg =
      (data && (data.detail || data.error || data.message)) ||
      `HTTP ${resp.status} for ${method} ${path}`;
    throw new ApiError(typeof msg === "string" ? msg : JSON.stringify(msg), {
      status: resp.status,
      payload: data,
    });
  }
  return data;
}

/* ---- Versioned Media URL Builders (zero Date.now()!) ---- */

export function mediaUrl(cacheKey) {
  return `/api/media/${encodeURIComponent(cacheKey)}`;
}

export function fastPreviewUrl(photoId) {
  return `/api/photos/${encodeURIComponent(photoId)}/fast-preview`;
}

function photoMediaUrl(photoId, kind, { rev = null, uncropped = false, match = false, prefetch = false } = {}) {
  const base = `/api/photos/${encodeURIComponent(photoId)}/media/${encodeURIComponent(kind)}`;
  const params = new URLSearchParams();
  if (Number.isFinite(rev) && rev >= 0) params.set("rev", String(rev));
  if (uncropped) params.set("uncropped", "1");
  if (match) params.set("match", "1");
  if (prefetch) params.set("prefetch", "1");
  const qs = params.toString();
  return qs ? `${base}?${qs}` : base;
}

export function resolvePhotoUrl(photo, kind, { uncropped = false, match = false, prefetch = false } = {}) {
  if (!photo) return "";
  const urls = photo.urls || {};
  if (kind === "edited" && uncropped) {
    if (urls.edited_uncropped) return urls.edited_uncropped;
    return photoMediaUrl(photo.photo_id, "edited", { rev: photo.photo_rev, uncropped: true, prefetch });
  }
  if (kind === "original") {
    if (uncropped) {
      if (urls.original_uncropped) return urls.original_uncropped;
      return photoMediaUrl(photo.photo_id, "original", {
        rev: Number.isFinite(photo.photo_rev) ? photo.photo_rev : null,
        uncropped: true,
        match: false,
        prefetch,
      });
    }
    if (match) {
      if (urls.original) return urls.original;
      return photoMediaUrl(photo.photo_id, "original", {
        rev: Number.isFinite(photo.photo_rev) ? photo.photo_rev : null,
        match: true,
        prefetch,
      });
    }
  }
  if (urls[kind]) {
    // Immutable cache-key URL returned by Orchestrator: never add cache-busters.
    return urls[kind];
  }
  return photoMediaUrl(photo.photo_id, kind, {
    rev: kind === "original" ? null : photo.photo_rev,
    uncropped,
    match,
    prefetch,
  });
}

export function projectThumbUrl(folderPath, name) {
  const q = new URLSearchParams({ path: folderPath, name });
  return `/api/projects/thumb?${q.toString()}`;
}

export function eventsUrl(sessionToken = "", bootId = "") {
  const q = new URLSearchParams();
  if (sessionToken) q.set("session_token", sessionToken);
  if (bootId) q.set("boot_id", bootId);
  const qs = q.toString();
  return qs ? `/api/events?${qs}` : "/api/events";
}

/* ---- Control Endpoints ---- */

export const getHealth = (signal) => requestJson("/api/health", { signal });
export const getConfig = (signal) => requestJson("/api/config", { signal });
export const getRuntime = (signal) => requestJson("/api/runtime", { signal });

export const claimSession = (payload = {}) =>
  requestJson("/api/session/claim", { method: "POST", body: payload });

export const saveSettings = (settings) =>
  requestJson("/api/settings", { method: "POST", body: settings });
export const resetSettings = () =>
  requestJson("/api/settings/reset", { method: "POST" });

export const reloadThemes = () =>
  requestJson("/api/themes/reload", { method: "POST" });

export const getProjects = (signal = undefined) => requestJson("/api/projects", { signal });
export const previewProject = (folderPath, limit = 12, signal = undefined) => {
  const q = new URLSearchParams({ path: folderPath, limit: String(limit) });
  return requestJson(`/api/projects/preview?${q.toString()}`, { signal });
};
export const openProject = (folderPath, sessionToken = "", { initialLimit = null } = {}) => {
  const body = { folder_path: folderPath };
  if (sessionToken) body.session_token = sessionToken;
  if (Number.isFinite(initialLimit) && initialLimit > 0) body.initial_limit = Math.round(initialLimit);
  return requestJson("/api/projects/open", { method: "POST", body });
};
export const removeProject = (folderPath, sessionToken = "") =>
  requestJson("/api/projects/remove", {
    method: "POST",
    body: sessionToken
      ? { folder_path: folderPath, session_token: sessionToken }
      : { folder_path: folderPath },
  });
export const pickFolder = (openNow = false, sessionToken = "") =>
  requestJson(`/api/folder/pick?open_now=${openNow ? 1 : 0}`, {
    method: "POST",
    body: sessionToken ? { session_token: sessionToken } : undefined,
  });
export const revealItem = (payload) =>
  requestJson("/api/reveal", {
    method: "POST",
    body: typeof payload === "string" ? { kind: payload } : payload,
  });

export const getPhotos = (signal) => requestJson("/api/photos", { signal });
export async function getPhotosPage(offset = 0, limit = 500, signal = undefined) {
  const q = new URLSearchParams({ offset: String(offset), limit: String(limit) });
  const resp = await fetch(`/api/photos?${q.toString()}`, {
    method: "GET",
    headers: { Accept: "application/json" },
    signal,
    cache: "no-cache",
  });
  if (!resp.ok) {
    throw new ApiError(`Request failed (${resp.status})`, { status: resp.status });
  }
  const photos = await resp.json();
  const totalHeader = Number.parseInt(resp.headers.get("X-Total-Count") || "", 10);
  const total = Number.isFinite(totalHeader) && totalHeader >= 0 ? totalHeader : (Array.isArray(photos) ? photos.length : 0);
  return { photos: Array.isArray(photos) ? photos : [], total };
}
export const fetchPhotoInfo = (photoId, signal) =>
  requestJson(`/api/photos/${encodeURIComponent(photoId)}/info`, { method: "POST", signal });

export const savePhotoState = (
  photoId,
  { edits, session_token, client_seq, gesture_id = null, commit_gesture = true, defer_preview = false },
  signal = undefined
) =>
  requestJson(`/api/photos/${encodeURIComponent(photoId)}/state`, {
    method: "POST",
    body: { edits, session_token, client_seq, gesture_id, commit_gesture, defer_preview },
    signal,
  });

export const undoPhoto = (photoId, { session_token, client_seq, scope = "develop" }) =>
  requestJson(`/api/photos/${encodeURIComponent(photoId)}/undo`, {
    method: "POST",
    body: { session_token, client_seq, scope },
  });

export const redoPhoto = (photoId, { session_token, client_seq, scope = "develop" }) =>
  requestJson(`/api/photos/${encodeURIComponent(photoId)}/redo`, {
    method: "POST",
    body: { session_token, client_seq, scope },
  });

export const reanalyzePhoto = (photoId, sessionToken = "") =>
  requestJson(`/api/photos/${encodeURIComponent(photoId)}/reanalyze`, {
    method: "POST",
    body: sessionToken ? { session_token: sessionToken } : undefined,
  });

export const resetPhoto = (photoId, sessionToken = "") =>
  requestJson(`/api/photos/${encodeURIComponent(photoId)}/reset`, {
    method: "POST",
    body: sessionToken ? { session_token: sessionToken } : undefined,
  });

export const setExportMark = (photoId, markedForExport, sessionToken = "") =>
  requestJson(`/api/photos/${encodeURIComponent(photoId)}/export-mark`, {
    method: "POST",
    body: sessionToken
      ? { marked_for_export: Boolean(markedForExport), session_token: sessionToken }
      : { marked_for_export: Boolean(markedForExport) },
  });

export const batchExportMark = (markedForExport, targetIds = [], sessionToken = "") =>
  requestJson("/api/batch/export-mark", {
    method: "POST",
    body: sessionToken
      ? { marked_for_export: Boolean(markedForExport), target_ids: targetIds, session_token: sessionToken }
      : { marked_for_export: Boolean(markedForExport), target_ids: targetIds },
  });

export const batchApply = ({ edits, target_ids, session_token, client_seq }) =>
  requestJson("/api/batch/apply", {
    method: "POST",
    body: { edits, target_ids, session_token, client_seq },
  });

export const batchCull = (cullStatus, targetIds = [], sessionToken = "") =>
  requestJson("/api/batch/cull", {
    method: "POST",
    body: { cull_status: cullStatus, target_ids: targetIds, session_token: sessionToken },
  });

export const resetAll = (sessionToken = "") =>
  requestJson("/api/reset-all", {
    method: "POST",
    body: sessionToken ? { session_token: sessionToken } : undefined,
  });
export const warmThumbWindow = (photoIds, { maxJobs = 240, signal = undefined } = {}) =>
  requestJson("/api/projects/warm-window", {
    method: "POST",
    body: { photo_ids: photoIds, max_jobs: maxJobs },
    signal,
  });
export const warmPhoto = (photoId) =>
  requestJson(`/api/photos/${encodeURIComponent(photoId)}/warm`, { method: "POST" });

export const startExport = (payload) =>
  requestJson("/api/exports", { method: "POST", body: payload });
export const getExportStatus = (exportId) =>
  requestJson(`/api/exports/${encodeURIComponent(exportId)}`);
export const cancelExport = (exportId) =>
  requestJson(`/api/exports/${encodeURIComponent(exportId)}/cancel`, { method: "POST" });
export const getCacheInfo = () => requestJson("/api/cache/info");
export const clearUnusedCache = () => requestJson("/api/cache/clear-unused", { method: "POST" });

export async function fetchRoi(
  photoId,
  { x0, y0, x1, y1, max_edge, rev = 0, apply_crop = true },
  signal = undefined
) {
  const q = new URLSearchParams({
    x0: x0.toFixed(5),
    y0: y0.toFixed(5),
    x1: x1.toFixed(5),
    y1: y1.toFixed(5),
    max_edge: String(Math.round(max_edge)),
    rev: String(rev),
    apply_crop: apply_crop ? "1" : "0",
  });
  const resp = await fetch(`/api/photos/${encodeURIComponent(photoId)}/roi?${q.toString()}`, {
    signal,
    cache: "default",
  });
  if (resp.status === 204) return { cancelled: true };
  if (!resp.ok) {
    throw new ApiError(`ROI HTTP ${resp.status}`, { status: resp.status });
  }
  const boxHdr = resp.headers.get("X-ROI-Box") || "";
  const boxParts = boxHdr.split(",").map(Number);
  const box =
    boxParts.length === 4 && boxParts.every(Number.isFinite)
      ? { x0: boxParts[0], y0: boxParts[1], x1: boxParts[2], y1: boxParts[3] }
      : { x0, y0, x1, y1 };
  const blob = await resp.blob();
  return {
    cancelled: false,
    blob,
    box,
    cropDims: resp.headers.get("X-ROI-Crop-Dims") || "",
    nativeDims: resp.headers.get("X-ROI-Native-Dims") || "",
    renderMs: Number(resp.headers.get("X-ROI-Render-Ms") || "0") || 0,
    photoRev: Number(resp.headers.get("X-Photo-Rev") || String(rev)),
    cacheKey: resp.headers.get("X-Cache-Key") || "",
  };
}

export async function fetchTile(
  photoId,
  { level = 0, tx, ty, tile_size = 512, prefetch = false, rev = 0 },
  signal = undefined
) {
  const q = new URLSearchParams({
    level: String(Math.round(level)),
    tx: String(Math.round(tx)),
    ty: String(Math.round(ty)),
    tile_size: String(Math.round(tile_size)),
    prefetch: prefetch ? "1" : "0",
    rev: String(rev),
  });
  const resp = await fetch(`/api/photos/${encodeURIComponent(photoId)}/tile?${q.toString()}`, {
    signal,
    cache: "no-store",
  });
  if (resp.status === 204) return { cancelled: true };
  if (!resp.ok) {
    throw new ApiError(`Tile HTTP ${resp.status}`, { status: resp.status });
  }
  const boxHdr = (resp.headers.get("X-Tile-Box") || "").trim();
  const rawBoxParts = boxHdr ? boxHdr.split(",") : [];
  const boxParts = rawBoxParts.map((s) => (s.trim() === "" ? NaN : Number(s)));
  const box =
    boxParts.length === 4 &&
    boxParts.every(Number.isFinite) &&
    boxParts[2] > boxParts[0] &&
    boxParts[3] > boxParts[1]
      ? { x0: boxParts[0], y0: boxParts[1], x1: boxParts[2], y1: boxParts[3] }
      : null;
  const blob = await resp.blob();
  return {
    cancelled: false,
    blob,
    box,
    level: Number(resp.headers.get("X-Tile-Level") ?? level),
    renderMs: Number(resp.headers.get("X-Tile-Render-Ms") || "0") || 0,
    cacheHit: resp.headers.get("X-Tile-Cache-Hit") === "1",
    photoRev: Number(resp.headers.get("X-Photo-Rev") || String(rev)),
    cacheKey: resp.headers.get("X-Cache-Key") || "",
  };
}
