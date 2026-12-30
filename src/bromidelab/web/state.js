/**
 * BromideLab Centralized Store & Fenced Edit Pipeline.
 * Handles per-photo client_seq, gesture_id undo boundaries, flushPendingEdits(),
 * Orchestrator-backed Undo/Redo, and scoped foreground vs background activity.
 */

import * as api from "./api.js";

export const cloneObj = (obj) => JSON.parse(JSON.stringify(obj));

export const DEFAULT_CURVE = [
  [0.0, 0.0],
  [0.25, 0.25],
  [0.5, 0.5],
  [0.75, 0.75],
  [1.0, 1.0],
];

const FG_PRIORITY = [
  "export",
  "project-open",
  "reanalyze",
  "reset",
  "batch",
  "sync-state",
  "render",
  "info",
  "roi",
  "themes",
];

let gestureCounter = 0;
export function nextGestureId(prefix = "g") {
  gestureCounter += 1;
  return `${prefix}_${gestureCounter}_${Math.random().toString(36).slice(2, 7)}`;
}

export function createStore({ onActivityChange, onPhotoUpdated, onUndoChange, onConflict, onEditQueued, shouldDeferPreview = () => false } = {}) {
  const state = {
    bootId: "",
    sessionToken: "",
    sessionEpoch: 0,
    userId: "local",
    projectId: "",
    projectName: "",
    rawDir: "",
    exportDir: "out/ui",
    sources: [],
    tally: null,
    hasActiveProject: false,
    customThemesDir: ".cache/ui/themes",
    capabilities: {},
    hslBands: ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"],
    defaultEdits: {},
    stocks: [],
    scanners: [],
    themes: [],
    settings: {},
    photos: [],
    activePhotoId: null,
    clipboardEdits: null,
    sessionConflict: null,
    backpressure: { active: false, message: "" },
    activeExportId: null,
    activeRenderJobId: null,
    /** @type {Map<string, { can_undo: boolean, can_redo: boolean }>} */
    undoMeta: new Map(),
    cullHistory: { can_undo: false, can_redo: false, undo_label: null, redo_label: null },
    /** @type {Map<string, number>} */
    perPhotoSeq: new Map(),
    globalSeq: 0,
    lastAckedSeq: 0,
    /** @type {Map<string, string>} foreground blocking/spinning tasks */
    fgTasks: new Map(),
    /** @type {Map<string, string>} background non-blocking tasks (NEVER spin!) */
    bgTasks: new Map(),
    lastIdleText: "Ready",
  };

  /** @type {Set<string>} */
  const finishedRenderJobIds = new Set();

  function recordFinishedRenderJob(jobId) {
    if (!jobId) return;
    finishedRenderJobIds.add(jobId);
    if (finishedRenderJobIds.size > 128) {
      const oldest = finishedRenderJobIds.values().next().value;
      if (oldest) finishedRenderJobIds.delete(oldest);
    }
  }

  function hasFinishedRenderJob(jobId) {
    return Boolean(jobId && finishedRenderJobIds.has(jobId));
  }

  /**
   * Per-photo pending push state so flushPendingEdits() awaits the REAL in-flight HTTP save!
   * @type {Map<string, { timer: number|null, dirty: boolean, gestureId: string|null, commitPending: boolean, inFlight: Promise<any>|null }>}
   */
  const pushSlots = new Map();

  function slotFor(photoId) {
    let slot = pushSlots.get(photoId);
    if (!slot) {
      slot = { timer: null, dirty: false, gestureId: null, commitPending: true, inFlight: null };
      pushSlots.set(photoId, slot);
    }
    return slot;
  }

  let cachedPhotosRef = null;
  let cachedPhotosLen = -1;
  /** @type {Map<string, any>} */
  let cachedPhotoMap = new Map();

  function photoById(photoId) {
    if (!photoId) return null;
    if (cachedPhotosRef !== state.photos || cachedPhotosLen !== state.photos.length) {
      cachedPhotosRef = state.photos;
      cachedPhotosLen = state.photos.length;
      cachedPhotoMap = new Map();
      for (const p of state.photos) {
        if (p && p.photo_id) cachedPhotoMap.set(p.photo_id, p);
      }
    }
    return cachedPhotoMap.get(photoId) || null;
  }

  function activePhoto() {
    return photoById(state.activePhotoId);
  }

  function stockById(stockId) {
    return state.stocks.find((s) => s.stock_id === stockId) || null;
  }

  function stockDisplayName(stockId) {
    const s = stockById(stockId);
    return s ? s.display_name : "Camera Neutral";
  }

  function getMarkedPhotos() {
    return state.photos.filter(
      (p) => Boolean(p.state && p.state.marked_for_export && p.state.cull_status === "picked")
    );
  }

  function nextSeq(photoId) {
    state.globalSeq += 1;
    const prev = state.perPhotoSeq.get(photoId) || 0;
    const next = Math.max(prev + 1, state.globalSeq);
    state.perPhotoSeq.set(photoId, next);
    return next;
  }

  function getUndoMeta(photoId) {
    return state.undoMeta.get(photoId) || { can_undo: false, can_redo: false, undo_label: null, redo_label: null };
  }

  function setUndoMeta(photoId, canUndo, canRedo, undoLabel = null, redoLabel = null) {
    const prev = state.undoMeta.get(photoId);
    state.undoMeta.set(photoId, {
      can_undo: Boolean(canUndo),
      can_redo: Boolean(canRedo),
      undo_label: undoLabel !== undefined ? undoLabel : (prev?.undo_label ?? null),
      redo_label: redoLabel !== undefined ? redoLabel : (prev?.redo_label ?? null),
    });
    if (onUndoChange) onUndoChange(photoId);
  }

  function applyHistoryUpdates(historyUpdates) {
    if (!historyUpdates || typeof historyUpdates !== "object") return;
    let touchedActive = false;
    for (const [pid, meta] of Object.entries(historyUpdates)) {
      if (!meta || typeof meta !== "object") continue;
      state.undoMeta.set(pid, {
        can_undo: Boolean(meta.can_undo),
        can_redo: Boolean(meta.can_redo),
        undo_label: meta.undo_label ?? null,
        redo_label: meta.redo_label ?? null,
      });
      if (pid === state.activePhotoId) touchedActive = true;
    }
    if (touchedActive && onUndoChange) onUndoChange(state.activePhotoId);
  }

  function setCullHistory(meta) {
    state.cullHistory = {
      can_undo: Boolean(meta?.can_undo),
      can_redo: Boolean(meta?.can_redo),
      undo_label: meta?.undo_label ?? null,
      redo_label: meta?.redo_label ?? null,
    };
    if (onUndoChange) onUndoChange(state.activePhotoId);
  }

  /* ---- User-Observed Action Settle Timer (click -> final settled state) ---- */

  let actionSeq = 0;
  let actionStartMs = null;
  let actionPhotoId = null;
  const actionPending = new Set();

  function _hasBlockingFgTask() {
    for (const k of state.fgTasks.keys()) {
      if (k !== "export") return true;
    }
    return false;
  }

  function _maybeFinishAction() {
    if (actionStartMs === null) return;
    if (actionPending.size > 0) return;
    if (actionPhotoId && hasPendingEdits(actionPhotoId)) return;
    if (_hasBlockingFgTask()) return;
    const elapsed = Math.max(0, Math.round(performance.now() - actionStartMs));
    actionStartMs = null;
    actionPhotoId = null;
    state.lastIdleText = `${elapsed} ms`;
    _notifyActivity();
  }

  function startAction(photoId = null, initialPending = []) {
    actionSeq += 1;
    actionStartMs = performance.now();
    actionPhotoId = photoId || state.activePhotoId;
    actionPending.clear();
    for (const k of initialPending) {
      if (k) actionPending.add(k);
    }
    return actionSeq;
  }

  function getActionSeq() {
    return actionSeq;
  }

  function beginActionWork(key, seq = actionSeq) {
    if (!key || seq !== actionSeq || actionStartMs === null) return false;
    actionPending.add(key);
    return true;
  }

  function endActionWork(key, seq = actionSeq) {
    if (!key || seq !== actionSeq || actionStartMs === null) return false;
    actionPending.delete(key);
    _maybeFinishAction();
    return true;
  }

  function cancelAction(seq = null) {
    if (seq !== null && seq !== actionSeq) return;
    actionStartMs = null;
    actionPhotoId = null;
    actionPending.clear();
  }

  /* ---- Scoped Foreground vs Background Activity ---- */

  function _notifyActivity() {
    if (!onActivityChange) return;
    let fgLabel = null;
    for (const k of FG_PRIORITY) {
      if (state.fgTasks.has(k)) {
        fgLabel = state.fgTasks.get(k);
        break;
      }
    }
    if (!fgLabel && state.fgTasks.size > 0) {
      fgLabel = state.fgTasks.values().next().value;
    }
    if (!fgLabel && actionStartMs !== null && actionPending.size > 0) {
      const onlyPhotoLoad = actionPending.size === 1 && actionPending.has("photo-load");
      if (!onlyPhotoLoad) {
        fgLabel = actionPending.has("tiles") || actionPending.has("roi") ? "Refining…" : "Rendering…";
      }
    }
    let bgLabel = null;
    if (state.bgTasks.size > 0) {
      bgLabel = state.bgTasks.values().next().value;
    }
    onActivityChange({
      fgBusy: Boolean(fgLabel),
      bgBusy: Boolean(bgLabel),
      text: fgLabel || bgLabel || state.lastIdleText || "Ready",
    });
  }

  function setFgBusy(key, label) {
    state.fgTasks.set(key, label);
    _notifyActivity();
  }

  function clearFgBusy(key, idleText = null) {
    state.fgTasks.delete(key);
    if (idleText) state.lastIdleText = idleText;
    _maybeFinishAction();
    _notifyActivity();
  }

  function setBgBusy(key, label) {
    state.bgTasks.set(key, label);
    _notifyActivity();
  }

  function clearBgBusy(key, idleText = null) {
    state.bgTasks.delete(key);
    if (idleText) state.lastIdleText = idleText;
    _notifyActivity();
  }

  function setIdleText(text) {
    state.lastIdleText = text || "Ready";
    _notifyActivity();
  }

  function recordAckedSeq(seq) {
    if (Number.isFinite(seq) && seq > state.lastAckedSeq) {
      state.lastAckedSeq = seq;
    }
  }

  function clearStuckLoaders(idleText = "Recovered · Ready") {
    // Keep export indicator only if an export is truly active.
    for (const key of Array.from(state.fgTasks.keys())) {
      if (key !== "export" || !state.activeExportId) state.fgTasks.delete(key);
    }
    state.bgTasks.clear();
    state.activeRenderJobId = null;
    cancelAction();
    state.lastIdleText = idleText;
    _notifyActivity();
  }

  /* ---- Versioned photo_rev Guard ---- */

  function applyPhotoRevUpdate(photoId, { photoRev = null, urls = null, serverState = null, quarantined = null, error = undefined, clearMissingKeys = null } = {}) {
    const p = photoById(photoId);
    if (!p) return false;
    const currentRev = Number.isFinite(p.photo_rev) ? p.photo_rev : 0;
    const hasRev = Number.isFinite(photoRev);
    if (hasRev && photoRev < currentRev) {
      return false; // Drop stale out-of-order update.
    }
    if (hasRev) p.photo_rev = photoRev;
    if (urls && typeof urls === "object") {
      const merged = { ...(p.urls || {}), ...urls };
      if (Array.isArray(clearMissingKeys)) {
        for (const key of clearMissingKeys) {
          if (!urls[key]) delete merged[key];
        }
      }
      p.urls = merged;
    } else if (Array.isArray(clearMissingKeys) && p.urls) {
      const merged = { ...p.urls };
      for (const key of clearMissingKeys) delete merged[key];
      p.urls = merged;
    }
    if (serverState && typeof serverState === "object") {
      p.state = serverState;
    }
    if (quarantined !== null) p.quarantined = Boolean(quarantined);
    if (error !== undefined) p.error = error;
    return true;
  }

  /* ---- Debounced Edit Scheduling & Fenced Flush ---- */

  function queueEdit(photoId, { delayMs = 75, gestureId = null, commitGesture = true } = {}) {
    const p = photoById(photoId);
    if (!p) return;
    startAction(photoId, ["sync-state"]);
    if (onEditQueued) onEditQueued(photoId);
    const slot = slotFor(photoId);
    slot.dirty = true;
    if (gestureId) slot.gestureId = gestureId;
    slot.commitPending = commitGesture;

    if (slot.timer !== null) {
      clearTimeout(slot.timer);
      slot.timer = null;
    }
    slot.timer = setTimeout(() => {
      slot.timer = null;
      void _pumpSlot(photoId);
    }, Math.max(0, delayMs));
  }

  function hasPendingEdits(photoId = null) {
    if (photoId) {
      const s = pushSlots.get(photoId);
      return Boolean(s && (s.dirty || s.timer !== null || s.inFlight !== null));
    }
    for (const s of pushSlots.values()) {
      if (s.dirty || s.timer !== null || s.inFlight !== null) return true;
    }
    return false;
  }

  async function _pumpSlot(photoId) {
    const slot = slotFor(photoId);
    if (slot.inFlight) {
      return slot.inFlight;
    }

    const run = async () => {
      while (slot.dirty) {
        const p = photoById(photoId);
        if (!p) {
          slot.dirty = false;
          break;
        }
        const editsSnapshot = cloneObj(p.state.edits);
        const seq = nextSeq(photoId);
        const gId = slot.gestureId;
        const commit = slot.commitPending;
        const reqActionSeq = actionSeq;
        const deferPreview = Boolean(shouldDeferPreview(photoId));

        // Snapshot consumed before awaiting so concurrent edits keep dirty=true.
        slot.dirty = false;
        if (commit) slot.gestureId = null;

        setFgBusy("sync-state", "Rendering preview…");
        let broke = false;
        try {
          const resp = await api.savePhotoState(photoId, {
            edits: editsSnapshot,
            session_token: state.sessionToken,
            client_seq: seq,
            gesture_id: gId,
            commit_gesture: commit,
            defer_preview: deferPreview,
          });
          if (resp) {
            if (!resp.ignored_stale) {
              recordAckedSeq(Number.isFinite(resp.client_seq) ? resp.client_seq : seq);
              if (reqActionSeq === actionSeq) {
                if (resp.job_id && !hasFinishedRenderJob(resp.job_id)) {
                  state.activeRenderJobId = resp.job_id;
                  setFgBusy("render", "Rendering…");
                  beginActionWork("render", reqActionSeq);
                } else if (deferPreview && !slot.dirty) {
                  state.activeRenderJobId = null;
                  endActionWork("render", reqActionSeq);
                  clearFgBusy("render");
                }
              }
              // Preserve local newer edits if user kept dragging while request was in flight.
              applyPhotoRevUpdate(photoId, {
                photoRev: Number.isFinite(resp.photo_rev) ? resp.photo_rev : null,
                urls: resp.urls || null,
                serverState: slot.dirty ? null : (resp.state || null),
                clearMissingKeys: !slot.dirty && resp.urls ? ["edited", "edited_uncropped", "switching"] : null,
              });
              if (resp.history_updates) {
                applyHistoryUpdates(resp.history_updates);
              } else if (typeof resp.can_undo === "boolean" || typeof resp.can_redo === "boolean") {
                const cur = getUndoMeta(photoId);
                setUndoMeta(
                  photoId,
                  typeof resp.can_undo === "boolean" ? resp.can_undo : cur.can_undo,
                  typeof resp.can_redo === "boolean" ? resp.can_redo : cur.can_redo,
                  resp.undo_label !== undefined ? resp.undo_label : cur.undo_label,
                  resp.redo_label !== undefined ? resp.redo_label : cur.redo_label
                );
              } else if (commit) {
                setUndoMeta(photoId, true, false);
              }
              if (onPhotoUpdated) onPhotoUpdated(photoId, { resp, fromPush: true, hasMore: slot.dirty, actionSeq: reqActionSeq });
            }
          }
        } catch (err) {
          if (err && err.isConflict) {
            slot.dirty = false;
            slot.gestureId = null;
            state.sessionConflict = { message: err.message, reason: "conflict" };
            if (onConflict) onConflict(state.sessionConflict);
            broke = true;
            break;
          }
          console.error("Failed to save photo state:", err);
          slot.dirty = true;
          slot.gestureId = slot.gestureId || gId;
          slot.commitPending = slot.commitPending || commit;
          cancelAction(reqActionSeq);
          setIdleText("Sync error");
          broke = true;
          break;
        } finally {
          if (!slot.dirty || broke) {
            endActionWork("sync-state", reqActionSeq);
            clearFgBusy("sync-state");
          }
        }
      }
    };

    slot.inFlight = run().finally(() => {
      slot.inFlight = null;
    });
    return slot.inFlight;
  }

  /**
   * Flush all debounced timers and await the ACTUAL in-flight HTTP save(s).
   * Strictly called before Export, Project Switch, Reanalyze, Undo/Redo, Reset, and Batch Apply.
   */
  async function flushPendingEdits(photoId = null) {
    const ids = photoId ? [photoId] : Array.from(pushSlots.keys());
    const waiters = [];
    for (const id of ids) {
      const slot = pushSlots.get(id);
      if (!slot) continue;
      if (slot.timer !== null) {
        clearTimeout(slot.timer);
        slot.timer = null;
      }
      if (slot.dirty) {
        slot.commitPending = true;
        waiters.push(_pumpSlot(id));
      } else if (slot.inFlight) {
        waiters.push(slot.inFlight);
      }
    }
    if (waiters.length > 0) {
      await Promise.allSettled(waiters);
    }
    // Second pass in case a save resolved right as another timer fired.
    if (photoId ? hasPendingEdits(photoId) : hasPendingEdits()) {
      for (const id of ids) {
        const slot = pushSlots.get(id);
        if (slot && slot.dirty) {
          slot.commitPending = true;
          await _pumpSlot(id);
        } else if (slot && slot.inFlight) {
          await slot.inFlight;
        }
      }
    }
    return state.lastAckedSeq;
  }

  async function runHistoryOp(photoId, apiFn, busyLabel, flagKey, { scope = "develop" } = {}) {
    const isLib = scope === "library";
    const targetId = photoId || state.photos[0]?.photo_id;
    if (!targetId) return null;
    if (isLib) {
      setFgBusy("sync-state", busyLabel);
      try {
        const resp = await apiFn(targetId, {
          session_token: state.sessionToken,
          client_seq: 0,
          scope: "library",
        });
        if (resp?.cull_history) setCullHistory(resp.cull_history);
        if (resp && onPhotoUpdated) onPhotoUpdated(targetId, { resp, [flagKey]: true, actionSeq });
        return resp;
      } catch (err) {
        if (err && err.isConflict) {
          state.sessionConflict = { message: err.message, reason: "conflict" };
          if (onConflict) onConflict(state.sessionConflict);
        }
        throw err;
      } finally {
        clearFgBusy("sync-state");
      }
    }
    const reqActionSeq = startAction(targetId, ["sync-state"]);
    await flushPendingEdits(targetId);
    const seq = nextSeq(targetId);
    setFgBusy("sync-state", busyLabel);
    try {
      const resp = await apiFn(targetId, {
        session_token: state.sessionToken,
        client_seq: seq,
        scope: "develop",
      });
      if (resp) {
        recordAckedSeq(seq);
        const batchNoopActive = Boolean(resp.is_batch && (resp.is_cull_only || !resp.active_changed));
        if (!batchNoopActive) {
          if (reqActionSeq === actionSeq && resp.job_id && !hasFinishedRenderJob(resp.job_id)) {
            state.activeRenderJobId = resp.job_id;
            setFgBusy("render", "Rendering…");
            beginActionWork("render", reqActionSeq);
          }
          applyPhotoRevUpdate(targetId, {
            photoRev: Number.isFinite(resp.photo_rev) ? resp.photo_rev : null,
            urls: resp.urls || null,
            serverState: resp.state || null,
            clearMissingKeys: ["edited", "edited_uncropped", "switching", "thumb", "original", "original_uncropped"],
          });
        }
        if (resp.history_updates) {
          applyHistoryUpdates(resp.history_updates);
        } else {
          setUndoMeta(targetId, resp.can_undo, resp.can_redo, resp.undo_label, resp.redo_label);
        }
        if (onPhotoUpdated) onPhotoUpdated(targetId, { resp, [flagKey]: true, actionSeq: reqActionSeq });
      }
      return resp;
    } catch (err) {
      cancelAction(reqActionSeq);
      if (err && err.isConflict) {
        state.sessionConflict = { message: err.message, reason: "conflict" };
        if (onConflict) onConflict(state.sessionConflict);
      }
      throw err;
    } finally {
      endActionWork("sync-state", reqActionSeq);
      clearFgBusy("sync-state");
    }
  }

  const undo = (photoId, opts) => runHistoryOp(photoId, api.undoPhoto, "Undoing…", "fromUndo", opts);
  const redo = (photoId, opts) => runHistoryOp(photoId, api.redoPhoto, "Redoing…", "fromRedo", opts);

  function resetProjectRuntimeState() {
    for (const slot of pushSlots.values()) {
      if (slot.timer !== null) clearTimeout(slot.timer);
    }
    pushSlots.clear();
    state.undoMeta.clear();
    state.cullHistory = { can_undo: false, can_redo: false, undo_label: null, redo_label: null };
    state.perPhotoSeq.clear();
    state.globalSeq = 0;
    state.lastAckedSeq = 0;
    state.fgTasks.clear();
    state.bgTasks.clear();
    state.activeExportId = null;
    state.activeRenderJobId = null;
    finishedRenderJobIds.clear();
    cancelAction();
    state.backpressure = { active: false, message: "" };
    state.lastIdleText = "Ready";
    _notifyActivity();
  }

  return {
    state,
    photoById,
    activePhoto,
    stockById,
    stockDisplayName,
    getMarkedPhotos,
    nextSeq,
    recordAckedSeq,
    getUndoMeta,
    setUndoMeta,
    setCullHistory,
    applyHistoryUpdates,
    setFgBusy,
    clearFgBusy,
    setBgBusy,
    clearBgBusy,
    setIdleText,
    startAction,
    getActionSeq,
    beginActionWork,
    endActionWork,
    cancelAction,
    clearStuckLoaders,
    recordFinishedRenderJob,
    hasFinishedRenderJob,
    applyPhotoRevUpdate,
    queueEdit,
    hasPendingEdits,
    flushPendingEdits,
    undo,
    redo,
    resetProjectRuntimeState,
  };
}
