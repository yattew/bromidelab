/**
 * BromideLab v5 Single-Connection SSE Client.
 * Invariant: strictly 1 EventSource per window. Stops permanently on 204 or session_revoked.
 */

import { eventsUrl } from "./api.js";

const SSE_EVENTS = [
  "snapshot_resync",
  "render_progress",
  "render_done",
  "job_cancelled",
  "job_failed",
  "export_progress",
  "export_done",
  "backpressure",
  "worker_recovered",
  "photo_quarantined",
  "meta_index_progress",
  "session_revoked",
];

function safeParse(raw) {
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : { value: parsed };
  } catch {
    return { raw };
  }
}

export class EventsClient {
  constructor() {
    this._es = null;
    this._sessionToken = "";
    this._bootId = "";
    this._listeners = new Map();
    this._stopped = false;
    this._revoked = false;
    this._reconnectTimer = null;
    this._attempt = 0;
    this._maxAttempts = 8;

    this._onBeforeUnload = () => this.close();
    window.addEventListener("beforeunload", this._onBeforeUnload);
  }

  on(eventName, handler) {
    if (typeof handler !== "function") return () => {};
    let set = this._listeners.get(eventName);
    if (!set) {
      set = new Set();
      this._listeners.set(eventName, set);
    }
    set.add(handler);
    return () => set.delete(handler);
  }

  _emit(eventName, payload, eventId = "") {
    const set = this._listeners.get(eventName);
    if (!set || set.size === 0) return;
    for (const fn of set) {
      try {
        fn(payload, eventId);
      } catch (err) {
        console.error(`[SSE:${eventName}] handler error`, err);
      }
    }
  }

  connect(sessionToken = "", bootId = "") {
    this._teardownSource();
    this._clearReconnect();
    this._stopped = false;
    this._revoked = false;
    this._attempt = 0;
    this._sessionToken = sessionToken || "";
    this._bootId = bootId || "";
    this._open();
  }

  _open() {
    if (this._stopped || this._revoked) return;
    this._teardownSource();

    const url = eventsUrl(this._sessionToken, this._bootId);
    let es;
    try {
      es = new EventSource(url);
    } catch {
      this._scheduleReconnect();
      return;
    }
    this._es = es;

    es.onopen = () => {
      this._attempt = 0;
      this._emit("_open", { sessionToken: this._sessionToken });
    };

    for (const name of SSE_EVENTS) {
      es.addEventListener(name, (ev) => {
        const data = safeParse(ev.data);
        if (name === "session_revoked") {
          // Stop permanently so the browser never loops on a revoked session.
          this._revoked = true;
          this._stopped = true;
          this._clearReconnect();
          this._teardownSource();
          this._emit("session_revoked", data, ev.lastEventId || "");
          return;
        }
        this._emit(name, data, ev.lastEventId || "");
      });
    }

    es.onerror = () => {
      if (this._stopped || this._revoked) return;
      // HTTP 204 No Content causes EventSource to transition permanently to CLOSED.
      if (es.readyState === EventSource.CLOSED) {
        this._stopped = true;
        this._clearReconnect();
        this._teardownSource();
        this._emit("_closed_204", { reason: "server_closed" });
        return;
      }
      // Transient drop: let native EventSource retry; track status for UI if needed.
      this._emit("_error", { readyState: es.readyState });
      if (this._attempt === 0) {
        this._attempt = 1;
      }
    };
  }

  scheduleReconnect(sessionToken = undefined, bootId = undefined) {
    if (this._revoked) return false;
    if (sessionToken !== undefined) this._sessionToken = sessionToken || "";
    if (bootId !== undefined) this._bootId = bootId || "";
    this._stopped = false;
    if (this._attempt >= this._maxAttempts) return false;
    this._scheduleReconnect();
    return true;
  }

  _scheduleReconnect() {
    if (this._stopped || this._revoked || this._reconnectTimer !== null) return;
    if (this._attempt >= this._maxAttempts) return;
    const delay = Math.min(8000, 600 * Math.pow(1.6, this._attempt++));
    this._reconnectTimer = setTimeout(() => {
      this._reconnectTimer = null;
      this._open();
    }, delay);
  }

  _clearReconnect() {
    if (this._reconnectTimer !== null) {
      clearTimeout(this._reconnectTimer);
      this._reconnectTimer = null;
    }
  }

  _teardownSource() {
    if (this._es) {
      try {
        this._es.close();
      } catch {
        // ignore
      }
      this._es = null;
    }
  }

  close() {
    this._stopped = true;
    this._clearReconnect();
    this._teardownSource();
  }

  destroy() {
    this.close();
    window.removeEventListener("beforeunload", this._onBeforeUnload);
    this._listeners.clear();
  }
}
