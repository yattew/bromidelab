/**
 * BromideLab v5 2-Tier Bounded LRU Media Cache.
 * Tier 1: Filmstrip thumbnails (objectURLs).
 * Tier 2: Low-res switching previews (zero-flash instant paint on selectPhoto).
 * Cleanly revokes evicted objectURLs (respecting pinned active keys).
 */

class LruTier {
  constructor(maxEntries) {
    this.maxEntries = maxEntries;
    /** @type {Map<string, { objectUrl: string, photoId: string | null }>} */
    this.entries = new Map();
    /** @type {Map<string, Promise<string | null>>} */
    this.inflight = new Map();
    /** @type {Map<string, string>} photoId -> most recent cache key */
    this.latestByPhoto = new Map();
    /** @type {Set<string>} currently pinned keys (never revoked on LRU eviction) */
    this.pinned = new Set();
    /** @type {number} incremented on clear() so stale in-flight fetches drop cleanly */
    this._generation = 0;
    /** @type {AbortController} aborted on clear() to cancel pre-switch fetches */
    this._abortCtrl = new AbortController();
    /** @type {Map<string, AbortController>} per-key controllers for cancel-on-scroll */
    this._keyAborts = new Map();
  }

  get(key) {
    const entry = this.entries.get(key);
    if (!entry) return null;
    // Promote to MRU.
    this.entries.delete(key);
    this.entries.set(key, entry);
    return entry.objectUrl;
  }

  getLatestForPhoto(photoId) {
    const key = this.latestByPhoto.get(photoId);
    if (!key) return null;
    return this.get(key);
  }

  pinPhoto(photoId, key = null) {
    this.pinned.clear();
    const target = key || this.latestByPhoto.get(photoId);
    if (target) this.pinned.add(target);
  }

  set(key, blob, photoId = null) {
    const existing = this.entries.get(key);
    if (existing) {
      this.entries.delete(key);
      this.entries.set(key, existing);
      if (photoId) this.latestByPhoto.set(photoId, key);
      return existing.objectUrl;
    }
    const objectUrl = URL.createObjectURL(blob);
    this.entries.set(key, { objectUrl, photoId });
    if (photoId) this.latestByPhoto.set(photoId, key);
    this._evictIfNeeded();
    return objectUrl;
  }

  _evictIfNeeded() {
    while (this.entries.size > this.maxEntries) {
      let evictedKey = null;
      for (const k of this.entries.keys()) {
        if (!this.pinned.has(k)) {
          evictedKey = k;
          break;
        }
      }
      if (!evictedKey) break;
      const entry = this.entries.get(evictedKey);
      this.entries.delete(evictedKey);
      if (entry) {
        if (entry.photoId && this.latestByPhoto.get(entry.photoId) === evictedKey) {
          this.latestByPhoto.delete(entry.photoId);
        }
        try {
          URL.revokeObjectURL(entry.objectUrl);
        } catch {
          // ignore
        }
      }
    }
  }

  pinKey(key) {
    if (key) this.pinned.add(key);
  }

  unpinKey(key) {
    if (key) this.pinned.delete(key);
  }

  replacePinned(keys) {
    this.pinned.clear();
    if (keys) {
      for (const k of keys) {
        if (k) this.pinned.add(k);
      }
    }
    this._evictIfNeeded();
  }

  abortKey(key) {
    const ctrl = this._keyAborts.get(key);
    if (ctrl) {
      this._keyAborts.delete(key);
      this.inflight.delete(key);
      try {
        ctrl.abort();
      } catch {
        // ignore
      }
    }
  }

  async ensure(key, url, { photoId = null, signal = undefined } = {}) {
    if (!key || !url) return null;
    const hit = this.get(key);
    if (hit) {
      if (photoId) this.latestByPhoto.set(photoId, key);
      return hit;
    }
    const inflight = this.inflight.get(key);
    if (inflight) return inflight;

    const gen = this._generation;
    const tierSignal = this._abortCtrl.signal;
    const keyCtrl = new AbortController();
    this._keyAborts.set(key, keyCtrl);
    const signals = [tierSignal, keyCtrl.signal];
    if (signal) signals.push(signal);
    const combinedSignal =
      typeof AbortSignal.any === "function"
        ? AbortSignal.any(signals)
        : (signal || keyCtrl.signal);

    const promise = (async () => {
      try {
        const resp = await fetch(url, { signal: combinedSignal, cache: "default" });
        if (gen !== this._generation || keyCtrl.signal.aborted) return null;
        if (resp.status === 204 || resp.status === 202 || !resp.ok) return null;
        const ctype = (resp.headers.get("content-type") || "").toLowerCase();
        if (ctype && !ctype.startsWith("image/")) return null;
        const blob = await resp.blob();
        if (gen !== this._generation || keyCtrl.signal.aborted) return null;
        if (!blob || blob.size === 0) return null;
        if (blob.type && !blob.type.toLowerCase().startsWith("image/")) return null;
        return this.set(key, blob, photoId);
      } catch (err) {
        if (err && err.name === "AbortError") return null;
        return null;
      } finally {
        if (this._keyAborts.get(key) === keyCtrl) {
          this._keyAborts.delete(key);
        }
        if (this.inflight.get(key) === promise) {
          this.inflight.delete(key);
        }
      }
    })();
    this.inflight.set(key, promise);
    return promise;
  }

  invalidatePhoto(photoId, keepUrls = null) {
    if (!photoId) return;
    this.latestByPhoto.delete(photoId);
    for (const [key, entry] of Array.from(this.entries.entries())) {
      if (entry.photoId === photoId) {
        if (keepUrls && keepUrls.has(entry.objectUrl)) {
          this.pinned.add(key);
          continue;
        }
        this.pinned.delete(key);
        this.entries.delete(key);
        try {
          URL.revokeObjectURL(entry.objectUrl);
        } catch {
          // ignore
        }
      }
    }
  }

  clear() {
    this._generation += 1;
    try {
      this._abortCtrl.abort();
    } catch {
      // ignore
    }
    this._abortCtrl = new AbortController();
    this.pinned.clear();
    this.inflight.clear();
    this._keyAborts.clear();
    this.latestByPhoto.clear();
    for (const entry of this.entries.values()) {
      try {
        URL.revokeObjectURL(entry.objectUrl);
      } catch {
        // ignore
      }
    }
    this.entries.clear();
  }
}

export class MediaCache {
  constructor({ maxThumbs = 420, maxSwitching = 72, maxTiles = 480 } = {}) {
    this.thumbs = new LruTier(maxThumbs);
    this.switching = new LruTier(maxSwitching);
    this.tiles = new LruTier(maxTiles);
  }

  _tier(name) {
    if (name === "switching") return this.switching;
    if (name === "tiles") return this.tiles;
    return this.thumbs;
  }

  set(tierName, key, blob, photoId = null) {
    return this._tier(tierName).set(key, blob, photoId);
  }

  get(tierName, key) {
    return this._tier(tierName).get(key);
  }

  getLatest(tierName, photoId) {
    return this._tier(tierName).getLatestForPhoto(photoId);
  }

  pin(tierName, photoId, key = null) {
    this._tier(tierName).pinPhoto(photoId, key);
  }

  ensure(tierName, key, url, opts = {}) {
    return this._tier(tierName).ensure(key, url, opts);
  }

  prefetch(tierName, items) {
    const tier = this._tier(tierName);
    for (const item of items) {
      if (!item || !item.key || !item.url) continue;
      if (tier.entries.has(item.key) || tier.inflight.has(item.key)) continue;
      void tier.ensure(item.key, item.url, { photoId: item.photoId || null });
    }
  }

  invalidatePhoto(photoId, keepUrls = null) {
    this.thumbs.invalidatePhoto(photoId, keepUrls);
    this.switching.invalidatePhoto(photoId, keepUrls);
    this.tiles.invalidatePhoto(photoId, keepUrls);
  }

  clearTier(tierName) {
    this._tier(tierName).clear();
  }

  clearAll() {
    this.thumbs.clear();
    this.switching.clear();
    this.tiles.clear();
  }
}
