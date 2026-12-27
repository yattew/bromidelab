#!/usr/bin/env node
// BromideLab long-running soak / stability harness (Electron + CDP).
// Usage: SOAK_HOURS=3 node tools/soak/soak.mjs   (or SOAK_MINUTES=6 for a smoke run)
// Output: <repo>/.soak/<stamp>/{samples,ops,events}.jsonl, status.json, cache/ (temp BROMIDELAB_CACHE_DIR)
import { spawn, execSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const REPO = path.resolve(path.dirname(new URL(import.meta.url).pathname), "../..");
const ELECTRON_BIN = path.join(REPO, "electron/node_modules/.bin/electron");
const SOURCE_DIR = process.env.SOAK_SOURCE || "/Users/yattew/Desktop/steak lunch day";
const MINUTES = process.env.SOAK_MINUTES ? Number(process.env.SOAK_MINUTES) : Number(process.env.SOAK_HOURS ?? 3) * 60;
const SAMPLE_MS = Number(process.env.SOAK_SAMPLE_SEC ?? 30) * 1000;
const PORT = Number(process.env.SOAK_PORT ?? 18801);
const CDP_PORT = Number(process.env.SOAK_CDP_PORT ?? 19301);
const STAMP = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
const OUT = process.env.SOAK_OUT || path.join(REPO, ".soak", STAMP);
const CACHE = path.join(OUT, "cache");
const EXPORTS = path.join(OUT, "exports");
fs.mkdirSync(CACHE, { recursive: true });
fs.mkdirSync(EXPORTS, { recursive: true });

const F_SAMPLES = path.join(OUT, "samples.jsonl");
const F_OPS = path.join(OUT, "ops.jsonl");
const F_EVENTS = path.join(OUT, "events.jsonl");
const F_STATUS = path.join(OUT, "status.json");

const T0 = Date.now();
const DEADLINE = T0 + MINUTES * 60_000;
const nowMs = () => Date.now() - T0;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- seeded RNG (reproducible op sequence) ----
let seed = Number(process.env.SOAK_SEED ?? 1337) >>> 0;
const rnd = () => {
  seed = (seed + 0x6d2b79f5) >>> 0;
  let t = seed;
  t = Math.imul(t ^ (t >>> 15), t | 1);
  t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const pick = (arr) => arr[Math.floor(rnd() * arr.length)];
const shuffle = (arr) => { const a = [...arr]; for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };

// ---- logging ----
const append = (file, obj) => fs.appendFileSync(file, JSON.stringify(obj) + "\n");
const evCounts = new Map();
function ev(type, data = {}) {
  const sig = `${type}|${String(data.text ?? data.url ?? data.msg ?? data.name ?? "").slice(0, 100)}`;
  const n = (evCounts.get(sig) ?? 0) + 1;
  evCounts.set(sig, n);
  if (n > 40) return; // cap repeated noise
  append(F_EVENTS, { t: nowMs(), type, n, ...data });
}
const counters = { ops: 0, opFails: 0, consoleErr: 0, exceptions: 0, http4xx5xx: 0, netFail: 0, backendLogErr: 0, cycles: 0 };
let lastOp = "-";
let phase = "boot";
let idleMode = false;
function writeStatus(extra = {}) {
  fs.writeFileSync(F_STATUS, JSON.stringify({
    started: new Date(T0).toISOString(), elapsedMin: +(nowMs() / 60000).toFixed(1), totalMin: MINUTES,
    phase, lastOp, counters, out: OUT, ...extra,
  }, null, 1));
}

// ---- CDP ----
class CDP {
  constructor(wsUrl) { this.ws = new WebSocket(wsUrl); this.id = 1; this.pending = new Map(); this.handlers = []; this.closed = false; }
  async connect() {
    await new Promise((res, rej) => { this.ws.addEventListener("open", res, { once: true }); this.ws.addEventListener("error", rej, { once: true }); });
    this.ws.addEventListener("close", () => { this.closed = true; ev("cdp_closed", { msg: "CDP websocket closed (renderer crash or app exit)" }); });
    this.ws.addEventListener("message", (e) => {
      const m = JSON.parse(String(e.data));
      if (m.id && this.pending.has(m.id)) {
        const { res, rej, timer } = this.pending.get(m.id);
        clearTimeout(timer); this.pending.delete(m.id);
        if (m.error) rej(new Error(`${m.error.message || JSON.stringify(m.error)}`)); else res(m.result);
      } else if (m.method) for (const h of this.handlers) h(m);
    });
  }
  send(method, params = {}, timeoutMs = 30000) {
    if (this.closed) return Promise.reject(new Error("CDP closed"));
    const id = this.id++;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((res, rej) => {
      const timer = setTimeout(() => { this.pending.delete(id); rej(new Error(`CDP timeout ${timeoutMs}ms: ${method}`)); }, timeoutMs);
      this.pending.set(id, { res, rej, timer });
    });
  }
  async eval(expr, timeoutMs = 30000) {
    const r = await this.send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true }, timeoutMs);
    if (r.exceptionDetails) throw new Error(`eval: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`.slice(0, 400));
    return r.result?.value;
  }
  on(h) { this.handlers.push(h); }
}

let cdp = null;
let proc = null;
const tileStats = { n: 0, n204: 0, renderMs: [], statuses: {} };

async function waitTarget(timeoutMs = 60000) {
  const t = Date.now();
  while (Date.now() - t < timeoutMs) {
    try {
      const r = await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`);
      const list = await r.json();
      const p = list.find((x) => x.type === "page" && x.url.startsWith(`http://127.0.0.1:${PORT}`));
      if (p) return p.webSocketDebuggerUrl;
    } catch {}
    await sleep(300);
  }
  throw new Error("no CDP page target");
}

const PAGE_SCRIPT = `(() => { if (window.__soak) return; const s = window.__soak = { maxLag: 0, lagN: 0, ltN: 0, ltMax: 0, ltTotal: 0 };
  let last = performance.now();
  setInterval(() => { const n = performance.now(); const lag = n - last - 100; last = n; if (lag > s.maxLag) s.maxLag = lag; if (lag > 100) s.lagN++; }, 100);
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) { s.ltN++; s.ltTotal += e.duration; if (e.duration > s.ltMax) s.ltMax = e.duration; } }).observe({ entryTypes: ['longtask'] }); } catch {}
  s.drain = () => { const o = { maxLag: +s.maxLag.toFixed(1), lagN: s.lagN, ltN: s.ltN, ltMax: +s.ltMax.toFixed(1), ltTotal: +s.ltTotal.toFixed(1) }; s.maxLag = 0; s.lagN = 0; s.ltN = 0; s.ltMax = 0; s.ltTotal = 0; return o; };
  s.state = () => ({ nodes: document.getElementsByTagName('*').length, imgs: document.images.length, roiTiles: document.querySelectorAll('img.roi-tile').length,
    stale: document.querySelectorAll('img.roi-tile.is-stale-sig').length, cards: document.querySelectorAll('.filmstrip [data-photo-id]').length,
    canvases: document.querySelectorAll('canvas').length, dialogsOpen: document.querySelectorAll('dialog[open]').length,
    zoom: document.getElementById('zoomReadout')?.textContent, busy: document.getElementById('activityStatus')?.dataset.busy,
    bgBusy: document.getElementById('activityStatus')?.dataset.bgBusy, timing: document.getElementById('renderTiming')?.textContent?.trim(),
    heapUsed: performance.memory ? performance.memory.usedJSHeapSize : null });
  s.waitIdle = (timeoutMs, quietMs, minMs) => new Promise((res) => {
    const t0 = performance.now(); let lastBusy = t0; let why = '';
    const busyNow = () => {
      const a = document.getElementById('activityStatus');
      if (a && a.dataset.busy === 'true') { why = 'fgBusy'; return true; }
      if (document.querySelector('img.roi-tile.is-stale-sig')) { why = 'staleTiles'; return true; }
      const se = document.getElementById('stageEditImg'); if (se && se.getAttribute('src') && !se.complete) { why = 'stageImg'; return true; }
      for (const t of document.querySelectorAll('img.roi-tile')) if (!t.complete) { why = 'tileImg'; return true; }
      return false;
    };
    const tick = () => { const now = performance.now(); if (busyNow()) lastBusy = now;
      if (now - t0 > timeoutMs) return res({ ms: Math.round(now - t0), timedOut: true, why });
      if (now - t0 >= minMs && now - lastBusy >= quietMs) return res({ ms: Math.max(0, Math.round(lastBusy - t0)), timedOut: false, why });
      setTimeout(tick, 20); };
    tick(); });
})()`;

async function attachCdp() {
  const ws = await waitTarget();
  cdp = new CDP(ws);
  await cdp.connect();
  cdp.on((m) => {
    if (m.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(m.params.type)) {
      const text = m.params.args.map((a) => a.value ?? a.description ?? "").join(" ").slice(0, 300);
      if (m.params.type === "error") { counters.consoleErr++; ev("console_error", { text }); } else ev("console_warn", { text });
    } else if (m.method === "Runtime.exceptionThrown") {
      counters.exceptions++;
      ev("exception", { text: (m.params.exceptionDetails?.exception?.description || m.params.exceptionDetails?.text || "").slice(0, 400) });
    } else if (m.method === "Log.entryAdded" && ["error"].includes(m.params.entry.level)) {
      ev("browser_log", { text: `${m.params.entry.source}: ${m.params.entry.text} ${m.params.entry.url || ""}`.slice(0, 300) });
    } else if (m.method === "Network.responseReceived") {
      const r = m.params.response; const u = r.url.replace(/^http:\/\/[^/]+/, "");
      if (u.includes("/tile")) {
        tileStats.n++; tileStats.statuses[r.status] = (tileStats.statuses[r.status] || 0) + 1;
        if (r.status === 204) tileStats.n204++;
        const ms = Number(r.headers?.["x-tile-render-ms"]); if (Number.isFinite(ms) && ms > 0) { tileStats.renderMs.push(ms); if (tileStats.renderMs.length > 4000) tileStats.renderMs.shift(); }
      }
      if (r.status >= 400) { counters.http4xx5xx++; ev("http_error", { status: r.status, url: u.slice(0, 160) }); }
    } else if (m.method === "Network.loadingFailed" && !m.params.canceled && m.params.errorText !== "net::ERR_ABORTED") {
      counters.netFail++; ev("net_fail", { text: m.params.errorText, type: m.params.type });
    } else if (m.method === "Inspector.targetCrashed") {
      ev("renderer_crash", { msg: "Inspector.targetCrashed" });
    }
  });
  for (const d of ["Runtime.enable", "Network.enable", "Page.enable", "Log.enable", "Performance.enable", "HeapProfiler.enable"]) await cdp.send(d);
  try { await cdp.send("Emulation.setFocusEmulationEnabled", { enabled: true }); } catch {}
  await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: PAGE_SCRIPT });
  await cdp.eval(PAGE_SCRIPT);
}

// ---- process sampling ----
function psTable() {
  const out = execSync("ps -axo pid=,ppid=,rss=,pcpu=,command=", { encoding: "utf8", maxBuffer: 32 * 1024 * 1024 });
  const rows = [];
  for (const line of out.split("\n")) {
    const m = line.match(/^\s*(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(.*)$/);
    if (m) rows.push({ pid: +m[1], ppid: +m[2], rssKb: +m[3], cpu: +m[4], cmd: m[5] });
  }
  return rows;
}
function classify(r, rootPid) {
  const c = r.cmd;
  if (r.pid === rootPid) return "electron_main";
  if (/--type=renderer/.test(c)) return "renderer";
  if (/--type=gpu-process/.test(c)) return "gpu";
  if (/--type=/.test(c)) return "electron_util";
  if (/live/.test(c) && /worker/.test(c)) return "live_worker";
  if (/export/.test(c) && /worker/.test(c)) return "export_worker";
  if (/(^|\/)uv(\s|$)/.test(c) || /\buv run\b/.test(c)) return "uv";
  if (/bromidelab/.test(c)) return "backend";
  return "other";
}
function descendants(rows, rootPid) {
  const kids = new Map();
  for (const r of rows) { if (!kids.has(r.ppid)) kids.set(r.ppid, []); kids.get(r.ppid).push(r); }
  const out = []; const q = [rootPid]; const seen = new Set();
  while (q.length) { const p = q.shift(); if (seen.has(p)) continue; seen.add(p); const self = rows.find((x) => x.pid === p); if (self) out.push(self); for (const k of kids.get(p) || []) q.push(k.pid); }
  return out;
}
const sh = (cmd, timeout = 8000) => { try { return execSync(cmd, { encoding: "utf8", timeout, stdio: ["ignore", "pipe", "ignore"] }); } catch { return ""; } };
let sampleNo = 0;
const logTail = { off: 0, inode: 0 };

function tailBackendLog() {
  const p = path.join(CACHE, "bromidelab.log");
  let st; try { st = fs.statSync(p); } catch { return { lines: 0 }; }
  let lines = [];
  const readFrom = (file, off) => { try { const fd = fs.openSync(file, "r"); const sz = fs.fstatSync(fd).size; const len = Math.max(0, sz - off); const buf = Buffer.alloc(len); fs.readSync(fd, buf, 0, len, off); fs.closeSync(fd); return buf.toString("utf8").split("\n"); } catch { return []; } };
  if (st.size < logTail.off) { // rotated
    lines = lines.concat(readFrom(p + ".1", logTail.off)); logTail.off = 0;
  }
  lines = lines.concat(readFrom(p, logTail.off)); logTail.off = st.size;
  let n = 0;
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i]; if (!l) continue; n++;
    if (/\[(ERROR|WARNING|CRITICAL)\]/.test(l) || /Traceback/.test(l)) {
      counters.backendLogErr++;
      let text = l; if (/Traceback/.test(l)) text += "\n" + lines.slice(i + 1, i + 14).join("\n");
      ev("backend_log", { text: text.slice(0, 900), level: (l.match(/\[(\w+)\]/) || [])[1] || "TB" });
    }
  }
  return { lines: n };
}

async function sample() {
  sampleNo++;
  const s = { t: nowMs(), no: sampleNo, idle: idleMode, phase, lastOp };
  try {
    const rows = psTable();
    const tree = descendants(rows, proc.pid);
    const roles = {};
    const deep = sampleNo % 3 === 1;
    for (const r of tree) {
      const role = classify(r, proc.pid);
      const o = roles[role] || (roles[role] = { n: 0, rssMb: 0, cpu: 0, pids: [] });
      o.n++; o.rssMb += r.rssKb / 1024; o.cpu += r.cpu; o.pids.push(r.pid);
    }
    for (const [role, o] of Object.entries(roles)) {
      o.rssMb = +o.rssMb.toFixed(1); o.cpu = +o.cpu.toFixed(1);
      if (deep && ["backend", "live_worker", "export_worker", "renderer", "electron_main", "gpu"].includes(role)) {
        let fds = 0, thr = 0;
        for (const pid of o.pids) {
          fds += Math.max(0, sh(`lsof -p ${pid} 2>/dev/null | wc -l`).trim() - 1 || 0);
          thr += Math.max(0, sh(`ps -M -p ${pid} 2>/dev/null | wc -l`).trim() - 1 || 0);
        }
        o.fds = fds; o.threads = thr;
      }
    }
    s.roles = roles;
    s.totalRssMb = +Object.values(roles).reduce((a, o) => a + o.rssMb, 0).toFixed(1);
    s.totalCpu = +Object.values(roles).reduce((a, o) => a + o.cpu, 0).toFixed(1);
  } catch (e) { s.psErr = String(e.message).slice(0, 100); }
  try { s.cacheMb = +(Number(sh(`du -sk "${CACHE}"`).split(/\s+/)[0]) / 1024).toFixed(1); } catch {}
  try { s.exportsMb = +(Number(sh(`du -sk "${EXPORTS}"`).split(/\s+/)[0]) / 1024).toFixed(1); } catch {}
  try { const sw = sh("sysctl -n vm.swapusage"); const m = sw.match(/used = ([\d.]+)M/); s.swapUsedMb = m ? +m[1] : null; } catch {}
  s.load1 = +os.loadavg()[0].toFixed(2); s.freeMemMb = Math.round(os.freemem() / 1048576);
  const t = Date.now();
  try {
    const h = await (await fetch(`http://127.0.0.1:${PORT}/api/health`, { signal: AbortSignal.timeout(8000) })).json();
    s.healthMs = Date.now() - t;
    s.health = { cacheMb: +(h.cache_bytes / 1048576).toFixed(1), entries: h.cache_entries, pinnedFds: h.pinned_fds, workers: h.workers };
  } catch (e) { s.healthMs = Date.now() - t; s.healthErr = String(e.message).slice(0, 80); ev("health_fail", { msg: s.healthErr }); }
  if (cdp && !cdp.closed) {
    try {
      if (idleMode) { try { await cdp.send("HeapProfiler.collectGarbage", {}, 15000); s.gc = true; } catch {} }
      const pm = await cdp.send("Performance.getMetrics", {}, 8000);
      const m = Object.fromEntries(pm.metrics.map((x) => [x.name, x.value]));
      s.cdp = { heapUsedMb: +(m.JSHeapUsedSize / 1048576).toFixed(1), heapTotalMb: +(m.JSHeapTotalSize / 1048576).toFixed(1), nodes: m.Nodes, listeners: m.JSEventListeners, docs: m.Documents, frames: m.Frames, layoutCount: m.LayoutCount, recalcStyle: m.RecalcStyleCount };
      s.page = await cdp.eval("window.__soak.state()", 8000);
      s.lag = await cdp.eval("window.__soak.drain()", 8000);
    } catch (e) { s.cdpErr = String(e.message).slice(0, 100); ev("sample_cdp_fail", { msg: s.cdpErr }); }
  }
  const rm = tileStats.renderMs.splice(0).sort((a, b) => a - b);
  s.tiles = { n: tileStats.n, n204: tileStats.n204, statuses: { ...tileStats.statuses }, renderP50: rm.length ? rm[Math.floor(rm.length * 0.5)] : null, renderP95: rm.length ? rm[Math.floor(rm.length * 0.95)] : null };
  tileStats.n = 0; tileStats.n204 = 0; tileStats.statuses = {};
  s.log = tailBackendLog();
  append(F_SAMPLES, s);
  writeStatus({ lastSample: { totalRssMb: s.totalRssMb, totalCpu: s.totalCpu, heapMb: s.cdp?.heapUsedMb, nodes: s.cdp?.nodes } });
}
let sampling = false;
const sampler = setInterval(async () => { if (sampling) return; sampling = true; try { await sample(); } catch (e) { ev("sampler_error", { msg: String(e.message).slice(0, 200) }); } sampling = false; }, SAMPLE_MS);

// ---- UI helpers ----
const q = JSON.stringify;
async function clickSel(sel, optional = false) {
  const ok = await cdp.eval(`(() => { const e = document.querySelector(${q(sel)}); if (!e) return false; e.click(); return true; })()`);
  if (!ok && !optional) throw new Error(`missing element ${sel}`);
  return ok;
}
async function settle(timeout = 25000, quiet = 350, minMs = 120) {
  const r = await cdp.eval(`window.__soak.waitIdle(${timeout}, ${quiet}, ${minMs})`, timeout + 10000);
  if (r.timedOut) ev("settle_timeout", { name: lastOp, why: r.why, text: `${lastOp}:${r.why}` });
  return r;
}
const photoIds = () => cdp.eval(`[...document.querySelectorAll('.filmstrip [data-photo-id]')].map(e => e.dataset.photoId)`);
const activeId = () => cdp.eval(`document.querySelector('.filmstrip .strip-card.active')?.dataset.photoId || null`);
async function selectPhoto(id) { await cdp.eval(`(() => { const e = document.querySelector('.filmstrip [data-photo-id=${q(id)}]'); if (!e) throw new Error('no card'); e.scrollIntoView({block:'nearest'}); e.click(); })()`); }
async function stockIds() { return cdp.eval(`[...document.querySelectorAll('#stockGrid [data-stock-id]')].filter(e => e.offsetParent !== null).map(e => e.dataset.stockId)`); }
async function clickStock(id) { await cdp.eval(`(() => { const e = document.querySelector('#stockGrid [data-stock-id=${q(id)}]'); if (!e) throw new Error('no stock'); e.click(); })()`); }
async function key(k, mods = 0) {
  const base = { key: k, code: k.length === 1 ? `Key${k.toUpperCase()}` : k, windowsVirtualKeyCode: ({ ArrowRight: 39, ArrowLeft: 37, Escape: 27, z: 90 })[k] || 0, modifiers: mods };
  await cdp.send("Input.dispatchKeyEvent", { type: "keyDown", ...base }); await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", ...base });
}
async function stageRect() { return cdp.eval(`(() => { const r = document.getElementById('stage').getBoundingClientRect(); return { x: r.left, y: r.top, w: r.width, h: r.height }; })()`); }
async function drag(x0, y0, x1, y1, steps = 14, delay = 12) {
  await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x0, y: y0 });
  await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", x: x0, y: y0, button: "left", clickCount: 1, buttons: 1 });
  for (let i = 1; i <= steps; i++) { await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x0 + ((x1 - x0) * i) / steps, y: y0 + ((y1 - y0) * i) / steps, button: "left", buttons: 1 }); await sleep(delay); }
  await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", x: x1, y: y1, button: "left", clickCount: 1 });
}
async function zoomIn(n) { for (let i = 0; i < n; i++) { await clickSel("#zoomInBtn"); await sleep(70); } }
async function normalize() {
  await cdp.eval(`(() => {
    const co = document.getElementById('cropOverlay'); if (co && !co.hidden && co.offsetParent !== null) document.getElementById('cropCancelBtn')?.click();
    for (const d of document.querySelectorAll('dialog[open]')) { try { d.close(); } catch {} }
    if (document.getElementById('zoomReadout')?.textContent !== 'Fit') document.getElementById('zoomFitBtn')?.click();
    document.getElementById('viewSingleBtn')?.click();
  })()`);
  await sleep(150);
}

// ---- op runner ----
async function timed(name, fn, meta = {}) {
  lastOp = name; counters.ops++;
  const badgeBefore = await cdp.eval(`document.getElementById('renderTiming')?.textContent?.trim()`, 3000).catch(() => null);
  const t = Date.now(); let ok = true, err = null, extra = {};
  try { extra = (await fn()) || {}; } catch (e) { ok = false; err = String(e.message).slice(0, 300); counters.opFails++; ev("op_fail", { name, text: `${name}: ${err}` }); }
  const rec = { t: nowMs(), name, ms: Date.now() - t, ok, err, ...meta, ...extra };
  try {
    rec.badge = await cdp.eval(`document.getElementById('renderTiming')?.textContent?.trim()`, 3000);
    const m = /^(\d+(?:\.\d+)?)\s*ms$/.exec(rec.badge || "");
    if (m && rec.badge !== badgeBefore) rec.appMs = Number(m[1]); // app's own click->stable stopwatch (changed during this op)
  } catch {}
  append(F_OPS, rec);
  return rec;
}
const settleExtra = (r) => ({ settleMs: r.ms, timedOut: r.timedOut, why: r.timedOut ? r.why : undefined });

// ---- light ops ----
const OPS = {
  async switch_nextprev() { await normalize(); for (const b of ["#nextPhotoBtn", "#nextPhotoBtn", "#nextPhotoBtn", "#prevPhotoBtn", "#prevPhotoBtn"]) { await timed("photo_switch", async () => { await clickSel(b); return settleExtra(await settle()); }, { via: b }); } },
  async switch_random() { await normalize(); const ids = await photoIds(); for (let i = 0; i < 3; i++) await timed("photo_switch", async () => { await selectPhoto(pick(ids)); return settleExtra(await settle(30000)); }, { via: "card" }); },
  async switch_burst() { await normalize(); const ids = await photoIds(); await timed("photo_switch_burst", async () => { for (let i = 0; i < 8; i++) { await selectPhoto(pick(ids)); await sleep(70); } return settleExtra(await settle(40000)); }); },
  async keyboard_nav() { await normalize(); await timed("key_nav", async () => { for (const k of ["ArrowRight", "ArrowRight", "ArrowLeft"]) { await key(k); await sleep(200); } return settleExtra(await settle()); }); },
  async stock_sweep() { await normalize(); const st = shuffle(await stockIds()).slice(0, 4); for (const id of st) await timed("stock_fit", async () => { await clickStock(id); return settleExtra(await settle()); }, { stock: id }); },
  async stock_zoomed() {
    await normalize(); await timed("zoom_in_381", async () => { await zoomIn(6); return settleExtra(await settle(30000)); });
    const st = shuffle(await stockIds()).slice(0, 4); for (const id of st) await timed("stock_zoomed", async () => { await clickStock(id); return settleExtra(await settle(30000)); }, { stock: id });
    await timed("nr_zoomed", async () => { await clickSel(`[data-nr="${pick(["92,42", "100,82", "auto"])}"]`); return settleExtra(await settle(30000)); });
    await timed("pan_zoomed", async () => { const r = await stageRect(); await drag(r.x + r.w * 0.6, r.y + r.h * 0.6, r.x + r.w * 0.3, r.y + r.h * 0.35); return settleExtra(await settle(30000)); });
    await timed("zoom_fit", async () => { await clickSel("#zoomFitBtn"); return settleExtra(await settle()); });
  },
  async stock_burst() { await normalize(); if (rnd() < 0.5) await zoomIn(5); const st = await stockIds(); await timed("stock_burst", async () => { for (let i = 0; i < 6; i++) { await clickStock(pick(st)); await sleep(60); } return settleExtra(await settle(40000)); }); await normalize(); },
  async sliders() {
    await normalize();
    const keys = await cdp.eval(`[...document.querySelectorAll('#slidersLight input.film-slider, #slidersColor input.film-slider, #slidersPresence input.film-slider, #slidersOptics input.film-slider')].map(e => e.id)`);
    for (const id of shuffle(keys).slice(0, 3)) {
      await timed("slider_drag", async () => {
        await cdp.eval(`(async () => { const i = document.getElementById(${q(id)}); i.dispatchEvent(new Event('pointerdown', {bubbles:true})); const lo = +i.min, hi = +i.max; const tgt = lo + (hi - lo) * (0.3 + Math.random() * 0.4);
          const st = +i.value; for (let k = 1; k <= 20; k++) { i.value = String(st + (tgt - st) * k / 20); i.dispatchEvent(new Event('input', {bubbles:true})); await new Promise(r => setTimeout(r, 16)); } i.dispatchEvent(new Event('change', {bubbles:true})); })()`, 20000);
        return settleExtra(await settle());
      }, { slider: id });
      await timed("slider_reset", async () => { await cdp.eval(`document.querySelector('label[for=${q(id)}]')?.dispatchEvent(new MouseEvent('dblclick', {bubbles:true}))`); return settleExtra(await settle()); }, { slider: id });
    }
  },
  async nr_presets() { await normalize(); for (const v of ["0,0", "auto", "92,42", "100,82", "0,0"]) await timed("nr_preset", async () => { await clickSel(`[data-nr="${v}"]`); return settleExtra(await settle()); }, { preset: v }); },
  async undo_redo() { await normalize(); for (const b of ["#undoBtn", "#undoBtn", "#redoBtn", "#redoBtn"]) await timed("undo_redo", async () => { await clickSel(b); return settleExtra(await settle()); }, { via: b }); },
  async view_modes() {
    await normalize();
    await timed("view_split", async () => { await clickSel("#viewSplitBtn"); await sleep(400); const r = await stageRect(); await drag(r.x + r.w * 0.5, r.y + r.h * 0.5, r.x + r.w * 0.3, r.y + r.h * 0.5, 8); return settleExtra(await settle()); });
    await timed("view_side", async () => { await clickSel("#viewSideBtn"); await sleep(400); return settleExtra(await settle()); });
    await timed("before_hold", async () => { const b = await cdp.eval(`(() => { const r = document.getElementById('beforeHoldBtn').getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`);
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: b.x, y: b.y }); await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", x: b.x, y: b.y, button: "left", clickCount: 1, buttons: 1 }); await sleep(500);
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", x: b.x, y: b.y, button: "left", clickCount: 1 }); return settleExtra(await settle()); });
    await normalize();
  },
  async crop_cycle() {
    await normalize();
    await timed("crop_enter", async () => { await clickSel("#cropToolBtn"); await sleep(500); return settleExtra(await settle(30000)); });
    await timed("crop_apply", async () => {
      await cdp.eval(`(() => { const bs = [...document.querySelectorAll('#cropAspectRow button')]; if (bs.length) bs[Math.floor(Math.random() * bs.length)].click(); })()`); await sleep(300);
      await clickSel("#cropApplyBtn"); return settleExtra(await settle(30000)); });
    await timed("crop_reset", async () => { await clickSel("#cropToolBtn"); await sleep(500); await clickSel("#cropResetBtn", true); await sleep(200); await clickSel("#cropApplyBtn"); return settleExtra(await settle(30000)); });
    await normalize();
  },
  async geometry() {
    await normalize();
    for (const b of ["#rotRightBtn", "#rotLeftBtn", "#flipHBtn", "#flipHBtn"]) await timed("geometry", async () => { await clickSel(b); return settleExtra(await settle(30000)); }, { via: b });
  },
  async modern_toggle() { await normalize(); for (const b of ["#modeFilmBaseBtn", "#modeFilmSimBtn"]) await timed("film_mode", async () => { await clickSel(b); return settleExtra(await settle()); }, { via: b }); },
  async scroll_filmstrip() {
    await normalize();
    await timed("scroll_filmstrip", async () => {
      const frac = +(0.02 + rnd() * 0.96).toFixed(3);
      const info = await cdp.eval(`(() => {
        const el = document.getElementById('filmstrip');
        if (!el) return null;
        const pos = document.documentElement.dataset.stripPos || 'bottom';
        const vert = pos === 'left' || pos === 'right';
        const max = Math.max(0, vert ? (el.scrollHeight - el.clientHeight) : (el.scrollWidth - el.clientWidth));
        if (vert) el.scrollTop = Math.round(max * ${frac});
        else el.scrollLeft = Math.round(max * ${frac});
        return { max, pos, scroll: Math.round(max * ${frac}) };
      })()`);
      if (!info || info.max <= 0) return { skipped: true, scrollFrac: frac };
      await sleep(900);
      const cards = await cdp.eval(`document.querySelectorAll('.filmstrip [data-photo-id]').length`);
      const ids = await photoIds();
      if (ids.length) {
        const mid = ids[Math.floor(ids.length / 2)];
        await selectPhoto(mid);
      }
      return { scrollFrac: frac, renderedCards: cards, ...settleExtra(await settle(30000)) };
    });
  },
  async mark_toggle() { await normalize(); for (let i = 0; i < 2; i++) await timed("mark_export", async () => { await clickSel("#markExportBtn"); await sleep(200); return settleExtra(await settle()); }); },
  async copy_paste() { await normalize(); const ids = await photoIds(); await timed("copy_edits", async () => { await clickSel("#copyEditsBtn"); }); await timed("photo_switch", async () => { await selectPhoto(pick(ids)); return settleExtra(await settle(30000)); }, { via: "card" });
    await timed("paste_edits", async () => { await clickSel("#pasteEditsBtn", true); return settleExtra(await settle()); }); },
  async zoom_pan() {
    await normalize();
    await timed("pinch_zoom", async () => { const r = await stageRect(); for (let i = 0; i < 8; i++) { await cdp.send("Input.dispatchMouseEvent", { type: "mouseWheel", x: r.x + r.w / 2, y: r.y + r.h / 2, deltaX: 0, deltaY: -40, modifiers: 2 }); await sleep(40); } return settleExtra(await settle(30000)); });
    for (let i = 0; i < 3; i++) await timed("pan", async () => { const r = await stageRect(); const dx = (rnd() - 0.5) * r.w * 0.5, dy = (rnd() - 0.5) * r.h * 0.5; await drag(r.x + r.w / 2, r.y + r.h / 2, r.x + r.w / 2 + dx, r.y + r.h / 2 + dy); return settleExtra(await settle(30000)); });
    await timed("zoom_100", async () => { await clickSel("#zoom100Btn"); return settleExtra(await settle(30000)); });
    await timed("zoom_out", async () => { for (let i = 0; i < 3; i++) { await clickSel("#zoomOutBtn"); await sleep(70); } return settleExtra(await settle()); });
    await timed("zoom_fit", async () => { await clickSel("#zoomFitBtn"); return settleExtra(await settle()); });
  },
  async settings_cycle() {
    await normalize();
    const init = await cdp.eval(`({ theme: document.documentElement.dataset.theme, strip: document.documentElement.dataset.stripPos, rail: document.documentElement.dataset.railPos,
      mode: document.querySelector('#setEditorModeGroup .active')?.dataset.modeOpt, q: document.querySelector('#setPreviewQualityGroup .active')?.dataset.qualityOpt })`);
    await timed("settings_open", async () => { await clickSel("#openSettingsBtn"); await sleep(400); });
    await timed("settings_tabs", async () => { const tabs = await cdp.eval(`[...document.querySelectorAll('#settingsNav [data-settings-tab]')].map(e => e.dataset.settingsTab)`); for (const t of tabs) { await cdp.eval(`document.querySelector('#settingsNav [data-settings-tab=${q(t)}]').click()`); await sleep(150); } return { tabs: tabs.length }; });
    await timed("settings_theme", async () => { await cdp.eval(`document.querySelector('#settingsNav [data-settings-tab="themes"]')?.click()`); const ths = await cdp.eval(`[...document.querySelectorAll('[data-theme-id]')].map(e => e.dataset.themeId)`); for (const t of shuffle(ths).slice(0, 3)) { await cdp.eval(`document.querySelector('[data-theme-id=${q(t)}]').click()`); await sleep(350); }
      if (init.theme) await cdp.eval(`document.querySelector('[data-theme-id=${q(init.theme)}]')?.click()`); await sleep(300); return { themes: ths.length }; });
    await timed("settings_layout", async () => { await cdp.eval(`document.querySelector('#settingsNav [data-settings-tab="layout"]')?.click()`); for (const [g, a, vals] of [["setStripPosGroup", "stripOpt", ["left", "right", "hidden"]], ["setRailPosGroup", "railOpt", ["left"]]]) for (const v of vals) { await cdp.eval(`document.querySelector('#${g} [data-${a === "stripOpt" ? "strip" : "rail"}-opt=${q(v)}]')?.click()`); await sleep(400); }
      await cdp.eval(`document.querySelector('#setStripPosGroup [data-strip-opt=${q(init.strip || "bottom")}]')?.click(); document.querySelector('#setRailPosGroup [data-rail-opt=${q(init.rail || "right")}]')?.click()`); await sleep(400); });
    await timed("settings_editor_mode", async () => { await cdp.eval(`document.querySelector('#setEditorModeGroup [data-mode-opt="simple"]')?.click()`); await sleep(500); await cdp.eval(`document.querySelector('#setEditorModeGroup [data-mode-opt=${q(init.mode || "complete")}]')?.click()`); await sleep(500); });
    await timed("settings_quality", async () => { for (const v of ["low", "high", init.q || "medium"]) { await cdp.eval(`document.querySelector('#setPreviewQualityGroup [data-quality-opt=${q(v)}]')?.click()`); await sleep(500); } return settleExtra(await settle(30000)); });
    await timed("settings_close", async () => { await clickSel("#settingsDoneBtn"); await sleep(300); return settleExtra(await settle(30000)); });
  },
  async resize_panels() {
    await normalize();
    await timed("resize_rail", async () => { const b = await cdp.eval(`(() => { const r = document.getElementById('railResizer').getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`); await drag(b.x, b.y, b.x - 70, b.y, 10); await sleep(200); await drag(b.x - 70, b.y, b.x, b.y, 10); return settleExtra(await settle()); });
    await timed("resize_strip", async () => { const b = await cdp.eval(`(() => { const r = document.getElementById('stripResizer').getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`); await drag(b.x, b.y, b.x, b.y - 50, 10); await sleep(200); await drag(b.x, b.y - 50, b.x, b.y, 10); return settleExtra(await settle()); });
  },
  async idle_short() { const s = 45 + Math.floor(rnd() * 45); await timed("idle_short", async () => { idleMode = true; phase = "idle"; await sleep(s * 1000); idleMode = false; phase = "run"; return { idleSec: s }; }); },
};
const LIGHT = [["switch_nextprev", 3], ["switch_random", 3], ["switch_burst", 2], ["keyboard_nav", 1], ["stock_sweep", 3], ["stock_zoomed", 4], ["stock_burst", 2], ["sliders", 3], ["nr_presets", 2], ["undo_redo", 2],
  ["view_modes", 2], ["crop_cycle", 2], ["geometry", 1], ["modern_toggle", 1], ["mark_toggle", 1], ["copy_paste", 1], ["zoom_pan", 3], ["scroll_filmstrip", 3], ["settings_cycle", 1], ["resize_panels", 1], ["idle_short", 2]];
const lightBag = LIGHT.flatMap(([n, w]) => Array(w).fill(n));

// ---- heavy ops ----
async function longIdle(label, sec) {
  await timed(`long_idle_${label}`, async () => { await normalize(); await sleep(500); ev("marker", { name: `idle_start:${label}` }); idleMode = true; phase = "long_idle"; await sleep(sec * 1000); idleMode = false; phase = "run"; ev("marker", { name: `idle_end:${label}` }); return { idleSec: sec }; });
}
async function heavyExport(runNo) {
  await normalize();
  const dir = path.join(EXPORTS, `run${runNo}`); fs.mkdirSync(dir, { recursive: true });
  await timed("export_prepare", async () => {
    const ids = shuffle(await photoIds()).slice(0, 3);
    for (const id of ids) { await selectPhoto(id); await settle(30000); const marked = await cdp.eval(`document.querySelector('.filmstrip [data-photo-id=${q(id)}]')?.classList.contains('marked')`); if (!marked) { await clickSel("#markExportBtn"); await sleep(200); } }
    return { marked: ids.length };
  });
  await timed("export_run", async () => {
    await clickSel("#openExportBtn"); await sleep(500);
    await cdp.eval(`(() => { const set = (id, v) => { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event('input', {bubbles:true})); e.dispatchEvent(new Event('change', {bubbles:true})); };
      set('expScope', 'marked'); set('expFormat', 'jpeg'); set('expQuality', '90'); set('expMaxEdge', '2048'); set('expOutDir', ${q(dir)}); })()`);
    const t = Date.now(); await clickSel("#runExportBtn");
    let files = 0, done = false;
    while (Date.now() - t < 8 * 60_000) { await sleep(1500); files = fs.readdirSync(dir).filter((f) => !f.startsWith(".")).length; const dis = await cdp.eval(`document.getElementById('runExportBtn').disabled`); if (files >= 3 && !dis) { done = true; break; } }
    const sizes = fs.readdirSync(dir).map((f) => fs.statSync(path.join(dir, f)).size);
    if (!done) ev("export_incomplete", { text: `export run${runNo}: files=${files}` });
    await clickSel("#expClearMarksBtn", true); await sleep(300);
    await cdp.eval(`for (const d of document.querySelectorAll('dialog[open]')) d.close()`);
    return { files, done, totalMb: +(sizes.reduce((a, b) => a + b, 0) / 1048576).toFixed(1), exportMs: Date.now() - t };
  });
  await normalize();
}
async function heavySyncReset() {
  await normalize();
  await timed("sync_all", async () => { await clickSel("#syncAllBtn"); await sleep(500); return settleExtra(await settle(5 * 60_000, 1500, 500)); });
  await timed("reset_all", async () => {
    await clickSel("#resetAllBtn"); await sleep(500);
    const ok = await cdp.eval(`(() => { const b = document.querySelector('#resetConfirmDialog button[value="confirm"]'); if (!b) return false; b.click(); return true; })()`);
    if (!ok) throw new Error("reset confirm dialog button not found");
    return settleExtra(await settle(5 * 60_000, 1500, 500));
  });
  await normalize();
}
async function heavyReload() {
  await timed("page_reload", async () => {
    const t = Date.now(); await cdp.send("Page.reload", {}, 20000); await sleep(1500);
    for (let i = 0; i < 360; i++) { try { const st = await cdp.eval(`window.__soak && window.__soak.state()`, 5000); if (st && st.cards > 0) { const ok = await cdp.eval(`(() => { const i = document.getElementById('stageEditImg'); return !!(i && i.complete && i.naturalWidth > 0); })()`, 5000); if (ok) return { reloadMs: Date.now() - t, cards: st.cards }; } } catch {} await sleep(500); }
    throw new Error("page did not come back after reload");
  });
  await sleep(1000);
}
async function heavyReopenProject() {
  await normalize();
  await timed("project_reopen", async () => {
    const t = Date.now(); await clickSel("#openProjectBtn"); await sleep(800);
    const targetName = path.basename(SOURCE_DIR).toLowerCase();
    const ok = await cdp.eval(`(() => { const name = ${q(targetName)}; const it = [...document.querySelectorAll('#projList .proj-item')].find(e => e.textContent.toLowerCase().includes(name)); if (!it) return false; (it.querySelector('.proj-item-main') || it).click(); return true; })()`);
    if (!ok) { await cdp.eval(`for (const d of document.querySelectorAll('dialog[open]')) d.close()`); throw new Error("project item not found in dialog"); }
    await sleep(500); await clickSel("#projOpenSelectedBtn");
    for (let i = 0; i < 360; i++) { await sleep(500); const st = await cdp.eval(`window.__soak.state()`); if (st.cards > 0 && st.dialogsOpen === 0) { const r = await settle(60000, 500, 300); return { reopenMs: Date.now() - t, cards: st.cards, ...settleExtra(r) }; } }
    throw new Error("project did not reopen");
  });
  await normalize();
}
async function chaosKillWorker(label) {
  await normalize();
  const rows = psTable(); const live = descendants(rows, proc.pid).find((r) => classify(r, proc.pid) === "live_worker");
  if (!live) { ev("harness_warn", { text: `chaos(${label}): live worker pid not found` }); return; }
  ev("marker", { name: `chaos_kill_live:${label}`, pid: live.pid });
  await timed("chaos_kill_live_worker", async () => {
    const t = Date.now(); process.kill(live.pid, "SIGKILL");
    let recovered = false;
    for (let i = 0; i < 90; i++) { await sleep(1000); try { const h = await (await fetch(`http://127.0.0.1:${PORT}/api/health`, { signal: AbortSignal.timeout(4000) })).json(); if (h.workers?.live?.alive && h.workers?.live?.ready && h.workers.live.worker_epoch) { const now = descendants(psTable(), proc.pid).find((r) => classify(r, proc.pid) === "live_worker"); if (now && now.pid !== live.pid) { recovered = true; break; } } } catch {} }
    if (!recovered) throw new Error("live worker did not respawn within 90s");
    const rec = Date.now() - t;
    const st = shuffle(await stockIds())[0]; const t2 = Date.now(); await clickStock(st); const r = await settle(60000);
    return { respawnMs: rec, postKillEditMs: Date.now() - t2, ...settleExtra(r) };
  });
}

// ---- schedule ----
const D = MINUTES;
const heavy = [
  { name: "export", next: Math.min(10, D * 0.2), every: Math.min(35, D * 0.5), run: heavyExport, n: 0 },
  { name: "sync_reset", next: Math.min(20, D * 0.35), every: Math.min(50, D * 0.6), run: heavySyncReset },
  { name: "reload", next: Math.min(30, D * 0.5), every: Math.min(30, D * 0.7), run: heavyReload },
  { name: "reopen", next: Math.min(40, D * 0.62), every: Math.min(45, D * 0.8), run: heavyReopenProject },
  { name: "chaos_a", next: D * 0.28, every: Infinity, run: () => chaosKillWorker("a") },
  { name: "chaos_b", next: D * 0.66, every: Infinity, run: () => chaosKillWorker("b") },
  { name: "long_idle", next: Math.min(55, D * 0.45), every: Math.min(55, D * 0.45), run: () => longIdle("mid", Math.min(8 * 60, Math.max(60, D * 60 * 0.04))), n: 0 },
];

async function main() {
  console.log(`[soak] out=${OUT} source=${SOURCE_DIR} minutes=${MINUTES} sample=${SAMPLE_MS / 1000}s backend=${process.env.BROMIDELAB_RENDER_BACKEND || "wgpu"}`);
  proc = spawn(ELECTRON_BIN, [".", "--port", String(PORT), "--cdp-port", String(CDP_PORT), "--source", SOURCE_DIR,
    "--disable-renderer-backgrounding", "--disable-background-timer-throttling", "--disable-backgrounding-occluded-windows"], {
    cwd: path.join(REPO, "electron"), detached: true, env: { ...process.env, BROMIDELAB_CACHE_DIR: CACHE, BROMIDELAB_RENDER_BACKEND: process.env.BROMIDELAB_RENDER_BACKEND || "wgpu" }, stdio: ["ignore", "ignore", "pipe"],
  });
  let stderr = ""; proc.stderr.on("data", (d) => { stderr += d.toString(); if (stderr.length > 20000) stderr = stderr.slice(-20000); fs.writeFileSync(path.join(OUT, "electron.stderr.txt"), stderr); });
  proc.on("exit", (c, s) => { ev("electron_exit", { text: `electron exited code=${c} signal=${s}`, code: c, signal: s }); if (!shuttingDown) { fatal = `electron exited unexpectedly (${c}/${s})`; } });
  try { spawn("caffeinate", ["-dimsu", "-w", String(proc.pid)], { stdio: "ignore", detached: true }).unref(); } catch {}
  await attachCdp();
  phase = "warmup";
  for (let i = 0; i < 360; i++) { const st = await cdp.eval(`window.__soak.state()`); if (st.cards > 0) break; await sleep(500); }
  const ids = await photoIds(); ev("marker", { name: "project_loaded", cards: ids.length });
  if (!ids.length) throw new Error("project did not load");
  await selectPhoto(ids[Math.floor(ids.length / 2)]); await settle(60000);
  await sample();
  phase = "baseline_idle";
  await longIdle("baseline", Math.min(180, Math.max(30, D * 60 * 0.03)));
  phase = "run";
  while (Date.now() < DEADLINE && !fatal) {
    const el = nowMs() / 60000;
    const due = heavy.find((h) => el >= h.next);
    try {
      if (due) { due.next = Number.isFinite(due.every) ? el + due.every : Infinity; due.n = (due.n ?? 0) + 1; ev("marker", { name: `heavy:${due.name}#${due.n}` }); lastOp = `heavy:${due.name}`; await (due.name === "export" ? due.run(due.n) : due.run()); }
      else { counters.cycles++; const picks = [...new Set(Array.from({ length: 4 }, () => pick(lightBag)))]; for (const p of picks) { if (Date.now() >= DEADLINE || fatal) break; lastOp = p; await OPS[p](); } }
    } catch (e) { counters.opFails++; ev("cycle_error", { text: String(e.message).slice(0, 300), name: lastOp }); await sleep(1500); try { await normalize(); } catch {} }
    if (cdp.closed) { fatal = "CDP closed (renderer crash?)"; }
  }
  phase = "final";
  if (!fatal) { try { await longIdle("final", Math.min(300, Math.max(30, D * 60 * 0.05))); } catch {} }
}

let fatal = null; let shuttingDown = false;
async function shutdown() {
  shuttingDown = true; clearInterval(sampler);
  try { await sample(); } catch {}
  try { const f = fs.readdirSync(EXPORTS, { recursive: true }); ev("marker", { name: "export_files_total", n: f.length }); } catch {}
  try { process.kill(-proc.pid, "SIGTERM"); } catch {}
  await sleep(2500);
  try { for (const r of psTable()) if (r.cmd.includes(CACHE) || r.cmd.includes(`:${PORT}`) || r.cmd.includes(`--port ${PORT}`)) { try { process.kill(r.pid, "SIGKILL"); } catch {} } } catch {}
  phase = fatal ? "aborted" : "done"; writeStatus({ fatal, finished: new Date().toISOString() });
}
process.on("SIGINT", async () => { fatal = fatal || "SIGINT"; await shutdown(); process.exit(1); });
process.on("SIGTERM", async () => { fatal = fatal || "SIGTERM"; await shutdown(); process.exit(1); });
main().catch((e) => { fatal = fatal || `harness error: ${e.stack || e.message}`; ev("harness_fatal", { text: String(e.stack || e.message).slice(0, 800) }); }).finally(async () => { await shutdown(); console.log(`[soak] finished: ${phase} out=${OUT}`); process.exit(fatal ? 1 : 0); });
