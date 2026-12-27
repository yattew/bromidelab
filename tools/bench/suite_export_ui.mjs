#!/usr/bin/env node
// BromideLab Suite 2B: UI end-to-end export benchmark (Electron + CDP).
// Zero external npm dependencies: built-in Node 22+ APIs + existing Electron binary.
//
// Usage:
//   node tools/bench/suite_export_ui.mjs --run-dir <path> [--backend wgpu|cpu] [--tier core|ultra]
//     [--source-dir <path>] [--port <int>] [--cdp-port <int>] [--cli-json <path>]
//     [--stock kodak_gold_200] [--quality 96] [--max-photos <int>] [--timeout-sec 420]

import { spawn, execSync, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const LAUNCH_REPO = process.env.BROMIDELAB_REPO_ROOT
  ? path.resolve(process.env.BROMIDELAB_REPO_ROOT)
  : REPO;
const ELECTRON_BIN = path.join(LAUNCH_REPO, "electron/node_modules/.bin/electron");
const PYTHON_BIN = fs.existsSync(path.join(REPO, ".venv/bin/python"))
  ? path.join(REPO, ".venv/bin/python")
  : "python3";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const round = (n, d = 3) => (Number.isFinite(n) ? Number(n.toFixed(d)) : null);

function parseArgs(argv) {
  const opts = {
    runDir: "",
    backend: "wgpu",
    tier: "core",
    sourceDir: "",
    port: 0,
    cdpPort: 0,
    cliJson: "",
    stock: "kodak_gold_200",
    quality: 96,
    maxPhotos: 0,
    timeoutSec: 420,
  };
  for (let i = 0; i < argv.length; i++) {
    let key = argv[i];
    if (!key.startsWith("--")) continue;
    let val = null;
    const eq = key.indexOf("=");
    if (eq !== -1) {
      val = key.slice(eq + 1);
      key = key.slice(0, eq);
    } else if (i + 1 < argv.length && !argv[i + 1].startsWith("--")) {
      val = argv[++i];
    }
    switch (key) {
      case "--run-dir": opts.runDir = val || ""; break;
      case "--backend": opts.backend = (val || "wgpu").toLowerCase(); break;
      case "--tier": opts.tier = (val || "core").toLowerCase(); break;
      case "--source-dir": opts.sourceDir = val || ""; break;
      case "--port": opts.port = Number(val); break;
      case "--cdp-port": opts.cdpPort = Number(val); break;
      case "--cli-json": opts.cliJson = val || ""; break;
      case "--stock": opts.stock = val || "kodak_gold_200"; break;
      case "--quality": opts.quality = Number(val); break;
      case "--max-photos": opts.maxPhotos = Number(val); break;
      case "--timeout-sec": opts.timeoutSec = Number(val); break;
      default: break;
    }
  }
  if (!opts.runDir) {
    throw new Error("Missing required --run-dir <path>");
  }
  if (opts.backend !== "wgpu" && opts.backend !== "cpu") {
    throw new Error(`Invalid --backend: ${opts.backend} (expected wgpu or cpu)`);
  }
  if (opts.tier !== "core" && opts.tier !== "ultra") {
    throw new Error(`Invalid --tier: ${opts.tier} (expected core or ultra)`);
  }
  opts.runDir = path.resolve(opts.runDir);
  opts.sourceDir = opts.sourceDir
    ? path.resolve(opts.sourceDir)
    : path.join(REPO, ".bench/corpus", opts.tier);
  if (!opts.port) opts.port = opts.backend === "wgpu" ? 18802 : 18803;
  if (!opts.cdpPort) opts.cdpPort = opts.backend === "wgpu" ? 19302 : 19303;
  if (opts.cliJson) opts.cliJson = path.resolve(opts.cliJson);
  if (!Number.isFinite(opts.quality) || opts.quality < 50 || opts.quality > 100) {
    throw new Error(`Invalid --quality: ${opts.quality}`);
  }
  return opts;
}

class CDP {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 1;
    this.pending = new Map();
    this.handlers = [];
    this.closed = false;
  }
  async connect() {
    await new Promise((res, rej) => {
      this.ws.addEventListener("open", res, { once: true });
      this.ws.addEventListener("error", rej, { once: true });
    });
    this.ws.addEventListener("close", () => {
      this.closed = true;
    });
    this.ws.addEventListener("message", (e) => {
      const m = JSON.parse(String(e.data));
      if (m.id && this.pending.has(m.id)) {
        const { res, rej, timer } = this.pending.get(m.id);
        clearTimeout(timer);
        this.pending.delete(m.id);
        if (m.error) rej(new Error(m.error.message || JSON.stringify(m.error)));
        else res(m.result);
      } else if (m.method) {
        for (const h of this.handlers) h(m);
      }
    });
  }
  send(method, params = {}, timeoutMs = 30000) {
    if (this.closed) return Promise.reject(new Error("CDP closed"));
    const id = this.id++;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((res, rej) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rej(new Error(`CDP timeout ${timeoutMs}ms: ${method}`));
      }, timeoutMs);
      this.pending.set(id, { res, rej, timer });
    });
  }
  async eval(expr, timeoutMs = 30000) {
    const r = await this.send(
      "Runtime.evaluate",
      { expression: expr, returnByValue: true, awaitPromise: true },
      timeoutMs
    );
    if (r.exceptionDetails) {
      const msg = r.exceptionDetails.exception?.description || r.exceptionDetails.text || "eval error";
      throw new Error(`eval: ${msg}`.slice(0, 400));
    }
    return r.result?.value;
  }
  on(h) {
    this.handlers.push(h);
  }
  close() {
    try { this.ws.close(); } catch {}
  }
}

const PAGE_PROBE_SCRIPT = `(() => {
  if (window.__benchProbe) return;
  const p = (window.__benchProbe = { ltMax: 0, ltCount: 0, ltTotal: 0 });
  try {
    new PerformanceObserver((list) => {
      for (const e of list.getEntries()) {
        p.ltCount++;
        p.ltTotal += e.duration;
        if (e.duration > p.ltMax) p.ltMax = e.duration;
      }
    }).observe({ entryTypes: ["longtask"] });
  } catch {}
})()`;

function psTable() {
  try {
    const out = execSync("ps -axo pid=,ppid=,rss=,command=", {
      encoding: "utf8",
      maxBuffer: 32 * 1024 * 1024,
    });
    const rows = [];
    for (const line of out.split("\n")) {
      const m = line.match(/^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/);
      if (m) rows.push({ pid: +m[1], ppid: +m[2], rssKb: +m[3], cmd: m[4] });
    }
    return rows;
  } catch {
    return [];
  }
}

function descendants(rows, rootPid) {
  const byPid = new Map();
  const kids = new Map();
  for (const r of rows) {
    byPid.set(r.pid, r);
    if (!kids.has(r.ppid)) kids.set(r.ppid, []);
    kids.get(r.ppid).push(r);
  }
  const out = [];
  const q = [rootPid];
  const seen = new Set();
  while (q.length) {
    const pid = q.shift();
    if (seen.has(pid)) continue;
    seen.add(pid);
    const self = byPid.get(pid);
    if (self) out.push(self);
    for (const k of kids.get(pid) || []) q.push(k.pid);
  }
  return out;
}

function sampleTreeRssMb(rootPid) {
  if (!rootPid) return 0;
  const rows = psTable();
  const tree = descendants(rows, rootPid);
  const totalKb = tree.reduce((acc, r) => acc + r.rssKb, 0);
  return round(totalKb / 1024, 1) || 0;
}

function sha256File(filePath) {
  const h = crypto.createHash("sha256");
  h.update(fs.readFileSync(filePath));
  return h.digest("hex");
}

function listFilesRecursive(dir) {
  if (!fs.existsSync(dir)) return [];
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...listFilesRecursive(full));
    else if (entry.isFile()) out.push(full);
  }
  return out;
}

function countTmpFiles(dir) {
  return listFilesRecursive(dir).filter((f) => {
    const base = path.basename(f);
    return base.includes(".tmp.") || base.endsWith(".tmp");
  }).length;
}

function inspectImagesWithPython(paths, pairs = []) {
  const py = `
import json, sys, math
try:
    from PIL import Image, ImageOps
    import numpy as np
except Exception as e:
    print(json.dumps({"error": str(e), "meta": {}, "parity": []}))
    sys.exit(0)

payload = json.loads(sys.stdin.read())
meta = {}
for p in payload.get("paths", []):
    try:
        with Image.open(p) as im:
            w, h = im.size
            exif = im.getexif()
            orient = int(exif.get(274, 1)) if exif else 1
            meta[p] = {"dims": [w, h], "exif_orientation": orient}
    except Exception as e:
        meta[p] = {"error": str(e)}

parity = []
for pair in payload.get("pairs", []):
    ui_p = pair["ui_path"]
    cli_p = pair["cli_path"]
    entry = {"filename": pair["filename"], "ui_path": ui_p, "cli_path": cli_p}
    try:
        with Image.open(ui_p) as iu, Image.open(cli_p) as ic:
            entry["ui_dims"] = list(iu.size)
            entry["cli_dims"] = list(ic.size)
            eu = iu.getexif()
            ec = ic.getexif()
            entry["ui_exif_orientation"] = int(eu.get(274, 1)) if eu else 1
            entry["cli_exif_orientation"] = int(ec.get(274, 1)) if ec else 1
            if iu.size == ic.size:
                au = np.asarray(iu.convert("RGB"), dtype=np.float64)
                ac = np.asarray(ic.convert("RGB"), dtype=np.float64)
                mse = float(np.mean((au - ac) ** 2))
                entry["mse"] = round(mse, 6)
                entry["psnr_db"] = "inf" if mse == 0.0 else round(10.0 * math.log10((255.0 ** 2) / mse), 2)
                entry["max_abs_diff"] = int(np.max(np.abs(au - ac)))
            else:
                entry["psnr_db"] = None
                entry["dims_match"] = False
    except Exception as e:
        entry["error"] = str(e)
    parity.append(entry)

print(json.dumps({"meta": meta, "parity": parity}))
`;
  const r = spawnSync(PYTHON_BIN, ["-c", py], {
    input: JSON.stringify({ paths, pairs }),
    encoding: "utf8",
    maxBuffer: 16 * 1024 * 1024,
    timeout: 120_000,
  });
  if (r.status !== 0 || !r.stdout) {
    return { meta: {}, parity: [], error: (r.stderr || `python exit ${r.status}`).slice(0, 300) };
  }
  try {
    return JSON.parse(r.stdout);
  } catch (e) {
    return { meta: {}, parity: [], error: `bad json from python: ${e.message}` };
  }
}

async function apiJson(baseUrl, urlPath, { method = "GET", body = undefined, timeoutMs = 30000 } = {}) {
  const headers = { Accept: "application/json" };
  let payload;
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  const resp = await fetch(`${baseUrl}${urlPath}`, {
    method,
    headers,
    body: payload,
    signal: AbortSignal.timeout(timeoutMs),
  });
  const text = await resp.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = { raw: text.slice(0, 400) }; }
  if (!resp.ok) {
    const err = new Error(`HTTP ${resp.status} ${method} ${urlPath}: ${JSON.stringify(data).slice(0, 300)}`);
    err.status = resp.status;
    throw err;
  }
  return data;
}

async function waitHealth(baseUrl, timeoutMs = 60000) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = null;
  while (Date.now() < deadline) {
    try {
      const h = await apiJson(baseUrl, "/api/health", { timeoutMs: 3000 });
      if (h && (h.ok !== false)) return h;
    } catch (e) {
      lastErr = e;
    }
    await sleep(400);
  }
  throw new Error(`Timed out waiting for /api/health: ${lastErr?.message || "no response"}`);
}

async function waitCdpTarget(cdpPort, port, timeoutMs = 60000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const r = await fetch(`http://127.0.0.1:${cdpPort}/json/list`, {
        signal: AbortSignal.timeout(3000),
      });
      const list = await r.json();
      const target = list.find(
        (x) => x.type === "page" && x.url.startsWith(`http://127.0.0.1:${port}`)
      );
      if (target?.webSocketDebuggerUrl) return target.webSocketDebuggerUrl;
    } catch {}
    await sleep(300);
  }
  throw new Error(`No CDP page target found on port ${cdpPort}`);
}

function startSseListener(baseUrl, sessionToken, onEvent) {
  const ac = new AbortController();
  const state = { events: 0, monotonic: true, lastSeq: -1, error: null };
  const qs = sessionToken ? `?session_token=${encodeURIComponent(sessionToken)}` : "";
  const task = (async () => {
    try {
      const resp = await fetch(`${baseUrl}/api/events${qs}`, {
        headers: { Accept: "text/event-stream" },
        signal: ac.signal,
      });
      if (!resp.ok || !resp.body) {
        state.error = `SSE HTTP ${resp.status}`;
        return;
      }
      const reader = resp.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let idx;
        while ((idx = buf.indexOf("\n\n")) !== -1) {
          const block = buf.slice(0, idx);
          buf = buf.slice(idx + 2);
          if (!block || block.startsWith(":")) continue;
          let id = null;
          let event = "message";
          const dataLines = [];
          for (const line of block.split("\n")) {
            if (line.startsWith("id:")) id = Number(line.slice(3).trim());
            else if (line.startsWith("event:")) event = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          let data = null;
          if (dataLines.length) {
            try { data = JSON.parse(dataLines.join("\n")); } catch { data = dataLines.join("\n"); }
          }
          state.events++;
          if (Number.isFinite(id)) {
            if (id <= state.lastSeq) state.monotonic = false;
            state.lastSeq = id;
          }
          onEvent({ id, event, data });
        }
      }
    } catch (e) {
      if (e.name !== "AbortError") state.error = String(e.message || e);
    }
  })();
  return {
    state,
    stop: async () => {
      ac.abort();
      await task.catch(() => {});
    },
  };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const baseUrl = `http://127.0.0.1:${opts.port}`;
  const cacheDir = path.join(opts.runDir, `ui_cache_${opts.backend}`);
  const exportOutDir = path.join(opts.runDir, `exports_ui_${opts.backend}`);
  const cancelOutDir = path.join(opts.runDir, "cancel_out");
  const outJson = path.join(opts.runDir, `export_ui_${opts.backend}.json`);

  fs.mkdirSync(cacheDir, { recursive: true });
  fs.rmSync(exportOutDir, { recursive: true, force: true });
  fs.mkdirSync(exportOutDir, { recursive: true });
  fs.rmSync(cancelOutDir, { recursive: true, force: true });
  fs.mkdirSync(cancelOutDir, { recursive: true });

  const errors = [];
  const result = {
    backend: opts.backend,
    tier: opts.tier,
    ok: false,
    total_s: null,
    ttfp_s: null,
    mean_s: null,
    photos_per_min: null,
    broken_thumbs: 0,
    fg_busy_stuck: false,
    max_longtask_ms: 0,
    sse_events: 0,
    sse_monotonic: true,
    console_errors: 0,
    http_errors: 0,
    cancel_test: { ok: false, leftover_tmp: 0 },
    rss_mb: { before: 0, peak: 0, after: 0 },
    cli_ui_parity: [],
    photos: [],
    errors,
  };

  let proc = null;
  let cdp = null;
  let sse = null;
  let shuttingDown = false;

  const shutdown = async () => {
    if (shuttingDown) return;
    shuttingDown = true;
    if (sse) { try { await sse.stop(); } catch {} }
    if (cdp) { try { cdp.close(); } catch {} }
    if (proc && proc.pid) {
      try { process.kill(-proc.pid, "SIGTERM"); } catch {}
      await sleep(2000);
      const rows = psTable();
      const targets = new Set(descendants(rows, proc.pid).map((r) => r.pid));
      for (const r of rows) {
        if (
          r.cmd.includes(cacheDir) ||
          r.cmd.includes(`--port ${opts.port}`) ||
          r.cmd.includes(`:${opts.port}`)
        ) {
          targets.add(r.pid);
        }
      }
      for (const pid of targets) {
        if (pid !== process.pid) {
          try { process.kill(pid, "SIGKILL"); } catch {}
        }
      }
    }
  };

  process.on("SIGINT", async () => { await shutdown(); process.exit(1); });
  process.on("SIGTERM", async () => { await shutdown(); process.exit(1); });

  try {
    if (!fs.existsSync(ELECTRON_BIN)) {
      throw new Error(`Electron binary not found at ${ELECTRON_BIN}`);
    }
    if (!fs.existsSync(opts.sourceDir)) {
      throw new Error(`Source directory not found: ${opts.sourceDir}`);
    }

    const args = [
      ".",
      "--port", String(opts.port),
      "--cdp-port", String(opts.cdpPort),
      "--source", opts.sourceDir,
      opts.backend === "wgpu" ? "--gpu" : "--cpu",
      "--disable-renderer-backgrounding",
      "--disable-background-timer-throttling",
      "--disable-backgrounding-occluded-windows",
    ];
    const launchEnv = {
      ...process.env,
      BROMIDELAB_CACHE_DIR: cacheDir,
      BROMIDELAB_RENDER_BACKEND: opts.backend,
    };
    if (LAUNCH_REPO !== REPO) {
      const srcRoot = path.join(LAUNCH_REPO, "src");
      launchEnv.PYTHONPATH = launchEnv.PYTHONPATH
        ? `${srcRoot}${path.delimiter}${launchEnv.PYTHONPATH}`
        : srcRoot;
    }
    proc = spawn(ELECTRON_BIN, args, {
      cwd: path.join(LAUNCH_REPO, "electron"),
      detached: true,
      env: launchEnv,
      stdio: ["ignore", "ignore", "pipe"],
    });
    let stderrTail = "";
    proc.stderr.on("data", (d) => {
      stderrTail += d.toString();
      if (stderrTail.length > 16000) stderrTail = stderrTail.slice(-16000);
    });
    proc.on("exit", (code, signal) => {
      if (!shuttingDown) {
        errors.push(`Electron exited early: code=${code} signal=${signal}`);
      }
    });

    await waitHealth(baseUrl, 90_000);
    const wsUrl = await waitCdpTarget(opts.cdpPort, opts.port, 60_000);

    cdp = new CDP(wsUrl);
    await cdp.connect();
    cdp.on((m) => {
      if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
        result.console_errors++;
        const text = (m.params.args || [])
          .map((a) => a.value ?? a.description ?? "")
          .join(" ")
          .slice(0, 240);
        if (errors.length < 40) errors.push(`console.error: ${text}`);
      } else if (m.method === "Runtime.exceptionThrown") {
        result.console_errors++;
        const text = (
          m.params.exceptionDetails?.exception?.description ||
          m.params.exceptionDetails?.text ||
          "exception"
        ).slice(0, 240);
        if (errors.length < 40) errors.push(`page.exception: ${text}`);
      } else if (m.method === "Log.entryAdded" && m.params.entry?.level === "error") {
        result.console_errors++;
        const text = `${m.params.entry.source}: ${m.params.entry.text}`.slice(0, 240);
        if (errors.length < 40) errors.push(`log.error: ${text}`);
      } else if (m.method === "Network.responseReceived") {
        const status = m.params.response?.status ?? 0;
        if (status >= 400) {
          result.http_errors++;
          const u = String(m.params.response?.url || "").replace(/^http:\/\/[^/]+/, "").slice(0, 140);
          if (errors.length < 40) errors.push(`http_${status}: ${u}`);
        }
      }
    });
    for (const domain of ["Runtime.enable", "Network.enable", "Page.enable", "Log.enable"]) {
      await cdp.send(domain);
    }
    try { await cdp.send("Emulation.setFocusEmulationEnabled", { enabled: true }); } catch {}
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: PAGE_PROBE_SCRIPT });
    await cdp.eval(PAGE_PROBE_SCRIPT);

    // Wait for project photos to load via API.
    let photos = [];
    const loadDeadline = Date.now() + 90_000;
    while (Date.now() < loadDeadline) {
      try {
        const res = await apiJson(baseUrl, "/api/photos");
        const list = Array.isArray(res) ? res : (res?.photos || []);
        if (list.length > 0) {
          photos = list;
          break;
        }
      } catch {}
      await sleep(500);
    }
    if (photos.length === 0) {
      throw new Error("Project photos did not load within 90s");
    }

    // Wait briefly for filmstrip thumbnails to render in DOM.
    const thumbDeadline = Date.now() + 30_000;
    while (Date.now() < thumbDeadline) {
      try {
        const cards = await cdp.eval(`document.querySelectorAll('.filmstrip [data-photo-id]').length`);
        if (cards > 0) break;
      } catch {}
      await sleep(400);
    }
    await sleep(1500);
    result.broken_thumbs = await cdp.eval(`(() => {
      let broken = 0;
      for (const img of document.querySelectorAll('img')) {
        if (img.getAttribute('src') && img.complete && img.naturalWidth === 0) broken++;
      }
      return broken;
    })()`);

    // Claim session & ensure stock preset matches CLI p1_fast_gold.
    const claim = await apiJson(baseUrl, "/api/session/claim", {
      method: "POST",
      body: { force_takeover: true },
    });
    const sessionToken = claim?.session_token || "";
    let clientSeq = Number(claim?.applied_client_seq || 0) + 1;

    const targetPhotos = opts.maxPhotos > 0 ? photos.slice(0, opts.maxPhotos) : photos;
    const targetIds = targetPhotos.map((p) => p.photo_id);
    const idToFilename = new Map();
    for (const p of targetPhotos) {
      idToFilename.set(p.photo_id, p.rel_name || p.filename || p.name || p.photo_id);
    }

    await apiJson(baseUrl, "/api/batch/apply", {
      method: "POST",
      body: {
        edits: {
          stock_id: opts.stock,
          film_mode: "film_sim",
          chroma_nr: 0,
          luma_nr: 0,
        },
        target_ids: targetIds,
        session_token: sessionToken,
        client_seq: clientSeq++,
      },
      timeoutMs: 60_000,
    });

    await apiJson(baseUrl, "/api/batch/export-mark", {
      method: "POST",
      body: {
        marked_for_export: true,
        target_ids: targetIds,
        session_token: sessionToken,
      },
    });

    // Sample RSS before export.
    result.rss_mb.before = sampleTreeRssMb(proc.pid);
    result.rss_mb.peak = result.rss_mb.before;

    const t0 = performance.now();
    let ttfpS = null;
    let exportId = null;
    let latestStatus = null;

    sse = startSseListener(baseUrl, sessionToken, ({ event, data }) => {
      if (event === "export_progress" && data && (!exportId || data.export_id === exportId)) {
        if (ttfpS === null && Number(data.completed || 0) >= 1) {
          ttfpS = (performance.now() - t0) / 1000;
        }
        latestStatus = data;
      }
    });

    const startResp = await apiJson(baseUrl, "/api/exports", {
      method: "POST",
      body: {
        photo_ids: targetIds,
        format: "jpeg",
        quality: opts.quality,
        out_dir: exportOutDir,
        session_token: sessionToken,
        min_client_seq: clientSeq - 1,
        export_mode: opts.backend === "wgpu" ? "gpu" : "cpu",
      },
      timeoutMs: 60_000,
    });
    exportId = startResp?.export_id;
    if (!exportId) {
      throw new Error(`POST /api/exports did not return export_id: ${JSON.stringify(startResp)}`);
    }
    latestStatus = startResp;

    const deadline = Date.now() + opts.timeoutSec * 1000;
    let lastRssAt = 0;
    while (Date.now() < deadline) {
      if (Date.now() - lastRssAt >= 1000) {
        const mb = sampleTreeRssMb(proc.pid);
        if (mb > result.rss_mb.peak) result.rss_mb.peak = mb;
        lastRssAt = Date.now();
      }
      try {
        const st = await apiJson(baseUrl, `/api/exports/${encodeURIComponent(exportId)}`, { timeoutMs: 10_000 });
        latestStatus = st;
        if (ttfpS === null && Number(st.completed || 0) >= 1) {
          ttfpS = (performance.now() - t0) / 1000;
        }
        if (["done", "failed", "cancelled", "partial"].includes(st.status)) {
          break;
        }
      } catch (e) {
        errors.push(`poll_export: ${e.message}`);
      }
      await sleep(500);
    }

    const totalS = (performance.now() - t0) / 1000;
    result.total_s = round(totalS, 3);
    result.ttfp_s = ttfpS !== null ? round(ttfpS, 3) : null;
    const completed = Number(latestStatus?.completed || 0);
    result.mean_s = completed > 0 ? round(totalS / completed, 3) : null;
    result.photos_per_min = totalS > 0 && completed > 0 ? round((completed / totalS) * 60, 2) : null;

    if (!latestStatus || latestStatus.status !== "done") {
      errors.push(`export_terminal_status: ${latestStatus?.status || "unknown"} (completed=${completed}/${targetIds.length}, failed=${latestStatus?.failed || 0})`);
    }

    // Stop SSE & record stats.
    await sse.stop();
    result.sse_events = sse.state.events;
    result.sse_monotonic = sse.state.monotonic;
    if (sse.state.error) errors.push(`sse: ${sse.state.error}`);
    sse = null;

    // Wait 4s and check DOM fgBusy / spinner stuck state + longtask metric.
    await sleep(4000);
    const uiCheck = await cdp.eval(`(() => {
      const a = document.getElementById("activityStatus");
      const sp = document.getElementById("activitySpinner");
      const p = window.__benchProbe || { ltMax: 0 };
      return {
        fgBusy: a ? a.dataset.busy === "true" : false,
        spinnerVisible: sp ? !sp.hidden : false,
        ltMax: +Number(p.ltMax || 0).toFixed(1),
      };
    })()`);
    result.fg_busy_stuck = Boolean(uiCheck?.fgBusy || uiCheck?.spinnerVisible);
    result.max_longtask_ms = uiCheck?.ltMax ?? 0;

    // Verify exported files & leftover .tmp.* files.
    const leftoverMainTmp = countTmpFiles(exportOutDir);
    if (leftoverMainTmp > 0) {
      errors.push(`leftover_tmp_files: ${leftoverMainTmp} in ${exportOutDir}`);
    }

    const outItems = Array.isArray(latestStatus?.items) ? latestStatus.items : [];
    const exportedPaths = [];
    for (const it of outItems) {
      const expName = it.exported_file || it.exported_name || it.destination_name;
      const outPath = expName ? path.join(exportOutDir, expName) : "";
      const exists = outPath && fs.existsSync(outPath);
      const bytes = exists ? fs.statSync(outPath).size : 0;
      if (exists && bytes > 0) exportedPaths.push(outPath);
      else errors.push(`missing_or_empty_export: ${it.photo_id} -> ${expName || "?"}`);
      result.photos.push({
        id: it.photo_id,
        filename: idToFilename.get(it.photo_id) || expName || it.photo_id,
        out_path: outPath || null,
        bytes,
        dims: null,
        sha256: exists && bytes > 0 ? sha256File(outPath) : null,
      });
    }

    // Build optional CLI ≡ UI parity pairs.
    const parityPairs = [];
    const cliByName = new Map();
    if (opts.cliJson && fs.existsSync(opts.cliJson)) {
      const cliData = JSON.parse(fs.readFileSync(opts.cliJson, "utf8"));
      const cliPhotos = Array.isArray(cliData?.presets?.p1_fast_gold?.photos)
        ? cliData.presets.p1_fast_gold.photos
        : (Array.isArray(Object.values(cliData?.presets || {})[0]?.photos)
          ? Object.values(cliData.presets)[0].photos
          : (Array.isArray(cliData?.photos) ? cliData.photos : []));
      const normInputStem = (name) => path.basename(String(name || "")).replace(/\.[^.]+$/, "");
      for (const cp of cliPhotos) {
        const key = path.basename(cp.filename || "");
        if (key) cliByName.set(key, cp);
      }
      const stockSuffix = `_${opts.stock || "kodak_gold_200"}`;
      for (const up of result.photos) {
        const base = path.basename(up.filename || "");
        const outStem = normInputStem(base);
        const strippedStem = outStem.endsWith(stockSuffix)
          ? outStem.slice(0, -stockSuffix.length)
          : outStem;
        const cp = cliByName.get(base) || [...cliByName.values()].find((x) => {
          const inStem = normInputStem(x.filename || "");
          return inStem === outStem || inStem === strippedStem || outStem.startsWith(inStem + "_");
        });
        if (cp && up.out_path && cp.out_path && fs.existsSync(cp.out_path) && fs.existsSync(up.out_path)) {
          parityPairs.push({ filename: base, ui_path: up.out_path, cli_path: cp.out_path, ui_photo: up, cli_photo: cp });
        }
      }
    }

    if (exportedPaths.length > 0) {
      const pyRes = inspectImagesWithPython(
        exportedPaths,
        parityPairs.map((p) => ({ filename: p.filename, ui_path: p.ui_path, cli_path: p.cli_path }))
      );
      if (pyRes.error) errors.push(`python_inspect: ${pyRes.error}`);
      for (const up of result.photos) {
        if (up.out_path && pyRes.meta?.[up.out_path]?.dims) {
          up.dims = pyRes.meta[up.out_path].dims;
        }
      }
      const pyParityByFile = new Map((pyRes.parity || []).map((x) => [x.filename, x]));
      for (const p of parityPairs) {
        const pm = pyParityByFile.get(p.filename) || {};
        const cliBytes = p.cli_photo.bytes ?? (fs.existsSync(p.cli_path) ? fs.statSync(p.cli_path).size : null);
        const cliSha = p.cli_photo.sha256 || sha256File(p.cli_path);
        result.cli_ui_parity.push({
          filename: p.filename,
          ui_bytes: p.ui_photo.bytes,
          cli_bytes: cliBytes,
          sha256_exact: Boolean(p.ui_photo.sha256 && cliSha && p.ui_photo.sha256 === cliSha),
          psnr_db: pm.psnr_db ?? null,
          max_abs_diff: pm.max_abs_diff ?? null,
          ui_dims: pm.ui_dims ?? p.ui_photo.dims,
          cli_dims: pm.cli_dims ?? p.cli_photo.dims ?? null,
          ui_exif_orientation: pm.ui_exif_orientation ?? null,
          exif_orientation_ok: pm.ui_exif_orientation === 1,
        });
      }
    }

    // Cancel safety test on first up to 3 photos.
    const cancelIds = targetIds.slice(0, Math.min(3, targetIds.length));
    if (cancelIds.length > 0) {
      await apiJson(baseUrl, "/api/batch/export-mark", {
        method: "POST",
        body: { marked_for_export: true, target_ids: cancelIds, session_token: sessionToken },
      });
      const cStart = await apiJson(baseUrl, "/api/exports", {
        method: "POST",
        body: {
          photo_ids: cancelIds,
          format: "jpeg",
          quality: opts.quality,
          out_dir: cancelOutDir,
          session_token: sessionToken,
          min_client_seq: clientSeq - 1,
          export_mode: opts.backend === "wgpu" ? "gpu" : "cpu",
        },
        timeoutMs: 30_000,
      });
      const cancelId = cStart?.export_id;
      const cWaitEnd = Date.now() + 2000;
      await sleep(400);
      while (Date.now() < cWaitEnd && cancelId) {
        try {
          const cst = await apiJson(baseUrl, `/api/exports/${encodeURIComponent(cancelId)}`, { timeoutMs: 5000 });
          if (cst.progress > 0 || ["done", "failed", "cancelled"].includes(cst.status)) break;
        } catch {
          break;
        }
        await sleep(100);
      }
      if (cancelId) {
        try {
          await apiJson(baseUrl, `/api/exports/${encodeURIComponent(cancelId)}/cancel`, { method: "POST" });
        } catch {}
      }
      await sleep(1000);
      const leftoverCancelTmp = countTmpFiles(cancelOutDir);
      result.cancel_test = {
        ok: leftoverCancelTmp === 0,
        leftover_tmp: leftoverCancelTmp,
      };
      if (leftoverCancelTmp > 0) {
        errors.push(`cancel_leftover_tmp: ${leftoverCancelTmp}`);
      }
    }

    result.rss_mb.after = sampleTreeRssMb(proc.pid);
    result.ok =
      latestStatus?.status === "done" &&
      leftoverMainTmp === 0 &&
      result.cancel_test.ok &&
      !result.fg_busy_stuck &&
      result.broken_thumbs === 0 &&
      result.photos.every((p) => p.bytes > 0);
  } catch (e) {
    errors.push(String(e.stack || e.message || e).slice(0, 800));
  } finally {
    await shutdown();
    fs.mkdirSync(opts.runDir, { recursive: true });
    fs.writeFileSync(outJson, JSON.stringify(result, null, 2));
    console.log(
      `[suite_export_ui] backend=${result.backend} tier=${result.tier} ok=${result.ok} total_s=${result.total_s} ttfp_s=${result.ttfp_s} out=${outJson}`
    );
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
