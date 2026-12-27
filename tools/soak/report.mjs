#!/usr/bin/env node
// Usage: node tools/soak/report.mjs <soakDir> [out.html] [findings.json]
import fs from "node:fs";
import path from "node:path";

const DIR = path.resolve(process.argv[2] || "");
const OUT_HTML = process.argv[3] || path.join(DIR, "report.html");
const FINDINGS = process.argv[4] || path.join(DIR, "findings.json");
const readJsonl = (f) => (fs.existsSync(f) ? fs.readFileSync(f, "utf8").split("\n").filter(Boolean).map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean) : []);
const samples = readJsonl(path.join(DIR, "samples.jsonl"));
const ops = readJsonl(path.join(DIR, "ops.jsonl"));
const events = readJsonl(path.join(DIR, "events.jsonl"));
const status = fs.existsSync(path.join(DIR, "status.json")) ? JSON.parse(fs.readFileSync(path.join(DIR, "status.json"), "utf8")) : {};
const manual = fs.existsSync(FINDINGS) ? JSON.parse(fs.readFileSync(FINDINGS, "utf8")) : null;

// ---------- stats ----------
const sum = (a) => a.reduce((x, y) => x + y, 0);
const mean = (a) => (a.length ? sum(a) / a.length : NaN);
const pct = (a, p) => { if (!a.length) return NaN; const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const med = (a) => pct(a, 0.5);
function linreg(xs, ys) {
  const n = xs.length; if (n < 3) return { slope: NaN, r2: NaN };
  const mx = mean(xs), my = mean(ys); let sxx = 0, sxy = 0, syy = 0;
  for (let i = 0; i < n; i++) { sxx += (xs[i] - mx) ** 2; sxy += (xs[i] - mx) * (ys[i] - my); syy += (ys[i] - my) ** 2; }
  return { slope: sxy / sxx, r2: syy ? (sxy * sxy) / (sxx * syy) : 0 };
}
const fmt = (v, d = 1) => (Number.isFinite(v) ? v.toFixed(d) : "–");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const minOf = (t) => t / 60000;

const totalMin = samples.length ? minOf(samples[samples.length - 1].t) : 0;
const getRole = (s, role, k = "rssMb") => s.roles?.[role]?.[k];

// ---------- idle windows ----------
const markers = events.filter((e) => e.type === "marker");
function idleWindow(label) {
  const a = markers.find((m) => m.name === `idle_start:${label}`); const b = markers.find((m) => m.name === `idle_end:${label}`);
  if (!a) return null; const end = b ? b.t : (samples.length ? samples[samples.length - 1].t : a.t);
  const span = end - a.t; const from = a.t + span * 0.4; // settle first 40%
  return samples.filter((s) => s.t >= from && s.t <= end && s.idle);
}
const winBase = idleWindow("baseline"), winFinal = idleWindow("final");
function winMed(win, getter) { if (!win || !win.length) return NaN; return med(win.map(getter).filter(Number.isFinite)); }
const metricDefs = [
  ["Backend RSS (MB)", (s) => getRole(s, "backend")], ["Live worker RSS (MB)", (s) => getRole(s, "live_worker")], ["Renderer RSS (MB)", (s) => getRole(s, "renderer")],
  ["Electron main RSS (MB)", (s) => getRole(s, "electron_main")], ["GPU process RSS (MB)", (s) => getRole(s, "gpu")], ["Total RSS (MB)", (s) => s.totalRssMb],
  ["JS heap used, post-GC (MB)", (s) => s.cdp?.heapUsedMb], ["DOM nodes", (s) => s.cdp?.nodes], ["JS event listeners", (s) => s.cdp?.listeners], ["Documents", (s) => s.cdp?.docs],
  ["Backend FDs", (s) => getRole(s, "backend", "fds")], ["Live worker FDs", (s) => getRole(s, "live_worker", "fds")], ["Renderer FDs", (s) => getRole(s, "renderer", "fds")], ["Electron main FDs", (s) => getRole(s, "electron_main", "fds")],
  ["Backend threads", (s) => getRole(s, "backend", "threads")], ["Live worker threads", (s) => getRole(s, "live_worker", "threads")], ["Renderer threads", (s) => getRole(s, "renderer", "threads")],
  ["Pinned cache FDs", (s) => s.health?.pinnedFds], ["Preview cache (MB)", (s) => s.health?.cacheMb], ["Cache dir on disk (MB)", (s) => s.cacheMb], ["Preview cache entries", (s) => s.health?.entries],
];
const restRows = metricDefs.map(([name, g]) => { const a = winMed(winBase, g), b = winMed(winFinal, g); return { name, a, b, d: b - a, pctChg: a ? ((b - a) / a) * 100 : NaN }; });

// ---------- trend (idle-only + all) ----------
function trend(getter, idleOnly) {
  const pts = samples.filter((s) => (!idleOnly || s.idle) && Number.isFinite(getter(s))).map((s) => [minOf(s.t) / 60, getter(s)]); // hours
  const r = linreg(pts.map((p) => p[0]), pts.map((p) => p[1])); return { ...r, n: pts.length };
}
const trendRows = metricDefs.map(([name, g]) => ({ name, all: trend(g, false), idle: trend(g, true) }));

// ---------- findings (auto) ----------
const auto = [];
const add = (sev, title, detail) => auto.push({ sev, title, detail });
const tr = Object.fromEntries(trendRows.map((r) => [r.name, r]));
const rr = Object.fromEntries(restRows.map((r) => [r.name, r]));
for (const [name, warnMb, failMb] of [["Backend RSS (MB)", 40, 150], ["Live worker RSS (MB)", 60, 250], ["Renderer RSS (MB)", 60, 250], ["Electron main RSS (MB)", 30, 100], ["Total RSS (MB)", 150, 500]]) {
  const rest = rr[name], t = tr[name]; if (!rest || !Number.isFinite(rest.d)) continue;
  const grow = rest.d, slope = t.idle.n >= 4 ? t.idle.slope : t.all.slope;
  if (grow > failMb && rest.pctChg > 15) add("high", `${name}: resting footprint grew ${fmt(grow)} MB (${fmt(rest.pctChg)}%)`, `Baseline idle ${fmt(rest.a)} → final idle ${fmt(rest.b)} MB; trend ${fmt(slope)} MB/h (R²=${fmt(t.all.r2, 2)}). Likely leak/unbounded cache.`);
  else if (grow > warnMb && rest.pctChg > 8) add("medium", `${name}: resting footprint grew ${fmt(grow)} MB (${fmt(rest.pctChg)}%)`, `Baseline idle ${fmt(rest.a)} → final idle ${fmt(rest.b)} MB; trend ${fmt(slope)} MB/h. May be cache warm-up or slow leak; check whether it plateaus.`);
}
for (const [name, warn] of [["Backend FDs", 8], ["Live worker FDs", 8], ["Renderer FDs", 15], ["Electron main FDs", 8], ["Backend threads", 6], ["Live worker threads", 6], ["Renderer threads", 6], ["Pinned cache FDs", 3], ["DOM nodes", 1500], ["JS event listeners", 500], ["Documents", 2]]) {
  const r = rr[name]; if (r && Number.isFinite(r.d) && r.d > warn) add("medium", `${name} grew by ${fmt(r.d, 0)} at rest`, `Baseline ${fmt(r.a, 0)} → final ${fmt(r.b, 0)} (resource leak candidate).`);
}
{ const r = rr["JS heap used, post-GC (MB)"]; if (r && r.d > 15) add("medium", `JS heap after forced GC grew ${fmt(r.d)} MB`, `${fmt(r.a)} → ${fmt(r.b)} MB: retained JS objects (detached nodes / blob caches / closures).`); }
// op latency drift
const opStats = {};
for (const o of ops) { (opStats[o.name] ||= []).push(o); }
const opRows = Object.entries(opStats).map(([name, list]) => {
  const useApp = list.filter((o) => Number.isFinite(o.appMs)).length >= list.length * 0.5;
  const key = (o) => (useApp ? o.appMs : o.ms);
  const keep = (o) => o.ok && Number.isFinite(key(o));
  const vals = list.filter(keep).map(key); const n = list.length;
  const third = Math.max(1, Math.floor(n / 3));
  const first = list.slice(0, third).filter(keep).map(key), last = list.slice(-third).filter(keep).map(key);
  const m1 = med(first), m3 = med(last);
  return { name, n, fails: list.filter((o) => !o.ok).length, timeouts: list.filter((o) => o.timedOut).length, p50: med(vals), p95: pct(vals, 0.95), max: vals.length ? Math.max(...vals) : NaN, m1, m3, drift: m1 ? ((m3 - m1) / m1) * 100 : NaN, basis: useApp ? "app click→stable" : "wall" };
}).sort((a, b) => a.name.localeCompare(b.name));
for (const r of opRows) {
  if (r.n >= 9 && Number.isFinite(r.drift) && r.drift > 30 && r.m3 - r.m1 > 40) add("medium", `Latency regression over time: ${r.name}`, `median ${fmt(r.m1, 0)} ms (first third) → ${fmt(r.m3, 0)} ms (last third), +${fmt(r.drift, 0)}% over ${r.n} runs.`);
  if (r.timeouts) add("high", `${r.timeouts} settle timeout(s): ${r.name}`, `UI never became idle within the op timeout (stuck spinner / stale tiles / never-complete image). See events for the reason.`);
  if (r.fails) add("medium", `${r.fails} failed op(s): ${r.name}`, `See "Op failures" below.`);
}
// events grouping
const grouped = {};
for (const e of events) { if (["marker"].includes(e.type)) continue; const k = `${e.type}|${String(e.text ?? e.url ?? e.msg ?? e.name ?? "").slice(0, 110)}`; (grouped[k] ||= { type: e.type, text: String(e.text ?? e.url ?? e.msg ?? e.name ?? ""), first: e.t, last: e.t, n: 0, status: e.status, sample: e }); grouped[k].n = Math.max(grouped[k].n, e.n || 1); grouped[k].last = e.t; }
const groups = Object.values(grouped).sort((a, b) => b.n - a.n);
for (const t of ["exception", "renderer_crash", "cdp_closed", "electron_exit", "harness_fatal"]) { const g = groups.filter((x) => x.type === t && !(t === "cdp_closed" && status.phase === "done") && !(t === "electron_exit" && status.phase === "done")); if (g.length) add("high", `${t} observed (${sum(g.map((x) => x.n))}×)`, g.slice(0, 3).map((x) => x.text.slice(0, 200)).join(" | ")); }
{ const g = groups.filter((x) => x.type === "console_error"); if (g.length) add("medium", `${sum(g.map((x) => x.n))} console error(s) in ${g.length} distinct message(s)`, g.slice(0, 3).map((x) => x.text.slice(0, 160)).join(" | ")); }
{ const g = groups.filter((x) => x.type === "http_error"); if (g.length) add("high", `${sum(g.map((x) => x.n))} HTTP 4xx/5xx response(s)`, g.slice(0, 4).map((x) => `${x.sample.status} ${x.text.slice(0, 80)} ×${x.n}`).join(" | ")); }
{ const g = groups.filter((x) => x.type === "backend_log"); if (g.length) add("medium", `${sum(g.map((x) => x.n))} backend ERROR/WARNING log line(s) in ${g.length} distinct message(s)`, g.slice(0, 3).map((x) => x.text.split("\n")[0].slice(0, 200)).join(" | ")); }
{ const g = groups.filter((x) => x.type === "health_fail"); if (g.length) add("high", `Backend health check failed ${sum(g.map((x) => x.n))}×`, g[0].text); }
// worker restarts (pid changes of live worker not caused by chaos)
let restarts = 0; { let prev = null; for (const s of samples) { const pid = s.roles?.live_worker?.pids?.[0]; if (pid && prev && pid !== prev) restarts++; if (pid) prev = pid; } }
const chaosKills = markers.filter((m) => m.name.startsWith("chaos_kill_live")).length;
if (restarts > chaosKills) add("high", `Unexpected live-worker restarts: ${restarts - chaosKills}`, `${restarts} pid changes observed vs ${chaosKills} intentional chaos kills (possible crash/OOM).`);
// jank / health latency
const lagMax = samples.map((s) => s.lag?.maxLag).filter(Number.isFinite), ltMax = samples.map((s) => s.lag?.ltMax).filter(Number.isFinite);
const idleLag = samples.filter((s) => s.idle).map((s) => s.lag?.maxLag).filter(Number.isFinite);
if (idleLag.length && Math.max(...idleLag) > 200) add("medium", `UI main-thread stalls while idle (max ${fmt(Math.max(...idleLag), 0)} ms)`, "Event-loop lag > 200 ms with no user activity: background timers/polling or GC pauses.");
if (lagMax.length && pct(lagMax, 0.99) > 400) add("low", `UI event-loop lag p99 ${fmt(pct(lagMax, 0.99), 0)} ms during activity`, `max ${fmt(Math.max(...lagMax), 0)} ms; long tasks max ${fmt(Math.max(...ltMax), 0)} ms.`);
const healthMs = samples.map((s) => s.healthMs).filter(Number.isFinite);
if (healthMs.length && pct(healthMs, 0.99) > 500) add("medium", `Backend /api/health p99 ${fmt(pct(healthMs, 0.99), 0)} ms`, `Backend event loop was blocked (max ${fmt(Math.max(...healthMs), 0)} ms) — requests can queue behind CPU-bound work.`);
const swapMax = Math.max(0, ...samples.map((s) => s.swapUsedMb || 0)); if (swapMax > 2048) add("medium", `System swap reached ${fmt(swapMax, 0)} MB`, "Memory pressure during run.");
// chaos / heavy results
const pickOps = (n) => ops.filter((o) => o.name === n);
const chaos = pickOps("chaos_kill_live_worker"), exports = pickOps("export_run"), syncs = pickOps("sync_all"), resets = pickOps("reset_all"), reloads = pickOps("page_reload"), reopens = pickOps("project_reopen");
for (const c of chaos) if (!c.ok) add("high", "Live worker did not recover after SIGKILL", c.err || "");
for (const e of exports) if (!e.ok || !e.done) add("high", "Export did not complete", `files=${e.files} err=${e.err || ""}`);
if (!samples.length) add("high", "No samples recorded", "Harness failed early.");

// ---------- charts ----------
const COLORS = ["#4f9dff", "#ff8a4f", "#4fd18b", "#d96bff", "#ffd54f", "#ff5f7e", "#7fe3ff", "#a0a0a0"];
const heavyMarks = markers.filter((m) => /heavy:|chaos_kill|idle_start/.test(m.name)).map((m) => ({ x: minOf(m.t), label: m.name.replace("heavy:", "").replace("chaos_kill_live:", "kill ").replace("idle_start:", "idle ") }));
function chart(title, series, { unit = "", w = 920, h = 230, logy = false } = {}) {
  const pts = series.flatMap((s) => s.points).filter((p) => Number.isFinite(p[1]));
  if (!pts.length) return `<div class="chart"><h4>${esc(title)}</h4><p class="muted">no data</p></div>`;
  const xmax = Math.max(totalMin, 0.1), ymax0 = Math.max(...pts.map((p) => p[1])), ymin0 = Math.min(0, ...pts.map((p) => p[1]));
  const ymax = ymax0 === ymin0 ? ymax0 + 1 : ymax0 * 1.08;
  const L = 52, R = 12, T = 12, B = 26, X = (x) => L + ((w - L - R) * x) / xmax, Y = (y) => T + (h - T - B) * (1 - (y - ymin0) / (ymax - ymin0));
  let g = "";
  for (let i = 0; i <= 4; i++) { const v = ymin0 + ((ymax - ymin0) * i) / 4; g += `<line x1="${L}" x2="${w - R}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end" class="ax">${v >= 100 ? v.toFixed(0) : v.toFixed(1)}</text>`; }
  const step = xmax > 120 ? 30 : xmax > 40 ? 10 : xmax > 15 ? 5 : 1; for (let x = 0; x <= xmax; x += step) g += `<text x="${X(x)}" y="${h - 8}" text-anchor="middle" class="ax">${x}m</text>`;
  for (const m of heavyMarks) g += `<line x1="${X(m.x)}" x2="${X(m.x)}" y1="${T}" y2="${h - B}" class="mark"/>`;
  const paths = series.map((s, i) => { const d = s.points.filter((p) => Number.isFinite(p[1])).map((p, j) => `${j ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join(""); return `<path d="${d}" fill="none" stroke="${s.color || COLORS[i % COLORS.length]}" stroke-width="1.5"/>`; }).join("");
  const legend = series.map((s, i) => `<span><i style="background:${s.color || COLORS[i % COLORS.length]}"></i>${esc(s.name)}</span>`).join("");
  return `<div class="chart"><h4>${esc(title)} <small>${unit}</small></h4><svg viewBox="0 0 ${w} ${h}" width="100%">${g}${paths}</svg><div class="legend">${legend}</div></div>`;
}
const S = (name, getter, color) => ({ name, color, points: samples.map((s) => [minOf(s.t), getter(s)]).filter((p) => Number.isFinite(p[1])) });
const idleOnly = (name, getter, color) => ({ name, color, points: samples.filter((s) => s.idle).map((s) => [minOf(s.t), getter(s)]).filter((p) => Number.isFinite(p[1])) });
const charts = [
  chart("Resident memory by process role", [S("backend", (s) => getRole(s, "backend")), S("live worker", (s) => getRole(s, "live_worker")), S("export worker", (s) => getRole(s, "export_worker")), S("renderer", (s) => getRole(s, "renderer")), S("electron main", (s) => getRole(s, "electron_main")), S("gpu", (s) => getRole(s, "gpu"))], { unit: "MB RSS" }),
  chart("Total RSS of whole app tree", [S("total", (s) => s.totalRssMb), idleOnly("idle samples", (s) => s.totalRssMb, "#4fd18b")], { unit: "MB" }),
  chart("CPU by role (sampled %)", [S("backend", (s) => getRole(s, "backend", "cpu")), S("live worker", (s) => getRole(s, "live_worker", "cpu")), S("renderer", (s) => getRole(s, "renderer", "cpu")), S("gpu", (s) => getRole(s, "gpu", "cpu")), S("export worker", (s) => getRole(s, "export_worker", "cpu"))], { unit: "% of 1 core" }),
  chart("Renderer JS heap", [S("heap used", (s) => s.cdp?.heapUsedMb), S("heap total", (s) => s.cdp?.heapTotalMb), idleOnly("used after forced GC (idle)", (s) => s.cdp?.heapUsedMb, "#4fd18b")], { unit: "MB" }),
  chart("DOM nodes & event listeners", [S("DOM nodes", (s) => s.cdp?.nodes), S("listeners", (s) => s.cdp?.listeners), S("roi tiles", (s) => s.page?.roiTiles), S("images", (s) => s.page?.imgs)], { unit: "count" }),
  chart("File descriptors", [S("backend", (s) => getRole(s, "backend", "fds")), S("live worker", (s) => getRole(s, "live_worker", "fds")), S("renderer", (s) => getRole(s, "renderer", "fds")), S("electron main", (s) => getRole(s, "electron_main", "fds")), S("cache pinned", (s) => s.health?.pinnedFds)], { unit: "count" }),
  chart("Threads", [S("backend", (s) => getRole(s, "backend", "threads")), S("live worker", (s) => getRole(s, "live_worker", "threads")), S("renderer", (s) => getRole(s, "renderer", "threads")), S("gpu", (s) => getRole(s, "gpu", "threads"))], { unit: "count" }),
  chart("Disk caches", [S("preview cache (health)", (s) => s.health?.cacheMb), S("cache dir (du)", (s) => s.cacheMb), S("exports", (s) => s.exportsMb)], { unit: "MB" }),
  chart("Backend /api/health latency", [S("health ms", (s) => s.healthMs)], { unit: "ms" }),
  chart("UI responsiveness (max event-loop lag per window)", [S("max lag", (s) => s.lag?.maxLag), S("longest long-task", (s) => s.lag?.ltMax)], { unit: "ms" }),
  chart("Tile render time (server, per window)", [S("p50", (s) => s.tiles?.renderP50), S("p95", (s) => s.tiles?.renderP95)], { unit: "ms" }),
  chart("System pressure", [S("load avg (1m)", (s) => s.load1), S("swap used MB /100", (s) => (s.swapUsedMb ?? NaN) / 100)], { unit: "" }),
];

// ---------- html ----------
const sevOrder = { high: 0, medium: 1, low: 2 };
const allFindings = [...(manual?.findings || []).map((f) => ({ ...f, manual: true })), ...auto].sort((a, b) => sevOrder[a.sev] - sevOrder[b.sev]);
const badge = (sev) => `<span class="sev ${sev}">${sev}</span>`;
const tbl = (head, rows) => `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
const dur = fmt(totalMin / 60, 2);
const opsOk = ops.filter((o) => o.ok).length;
const html = `<!doctype html><html><head><meta charset="utf-8"><title>BromideLab soak report</title><style>
:root{--bg:#10161a;--fg:#d8e1e6;--mut:#8696a0;--card:#172026;--bd:#26343c;--hi:#ff5f7e;--me:#ffb454;--lo:#7fe3ff;--ok:#4fd18b}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,Inter,system-ui,sans-serif}main{max-width:1060px;margin:0 auto;padding:28px 22px 80px}
h1{font-size:26px;margin:0 0 4px}h2{margin:36px 0 10px;font-size:19px;border-bottom:1px solid var(--bd);padding-bottom:6px}h4{margin:0 0 6px;font-size:13px}small,.muted{color:var(--mut)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:16px 0}.kpi{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px 12px}.kpi b{display:block;font-size:20px}
.chart{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:12px;margin:12px 0}.grid{stroke:#26343c}.ax{fill:#8696a0;font-size:10px}.mark{stroke:#ffffff22;stroke-dasharray:3 3}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:11px;color:var(--mut);margin-top:4px}.legend i{display:inline-block;width:10px;height:3px;margin-right:5px;vertical-align:middle}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin:8px 0}th,td{border-bottom:1px solid var(--bd);padding:5px 8px;text-align:left;vertical-align:top}th{color:var(--mut);font-weight:600}td:nth-child(n+2){font-variant-numeric:tabular-nums}
.sev{padding:1px 8px;border-radius:99px;font-size:11px;font-weight:700;text-transform:uppercase}.sev.high{background:#ff5f7e22;color:var(--hi)}.sev.medium{background:#ffb45422;color:var(--me)}.sev.low{background:#7fe3ff22;color:var(--lo)}
.find{background:var(--card);border:1px solid var(--bd);border-left:3px solid var(--me);border-radius:8px;padding:10px 14px;margin:8px 0}.find.high{border-left-color:var(--hi)}.find.low{border-left-color:var(--lo)}.find p{margin:4px 0 0;color:var(--mut);white-space:pre-wrap}
code,pre{background:#0c1114;border:1px solid var(--bd);border-radius:6px;font-size:12px}pre{padding:8px;overflow:auto;white-space:pre-wrap}.pos{color:var(--hi)}.neg{color:var(--ok)}
</style></head><body><main>
<h1>BromideLab long-run soak report</h1>
<div class="muted">${esc(status.started || "")} · ${dur} h of monitored usage · project <code>steak lunch day</code> (80 ARW) · phase: ${esc(status.phase || "?")}${status.fatal ? ` · <span class="pos">ABORTED: ${esc(String(status.fatal).slice(0, 200))}</span>` : ""}</div>
<div class="kpis">
<div class="kpi"><small>Monitored</small><b>${dur} h</b></div><div class="kpi"><small>Samples</small><b>${samples.length}</b></div><div class="kpi"><small>UI operations</small><b>${ops.length}</b><small>${opsOk} ok · ${ops.length - opsOk} failed</small></div>
<div class="kpi"><small>Findings</small><b>${allFindings.filter((f) => f.sev === "high").length} high / ${allFindings.filter((f) => f.sev === "medium").length} med</b></div>
<div class="kpi"><small>Peak total RSS</small><b>${fmt(Math.max(0, ...samples.map((s) => s.totalRssMb || 0)), 0)} MB</b></div><div class="kpi"><small>Console errors / exceptions</small><b>${status.counters?.consoleErr ?? 0} / ${status.counters?.exceptions ?? 0}</b></div>
<div class="kpi"><small>HTTP 4xx/5xx</small><b>${status.counters?.http4xx5xx ?? 0}</b></div><div class="kpi"><small>Backend log ERR/WARN</small><b>${status.counters?.backendLogErr ?? 0}</b></div></div>
<h2>Findings</h2>
${manual?.summary ? `<div class="find low"><b>Summary</b><p>${esc(manual.summary)}</p></div>` : ""}
${allFindings.length ? allFindings.map((f) => `<div class="find ${f.sev}">${badge(f.sev)} <b>${esc(f.title)}</b>${f.manual ? ' <small>(analysis)</small>' : ""}<p>${esc(f.detail || "")}</p></div>`).join("") : '<p class="muted">No findings crossed thresholds.</p>'}
<h2>Resting footprint: start vs end of run</h2><p class="muted">Median of idle samples (after forced GC for renderer heap) in the baseline idle window vs the final idle window — the most reliable leak signal because no work is running.</p>
${tbl(["Metric", "Baseline idle", "Final idle", "Δ", "Δ %"], restRows.map((r) => [esc(r.name), fmt(r.a, r.a > 100 ? 0 : 1), fmt(r.b, r.b > 100 ? 0 : 1), `<span class="${r.d > 0 ? "pos" : "neg"}">${r.d > 0 ? "+" : ""}${fmt(r.d, Math.abs(r.d) > 100 ? 0 : 1)}</span>`, fmt(r.pctChg, 1)]))}
<h2>Trend (linear fit per hour)</h2>${tbl(["Metric", "slope/h (all samples)", "R²", "slope/h (idle only)", "n idle"], trendRows.map((r) => [esc(r.name), fmt(r.all.slope, 2), fmt(r.all.r2, 2), fmt(r.idle.slope, 2), r.idle.n]))}
<h2>Time series</h2><p class="muted">Dashed verticals: heavy ops (export, sync/reset all, reload, reopen), worker kills, idle windows.</p>${charts.join("")}
<h2>Operation latency</h2><p class="muted">Time-to-stable (user-observed settle) for UI ops, else wall time. Drift compares the first and last third of runs.</p>
${tbl(["Operation (basis)", "runs", "fail", "timeout", "p50 ms", "p95 ms", "max ms", "first⅓ p50", "last⅓ p50", "drift %"], opRows.map((r) => [`${esc(r.name)} <small>(${r.basis})</small>`, r.n, r.fails, r.timeouts, fmt(r.p50, 0), fmt(r.p95, 0), fmt(r.max, 0), fmt(r.m1, 0), fmt(r.m3, 0), `<span class="${r.drift > 25 ? "pos" : ""}">${fmt(r.drift, 0)}</span>`]))}
<h2>Heavy / resilience scenarios</h2>
${tbl(["Scenario", "runs", "details"], [
  ["Export (3 marked photos, 2048px JPEG)", exports.length, exports.map((e) => `${e.done ? "ok" : "INCOMPLETE"} ${e.files} files ${e.totalMb} MB in ${fmt(e.exportMs / 1000, 0)} s`).join("<br>")],
  ["Sync All", syncs.length, syncs.map((e) => `${fmt((e.settleMs ?? e.ms) / 1000, 1)} s${e.timedOut ? " TIMEOUT" : ""}${e.ok ? "" : " FAIL " + esc(e.err || "")}`).join("<br>")],
  ["Reset All", resets.length, resets.map((e) => `${fmt((e.settleMs ?? e.ms) / 1000, 1)} s${e.ok ? "" : " FAIL " + esc(e.err || "")}`).join("<br>")],
  ["Page reload", reloads.length, reloads.map((e) => (e.ok ? `${e.reloadMs} ms, ${e.cards} cards` : "FAIL " + esc(e.err || ""))).join("<br>")],
  ["Project re-open", reopens.length, reopens.map((e) => (e.ok ? `${e.reopenMs} ms (settle ${e.settleMs} ms)` : "FAIL " + esc(e.err || ""))).join("<br>")],
  ["Live worker SIGKILL recovery", chaos.length, chaos.map((e) => (e.ok ? `respawn ${e.respawnMs} ms, first edit after ${e.postKillEditMs} ms` : "FAIL " + esc(e.err || ""))).join("<br>")],
])}
<h2>Errors &amp; events (grouped)</h2>
${groups.length ? tbl(["Type", "Message", "count", "first (min)", "last (min)"], groups.slice(0, 60).map((g) => [esc(g.type), `<code>${esc(g.text.slice(0, 260))}</code>`, g.n, fmt(minOf(g.first), 1), fmt(minOf(g.last), 1)])) : '<p class="muted">No errors or warnings recorded.</p>'}
<h2>Op failures</h2>${(() => { const f = ops.filter((o) => !o.ok || o.timedOut); return f.length ? tbl(["t (min)", "op", "ms", "detail"], f.slice(0, 80).map((o) => [fmt(minOf(o.t), 1), esc(o.name), o.ms, esc(o.err || (o.timedOut ? `timeout (${o.why})` : ""))])) : '<p class="muted">None.</p>'; })()}
<h2>Method</h2><p class="muted">Electron app launched with a temporary <code>BROMIDELAB_CACHE_DIR</code>, driven over CDP by <code>tools/soak/soak.mjs</code> (seeded random op mix: photo switching incl. bursts, stock/NR sweeps at Fit and 381% zoom, slider drags, undo/redo, compare modes, crop, rotate/flip, copy/paste, mark, settings/theme/layout/quality, panel resize, pinch/pan, plus scheduled export, Sync All/Reset All, reload, project re-open, live-worker SIGKILL and idle windows). Every ${fmt((samples[1]?.t - samples[0]?.t) / 1000 || 30, 0)} s: process-tree RSS/CPU/FDs/threads (ps/lsof), renderer heap/DOM/listeners (CDP), event-loop lag + long tasks, <code>/api/health</code> latency, cache sizes, tile timings, and backend log tail.</p>
</main></body></html>`;
fs.writeFileSync(OUT_HTML, html);
console.log(`wrote ${OUT_HTML} (${samples.length} samples, ${ops.length} ops, ${events.length} events, ${allFindings.length} findings)`);
