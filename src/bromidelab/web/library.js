/**
 * BromideLab Library Workspace Controller.
 * Flat multi-source Projects sidebar, quiet single-row toolbar (Day/Month grouping,
 * Time/Name sort — no ISO sorter), in-place burst expand/collapse, pinch-to-zoom grid,
 * slim Pick/Reject/Clear selection bar, and Right Preview + Inspector (supports stacks).
 */

import * as api from "./api.js";

function splitFilename(name) {
  const s = String(name || "");
  const dot = s.lastIndexOf(".");
  if (dot <= 0) return [s, ""];
  return [s.slice(0, dot), s.slice(dot)];
}

const _monthFmt = new Intl.DateTimeFormat("en-US", { month: "long", year: "numeric" });
const _dayFmt = new Intl.DateTimeFormat("en-US", { weekday: "short", month: "short", day: "numeric" });

function fmtMonth(ym) {
  if (!ym || !ym.includes("-")) return ym || "";
  const [y, m] = ym.split("-").map(Number);
  return _monthFmt.format(new Date(y, (m || 1) - 1, 1));
}

function fmtDay(d) {
  if (!d || !d.includes("-")) return d || "";
  const [y, m, dd] = d.split("-").map(Number);
  return _dayFmt.format(new Date(y, (m || 1) - 1, dd || 1));
}

function stockShortName(stockName) {
  if (!stockName || stockName === "Camera Neutral") return "Neutral";
  return stockName.split(" ")[0];
}

function cullOf(p) {
  return p?.state?.cull_status || "unflagged";
}

function exportStatusOf(p) {
  const exps = p?.state?.exports;
  if (Array.isArray(exps) && exps.length) {
    let maxRev = 0;
    for (const r of exps) {
      const rv = Number(r?.photo_rev || 0);
      if (rv > maxRev) maxRev = rv;
    }
    return maxRev < Number(p.photo_rev || 0) ? "stale" : "exported";
  }
  if (p?.state?.exported_file) return "exported";
  return p?.export_status || "none";
}

export function createLibraryView({
  rootEl,
  store,
  isPhotoEditedFn = null,
  onOpenDevelopPhoto,
  onOpenProject,
  onCreateProject,
  onProjectRemoved,
  onBatchCullDone,
  onError,
}) {
  if (!rootEl) return null;

  const isEditedOf = (p) => {
    if (isPhotoEditedFn) return Boolean(isPhotoEditedFn(p?.state?.edits, store.state.defaultEdits));
    return Boolean(p?.edited);
  };

  let projects = [];
  let statusFilter = "all";
  let groupBy = "day";
  let sortBy = "time_asc";
  let monthFilter = "";
  let dayFilter = "";
  let locFilter = "";
  let camFilter = "";
  let isoFilter = "";
  let tileSize = 196;
  let showInspector = true;
  let expandedBursts = new Set();
  let collapsedGroups = new Set();
  let selected = new Set();
  let lastClickId = null;
  let warmTimer = null;
  let lastWarmSig = "";

  rootEl.innerHTML = `
    <div class="library-view" id="libInner">
      <aside class="lib-sidebar" id="libSidebar" aria-label="Projects">
        <div class="lib-rail-head">
          <span>Projects</span>
          <button type="button" class="btn btn-xs" id="libNewProjBtn">+ New</button>
        </div>
        <div class="lib-proj-list scroller" id="libProjList"></div>
      </aside>

      <div
        class="pane-resizer pane-resizer-v lib-resizer"
        id="libSidebarResizer"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize projects panel"
        aria-controls="libSidebar"
        aria-valuemin="200"
        aria-valuemax="480"
        aria-valuenow="262"
        tabindex="0"
        title="Drag to resize projects panel · Double-click to reset"
      ></div>

      <main class="lib-main" aria-label="Photo library grid">
        <div class="lib-toolbar" role="toolbar" aria-label="Library toolbar">
          <div class="segmented" role="group" aria-label="Status filter">
            <button type="button" class="seg-btn active" data-lib-status="all" aria-pressed="true">All</button>
            <button type="button" class="seg-btn" data-lib-status="picked" aria-pressed="false">Picked</button>
            <button type="button" class="seg-btn" data-lib-status="rejected" aria-pressed="false">Rejected</button>
            <button type="button" class="seg-btn" data-lib-status="exported" aria-pressed="false">Exported</button>
          </div>
          <div class="lib-tb-right">
            <select class="lib-sel" id="libGroupBySel" aria-label="Group photos by">
              <option value="day">Group: Day</option>
              <option value="month">Group: Month</option>
              <option value="none">Group: None</option>
            </select>
            <select class="lib-sel" id="libSortSel" aria-label="Sort photos">
              <option value="time_asc">Sort: Time ↑</option>
              <option value="time_desc">Sort: Time ↓</option>
              <option value="name">Sort: Name</option>
            </select>
            <button type="button" class="btn btn-xs" id="libFilterBtn">Filters</button>
            <button type="button" class="btn btn-xs lib-clear-filters-btn" id="libClearFiltersBtn" aria-label="Clear active filters" title="Clear filters" hidden>×</button>
            <button type="button" class="btn btn-xs" id="libSelectAllBtn">Select All</button>
            <label class="lib-size-ctl">
              <span id="libSizeLbl">Size</span>
              <input type="range" id="libSizeRange" class="film-slider" min="132" max="300" value="196" aria-label="Thumbnail size" />
            </label>
          </div>
        </div>

        <div class="lib-grid-wrap scroller" id="libGridWrap"></div>

        <div class="lib-bottom-bar" id="libBottomBar">
          <div class="lib-bb-sel" id="libSelBar" hidden>
            <strong id="libSelCount">0 selected</strong>
            <button type="button" class="btn btn-xs btn-export" id="libSelPickBtn">Pick</button>
            <button type="button" class="btn btn-xs btn-danger" id="libSelRejBtn">Reject</button>
            <button type="button" class="btn btn-xs" id="libSelClearBtn">Clear</button>
          </div>
          <span class="spacer"></span>
          <span class="lib-bb-picked" id="libPickedSummary">0 picked</span>
          <button type="button" class="btn btn-xs" id="libClearPicksBtn" hidden>Clear Picks</button>
          <span class="lib-bb-sep" aria-hidden="true">·</span>
          <span class="lib-bb-rejected" id="libRejectedSummary">0 rejected</span>
          <button type="button" class="btn btn-xs" id="libClearRejectsBtn" hidden>Clear Rejects</button>
          <button type="button" class="btn btn-sm btn-primary" id="libDevelopPickedBtn" disabled>Open in Developer</button>
        </div>
      </main>

      <div
        class="pane-resizer pane-resizer-v lib-resizer lib-insp-resizer"
        id="libInspResizer"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize preview and inspector panel"
        aria-controls="libInspector"
        aria-valuemin="220"
        aria-valuemax="520"
        aria-valuenow="288"
        tabindex="0"
        title="Drag to resize inspector · Double-click to reset"
      ></div>

      <aside class="lib-inspector scroller" id="libInspector" aria-label="Preview and inspector"></aside>

      <div class="lib-pop lib-filter-pop" id="libFilterPop" hidden>
        <div class="lib-pop-title"><span>Metadata Filters</span><button type="button" class="btn btn-xs" id="libPopResetFiltersBtn">Reset</button></div>
        <div class="lib-field"><label for="libMonthSel">Month</label><select class="lib-sel" id="libMonthSel"></select></div>
        <div class="lib-field"><label for="libDaySel">Day</label><select class="lib-sel" id="libDaySel"></select></div>
        <div class="lib-field"><label for="libLocSel">Location</label><select class="lib-sel" id="libLocSel"></select></div>
        <div class="lib-field"><label for="libCamSel">Camera</label><select class="lib-sel" id="libCamSel"></select></div>
        <div class="lib-field"><label for="libIsoSel">ISO</label>
          <select class="lib-sel" id="libIsoSel">
            <option value="">Any ISO</option>
            <option value="low">≤ 400</option>
            <option value="mid">500–2500</option>
            <option value="high">≥ 3200</option>
          </select>
        </div>
      </div>

      <div class="lib-marquee" id="libMarquee" aria-hidden="true" hidden></div>

      <div class="lib-lightbox" id="libLightbox" role="region" aria-label="Image preview" tabindex="-1" hidden>
        <div class="lib-lb-panel" id="libLbPanel">
          <div class="lib-lb-head">
            <div class="lib-lb-meta">
              <h2 id="libLbName">Preview</h2>
              <span class="lib-lb-sub" id="libLbSub"></span>
              <span class="lib-lb-loading" id="libLbLoading" hidden>
                <progress class="loading-spinner" aria-label="Loading full resolution"></progress>
                <span>Loading full-res…</span>
              </span>
              <span class="lib-lb-warn" id="libLbWarn" hidden>Full-res unavailable</span>
            </div>
            <div class="lib-lb-tools">
              <button type="button" class="btn btn-xs" id="libLbOutBtn" aria-label="Zoom out">−</button>
              <button type="button" class="btn btn-xs lib-lb-fit-btn" id="libLbFitBtn" title="Reset zoom to Fit"><span class="lib-lb-zoom" id="libLbZoom">Fit</span></button>
              <button type="button" class="btn btn-xs" id="libLbInBtn" aria-label="Zoom in">+</button>
              <button type="button" class="btn btn-xs" id="libLb100Btn">100%</button>
              <button type="button" class="btn btn-xs btn-export" id="libLbPickBtn">Pick</button>
              <button type="button" class="btn btn-xs btn-danger" id="libLbRejBtn">Reject</button>
              <button type="button" class="btn btn-xs" id="libLbCloseBtn" aria-label="Close preview">×</button>
            </div>
          </div>
          <div class="lib-lb-stage" id="libLbStage">
            <img id="libLbImg" alt="" draggable="false" />
          </div>
        </div>
      </div>
    </div>
  `;

  const $ = (id) => rootEl.querySelector(`#${id}`);
  const els = {
    inner: $("libInner"),
    sidebar: $("libSidebar"),
    sidebarResizer: $("libSidebarResizer"),
    inspResizer: $("libInspResizer"),
    projList: $("libProjList"),
    newProjBtn: $("libNewProjBtn"),
    groupBySel: $("libGroupBySel"),
    sortSel: $("libSortSel"),
    filterBtn: $("libFilterBtn"),
    selectAllBtn: $("libSelectAllBtn"),
    sizeRange: $("libSizeRange"),
    sizeLbl: $("libSizeLbl"),
    selBar: $("libSelBar"),
    selCount: $("libSelCount"),
    selPickBtn: $("libSelPickBtn"),
    selRejBtn: $("libSelRejBtn"),
    selClearBtn: $("libSelClearBtn"),
    gridWrap: $("libGridWrap"),
    inspector: $("libInspector"),
    filterPop: $("libFilterPop"),
    clearFiltersBtn: $("libClearFiltersBtn"),
    popResetFiltersBtn: $("libPopResetFiltersBtn"),
    monthSel: $("libMonthSel"),
    daySel: $("libDaySel"),
    locSel: $("libLocSel"),
    camSel: $("libCamSel"),
    isoSel: $("libIsoSel"),
    marquee: $("libMarquee"),
    pickedSummary: $("libPickedSummary"),
    clearPicksBtn: $("libClearPicksBtn"),
    rejectedSummary: $("libRejectedSummary"),
    clearRejectsBtn: $("libClearRejectsBtn"),
    developPickedBtn: $("libDevelopPickedBtn"),
    lightbox: $("libLightbox"),
    lbPanel: $("libLbPanel"),
    lbName: $("libLbName"),
    lbSub: $("libLbSub"),
    lbLoading: $("libLbLoading"),
    lbWarn: $("libLbWarn"),
    lbStage: $("libLbStage"),
    lbImg: $("libLbImg"),
    lbZoom: $("libLbZoom"),
    lbOutBtn: $("libLbOutBtn"),
    lbInBtn: $("libLbInBtn"),
    lbFitBtn: $("libLbFitBtn"),
    lb100Btn: $("libLb100Btn"),
    lbPickBtn: $("libLbPickBtn"),
    lbRejBtn: $("libLbRejBtn"),
    lbCloseBtn: $("libLbCloseBtn"),
  };

  const SEL_KEY_PREFIX = "bromidelab_lib_sel_v1:";
  let hydratedSelPid = "";
  let warmAbort = null;
  let metaTimer = null;
  let tileRaf = 0;
  let resizeRaf = 0;
  let projectsReqSeq = 0;
  let projectsAbort = null;
  let projectsRetryTimer = null;
  let projectsInFlight = false;
  let cullBusyCount = 0;
  let lastFilterSig = "";
  let lastVisible = [];
  let lastBurstMap = new Map();
  let dirtyWhileHidden = false;

  function syncSizeSliderProgress(val) {
    const min = Number(els.sizeRange.min || 132);
    const max = Number(els.sizeRange.max || 300);
    const pct = max > min ? Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100)) : 0;
    els.sizeRange.style.setProperty("--slider-progress", `${pct}%`);
  }

  function setTileSize(val, { sync = false } = {}) {
    tileSize = Math.max(132, Math.min(300, val));
    const displaySize = Math.round(tileSize);
    els.sizeRange.value = String(displaySize);
    syncSizeSliderProgress(displaySize);
    if (sync) {
      if (tileRaf) {
        cancelAnimationFrame(tileRaf);
        tileRaf = 0;
      }
      els.gridWrap.style.setProperty("--lib-tile", `${displaySize}px`);
      return;
    }
    if (!tileRaf) {
      tileRaf = requestAnimationFrame(() => {
        tileRaf = 0;
        els.gridWrap.style.setProperty("--lib-tile", `${Math.round(tileSize)}px`);
      });
    }
  }
  syncSizeSliderProgress(tileSize);

  function scheduleWarmVisible(vis) {
    if (warmTimer) clearTimeout(warmTimer);
    warmTimer = setTimeout(() => {
      warmTimer = null;
      const reqPid = store.state.projectId;
      if (!reqPid || rootEl.hidden) return;
      const ids = [];
      for (let i = 0; i < vis.length && ids.length < 180; i++) {
        const p = vis[i];
        if (p && !p.quarantined && !p.urls?.thumb) ids.push(p.photo_id);
      }
      if (!ids.length) return;
      const sig = `${reqPid}:${ids.length}:${ids[0]}:${ids[ids.length - 1]}`;
      if (sig === lastWarmSig) return;
      lastWarmSig = sig;
      if (warmAbort) {
        try { warmAbort.abort(); } catch {}
      }
      warmAbort = new AbortController();
      void api.warmThumbWindow(ids, { maxJobs: Math.min(256, ids.length), signal: warmAbort.signal }).catch(() => {});
    }, 160);
  }

  function fillFilterSelects(photos, { force = false } = {}) {
    const sig = `${store.state.projectId}:${photos.length}:${monthFilter}`;
    if (!force && sig === lastFilterSig) return;
    lastFilterSig = sig;
    const fill = (sel, allText, vals, cur, fmt = (x) => x) => {
      const prev = cur;
      sel.innerHTML = "";
      const allOpt = document.createElement("option");
      allOpt.value = "";
      allOpt.textContent = allText;
      sel.appendChild(allOpt);
      for (const v of vals) {
        const opt = document.createElement("option");
        opt.value = v;
        opt.textContent = fmt(v);
        sel.appendChild(opt);
      }
      sel.value = vals.includes(prev) ? prev : "";
      return sel.value;
    };
    const mSet = new Set();
    const dSet = new Set();
    const lSet = new Set();
    const cSet = new Set();
    for (const p of photos) {
      const m = p.meta;
      if (!m) {
        lSet.add("No GPS");
        continue;
      }
      if (m.year_month) mSet.add(m.year_month);
      if (m.day && (!monthFilter || m.year_month === monthFilter)) dSet.add(m.day);
      lSet.add(m.location_label || "No GPS");
      if (m.camera) cSet.add(m.camera);
    }
    monthFilter = fill(els.monthSel, "All months", [...mSet].sort(), monthFilter, fmtMonth);
    dayFilter = fill(els.daySel, "All days", [...dSet].sort(), dayFilter, fmtDay);
    locFilter = fill(els.locSel, "All locations", [...lSet].sort(), locFilter);
    camFilter = fill(els.camSel, "All cameras", [...cSet].sort(), camFilter);
    const activeN = [monthFilter, dayFilter, locFilter, camFilter, isoFilter].filter(Boolean).length;
    els.filterBtn.textContent = activeN ? `Filters (${activeN})` : "Filters";
    if (els.clearFiltersBtn) els.clearFiltersBtn.hidden = activeN === 0;
  }

  function getVisible(photos) {
    const out = photos.filter((p) => {
      const c = cullOf(p);
      const es = exportStatusOf(p);
      if (statusFilter === "picked" && c !== "picked") return false;
      if (statusFilter === "rejected" && c !== "rejected") return false;
      if (statusFilter === "exported" && es === "none") return false;
      const m = p.meta || {};
      if (monthFilter && m.year_month !== monthFilter) return false;
      if (dayFilter && m.day !== dayFilter) return false;
      if (locFilter && (m.location_label || "No GPS") !== locFilter) return false;
      if (camFilter && m.camera !== camFilter) return false;
      if (isoFilter === "low" && !(Number(m.iso) > 0 && Number(m.iso) <= 400)) return false;
      if (isoFilter === "mid" && !(Number(m.iso) >= 500 && Number(m.iso) <= 2500)) return false;
      if (isoFilter === "high" && !(Number(m.iso) >= 3200)) return false;
      return true;
    });
    out.sort((a, b) => {
      if (sortBy === "name") return String(a.name).localeCompare(String(b.name));
      const ta = Number(a.meta?.capture_epoch || 0);
      const tb = Number(b.meta?.capture_epoch || 0);
      if (ta !== tb) return sortBy === "time_desc" ? tb - ta : ta - tb;
      return String(a.name).localeCompare(String(b.name));
    });
    return out;
  }

  function buildEntries(vis) {
    const burstMap = new Map();
    for (const p of vis) {
      if (!p.burst_id) continue;
      let arr = burstMap.get(p.burst_id);
      if (!arr) {
        arr = [];
        burstMap.set(p.burst_id, arr);
      }
      arr.push(p);
    }
    lastBurstMap = burstMap;
    const seen = new Set();
    const out = [];
    for (const p of vis) {
      if (!p.burst_id) {
        out.push({ type: "single", lead: p, members: [p] });
        continue;
      }
      if (seen.has(p.burst_id)) continue;
      seen.add(p.burst_id);
      const members = burstMap.get(p.burst_id) || [p];
      if (members.length <= 1) {
        out.push({ type: "single", lead: members[0], members });
        continue;
      }
      const lead = members.find((x) => cullOf(x) === "picked") || members[0];
      out.push({ type: "burst", burstId: p.burst_id, expanded: expandedBursts.has(p.burst_id), lead, members });
    }
    return out;
  }

  function makeCard(p, { burstMembers = null, flatOrder = [] } = {}) {
    const isStack = Boolean(burstMembers && burstMembers.length > 1);
    const allStackSelected = isStack && burstMembers.every((m) => selected.has(m.photo_id));
    const cull = cullOf(p);
    const expSt = exportStatusOf(p);
    const card = document.createElement("article");
    card.className = `lib-card${isStack ? " is-stack" : ""}${selected.has(p.photo_id) || allStackSelected ? " selected" : ""}${cull === "picked" ? " picked" : ""}${cull === "rejected" ? " rejected" : ""}`;
    card.dataset.photoId = p.photo_id;
    if (isStack && p.burst_id) card.dataset.burstId = p.burst_id;

    const thumb = document.createElement("div");
    thumb.className = "lib-thumb";
    const img = document.createElement("img");
    img.loading = "lazy";
    img.decoding = "async";
    img.draggable = false;
    img.alt = p.name;
    img.src = api.resolvePhotoUrl(p, "thumb");
    thumb.appendChild(img);

    const topBadges = document.createElement("div");
    topBadges.className = "lib-top-badges";
    const tl = document.createElement("div");
    tl.className = "lib-tl";
    const tr = document.createElement("div");
    tr.className = "lib-tr";
    if (isEditedOf(p)) {
      const b = document.createElement("span");
      b.className = "lib-bdg edit";
      b.textContent = "EDIT";
      tr.appendChild(b);
    }
    if (expSt === "exported" || expSt === "stale") {
      const b = document.createElement("span");
      b.className = `lib-bdg ${expSt === "stale" ? "stale" : "exp"}`;
      b.textContent = expSt === "stale" ? "STALE" : "EXPORTED";
      tr.appendChild(b);
    }
    topBadges.append(tl, tr);
    thumb.appendChild(topBadges);
    thumb.appendChild(
      makeHoverActs(p, {
        compact: false,
        stackMembers: isStack ? burstMembers : null,
        showCull: statusFilter !== "exported",
        showPreview: !isStack,
      })
    );
    card.appendChild(thumb);
    applyCardCullState(card, p, isStack ? burstMembers : null);

    const meta = document.createElement("div");
    meta.className = "lib-meta";
    if (isStack) {
      // Collapsed burst card displays stack info and a larger bottom Expand button.
      const times = burstMembers.map((x) => (x.meta?.capture_iso ? String(x.meta.capture_iso).slice(11, 16) : "")).filter(Boolean).sort();
      const timeStr = times.length ? times[0] : "";
      const pickedCnt = burstMembers.filter((x) => cullOf(x) === "picked").length;
      const subParts = [timeStr].filter(Boolean);

      const mRow = document.createElement("div");
      mRow.className = "lib-meta-row lib-stack-meta-row";
      const lblEl = document.createElement("span");
      lblEl.className = "lib-stack-title";
      lblEl.textContent = `Burst · ${burstMembers.length}`;
      mRow.appendChild(lblEl);
      if (pickedCnt > 0) {
        const pkEl = document.createElement("span");
        pkEl.className = "lib-stack-picked";
        pkEl.textContent = `${pickedCnt}p`;
        pkEl.title = `${pickedCnt} picked in stack`;
        mRow.appendChild(pkEl);
      }
      const subRow = document.createElement("div");
      subRow.className = "lib-meta-row lib-stack-sub-row";
      const subEl = document.createElement("span");
      subEl.className = "lib-meta-sub";
      subEl.textContent = subParts.join(" · ") || `${burstMembers.length} shots`;
      const expBtn = document.createElement("button");
      expBtn.type = "button";
      expBtn.className = "lib-stack-expand-btn";
      expBtn.textContent = "▸ Expand";
      expBtn.addEventListener("pointerdown", (ev) => ev.stopPropagation());
      expBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        toggleBurstInPlace(p.burst_id, card);
      });
      subRow.append(subEl, expBtn);
      meta.append(mRow, subRow);
    } else {
      const [stem, ext] = splitFilename(p.name);
      const stockId = p.state?.edits?.stock_id || "neutral";
      const stockObj = store.stockById(stockId);
      const stockLbl = stockShortName(stockObj?.display_name || "Camera Neutral");
      const m = p.meta || {};
      const timePart = m.capture_iso ? String(m.capture_iso).slice(11, 16) : "";
      const subParts = [];
      if (timePart) subParts.push(timePart);
      if (m.iso) subParts.push(`ISO ${m.iso}`);
      if (m.location_label) subParts.push(m.location_label);

      const mRow = document.createElement("div");
      mRow.className = "lib-meta-row";
      const fnEl = document.createElement("span");
      fnEl.className = "lib-fname";
      fnEl.title = p.name;
      const tailLen = stem.length > 5 ? 4 : 0;
      const stemEl = document.createElement("span");
      stemEl.className = "lib-fname-head";
      stemEl.textContent = tailLen ? stem.slice(0, -tailLen) : stem;
      fnEl.appendChild(stemEl);
      if (tailLen) {
        const tailEl = document.createElement("span");
        tailEl.className = "lib-fname-tail";
        tailEl.textContent = stem.slice(-tailLen);
        fnEl.appendChild(tailEl);
      }
      if (ext) {
        const extEl = document.createElement("span");
        extEl.className = "lib-ext";
        extEl.textContent = ext;
        fnEl.appendChild(extEl);
      }
      const mrEl = document.createElement("span");
      mrEl.className = "lib-meta-r";
      mrEl.dataset.stock = stockId;
      mrEl.textContent = stockLbl;
      mRow.append(fnEl, mrEl);
      const subEl = document.createElement("div");
      subEl.className = "lib-meta-sub";
      subEl.textContent = subParts.join(" · ") || (m.camera || "EXIF pending…");
      meta.append(mRow, subEl);
    }
    card.appendChild(meta);

    card.addEventListener("click", (ev) => {
      if (ev.target.closest(".lib-stack-expand-btn, .lib-hover-acts")) return;
      if (ev.shiftKey && lastClickId && flatOrder.length) {
        const a = flatOrder.indexOf(lastClickId);
        const b = flatOrder.indexOf(p.photo_id);
        if (a >= 0 && b >= 0) {
          const [lo, hi] = a < b ? [a, b] : [b, a];
          if (!ev.metaKey && !ev.ctrlKey) selected.clear();
          for (let i = lo; i <= hi; i++) selected.add(flatOrder[i]);
        } else {
          selected = new Set([p.photo_id]);
          lastClickId = p.photo_id;
        }
      } else if (ev.metaKey || ev.ctrlKey) {
        if (isStack) {
          const everySel = burstMembers.every((m) => selected.has(m.photo_id));
          if (everySel) {
            for (const m of burstMembers) selected.delete(m.photo_id);
          } else {
            for (const m of burstMembers) selected.add(m.photo_id);
          }
        } else {
          if (selected.has(p.photo_id)) selected.delete(p.photo_id);
          else selected.add(p.photo_id);
        }
        lastClickId = p.photo_id;
      } else {
        selected = new Set([p.photo_id]);
        lastClickId = p.photo_id;
      }
      syncSelectionUI();
    });

    card.addEventListener("dblclick", (ev) => {
      if (ev.target.closest(".lib-stack-expand-btn, .lib-hover-acts")) return;
      if (isStack) {
        selected = new Set(burstMembers.map((m) => m.photo_id));
        lastClickId = p.photo_id;
        syncSelectionUI();
      } else if (statusFilter !== "exported") {
        const next = cullOf(p) === "picked" ? "unflagged" : "picked";
        void runBatchCull([p.photo_id], next);
      }
    });

    return card;
  }

  function saveSelection() {
    const pid = store.state.projectId;
    if (!pid || hydratedSelPid !== pid) return;
    try {
      const key = `${SEL_KEY_PREFIX}${pid}`;
      if (selected.size === 0) localStorage.removeItem(key);
      else localStorage.setItem(key, JSON.stringify([...selected]));
    } catch {}
  }

  function loadSelectionForProject(pid) {
    hydratedSelPid = pid;
    try {
      const raw = localStorage.getItem(`${SEL_KEY_PREFIX}${pid}`);
      if (!raw) {
        selected = new Set();
        lastClickId = null;
        return;
      }
      const arr = JSON.parse(raw);
      if (!Array.isArray(arr)) {
        selected = new Set();
        lastClickId = null;
        return;
      }
      const valid = store.state.photosComplete === false
        ? arr.filter((id) => typeof id === "string")
        : arr.filter((id) => typeof id === "string" && store.photoById(id));
      selected = new Set(valid);
      lastClickId = valid[0] || null;
      if (store.state.photosComplete !== false && valid.length !== arr.length) saveSelection();
    } catch {
      selected = new Set();
      lastClickId = null;
    }
  }

  const _numFmt = new Intl.NumberFormat("en-US");
  const _addedFmt = new Intl.DateTimeFormat("en-US", { month: "short", day: "numeric", year: "numeric" });
  const fmtAddedDate = (ts) => {
    const n = Number(ts);
    if (!Number.isFinite(n) || n <= 0) return "";
    const d = new Date(n * 1000);
    return Number.isNaN(d.getTime()) ? "" : `Added ${_addedFmt.format(d)}`;
  };

  let confirmDlg = null;
  let confirmTitleEl = null;
  let confirmMsgEl = null;
  let confirmCancelBtn = null;
  let confirmOkBtn = null;
  let confirmResolve = null;

  function ensureConfirmDialog() {
    if (confirmDlg) return confirmDlg;
    const dlg = document.createElement("dialog");
    dlg.className = "lib-confirm-dialog";
    dlg.setAttribute("closedby", "any");
    dlg.innerHTML = `
      <div class="dlg-card">
        <h1 class="lib-confirm-title"></h1>
        <p class="dlg-sub lib-confirm-msg"></p>
        <div class="dlg-actions">
          <button type="button" class="btn btn-sm lib-confirm-cancel">Cancel</button>
          <button type="button" class="btn btn-sm lib-confirm-ok">Confirm</button>
        </div>
      </div>
    `;
    confirmTitleEl = dlg.querySelector(".lib-confirm-title");
    confirmMsgEl = dlg.querySelector(".lib-confirm-msg");
    confirmCancelBtn = dlg.querySelector(".lib-confirm-cancel");
    confirmOkBtn = dlg.querySelector(".lib-confirm-ok");
    confirmCancelBtn.addEventListener("click", () => dlg.close(""));
    confirmOkBtn.addEventListener("click", () => dlg.close("confirm"));
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      dlg.addEventListener("click", (ev) => {
        if (ev.target === dlg) dlg.close("");
      });
    }
    dlg.addEventListener("close", () => {
      const resolve = confirmResolve;
      confirmResolve = null;
      resolve?.(dlg.returnValue === "confirm");
    });
    rootEl.appendChild(dlg);
    confirmDlg = dlg;
    return dlg;
  }

  function confirmAction({ title, message, confirmLabel = "Confirm", cancelLabel = "Cancel", danger = false }) {
    const dlg = ensureConfirmDialog();
    if (confirmResolve) {
      const prev = confirmResolve;
      confirmResolve = null;
      prev(false);
    }
    confirmTitleEl.textContent = title;
    confirmMsgEl.textContent = message;
    confirmCancelBtn.textContent = cancelLabel;
    confirmOkBtn.textContent = confirmLabel;
    confirmOkBtn.className = `btn btn-sm ${danger ? "btn-danger" : "btn-primary"} lib-confirm-ok`;
    dlg.returnValue = "";
    return new Promise((resolve) => {
      confirmResolve = resolve;
      if (typeof dlg.showModal === "function") dlg.showModal();
      else resolve(false);
    });
  }

  function renderSidebar() {
    const activePid = store.state.projectId;
    let activeCounts = null;
    if (activePid && store.state.hasActiveProject) {
      if (store.state.photosComplete !== false) {
        let pk = 0, rj = 0, ex = 0;
        for (const ph of store.state.photos || []) {
          const c = cullOf(ph);
          if (c === "picked") pk++;
          else if (c === "rejected") rj++;
          const es = exportStatusOf(ph);
          if (es === "exported" || es === "stale") ex++;
        }
        activeCounts = { picked: pk, rejected: rj, expTotal: ex };
      } else if (store.state.tally) {
        activeCounts = {
          picked: Number(store.state.tally.picked ?? 0),
          rejected: Number(store.state.tally.rejected ?? 0),
          expTotal: Number(store.state.tally.exported ?? 0) + Number(store.state.tally.stale ?? 0),
        };
      }
    }

    const existing = new Map();
    for (const child of els.projList.children) {
      if (child.dataset?.pid) existing.set(child.dataset.pid, child);
    }
    const kept = new Set();

    const setStatItem = (el, count, label, cls) => {
      const nextCls = `lib-proj-stat-item${count > 0 ? ` ${cls}` : ""}`;
      if (el.className !== nextCls) el.className = nextCls;
      const nextTxt = `${_numFmt.format(count)} ${label}`;
      if (el.textContent !== nextTxt) el.textContent = nextTxt;
    };

    for (let i = 0; i < projects.length; i++) {
      const proj = projects[i];
      const pid = proj.project_id;
      kept.add(pid);
      let card = existing.get(pid);
      if (!card) {
        card = document.createElement("div");
        card.setAttribute("role", "button");
        card.tabIndex = 0;
        card.dataset.pid = pid;

        const top = document.createElement("div");
        top.className = "lib-proj-top";
        const thumb = document.createElement("div");
        thumb.className = "lib-proj-thumb";
        const info = document.createElement("div");
        info.className = "lib-proj-info";
        const nameRow = document.createElement("div");
        nameRow.className = "lib-proj-name-row";
        const nm = document.createElement("div");
        nm.className = "lib-proj-name";
        nameRow.append(nm);
        const meta = document.createElement("div");
        meta.className = "lib-proj-meta";
        const addedEl = document.createElement("div");
        addedEl.className = "lib-proj-added";
        info.append(nameRow, meta, addedEl);
        top.append(thumb, info);

        const statsLine = document.createElement("div");
        statsLine.className = "lib-proj-stats-line";
        const pickEl = document.createElement("span");
        const dot1 = document.createElement("span");
        dot1.className = "lib-proj-stat-dot";
        dot1.textContent = "·";
        const rejEl = document.createElement("span");
        const dot2 = document.createElement("span");
        dot2.className = "lib-proj-stat-dot";
        dot2.textContent = "·";
        const expEl = document.createElement("span");
        statsLine.append(pickEl, dot1, rejEl, dot2, expEl);

        const rmBtn = document.createElement("button");
        rmBtn.type = "button";
        rmBtn.className = "lib-proj-remove";
        rmBtn.textContent = "×";
        rmBtn.title = "Remove project from list (files stay on disk)";
        rmBtn.addEventListener("click", async (ev) => {
          ev.stopPropagation();
          const cur = card._proj;
          if (!cur) return;
          const projLabel = cur.name || cur.path;
          const ok = await confirmAction({
            title: "Remove Project",
            message: `Remove ${projLabel} from BromideLab? Files stay on disk.`,
            confirmLabel: "Remove",
            danger: true,
          });
          if (!ok) return;
          rmBtn.disabled = true;
          try {
            const res = await api.removeProject(cur.path, store.state.sessionToken);
            try { localStorage.removeItem(`${SEL_KEY_PREFIX}${cur.project_id}`); } catch {}
            projects = Array.isArray(res?.projects)
              ? res.projects
              : projects.filter((x) => x.project_id !== cur.project_id);
            if (res?.cleared_active || cur.project_id === store.state.projectId) {
              resetViewState();
              onProjectRemoved?.(cur.project_id, res);
            } else {
              renderSidebar();
            }
          } catch (err) {
            rmBtn.disabled = false;
            onError?.("Remove Project Failed", err.message);
          }
        });

        card.append(top, statsLine, rmBtn);
        card.addEventListener("click", (ev) => {
          if (ev.target.closest(".lib-proj-remove")) return;
          const cur = card._proj;
          if (!cur || cur.project_id === store.state.projectId) return;
          if (!cur.exists) {
            onError?.("Project Offline", `Folder not found: ${cur.path}`);
            return;
          }
          try { localStorage.removeItem(`${SEL_KEY_PREFIX}${cur.project_id}`); } catch {}
          resetViewState();
          hydratedSelPid = cur.project_id;
          onOpenProject?.(cur.path);
        });
        card._refs = { thumb, nm, meta, addedEl, pickEl, rejEl, expEl, rmBtn };
      }

      card._proj = proj;
      const { thumb, nm, meta, addedEl, pickEl, rejEl, expEl, rmBtn } = card._refs;
      const offCount = Number(proj.offline_count || 0);
      const isActiveProj = pid === activePid;
      const isOffline = offCount > 0 || !proj.exists;
      card.classList.toggle("lib-proj-card", true);
      card.classList.toggle("active", isActiveProj);
      card.classList.toggle("offline", isOffline);

      const tally = proj.tally || {};
      const total = Number(tally.total ?? proj.total_count ?? 0);
      const picked = isActiveProj && activeCounts ? activeCounts.picked : Number(tally.picked ?? 0);
      const rejected = isActiveProj && activeCounts ? activeCounts.rejected : Number(tally.rejected ?? 0);
      const exported = Number(tally.exported ?? 0);
      const stale = Number(tally.stale ?? 0);
      const rawCount = Number(proj.raw_count ?? 0);
      const otherCount = Number(proj.other_count ?? 0);

      // Reuse cover <img> node in-place so selecting/updating a project never flickers.
      const nextCoverSrc = proj.exists && proj.cover_name ? api.projectThumbUrl(proj.path, proj.cover_name) : "";
      if (thumb.dataset.coverSrc !== nextCoverSrc) {
        thumb.dataset.coverSrc = nextCoverSrc;
        if (nextCoverSrc) {
          let img = thumb.querySelector("img");
          if (!img) {
            thumb.textContent = "";
            img = document.createElement("img");
            img.loading = "eager";
            img.alt = "";
            img.onerror = () => {
              if (thumb.dataset.coverSrc === nextCoverSrc) {
                img.remove();
                thumb.textContent = ((card._proj?.name) || "P").slice(0, 1).toUpperCase();
              }
            };
            thumb.appendChild(img);
          }
          img.src = nextCoverSrc;
        } else {
          thumb.innerHTML = "";
          thumb.textContent = (proj.name || "P").slice(0, 1).toUpperCase();
        }
      }

      const labelText = proj.name || proj.path;
      if (nm.textContent !== labelText) {
        nm.textContent = labelText;
        nm.title = labelText;
        rmBtn.setAttribute("aria-label", `Remove project ${labelText}`);
      }

      const totalFmt = _numFmt.format(total);
      const expTotal = isActiveProj && activeCounts ? activeCounts.expTotal : (exported + stale);
      const fmtText = rawCount > 0 && otherCount > 0
        ? `${_numFmt.format(rawCount)} RAW · ${_numFmt.format(otherCount)} img`
        : rawCount > 0
          ? `${_numFmt.format(rawCount)} RAW`
          : otherCount > 0
            ? `${_numFmt.format(otherCount)} img`
            : "";
      const metaText = [`${totalFmt} frames`, !proj.exists ? "offline" : ""].filter(Boolean).join(" · ");
      if (meta.textContent !== metaText) meta.textContent = metaText;
      if (fmtText && meta.title !== fmtText) meta.title = fmtText;
      else if (!fmtText && meta.title) meta.removeAttribute("title");

      const addedText = fmtAddedDate(proj.added_at);
      addedEl.hidden = !addedText;
      if (addedEl.textContent !== addedText) addedEl.textContent = addedText;

      setStatItem(pickEl, picked, "picked", "is-pick");
      setStatItem(rejEl, rejected, "rejected", "is-rej");
      setStatItem(expEl, expTotal, "exported", "is-exp");

      const refNode = els.projList.children[i] || null;
      if (refNode !== card) els.projList.insertBefore(card, refNode);
    }

    for (const [pid, el] of existing) {
      if (!kept.has(pid)) el.remove();
    }
  }

  const GRID_PAGE = 120;
  let renderedEntryCount = 0;
  let activeGroups = [];
  let activeFlatOrder = [];
  let moreRowEl = null;

  function rebuildFlatOrderInPlace() {
    activeFlatOrder.length = 0;
    for (const item of activeGroups) {
      const en = item.en;
      if (en.type === "burst" && en.expanded) {
        for (const m of en.members) activeFlatOrder.push(m.photo_id);
      } else {
        activeFlatOrder.push(en.lead.photo_id);
      }
    }
  }

  function toggleBurstInPlace(burstId, currentEl) {
    if (!burstId) return;
    const item = activeGroups.find((it) => it.en.type === "burst" && it.en.burstId === burstId);
    if (!item || !currentEl || !currentEl.isConnected) {
      if (expandedBursts.has(burstId)) expandedBursts.delete(burstId);
      else expandedBursts.add(burstId);
      render();
      return;
    }

    const wrap = els.gridWrap;
    const wrapRect = wrap.getBoundingClientRect();
    const prevTop = currentEl.getBoundingClientRect().top;
    const prevOffset = prevTop - wrapRect.top;
    const expanding = !expandedBursts.has(burstId);
    const wasScrolledPastTop = !expanding && prevOffset < -8;

    if (expanding) expandedBursts.add(burstId);
    else expandedBursts.delete(burstId);
    item.en.expanded = expanding;
    rebuildFlatOrderInPlace();

    const nextEl = expanding
      ? renderBurstBand(item.en, activeFlatOrder)
      : makeCard(item.en.lead, { burstMembers: item.en.members, flatOrder: activeFlatOrder });

    currentEl.replaceWith(nextEl);

    // Anchor scroll to the toggled burst so surrounding frames do not jump,
    // and bring collapsed stack card back into view if collapsing from deep inside.
    const nextTop = nextEl.getBoundingClientRect().top;
    if (wasScrolledPastTop) {
      wrap.scrollTop = Math.max(0, wrap.scrollTop + (nextTop - wrapRect.top) - 14);
    } else {
      wrap.scrollTop = Math.max(0, wrap.scrollTop + (nextTop - wrapRect.top) - prevOffset);
    }

    if (
      renderedEntryCount < activeGroups.length &&
      wrap.scrollTop + wrap.clientHeight + 600 >= wrap.scrollHeight
    ) {
      appendMoreGridEntries();
    }
    syncSelectionUI();
    scheduleWarmVisible(lastVisible);
  }

  function renderBurstBand(en, flatOrder) {
    const band = document.createElement("div");
    band.className = "lib-burst-band";
    band.dataset.burstId = en.burstId;
    const allSel = en.members.every((m) => selected.has(m.photo_id));
    const bHead = document.createElement("div");
    bHead.className = "lib-burst-head";
    const title = document.createElement("span");
    const cam = en.lead.meta?.camera || "";
    const tm = en.lead.meta?.capture_iso ? String(en.lead.meta.capture_iso).slice(11, 16) : "";
    title.textContent = `Burst · ${en.members.length} shots `;
    const subStr = [cam, tm].filter(Boolean).join(" · ");
    if (subStr) {
      const subSpan = document.createElement("span");
      subSpan.className = "sub";
      subSpan.textContent = subStr;
      title.appendChild(subSpan);
    }
    const tools = document.createElement("div");
    tools.className = "lib-burst-tools";
    const selStackBtn = document.createElement("button");
    selStackBtn.type = "button";
    selStackBtn.className = "btn btn-xs";
    selStackBtn.textContent = allSel ? "Stack Selected" : "Select Stack";
    selStackBtn.onclick = () => {
      selected = new Set(en.members.map((m) => m.photo_id));
      lastClickId = en.members[0].photo_id;
      selStackBtn.textContent = "Stack Selected";
      syncSelectionUI();
    };
    const colBtn = document.createElement("button");
    colBtn.type = "button";
    colBtn.className = "btn btn-xs";
    colBtn.textContent = "▾ Collapse";
    colBtn.onclick = () => {
      toggleBurstInPlace(en.burstId, band);
    };
    tools.append(selStackBtn, colBtn);
    bHead.append(title, tools);

    const bGrid = document.createElement("div");
    bGrid.className = "lib-burst-grid";
    let shown = 0;
    const appendChunk = () => {
      const frag = document.createDocumentFragment();
      const end = Math.min(en.members.length, shown + GRID_PAGE);
      for (; shown < end; shown++) {
        frag.appendChild(makeCard(en.members[shown], { flatOrder }));
      }
      bGrid.appendChild(frag);
      const oldMore = band.querySelector(".lib-more-row");
      if (oldMore) oldMore.remove();
      if (shown < en.members.length) {
        const mr = document.createElement("div");
        mr.className = "lib-more-row";
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn btn-xs";
        btn.textContent = `Show more (${en.members.length - shown} left)`;
        btn.onclick = appendChunk;
        mr.appendChild(btn);
        band.appendChild(mr);
      }
    };
    band.append(bHead, bGrid);
    appendChunk();
    return band;
  }

  function appendMoreGridEntries() {
    if (moreRowEl) {
      moreRowEl.remove();
      moreRowEl = null;
    }
    const flatEntries = activeGroups;
    if (renderedEntryCount >= flatEntries.length) return;
    const end = Math.min(flatEntries.length, renderedEntryCount + GRID_PAGE);
    const frag = document.createDocumentFragment();
    let curGroupKey = els.gridWrap.dataset.lastGroupKey || "";
    let curGrid = curGroupKey ? els.gridWrap.querySelector(`.lib-grid[data-gkey="${CSS.escape(curGroupKey)}"]`) : null;
    for (let i = renderedEntryCount; i < end; i++) {
      const item = flatEntries[i];
      if (item.gKey !== curGroupKey || !curGrid) {
        curGroupKey = item.gKey;
        const isCollapsed = item.gKey !== "__all__" && collapsedGroups.has(item.gKey);
        if (item.gKey !== "__all__") {
          const gKey = item.gKey;
          const hd = document.createElement("button");
          hd.type = "button";
          hd.className = "lib-group-head";
          hd.dataset.gkey = gKey;
          hd.setAttribute("aria-expanded", String(!isCollapsed));
          const leftWrap = document.createElement("span");
          leftWrap.className = "lib-gh-left";
          const chev = document.createElement("span");
          chev.className = "lib-gh-chev";
          chev.setAttribute("aria-hidden", "true");
          chev.textContent = isCollapsed ? "▸" : "▾";
          const lbl = document.createElement("span");
          lbl.className = "lib-gh-label";
          lbl.textContent = item.gLabel;
          const cnt = document.createElement("span");
          cnt.className = "lib-gh-count";
          cnt.textContent = String(item.gCount);
          leftWrap.append(chev, lbl, cnt);
          const right = document.createElement("span");
          right.className = "loc";
          right.textContent = item.gLocs;
          hd.append(leftWrap, right);
          hd.addEventListener("click", () => {
            const nowCollapsed = !collapsedGroups.has(gKey);
            if (nowCollapsed) collapsedGroups.add(gKey);
            else collapsedGroups.delete(gKey);
            hd.setAttribute("aria-expanded", String(!nowCollapsed));
            chev.textContent = nowCollapsed ? "▸" : "▾";
            const gEl = els.gridWrap.querySelector(`.lib-grid[data-gkey="${CSS.escape(gKey)}"]`);
            if (gEl) gEl.hidden = nowCollapsed;
            if (renderedEntryCount < activeGroups.length && els.gridWrap.scrollTop + els.gridWrap.clientHeight + 600 >= els.gridWrap.scrollHeight) {
              appendMoreGridEntries();
            }
          });
          frag.appendChild(hd);
        }
        curGrid = document.createElement("div");
        curGrid.className = "lib-grid";
        curGrid.dataset.gkey = curGroupKey;
        if (isCollapsed) curGrid.hidden = true;
        frag.appendChild(curGrid);
      }
      const en = item.en;
      if (en.type === "burst" && en.expanded) {
        curGrid.appendChild(renderBurstBand(en, activeFlatOrder));
      } else {
        curGrid.appendChild(makeCard(en.lead, { burstMembers: en.type === "burst" ? en.members : null, flatOrder: activeFlatOrder }));
      }
    }
    renderedEntryCount = end;
    els.gridWrap.dataset.lastGroupKey = curGroupKey;
    els.gridWrap.appendChild(frag);
    if (renderedEntryCount < flatEntries.length) {
      moreRowEl = document.createElement("div");
      moreRowEl.className = "lib-more-row";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-xs";
      btn.textContent = `Show more (${flatEntries.length - renderedEntryCount} stacks/frames left)`;
      btn.onclick = appendMoreGridEntries;
      moreRowEl.appendChild(btn);
      els.gridWrap.appendChild(moreRowEl);
    }
  }

  function renderGrid(vis) {
    els.gridWrap.innerHTML = "";
    delete els.gridWrap.dataset.lastGroupKey;
    moreRowEl = null;
    renderedEntryCount = 0;
    const entries = buildEntries(vis);
    if (!entries.length) {
      activeGroups = [];
      activeFlatOrder = [];
      els.gridWrap.innerHTML = `<div class="lib-empty">${store.state.hasActiveProject ? "No photos match current filters." : "Open or add a project folder to begin."}</div>`;
      return;
    }

    const flatOrder = [];
    for (const en of entries) {
      if (en.type === "burst" && en.expanded) {
        for (const m of en.members) flatOrder.push(m.photo_id);
      } else {
        flatOrder.push(en.lead.photo_id);
      }
    }
    activeFlatOrder = flatOrder;

    const groups = new Map();
    for (const en of entries) {
      const m = en.lead.meta || {};
      const key =
        groupBy === "day" ? (m.day || "Unknown Date") :
        groupBy === "month" ? (m.year_month || "Unknown Month") :
        "__all__";
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(en);
    }

    const flattened = [];
    for (const [key, arr] of groups.entries()) {
      const count = arr.reduce((s, e) => s + e.members.length, 0);
      const label =
        key === "__all__" ? "" :
        key.startsWith("Unknown") ? key :
        groupBy === "day" ? fmtDay(key) : fmtMonth(key);
      const gLocs = key === "__all__" ? "" : [...new Set(arr.map((e) => e.lead.meta?.location_label).filter(Boolean))].slice(0, 3).join(" · ");
      for (const en of arr) {
        flattened.push({ gKey: key, gLabel: label, gCount: count, gLocs, en });
      }
    }
    activeGroups = flattened;
    appendMoreGridEntries();
    scheduleWarmVisible(vis);
  }

  async function revealInFinder(payload, btn = null) {
    if (btn) btn.disabled = true;
    try {
      if (typeof api.revealItem !== "function") {
        throw new Error("Reveal in Finder is unavailable.");
      }
      await api.revealItem(payload);
    } catch (err) {
      onError?.("Reveal Failed", err?.message || String(err));
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function makeRevealBtn(label, payload, title = "Reveal in Finder") {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn btn-xs lib-reveal-btn";
    b.textContent = label;
    b.title = title;
    b.addEventListener("click", (ev) => {
      ev.stopPropagation();
      void revealInFinder(payload, b);
    });
    return b;
  }

  // Static randomized deck cache per projectId (re-picks only on project change/open).
  let projDeckPid = "";
  let projDeckIds = [];
  function pickRandomDeckPhotos(photos, pid, count = 4) {
    if (!Array.isArray(photos) || !photos.length) return [];
    if (projDeckPid !== pid || !projDeckIds.length) {
      projDeckPid = pid;
      const pool = photos.slice();
      for (let i = pool.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        const tmp = pool[i];
        pool[i] = pool[j];
        pool[j] = tmp;
      }
      projDeckIds = pool.slice(0, count).map((x) => x.photo_id);
    }
    const picked = projDeckIds.map((id) => photos.find((x) => x.photo_id === id)).filter(Boolean);
    return picked.length ? picked : photos.slice(0, count);
  }
  function renderStaticDeck(deckEl, items, fallbackText = "") {
    if (!deckEl) return;
    const sig = items.map((x) => x.photo_id).join(",");
    if (sig && deckEl.dataset.sig === sig && deckEl.querySelectorAll(".lib-deck-card").length === items.length) {
      return;
    }
    deckEl.dataset.sig = sig;
    deckEl.innerHTML = "";
    if (!items.length) {
      const fb = document.createElement("div");
      fb.className = "lib-insp-proj-fallback";
      fb.textContent = fallbackText;
      deckEl.appendChild(fb);
      return;
    }
    for (let i = items.length - 1; i >= 0; i--) {
      const bm = items[i];
      const cardEl = document.createElement("div");
      cardEl.className = `lib-deck-card is-layer-${i}`;
      const img = document.createElement("img");
      img.loading = "eager";
      img.decoding = "async";
      img.alt = "";
      img.draggable = false;
      const tb = api.resolvePhotoUrl(bm, "thumb");
      img.src = tb || api.resolvePhotoUrl(bm, "switching");
      cardEl.appendChild(img);
      deckEl.appendChild(cardEl);
    }
  }

  function renderInspector(visPhotos) {
    if (!showInspector) return;
    const selPhotos = visPhotos.filter((p) => selected.has(p.photo_id));
    if (!selPhotos.length) {
      const allPhotos = store.state.photos || [];
      if (!store.state.hasActiveProject) {
        els.inspector.innerHTML = `<div class="lib-rail-head"><span>Project</span></div><div class="lib-insp-body lib-insp-note-lg">Open a project folder to inspect.</div>`;
        return;
      }
      let pickedN = 0, rejN = 0, editN = 0, expUpToDateN = 0, staleN = 0, remPickN = 0, markedN = 0, rawN = 0;
      const days = new Set(), cams = new Set(), locs = new Set();
      for (const ph of allPhotos) {
        const c = cullOf(ph);
        const es = exportStatusOf(ph);
        if (c === "picked") pickedN++;
        else if (c === "rejected") rejN++;
        if (isEditedOf(ph)) editN++;
        if (es === "exported") expUpToDateN++;
        else if (es === "stale") staleN++;
        else if (c === "picked") remPickN++;
        if (c === "picked" && ph?.state?.marked_for_export) markedN++;
        if (ph.is_raw) rawN++;
        const pm = ph.meta;
        if (pm?.day) days.add(pm.day);
        if (pm?.camera) cams.add(pm.camera);
        if (pm?.location_label) locs.add(pm.location_label);
      }
      const activeProj = projects.find((x) => x.project_id === store.state.projectId) || null;
      const srvTally = store.state.photosComplete === false ? (store.state.tally || activeProj?.tally || null) : null;
      if (srvTally) {
        pickedN = Number(srvTally.picked ?? pickedN);
        rejN = Number(srvTally.rejected ?? rejN);
        editN = Number(srvTally.edited ?? editN);
        expUpToDateN = Number(srvTally.exported ?? expUpToDateN);
        staleN = Number(srvTally.stale ?? staleN);
        remPickN = Math.max(0, pickedN - (expUpToDateN + staleN));
      }
      const expTotalN = expUpToDateN + staleN;
      const otherN = Math.max(0, allPhotos.length - rawN);
      const sortedDays = [...days].sort();
      const dateStr = sortedDays.length > 1
        ? `${fmtDay(sortedDays[0])} – ${fmtDay(sortedDays[sortedDays.length - 1])}`
        : sortedDays.length === 1 ? fmtDay(sortedDays[0]) : "—";
      const totalLabel = store.state.photosComplete === false && srvTally?.total
        ? `${_numFmt.format(allPhotos.length)} / ${_numFmt.format(srvTally.total)}`
        : _numFmt.format(allPhotos.length);
      const hasMixedFormats = rawN > 0 && otherN > 0;
      const fmtLine = hasMixedFormats
        ? `${_numFmt.format(rawN)} RAW · ${_numFmt.format(otherN)} other`
        : rawN > 0 ? `${_numFmt.format(rawN)} RAW` : otherN > 0 ? `${_numFmt.format(otherN)} img` : "0 files";
      const denom = Math.max(1, Number(srvTally?.total ?? allPhotos.length));
      const expPctRaw = (expUpToDateN / denom) * 100;
      const stalePctRaw = (staleN / denom) * 100;
      const pickPctRaw = (remPickN / denom) * 100;
      const projName = store.state.projectName || "Project";
      const curPid = store.state.projectId || projName;
      const existingDeck = els.inspector.querySelector("#libProjInspDeck");
      const reuseShell = Boolean(existingDeck && existingDeck.dataset.pid === curPid);

      if (!reuseShell) {
        els.inspector.innerHTML = `
          <div class="lib-rail-head"><span>Project</span><span id="libProjInspHeadAct"></span></div>
          <div class="lib-insp-body">
            <div class="lib-insp-deck" id="libProjInspDeck" aria-hidden="true"></div>
            <div class="lib-insp-deck-head">
              <strong class="lib-insp-deck-proj-title" id="libProjInspName"></strong>
              <span class="lib-insp-deck-sub" id="libProjInspSub"></span>
            </div>

            <div class="lib-insp-card lib-insp-prog-card">
              <div class="lib-ic-head">
                <div class="lib-ic-title">Progress</div>
                <span class="lib-insp-fmt-pill" id="libProjInspFmt" hidden></span>
              </div>
              <div class="lib-prog lib-insp-prog">
                <span class="seg-exp" id="libProjSegExp"></span>
                <span class="seg-stale" id="libProjSegStale"></span>
                <span class="seg-pick" id="libProjSegPick"></span>
              </div>
              <div class="lib-insp-legend" id="libProjInspLegend"></div>
            </div>

            <div class="lib-kpi-grid" id="libProjInspStats"></div>

            <div class="lib-insp-card">
              <div class="lib-ic-head">
                <div class="lib-ic-title">Metadata</div>
              </div>
              <dl class="lib-kv lib-kv-divided" id="libProjInspMeta"></dl>
            </div>
            <div id="libProjSyncNote" class="lib-insp-note" hidden>Loading remaining photos in background…</div>
          </div>
        `;
        const headAct = els.inspector.querySelector("#libProjInspHeadAct");
        headAct.appendChild(makeRevealBtn("Reveal in Finder", { kind: "project" }, "Reveal project folder in Finder"));
        const deckEl = els.inspector.querySelector("#libProjInspDeck");
        deckEl.dataset.pid = curPid;
        const projDeckItems = pickRandomDeckPhotos(allPhotos, curPid, 4);
        renderStaticDeck(deckEl, projDeckItems, projName.slice(0, 1).toUpperCase());
      }

      const nameEl = els.inspector.querySelector("#libProjInspName");
      nameEl.textContent = projName;
      nameEl.title = projName;
      const syncSuffix = store.state.photosComplete === false ? " · syncing…" : "";
      els.inspector.querySelector("#libProjInspSub").textContent = hasMixedFormats
        ? `${totalLabel} frames${syncSuffix}`
        : `${totalLabel} frames${rawN > 0 ? " · RAW" : ""}${syncSuffix}`;
      const fmtPill = els.inspector.querySelector("#libProjInspFmt");
      fmtPill.hidden = !hasMixedFormats;
      fmtPill.textContent = hasMixedFormats ? fmtLine : "";
      const syncNote = els.inspector.querySelector("#libProjSyncNote");
      if (syncNote) syncNote.hidden = store.state.photosComplete !== false;
      const legEl = els.inspector.querySelector("#libProjInspLegend");
      if (legEl) {
        legEl.innerHTML = `<span class="lib-leg-item is-exp"><span class="lib-leg-dot"></span>Exported ${_numFmt.format(expTotalN)}</span><span class="lib-leg-item is-stale"><span class="lib-leg-dot"></span>Stale ${_numFmt.format(staleN)}</span><span class="lib-leg-item is-pick"><span class="lib-leg-dot"></span>Picked ${_numFmt.format(pickedN)}</span>`;
      }

      els.inspector.querySelector("#libProjSegExp").style.inlineSize = `${Math.min(100, expPctRaw)}%`;
      els.inspector.querySelector("#libProjSegStale").style.inlineSize = `${Math.min(100 - expPctRaw, stalePctRaw)}%`;
      els.inspector.querySelector("#libProjSegPick").style.inlineSize = `${Math.min(100 - expPctRaw - stalePctRaw, pickPctRaw)}%`;

      const statsEl = els.inspector.querySelector("#libProjInspStats");
      statsEl.innerHTML = "";
      const kpis = [
        ["Frames", totalLabel, ""],
        ["Picked", _numFmt.format(pickedN), "is-pick"],
        ["Exported", _numFmt.format(expTotalN), "is-exp"],
        ["Edited", _numFmt.format(editN), "is-edit"],
        ["Rejected", _numFmt.format(rejN), "is-rej"],
        ["Marked", _numFmt.format(markedN), "is-mark"],
      ];
      for (const [label, val, cls] of kpis) {
        const tile = document.createElement("div");
        tile.className = `lib-kpi${cls ? ` ${cls}` : ""}`;
        const vEl = document.createElement("div");
        vEl.className = "lib-kpi-val";
        vEl.textContent = val;
        vEl.title = val;
        const lEl = document.createElement("div");
        lEl.className = "lib-kpi-lbl";
        lEl.textContent = label;
        tile.append(vEl, lEl);
        statsEl.appendChild(tile);
      }

      const metaDl = els.inspector.querySelector("#libProjInspMeta");
      metaDl.innerHTML = "";
      const addMetaRow = (label, items, emptyText = "—", asChips = false) => {
        const dt = document.createElement("dt");
        dt.textContent = label;
        const dd = document.createElement("dd");
        if (asChips && items.length) {
          dd.className = "lib-kv-chips";
          for (const txt of items) {
            const chip = document.createElement("span");
            chip.className = "lib-meta-chip";
            chip.textContent = txt;
            chip.title = txt;
            dd.appendChild(chip);
          }
        } else {
          const text = Array.isArray(items) ? (items.join(" · ") || emptyText) : (items || emptyText);
          dd.textContent = text;
          dd.title = text;
        }
        metaDl.append(dt, dd);
      };
      addMetaRow("Dates", dateStr);
      addMetaRow("Cameras", [...cams].sort(), "—", true);
      addMetaRow("Locations", [...locs].sort(), "—", true);
      return;
    }

    if (selPhotos.length > 1) {
      const MAX_MINI = 48;
      const pickedN = selPhotos.filter((p) => cullOf(p) === "picked").length;
      const shown = selPhotos.slice(0, MAX_MINI);
      const extra = selPhotos.length - shown.length;
      const isExpTab = statusFilter === "exported";
      els.inspector.innerHTML = `<div class="lib-rail-head"><span>Stack Preview (${selPhotos.length})</span><span class="lib-bdg pick">${pickedN} PICKED</span></div><div class="lib-insp-body"><div class="lib-insp-stack scroller" id="libInspStack"></div>${extra > 0 ? `<div class="lib-insp-note">Showing first ${MAX_MINI} of ${selPhotos.length} selected (+${extra} more).</div>` : ""}<div class="lib-insp-card"><div class="lib-ic-title">Selection Summary</div><dl class="lib-kv" id="libInspSum"></dl></div>${isExpTab ? "" : `<div class="lib-insp-note">Click any thumbnail above to cycle Pick / Reject.</div>`}</div>`;
      const sg = els.inspector.querySelector("#libInspStack");
      for (const p of shown) {
        const mini = document.createElement("div");
        mini.className = "lib-insp-mini";
        mini.dataset.photoId = p.photo_id;
        const wrap = document.createElement("div");
        wrap.className = "im-img";
        const img = document.createElement("img");
        img.loading = "lazy";
        img.decoding = "async";
        img.src = api.resolvePhotoUrl(p, "thumb");
        img.alt = p.name;
        wrap.appendChild(img);
        const topB = document.createElement("div");
        topB.className = "lib-top-badges";
        const tl = document.createElement("div");
        tl.className = "lib-tl";
        topB.appendChild(tl);
        wrap.appendChild(topB);
        wrap.appendChild(makeHoverActs(p, { compact: true, showCull: !isExpTab, showPreview: true }));
        const cap = document.createElement("div");
        cap.className = "im-cap";
        const [stem] = splitFilename(p.name);
        const tm = p.meta?.capture_iso ? String(p.meta.capture_iso).slice(11, 16) : "";
        const s0 = document.createElement("span");
        s0.textContent = stem;
        s0.title = p.name;
        const s1 = document.createElement("span");
        s1.textContent = tm;
        cap.append(s0, s1);
        mini.append(wrap, cap);
        applyMiniCullState(mini, p);
        if (!isExpTab) {
          mini.onclick = (ev) => {
            if (ev.target.closest(".lib-hover-acts")) return;
            const cur = cullOf(p);
            const next = cur === "picked" ? "rejected" : cur === "rejected" ? "unflagged" : "picked";
            void runBatchCull([p.photo_id], next);
          };
        }
        sg.appendChild(mini);
      }
      const cams = [...new Set(selPhotos.map((p) => p.meta?.camera).filter(Boolean))].join(", ") || "—";
      const isos = selPhotos.map((p) => Number(p.meta?.iso || 0)).filter((n) => n > 0);
      const isoRange = isos.length ? `${Math.min(...isos)}–${Math.max(...isos)}` : "—";
      const locs = [...new Set(selPhotos.map((p) => p.meta?.location_label).filter(Boolean))].join(" · ") || "—";
      const sumDl = els.inspector.querySelector("#libInspSum");
      sumDl.innerHTML = `<dt>Frames</dt><dd>${selPhotos.length}</dd><dt>Camera</dt><dd></dd><dt>ISO</dt><dd>${isoRange}</dd><dt>Location</dt><dd></dd>`;
      sumDl.children[3].textContent = cams;
      sumDl.children[7].textContent = locs;
      return;
    }

    const p = selPhotos[0];
    const burstMembers = p.burst_id && !expandedBursts.has(p.burst_id)
      ? (lastBurstMap.get(p.burst_id) || visPhotos.filter((x) => x.burst_id === p.burst_id))
      : null;
    if (burstMembers && burstMembers.length > 1) {
      let pickedN = 0, rejN = 0, editN = 0, expN = 0;
      const times = [];
      const cams = new Set();
      const locs = new Set();
      for (const bm of burstMembers) {
        const bc = cullOf(bm);
        if (bc === "picked") pickedN++;
        else if (bc === "rejected") rejN++;
        if (isEditedOf(bm)) editN++;
        if (exportStatusOf(bm) !== "none") expN++;
        if (bm.meta?.capture_iso) times.push(String(bm.meta.capture_iso).slice(11, 16));
        if (bm.meta?.camera) cams.add(bm.meta.camera);
        if (bm.meta?.location_label) locs.add(bm.meta.location_label);
      }
      times.sort();
      const timeStr = times.length ? (times[0] === times[times.length - 1] ? times[0] : `${times[0]}–${times[times.length - 1]}`) : "—";
      const deckItems = [p, ...burstMembers.filter((x) => x.photo_id !== p.photo_id)].slice(0, 4);
      const existingBurstDeck = els.inspector.querySelector("#libInspDeck");
      const reuseBurstShell = Boolean(existingBurstDeck && existingBurstDeck.dataset.burstId === p.burst_id);
      if (!reuseBurstShell) {
        els.inspector.innerHTML = `
          <div class="lib-rail-head"><span>Burst Stack</span><span id="libInspBurstHeadBdg"></span></div>
          <div class="lib-insp-body">
            <div class="lib-insp-deck" id="libInspDeck" aria-hidden="true"></div>
            <div class="lib-insp-deck-title" id="libInspBurstTitle"></div>
            <div class="lib-insp-actions">
              <button type="button" class="btn btn-sm btn-primary" id="libInspSelStackBtn"></button>
            </div>
            <div class="lib-insp-card">
              <div class="lib-ic-head"><div class="lib-ic-title">Stack Info</div></div>
              <dl class="lib-kv lib-kv-divided" id="libInspStackMeta"></dl>
            </div>
          </div>
        `;
        const bDeck = els.inspector.querySelector("#libInspDeck");
        bDeck.dataset.burstId = p.burst_id;
        renderStaticDeck(bDeck, deckItems);
      }
      const headBdgHost = els.inspector.querySelector("#libInspBurstHeadBdg");
      if (headBdgHost) {
        headBdgHost.innerHTML = pickedN > 0 ? `<span class="lib-bdg pick">${pickedN} PICKED</span>` : "";
      }
      els.inspector.querySelector("#libInspBurstTitle").textContent = `Burst · ${burstMembers.length} shots`;
      const selStackBtn = els.inspector.querySelector("#libInspSelStackBtn");
      selStackBtn.textContent = `Select Entire Stack (${burstMembers.length})`;
      selStackBtn.onclick = () => {
        selected = new Set(burstMembers.map((x) => x.photo_id));
        syncSelectionUI();
      };
      const sm = els.inspector.querySelector("#libInspStackMeta");
      sm.innerHTML = "";
      const stackRows = [
        ["Frames", String(burstMembers.length)],
        ["Picked", String(pickedN)],
        ["Rejected", String(rejN)],
        ...(editN > 0 ? [["Edited", String(editN)]] : []),
        ...(expN > 0 ? [["Exported", String(expN)]] : []),
        ["Time", timeStr],
        ["Camera", [...cams].sort().join(", ") || "—"],
        ["Location", [...locs].sort().join(" · ") || "—"],
      ];
      for (const [k, v] of stackRows) {
        const dt = document.createElement("dt");
        dt.textContent = k;
        const dd = document.createElement("dd");
        dd.textContent = v;
        dd.title = v;
        sm.append(dt, dd);
      }
      return;
    }

    const c = cullOf(p);
    const m = p.meta || {};
    const expSt = exportStatusOf(p);
    const isExportedOrStale = expSt === "exported" || expSt === "stale";
    const hasExpList = Array.isArray(p.state?.exports) && p.state.exports.length > 0;
    const lastExpIdx = hasExpList ? p.state.exports.length - 1 : 0;
    const lastExp = hasExpList ? p.state.exports[lastExpIdx] : null;
    els.inspector.innerHTML = `
      <div class="lib-rail-head"><span>Inspector</span>${c !== "unflagged" ? `<span class="lib-bdg ${c === "picked" ? "pick" : "rej"}">${c.toUpperCase()}</span>` : ""}</div>
      <div class="lib-insp-body">
        <div class="lib-insp-hero"><img alt="" id="libInspHeroImg" /></div>
        <div class="lib-insp-name-row">
          <strong class="lib-insp-name" id="libInspName"></strong>
          ${isEditedOf(p) ? `<span class="lib-bdg edit">EDIT</span>` : ""}
        </div>
        <div id="libInspActions" class="lib-insp-actions"></div>
        <div class="lib-insp-card">
          <div class="lib-ic-head">
            <div class="lib-ic-title">Metadata</div>
            <span id="libInspMetaAct"></span>
          </div>
          <dl class="lib-kv lib-kv-divided" id="libInspMeta"></dl>
        </div>
        ${isExportedOrStale ? `
        <div class="lib-insp-card">
          <div class="lib-ic-head">
            <div class="lib-ic-title">Export</div>
            <span id="libInspExpAct"></span>
          </div>
          <div id="libInspExp" class="lib-insp-exp"></div>
        </div>` : ""}
      </div>
    `;
    const heroImg = els.inspector.querySelector("#libInspHeroImg");
    const thumbUrl = api.resolvePhotoUrl(p, "thumb");
    heroImg.dataset.photoId = p.photo_id;
    heroImg.src = thumbUrl || api.resolvePhotoUrl(p, "switching");
    els.inspector.querySelector("#libInspName").textContent = p.name;
    els.inspector.querySelector("#libInspMetaAct").appendChild(
      makeRevealBtn("Reveal in Finder", { kind: "photo", photo_id: p.photo_id }, "Reveal original file in Finder")
    );
    const dl = els.inspector.querySelector("#libInspMeta");
    const rows = [
      ["Date", m.capture_iso ? m.capture_iso.replace("T", " ") : "—"],
      ["Location", m.location_label || "No GPS"],
      ["Camera", [m.camera, m.lens].filter(Boolean).join(" · ") || "—"],
      ["Exposure", [m.shutter, m.f_stop ? `f/${m.f_stop}` : "", m.iso ? `ISO ${m.iso}` : ""].filter(Boolean).join(" · ") || "—"],
    ];
    for (const [k, v] of rows) {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      dd.title = v;
      dl.append(dt, dd);
    }
    if (isExportedOrStale) {
      const expEl = els.inspector.querySelector("#libInspExp");
      const expAct = els.inspector.querySelector("#libInspExpAct");
      const expDirName = lastExp?.dir || "";
      if (expSt === "exported") {
        expEl.style.color = "var(--teal)";
        expEl.textContent = `Up to date · ${lastExp?.path || p.state?.exported_file || ""}`;
      } else {
        expEl.style.color = "var(--amber)";
        expEl.textContent = `Stale (edited after export rev ${lastExp?.photo_rev ?? "?"}/${p.photo_rev || 0})`;
      }
      if (expDirName) {
        const dLine = document.createElement("div");
        dLine.style.color = "var(--muted)";
        dLine.style.marginBlockStart = "3px";
        dLine.textContent = `Dir: ${expDirName}`;
        expEl.appendChild(dLine);
      }
      expAct.appendChild(
        makeRevealBtn("Reveal in Finder", { kind: "export", photo_id: p.photo_id, export_index: lastExpIdx }, "Reveal exported file in Finder")
      );
    }
    const acts = els.inspector.querySelector("#libInspActions");
    const actRow = document.createElement("div");
    actRow.className = "lib-insp-act-row";
    const prevBtn = document.createElement("button");
    prevBtn.type = "button";
    prevBtn.className = "btn btn-sm";
    prevBtn.innerHTML = `<svg width="12" height="12" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9.5 2.5H13.5V6.5M13.5 2.5L9 7M6.5 13.5H2.5V9.5M2.5 13.5L7 9"/></svg><span>Preview</span>`;
    prevBtn.onclick = () => openLightbox(p);
    const openBtn = document.createElement("button");
    openBtn.type = "button";
    openBtn.className = "btn btn-sm btn-primary";
    openBtn.textContent = "Open in Developer";
    openBtn.onclick = () => onOpenDevelopPhoto?.(p.photo_id);
    actRow.append(prevBtn, openBtn);
    acts.appendChild(actRow);
    if (p.burst_id) {
      const members = lastBurstMap.get(p.burst_id) || visPhotos.filter((x) => x.burst_id === p.burst_id);
      if (members.length > 1) {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn btn-xs lib-insp-burst-btn";
        b.textContent = `Select Burst Stack (${members.length})`;
        b.onclick = () => {
          selected = new Set(members.map((x) => x.photo_id));
          syncSelectionUI();
        };
        acts.appendChild(b);
      }
    }
  }

  async function runBatchCull(ids, target, { action = null } = {}) {
    if (!ids.length) return;
    const reqPid = store.state.projectId;
    if (!reqPid) return;
    const t0 = performance.now();
    cullBusyCount += 1;
    store.setFgBusy("cull", `Updating ${ids.length} photo${ids.length === 1 ? "" : "s"}…`);
    try {
      const resp = await api.batchCull(target, ids, store.state.sessionToken);
      if (store.state.projectId !== reqPid) return;
      if (Array.isArray(resp?.updated)) {
        for (const u of resp.updated) {
          const item = store.photoById(u.photo_id);
          if (item?.state && u.state) {
            item.state.cull_status = u.state.cull_status;
            if (Number.isFinite(u.photo_rev) && u.photo_rev >= (item.photo_rev || 0)) {
              item.photo_rev = u.photo_rev;
            }
          }
        }
      }
      if (resp?.cull_history) store.setCullHistory(resp.cull_history);
      if (resp?.tally) store.state.tally = resp.tally;
      const ms = Math.round(performance.now() - t0);
      store.setIdleText(`${ms} ms`);
      const count = Array.isArray(resp?.updated) ? resp.updated.length : ids.length;
      onBatchCullDone?.(resp, { action, target, count });
      syncCullUI();
      void refreshProjects();
    } catch (err) {
      onError?.("Update Failed", err.message);
    } finally {
      cullBusyCount = Math.max(0, cullBusyCount - 1);
      if (cullBusyCount === 0) store.clearFgBusy("cull");
    }
  }

  // In-workspace Zoomable Quick Preview Overlay (anchored below #topbar)
  let lbPhotoId = null;
  let lbZoom = 1;
  let lbPanX = 0;
  let lbPanY = 0;
  let lbDrag = null;
  let lbGen = 0;
  let lbBusyGen = null;
  let lbSettledGen = null;
  let lbAbort = null;
  let lbPollTimer = null;
  let lbCloseTimer = null;
  let lbOpenRaf = 0;
  let lbObjUrl = "";
  let lbPrevFocus = null;
  let lbStartedAt = 0;
  const revokeLbObjUrl = () => {
    if (lbObjUrl) {
      try { URL.revokeObjectURL(lbObjUrl); } catch {}
      lbObjUrl = "";
    }
  };
  const syncLbTop = () => {
    const topbarBottom = Math.round(document.querySelector(".topbar")?.getBoundingClientRect().bottom || 44);
    els.lightbox?.style.setProperty("--lib-lb-top", `${Math.max(0, topbarBottom)}px`);
  };
  const clearLbAsync = ({ clearBusy = true } = {}) => {
    if (lbAbort) {
      try { lbAbort.abort(); } catch {}
      lbAbort = null;
    }
    if (lbPollTimer) {
      clearTimeout(lbPollTimer);
      lbPollTimer = null;
    }
    if (els.lbLoading) els.lbLoading.hidden = true;
    if (els.lbWarn) els.lbWarn.hidden = true;
    if (clearBusy && lbBusyGen !== null) {
      lbBusyGen = null;
      store.clearFgBusy("preview");
    }
  };
  const finishLbFullRes = async (finalUrl, gen, { isObjectUrl = false } = {}) => {
    if (!finalUrl || gen !== lbGen || lbSettledGen === gen) {
      if (isObjectUrl && finalUrl) { try { URL.revokeObjectURL(finalUrl); } catch {} }
      return;
    }
    lbSettledGen = gen;
    if (lbPollTimer) { clearTimeout(lbPollTimer); lbPollTimer = null; }
    if (lbAbort) { try { lbAbort.abort(); } catch {} lbAbort = null; }
    try {
      const off = new Image();
      off.src = finalUrl;
      await off.decode();
    } catch {
      if (isObjectUrl) { try { URL.revokeObjectURL(finalUrl); } catch {} }
      if (gen === lbGen) {
        if (els.lbLoading) els.lbLoading.hidden = true;
        if (els.lbWarn) els.lbWarn.hidden = false;
        if (lbBusyGen === gen) {
          lbBusyGen = null;
          store.clearFgBusy("preview");
        }
      }
      return;
    }
    if (gen !== lbGen) {
      if (isObjectUrl) { try { URL.revokeObjectURL(finalUrl); } catch {} }
      return;
    }
    const prevObj = lbObjUrl;
    lbObjUrl = isObjectUrl ? finalUrl : "";
    els.lbImg.onerror = null;
    els.lbImg.src = finalUrl;
    if (prevObj && prevObj !== lbObjUrl) {
      try { URL.revokeObjectURL(prevObj); } catch {}
    }
    if (els.lbLoading) els.lbLoading.hidden = true;
    if (els.lbWarn) els.lbWarn.hidden = true;
    const ms = Math.max(0, Math.round(performance.now() - lbStartedAt));
    if (lbBusyGen === gen) {
      lbBusyGen = null;
      store.clearFgBusy("preview");
      store.setIdleText(`${ms} ms`);
    }
  };
  const fetchLbFullRes = async (p, gen) => {
    if (gen !== lbGen || lbSettledGen === gen) return;
    lbBusyGen = gen;
    lbStartedAt = performance.now();
    if (els.lbWarn) els.lbWarn.hidden = true;
    if (els.lbLoading) els.lbLoading.hidden = false;
    store.setFgBusy("preview", "Loading full-res preview…");
    if (lbAbort) { try { lbAbort.abort(); } catch {} }
    const ctrl = new AbortController();
    lbAbort = ctrl;
    try {
      const url = `/api/photos/${encodeURIComponent(p.photo_id)}/roi?x0=0&y0=0&x1=1&y1=1&max_edge=4096&apply_crop=1`;
      const resp = await fetch(url, {
        signal: ctrl.signal,
        cache: "no-store",
      });
      if (gen !== lbGen || lbSettledGen === gen) return;
      if (resp.status === 200) {
        const blob = await resp.blob();
        if (gen !== lbGen || lbSettledGen === gen) return;
        const objUrl = URL.createObjectURL(blob);
        void finishLbFullRes(objUrl, gen, { isObjectUrl: true });
        return;
      }
    } catch (err) {
      if (err?.name === "AbortError") return;
    }
    if (gen === lbGen && lbSettledGen !== gen) {
      if (els.lbLoading) els.lbLoading.hidden = true;
      if (els.lbWarn) els.lbWarn.hidden = false;
      if (lbBusyGen === gen) {
        lbBusyGen = null;
        store.clearFgBusy("preview");
      }
    }
  };
  const onRenderDone = () => {};
  const applyLbTransform = () => {
    els.lbImg.style.transform = `translate(${lbPanX}px, ${lbPanY}px) scale(${lbZoom})`;
    els.lbZoom.textContent = lbZoom <= 1.01 ? "Fit" : `${Math.round(lbZoom * 100)}%`;
    els.lbStage.classList.toggle("is-zoomed", lbZoom > 1.01);
  };
  const setLbZoom = (next, clientX = null, clientY = null) => {
    const clamped = Math.max(1, Math.min(8, next));
    if (clamped <= 1.01) {
      lbZoom = 1;
      lbPanX = 0;
      lbPanY = 0;
    } else if (clientX !== null && clientY !== null) {
      const r = els.lbStage.getBoundingClientRect();
      const ox = clientX - (r.left + r.width / 2);
      const oy = clientY - (r.top + r.height / 2);
      const ratio = clamped / lbZoom;
      lbPanX = ox - (ox - lbPanX) * ratio;
      lbPanY = oy - (oy - lbPanY) * ratio;
      lbZoom = clamped;
    } else {
      lbZoom = clamped;
    }
    applyLbTransform();
  };
  const syncLbCullBtns = (p) => {
    const showCull = statusFilter !== "exported";
    els.lbPickBtn.hidden = !showCull;
    els.lbRejBtn.hidden = !showCull;
    if (p && showCull) {
      const c = cullOf(p);
      els.lbPickBtn.setAttribute("aria-pressed", c === "picked" ? "true" : "false");
      els.lbRejBtn.setAttribute("aria-pressed", c === "rejected" ? "true" : "false");
    }
  };
  function onLbTransitionEnd(ev) {
    if (ev.target !== els.lightbox || ev.propertyName !== "opacity") return;
    els.lightbox.removeEventListener("transitionend", onLbTransitionEnd);
    if (lbCloseTimer) { clearTimeout(lbCloseTimer); lbCloseTimer = null; }
    if (!els.lightbox.classList.contains("is-open")) {
      els.lightbox.hidden = true;
      lbPhotoId = null;
      lbDrag = null;
      els.lbImg.onerror = null;
      els.lbImg.removeAttribute("src");
      revokeLbObjUrl();
    }
  }
  function closeLightbox({ immediate = false } = {}) {
    if (!els.lightbox) return;
    lbGen += 1;
    if (lbOpenRaf) { cancelAnimationFrame(lbOpenRaf); lbOpenRaf = 0; }
    clearLbAsync({ clearBusy: true });
    if (lbCloseTimer) { clearTimeout(lbCloseTimer); lbCloseTimer = null; }
    els.lightbox.removeEventListener("transitionend", onLbTransitionEnd);
    els.lightbox.classList.remove("is-open");
    const finalize = () => {
      els.lightbox.removeEventListener("transitionend", onLbTransitionEnd);
      if (lbCloseTimer) { clearTimeout(lbCloseTimer); lbCloseTimer = null; }
      els.lightbox.hidden = true;
      lbPhotoId = null;
      lbDrag = null;
      els.lbImg.onerror = null;
      els.lbImg.removeAttribute("src");
      revokeLbObjUrl();
    };
    const prevFocus = lbPrevFocus;
    lbPrevFocus = null;
    if (prevFocus && prevFocus.isConnected) {
      if (prevFocus.closest?.(".lib-hover-acts")) {
        try { prevFocus.blur(); } catch {}
      } else if (typeof prevFocus.focus === "function") {
        try { prevFocus.focus({ preventScroll: true }); } catch {}
      }
    }
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (immediate || reduced || els.lightbox.hidden) {
      finalize();
      return;
    }
    els.lightbox.addEventListener("transitionend", onLbTransitionEnd);
    const closeGen = lbGen;
    lbCloseTimer = setTimeout(() => {
      if (closeGen !== lbGen) return;
      finalize();
    }, 160);
  }
  function openLightbox(p) {
    if (!p || !els.lightbox) return;
    const wasHidden = els.lightbox.hidden;
    if (wasHidden) lbPrevFocus = document.activeElement;
    if (lbCloseTimer) { clearTimeout(lbCloseTimer); lbCloseTimer = null; }
    if (lbOpenRaf) { cancelAnimationFrame(lbOpenRaf); lbOpenRaf = 0; }
    els.lightbox.removeEventListener("transitionend", onLbTransitionEnd);
    clearLbAsync({ clearBusy: true });
    const gen = ++lbGen;
    lbSettledGen = null;
    lbPhotoId = p.photo_id;
    lbZoom = 1;
    lbPanX = 0;
    lbPanY = 0;
    lbDrag = null;
    els.lbName.textContent = p.name;
    const m = p.meta || {};
    els.lbSub.textContent = [
      m.capture_iso ? m.capture_iso.replace("T", " ") : "",
      m.camera || "",
      m.shutter || "",
      m.f_stop ? `f/${m.f_stop}` : "",
      m.iso ? `ISO ${m.iso}` : "",
    ].filter(Boolean).join(" · ");
    const cachedEdited = typeof p.urls?.edited === "string" && p.urls.edited.includes("/api/media/") ? p.urls.edited : "";
    const fallbacks = [
      cachedEdited,
      api.resolvePhotoUrl(p, "switching"),
      api.resolvePhotoUrl(p, "thumb"),
    ].filter(Boolean);
    let idx = 0;
    const prevObj = lbObjUrl;
    lbObjUrl = "";
    els.lbImg.onerror = () => {
      if (gen !== lbGen) return;
      const failedCachedEdited = Boolean(cachedEdited && idx === 0 && fallbacks[0] === cachedEdited);
      idx += 1;
      if (idx < fallbacks.length) els.lbImg.src = fallbacks[idx];
      else els.lbImg.onerror = null;
      if (failedCachedEdited && lbSettledGen !== gen && lbBusyGen !== gen) {
        void fetchLbFullRes(p, gen);
      }
    };
    els.lbImg.src = fallbacks[0] || "";
    if (prevObj) { try { URL.revokeObjectURL(prevObj); } catch {} }
    syncLbCullBtns(p);
    applyLbTransform();
    syncLbTop();
    els.lightbox.hidden = false;
    if (wasHidden) {
      lbOpenRaf = requestAnimationFrame(() => {
        lbOpenRaf = 0;
        if (gen !== lbGen) return;
        els.lightbox.classList.add("is-open");
      });
    } else {
      els.lightbox.classList.add("is-open");
    }
    try { els.lightbox?.focus({ preventScroll: true }); } catch {}
    // Always upgrade instant cached preview to full-resolution 4096px ROI render.
    void fetchLbFullRes(p, gen);
  }
  els.lbCloseBtn?.addEventListener("click", () => closeLightbox());
  if (els.lightbox) {
    let pressedBackdrop = false;
    els.lightbox.addEventListener("pointerdown", (e) => { pressedBackdrop = e.target === els.lightbox; });
    els.lightbox.addEventListener("pointerup", (e) => {
      if (pressedBackdrop && e.target === els.lightbox) closeLightbox();
      pressedBackdrop = false;
    });
  }
  els.lbInBtn?.addEventListener("click", () => setLbZoom(lbZoom * 1.4));
  els.lbOutBtn?.addEventListener("click", () => setLbZoom(lbZoom / 1.4));
  els.lbFitBtn?.addEventListener("click", () => setLbZoom(1));
  els.lb100Btn?.addEventListener("click", () => {
    const nw = els.lbImg?.naturalWidth || 0;
    const nh = els.lbImg?.naturalHeight || 0;
    const sr = els.lbStage?.getBoundingClientRect();
    const vw = sr?.width || 0;
    const vh = sr?.height || 0;
    if (nw > 0 && nh > 0 && vw > 0 && vh > 0) {
      const fitScale = Math.min(vw / nw, vh / nh);
      const target = fitScale > 0 ? 1 / fitScale : 2.5;
      setLbZoom(Math.max(1, Math.min(8, target)));
    } else {
      setLbZoom(2.5);
    }
  });
  els.lbStage?.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    ev.stopPropagation();
    const dy = ev.deltaMode === 1 ? ev.deltaY * 16 : ev.deltaMode === 2 ? ev.deltaY * 240 : ev.deltaY;
    const dx = ev.deltaMode === 1 ? ev.deltaX * 16 : ev.deltaMode === 2 ? ev.deltaX * 240 : ev.deltaX;
    if (ev.ctrlKey) {
      setLbZoom(lbZoom * Math.exp(-Math.max(-50, Math.min(50, dy)) * 0.01), ev.clientX, ev.clientY);
      return;
    }
    if (lbZoom > 1.01) {
      lbPanX -= dx;
      lbPanY -= dy;
      applyLbTransform();
    }
  }, { passive: false });
  els.lbStage?.addEventListener("dblclick", (e) => {
    if (lbZoom > 1.01) setLbZoom(1);
    else setLbZoom(2.2, e.clientX, e.clientY);
  });
  els.lbStage?.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || lbZoom <= 1.01) return;
    e.preventDefault();
    lbDrag = { x: e.clientX, y: e.clientY, px: lbPanX, py: lbPanY };
    els.lbStage.setPointerCapture(e.pointerId);
  });
  els.lbStage?.addEventListener("pointermove", (e) => {
    if (!lbDrag) return;
    lbPanX = lbDrag.px + (e.clientX - lbDrag.x);
    lbPanY = lbDrag.py + (e.clientY - lbDrag.y);
    applyLbTransform();
  });
  const endLbDrag = () => { lbDrag = null; };
  els.lbStage?.addEventListener("pointerup", endLbDrag);
  els.lbStage?.addEventListener("pointercancel", endLbDrag);
  els.lbPickBtn?.addEventListener("click", () => {
    const p = lbPhotoId ? store.photoById(lbPhotoId) : null;
    if (!p) return;
    void runBatchCull([p.photo_id], cullOf(p) === "picked" ? "unflagged" : "picked").then(() => syncLbCullBtns(store.photoById(lbPhotoId)));
  });
  els.lbRejBtn?.addEventListener("click", () => {
    const p = lbPhotoId ? store.photoById(lbPhotoId) : null;
    if (!p) return;
    void runBatchCull([p.photo_id], cullOf(p) === "rejected" ? "unflagged" : "rejected").then(() => syncLbCullBtns(store.photoById(lbPhotoId)));
  });

  function makeHoverActs(p, { compact = false, stackMembers = null, showCull = true, showPreview = false } = {}) {
    const isStack = Boolean(stackMembers && stackMembers.length > 1);
    const bar = document.createElement("div");
    bar.className = `lib-hover-acts${compact ? " is-compact" : ""}${isStack ? " is-stack" : ""}`;
    if (showCull) {
      const mkBtn = (target, label, cls, title) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = `lib-ha-btn ${cls}`;
        b.dataset.cullTarget = target;
        b.textContent = label;
        b.title = title;
        const pressed = isStack
          ? stackMembers.every((m) => cullOf(m) === target)
          : cullOf(p) === target;
        b.setAttribute("aria-pressed", pressed ? "true" : "false");
        b.addEventListener("pointerdown", (ev) => ev.stopPropagation());
        b.addEventListener("click", (ev) => {
          ev.stopPropagation();
          const ids = isStack ? stackMembers.map((m) => m.photo_id) : [p.photo_id];
          const allMatch = isStack
            ? stackMembers.every((m) => cullOf(m) === target)
            : cullOf(p) === target;
          void runBatchCull(ids, allMatch ? "unflagged" : target);
        });
        b.addEventListener("dblclick", (ev) => ev.stopPropagation());
        return b;
      };
      bar.append(
        mkBtn(
          "picked",
          compact ? "✓" : isStack ? "Pick all" : "Pick",
          "is-pick",
          isStack ? `Pick all ${stackMembers.length} in stack (toggle)` : "Pick for Developer (toggle)"
        ),
        mkBtn(
          "rejected",
          compact ? "×" : isStack ? "Reject all" : "Reject",
          "is-rej",
          isStack ? `Reject all ${stackMembers.length} in stack (toggle)` : "Reject (toggle)"
        )
      );
    }
    if (showPreview) {
      const pb = document.createElement("button");
      pb.type = "button";
      pb.className = "lib-ha-btn is-preview";
      pb.textContent = compact ? "⤢" : (showCull ? "View" : "Preview");
      pb.title = "Open zoomable preview";
      pb.addEventListener("pointerdown", (ev) => ev.stopPropagation());
      pb.addEventListener("click", (ev) => {
        ev.stopPropagation();
        openLightbox(p);
      });
      pb.addEventListener("dblclick", (ev) => ev.stopPropagation());
      bar.appendChild(pb);
    }
    return bar;
  }

  function syncHoverActButtons(root, cullState) {
    root.querySelectorAll(".lib-ha-btn").forEach((b) => {
      b.setAttribute("aria-pressed", b.dataset.cullTarget === cullState ? "true" : "false");
    });
  }

  function applyCardCullState(card, p, burstMembers = null) {
    const members = burstMembers || (card.classList.contains("is-stack") && p.burst_id ? lastBurstMap.get(p.burst_id) : null);
    const isStack = Boolean(members && members.length > 1);
    const allPicked = isStack && members.every((m) => cullOf(m) === "picked");
    const allRej = isStack && members.every((m) => cullOf(m) === "rejected");
    const cull = cullOf(p);
    const btnCull = isStack ? (allPicked ? "picked" : allRej ? "rejected" : "unflagged") : cull;
    const visualCull = isStack ? (allPicked ? "picked" : allRej ? "rejected" : cull) : cull;
    const qFlag = p.quarantined ? "1" : "0";
    const sig = isStack ? `${visualCull}:${btnCull}:${members.length}` : cull;
    if (card.dataset.cull === sig && card.dataset.quar === qFlag) return;
    card.dataset.cull = sig;
    card.dataset.quar = qFlag;
    card.classList.toggle("picked", visualCull === "picked");
    card.classList.toggle("rejected", visualCull === "rejected");
    syncHoverActButtons(card, btnCull);
    const tl = card.querySelector(".lib-tl");
    if (!tl) return;
    tl.innerHTML = "";
    if (visualCull === "picked") {
      const b = document.createElement("span");
      b.className = "lib-bdg pick";
      b.textContent = "PICKED";
      tl.appendChild(b);
    } else if (visualCull === "rejected") {
      const b = document.createElement("span");
      b.className = "lib-bdg rej";
      b.textContent = "REJECT";
      tl.appendChild(b);
    }
    if (p.quarantined) {
      const b = document.createElement("span");
      b.className = "lib-bdg rej";
      b.textContent = "ERR";
      tl.appendChild(b);
    }
  }

  function applyMiniCullState(mini, p) {
    const cull = cullOf(p);
    mini.classList.toggle("picked", cull === "picked");
    mini.classList.toggle("rej", cull === "rejected");
    syncHoverActButtons(mini, cull);
    const tl = mini.querySelector(".lib-tl");
    if (!tl) return;
    tl.innerHTML = "";
    if (cull !== "unflagged") {
      const bd = document.createElement("span");
      bd.className = `lib-bdg ${cull === "picked" ? "pick" : "rej"}`;
      bd.textContent = cull === "picked" ? "P" : "X";
      tl.appendChild(bd);
    }
  }

  function syncPickedBar(photos = store.state.photos || []) {
    let pickedN = 0;
    let rejN = 0;
    for (const p of photos) {
      const c = cullOf(p);
      if (c === "picked") pickedN += 1;
      else if (c === "rejected") rejN += 1;
    }
    const incomplete = store.state.photosComplete === false;
    const waitTip = "Wait for project loading to finish";
    if (els.pickedSummary) els.pickedSummary.textContent = `${pickedN} picked`;
    if (els.clearPicksBtn) {
      els.clearPicksBtn.hidden = pickedN === 0;
      els.clearPicksBtn.disabled = incomplete;
      els.clearPicksBtn.title = incomplete ? waitTip : "";
    }
    if (els.rejectedSummary) els.rejectedSummary.textContent = `${rejN} rejected`;
    if (els.clearRejectsBtn) {
      els.clearRejectsBtn.hidden = rejN === 0;
      els.clearRejectsBtn.disabled = incomplete;
      els.clearRejectsBtn.title = incomplete ? waitTip : "";
    }
    if (els.developPickedBtn) {
      els.developPickedBtn.disabled = pickedN === 0;
      els.developPickedBtn.textContent = pickedN > 0 ? `Open in Developer (${pickedN})` : "Open in Developer";
    }
  }

  function syncCullUI() {
    if (statusFilter === "picked" || statusFilter === "rejected") {
      render();
      return;
    }
    const photos = store.state.photos || [];
    syncPickedBar(photos);
    rootEl.querySelectorAll(".lib-card").forEach((card) => {
      const p = card.dataset.photoId ? store.photoById(card.dataset.photoId) : null;
      if (p) applyCardCullState(card, p);
    });
    const selPhotos = photos.filter((p) => selected.has(p.photo_id));
    if (selPhotos.length > 1) {
      const inspPicked = selPhotos.filter((p) => cullOf(p) === "picked").length;
      const headBdg = els.inspector.querySelector(".lib-rail-head .lib-bdg");
      if (headBdg) headBdg.textContent = `${inspPicked} PICKED`;
      els.inspector.querySelectorAll(".lib-insp-mini").forEach((mini) => {
        const p = mini.dataset.photoId ? store.photoById(mini.dataset.photoId) : null;
        if (p) applyMiniCullState(mini, p);
      });
    } else if (selPhotos.length === 1) {
      if (els.inspector.querySelector("#libInspDeck")) {
        renderInspector(lastVisible);
        return;
      }
      const p = selPhotos[0];
      const c = cullOf(p);
      const head = els.inspector.querySelector(".lib-rail-head");
      if (head) {
        let bd = head.querySelector(".lib-bdg");
        if (c === "unflagged") {
          bd?.remove();
        } else {
          if (!bd) {
            bd = document.createElement("span");
            head.appendChild(bd);
          }
          bd.className = `lib-bdg ${c === "picked" ? "pick" : "rej"}`;
          bd.textContent = c.toUpperCase();
        }
      }
    }
  }

  function pruneSelection(validList) {
    if (!selected.size || store.state.photosComplete === false) return;
    const valid = new Set(validList.map((p) => p.photo_id));
    for (const id of Array.from(selected)) {
      if (!valid.has(id)) selected.delete(id);
    }
    if (lastClickId && !valid.has(lastClickId)) lastClickId = null;
  }

  function resetViewState() {
    if (warmTimer) { clearTimeout(warmTimer); warmTimer = null; }
    if (warmAbort) { try { warmAbort.abort(); } catch {} warmAbort = null; }
    if (metaTimer) { clearTimeout(metaTimer); metaTimer = null; }
    projDeckPid = "";
    projDeckIds = [];
    lastWarmSig = "";
    lastFilterSig = "";
    statusFilter = "all";
    monthFilter = dayFilter = locFilter = camFilter = isoFilter = "";
    els.isoSel.value = "";
    rootEl.querySelectorAll("[data-lib-status]").forEach((x) => {
      const on = x.dataset.libStatus === "all";
      x.classList.toggle("active", on);
      x.setAttribute("aria-pressed", on ? "true" : "false");
    });
    selected.clear();
    lastClickId = null;
    hydratedSelPid = "";
    expandedBursts.clear();
    collapsedGroups.clear();
    closeLightbox({ immediate: true });
    els.gridWrap.scrollTop = 0;
    els.inspector.scrollTop = 0;
    els.filterPop.hidden = true;
  }

  function updateThumbForPhoto(photoId) {
    if (rootEl.hidden || !photoId) return;
    const p = store.photoById(photoId);
    if (!p) return;
    const nextUrl = api.resolvePhotoUrl(p, "thumb");
    if (!nextUrl) return;
    rootEl.querySelectorAll(`.lib-card[data-photo-id="${photoId}"] .lib-thumb img, .lib-insp-mini[data-photo-id="${photoId}"] .im-img img, #libInspHeroImg[data-photo-id="${photoId}"]`).forEach((img) => {
      if (img.getAttribute("src") !== nextUrl) img.src = nextUrl;
    });
  }

  async function refreshProjects() {
    // Avoid repeatedly aborting the initial fetch while sidebar is still empty.
    if (projectsInFlight && projects.length === 0) return;
    const reqSeq = ++projectsReqSeq;
    if (projectsRetryTimer) {
      clearTimeout(projectsRetryTimer);
      projectsRetryTimer = null;
    }
    if (projectsAbort) {
      try { projectsAbort.abort(); } catch {}
    }
    const ctrl = new AbortController();
    projectsAbort = ctrl;
    projectsInFlight = true;
    try {
      const data = await api.getProjects(ctrl.signal);
      if (reqSeq !== projectsReqSeq) return;
      projects = Array.isArray(data) ? data : (Array.isArray(data?.projects) ? data.projects : []);
      if (!rootEl.hidden) {
        const projY = els.projList.scrollTop;
        renderSidebar();
        els.projList.scrollTop = projY;
      }
    } catch (err) {
      if (err?.name === "AbortError") return;
      if (projects.length === 0 && !projectsRetryTimer) {
        projectsRetryTimer = setTimeout(() => {
          projectsRetryTimer = null;
          void refreshProjects();
        }, 1000);
      }
    } finally {
      if (reqSeq === projectsReqSeq) {
        projectsInFlight = false;
      }
    }
  }

  function syncSelectionUI() {
    pruneSelection(lastVisible);
    saveSelection();
    const isExpTab = statusFilter === "exported";
    els.selBar.hidden = selected.size === 0;
    els.selCount.textContent = `${selected.size} selected`;
    els.selPickBtn.hidden = isExpTab;
    els.selRejBtn.hidden = isExpTab;
    rootEl.querySelectorAll(".lib-card").forEach((c) => {
      const pid = c.dataset.photoId;
      const p = pid ? store.photoById(pid) : null;
      const isStackCard = c.classList.contains("is-stack") && p?.burst_id;
      const members = isStackCard ? (lastBurstMap.get(p.burst_id) || []) : [];
      const stackSel = isStackCard && members.length > 0 && members.every((m) => selected.has(m.photo_id));
      c.classList.toggle("selected", Boolean((pid && selected.has(pid)) || stackSel));
    });
    renderInspector(lastVisible);
  }

  function render({ resetScroll = false, forceFilters = false, skipSidebar = false } = {}) {
    if (rootEl.hidden) {
      dirtyWhileHidden = true;
      return;
    }
    dirtyWhileHidden = false;
    const gridY = resetScroll ? 0 : els.gridWrap.scrollTop;
    const inspY = resetScroll ? 0 : els.inspector.scrollTop;
    const projY = els.projList.scrollTop;
    const photos = store.state.photos || [];
    if (store.state.projectId && hydratedSelPid !== store.state.projectId) {
      hydratedSelPid = store.state.projectId;
      selected.clear();
      lastClickId = null;
    }
    fillFilterSelects(photos, { force: forceFilters });
    const vis = getVisible(photos);
    lastVisible = vis;
    pruneSelection(vis);
    syncPickedBar(photos);
    const isExpTab = statusFilter === "exported";
    els.selBar.hidden = selected.size === 0;
    els.selCount.textContent = `${selected.size} selected`;
    els.selPickBtn.hidden = isExpTab;
    els.selRejBtn.hidden = isExpTab;
    els.gridWrap.style.setProperty("--lib-tile", `${tileSize}px`);
    if (!skipSidebar) renderSidebar();
    renderGrid(vis);
    renderInspector(vis);
    els.gridWrap.scrollTop = gridY;
    els.inspector.scrollTop = inspY;
    if (!skipSidebar) els.projList.scrollTop = projY;
  }

  function initLibraryResizers() {
    const sbSpec = {
      handle: els.sidebarResizer,
      target: els.sidebar,
      cssVar: "--lib-sb-width",
      storageKey: "bromidelab.libSidebarWidth",
      defaultVal: 262,
      min: 200,
      maxFn: () => {
        const inspW = showInspector && els.inspector && getComputedStyle(els.inspector).display !== "none"
          ? els.inspector.getBoundingClientRect().width
          : 0;
        return Math.max(200, Math.min(480, window.innerWidth - inspW - 320));
      },
      dir: 1,
      currentVal: 262,
    };
    const inspSpec = {
      handle: els.inspResizer,
      target: els.inspector,
      cssVar: "--lib-insp-width",
      storageKey: "bromidelab.libInspWidth",
      defaultVal: 288,
      min: 220,
      maxFn: () => {
        const sbW = els.sidebar ? els.sidebar.getBoundingClientRect().width : 262;
        return Math.max(220, Math.min(520, window.innerWidth - sbW - 320));
      },
      dir: -1,
      currentVal: 288,
    };
    const specs = [sbSpec, inspSpec];
    const readSaved = (k, fb) => {
      try {
        const n = Number.parseFloat(localStorage.getItem(k) || "");
        return Number.isFinite(n) ? n : fb;
      } catch {
        return fb;
      }
    };
    const writeSaved = (k, v) => {
      try { localStorage.setItem(k, String(Math.round(v))); } catch {}
    };
    const applySize = (spec, raw, persist = false) => {
      const hi = Math.max(spec.min, spec.maxFn());
      const val = Math.round(Math.max(spec.min, Math.min(hi, raw)));
      spec.currentVal = val;
      els.inner.style.setProperty(spec.cssVar, `${val}px`);
      spec.handle?.setAttribute("aria-valuemin", String(spec.min));
      spec.handle?.setAttribute("aria-valuemax", String(hi));
      spec.handle?.setAttribute("aria-valuenow", String(val));
      if (persist) writeSaved(spec.storageKey, val);
    };
    const syncAll = () => {
      for (const s of specs) {
        if (s.handle && s.target) applySize(s, readSaved(s.storageKey, s.defaultVal), false);
      }
    };
    syncAll();
    for (const spec of specs) {
      if (!spec.handle || !spec.target) continue;
      let dragging = false;
      let startX = 0;
      let startW = 0;
      spec.handle.addEventListener("pointerdown", (ev) => {
        if (ev.button !== 0) return;
        ev.preventDefault();
        dragging = true;
        startX = ev.clientX;
        startW = spec.target.getBoundingClientRect().width;
        spec.handle.classList.add("dragging");
        document.body.classList.add("is-resizing-pane", "is-resizing-v");
        spec.handle.setPointerCapture(ev.pointerId);
      });
      spec.handle.addEventListener("pointermove", (ev) => {
        if (!dragging) return;
        applySize(spec, startW + (ev.clientX - startX) * spec.dir, false);
      });
      const end = () => {
        if (!dragging) return;
        dragging = false;
        spec.handle.classList.remove("dragging");
        document.body.classList.remove("is-resizing-pane", "is-resizing-v");
        writeSaved(spec.storageKey, spec.currentVal);
      };
      spec.handle.addEventListener("pointerup", end);
      spec.handle.addEventListener("pointercancel", end);
      spec.handle.addEventListener("lostpointercapture", end);
      spec.handle.addEventListener("dblclick", () => applySize(spec, spec.defaultVal, true));
      spec.handle.addEventListener("keydown", (ev) => {
        const step = ev.shiftKey ? 32 : 12;
        let delta = 0;
        if (ev.key === "ArrowLeft") delta = -step * spec.dir;
        else if (ev.key === "ArrowRight") delta = step * spec.dir;
        else return;
        ev.preventDefault();
        const cur = Number.isFinite(spec.currentVal) ? spec.currentVal : readSaved(spec.storageKey, spec.defaultVal);
        applySize(spec, cur + delta, true);
      });
    }
    const onWindowResize = () => {
      if (rootEl.hidden || resizeRaf) return;
      resizeRaf = requestAnimationFrame(() => {
        resizeRaf = 0;
        syncAll();
        if (!els.filterPop.hidden) positionPop(els.filterPop, els.filterBtn, "bottom-end");
        if (els.lightbox && !els.lightbox.hidden) syncLbTop();
      });
    };
    window.addEventListener("resize", onWindowResize);
    return () => window.removeEventListener("resize", onWindowResize);
  }
  const teardownResize = initLibraryResizers();

  function positionPop(pop, anchor, placement) {
    const r = anchor.getBoundingClientRect();
    const pad = 10;
    pop.style.insetBlockStart = "";
    pop.style.insetBlockEnd = "";
    pop.style.insetInlineStart = "";
    pop.style.insetInlineEnd = "";
    if (placement === "bottom-end") {
      pop.style.top = `${Math.min(window.innerHeight - pad - 120, Math.round(r.bottom + 6))}px`;
      pop.style.left = `${Math.max(pad, Math.min(window.innerWidth - 292, Math.round(r.right - 280)))}px`;
    } else {
      const spaceAbove = r.top - pad;
      if (spaceAbove >= 180) {
        pop.style.top = "";
        pop.style.bottom = `${Math.max(pad, Math.round(window.innerHeight - r.top + 6))}px`;
      } else {
        pop.style.bottom = "";
        pop.style.top = `${Math.round(r.bottom + 6)}px`;
      }
      pop.style.left = `${Math.max(pad, Math.min(window.innerWidth - 372, Math.round(r.left)))}px`;
    }
  }

  // Event wiring
  const togglePop = (pop, anchor, placement) => (e) => {
    e.stopPropagation();
    const open = pop.hidden;
    els.filterPop.hidden = true;
    if (open) {
      positionPop(pop, anchor, placement);
      pop.hidden = false;
    }
  };
  els.filterBtn.addEventListener("click", togglePop(els.filterPop, els.filterBtn, "bottom-end"));
  const onDocClick = (e) => {
    if (!els.filterPop.hidden && !els.filterPop.contains(e.target) && e.target !== els.filterBtn) els.filterPop.hidden = true;
  };
  // Rubber-band marquee drag selection on the Library grid.
  let mq = null;
  let mqRaf = 0;
  let suppressNextGridClick = false;
  const finishMarquee = (commit) => {
    if (!mq) return;
    const state = mq;
    mq = null;
    if (mqRaf) { cancelAnimationFrame(mqRaf); mqRaf = 0; }
    els.marquee.hidden = true;
    document.body.classList.remove("is-marquee-drag");
    window.removeEventListener("pointermove", onMqMove);
    window.removeEventListener("pointerup", onMqUp);
    window.removeEventListener("pointercancel", onMqCancel);
    if (!state.active) return;
    suppressNextGridClick = true;
    setTimeout(() => { suppressNextGridClick = false; }, 0);
    if (commit) {
      selected = state.nextSel;
      syncSelectionUI();
    } else {
      syncSelectionUI();
    }
  };
  const renderMarqueeFrame = () => {
    mqRaf = 0;
    if (!mq || !mq.active) return;
    const bounds = els.gridWrap.getBoundingClientRect();
    const x0 = Math.max(bounds.left, Math.min(mq.startX, mq.curX));
    const x1 = Math.min(bounds.right, Math.max(mq.startX, mq.curX));
    const y0 = Math.max(bounds.top, Math.min(mq.startY, mq.curY));
    const y1 = Math.min(bounds.bottom, Math.max(mq.startY, mq.curY));
    els.marquee.style.left = `${x0}px`;
    els.marquee.style.top = `${y0}px`;
    els.marquee.style.width = `${Math.max(0, x1 - x0)}px`;
    els.marquee.style.height = `${Math.max(0, y1 - y0)}px`;
    const nextSel = new Set(mq.baseSel);
    els.gridWrap.querySelectorAll(".lib-card").forEach((c) => {
      if (c.closest(".lib-grid[hidden]")) return;
      const r = c.getBoundingClientRect();
      const hit = r.right > x0 && r.left < x1 && r.bottom > y0 && r.top < y1;
      if (!hit) return;
      const pid = c.dataset.photoId;
      const p = pid ? store.photoById(pid) : null;
      if (c.classList.contains("is-stack") && p?.burst_id) {
        const members = lastBurstMap.get(p.burst_id) || [p];
        for (const m of members) nextSel.add(m.photo_id);
      } else if (pid) {
        nextSel.add(pid);
      }
    });
    mq.nextSel = nextSel;
    els.gridWrap.querySelectorAll(".lib-card").forEach((c) => {
      const pid = c.dataset.photoId;
      const p = pid ? store.photoById(pid) : null;
      const isStackCard = c.classList.contains("is-stack") && p?.burst_id;
      const members = isStackCard ? (lastBurstMap.get(p.burst_id) || []) : [];
      const stackSel = isStackCard && members.length > 0 && members.every((m) => nextSel.has(m.photo_id));
      c.classList.toggle("selected", Boolean((pid && nextSel.has(pid)) || stackSel));
    });
  };
  const onMqMove = (ev) => {
    if (!mq) return;
    mq.curX = ev.clientX;
    mq.curY = ev.clientY;
    if (!mq.active) {
      if (Math.hypot(mq.curX - mq.startX, mq.curY - mq.startY) < 5) return;
      mq.active = true;
      els.marquee.hidden = false;
      document.body.classList.add("is-marquee-drag");
    }
    ev.preventDefault();
    if (!mqRaf) mqRaf = requestAnimationFrame(renderMarqueeFrame);
  };
  const onMqUp = (ev) => {
    if (!mq) return;
    if (mq.active) {
      mq.curX = ev.clientX;
      mq.curY = ev.clientY;
      renderMarqueeFrame();
    }
    finishMarquee(true);
  };
  const onMqCancel = () => finishMarquee(false);
  els.gridWrap.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || rootEl.hidden) return;
    if (ev.target.closest("button, input, select, a, .lib-stack-expand-btn, .lib-hover-acts, .lib-more-row")) return;
    const additive = ev.shiftKey || ev.metaKey || ev.ctrlKey;
    mq = {
      startX: ev.clientX,
      startY: ev.clientY,
      curX: ev.clientX,
      curY: ev.clientY,
      active: false,
      baseSel: additive ? new Set(selected) : new Set(),
      nextSel: new Set(selected),
    };
    window.addEventListener("pointermove", onMqMove);
    window.addEventListener("pointerup", onMqUp);
    window.addEventListener("pointercancel", onMqCancel);
  });
  els.gridWrap.addEventListener("click", (ev) => {
    if (!suppressNextGridClick) return;
    suppressNextGridClick = false;
    ev.stopPropagation();
    ev.preventDefault();
  }, true);
  els.gridWrap.addEventListener("click", (ev) => {
    if (ev.target.closest(".lib-card, .lib-burst-head, .lib-more-row, button, input, select, a, dialog")) return;
    if (selected.size > 0) {
      selected.clear();
      lastClickId = null;
      syncSelectionUI();
    }
  });

  const onDocKeydown = (e) => {
    if (rootEl.hidden || e.key !== "Escape") return;
    if (mq?.active) {
      finishMarquee(false);
      return;
    }
    if (document.querySelector("dialog[open]")) return;
    if (els.lightbox && !els.lightbox.hidden && els.lightbox.classList.contains("is-open")) {
      closeLightbox();
      return;
    }
    if (!els.filterPop.hidden) {
      els.filterPop.hidden = true;
      return;
    }
    if (selected.size > 0) {
      selected.clear();
      lastClickId = null;
      syncSelectionUI();
    }
  };
  document.addEventListener("click", onDocClick);
  document.addEventListener("keydown", onDocKeydown);

  rootEl.querySelectorAll("[data-lib-status]").forEach((btn) => {
    btn.addEventListener("click", () => {
      statusFilter = btn.dataset.libStatus;
      rootEl.querySelectorAll("[data-lib-status]").forEach((x) => {
        const on = x === btn;
        x.classList.toggle("active", on);
        x.setAttribute("aria-pressed", on ? "true" : "false");
      });
      render({ resetScroll: true });
    });
  });
  els.groupBySel.addEventListener("change", () => {
    groupBy = els.groupBySel.value;
    collapsedGroups.clear();
    render({ resetScroll: true });
  });
  els.sortSel.addEventListener("change", () => { sortBy = els.sortSel.value; render({ resetScroll: true }); });
  els.monthSel.addEventListener("change", () => { monthFilter = els.monthSel.value; dayFilter = ""; render({ resetScroll: true, forceFilters: true }); });
  els.daySel.addEventListener("change", () => { dayFilter = els.daySel.value; render({ resetScroll: true }); });
  els.locSel.addEventListener("change", () => { locFilter = els.locSel.value; render({ resetScroll: true }); });
  els.camSel.addEventListener("change", () => { camFilter = els.camSel.value; render({ resetScroll: true }); });
  els.isoSel.addEventListener("change", () => { isoFilter = els.isoSel.value; render({ resetScroll: true }); });
  const resetAllFilters = (ev) => {
    ev?.stopPropagation?.();
    monthFilter = dayFilter = locFilter = camFilter = isoFilter = "";
    els.isoSel.value = "";
    render({ resetScroll: true, forceFilters: true });
  };
  els.clearFiltersBtn?.addEventListener("click", resetAllFilters);
  els.popResetFiltersBtn?.addEventListener("click", resetAllFilters);
  els.sizeRange.addEventListener("input", () => setTileSize(Number(els.sizeRange.value)));
  let zoomRaf = 0;
  let zoomEndTimer = null;
  let zoomPendingDy = 0;
  let zoomAnchor = null;
  const flushGridZoom = () => {
    zoomRaf = 0;
    const dy = zoomPendingDy;
    zoomPendingDy = 0;
    if (!dy) return;
    const gridRect = els.gridWrap.getBoundingClientRect();
    let anchorEl = zoomAnchor?.el && zoomAnchor.el.isConnected ? zoomAnchor.el : null;
    if (anchorEl && anchorEl.closest(".lib-grid[hidden]")) anchorEl = null;
    const nextSize = tileSize * Math.exp(-Math.max(-90, Math.min(90, dy)) * 0.008);
    setTileSize(nextSize, { sync: true });
    if (anchorEl && zoomAnchor) {
      const newRect = anchorEl.getBoundingClientRect();
      els.gridWrap.scrollTop += (newRect.top + zoomAnchor.fracY * newRect.height) - (gridRect.top + zoomAnchor.offset);
    }
  };
  els.gridWrap.addEventListener("wheel", (e) => {
    if (!e.ctrlKey && !e.metaKey) return;
    e.preventDefault();
    e.stopPropagation();
    const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 240 : e.deltaY;
    if (!zoomAnchor) {
      const gridRect = els.gridWrap.getBoundingClientRect();
      let anchorCard = document.elementFromPoint(e.clientX, e.clientY)?.closest?.(".lib-card") || null;
      if (!anchorCard || !els.gridWrap.contains(anchorCard)) {
        anchorCard = null;
        let bestDist = Infinity;
        const cards = els.gridWrap.querySelectorAll(".lib-card");
        for (const c of cards) {
          if (c.closest(".lib-grid[hidden]")) continue;
          const r = c.getBoundingClientRect();
          if (r.height < 1 || r.bottom < gridRect.top || r.top > gridRect.bottom) continue;
          const d = Math.abs((r.top + r.height * 0.5) - e.clientY);
          if (d < bestDist) { bestDist = d; anchorCard = c; }
        }
      }
      if (anchorCard) {
        const rect = anchorCard.getBoundingClientRect();
        const fracY = Math.max(0, Math.min(1, (e.clientY - rect.top) / Math.max(1, rect.height)));
        zoomAnchor = { el: anchorCard, fracY, offset: (rect.top + fracY * rect.height) - gridRect.top };
      }
    }
    zoomPendingDy += dy;
    els.gridWrap.classList.add("is-zooming");
    if (zoomEndTimer) clearTimeout(zoomEndTimer);
    zoomEndTimer = setTimeout(() => {
      zoomEndTimer = null;
      zoomAnchor = null;
      els.gridWrap.classList.remove("is-zooming");
    }, 140);
    if (!zoomRaf) zoomRaf = requestAnimationFrame(flushGridZoom);
  }, { passive: false });
  els.gridWrap.addEventListener("scroll", () => {
    if (renderedEntryCount >= activeGroups.length) return;
    if (els.gridWrap.scrollTop + els.gridWrap.clientHeight + 600 >= els.gridWrap.scrollHeight) {
      appendMoreGridEntries();
    }
  }, { passive: true });

  els.selPickBtn.addEventListener("click", () => {
    const ids = [...selected];
    if (!ids.length) return;
    const allPicked = ids.every((id) => cullOf(store.photoById(id)) === "picked");
    void runBatchCull(ids, allPicked ? "unflagged" : "picked");
  });
  els.selRejBtn.addEventListener("click", () => {
    const ids = [...selected];
    if (!ids.length) return;
    const allRej = ids.every((id) => cullOf(store.photoById(id)) === "rejected");
    void runBatchCull(ids, allRej ? "unflagged" : "rejected");
  });
  els.selectAllBtn.addEventListener("click", () => {
    if (!lastVisible.length) return;
    selected = new Set(lastVisible.map((p) => p.photo_id));
    lastClickId = lastVisible[0].photo_id;
    syncSelectionUI();
  });
  els.selClearBtn.addEventListener("click", () => {
    selected.clear();
    lastClickId = null;
    syncSelectionUI();
  });
  els.newProjBtn.addEventListener("click", () => onCreateProject?.());
  els.clearPicksBtn?.addEventListener("click", async () => {
    if (store.state.photosComplete === false) return;
    const ids = (store.state.photos || []).filter((p) => cullOf(p) === "picked").map((p) => p.photo_id);
    if (!ids.length) return;
    if (ids.length >= 10) {
      const ok = await confirmAction({
        title: "Clear All Picks",
        message: `Clear ${ids.length} picks? You can undo with ⌘Z.`,
        confirmLabel: `Clear ${ids.length} Picks`,
      });
      if (!ok) return;
    }
    void runBatchCull(ids, "unflagged", { action: "clear_picks" });
  });
  els.clearRejectsBtn?.addEventListener("click", async () => {
    if (store.state.photosComplete === false) return;
    const ids = (store.state.photos || []).filter((p) => cullOf(p) === "rejected").map((p) => p.photo_id);
    if (!ids.length) return;
    if (ids.length >= 10) {
      const ok = await confirmAction({
        title: "Clear All Rejects",
        message: `Clear ${ids.length} rejects? You can undo with ⌘Z.`,
        confirmLabel: `Clear ${ids.length} Rejects`,
      });
      if (!ok) return;
    }
    void runBatchCull(ids, "unflagged", { action: "clear_rejects" });
  });
  els.developPickedBtn?.addEventListener("click", () => onOpenDevelopPhoto?.(null));

  function applyMetaProgress(data) {
    if (!data || data.project_id !== store.state.projectId) return;
    let changedMeta = false;
    if (data.updates && typeof data.updates === "object") {
      for (const [pid, meta] of Object.entries(data.updates)) {
        const p = store.photoById(pid);
        if (p) {
          p.meta = meta;
          changedMeta = true;
        }
      }
    }
    let burstsChanged = false;
    if (data.bursts && typeof data.bursts === "object") {
      for (const p of store.state.photos) {
        const nextB = data.bursts[p.photo_id] || null;
        if (p.burst_id !== nextB) {
          p.burst_id = nextB;
          burstsChanged = true;
        }
      }
    }
    if (data.running) {
      store.setBgBusy("meta_index", `EXIF ${data.done}/${data.total}…`);
    } else {
      store.clearBgBusy("meta_index");
    }
    if (rootEl.hidden) {
      dirtyWhileHidden = true;
      return;
    }
    if (!data.running) {
      if (metaTimer) { clearTimeout(metaTimer); metaTimer = null; }
      render({ forceFilters: true, skipSidebar: true });
    } else if ((burstsChanged || changedMeta) && !metaTimer) {
      metaTimer = setTimeout(() => {
        metaTimer = null;
        if (!rootEl.hidden) render({ forceFilters: true, skipSidebar: true });
      }, 750);
    }
  }

  return {
    render,
    syncCullUI,
    refreshProjects,
    applyMetaProgress,
    resetViewState,
    updateThumbForPhoto,
    onRenderDone,
    flushIfDirty: () => { if (dirtyWhileHidden && !rootEl.hidden) render({ forceFilters: true }); },
    refreshAfterAppend: () => {
      if (rootEl.hidden) { dirtyWhileHidden = true; return; }
      if (mq?.active) return;
      render({ forceFilters: true, skipSidebar: true });
    },
    setSelected: (ids) => { selected = new Set(ids); },
    destroy: () => {
      if (warmTimer) clearTimeout(warmTimer);
      if (warmAbort) { try { warmAbort.abort(); } catch {} }
      if (metaTimer) clearTimeout(metaTimer);
      if (projectsRetryTimer) clearTimeout(projectsRetryTimer);
      if (projectsAbort) { try { projectsAbort.abort(); } catch {} }
      if (zoomEndTimer) clearTimeout(zoomEndTimer);
      if (zoomRaf) cancelAnimationFrame(zoomRaf);
      if (tileRaf) cancelAnimationFrame(tileRaf);
      if (resizeRaf) cancelAnimationFrame(resizeRaf);
      if (mqRaf) cancelAnimationFrame(mqRaf);
      closeLightbox({ immediate: true });
      finishMarquee(false);
      if (confirmResolve) {
        const resolve = confirmResolve;
        confirmResolve = null;
        resolve(false);
      }
      confirmDlg?.remove();
      confirmDlg = null;
      document.removeEventListener("click", onDocClick);
      document.removeEventListener("keydown", onDocKeydown);
      teardownResize?.();
    },
  };
}
