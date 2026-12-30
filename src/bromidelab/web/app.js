/**
 * BromideLab Modular Studio Controller (ES Module).
 * Wires Control API, Single-SSE EventsClient, 2-Tier LRU MediaCache, and Fenced Store.
 */

import * as api from "./api.js";
import { EventsClient } from "./events.js";
import { MediaCache } from "./cache.js";
import { createStore, cloneObj, DEFAULT_CURVE, nextGestureId } from "./state.js";
import { createLibraryView } from "./library.js";
import {
  isFinalMediaUrl,
  classifyRenderDoneEvent,
  shouldEndPaintOnSwap,
  waitForImgPaint,
} from "./loader_guard.js";
import {
  SHORTCUT_REGISTRY,
  MOUSE_GESTURES,
  RESERVED_OS_COMBOS,
  SETTINGS_TREE_GROUPS,
  getDefaultShortcutMap,
  loadShortcutMap,
  saveShortcutMap,
  comboFromEvent,
  formatCombo,
  eventMatchesCombo,
  extractSelectedEdits,
  applySelectedEdits,
  hasPhotoCrop,
  isPhotoEdited,
  rgbToHueDeg,
  nearestHslBand,
} from "./ux_helpers.js";

/* ---- Constants & Develop Definitions ---- */

const SLIDER_GROUPS = {
  light: [
    { key: "exposure_ev", label: "Exposure", min: -5.0, max: 5.0, step: 0.05, def: 0.0, bipolar: true, fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} EV` },
    { key: "contrast", label: "Contrast", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "highlights", label: "Highlights", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "shadows", label: "Shadows", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "whites", label: "Whites", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "blacks", label: "Blacks", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
  ],
  color: [
    {
      key: "wb_temp_k",
      label: "Temp (WB)",
      min: -5000,
      max: 5000,
      step: 25,
      def: 0,
      bipolar: true,
      fmt: (v) => {
        const k = store?.activePhoto?.()?.telemetry?.as_shot_kelvin;
        if (Number.isFinite(k) && k > 0) return `${Math.max(1500, Math.min(50000, Math.round(k + v)))} K`;
        return `${v >= 0 ? "+" : ""}${Math.round(v)} K`;
      },
    },
    { key: "wb_tint", label: "Tint (G↔M)", min: -50, max: 50, step: 1, def: 0, bipolar: true, fmt: (v) => `${v >= 0 ? "+" : ""}${Math.round(v)}` },
    { key: "vibrance", label: "Vibrance", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "saturation", label: "Saturation", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
  ],
  effects: [
    { key: "clarity", label: "Clarity", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "dehaze", label: "Dehaze", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "vignette", label: "Vignette", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "vignette_midpoint", label: "Vignette Midpoint", min: 15, max: 85, step: 1, def: 50, bipolar: false, fmt: (v) => `${Math.round(v)}%` },
  ],
  border: [
    { key: "border_top_pct", label: "Top", min: 0, max: 35, step: 0.5, def: 0, bipolar: false, fmt: (v) => `${Number(v).toFixed(1)}%` },
    { key: "border_right_pct", label: "Right", min: 0, max: 35, step: 0.5, def: 0, bipolar: false, fmt: (v) => `${Number(v).toFixed(1)}%` },
    { key: "border_bottom_pct", label: "Bottom", min: 0, max: 35, step: 0.5, def: 0, bipolar: false, fmt: (v) => `${Number(v).toFixed(1)}%` },
    { key: "border_left_pct", label: "Left", min: 0, max: 35, step: 0.5, def: 0, bipolar: false, fmt: (v) => `${Number(v).toFixed(1)}%` },
  ],
  borderStamp: [
    { key: "border_stamp_size", label: "Text Size", min: 40, max: 220, step: 5, def: 100, bipolar: false, fmt: (v) => `${Math.round(v)}%` },
    { key: "border_stamp_tracking", label: "Letter Spacing", min: -5, max: 30, step: 1, def: 2, bipolar: false, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}%` },
  ],
  detail: [
    { key: "sharpening", label: "Sharpen", min: 0, max: 100, step: 1, def: 0, bipolar: false, fmt: (v) => `${Math.round(v)}` },
    { key: "chroma_nr", label: "Color Noise Reduction", min: 0, max: 100, step: 1, def: 0, bipolar: false, fmt: (v) => `${Math.round(v)}` },
    { key: "luma_nr", label: "Noise Reduction", min: 0, max: 100, step: 1, def: 0, bipolar: false, fmt: (v) => `${Math.round(v)}` },
  ],
  optics: [
    { key: "halation", label: "Halation", min: 0, max: 100, step: 1, def: 0, bipolar: false, fmt: (v) => `${Math.round(v)}%` },
    { key: "halation_threshold", label: "Halation Threshold", min: 0, max: 100, step: 1, def: 55, bipolar: false, fmt: (v) => `${Math.round(v)}` },
    { key: "halation_spread", label: "Halation Spread", min: 15, max: 100, step: 1, def: 50, bipolar: false, fmt: (v) => `${Math.round(v)}%` },
    { key: "bloom", label: "Lens Bloom", min: 0, max: 100, step: 1, def: 0, bipolar: false, fmt: (v) => `${Math.round(v)}%` },
    { key: "bloom_radius", label: "Bloom Spread", min: 15, max: 100, step: 1, def: 55, bipolar: false, fmt: (v) => `${Math.round(v)}%` },
  ],
  grain: [
    { key: "grain_density", label: "Grain Density", min: 0, max: 100, step: 1, def: 0, bipolar: false, fmt: (v) => `${Math.round(v)}%` },
    { key: "grain_size", label: "Grain Size", min: 0, max: 100, step: 1, def: 35, bipolar: false, fmt: (v) => `${Math.round(v)}` },
    { key: "grain_roughness", label: "Grain Roughness", min: 0, max: 100, step: 1, def: 50, bipolar: false, fmt: (v) => `${Math.round(v)}` },
  ],
  grading: [
    { key: "grade_shadows_lum", label: "Shadows Lum", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "grade_midtones_lum", label: "Midtones Lum", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "grade_highlights_lum", label: "Highlights Lum", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "grade_blending", label: "Blending", min: 0, max: 100, step: 1, def: 50, bipolar: false, fmt: (v) => `${Math.round(v)}` },
    { key: "grade_balance", label: "Balance", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
  ],
};

const ALL_TOP_SLIDERS = Object.values(SLIDER_GROUPS).flat();
const SETTINGS_STORAGE_KEY = "bromidelab_settings_v1";
const LAST_STRIP_POS_KEY = "bromidelab_last_strip_pos_v1";
const SESSION_TOKEN_STORAGE_KEY = "bromidelab_session_token_v1";
const ACCORDION_STORAGE_KEY = "bromidelab_develop_accordions_v1";

function getOrCreateWindowSessionToken() {
  try {
    const existing = sessionStorage.getItem(SESSION_TOKEN_STORAGE_KEY);
    if (existing) return existing;
  } catch {}
  const token =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID().replace(/-/g, "")
      : `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 14)}${Math.random().toString(36).slice(2, 14)}`;
  try { sessionStorage.setItem(SESSION_TOKEN_STORAGE_KEY, token); } catch {}
  return token;
}

const DEFAULT_SETTINGS = {
  theme: "obsidian",
  filmstrip_pos: "bottom",
  rail_pos: "right",
  enabled_stocks: null,
  preview_quality: "medium",
  cache_cap_gb: 10,
  export_include_metadata: true,
  export_meta_camera: true,
  export_meta_exposure: true,
  export_meta_location: true,
  export_meta_software: true,
};

const VALID_STRIP_POS = new Set(["bottom", "left", "right", "hidden"]);
const VALID_RAIL_POS = new Set(["right", "left"]);
const VALID_PREVIEW_QUALITIES = new Set(["low", "medium", "high"]);

const THEME_COLOR_VAR_MAP = {
  bg: "--bg-solid",
  bg_bar: "--bg-bar-solid",
  bg_panel: "--bg-panel-solid",
  bg_card: "--bg-card-solid",
  bg_input: "--bg-input-solid",
  bg_hover: "--bg-hover",
  bg_summary: "--bg-summary",
  bg_stage: "--bg-stage",
  bg_well: "--bg-well",
  border: "--border",
  border_strong: "--border-strong",
  text: "--text",
  muted: "--muted",
  accent: "--amber",
  accent_hover: "--amber-hover",
  accent_contrast: "--accent-contrast",
  teal: "--teal",
  sage: "--sage",
  sage_contrast: "--sage-contrast",
  crimson: "--crimson",
  scroll_track: "--scroll-track",
  scroll_thumb: "--scroll-thumb",
  slider_track: "--slider-track",
  slider_thumb: "--slider-thumb",
};

const HSL_META = {
  red: { label: "Red", color: "#e64f48" },
  orange: { label: "Orange", color: "#eb8b38" },
  yellow: { label: "Yellow", color: "#e6ca3b" },
  green: { label: "Green", color: "#4dbb68" },
  aqua: { label: "Aqua", color: "#3ebfb6" },
  blue: { label: "Blue", color: "#4b85e6" },
  purple: { label: "Purple", color: "#9a5ce6" },
  magenta: { label: "Magenta", color: "#db53a8" },
};

const $ = (id) => document.getElementById(id);

const els = {
  studioShell: document.querySelector(".studio-shell"),
  libraryRoot: $("libraryRoot"),
  workspace: $("workspace"),
  modeLibraryBtn: $("modeLibraryBtn"),
  modeDevelopBtn: $("modeDevelopBtn"),
  pickedModeCnt: $("pickedModeCnt"),
  stripScopeBar: $("stripScopeBar"),
  stripScopeLabel: $("stripScopeLabel"),
  stripEditPicksBtn: $("stripEditPicksBtn"),
  openSettingsBtn: $("openSettingsBtn"),
  aboutBtn: $("aboutBtn"),
  aboutDialog: $("aboutDialog"),
  activityLogPopover: $("activityLogPopover"),
  activityLogList: $("activityLogList"),
  copyLogBtn: $("copyLogBtn"),
  clearLogBtn: $("clearLogBtn"),
  toastPill: $("toastPill"),
  zebraOverlayCanvas: $("zebraOverlayCanvas"),
  cropGridOverlay: $("cropGridOverlay"),
  cropGridSelect: $("cropGridSelect"),
  horizonToolBtn: $("horizonToolBtn"),
  horizonLineSvg: $("horizonLineSvg"),
  horizonLine: $("horizonLine"),
  horizonPtA: $("horizonPtA"),
  horizonPtB: $("horizonPtB"),
  curveCoordReadout: $("curveCoordReadout"),
  hslPickerBtn: $("hslPickerBtn"),
  settingsTreeDialog: $("settingsTreeDialog"),
  settingsTreeTitle: $("settingsTreeTitle"),
  settingsTreeSub: $("settingsTreeSub"),
  settingsTreeGrid: $("settingsTreeGrid"),
  settingsTreeApplyBtn: $("settingsTreeApplyBtn"),
  treeSelectAllBtn: $("treeSelectAllBtn"),
  treeSelectNoneBtn: $("treeSelectNoneBtn"),
  shortcutsDialogGrid: $("shortcutsDialogGrid"),
  mouseGesturesGrid: $("mouseGesturesGrid"),
  shortcutConfigList: $("shortcutConfigList"),
  shortcutConfigMsg: $("shortcutConfigMsg"),
  resetShortcutsBtn: $("resetShortcutsBtn"),
  openFilmSettingsBtn: $("openFilmSettingsBtn"),
  folderLabel: $("folderLabel"),
  emptyOpenProjectBtn: $("emptyOpenProjectBtn"),
  emptyStage: $("emptyStage"),
  emptyStageTitle: $("emptyStageTitle"),
  emptyStageSub: $("emptyStageSub"),
  exifBar: $("exifBar"),
  backpressurePill: $("backpressurePill"),
  activityStatus: $("activityStatus"),
  activitySpinner: $("activitySpinner"),
  renderTiming: $("renderTiming"),
  undoBtn: $("undoBtn"),
  redoBtn: $("redoBtn"),
  copyEditsBtn: $("copyEditsBtn"),
  pasteEditsBtn: $("pasteEditsBtn"),
  syncAllBtn: $("syncAllBtn"),
  shortcutsBtn: $("shortcutsBtn"),
  openExportBtn: $("openExportBtn"),
  resetAllBtn: $("resetAllBtn"),
  resetPhotoBtn: $("resetPhotoBtn"),
  beforeHoldBtn: $("beforeHoldBtn"),
  cropToolBtn: $("cropToolBtn"),
  activeStockPill: $("activeStockPill"),
  zoomFitBtn: $("zoomFitBtn"),
  zoomOutBtn: $("zoomOutBtn"),
  zoomReadout: $("zoomReadout"),
  zoomInBtn: $("zoomInBtn"),
  zoom100Btn: $("zoom100Btn"),
  stage: $("stage"),
  stagePan: $("stagePan"),
  compareFrame: $("compareFrame"),
  stageOrigImg: $("stageOrigImg"),
  stageEditImg: $("stageEditImg"),
  roiOverlayImg: $("roiOverlayImg"),
  roiTileLayer: $("roiTileLayer"),
  roiTileVignette: $("roiTileVignette"),
  wipeDivider: $("wipeDivider"),
  beforeBadge: $("beforeBadge"),
  afterBadge: $("afterBadge"),
  sideFrame: $("sideFrame"),
  sideOrigImg: $("sideOrigImg"),
  sideEditImg: $("sideEditImg"),
  sideEditTag: $("sideEditTag"),
  cropOverlay: $("cropOverlay"),
  cropFloatingBar: $("cropFloatingBar"),
  straightenRuler: $("straightenRuler"),
  straightenScale: $("straightenScale"),
  straightenVal: $("straightenVal"),
  straightenResetBtn: $("straightenResetBtn"),
  cropBox: $("cropBox"),
  cropDimsHint: $("cropDimsHint"),
  cropResetBtn: $("cropResetBtn"),
  cropCancelBtn: $("cropCancelBtn"),
  cropApplyBtn: $("cropApplyBtn"),
  metaFile: $("metaFile"),
  metaExif: $("metaExif"),
  metaDims: $("metaDims"),
  metaEv: $("metaEv"),
  metaClip: $("metaClip"),
  metaQuarantine: $("metaQuarantine"),
  reanalyzeBtn: $("reanalyzeBtn"),
  markExportBtn: $("markExportBtn"),
  markExportLabel: $("markExportLabel"),
  railResizer: $("railResizer"),
  stripResizer: $("stripResizer"),
  developRail: $("developRail"),
  filmstripBar: $("filmstripBar"),
  filmstrip: $("filmstrip"),
  histCanvas: $("histCanvas"),
  clipShadowLed: $("clipShadowLed"),
  clipHighLed: $("clipHighLed"),
  stockGrid: $("stockGrid"),
  scannerWrap: $("scannerWrap"),
  scannerBar: $("scannerBar"),
  stockStrengthWrap: $("stockStrengthWrap"),
  slidersLight: $("slidersLight"),
  slidersColor: $("slidersColor"),
  slidersEffects: $("slidersEffects"),
  slidersDetail: $("slidersDetail"),
  slidersBorder: $("slidersBorder"),
  slidersBorderStamp: $("slidersBorderStamp"),
  slidersHsl: $("slidersHsl"),
  slidersGrading: $("slidersGrading"),
  slidersOptics: $("slidersOptics"),
  slidersGrain: $("slidersGrain"),
  grainCurveCanvas: $("grainCurveCanvas"),
  grainCoordReadout: $("grainCoordReadout"),
  resetGrainCurveBtn: $("resetGrainCurveBtn"),
  curveCanvas: $("curveCanvas"),
  curveChannelBar: $("curveChannelBar"),
  resetCurveBtn: $("resetCurveBtn"),
  hslBandBar: $("hslBandBar"),
  hslActiveBandLabel: $("hslActiveBandLabel"),
  resetHslBandBtn: $("resetHslBandBtn"),
  wheelCanvas: $("wheelCanvas"),
  wheelReadout: $("wheelReadout"),
  resetZoneWheelBtn: $("resetZoneWheelBtn"),
  borderLinkedToggle: $("borderLinkedToggle"),
  borderWhiteBtn: $("borderWhiteBtn"),
  borderBlackBtn: $("borderBlackBtn"),
  borderColorPicker: $("borderColorPicker"),
  borderStampOverlay: $("borderStampOverlay"),
  borderStampEnabled: $("borderStampEnabled"),
  borderStampControls: $("borderStampControls"),
  borderStampTimestamp: $("borderStampTimestamp"),
  borderStampDateFormat: $("borderStampDateFormat"),
  borderStampLocation: $("borderStampLocation"),
  borderStampCamera: $("borderStampCamera"),
  borderStampEmulsion: $("borderStampEmulsion"),
  borderStampFilename: $("borderStampFilename"),
  borderStampCustom: $("borderStampCustom"),
  borderStampPosition: $("borderStampPosition"),
  borderStampFont: $("borderStampFont"),
  borderStampStyle: $("borderStampStyle"),
  borderStampAutoBtn: $("borderStampAutoBtn"),
  borderStampColorPicker: $("borderStampColorPicker"),
  borderStampHint: $("borderStampHint"),
  rotLeftBtn: $("rotLeftBtn"),
  rotRightBtn: $("rotRightBtn"),
  flipHBtn: $("flipHBtn"),
  exportDialog: $("exportDialog"),
  exportForm: $("exportForm"),
  expScope: $("expScope"),
  expFormat: $("expFormat"),
  expQuality: $("expQuality"),
  expQualityVal: $("expQualityVal"),
  expMaxEdge: $("expMaxEdge"),
  expColorSpace: $("expColorSpace"),
  expOutDir: $("expOutDir"),
  expOverwrite: $("expOverwrite"),
  expBrowseDirBtn: $("expBrowseDirBtn"),
  expRevealBtn: $("expRevealBtn"),
  expMetaCats: $("expMetaCats"),
  expMetaCamera: $("expMetaCamera"),
  expMetaExposure: $("expMetaExposure"),
  expMetaLocation: $("expMetaLocation"),
  expMetaSoftware: $("expMetaSoftware"),
  cacheTotalBadge: $("cacheTotalBadge"),
  cacheDirCode: $("cacheDirCode"),
  cacheRevealBtn: $("cacheRevealBtn"),
  setCacheCapGb: $("setCacheCapGb"),
  cacheRefreshBtn: $("cacheRefreshBtn"),
  cacheClearUnusedBtn: $("cacheClearUnusedBtn"),
  cacheMgmtMsg: $("cacheMgmtMsg"),
  expIncludeMetadata: $("expIncludeMetadata"),
  expMetaHint: $("expMetaHint"),
  expMarkedSummary: $("expMarkedSummary"),
  expMarkAllBtn: $("expMarkAllBtn"),
  expClearMarksBtn: $("expClearMarksBtn"),
  expProgressWrap: $("expProgressWrap"),
  expProgress: $("expProgress"),
  expStatusText: $("expStatusText"),
  cancelExportBtn: $("cancelExportBtn"),
  runExportBtn: $("runExportBtn"),
  expCloseConfirm: $("expCloseConfirm"),
  expCloseKeepBtn: $("expCloseKeepBtn"),
  expCloseAbortBtn: $("expCloseAbortBtn"),
  shortcutsDialog: $("shortcutsDialog"),
  resetConfirmDialog: $("resetConfirmDialog"),
  settingsDialog: $("settingsDialog"),
  settingsNav: $("settingsNav"),
  resetSettingsBtn: $("resetSettingsBtn"),
  setThemeGroup: $("setThemeGroup"),
  reloadThemesBtn: $("reloadThemesBtn"),
  revealThemesDirBtn: $("revealThemesDirBtn"),
  customThemesDirCode: $("customThemesDirCode"),
  themesReloadMsg: $("themesReloadMsg"),
  enabledStocksCount: $("enabledStocksCount"),
  enableAllStocksBtn: $("enableAllStocksBtn"),
  setEnabledStocksGroup: $("setEnabledStocksGroup"),
  enabledStocksMsg: $("enabledStocksMsg"),
  setExportIncludeMeta: $("setExportIncludeMeta"),
  setExportMetaCamera: $("setExportMetaCamera"),
  setExportMetaExposure: $("setExportMetaExposure"),
  setExportMetaLocation: $("setExportMetaLocation"),
  setExportMetaSoftware: $("setExportMetaSoftware"),
  runtimeBackendBadge: $("runtimeBackendBadge"),
  rtRenderBackend: $("rtRenderBackend"),
  rtGpuAdapter: $("rtGpuAdapter"),
  rtDenoiser: $("rtDenoiser"),
  rtCpu: $("rtCpu"),
  rtMemory: $("rtMemory"),
  rtPlatform: $("rtPlatform"),
  rtIpc: $("rtIpc"),
  rtTileWorkers: $("rtTileWorkers"),
  rtFilmPresets: $("rtFilmPresets"),
  sessionConflictBanner: $("sessionConflictBanner"),
  sessionConflictMsg: $("sessionConflictMsg"),
  sessionTakeoverBtn: $("sessionTakeoverBtn"),
  backendCrashBanner: $("backendCrashBanner"),
  backendCrashMsg: $("backendCrashMsg"),
  backendReloadBtn: $("backendReloadBtn"),
  noticeDialog: $("noticeDialog"),
  noticeDlgIcon: $("noticeDlgIcon"),
  noticeDlgTitle: $("noticeDlgTitle"),
  noticeDlgMsg: $("noticeDlgMsg"),
  noticeDlgList: $("noticeDlgList"),
};

/* ---- Core Instances & Ephemeral UI State ---- */

const mediaCache = new MediaCache({ maxThumbs: 240, maxSwitching: 72, maxTiles: 480 });
const events = new EventsClient();
const sliderRefs = new Map();
const histOffscreen = document.createElement("canvas");
histOffscreen.width = 160;
histOffscreen.height = 100;
const wheelBgCanvas = document.createElement("canvas");
wheelBgCanvas.width = 164;
wheelBgCanvas.height = 164;

let activeCurveChannel = "rgb";
let activeHslBand = "red";
let activeGradeZone = "shadows";
let activeSettingsTab = "themes";
let runtimeInfo = null;
let runtimeRefreshInFlight = false;
let viewMode = "single";
let beforeHeld = false;
let cropMode = false;
let tempCrop = null;
let tempAspect = null;
let tempRotateDeg = 0;
let committedRotateDeg = 0;
let tempRotate90 = 0;
let committedRotate90 = 0;
let tempFlipH = false;
let committedFlipH = false;
let zebraShadow = false;
let zebraHighlight = false;
let horizonToolActive = false;
let hslPickActive = false;
let lastHistLuma = null;
let lastHistR = null;
let lastHistG = null;
let lastHistB = null;
let curveDragBaseHist = null;
let curveDragBasePts = null;
let shortcutMap = loadShortcutMap();
let rebindingActionId = null;
let settingsTreeMode = "copy";
let toastTimer = null;
const activityLogEntries = [];
const MAX_ACTIVITY_LOG = 80;
let zoomLevel = 1.0;
let panX = 0;
let panY = 0;
let zoomAnimTimer = null;
let zoomAnimCleanup = null;
let roiTimer = null;
let roiAbort = null;
let roiGen = 0;
let roiBox = null;
let roiObjectUrl = null;
let roiResizeObs = null;
const TILE_SIZE = 512;
const MAX_STALE_SIG_TILES = 48;
const TILE_EXCLUDED_KEYS = new Set([
  "crop_x", "crop_y", "crop_w", "crop_h", "crop_aspect",
  "rotate_deg", "vignette", "vignette_midpoint",
]);
let tileAbort = null;
let tilePrefetchAbort = null;
let tileGen = 0;
let warmTimer = null;
let warmAbort = null;
let warmGen = 0;
let warmPhotoId = null;
let warmBackendSentPhotoId = null;
let warmTilesKey = null;
let tileLayerPhotoId = null;
let tileLayerEditSig = null;
let tileLayerAllVisibleCovered = false;
/** @type {{w:number,h:number,ow:number,oh:number}|null} */
let lastStageEditDims = null;
let stageFitCache = null;
let lastTileRepositionSig = "";
let lastAppliedZoom = null;
/** @type {Map<string, HTMLImageElement>} cacheKey -> mounted <img> */
const mountedTiles = new Map();
/** @type {Map<string, {x0:number,y0:number,x1:number,y1:number}>} cacheKey -> normalized box */
const tileBoxes = new Map();
let settingsSaveTimer = null;
let refreshPanelResizers = () => {};
let exportPollTimer = null;
let openProjectSeq = 0;
let suppressNextSnapshotReload = false;
let lastLoadedBootId = "";
let waitingInitialSseResync = false;
let probingSseClose = false;
let workspaceLoadGen = 0;
let qualityReqGen = 0;
let qualityInfoAbort = null;
let expOutDirDirty = false;
let lastExportDir = "";
let exportStartedAtMs = 0;
let exportLastDone = 0;
const finishedExportIds = new Set();

const knownCullById = new Map();

function syncKnownCullMap(photos = store.state.photos) {
  if (!Array.isArray(photos)) return;
  for (const p of photos) {
    if (p?.photo_id) knownCullById.set(p.photo_id, photoCullStatus(p));
  }
}

const store = createStore({
  onActivityChange({ fgBusy, bgBusy, text }) {
    if (!els.activityStatus) return;
    els.activityStatus.dataset.busy = fgBusy ? "true" : "false";
    els.activityStatus.dataset.bgBusy = bgBusy ? "true" : "false";
    if (els.activitySpinner) els.activitySpinner.hidden = !fgBusy;
    if (els.renderTiming) els.renderTiming.textContent = text;
  },
  onPhotoUpdated(photoId, { resp, fromUndo, fromRedo, fromPush, hasMore, actionSeq } = {}) {
    const p = store.photoById(photoId);
    if (!p) return;
    if (resp?.is_batch && Array.isArray(resp.updated)) {
      if (resp.is_cull_only) {
        for (const u of resp.updated) {
          const item = store.photoById(u.photo_id);
          if (!item || !u.state) continue;
          item.state.cull_status = u.state.cull_status;
          if (u.state.cull_status !== "picked") item.state.marked_for_export = false;
          else if (typeof u.state.marked_for_export === "boolean") item.state.marked_for_export = u.state.marked_for_export;
          knownCullById.set(u.photo_id, u.state.cull_status);
          updateFilmstripCard(item);
        }
        if (resp.batch_label) {
          const n = resp.updated.length;
          showToast(`${fromUndo ? "Undid" : "Redid"} ${resp.batch_label} (${n} photo${n === 1 ? "" : "s"})`);
        }
        syncExportMarksUI();
        syncModeBadges();
        if (workspaceMode === "develop") renderFilmstrip();
        libraryView?.syncCullUI?.();
        void libraryView?.refreshProjects();
        if (photoId === store.state.activePhotoId) syncUndoButtons();
        return;
      }
      for (const u of resp.updated) {
        const item = store.photoById(u.photo_id);
        if (!item) continue;
        if (!(u.photo_id === photoId && resp.active_changed)) {
          store.applyPhotoRevUpdate(u.photo_id, {
            photoRev: Number.isFinite(u.photo_rev) ? u.photo_rev : null,
            urls: u.urls || null,
            serverState: u.state || null,
            clearMissingKeys: ["edited", "edited_uncropped", "switching", "thumb", "original", "original_uncropped"],
          });
          if (u.state?.edits) item.state.edits = u.state.edits;
        }
        updateFilmstripCard(item);
      }
      if (resp.batch_label) {
        const n = resp.updated.length;
        showToast(`${fromUndo ? "Undid" : "Redid"} ${resp.batch_label} (${n} photo${n === 1 ? "" : "s"})`);
      }
      if (!resp.active_changed) {
        if (photoId === store.state.activePhotoId) syncUndoButtons();
        if (workspaceMode === "library") libraryView?.render();
        return;
      }
    }
    if (photoId === store.state.activePhotoId) {
      if (fromUndo || fromRedo) {
        syncAllDevelopControls(p);
      }
      syncUndoButtons();
      const useTilesZoomed =
        zoomLevel >= 1.15 &&
        !cropMode &&
        viewMode !== "side" &&
        !beforeHeld &&
        Math.abs(p.state?.edits?.rotate_deg || 0) < 1e-4;
      if (!useTilesZoomed) {
        const seq = Number.isFinite(actionSeq) ? actionSeq : store.getActionSeq();
        const isEditUpdate = Boolean(fromPush || fromUndo || fromRedo);
        if (isEditUpdate) store.beginActionWork("paint", seq);
        refreshStageSources(p, cropMode, {
          onEditReady: (isFinal) => {
            if (!isEditUpdate || !isFinal) return;
            store.endActionWork("paint", seq);
            if (!hasMore && !store.state.activeRenderJobId && p.photo_id === store.state.activePhotoId) {
              store.clearFgBusy("photo-load");
              store.endActionWork("photo-load", seq);
            }
          },
          onEditSettled: (didSwap, reason, isFinal) => {
            if (!isEditUpdate) return;
            if (shouldEndPaintOnSwap({ didSwap, reason, isFinalPreview: isFinal, activeRenderJobId: store.state.activeRenderJobId })) {
              store.endActionWork("paint", seq);
            }
          },
        });
      }
      if ((fromPush || fromUndo || fromRedo) && zoomLevel >= 1.15 && !cropMode && viewMode !== "side" && !beforeHeld) {
        const useTiles = Math.abs(p.state?.edits?.rotate_deg || 0) < 1e-4;
        const seq = Number.isFinite(actionSeq) ? actionSeq : store.getActionSeq();
        if (fromUndo || fromRedo || tileEditSig(p.state?.edits) !== tileLayerEditSig || !useTiles) {
          store.beginActionWork(useTiles ? "tiles" : "roi", seq);
        }
        scheduleRoiFetch((fromPush ? hasMore : store.hasPendingEdits(photoId)) ? 40 : 0);
      }
    }
    updateFilmstripCard(p);
    if (workspaceMode === "library") libraryView?.render();
  },
  onUndoChange(photoId) {
    if (photoId === store.state.activePhotoId) syncUndoButtons();
  },
  onConflict(conflict) {
    showSessionConflict(conflict?.message);
  },
  onEditQueued(photoId) {
    if (roiAbort) { roiAbort.abort(); roiAbort = null; }
    if (roiTimer !== null) { clearTimeout(roiTimer); roiTimer = null; }
    const p = store.photoById(photoId);
    const sigChanged = !p || tileEditSig(p.state?.edits) !== tileLayerEditSig || Math.abs(p.state?.edits?.rotate_deg || 0) >= 1e-4;
    if (sigChanged) {
      if (tileAbort) { tileAbort.abort(); tileAbort = null; }
      if (tilePrefetchAbort) { tilePrefetchAbort.abort(); tilePrefetchAbort = null; }
    }
    const warmSigChanged =
      !p ||
      (warmTilesKey && warmTilesKey !== `${photoId}|${tileEditSig(p.state?.edits)}`) ||
      Math.abs(p?.state?.edits?.rotate_deg || 0) >= 1e-4;
    if (photoId === store.state.activePhotoId && warmSigChanged) {
      abortActivePhotoTileWarm();
    }
    if (p && photoId === store.state.activePhotoId && zoomLevel >= 1.15 && !cropMode && viewMode !== "side" && !beforeHeld && !p.quarantined && sigChanged) {
      const useTiles = Math.abs(p.state?.edits?.rotate_deg || 0) < 1e-4;
      store.beginActionWork(useTiles ? "tiles" : "roi");
    }
  },
  shouldDeferPreview(photoId) {
    return (
      photoId === store.state.activePhotoId &&
      zoomLevel >= 1.15 &&
      !cropMode &&
      viewMode !== "side" &&
      !beforeHeld &&
      Math.abs((store.photoById(photoId)?.state?.edits?.rotate_deg) || 0) < 1e-4
    );
  },
});

/* ---- Notice Modal & Banner Helpers ---- */

const activeNoticeMessages = new Set();

function showToast(msg, durationMs = 2000) {
  const el = els.toastPill;
  if (!el || !msg) return;
  el.textContent = msg;
  el.hidden = false;
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toastTimer = null;
    el.hidden = true;
  }, durationMs);
}

function logActivityEvent(level, title, detail = "") {
  const ts = new Date().toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  activityLogEntries.unshift({ ts, level, title: String(title || "Event"), detail: String(detail || "") });
  if (activityLogEntries.length > MAX_ACTIVITY_LOG) activityLogEntries.length = MAX_ACTIVITY_LOG;
  if (els.activityStatus) {
    const hasErr = activityLogEntries.some((e) => e.level === "error");
    const hasWarn = activityLogEntries.some((e) => e.level === "warn");
    els.activityStatus.dataset.hasError = hasErr ? "true" : "false";
    els.activityStatus.dataset.hasWarning = hasWarn ? "true" : "false";
  }
  renderActivityLog();
}

function renderActivityLog() {
  const list = els.activityLogList;
  if (!list) return;
  list.innerHTML = "";
  if (!activityLogEntries.length) {
    const empty = document.createElement("div");
    empty.className = "act-log-empty";
    empty.textContent = "No events or errors recorded yet.";
    list.appendChild(empty);
    return;
  }
  for (const e of activityLogEntries) {
    const row = document.createElement("div");
    row.className = `act-log-item is-${e.level}`;
    const head = document.createElement("div");
    head.className = "act-log-item-head";
    const t = document.createElement("strong");
    t.textContent = e.title;
    const tm = document.createElement("span");
    tm.textContent = e.ts;
    head.append(t, tm);
    row.appendChild(head);
    if (e.detail) {
      const d = document.createElement("div");
      d.className = "act-log-detail";
      d.textContent = e.detail;
      row.appendChild(d);
    }
    list.appendChild(row);
  }
}

function positionActivityLog() {
  const pop = els.activityLogPopover;
  const trig = els.activityStatus;
  if (!pop || !trig || pop.hidden) return;
  const r = trig.getBoundingClientRect();
  const left = Math.max(10, Math.min(window.innerWidth - 350, r.right - 340));
  pop.style.left = `${Math.round(left)}px`;
  pop.style.top = `${Math.round(r.bottom + 8)}px`;
}

function toggleActivityLog(force = null) {
  const pop = els.activityLogPopover;
  if (!pop) return;
  const next = force === null ? pop.hidden : Boolean(force);
  pop.hidden = !next;
  els.activityStatus?.setAttribute("aria-expanded", next ? "true" : "false");
  if (next) {
    renderActivityLog();
    positionActivityLog();
  }
}

function showNoticeModal(title, message, variant = "danger") {
  logActivityEvent(variant === "warning" ? "warn" : "error", title, message);
  const dlg = els.noticeDialog;
  if (!dlg) return;
  const text = String(message || "").trim() || title;
  if (dlg.open) {
    if (activeNoticeMessages.has(text)) return;
    activeNoticeMessages.add(text);
    if (variant === "danger" && !dlg.classList.contains("is-danger")) {
      dlg.classList.remove("is-warning");
      dlg.classList.add("is-danger");
      if (els.noticeDlgIcon) els.noticeDlgIcon.textContent = "✕";
    }
    if (els.noticeDlgList) {
      const li = document.createElement("li");
      li.textContent = `${title}: ${text}`;
      els.noticeDlgList.appendChild(li);
      els.noticeDlgList.hidden = false;
    }
    return;
  }
  activeNoticeMessages.clear();
  activeNoticeMessages.add(text);
  dlg.classList.remove("is-danger", "is-warning");
  dlg.classList.add(variant === "warning" ? "is-warning" : "is-danger");
  if (els.noticeDlgIcon) els.noticeDlgIcon.textContent = variant === "warning" ? "⚠" : "✕";
  if (els.noticeDlgTitle) els.noticeDlgTitle.textContent = title || (variant === "warning" ? "Warning" : "Error");
  if (els.noticeDlgMsg) els.noticeDlgMsg.textContent = text;
  if (els.noticeDlgList) {
    els.noticeDlgList.innerHTML = "";
    els.noticeDlgList.hidden = true;
  }
  dlg.returnValue = "";
  dlg.showModal();
}

els.noticeDialog?.addEventListener("close", () => {
  els.noticeDialog.returnValue = "";
  activeNoticeMessages.clear();
  if (els.noticeDlgList) {
    els.noticeDlgList.innerHTML = "";
    els.noticeDlgList.hidden = true;
  }
});

function showSessionConflict(message) {
  if (!els.sessionConflictBanner) return;
  els.sessionConflictMsg.textContent =
    message || "Another window currently owns this project. Edits are paused until you take over.";
  els.sessionConflictBanner.hidden = false;
}

function hideSessionConflict() {
  if (els.sessionConflictBanner) els.sessionConflictBanner.hidden = true;
  store.state.sessionConflict = null;
}

function setBackpressure(active, message = "") {
  store.state.backpressure = { active: Boolean(active), message };
  if (!els.backpressurePill) return;
  els.backpressurePill.hidden = !active;
  if (active) {
    els.backpressurePill.textContent = message || "Queue busy · coalescing";
  }
}

/* ---- Themes & Settings ---- */

function sanitizeSettings(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const validThemes = new Set(store.state.themes.map((t) => t.id));
  const fallbackTheme = validThemes.has("obsidian") ? "obsidian" : (store.state.themes[0]?.id || "obsidian");
  const theme = typeof src.theme === "string" && (validThemes.size === 0 || validThemes.has(src.theme))
    ? src.theme
    : fallbackTheme;
  const stripPos = VALID_STRIP_POS.has(src.filmstrip_pos) ? src.filmstrip_pos : DEFAULT_SETTINGS.filmstrip_pos;
  const railPos = VALID_RAIL_POS.has(src.rail_pos) ? src.rail_pos : DEFAULT_SETTINGS.rail_pos;
  const quality = VALID_PREVIEW_QUALITIES.has(src.preview_quality) ? src.preview_quality : DEFAULT_SETTINGS.preview_quality;
  const knownStocks = new Set(store.state.stocks.map((s) => s.stock_id));
  let enabledStocks = null;
  if (Array.isArray(src.enabled_stocks)) {
    const dedup = src.enabled_stocks.filter((id, i, arr) => typeof id === "string" && (knownStocks.size === 0 || knownStocks.has(id)) && arr.indexOf(id) === i);
    enabledStocks = dedup.length > 0 ? dedup : null;
  }
  const cacheCapGb = Number.isFinite(Number(src.cache_cap_gb)) ? Math.max(1, Math.min(200, Math.round(Number(src.cache_cap_gb)))) : 10;
  return {
    theme,
    filmstrip_pos: stripPos,
    rail_pos: railPos,
    enabled_stocks: enabledStocks,
    preview_quality: quality,
    cache_cap_gb: cacheCapGb,
    export_include_metadata: src.export_include_metadata !== false,
    export_meta_camera: src.export_meta_camera !== false,
    export_meta_exposure: src.export_meta_exposure !== false,
    export_meta_location: src.export_meta_location !== false,
    export_meta_software: src.export_meta_software !== false,
  };
}

function findTheme(themeId) {
  return store.state.themes.find((t) => t.id === themeId) || store.state.themes[0] || null;
}

function injectThemeCss(themeId) {
  const entry = findTheme(themeId);
  const root = document.documentElement;
  if (!entry) return null;
  const cs = entry.color_scheme === "light" ? "light" : "dark";
  root.dataset.theme = entry.id;
  root.dataset.colorScheme = cs;
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.content = cs;
  const c = entry.colors || {};
  for (const [key, cssVar] of Object.entries(THEME_COLOR_VAR_MAP)) {
    if (typeof c[key] === "string" && c[key]) root.style.setProperty(cssVar, c[key]);
    else root.style.removeProperty(cssVar);
  }
  if (c.bg_stage && !c.bg_well) {
    root.style.setProperty("--bg-well", c.bg_stage);
  }
  return entry;
}

function scheduleRemoteSettingsSave(delayMs = 0) {
  if (settingsSaveTimer !== null) clearTimeout(settingsSaveTimer);
  settingsSaveTimer = setTimeout(async () => {
    settingsSaveTimer = null;
    try {
      const resp = await api.saveSettings(store.state.settings);
      if (resp && resp.settings) {
        store.state.settings = sanitizeSettings(resp.settings);
      }
    } catch (err) {
      console.warn("Settings save failed:", err);
    }
  }, delayMs);
}

function applyAppSettings(next, { persistRemote = true, persistLocal = true, debounceRemote = false } = {}) {
  const clean = sanitizeSettings({ ...store.state.settings, ...next });
  store.state.settings = clean;

  const themeEntry = injectThemeCss(clean.theme);
  const root = document.documentElement;
  root.dataset.stripPos = clean.filmstrip_pos;
  root.dataset.railPos = clean.rail_pos;

  if (clean.filmstrip_pos !== "hidden") {
    try { localStorage.setItem(LAST_STRIP_POS_KEY, clean.filmstrip_pos); } catch {}
  }
  if (typeof renderFilmstripWindow === "function" && els.filmstrip && store.state.photos.length > 0) {
    stripLastStride = 0;
    setTimeout(() => renderFilmstripWindow(), 0);
  }

  if (persistLocal) {
    try {
      const snap = themeEntry ? { color_scheme: themeEntry.color_scheme, colors: themeEntry.colors } : null;
      localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify({ ...clean, themeSnapshot: snap }));
    } catch {}
  }

  if (persistRemote) scheduleRemoteSettingsSave(debounceRemote ? 220 : 0);

  syncEnabledStockCards();
  syncSettingsDialogUI();
  syncStripScopeButtonText();
  refreshPanelResizers();
  if (typeof invalidateStageFitCache === "function") invalidateStageFitCache();
  drawToneCurve();
  drawGradingWheel();
}

function isStockEnabled(stockId) {
  const list = store.state.settings.enabled_stocks;
  if (!Array.isArray(list) || list.length === 0) return true;
  return list.includes(stockId);
}

function getEnabledStockIds() {
  const list = store.state.settings.enabled_stocks;
  if (!Array.isArray(list) || list.length === 0) return store.state.stocks.map((s) => s.stock_id);
  return list;
}

function renderThemeCards() {
  if (!els.setThemeGroup) return;
  els.setThemeGroup.innerHTML = "";
  for (const t of store.state.themes) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "theme-card";
    card.dataset.themeId = t.id;
    card.setAttribute("role", "radio");
    card.setAttribute("aria-checked", store.state.settings.theme === t.id ? "true" : "false");
    card.title = t.description || t.name;
    card.classList.toggle("active", store.state.settings.theme === t.id);

    const top = document.createElement("div");
    top.className = "theme-card-top";
    const dots = document.createElement("span");
    dots.className = "theme-dots";
    for (const hex of [t.colors?.bg, t.colors?.accent, t.colors?.teal]) {
      const d = document.createElement("span");
      d.className = "theme-dot";
      d.style.background = hex || "#666";
      dots.appendChild(d);
    }
    const badges = document.createElement("span");
    badges.className = "theme-badges";
    const tag = document.createElement("span");
    tag.className = "theme-scheme-tag";
    tag.textContent = t.color_scheme === "light" ? "Light" : "Dark";
    const check = document.createElement("span");
    check.className = "theme-check";
    check.textContent = "✓";
    badges.append(tag, check);
    top.append(dots, badges);

    const name = document.createElement("span");
    name.className = "theme-name";
    name.textContent = t.name;
    card.append(top, name);
    card.addEventListener("click", () => applyAppSettings({ theme: t.id }));
    els.setThemeGroup.appendChild(card);
  }
}

function renderEnabledStocksSettings() {
  if (!els.setEnabledStocksGroup) return;
  els.setEnabledStocksGroup.innerHTML = "";
  for (const s of store.state.stocks) {
    const lbl = document.createElement("label");
    lbl.className = "stock-toggle-card";
    lbl.dataset.family = s.family || "c41";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.dataset.stockId = s.stock_id;
    cb.checked = isStockEnabled(s.stock_id);
    cb.addEventListener("change", () => {
      const cur = new Set(getEnabledStockIds());
      if (cb.checked) {
        cur.add(s.stock_id);
      } else {
        if (cur.size <= 1) {
          cb.checked = true;
          els.enabledStocksMsg.textContent = "At least one film emulsion must stay enabled.";
          return;
        }
        cur.delete(s.stock_id);
      }
      els.enabledStocksMsg.textContent = "";
      const allIds = store.state.stocks.map((x) => x.stock_id);
      const nextList = allIds.filter((id) => cur.has(id));
      applyAppSettings({ enabled_stocks: nextList.length === allIds.length ? null : nextList });
    });

    const meta = document.createElement("span");
    meta.className = "stock-toggle-meta";
    const top = document.createElement("span");
    top.className = "stock-toggle-top";
    const nameEl = document.createElement("span");
    nameEl.className = "stock-toggle-name";
    nameEl.textContent = s.display_name;
    top.appendChild(nameEl);
    meta.appendChild(top);
    lbl.append(cb, meta);
    els.setEnabledStocksGroup.appendChild(lbl);
  }
  syncEnabledStocksCount();
}

function syncEnabledStocksCount() {
  if (!els.enabledStocksCount) return;
  const total = store.state.stocks.length;
  const enabled = getEnabledStockIds().length;
  els.enabledStocksCount.textContent = enabled >= total ? "All enabled" : `${enabled} / ${total} enabled`;
}

function syncSettingsDialogUI() {
  const s = store.state.settings;
  if (els.customThemesDirCode) els.customThemesDirCode.textContent = store.state.customThemesDir || ".cache/ui/themes";

  for (const card of document.querySelectorAll("#setThemeGroup .theme-card")) {
    const active = card.dataset.themeId === s.theme;
    card.classList.toggle("active", active);
    card.setAttribute("aria-checked", active ? "true" : "false");
  }
  for (const b of document.querySelectorAll("#setStripPosGroup [data-strip-opt]")) {
    const active = b.dataset.stripOpt === s.filmstrip_pos;
    b.classList.toggle("active", active);
    b.setAttribute("aria-checked", active ? "true" : "false");
  }
  for (const b of document.querySelectorAll("#setRailPosGroup [data-rail-opt]")) {
    const active = b.dataset.railOpt === s.rail_pos;
    b.classList.toggle("active", active);
    b.setAttribute("aria-checked", active ? "true" : "false");
  }
  for (const b of document.querySelectorAll("#setPreviewQualityGroup [data-quality-opt]")) {
    const active = b.dataset.qualityOpt === s.preview_quality;
    b.classList.toggle("active", active);
    b.setAttribute("aria-checked", active ? "true" : "false");
  }
  for (const cb of document.querySelectorAll("#setEnabledStocksGroup input[type='checkbox']")) {
    cb.checked = isStockEnabled(cb.dataset.stockId);
  }
  if (els.setExportIncludeMeta) els.setExportIncludeMeta.checked = s.export_include_metadata !== false;
  if (els.setExportMetaCamera) els.setExportMetaCamera.checked = s.export_meta_camera !== false;
  if (els.setExportMetaExposure) els.setExportMetaExposure.checked = s.export_meta_exposure !== false;
  if (els.setExportMetaLocation) els.setExportMetaLocation.checked = s.export_meta_location !== false;
  if (els.setExportMetaSoftware) els.setExportMetaSoftware.checked = s.export_meta_software !== false;
  syncExportMetadataHint();
  syncEnabledStocksCount();
}

function formatRuntimeOs(osName) {
  const key = String(osName || "").trim().toLowerCase();
  if (key === "macos") return "macOS";
  if (key === "windows") return "Windows";
  if (key === "linux") return "Linux";
  return osName ? String(osName) : "";
}

function formatRuntimeIpc(ipcMode) {
  const key = String(ipcMode || "").trim().toLowerCase();
  if (key === "uds") return "Unix socket";
  if (key === "tcp_loopback") return "TCP loopback";
  return ipcMode ? String(ipcMode) : "";
}

function formatDenoiserLabel(device) {
  const key = String(device || "").trim().toLowerCase();
  if (key === "metal") return "Metal (OIDN)";
  if (key === "cuda") return "CUDA (OIDN)";
  if (key === "hip") return "HIP (OIDN)";
  if (key === "sycl") return "SYCL (OIDN)";
  if (key === "cpu") return "CPU";
  return device ? String(device) : "";
}

function renderRuntimeInfo(info = runtimeInfo) {
  if (!els.runtimeBackendBadge && !els.rtRenderBackend) return;
  const hw = info?.hardware || {};
  const backend = info?.backend || {};
  const gpu = backend.gpu && typeof backend.gpu === "object" ? backend.gpu : null;
  const workerReady = Boolean(backend.worker_ready);

  const activeDev = String(backend.active_device || "").trim().toLowerCase();
  const preferredDev = String(backend.preferred_device || "").trim().toLowerCase();
  const activeRender = String(backend.active_render_backend || "").trim();
  const configuredRender = String(backend.configured_render_backend || "").trim();
  const gpuBackend = String(gpu?.backend || "").trim();

  let badgeText = "CPU";
  let badgeNative = false;
  if (gpu?.available && activeDev && activeDev !== "cpu") {
    badgeText = `GPU · ${gpuBackend || activeDev.toUpperCase()}`;
    badgeNative = true;
  } else if (gpu?.available && gpuBackend) {
    badgeText = `GPU · ${gpuBackend}`;
    badgeNative = workerReady;
  } else if (!workerReady && preferredDev && preferredDev !== "cpu") {
    badgeText = `${preferredDev.toUpperCase()} · Pending`;
  } else if (activeDev === "cpu" || !preferredDev) {
    badgeText = "CPU";
  }
  if (els.runtimeBackendBadge) {
    els.runtimeBackendBadge.textContent = info ? badgeText : "—";
    els.runtimeBackendBadge.classList.toggle("is-native", Boolean(info && badgeNative));
  }

  let renderText = "—";
  if (info) {
    if (workerReady && activeRender) {
      if (activeRender.toLowerCase() === "cpu") {
        renderText = "CPU";
      } else if (gpuBackend && !activeRender.toLowerCase().includes(gpuBackend.toLowerCase())) {
        renderText = `${activeRender} (${gpuBackend})`;
      } else {
        renderText = activeRender;
      }
    } else if (configuredRender) {
      renderText = `${configuredRender} · Pending`;
    } else {
      renderText = "CPU";
    }
  }
  if (els.rtRenderBackend) {
    els.rtRenderBackend.textContent = renderText;
    els.rtRenderBackend.title = renderText;
  }

  let gpuText = "—";
  if (info) {
    if (gpu?.available && gpu.adapter_name) {
      const adapter = String(gpu.adapter_name).trim();
      gpuText =
        gpuBackend && !adapter.toLowerCase().includes(gpuBackend.toLowerCase())
          ? `${adapter} (${gpuBackend})`
          : adapter;
    } else if (!workerReady && !gpu) {
      gpuText = "Probing on first open…";
    } else {
      gpuText = "Unavailable";
    }
  }
  if (els.rtGpuAdapter) {
    els.rtGpuAdapter.textContent = gpuText;
    els.rtGpuAdapter.title = gpuText;
  }

  let denoiserText = "—";
  if (info) {
    if (workerReady && activeDev) {
      denoiserText = formatDenoiserLabel(activeDev);
    } else if (preferredDev) {
      denoiserText = `${formatDenoiserLabel(preferredDev)}${workerReady ? "" : " · Pending"}`;
    } else {
      denoiserText = "CPU";
    }
  }
  if (els.rtDenoiser) {
    els.rtDenoiser.textContent = denoiserText;
    els.rtDenoiser.title = denoiserText;
  }

  let cpuText = "—";
  if (info) {
    const cpuName = String(hw.cpu_name || "").trim();
    const cores = Number(hw.cpu_cores);
    if (cpuName && Number.isFinite(cores) && cores > 0) {
      cpuText = `${cpuName} · ${cores} cores`;
    } else if (cpuName) {
      cpuText = cpuName;
    } else if (Number.isFinite(cores) && cores > 0) {
      cpuText = `${cores} cores`;
    }
  }
  if (els.rtCpu) {
    els.rtCpu.textContent = cpuText;
    els.rtCpu.title = cpuText;
  }

  let memText = "—";
  if (info) {
    const ram = Number(hw.total_ram_gb);
    if (Number.isFinite(ram) && ram > 0) memText = `${ram.toFixed(1)} GB RAM`;
  }
  if (els.rtMemory) els.rtMemory.textContent = memText;

  let platformText = "—";
  if (info) {
    const osLabel = formatRuntimeOs(hw.os_name);
    const arch = String(hw.arch || "").trim();
    if (osLabel && arch) platformText = `${osLabel} (${arch})`;
    else if (osLabel || arch) platformText = osLabel || arch;
  }
  if (els.rtPlatform) els.rtPlatform.textContent = platformText;

  if (els.rtIpc) {
    els.rtIpc.textContent = info ? formatRuntimeIpc(hw.ipc_mode) || "—" : "—";
  }

  let workersText = "—";
  if (info) {
    const workers = Number(hw.tile_workers);
    if (Number.isFinite(workers) && workers > 0) workersText = String(workers);
  }
  if (els.rtTileWorkers) els.rtTileWorkers.textContent = workersText;

  let presetsText = "—";
  const presetVer = String(store.state.presetVersion || "").trim();
  const stocksHash = String(store.state.stocksHash || "").trim();
  const scannersHash = String(store.state.scannersHash || "").trim();
  if (presetVer || stocksHash || scannersHash) {
    const base = [
      presetVer,
      stocksHash ? `E#${stocksHash}` : "",
      scannersHash ? `S#${scannersHash}` : "",
    ].filter(Boolean).join(" · ");
    presetsText = store.state.stocksOverride ? `${base} (override)` : base;
  }
  if (els.rtFilmPresets) {
    els.rtFilmPresets.textContent = presetsText;
    els.rtFilmPresets.title = presetsText;
  }
}

async function refreshRuntimeInfo() {
  if (runtimeRefreshInFlight) return;
  runtimeRefreshInFlight = true;
  try {
    const data = await api.getRuntime();
    if (data && typeof data === "object") {
      runtimeInfo = data;
      renderRuntimeInfo(runtimeInfo);
    }
  } catch {
    // Keep last known runtime info on transient errors.
  } finally {
    runtimeRefreshInFlight = false;
  }
}

function setActiveSettingsTab(tabId) {
  activeSettingsTab = tabId || "themes";
  for (const btn of els.settingsNav?.querySelectorAll("[data-settings-tab]") || []) {
    const match = btn.dataset.settingsTab === activeSettingsTab;
    btn.classList.toggle("active", match);
    btn.setAttribute("aria-selected", match ? "true" : "false");
  }
  for (const panel of els.settingsDialog?.querySelectorAll("[data-settings-panel]") || []) {
    panel.hidden = panel.dataset.settingsPanel !== activeSettingsTab;
  }
  if (activeSettingsTab === "performance") {
    void refreshRuntimeInfo();
    void refreshCacheInfoUI();
  } else if (activeSettingsTab === "shortcuts") {
    renderShortcutConfigUI();
  }
}

async function openSettingsModal(tab = null) {
  if (!els.settingsDialog) return;
  if (els.enabledStocksMsg) els.enabledStocksMsg.textContent = "";
  setActiveSettingsTab(tab || activeSettingsTab);
  syncSettingsDialogUI();
  renderRuntimeInfo(runtimeInfo);
  if (!els.settingsDialog.open) els.settingsDialog.showModal();
  if (activeSettingsTab !== "performance") {
    void refreshRuntimeInfo();
  }
}

/* ---- Develop Controls, Sliders & Film Stocks ---- */

function syncSliderVisual(input, isBipolar = false) {
  const min = Number(input.min);
  const max = Number(input.max);
  const val = Number(input.value);
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  input.style.setProperty("--slider-progress", `${pct}%`);
  if (isBipolar) {
    const zeroPct = max > min ? ((0 - min) / (max - min)) * 100 : 50;
    input.style.setProperty("--slider-fill-start", `${Math.min(zeroPct, pct)}%`);
    input.style.setProperty("--slider-fill-end", `${Math.max(zeroPct, pct)}%`);
  } else {
    input.style.setProperty("--slider-fill-start", "0%");
    input.style.setProperty("--slider-fill-end", `${pct}%`);
  }
}

function buildSliderRow(def, onInput, onCommit, onReset) {
  const row = document.createElement("div");
  row.className = "slider-row";

  const head = document.createElement("div");
  head.className = "slider-head";
  const lbl = document.createElement("label");
  lbl.htmlFor = `sld_${def.key}`;
  lbl.textContent = def.label;
  const valEl = document.createElement("span");
  valEl.className = "slider-val slider-val-editable";
  valEl.textContent = def.fmt(def.def);
  valEl.tabIndex = 0;
  valEl.setAttribute("role", "button");
  valEl.setAttribute("aria-label", `Edit ${def.label} value`);
  head.append(lbl, valEl);

  const openInlineNumberEdit = () => {
    if (input.disabled || head.querySelector(".slider-num-input")) return;
    const numIn = document.createElement("input");
    numIn.type = "number";
    numIn.className = "slider-num-input";
    numIn.min = String(def.min);
    numIn.max = String(def.max);
    numIn.step = String(def.step);
    numIn.value = String(Number(input.value));
    valEl.hidden = true;
    head.appendChild(numIn);
    numIn.focus();
    numIn.select();
    let done = false;
    const finish = (commit) => {
      if (done) return;
      done = true;
      const raw = Number(numIn.value);
      numIn.remove();
      valEl.hidden = false;
      if (commit && Number.isFinite(raw)) {
        const clamped = Math.max(def.min, Math.min(def.max, raw));
        const snapped = Math.round(clamped / def.step) * def.step;
        const fixed = Number(snapped.toFixed(4));
        input.value = String(fixed);
        valEl.textContent = def.fmt(fixed);
        syncSliderVisual(input, def.bipolar);
        const gid = nextGestureId(def.key);
        onInput(fixed, gid);
        onCommit(fixed, gid);
      }
    };
    numIn.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") { ev.preventDefault(); finish(true); }
      else if (ev.key === "Escape") { ev.preventDefault(); ev.stopPropagation(); finish(false); }
    });
    numIn.addEventListener("blur", () => finish(true));
  };
  valEl.addEventListener("click", (ev) => {
    ev.stopPropagation();
    openInlineNumberEdit();
  });
  valEl.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); openInlineNumberEdit(); }
  });

  const input = document.createElement("input");
  input.type = "range";
  input.id = `sld_${def.key}`;
  input.className = "film-slider";
  input.min = String(def.min);
  input.max = String(def.max);
  input.step = String(def.step);
  input.value = String(def.def);
  syncSliderVisual(input, def.bipolar);

  let gestureId = null;
  input.addEventListener("pointerdown", () => {
    gestureId = nextGestureId(def.key);
  });
  input.addEventListener("input", () => {
    const v = Number(input.value);
    valEl.textContent = def.fmt(v);
    syncSliderVisual(input, def.bipolar);
    onInput(v, gestureId);
  });
  const endGesture = () => {
    const v = Number(input.value);
    onCommit(v, gestureId);
    gestureId = null;
  };
  input.addEventListener("change", endGesture);
  input.addEventListener("pointercancel", endGesture);

  const resetSelf = () => onReset();
  lbl.addEventListener("dblclick", resetSelf);
  valEl.addEventListener("dblclick", resetSelf);

  row.append(head, input);
  return { row, input, valEl, def };
}

function buildDevelopControls() {
  for (const [group, defs] of Object.entries(SLIDER_GROUPS)) {
    const container =
      group === "light" ? els.slidersLight
      : group === "color" ? els.slidersColor
      : group === "effects" ? els.slidersEffects
      : group === "border" ? els.slidersBorder
      : group === "borderStamp" ? els.slidersBorderStamp
      : group === "detail" ? els.slidersDetail
      : group === "optics" ? els.slidersOptics
      : group === "grain" ? els.slidersGrain
      : els.slidersGrading;
    if (!container) continue;
    container.innerHTML = "";
    for (const def of defs) {
      const ref = buildSliderRow(
        def,
        (v, gid) => updateEditField(def.key, v, { delayMs: 75, gestureId: gid, commitGesture: false }),
        (v, gid) => updateEditField(def.key, v, { delayMs: 0, gestureId: gid || nextGestureId(def.key), commitGesture: true }),
        () => {
          const p = store.activePhoto();
          if (!p) return;
          const stock = store.stockById(p.state.edits.stock_id);
          let fallback = store.state.defaultEdits[def.key] ?? def.def;
          if (def.key === "halation") {
            fallback = p.state.edits.film_mode === "film_base" ? 0 : (stock ? stock.default_halation : fallback);
          } else if (def.key === "bloom") {
            fallback = 0;
          } else if (def.key === "halation_threshold") fallback = stock ? stock.default_halation_thresh : fallback;
          else if (def.key === "halation_spread") fallback = stock ? stock.default_halation_spread : fallback;
          updateEditField(def.key, fallback, { delayMs: 10, gestureId: nextGestureId("rst"), commitGesture: true });
          syncAllDevelopControls(p);
        }
      );
      sliderRefs.set(def.key, ref);
      container.appendChild(ref.row);
    }
  }

  // Stock strength slider
  if (els.stockStrengthWrap) {
    els.stockStrengthWrap.innerHTML = "";
    const def = { key: "stock_strength", label: "Emulsion Strength", min: 0, max: 1.5, step: 0.05, def: 1.0, bipolar: false, fmt: (v) => `${Math.round(v * 100)}%` };
    const ref = buildSliderRow(
      def,
      (v, gid) => updateEditField("stock_strength", v, { delayMs: 75, gestureId: gid, commitGesture: false }),
      (v, gid) => updateEditField("stock_strength", v, { delayMs: 0, gestureId: gid || nextGestureId("str"), commitGesture: true }),
      () => {
        const p = store.activePhoto();
        if (!p) return;
        updateEditField("stock_strength", 1.0, { delayMs: 10, gestureId: nextGestureId("rst"), commitGesture: true });
        syncAllDevelopControls(p);
      }
    );
    sliderRefs.set("stock_strength", ref);
    els.stockStrengthWrap.appendChild(ref.row);
  }

  // 8-band HSL selector + sliders
  if (els.hslBandBar) {
    els.hslBandBar.innerHTML = "";
    for (const band of store.state.hslBands) {
      const meta = HSL_META[band] || { label: band, color: "#888" };
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "hsl-pill";
      btn.dataset.band = band;
      btn.style.background = meta.color;
      btn.title = meta.label;
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-label", meta.label);
      btn.classList.toggle("active", band === activeHslBand);
      btn.addEventListener("click", () => {
        activeHslBand = band;
        for (const b of els.hslBandBar.querySelectorAll(".hsl-pill")) {
          b.classList.toggle("active", b.dataset.band === band);
        }
        syncHslControls();
      });
      els.hslBandBar.appendChild(btn);
    }
  }
  if (els.slidersHsl) {
    els.slidersHsl.innerHTML = "";
    for (const def of [
      { key: "hsl_hue", label: "Hue", min: -30, max: 30, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}°` },
      { key: "hsl_sat", label: "Saturation", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
      { key: "hsl_lum", label: "Luminance", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    ]) {
      const field = def.key.split("_")[1];
      const ref = buildSliderRow(
        def,
        (v, gid) => {
          const p = store.activePhoto();
          if (!p) return;
          p.state.edits.hsl[activeHslBand][field] = v;
          store.queueEdit(p.photo_id, { delayMs: 75, gestureId: gid, commitGesture: false });
        },
        (v, gid) => {
          const p = store.activePhoto();
          if (!p) return;
          p.state.edits.hsl[activeHslBand][field] = v;
          store.queueEdit(p.photo_id, { delayMs: 0, gestureId: gid || nextGestureId("hsl"), commitGesture: true });
        },
        () => {
          const p = store.activePhoto();
          if (!p) return;
          p.state.edits.hsl[activeHslBand][field] = 0;
          syncHslControls();
          store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("hsl_r"), commitGesture: true });
        }
      );
      sliderRefs.set(def.key, ref);
      els.slidersHsl.appendChild(ref.row);
    }
  }
}

function shortStockLabel(name) {
  return String(name || "Neutral").trim() || "Neutral";
}

function scannerById(scannerId) {
  if (!scannerId) return null;
  const list = Array.isArray(store.state.scanners) ? store.state.scanners : [];
  return list.find((sc) => sc.scanner_id === scannerId) || null;
}

function resolveScannerIdForStock(stock, currentScannerId = null) {
  const list = Array.isArray(store.state.scanners) ? store.state.scanners : [];
  const def = scannerById(stock?.default_scanner);
  if (def) return def.scanner_id;
  const flat = scannerById("flat");
  if (flat) return flat.scanner_id;
  const cur = scannerById(currentScannerId);
  if (cur) return cur.scanner_id;
  return list[0]?.scanner_id || "flat";
}

const descPopoverEl = $("descPopover");
if (descPopoverEl && "popover" in HTMLElement.prototype) {
  const probe = document.createElement("div");
  probe.popover = "hint";
  if (probe.popover !== "hint") descPopoverEl.setAttribute("popover", "manual");
}
let descShowTimer = null;
let descHideTimer = null;
let descActiveTrigger = null;

function positionDescPopover(trigger) {
  if (!descPopoverEl || !trigger) return;
  const tr = trigger.getBoundingClientRect();
  const pr = descPopoverEl.getBoundingClientRect();
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  let left = tr.left + tr.width / 2 - pr.width / 2;
  left = Math.max(10, Math.min(vw - pr.width - 10, left));
  let top = tr.top - pr.height - 8;
  if (top < 10) top = Math.min(vh - pr.height - 10, tr.bottom + 8);
  descPopoverEl.style.left = `${Math.round(left)}px`;
  descPopoverEl.style.top = `${Math.round(top)}px`;
}

function showDescPopover(trigger, getMeta) {
  if (!descPopoverEl || !trigger) return;
  const meta = getMeta?.();
  if (!meta || !meta.desc) return;
  if (descHideTimer) { clearTimeout(descHideTimer); descHideTimer = null; }
  if (descActiveTrigger && descActiveTrigger !== trigger) {
    descActiveTrigger.removeAttribute("aria-describedby");
  }
  descActiveTrigger = trigger;
  descPopoverEl.innerHTML = "";
  const titleEl = document.createElement("div");
  titleEl.className = "desc-popover-title";
  titleEl.textContent = meta.title || "";
  const bodyEl = document.createElement("div");
  bodyEl.className = "desc-popover-body";
  bodyEl.textContent = meta.desc;
  descPopoverEl.append(titleEl, bodyEl);
  trigger.setAttribute("aria-describedby", descPopoverEl.id);
  try {
    if (!descPopoverEl.matches(":popover-open")) descPopoverEl.showPopover();
  } catch {
    descPopoverEl.classList.add("is-open-fallback");
  }
  positionDescPopover(trigger);
}

function hideDescPopover(immediate = false) {
  if (descShowTimer) { clearTimeout(descShowTimer); descShowTimer = null; }
  if (descHideTimer) { clearTimeout(descHideTimer); descHideTimer = null; }
  const closeNow = () => {
    if (!descPopoverEl) return;
    if (descActiveTrigger) {
      descActiveTrigger.removeAttribute("aria-describedby");
      descActiveTrigger = null;
    }
    try {
      if (descPopoverEl.matches(":popover-open")) descPopoverEl.hidePopover();
    } catch {}
    descPopoverEl.classList.remove("is-open-fallback");
  };
  if (immediate) closeNow();
  else descHideTimer = setTimeout(closeNow, 140);
}

if (descPopoverEl) {
  descPopoverEl.addEventListener("pointerenter", () => {
    if (descHideTimer) { clearTimeout(descHideTimer); descHideTimer = null; }
  });
  descPopoverEl.addEventListener("pointerleave", () => hideDescPopover(false));
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && descActiveTrigger) hideDescPopover(true);
  });
  document.addEventListener("scroll", () => { if (descActiveTrigger) hideDescPopover(true); }, { capture: true, passive: true });
}

function attachDescPopover(trigger, getMeta) {
  if (!trigger) return;
  const scheduleOpen = (delay) => {
    if (descHideTimer) { clearTimeout(descHideTimer); descHideTimer = null; }
    if (descShowTimer) { clearTimeout(descShowTimer); descShowTimer = null; }
    const isAlreadyOpen = Boolean(descActiveTrigger);
    const wait = isAlreadyOpen ? 0 : delay;
    if (wait === 0) showDescPopover(trigger, getMeta);
    else descShowTimer = setTimeout(() => { descShowTimer = null; showDescPopover(trigger, getMeta); }, wait);
  };
  trigger.addEventListener("pointerenter", () => scheduleOpen(300));
  trigger.addEventListener("pointerleave", () => hideDescPopover(false));
  trigger.addEventListener("focus", () => {
    if (trigger.matches(":focus-visible")) scheduleOpen(0);
  });
  trigger.addEventListener("blur", () => hideDescPopover(true));
}

function buildScannerBar() {
  if (!els.scannerBar) return;
  els.scannerBar.innerHTML = "";
  const scanners = Array.isArray(store.state.scanners) ? store.state.scanners : [];
  for (const sc of scanners) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "seg-btn scanner-btn";
    btn.dataset.scannerId = sc.scanner_id;
    btn.setAttribute("role", "radio");
    btn.setAttribute("aria-checked", "false");
    btn.textContent = sc.display_name;
    attachDescPopover(btn, () => ({ title: `${sc.display_name} Finish`, desc: sc.tagline || "" }));
    btn.addEventListener("click", () => {
      const p = store.activePhoto();
      if (!p) return;
      if (p.state.edits.scanner_id === sc.scanner_id) return;
      p.state.edits.scanner_id = sc.scanner_id;
      syncAllDevelopControls(p);
      updateFilmstripCard(p);
      store.queueEdit(p.photo_id, { delayMs: 0, gestureId: nextGestureId("scanner"), commitGesture: true });
    });
    els.scannerBar.appendChild(btn);
  }
}

function syncScannerBar(stock, scannerId) {
  const scanners = Array.isArray(store.state.scanners) ? store.state.scanners : [];
  const show = scanners.length > 0;
  if (els.scannerWrap) els.scannerWrap.hidden = !show;
  if (!show || !els.scannerBar) return null;

  const effectiveId = scannerById(scannerId)?.scanner_id || resolveScannerIdForStock(stock, scannerId);
  for (const btn of els.scannerBar.querySelectorAll("[data-scanner-id]")) {
    const sc = scannerById(btn.dataset.scannerId);
    const active = sc?.scanner_id === effectiveId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", active ? "true" : "false");
  }
  return scannerById(effectiveId);
}

function buildStockGrid() {
  if (!els.stockGrid) return;
  els.stockGrid.innerHTML = "";
  for (const stock of store.state.stocks) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "stock-card";
    card.dataset.stockId = stock.stock_id;
    card.setAttribute("role", "radio");
    card.setAttribute("aria-checked", "false");
    attachDescPopover(card, () => ({ title: stock.display_name, desc: stock.tagline || "" }));

    const dots = document.createElement("div");
    dots.className = "stock-dots";
    for (const c of stock.swatches || []) {
      const dot = document.createElement("span");
      dot.className = "stock-dot";
      dot.style.background = c;
      dots.appendChild(dot);
    }
    const name = document.createElement("span");
    name.className = "stock-card-name";
    name.textContent = shortStockLabel(stock.display_name);
    card.append(dots, name);

    card.addEventListener("click", () => {
      const p = store.activePhoto();
      if (!p || p.state.edits.stock_id === stock.stock_id) return;
      const prevStock = store.stockById(p.state.edits.stock_id);
      p.state.edits.stock_id = stock.stock_id;
      p.state.edits.film_mode = "film_sim";
      p.state.edits.scanner_id = resolveScannerIdForStock(stock, null);
      if (!prevStock || Math.abs(p.state.edits.halation - prevStock.default_halation) < 0.5) {
        p.state.edits.halation = stock.default_halation;
        p.state.edits.halation_threshold = stock.default_halation_thresh;
        p.state.edits.halation_spread = stock.default_halation_spread;
      }
      syncAllDevelopControls(p);
      updateFilmstripCard(p);
      store.queueEdit(p.photo_id, { delayMs: 0, gestureId: nextGestureId("stock"), commitGesture: true });
    });
    els.stockGrid.appendChild(card);
  }
  syncEnabledStockCards();
}

function syncEnabledStockCards() {
  for (const card of els.stockGrid?.querySelectorAll(".stock-card") || []) {
    card.hidden = !isStockEnabled(card.dataset.stockId);
  }
}

function syncStockCards(stockId, scannerId = null) {
  const stock = store.stockById(stockId);
  const fullName = stock ? stock.display_name : "Camera Neutral";
  const activeScanner = syncScannerBar(stock, scannerId);
  const pillLabel = activeScanner
    ? `${fullName} · ${activeScanner.display_name}`
    : fullName;
  if (els.activeStockPill) {
    els.activeStockPill.textContent = pillLabel;
    els.activeStockPill.title = pillLabel;
  }
  if (els.sideEditTag) els.sideEditTag.textContent = pillLabel.toUpperCase();
  for (const card of els.stockGrid?.querySelectorAll(".stock-card") || []) {
    const active = card.dataset.stockId === stockId;
    card.classList.toggle("active", active);
    card.setAttribute("aria-checked", active ? "true" : "false");
  }
}

function syncHslControls() {
  const p = store.activePhoto();
  const meta = HSL_META[activeHslBand] || { label: activeHslBand };
  if (els.hslActiveBandLabel) els.hslActiveBandLabel.textContent = meta.label;
  const band = p?.state?.edits?.hsl?.[activeHslBand] || { hue: 0, sat: 0, lum: 0 };
  for (const field of ["hue", "sat", "lum"]) {
    const ref = sliderRefs.get(`hsl_${field}`);
    if (!ref) continue;
    const v = Number(band[field] || 0);
    ref.input.value = String(v);
    ref.valEl.textContent = ref.def.fmt(v);
    syncSliderVisual(ref.input, true);
  }
}

function syncMonoControlStates(stock, strength) {
  const disableColor = Boolean(stock?.is_monochrome && Number(strength) >= 0.999);
  for (const key of ["saturation", "vibrance", "hsl_hue", "hsl_sat"]) {
    const ref = sliderRefs.get(key);
    if (!ref) continue;
    ref.input.disabled = disableColor;
    ref.row.classList.toggle("is-mono-disabled", disableColor);
    if (disableColor) ref.row.title = "Inactive in 100% monochrome";
    else ref.row.removeAttribute("title");
  }
}

function syncAllDevelopControls(p) {
  if (!p) return;
  const ed = p.state.edits;
  const stock = store.stockById(ed.stock_id);
  syncStockCards(ed.stock_id, ed.scanner_id ?? null);
  for (const def of [...ALL_TOP_SLIDERS, { key: "stock_strength" }]) {
    const ref = sliderRefs.get(def.key);
    if (!ref) continue;
    const v = Number(ed[ref.def.key] ?? ref.def.def);
    ref.input.value = String(v);
    ref.valEl.textContent = ref.def.fmt(v);
    syncSliderVisual(ref.input, ref.def.bipolar);
  }
  syncHslControls();
  syncMonoControlStates(stock, ed.stock_strength ?? 1.0);
  syncCropAspectButtons(ed.crop_aspect || "free");
  syncBorderControls(ed);
  applyBorderPreview(ed, p);
  drawToneCurve();
  drawGrainCurve();
  drawGradingWheel();
}

const BORDER_SIDE_KEYS = ["border_top_pct", "border_right_pct", "border_bottom_pct", "border_left_pct"];
const BORDER_PREVIEW_KEYS = new Set([
  "border_width_pct", ...BORDER_SIDE_KEYS, "border_linked", "border_color",
  "border_stamp_enabled", "border_stamp_timestamp", "border_stamp_location",
  "border_stamp_camera", "border_stamp_emulsion", "border_stamp_filename",
  "border_stamp_custom", "border_stamp_position", "border_stamp_size", "border_stamp_color",
  "border_stamp_font", "border_stamp_date_format", "border_stamp_style", "border_stamp_tracking",
]);

const STAMP_FONT_STACKS = {
  mono: '"Menlo", ui-monospace, "SF Mono", monospace',
  sans: '"Helvetica Neue", Helvetica, Arial, system-ui, sans-serif',
  serif: '"Times New Roman", Times, Georgia, serif',
  typewriter: '"Courier New", Courier, monospace',
};

function resolveBorderSides(ed) {
  const t = Number(ed?.border_top_pct || 0);
  const r = Number(ed?.border_right_pct || 0);
  const b = Number(ed?.border_bottom_pct || 0);
  const l = Number(ed?.border_left_pct || 0);
  if (t <= 1e-4 && r <= 1e-4 && b <= 1e-4 && l <= 1e-4) {
    const leg = Number(ed?.border_width_pct || 0);
    if (leg > 1e-4) return [leg, leg, leg, leg];
  }
  return [t, r, b, l];
}

const STAMP_MONTH_NAMES = [
  "",
  "January", "February", "March", "April", "May", "June",
  "July", "August", "September", "October", "November", "December",
];
const STAMP_MONTH_SHORT = [
  "",
  "Jan", "Feb", "Mar", "Apr", "May", "Jun",
  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

function formatStampDate(raw, dateFormat = "d_month_yyyy") {
  const s = String(raw || "").trim();
  if (!s) return "";
  const m = s.match(/^(\d{4})[-:](\d{2})[-:](\d{2})/);
  if (!m) return s.replace(/\s+\d{1,2}:\d{2}(?::\d{2})?.*$/, "").slice(0, 24).trim();
  const [, year, monthS, dayS] = m;
  const monthI = Number(monthS);
  const dayI = Number(dayS);
  if (monthI < 1 || monthI > 12 || dayI < 1 || dayI > 31) return `${year}-${monthS}-${dayS}`;
  if (dateFormat === "month_d_yyyy") return `${STAMP_MONTH_NAMES[monthI]} ${dayI}, ${year}`;
  if (dateFormat === "d_mon_yyyy") return `${dayI} ${STAMP_MONTH_SHORT[monthI]} ${year}`;
  if (dateFormat === "yyyy_mm_dd") return `${year}-${monthS}-${dayS}`;
  if (dateFormat === "dd_mm_yyyy") return `${dayS}/${monthS}/${year}`;
  if (dateFormat === "mm_dd_yyyy") return `${monthS}/${dayS}/${year}`;
  return `${dayI} ${STAMP_MONTH_NAMES[monthI]} ${year}`;
}

function buildStampPreviewText(ed, photo) {
  if (!ed?.border_stamp_enabled) return { text: "", missing: [] };
  const t = photo?.telemetry || {};
  const parts = [];
  const missing = [];
  if (ed.border_stamp_timestamp) {
    const formattedDate = formatStampDate(t.capture_timestamp, ed.border_stamp_date_format || "d_month_yyyy");
    if (formattedDate) parts.push(formattedDate);
    else missing.push("date");
  }
  if (ed.border_stamp_location) {
    if (t.location_label) parts.push(t.location_label);
    else missing.push("GPS");
  }
  if (ed.border_stamp_camera && t.exif_summary && t.exif_summary !== "unavailable") {
    parts.push(t.exif_summary.replace(/, /g, " · "));
  }
  if (ed.border_stamp_emulsion) {
    const st = store.stockById(ed.stock_id)?.display_name || "";
    const sc = ed.scanner_id ? ((Array.isArray(store.state.scanners) ? store.state.scanners : []).find((x) => x.scanner_id === ed.scanner_id)?.display_name || "") : "";
    const look = [st, sc].filter(Boolean).join(" · ");
    if (look) parts.push(look);
  }
  if (ed.border_stamp_filename && photo?.name) {
    parts.push(photo.name);
  }
  const custom = String(ed.border_stamp_custom || "").trim();
  if (custom) parts.push(custom);
  return { text: parts.join("   |   "), missing };
}

function syncBorderControls(ed) {
  const [t, r, b, l] = resolveBorderSides(ed);
  const vals = { border_top_pct: t, border_right_pct: r, border_bottom_pct: b, border_left_pct: l };
  for (const k of BORDER_SIDE_KEYS) {
    const ref = sliderRefs.get(k);
    if (ref) {
      ref.input.value = String(vals[k]);
      ref.valEl.textContent = ref.def.fmt(vals[k]);
      syncSliderVisual(ref.input, false);
    }
  }
  if (els.borderLinkedToggle) els.borderLinkedToggle.checked = ed?.border_linked !== false;
  if (els.borderColorPicker) els.borderColorPicker.value = ed?.border_color || "#ffffff";
  const on = Boolean(ed?.border_stamp_enabled);
  if (els.borderStampEnabled) els.borderStampEnabled.checked = on;
  if (els.borderStampControls) els.borderStampControls.classList.toggle("is-disabled", !on);
  if (els.borderStampTimestamp) els.borderStampTimestamp.checked = ed?.border_stamp_timestamp !== false;
  if (els.borderStampDateFormat) {
    els.borderStampDateFormat.value = ed?.border_stamp_date_format || "d_month_yyyy";
    els.borderStampDateFormat.disabled = ed?.border_stamp_timestamp === false;
  }
  if (els.borderStampLocation) els.borderStampLocation.checked = Boolean(ed?.border_stamp_location);
  if (els.borderStampCamera) els.borderStampCamera.checked = Boolean(ed?.border_stamp_camera);
  if (els.borderStampEmulsion) els.borderStampEmulsion.checked = Boolean(ed?.border_stamp_emulsion);
  if (els.borderStampFilename) els.borderStampFilename.checked = Boolean(ed?.border_stamp_filename);
  if (els.borderStampCustom && document.activeElement !== els.borderStampCustom) {
    els.borderStampCustom.value = String(ed?.border_stamp_custom || "");
  }
  if (els.borderStampPosition) els.borderStampPosition.value = ed?.border_stamp_position || "bottom_center";
  if (els.borderStampFont) els.borderStampFont.value = ed?.border_stamp_font || "mono";
  if (els.borderStampStyle) els.borderStampStyle.value = ed?.border_stamp_style || "regular";
  if (els.borderStampColorPicker) {
    const sc = ed?.border_stamp_color || "";
    els.borderStampColorPicker.value = sc || "#1f1f1f";
  }
  for (const [key, fallback] of [["border_stamp_size", 100], ["border_stamp_tracking", 2]]) {
    const ref = sliderRefs.get(key);
    if (ref) {
      const sv = Number(ed?.[key] ?? fallback);
      ref.input.value = String(sv);
      ref.valEl.textContent = ref.def.fmt(sv);
      syncSliderVisual(ref.input, false);
    }
  }
}

function applyBorderPreview(ed, photo = store.activePhoto()) {
  const cf = els.compareFrame;
  const img = els.stageEditImg;
  const ov = els.borderStampOverlay;
  if (!cf) return;
  const [t, r, b, l] = resolveBorderSides(ed);
  const hasBorder = (t > 0.05 || r > 0.05 || b > 0.05 || l > 0.05) && !cropMode;
  const { text: stampText, missing } = cropMode ? { text: "", missing: [] } : buildStampPreviewText(ed, photo);
  if (els.borderStampHint) {
    if (!ed?.border_stamp_enabled) {
      els.borderStampHint.textContent = "";
    } else if (missing.length) {
      els.borderStampHint.textContent = `No ${missing.join(" / ")} found for this photo`;
    } else if (!stampText) {
      els.borderStampHint.textContent = "Select a field or enter custom text";
    } else {
      els.borderStampHint.textContent = stampText;
    }
  }
  const bgHex = ed?.border_color || "#ffffff";
  let ovLayout = null;
  if (hasBorder) {
    const natW = Math.max(1, img?.naturalWidth || photo?.telemetry?.width || 3);
    const natH = Math.max(1, img?.naturalHeight || photo?.telemetry?.height || 2);
    const shortNat = Math.min(natW, natH);
    const totalNatW = natW + shortNat * ((l + r) / 100);
    const totalNatH = natH + shortNat * ((t + b) / 100);
    const availW = Math.max(120, (els.stage?.clientWidth || 800) - 24);
    const availH = Math.max(120, (els.stage?.clientHeight || 600) - 24);
    const scale = Math.min(availW / totalNatW, availH / totalNatH);
    const ptPx = Math.round(shortNat * (t / 100) * scale);
    const prPx = Math.round(shortNat * (r / 100) * scale);
    const pbPx = Math.round(shortNat * (b / 100) * scale);
    const plPx = Math.round(shortNat * (l / 100) * scale);
    cf.classList.add("has-border");
    cf.style.boxSizing = "border-box";
    cf.style.padding = `${ptPx}px ${prPx}px ${pbPx}px ${plPx}px`;
    cf.style.backgroundColor = bgHex;
    if (img) {
      img.style.maxWidth = `${Math.max(40, Math.round(natW * scale))}px`;
      img.style.maxHeight = `${Math.max(40, Math.round(natH * scale))}px`;
    }
    if (ov && stampText) {
      const pos = ed?.border_stamp_position || "bottom_center";
      const isTop = pos.startsWith("top");
      const bandPx = isTop ? ptPx : pbPx;
      const sizeScale = Math.max(0.4, Math.min(2.2, Number(ed?.border_stamp_size ?? 100) / 100));
      const shortDisp = shortNat * scale;
      const fontPx = bandPx >= 14
        ? Math.max(8, Math.round(Math.min(bandPx * 0.42, shortDisp * 0.032) * sizeScale))
        : Math.max(10, Math.round(shortDisp * 0.024 * sizeScale));
      const hx = bgHex.replace("#", "");
      const br = hx.length === 6 ? parseInt(hx.slice(0, 2), 16) : 255;
      const bg = hx.length === 6 ? parseInt(hx.slice(2, 4), 16) : 255;
      const bb = hx.length === 6 ? parseInt(hx.slice(4, 6), 16) : 255;
      const bgLuma = 0.2126 * br + 0.7152 * bg + 0.0722 * bb;
      const autoInk = bgLuma > 140 ? "#1f1f1f" : "#f0f0f0";
      const customInk = ed?.border_stamp_color || "";
      const onPhoto = bandPx < fontPx + 4;
      ovLayout = {
        pos,
        isTop,
        fontPx,
        color: customInk || (onPhoto ? "#f5f5f5" : autoInk),
        textShadow: onPhoto && !customInk ? "0 1px 3px rgba(0,0,0,0.75)" : "none",
        edgeOffset: "0",
        height: onPhoto ? fontPx + 14 : bandPx,
        padLeft: plPx >= 8 ? plPx : Math.round(shortDisp * 0.02),
        padRight: prPx >= 8 ? prPx : Math.round(shortDisp * 0.02),
      };
    }
  } else {
    cf.classList.remove("has-border");
    cf.style.padding = "";
    cf.style.backgroundColor = "";
    if (img) { img.style.maxWidth = ""; img.style.maxHeight = ""; }
    if (ov && stampText) {
      const pos = ed?.border_stamp_position || "bottom_center";
      const isTop = pos.startsWith("top");
      const sizeScale = Math.max(0.4, Math.min(2.2, Number(ed?.border_stamp_size ?? 100) / 100));
      const rectW = img?.clientWidth || 400;
      const rectH = img?.clientHeight || 300;
      const shortDisp = Math.min(rectW, rectH);
      const fontPx = Math.max(10, Math.round(shortDisp * 0.024 * sizeScale));
      const customInk = ed?.border_stamp_color || "";
      const sidePad = Math.round(shortDisp * 0.025);
      ovLayout = {
        pos,
        isTop,
        fontPx,
        color: customInk || "#f5f5f5",
        textShadow: customInk ? "none" : "0 1px 3px rgba(0,0,0,0.75)",
        edgeOffset: "6px",
        height: fontPx + 10,
        padLeft: sidePad,
        padRight: sidePad,
      };
    }
  }
  if (ov) {
    if (ovLayout) {
      const stStyle = ed?.border_stamp_style || "regular";
      ov.textContent = stampText;
      ov.style.fontFamily = STAMP_FONT_STACKS[ed?.border_stamp_font || "mono"] || STAMP_FONT_STACKS.mono;
      ov.style.fontWeight = (stStyle === "bold" || stStyle === "bold_italic") ? "700" : "400";
      ov.style.fontStyle = (stStyle === "italic" || stStyle === "bold_italic") ? "italic" : "normal";
      ov.style.letterSpacing = `${((ed?.border_stamp_tracking ?? 2) / 100).toFixed(3)}em`;
      ov.style.fontSize = `${ovLayout.fontPx}px`;
      ov.style.color = ovLayout.color;
      ov.style.textShadow = ovLayout.textShadow;
      ov.style.top = ovLayout.isTop ? ovLayout.edgeOffset : "";
      ov.style.bottom = ovLayout.isTop ? "" : ovLayout.edgeOffset;
      ov.style.height = `${ovLayout.height}px`;
      ov.style.paddingLeft = `${ovLayout.padLeft}px`;
      ov.style.paddingRight = `${ovLayout.padRight}px`;
      ov.style.justifyContent = ovLayout.pos.endsWith("left") ? "flex-start" : ovLayout.pos.endsWith("right") ? "flex-end" : "center";
      ov.hidden = false;
    } else {
      ov.hidden = true;
    }
  }
}

function updateEditField(key, val, { delayMs = 75, gestureId = null, commitGesture = true } = {}) {
  const p = store.activePhoto();
  if (!p) return;
  p.state.edits[key] = val;
  if (BORDER_SIDE_KEYS.includes(key)) {
    if (p.state.edits.border_linked !== false) {
      for (const sk of BORDER_SIDE_KEYS) {
        p.state.edits[sk] = val;
        const ref = sliderRefs.get(sk);
        if (ref && sk !== key) {
          ref.input.value = String(val);
          ref.valEl.textContent = ref.def.fmt(val);
          syncSliderVisual(ref.input, false);
        }
      }
      p.state.edits.border_width_pct = val;
    } else {
      p.state.edits.border_width_pct = 0;
    }
  }
  if (key === "stock_strength") {
    syncMonoControlStates(store.stockById(p.state.edits.stock_id), val);
  }
  if (BORDER_PREVIEW_KEYS.has(key)) {
    applyBorderPreview(p.state.edits, p);
  }
  if ((key === "vignette" || key === "vignette_midpoint") && els.roiTileLayer && !els.roiTileLayer.hidden) {
    updateTileVignette(p.state.edits);
  }
  store.queueEdit(p.photo_id, { delayMs, gestureId, commitGesture });
}

function formatBytesShort(bytes) {
  const n = Number(bytes) || 0;
  if (n >= 1024 ** 3) return `${(n / 1024 ** 3).toFixed(2)} GB`;
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  if (n >= 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${n} B`;
}

async function refreshCacheInfoUI() {
  if (!els.cacheTotalBadge && !els.cacheDirCode) return;
  try {
    const info = await api.getCacheInfo();
    if (els.cacheTotalBadge) els.cacheTotalBadge.textContent = formatBytesShort(info?.total_bytes || 0);
    if (els.cacheDirCode) els.cacheDirCode.textContent = info?.cache_dir || "—";
    if (els.setCacheCapGb && Number.isFinite(info?.cache_cap_gb)) els.setCacheCapGb.value = String(info.cache_cap_gb);
  } catch (err) {
    if (els.cacheMgmtMsg) els.cacheMgmtMsg.textContent = err.message || "Cache info unavailable";
  }
}

function syncUndoButtons() {
  const inLib = workspaceMode === "library";
  const scopeLabel = inLib ? "Library" : "Developer";
  let meta;
  if (inLib) {
    meta = store.state.cullHistory || { can_undo: false, can_redo: false, undo_label: null, redo_label: null };
  } else {
    const p = store.activePhoto();
    meta = p ? store.getUndoMeta(p.photo_id) : { can_undo: false, can_redo: false, undo_label: null, redo_label: null };
  }
  if (els.undoBtn) {
    els.undoBtn.disabled = !meta.can_undo;
    const undoText = meta.can_undo && meta.undo_label ? `Undo ${scopeLabel}: ${meta.undo_label}` : `Undo ${scopeLabel}`;
    els.undoBtn.title = undoText;
    els.undoBtn.setAttribute("aria-label", undoText);
  }
  if (els.redoBtn) {
    els.redoBtn.disabled = !meta.can_redo;
    const redoText = meta.can_redo && meta.redo_label ? `Redo ${scopeLabel}: ${meta.redo_label}` : `Redo ${scopeLabel}`;
    els.redoBtn.title = redoText;
    els.redoBtn.setAttribute("aria-label", redoText);
  }
}

/* ---- Histogram, Tone Curve & 3-Way Grading Wheel ---- */

function computeAndDrawHistogram(imgEl) {
  const canvas = els.histCanvas;
  if (!canvas || !imgEl || !imgEl.complete || imgEl.naturalWidth === 0) return;
  const rect = canvas.getBoundingClientRect();
  const hasRect = rect.width >= 10 && rect.height >= 10;
  const dpr = hasRect ? Math.min(3, window.devicePixelRatio || 1) : 1;
  if (hasRect) {
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = hasRect ? rect.width : canvas.width;
  const H = hasRect ? rect.height : canvas.height;
  ctx.clearRect(0, 0, W, H);
  try {
    const octx = histOffscreen.getContext("2d", { willReadFrequently: true });
    octx.drawImage(imgEl, 0, 0, histOffscreen.width, histOffscreen.height);
    const data = octx.getImageData(0, 0, histOffscreen.width, histOffscreen.height).data;
    const rB = new Float32Array(256);
    const gB = new Float32Array(256);
    const bB = new Float32Array(256);
    const lB = new Float32Array(256);
    let total = 0;
    let shadClip = 0;
    let highClip = 0;
    for (let i = 0; i < data.length; i += 4) {
      const r = data[i];
      const g = data[i + 1];
      const b = data[i + 2];
      const l = Math.min(255, Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b));
      rB[r] += 1; gB[g] += 1; bB[b] += 1; lB[l] += 1;
      total += 1;
      if (l <= 2) shadClip += 1;
      if (l >= 253) highClip += 1;
    }
    if (els.clipShadowLed) els.clipShadowLed.classList.toggle("shadow-active", shadClip / Math.max(1, total) > 0.015);
    if (els.clipHighLed) els.clipHighLed.classList.toggle("high-active", highClip / Math.max(1, total) > 0.015);

    let peak = 1;
    for (let k = 4; k < 252; k++) peak = Math.max(peak, rB[k], gB[k], bB[k], lB[k]);
    const scaleY = (H - 6) / (peak * 1.05);

    const rootStyle = getComputedStyle(document.documentElement);
    const isLight = document.documentElement.dataset.colorScheme === "light";
    const textColor = rootStyle.getPropertyValue("--text").trim() || (isLight ? "#282828" : "#ece6dc");
    const borderStrong = rootStyle.getPropertyValue("--border-strong").trim() || (isLight ? "#bdae93" : "#474037");

    ctx.save();
    ctx.strokeStyle = borderStrong;
    ctx.globalAlpha = isLight ? 0.4 : 0.25;
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const x = Math.round(frac * W) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
    }
    ctx.restore();
    const drawCh = (bins, fill) => {
      ctx.beginPath();
      ctx.moveTo(0, H);
      for (let x = 0; x < 256; x++) ctx.lineTo((x / 255) * W, Math.max(2, H - bins[x] * scaleY));
      ctx.lineTo(W, H);
      ctx.closePath();
      ctx.fillStyle = fill;
      ctx.fill();
    };
    ctx.globalCompositeOperation = isLight ? "source-over" : "screen";
    drawCh(rB, isLight ? "rgba(205, 58, 48, 0.36)" : "rgba(232, 74, 65, 0.45)");
    drawCh(gB, isLight ? "rgba(48, 152, 76, 0.34)" : "rgba(75, 194, 107, 0.42)");
    drawCh(bB, isLight ? "rgba(48, 108, 205, 0.36)" : "rgba(70, 140, 240, 0.45)");
    ctx.globalCompositeOperation = "source-over";
    ctx.save();
    ctx.globalAlpha = isLight ? 0.22 : 0.16;
    drawCh(lB, textColor);
    ctx.restore();
    lastHistLuma = lB;
    lastHistR = rB;
    lastHistG = gB;
    lastHistB = bB;
    drawToneCurve();
    applyBorderPreview(store.activePhoto()?.state?.edits, store.activePhoto());
    if (zebraShadow || zebraHighlight) drawZebraOverlay();
  } catch {
    // ignore cross-origin or blank image errors
  }
}

function drawZebraOverlay() {
  const zc = els.zebraOverlayCanvas;
  const img = els.stageEditImg;
  if (!zc) return;
  const active = (zebraShadow || zebraHighlight) && img && img.complete && img.naturalWidth > 0 && viewMode !== "side" && !beforeHeld;
  zc.hidden = !active;
  if (!active) return;
  const w = Math.min(360, img.naturalWidth);
  const h = Math.max(1, Math.round((w / img.naturalWidth) * img.naturalHeight));
  if (zc.width !== w || zc.height !== h) { zc.width = w; zc.height = h; }
  const ctx = zc.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  const im = ctx.getImageData(0, 0, w, h);
  const d = im.data;
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const idx = (y * w + x) * 4;
      const r = d[idx];
      const g = d[idx + 1];
      const b = d[idx + 2];
      const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const stripe = ((x + y) & 4) !== 0;
      if (zebraHighlight && l >= 252 && stripe) {
        d[idx] = 240; d[idx + 1] = 68; d[idx + 2] = 68; d[idx + 3] = 215;
      } else if (zebraShadow && l <= 3 && stripe) {
        d[idx] = 68; d[idx + 1] = 152; d[idx + 2] = 245; d[idx + 3] = 215;
      } else {
        d[idx + 3] = 0;
      }
    }
  }
  ctx.putImageData(im, 0, 0);
}

function evaluateMonotoneCurve(pts, x) {
  if (x <= pts[0][0]) return pts[0][1];
  const n = pts.length;
  if (x >= pts[n - 1][0]) return pts[n - 1][1];
  let idx = 0;
  for (let i = 0; i < n - 1; i++) {
    if (x >= pts[i][0] && x <= pts[i + 1][0]) { idx = i; break; }
  }
  const [x0, y0] = pts[idx];
  const [x1, y1] = pts[idx + 1];
  const h = Math.max(1e-5, x1 - x0);
  const t = (x - x0) / h;
  const slope = (i) => {
    if (i === 0) return (pts[1][1] - pts[0][1]) / Math.max(1e-5, pts[1][0] - pts[0][0]);
    if (i === n - 1) return (pts[n - 1][1] - pts[n - 2][1]) / Math.max(1e-5, pts[n - 1][0] - pts[n - 2][0]);
    const sL = (pts[i][1] - pts[i - 1][1]) / Math.max(1e-5, pts[i][0] - pts[i - 1][0]);
    const sR = (pts[i + 1][1] - pts[i][1]) / Math.max(1e-5, pts[i + 1][0] - pts[i][0]);
    return sL * sR <= 0 ? 0 : (sL + sR) * 0.5;
  };
  const m0 = slope(idx);
  const m1 = slope(idx + 1);
  const t2 = t * t;
  const t3 = t2 * t;
  return Math.max(0, Math.min(1, (2 * t3 - 3 * t2 + 1) * y0 + (t3 - 2 * t2 + t) * h * m0 + (-2 * t3 + 3 * t2) * y1 + (t3 - t2) * h * m1));
}

const CURVE_CHANNELS = {
  rgb: { field: "curve_points", label: "Reset Curve", dark: "#f2ede4", light: "#22201d" },
  r: { field: "curve_points_r", label: "Reset Red", dark: "#ef5a4f", light: "#c6342a" },
  g: { field: "curve_points_g", label: "Reset Green", dark: "#4cd46e", light: "#21853b" },
  b: { field: "curve_points_b", label: "Reset Blue", dark: "#4f95ff", light: "#2563c4" },
};
const CURVE_CHANNEL_ORDER = ["rgb", "r", "g", "b"];

function getCurvePoints(edits, ch, ensure = false) {
  const key = (CURVE_CHANNELS[ch] || CURVE_CHANNELS.rgb).field;
  if (!edits) return DEFAULT_CURVE;
  if (!Array.isArray(edits[key]) || edits[key].length < 2) {
    if (!ensure) return DEFAULT_CURVE;
    edits[key] = cloneObj(DEFAULT_CURVE);
  }
  return edits[key];
}

function isCurveModified(pts) {
  return Array.isArray(pts) && pts.some((pt) => Math.abs(pt[0] - pt[1]) > 0.002);
}

function syncCurveChannelUI(edits) {
  if (els.curveChannelBar) {
    for (const btn of els.curveChannelBar.querySelectorAll("[data-curve-ch]")) {
      const ch = btn.dataset.curveCh;
      const active = ch === activeCurveChannel;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-checked", active ? "true" : "false");
      btn.classList.toggle("is-modified", isCurveModified(getCurvePoints(edits, ch)));
    }
  }
  if (els.resetCurveBtn) {
    const meta = CURVE_CHANNELS[activeCurveChannel] || CURVE_CHANNELS.rgb;
    els.resetCurveBtn.textContent = meta.label;
    els.resetCurveBtn.title = `Reset ${activeCurveChannel === "rgb" ? "master RGB" : activeCurveChannel.toUpperCase()} tone curve`;
  }
}

function drawToneCurve() {
  const c = els.curveCanvas;
  if (!c) return;
  const rect = c.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const targetW = Math.round(rect.width * dpr);
  const targetH = Math.round(rect.height * dpr);
  if (c.width !== targetW || c.height !== targetH) {
    c.width = targetW;
    c.height = targetH;
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width;
  const H = rect.height;
  const rootStyle = getComputedStyle(document.documentElement);
  const isLight = document.documentElement.dataset.colorScheme === "light";
  const textColor = rootStyle.getPropertyValue("--text").trim() || (isLight ? "#22201d" : "#ece6dc");
  const borderStrong = rootStyle.getPropertyValue("--border-strong").trim() || (isLight ? "#bdae93" : "#474037");
  const cardSolid = rootStyle.getPropertyValue("--bg-card-solid").trim() || (isLight ? "#f4f1ea" : "#2a2825");
  ctx.clearRect(0, 0, W, H);
  ctx.save();
  ctx.strokeStyle = borderStrong;
  ctx.globalAlpha = 0.35;
  ctx.lineWidth = 1;
  for (const f of [0.25, 0.5, 0.75]) {
    ctx.beginPath(); ctx.moveTo(f * W, 0); ctx.lineTo(f * W, H); ctx.moveTo(0, f * H); ctx.lineTo(W, f * H); ctx.stroke();
  }
  ctx.strokeStyle = textColor;
  ctx.globalAlpha = 0.22;
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(0, H); ctx.lineTo(W, 0); ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();

  const p = store.activePhoto();
  const edits = p?.state?.edits || null;
  syncCurveChannelUI(edits);

  const activeMeta = CURVE_CHANNELS[activeCurveChannel] || CURVE_CHANNELS.rgb;
  const activeColor = isLight ? activeMeta.light : activeMeta.dark;
  const pts = getCurvePoints(edits, activeCurveChannel);

  const histBins =
    activeCurveChannel === "r" ? lastHistR
    : activeCurveChannel === "g" ? lastHistG
    : activeCurveChannel === "b" ? lastHistB
    : lastHistLuma;
  const histColor = activeCurveChannel === "rgb" ? textColor : activeColor;
  const drawHistShape = (bins, peak, fillAlpha, strokeAlpha) => {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(0, H);
    for (let k = 0; k < 256; k++) {
      ctx.lineTo((k / 255) * W, H - Math.min(H * 0.92, (bins[k] / peak) * H * 0.85));
    }
    ctx.lineTo(W, H);
    ctx.closePath();
    ctx.fillStyle = histColor;
    ctx.globalAlpha = fillAlpha;
    ctx.fill();
    if (strokeAlpha > 0) {
      ctx.beginPath();
      for (let k = 0; k < 256; k++) {
        const x = (k / 255) * W;
        const y = H - Math.min(H * 0.92, (bins[k] / peak) * H * 0.85);
        if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = histColor;
      ctx.lineWidth = 1;
      ctx.globalAlpha = strokeAlpha;
      ctx.stroke();
    }
    ctx.restore();
  };
  if (histBins) {
    const baseBins = (curveDragBaseHist && curveDragBasePts) ? curveDragBaseHist : histBins;
    let peak = 1;
    for (let k = 4; k < 252; k++) peak = Math.max(peak, baseBins[k]);
    if (curveDragBaseHist && curveDragBasePts) {
      // Faint original input histogram for this channel.
      drawHistShape(curveDragBaseHist, peak, isLight ? 0.08 : 0.1, 0);
      // Remap bins through current delta relative to drag-start curve so user sees live shift.
      const warped = new Float32Array(256);
      const baseLut = new Float32Array(256);
      for (let k = 0; k < 256; k++) baseLut[k] = evaluateMonotoneCurve(curveDragBasePts, k / 255);
      for (let k = 0; k < 256; k++) {
        const xOrig = k / 255;
        const yNow = evaluateMonotoneCurve(pts, xOrig);
        const yBase = baseLut[k];
        const shifted = Math.max(0, Math.min(1, xOrig + (yNow - yBase)));
        const dst = Math.round(shifted * 255);
        warped[dst] += curveDragBaseHist[k];
      }
      let wPeak = peak;
      for (let k = 4; k < 252; k++) wPeak = Math.max(wPeak, warped[k]);
      drawHistShape(warped, wPeak, isLight ? 0.28 : 0.3, isLight ? 0.5 : 0.55);
    } else {
      const fillA = activeCurveChannel === "rgb" ? (isLight ? 0.11 : 0.13) : (isLight ? 0.18 : 0.22);
      const strokeA = activeCurveChannel === "rgb" ? 0 : 0.42;
      drawHistShape(histBins, peak, fillA, strokeA);
    }
  }

  const strokeCurve = (cPts, color, width, alpha) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    for (let i = 0; i <= 120; i++) {
      const x = i / 120;
      const py = (1 - evaluateMonotoneCurve(cPts, x)) * H;
      if (i === 0) ctx.moveTo(x * W, py); else ctx.lineTo(x * W, py);
    }
    ctx.stroke();
    ctx.restore();
  };

  // Draw inactive modified channel curves underneath so RGB + white curves read together like Lightroom.
  for (const ch of CURVE_CHANNEL_ORDER) {
    if (ch === activeCurveChannel) continue;
    const otherPts = getCurvePoints(edits, ch);
    if (!isCurveModified(otherPts)) continue;
    const meta = CURVE_CHANNELS[ch];
    strokeCurve(otherPts, isLight ? meta.light : meta.dark, 1.4, isLight ? 0.58 : 0.5);
  }

  strokeCurve(pts, activeColor, 2, 1);
  for (const [x, y] of pts) {
    ctx.beginPath();
    ctx.arc(x * W, (1 - y) * H, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = cardSolid;
    ctx.fill();
    ctx.strokeStyle = activeColor;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function initCurveEditor() {
  const c = els.curveCanvas;
  if (!c) return;
  let dragIdx = -1;
  let gestureId = null;

  els.curveChannelBar?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-curve-ch]");
    if (!btn) return;
    const ch = btn.dataset.curveCh;
    if (!CURVE_CHANNELS[ch] || ch === activeCurveChannel) return;
    activeCurveChannel = ch;
    dragIdx = -1;
    gestureId = null;
    drawToneCurve();
  });

  const toNorm = (ev) => {
    const r = c.getBoundingClientRect();
    return [
      Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)),
      Math.max(0, Math.min(1, 1 - (ev.clientY - r.top) / r.height)),
    ];
  };

  c.addEventListener("pointerdown", (ev) => {
    const p = store.activePhoto();
    if (!p) return;
    const pts = getCurvePoints(p.state.edits, activeCurveChannel, true);
    const [nx, ny] = toNorm(ev);
    gestureId = nextGestureId(`curve_${activeCurveChannel}`);
    let best = -1;
    let bestDist = 0.055;
    for (let i = 0; i < pts.length; i++) {
      const d = Math.hypot(pts[i][0] - nx, pts[i][1] - ny);
      if (d < bestDist) { best = i; bestDist = d; }
    }
    if (best >= 0) {
      dragIdx = best;
    } else if (pts.length < 9 && nx > 0.03 && nx < 0.97) {
      pts.push([nx, ny]);
      pts.sort((a, b) => a[0] - b[0]);
      dragIdx = pts.findIndex((pt) => pt[0] === nx && pt[1] === ny);
      drawToneCurve();
      store.queueEdit(p.photo_id, { delayMs: 75, gestureId, commitGesture: false });
    }
    if (dragIdx >= 0) {
      const srcHist =
        activeCurveChannel === "r" ? lastHistR
        : activeCurveChannel === "g" ? lastHistG
        : activeCurveChannel === "b" ? lastHistB
        : lastHistLuma;
      curveDragBaseHist = srcHist ? new Float32Array(srcHist) : null;
      curveDragBasePts = cloneObj(pts);
      c.setPointerCapture(ev.pointerId);
    }
  });
  c.addEventListener("pointermove", (ev) => {
    const [nx, ny] = toNorm(ev);
    if (els.curveCoordReadout) {
      els.curveCoordReadout.textContent = `${Math.round(nx * 255)}, ${Math.round(ny * 255)}`;
    }
    if (dragIdx < 0) return;
    const p = store.activePhoto();
    if (!p) return;
    const pts = getCurvePoints(p.state.edits, activeCurveChannel, true);
    if (dragIdx === 0) { pts[0][0] = 0; pts[0][1] = ny; }
    else if (dragIdx === pts.length - 1) { pts[dragIdx][0] = 1; pts[dragIdx][1] = ny; }
    else {
      pts[dragIdx][0] = Math.max(pts[dragIdx - 1][0] + 0.025, Math.min(pts[dragIdx + 1][0] - 0.025, nx));
      pts[dragIdx][1] = ny;
    }
    if (els.curveCoordReadout) {
      els.curveCoordReadout.textContent = `${Math.round(pts[dragIdx][0] * 255)}, ${Math.round(pts[dragIdx][1] * 255)}`;
    }
    drawToneCurve();
    store.queueEdit(p.photo_id, { delayMs: 75, gestureId, commitGesture: false });
  });
  c.addEventListener("pointerleave", () => {
    if (dragIdx < 0 && els.curveCoordReadout) els.curveCoordReadout.textContent = "";
  });
  const endDrag = () => {
    const p = store.activePhoto();
    if (dragIdx >= 0 && p) {
      store.queueEdit(p.photo_id, { delayMs: 0, gestureId: gestureId || nextGestureId(`curve_${activeCurveChannel}`), commitGesture: true });
    }
    dragIdx = -1;
    gestureId = null;
    curveDragBaseHist = null;
    curveDragBasePts = null;
    drawToneCurve();
  };
  c.addEventListener("pointerup", endDrag);
  c.addEventListener("pointercancel", endDrag);
  c.addEventListener("lostpointercapture", endDrag);
  c.addEventListener("dblclick", (ev) => {
    const p = store.activePhoto();
    if (!p) return;
    const pts = getCurvePoints(p.state.edits, activeCurveChannel, true);
    const [nx, ny] = toNorm(ev);
    for (let i = 1; i < pts.length - 1; i++) {
      if (Math.hypot(pts[i][0] - nx, pts[i][1] - ny) < 0.06) {
        pts.splice(i, 1);
        drawToneCurve();
        store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId(`curve_${activeCurveChannel}_d`), commitGesture: true });
        return;
      }
    }
  });
  els.resetCurveBtn?.addEventListener("click", () => {
    const p = store.activePhoto();
    if (!p) return;
    const key = (CURVE_CHANNELS[activeCurveChannel] || CURVE_CHANNELS.rgb).field;
    p.state.edits[key] = cloneObj(DEFAULT_CURVE);
    drawToneCurve();
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId(`curve_${activeCurveChannel}_r`), commitGesture: true });
  });
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => drawToneCurve());
    ro.observe(c);
  }
  initGrainCurveEditor();
}

const DEFAULT_GRAIN_CURVE = [[0.0, 0.5], [0.5, 0.5], [1.0, 0.5]];
const GRAIN_CURVE_PAD = 6;

function getGrainCurvePoints(edits, ensureWritable = false) {
  let pts = edits?.grain_curve;
  if (!Array.isArray(pts) || pts.length < 2) {
    if (!ensureWritable) return DEFAULT_GRAIN_CURVE;
    edits.grain_curve = cloneObj(DEFAULT_GRAIN_CURVE);
    return edits.grain_curve;
  }
  return pts;
}

function drawGrainCurve() {
  const c = els.grainCurveCanvas;
  if (!c) return;
  const rect = c.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const tw = Math.round(rect.width * dpr);
  const th = Math.round(rect.height * dpr);
  if (c.width !== tw || c.height !== th) { c.width = tw; c.height = th; }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width;
  const H = rect.height;
  const pad = GRAIN_CURVE_PAD;
  const plotW = Math.max(1, W - pad * 2);
  const plotH = Math.max(1, H - pad * 2);
  const toX = (nx) => pad + nx * plotW;
  const toY = (ny) => pad + (1 - ny) * plotH;
  const rs = getComputedStyle(document.documentElement);
  const amber = rs.getPropertyValue("--amber").trim() || "#e2a74e";
  const borderStrong = rs.getPropertyValue("--border-strong").trim() || "#474037";
  const cardSolid = rs.getPropertyValue("--bg-card-solid").trim() || "#221e1a";
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = borderStrong;
  ctx.globalAlpha = 0.35;
  ctx.lineWidth = 1;
  for (const f of [0.25, 0.5, 0.75]) {
    ctx.beginPath();
    ctx.moveTo(toX(f), pad); ctx.lineTo(toX(f), H - pad);
    ctx.moveTo(pad, toY(f)); ctx.lineTo(W - pad, toY(f));
    ctx.stroke();
  }
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.globalAlpha = 0.32;
  ctx.beginPath(); ctx.moveTo(pad, toY(0.5)); ctx.lineTo(W - pad, toY(0.5)); ctx.stroke();
  ctx.restore();
  ctx.globalAlpha = 1;
  const pts = getGrainCurvePoints(store.activePhoto()?.state?.edits || null);
  const samples = 120;
  ctx.beginPath();
  ctx.moveTo(toX(0), toY(0));
  for (let i = 0; i <= samples; i++) {
    const nx = i / samples;
    ctx.lineTo(toX(nx), toY(evaluateMonotoneCurve(pts, nx)));
  }
  ctx.lineTo(toX(1), toY(0));
  ctx.closePath();
  ctx.fillStyle = amber;
  ctx.globalAlpha = 0.14;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.beginPath();
  for (let i = 0; i <= samples; i++) {
    const nx = i / samples;
    const px = toX(nx);
    const py = toY(evaluateMonotoneCurve(pts, nx));
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = amber;
  ctx.lineWidth = 2;
  ctx.stroke();
  for (const [x, y] of pts) {
    ctx.beginPath();
    ctx.arc(toX(x), toY(y), 4.2, 0, Math.PI * 2);
    ctx.fillStyle = cardSolid;
    ctx.fill();
    ctx.strokeStyle = amber;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function initGrainCurveEditor() {
  const c = els.grainCurveCanvas;
  if (!c) return;
  let dragIdx = -1;
  let gid = null;
  const toNorm = (ev) => {
    const r = c.getBoundingClientRect();
    const plotW = Math.max(1, r.width - GRAIN_CURVE_PAD * 2);
    const plotH = Math.max(1, r.height - GRAIN_CURVE_PAD * 2);
    return [
      Math.max(0, Math.min(1, (ev.clientX - r.left - GRAIN_CURVE_PAD) / plotW)),
      Math.max(0, Math.min(1, 1 - (ev.clientY - r.top - GRAIN_CURVE_PAD) / plotH)),
    ];
  };
  c.addEventListener("pointerdown", (ev) => {
    const p = store.activePhoto();
    if (!p) return;
    const pts = getGrainCurvePoints(p.state.edits, true);
    const [nx, ny] = toNorm(ev);
    gid = nextGestureId("grain_c");
    let best = -1;
    let bestD = 0.08;
    for (let i = 0; i < pts.length; i++) {
      const d = Math.hypot(pts[i][0] - nx, pts[i][1] - ny);
      if (d < bestD) { best = i; bestD = d; }
    }
    if (best >= 0) dragIdx = best;
    else if (pts.length < 7 && nx > 0.03 && nx < 0.97) {
      pts.push([nx, ny]);
      pts.sort((a, b) => a[0] - b[0]);
      dragIdx = pts.findIndex((pt) => pt[0] === nx && pt[1] === ny);
      drawGrainCurve();
      store.queueEdit(p.photo_id, { delayMs: 75, gestureId: gid, commitGesture: false });
    }
    if (dragIdx >= 0) c.setPointerCapture(ev.pointerId);
  });
  c.addEventListener("pointermove", (ev) => {
    const [nx, ny] = toNorm(ev);
    if (els.grainCoordReadout) els.grainCoordReadout.textContent = `${Math.round(nx * 100)}%, ${Math.round(ny * 100)}%`;
    if (dragIdx < 0) return;
    const p = store.activePhoto();
    if (!p) return;
    const pts = getGrainCurvePoints(p.state.edits, true);
    if (dragIdx === 0) { pts[0][0] = 0; pts[0][1] = ny; }
    else if (dragIdx === pts.length - 1) { pts[dragIdx][0] = 1; pts[dragIdx][1] = ny; }
    else {
      pts[dragIdx][0] = Math.max(pts[dragIdx - 1][0] + 0.03, Math.min(pts[dragIdx + 1][0] - 0.03, nx));
      pts[dragIdx][1] = ny;
    }
    drawGrainCurve();
    store.queueEdit(p.photo_id, { delayMs: 75, gestureId: gid, commitGesture: false });
  });
  c.addEventListener("pointerleave", () => { if (dragIdx < 0 && els.grainCoordReadout) els.grainCoordReadout.textContent = ""; });
  const end = () => {
    const p = store.activePhoto();
    if (dragIdx >= 0 && p) store.queueEdit(p.photo_id, { delayMs: 0, gestureId: gid || nextGestureId("grain_c"), commitGesture: true });
    dragIdx = -1;
    gid = null;
  };
  c.addEventListener("pointerup", end);
  c.addEventListener("pointercancel", end);
  c.addEventListener("lostpointercapture", end);
  c.addEventListener("dblclick", (ev) => {
    const p = store.activePhoto();
    if (!p) return;
    const pts = getGrainCurvePoints(p.state.edits, true);
    const [nx, ny] = toNorm(ev);
    for (let i = 1; i < pts.length - 1; i++) {
      if (Math.hypot(pts[i][0] - nx, pts[i][1] - ny) < 0.08) {
        pts.splice(i, 1);
        drawGrainCurve();
        store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("grain_cd"), commitGesture: true });
        return;
      }
    }
  });
  els.resetGrainCurveBtn?.addEventListener("click", () => {
    const p = store.activePhoto();
    if (!p) return;
    p.state.edits.grain_curve = cloneObj(DEFAULT_GRAIN_CURVE);
    drawGrainCurve();
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("grain_cr"), commitGesture: true });
  });
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => drawGrainCurve()).observe(c);
  }
}

function buildWheelBackground(targetW = wheelBgCanvas.width, targetH = wheelBgCanvas.height, dpr = Math.min(3, window.devicePixelRatio || 1)) {
  const c = wheelBgCanvas;
  if (c.width !== targetW) c.width = targetW;
  if (c.height !== targetH) c.height = targetH;
  const ctx = c.getContext("2d");
  const W = c.width;
  const H = c.height;
  const cx = W / 2;
  const cy = H / 2;
  const rad = Math.min(cx, cy) - 4 * dpr;
  const img = ctx.createImageData(W, H);
  const d = img.data;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const dx = x - cx;
      const dy = cy - y;
      const r = Math.hypot(dx, dy) / Math.max(1, rad);
      const idx = (y * W + x) * 4;
      if (r <= 1) {
        const hue = ((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360;
        const cCh = r * 0.85;
        const hp = hue / 60;
        const xv = cCh * (1 - Math.abs((hp % 2) - 1));
        const rgb =
          hp < 1 ? [cCh, xv, 0] : hp < 2 ? [xv, cCh, 0] : hp < 3 ? [0, cCh, xv] :
          hp < 4 ? [0, xv, cCh] : hp < 5 ? [xv, 0, cCh] : [cCh, 0, xv];
        const m = 0.25 + (1 - r) * 0.30;
        d[idx] = Math.round((rgb[0] + m) * 255);
        d[idx + 1] = Math.round((rgb[1] + m) * 255);
        d[idx + 2] = Math.round((rgb[2] + m) * 255);
        d[idx + 3] = 255;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
}

function drawGradingWheel() {
  const c = els.wheelCanvas;
  if (!c) return;
  const rect = c.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const targetW = Math.round(rect.width * dpr);
  const targetH = Math.round(rect.height * dpr);
  if (c.width !== targetW || c.height !== targetH) {
    c.width = targetW;
    c.height = targetH;
  }
  if (wheelBgCanvas.width !== targetW || wheelBgCanvas.height !== targetH) {
    buildWheelBackground(targetW, targetH, dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width;
  const H = rect.height;
  const cx = W / 2;
  const cy = H / 2;
  const rad = Math.min(cx, cy) - 4;
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(wheelBgCanvas, 0, 0, W, H);
  ctx.strokeStyle = "rgba(0,0,0,0.35)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, rad, 0, Math.PI * 2);
  ctx.moveTo(cx - 6, cy); ctx.lineTo(cx + 6, cy);
  ctx.moveTo(cx, cy - 6); ctx.lineTo(cx, cy + 6);
  ctx.stroke();

  const p = store.activePhoto();
  const hue = p ? p.state.edits[`grade_${activeGradeZone}_hue`] : 45;
  const sat = p ? p.state.edits[`grade_${activeGradeZone}_sat`] : 0;
  if (els.wheelReadout) els.wheelReadout.textContent = `Hue ${Math.round(hue)}° · Sat ${Math.round(sat)}%`;
  const ang = (hue * Math.PI) / 180;
  const dist = (sat / 100) * rad;
  ctx.beginPath();
  ctx.arc(cx + dist * Math.cos(ang), cy - dist * Math.sin(ang), 6, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.strokeStyle = "#141210";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function initGradingWheel() {
  const c = els.wheelCanvas;
  if (c) {
    const rect = c.getBoundingClientRect();
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    if (rect.width >= 10 && rect.height >= 10) {
      buildWheelBackground(Math.round(rect.width * dpr), Math.round(rect.height * dpr), dpr);
    } else {
      buildWheelBackground(Math.round(140 * dpr), Math.round(140 * dpr), dpr);
    }
    if (typeof ResizeObserver !== "undefined") {
      const wRo = new ResizeObserver(() => drawGradingWheel());
      wRo.observe(c);
    }
  } else {
    buildWheelBackground();
  }
  if (els.histCanvas && typeof ResizeObserver !== "undefined") {
    const hRo = new ResizeObserver(() => {
      if (els.stageEditImg?.complete && els.stageEditImg.naturalWidth > 0) {
        computeAndDrawHistogram(els.stageEditImg);
      }
    });
    hRo.observe(els.histCanvas);
  }
  if (!c) return;
  let dragging = false;
  let gestureId = null;
  let dragStartHue = 0;
  let dragStartSat = 0;
  let dragStartX = 0;
  let dragStartY = 0;

  const update = (ev, fine = false) => {
    const p = store.activePhoto();
    if (!p) return;
    const r = c.getBoundingClientRect();
    let dx = ev.clientX - (r.left + r.width / 2);
    let dy = r.top + r.height / 2 - ev.clientY;
    const rad = Math.min(r.width, r.height) / 2 - 4;
    if (fine) {
      const a0 = (dragStartHue * Math.PI) / 180;
      const x0 = Math.cos(a0) * (dragStartSat / 100) * rad;
      const y0 = Math.sin(a0) * (dragStartSat / 100) * rad;
      dx = x0 + (ev.clientX - dragStartX) * 0.2;
      dy = y0 + (dragStartY - ev.clientY) * 0.2;
    }
    p.state.edits[`grade_${activeGradeZone}_sat`] = Math.round(Math.min(100, Math.max(0, (Math.hypot(dx, dy) / rad) * 100)));
    p.state.edits[`grade_${activeGradeZone}_hue`] = Math.round(((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360);
    drawGradingWheel();
    store.queueEdit(p.photo_id, { delayMs: 75, gestureId, commitGesture: false });
  };
  c.addEventListener("pointerdown", (ev) => {
    const p = store.activePhoto();
    if (!p) return;
    dragging = true;
    gestureId = nextGestureId("wheel");
    dragStartX = ev.clientX;
    dragStartY = ev.clientY;
    dragStartHue = Number(p.state.edits[`grade_${activeGradeZone}_hue`] || 0);
    dragStartSat = Number(p.state.edits[`grade_${activeGradeZone}_sat`] || 0);
    c.setPointerCapture(ev.pointerId);
    update(ev, ev.shiftKey);
  });
  c.addEventListener("pointermove", (ev) => { if (dragging) update(ev, ev.shiftKey); });
  c.addEventListener("dblclick", () => {
    const p = store.activePhoto();
    if (!p) return;
    p.state.edits[`grade_${activeGradeZone}_sat`] = 0;
    drawGradingWheel();
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("wheel_d"), commitGesture: true });
  });
  const end = () => {
    const p = store.activePhoto();
    if (dragging && p) store.queueEdit(p.photo_id, { delayMs: 0, gestureId: gestureId || nextGestureId("wheel"), commitGesture: true });
    dragging = false;
    gestureId = null;
  };
  c.addEventListener("pointerup", end);
  c.addEventListener("pointercancel", end);
  c.addEventListener("lostpointercapture", end);

  for (const btn of document.querySelectorAll(".grade-tabs [data-zone]")) {
    btn.addEventListener("click", () => {
      activeGradeZone = btn.dataset.zone;
      for (const b of document.querySelectorAll(".grade-tabs [data-zone]")) b.classList.toggle("active", b === btn);
      drawGradingWheel();
    });
  }
  els.resetZoneWheelBtn?.addEventListener("click", () => {
    const p = store.activePhoto();
    if (!p) return;
    p.state.edits[`grade_${activeGradeZone}_sat`] = 0;
    drawGradingWheel();
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("wheel_r"), commitGesture: true });
  });
  els.borderLinkedToggle?.addEventListener("change", () => {
    const p = store.activePhoto();
    if (!p) return;
    const linked = Boolean(els.borderLinkedToggle.checked);
    p.state.edits.border_linked = linked;
    if (linked) {
      const [t] = resolveBorderSides(p.state.edits);
      for (const sk of BORDER_SIDE_KEYS) p.state.edits[sk] = t;
      p.state.edits.border_width_pct = t;
    }
    syncBorderControls(p.state.edits);
    applyBorderPreview(p.state.edits, p);
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("blink"), commitGesture: true });
  });
  els.borderWhiteBtn?.addEventListener("click", () => {
    if (els.borderColorPicker) els.borderColorPicker.value = "#ffffff";
    updateEditField("border_color", "#ffffff", { delayMs: 10, gestureId: nextGestureId("bcol"), commitGesture: true });
  });
  els.borderBlackBtn?.addEventListener("click", () => {
    if (els.borderColorPicker) els.borderColorPicker.value = "#000000";
    updateEditField("border_color", "#000000", { delayMs: 10, gestureId: nextGestureId("bcol"), commitGesture: true });
  });
  els.borderColorPicker?.addEventListener("input", () => {
    updateEditField("border_color", els.borderColorPicker.value || "#ffffff", { delayMs: 40, gestureId: nextGestureId("bcol"), commitGesture: false });
  });
  els.borderColorPicker?.addEventListener("change", () => {
    updateEditField("border_color", els.borderColorPicker.value || "#ffffff", { delayMs: 10, gestureId: nextGestureId("bcol"), commitGesture: true });
  });
  els.borderStampEnabled?.addEventListener("change", () => {
    const on = Boolean(els.borderStampEnabled.checked);
    if (els.borderStampControls) els.borderStampControls.classList.toggle("is-disabled", !on);
    updateEditField("border_stamp_enabled", on, { delayMs: 10, gestureId: nextGestureId("bstamp"), commitGesture: true });
  });
  for (const [el, key] of [
    [els.borderStampTimestamp, "border_stamp_timestamp"],
    [els.borderStampLocation, "border_stamp_location"],
    [els.borderStampCamera, "border_stamp_camera"],
    [els.borderStampEmulsion, "border_stamp_emulsion"],
    [els.borderStampFilename, "border_stamp_filename"],
  ]) {
    el?.addEventListener("change", () => {
      updateEditField(key, Boolean(el.checked), { delayMs: 10, gestureId: nextGestureId("bstamp"), commitGesture: true });
    });
  }
  els.borderStampCustom?.addEventListener("input", () => {
    updateEditField("border_stamp_custom", String(els.borderStampCustom.value || "").slice(0, 120), { delayMs: 80, gestureId: nextGestureId("btxt"), commitGesture: false });
  });
  els.borderStampCustom?.addEventListener("change", () => {
    updateEditField("border_stamp_custom", String(els.borderStampCustom.value || "").trim().slice(0, 120), { delayMs: 10, gestureId: nextGestureId("btxt"), commitGesture: true });
  });
  els.borderStampPosition?.addEventListener("change", () => {
    updateEditField("border_stamp_position", els.borderStampPosition.value || "bottom_center", { delayMs: 10, gestureId: nextGestureId("bpos"), commitGesture: true });
  });
  els.borderStampDateFormat?.addEventListener("change", () => {
    updateEditField("border_stamp_date_format", els.borderStampDateFormat.value || "d_month_yyyy", { delayMs: 10, gestureId: nextGestureId("bdfmt"), commitGesture: true });
  });
  els.borderStampFont?.addEventListener("change", () => {
    updateEditField("border_stamp_font", els.borderStampFont.value || "mono", { delayMs: 10, gestureId: nextGestureId("bfont"), commitGesture: true });
  });
  els.borderStampStyle?.addEventListener("change", () => {
    updateEditField("border_stamp_style", els.borderStampStyle.value || "regular", { delayMs: 10, gestureId: nextGestureId("bsty"), commitGesture: true });
  });
  els.borderStampAutoBtn?.addEventListener("click", () => {
    updateEditField("border_stamp_color", "", { delayMs: 10, gestureId: nextGestureId("bscol"), commitGesture: true });
  });
  els.borderStampColorPicker?.addEventListener("input", () => {
    updateEditField("border_stamp_color", els.borderStampColorPicker.value || "#1f1f1f", { delayMs: 40, gestureId: nextGestureId("bscol"), commitGesture: false });
  });
  els.borderStampColorPicker?.addEventListener("change", () => {
    updateEditField("border_stamp_color", els.borderStampColorPicker.value || "#1f1f1f", { delayMs: 10, gestureId: nextGestureId("bscol"), commitGesture: true });
  });
  if (typeof ResizeObserver !== "undefined" && els.stage) {
    new ResizeObserver(() => {
      const p = store.activePhoto();
      if (p) applyBorderPreview(p.state.edits, p);
    }).observe(els.stage);
  }
}

/* ---- World-Space 512×512 Tile Compositor + Rotated ROI Fallback ---- */

function clampNum(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function canonicalTileVal(v) {
  if (typeof v === "number") {
    if (!Number.isFinite(v)) return 0;
    const r = Math.round(v * 10000) / 10000;
    return Object.is(r, -0) ? 0 : r;
  }
  if (Array.isArray(v)) return v.map(canonicalTileVal);
  if (v && typeof v === "object") {
    const out = {};
    for (const k of Object.keys(v).sort()) {
      out[k] = canonicalTileVal(v[k]);
    }
    return out;
  }
  return v;
}

function tileEditSig(edits) {
  if (!edits || typeof edits !== "object") return "{}";
  const out = {};
  for (const k of Object.keys(edits).sort()) {
    if (TILE_EXCLUDED_KEYS.has(k)) continue;
    out[k] = canonicalTileVal(edits[k]);
  }
  return JSON.stringify(out);
}

function orientedNativeDims(p) {
  const rawW = Number(p?.native_dims?.[0] || p?.telemetry?.width || 0);
  const rawH = Number(p?.native_dims?.[1] || p?.telemetry?.height || 0);
  if (rawW <= 0 || rawH <= 0) return null;
  const oddRot = (((p?.state?.edits?.rotate_90 || 0) / 90) % 2 + 2) % 2 === 1;
  return oddRot ? { w: rawH, h: rawW } : { w: rawW, h: rawH };
}

function tileKey(photoId, editSig, level, tx, ty) {
  return `${photoId}|${editSig}|L${level}|${tx},${ty}`;
}

function tileBoxForCoords(ow, oh, level, tx, ty, tileSize = TILE_SIZE) {
  const lw = Math.max(1, ow >> level);
  const lh = Math.max(1, oh >> level);
  const px0 = tx * tileSize;
  const py0 = ty * tileSize;
  const px1 = Math.min(lw, px0 + tileSize);
  const py1 = Math.min(lh, py0 + tileSize);
  return { x0: px0 / lw, y0: py0 / lh, x1: px1 / lw, y1: py1 / lh };
}

function tileCoordsForRect(ow, oh, level, ux0, uy0, ux1, uy1) {
  const lw = Math.max(1, ow >> level);
  const lh = Math.max(1, oh >> level);
  const nx = Math.ceil(lw / TILE_SIZE);
  const ny = Math.ceil(lh / TILE_SIZE);
  const tx0 = clampNum(Math.floor((ux0 * lw) / TILE_SIZE), 0, nx - 1);
  const tx1 = clampNum(Math.floor((Math.max(ux0, ux1 - 1e-6) * lw) / TILE_SIZE), tx0, nx - 1);
  const ty0 = clampNum(Math.floor((uy0 * lh) / TILE_SIZE), 0, ny - 1);
  const ty1 = clampNum(Math.floor((Math.max(uy0, uy1 - 1e-6) * lh) / TILE_SIZE), ty0, ny - 1);
  const cx = (tx0 + tx1) * 0.5;
  const cy = (ty0 + ty1) * 0.5;
  const visible = [];
  for (let ty = ty0; ty <= ty1; ty += 1) {
    for (let tx = tx0; tx <= tx1; tx += 1) {
      visible.push({ tx, ty, d2: (tx - cx) ** 2 + (ty - cy) ** 2 });
    }
  }
  visible.sort((a, b) => a.d2 - b.d2);
  const neighbors = [];
  for (let ty = Math.max(0, ty0 - 1); ty <= Math.min(ny - 1, ty1 + 1); ty += 1) {
    for (let tx = Math.max(0, tx0 - 1); tx <= Math.min(nx - 1, tx1 + 1); tx += 1) {
      if (tx >= tx0 && tx <= tx1 && ty >= ty0 && ty <= ty1) continue;
      neighbors.push({ tx, ty, d2: (tx - cx) ** 2 + (ty - cy) ** 2 });
    }
  }
  neighbors.sort((a, b) => a.d2 - b.d2);
  return { lw, lh, nx, ny, visible, neighbors };
}

function invalidateStageFitCache() {
  stageFitCache = null;
}

function getStageFitMetrics() {
  const img = els.stageEditImg;
  const stage = els.stage;
  if (!stage || !img) return null;
  const content = els.compareFrame.hidden ? els.sideFrame : els.compareFrame;
  const photoId = store.state.activePhotoId;
  const natW = img.naturalWidth || 0;
  const natH = img.naturalHeight || 0;
  const animating = Boolean(els.stagePan?.classList.contains("is-zoom-animating"));

  if (
    !animating &&
    stageFitCache &&
    stageFitCache.photoId === photoId &&
    stageFitCache.viewMode === viewMode &&
    stageFitCache.cropMode === cropMode &&
    stageFitCache.natW === natW &&
    stageFitCache.natH === natH &&
    stageFitCache.contentEl === content
  ) {
    const { sr, baseIr, stageW, stageH, contentW, contentH } = stageFitCache;
    let ir = null;
    if (baseIr) {
      const cx = sr.left + sr.width * 0.5;
      const cy = sr.top + sr.height * 0.5;
      const left = cx + (baseIr.left - cx) * zoomLevel + panX;
      const top = cy + (baseIr.top - cy) * zoomLevel + panY;
      const width = baseIr.width * zoomLevel;
      const height = baseIr.height * zoomLevel;
      ir = { left, top, width, height, right: left + width, bottom: top + height };
    }
    return { sr, ir, stageW, stageH, contentW, contentH };
  }

  const sr = stage.getBoundingClientRect();
  const stageW = stage.clientWidth || 1;
  const stageH = stage.clientHeight || 1;
  const contentW = content?.offsetWidth || stageW;
  const contentH = content?.offsetHeight || stageH;
  let ir = null;
  let baseIr = null;
  if (img.complete && natW > 0) {
    const curIr = img.getBoundingClientRect();
    if (curIr.width > 1 && curIr.height > 1) {
      ir = curIr;
      const cx = sr.left + sr.width * 0.5;
      const cy = sr.top + sr.height * 0.5;
      const z = Math.max(0.01, zoomLevel);
      baseIr = {
        left: cx + (curIr.left - panX - cx) / z,
        top: cy + (curIr.top - panY - cy) / z,
        width: curIr.width / z,
        height: curIr.height / z,
      };
    }
  }
  if (!animating && baseIr) {
    stageFitCache = {
      photoId,
      viewMode,
      cropMode,
      natW,
      natH,
      contentEl: content,
      sr: { left: sr.left, top: sr.top, right: sr.right, bottom: sr.bottom, width: sr.width, height: sr.height },
      baseIr,
      stageW,
      stageH,
      contentW,
      contentH,
    };
  }
  return { sr, ir, stageW, stageH, contentW, contentH };
}

function computeTileLayout(p) {
  if (!p || !els.stage || !els.stageEditImg) return null;
  if (zoomLevel < 1.15 || cropMode || viewMode === "side" || beforeHeld || p.quarantined) return null;
  const ed = p.state?.edits || {};
  if (Math.abs(ed.rotate_deg || 0) >= 1e-4) return null;
  const img = els.stageEditImg;
  if (!img.complete || img.naturalWidth <= 0) return null;
  const dims = orientedNativeDims(p);
  if (!dims) return null;
  const cx = clampNum(Number.isFinite(ed.crop_x) ? ed.crop_x : 0, 0, 0.99);
  const cy = clampNum(Number.isFinite(ed.crop_y) ? ed.crop_y : 0, 0, 0.99);
  const cw = clampNum(Number.isFinite(ed.crop_w) ? ed.crop_w : 1, 0.01, 1 - cx);
  const ch = clampNum(Number.isFinite(ed.crop_h) ? ed.crop_h : 1, 0.01, 1 - cy);
  const cropWpx = cw * dims.w;
  const cropHpx = ch * dims.h;
  const cropSquare = Math.abs(cropWpx - cropHpx) <= Math.max(1, Math.max(cropWpx, cropHpx) * 0.02);
  const imgSquare = Math.abs(img.naturalWidth - img.naturalHeight) <= Math.max(1, Math.max(img.naturalWidth, img.naturalHeight) * 0.02);
  if (!cropMode && !cropSquare && !imgSquare && ((cropWpx > cropHpx) !== (img.naturalWidth > img.naturalHeight))) {
    return null;
  }
  const metrics = getStageFitMetrics();
  if (!metrics || !metrics.ir) return null;
  const { sr, ir } = metrics;
  if (ir.width <= 1 || ir.height <= 1) return null;
  const ix0 = Math.max(sr.left, ir.left);
  const iy0 = Math.max(sr.top, ir.top);
  const ix1 = Math.min(sr.right, ir.right);
  const iy1 = Math.min(sr.bottom, ir.bottom);
  if (ix1 - ix0 < 12 || iy1 - iy0 < 12) return null;

  const vx0 = clampNum((ix0 - ir.left) / ir.width, 0, 0.999);
  const vy0 = clampNum((iy0 - ir.top) / ir.height, 0, 0.999);
  const vx1 = clampNum((ix1 - ir.left) / ir.width, vx0 + 0.001, 1);
  const vy1 = clampNum((iy1 - ir.top) / ir.height, vy0 + 0.001, 1);

  const ux0 = cx + vx0 * cw;
  const uy0 = cy + vy0 * ch;
  const ux1 = cx + vx1 * cw;
  const uy1 = cy + vy1 * ch;

  const dpr = Math.min(2.5, Math.max(1, window.devicePixelRatio || 1));
  const effectiveScale = (ir.width / Math.max(1, cw * dims.w)) * dpr;
  const targetLevel = effectiveScale <= 0.28 ? 2 : effectiveScale <= 0.56 ? 1 : 0;
  const grid = tileCoordsForRect(dims.w, dims.h, targetLevel, ux0, uy0, ux1, uy1);
  const baseGrid = targetLevel === 0 ? tileCoordsForRect(dims.w, dims.h, 1, ux0, uy0, ux1, uy1) : null;

  return {
    ow: dims.w,
    oh: dims.h,
    ux0, uy0, ux1, uy1,
    targetLevel,
    visible: grid.visible,
    neighbors: grid.neighbors,
    baseVisible: baseGrid ? baseGrid.visible : [],
  };
}

function placeTileEl(el, box, edits) {
  const cx = Number.isFinite(edits?.crop_x) ? edits.crop_x : 0;
  const cy = Number.isFinite(edits?.crop_y) ? edits.crop_y : 0;
  const cw = Number.isFinite(edits?.crop_w) ? Math.max(0.01, edits.crop_w) : 1;
  const ch = Number.isFinite(edits?.crop_h) ? Math.max(0.01, edits.crop_h) : 1;
  const bleed = (0.35 / Math.max(1, zoomLevel)).toFixed(3);
  const posSig = `${cx.toFixed(6)},${cy.toFixed(6)},${cw.toFixed(6)},${ch.toFixed(6)},${bleed}`;
  if (el._placedPosSig === posSig) return;
  el._placedPosSig = posSig;
  const leftPct = ((box.x0 - cx) / cw) * 100;
  const topPct = ((box.y0 - cy) / ch) * 100;
  const widthPct = ((box.x1 - box.x0) / cw) * 100;
  const heightPct = ((box.y1 - box.y0) / ch) * 100;
  el.style.left = `${leftPct}%`;
  el.style.top = `${topPct}%`;
  el.style.width = box.x1 < 0.9999 ? `calc(${widthPct}% + ${bleed}px)` : `${widthPct}%`;
  el.style.height = box.y1 < 0.9999 ? `calc(${heightPct}% + ${bleed}px)` : `${heightPct}%`;
}

function repositionMountedTiles(edits, { force = false } = {}) {
  if (!els.roiTileLayer || els.roiTileLayer.hidden || mountedTiles.size === 0) {
    lastTileRepositionSig = "";
    return;
  }
  const cx = Number.isFinite(edits?.crop_x) ? edits.crop_x : 0;
  const cy = Number.isFinite(edits?.crop_y) ? edits.crop_y : 0;
  const cw = Number.isFinite(edits?.crop_w) ? Math.max(0.01, edits.crop_w) : 1;
  const ch = Number.isFinite(edits?.crop_h) ? Math.max(0.01, edits.crop_h) : 1;
  const bleed = (0.35 / Math.max(1, zoomLevel)).toFixed(3);
  const sig = `${cx.toFixed(6)},${cy.toFixed(6)},${cw.toFixed(6)},${ch.toFixed(6)},${bleed}`;
  if (!force && sig === lastTileRepositionSig) return;
  lastTileRepositionSig = sig;
  for (const [key, imgEl] of mountedTiles.entries()) {
    const box = tileBoxes.get(key);
    if (box) placeTileEl(imgEl, box, edits);
  }
}

function didStageEditDimsChange() {
  const img = els.stageEditImg;
  if (!img) return false;
  const w = img.naturalWidth || img.offsetWidth || 0;
  const h = img.naturalHeight || img.offsetHeight || 0;
  if (w <= 0 || h <= 0) return false;
  const ow = img.offsetWidth || w;
  const oh = img.offsetHeight || h;
  const prev = lastStageEditDims;
  const changed = Boolean(
    prev && (
      Math.abs(prev.ow - ow) > 1 ||
      Math.abs(prev.oh - oh) > 1 ||
      prev.w !== w ||
      prev.h !== h
    )
  );
  lastStageEditDims = { w, h, ow, oh };
  return changed;
}

function updateTileVignette(edits) {
  const el = els.roiTileVignette;
  if (!el) return;
  const vig = Number(edits?.vignette || 0);
  if (Math.abs(vig) < 1e-3 || mountedTiles.size === 0) {
    el.hidden = true;
    if (Math.abs(vig) < 1e-3) el.style.background = "";
    return;
  }
  const mid = clampNum(Number(edits?.vignette_midpoint ?? 50) / 100, 0.15, 0.85);
  const rawAmt = Math.abs(vig / 100) * 0.65;
  const amt = vig < 0 ? Math.min(0.92, rawAmt) : Math.min(0.65, rawAmt);
  const rgb = vig < 0 ? "0,0,0" : "255,255,255";
  const r0 = mid * 0.45;
  const r1 = 1.05;
  const smoothstep = (t) => t * t * (3 - 2 * t);
  const stops = Array.from({ length: 17 }, (_, i) => {
    const u = i / 16;
    const r = Math.min(1.05, r0 + u * (r1 - r0));
    const a = (amt * smoothstep(u)).toFixed(4);
    return `rgba(${rgb},${a}) ${(r * 100).toFixed(2)}%`;
  });
  el.style.background = `radial-gradient(ellipse farthest-corner at 50% 50%, ${stops.join(", ")})`;
  el.hidden = false;
}

function unmountTileKey(key) {
  const el = mountedTiles.get(key);
  if (el) {
    el.remove();
    mountedTiles.delete(key);
  }
  mediaCache.tiles.unpinKey(key);
}

function removeStaleSigTiles() {
  for (const [key, el] of Array.from(mountedTiles.entries())) {
    if (el.classList.contains("is-stale-sig")) {
      unmountTileKey(key);
    }
  }
}

function pruneStaleSigTiles(maxCount = MAX_STALE_SIG_TILES, keepLevel = 0) {
  const keepPrefix = `${keepLevel}:`;
  const staleOther = [];
  const staleKeep = [];
  for (const [key, el] of mountedTiles.entries()) {
    if (!el.classList.contains("is-stale-sig")) continue;
    if (el.dataset.coord && el.dataset.coord.startsWith(keepPrefix)) staleKeep.push(key);
    else staleOther.push(key);
  }
  const staleKeys = staleOther.concat(staleKeep);
  const overflow = staleKeys.length - maxCount;
  for (let i = 0; i < overflow; i += 1) {
    unmountTileKey(staleKeys[i]);
  }
}

function clearMonolithicRoi() {
  if (roiTimer !== null) { clearTimeout(roiTimer); roiTimer = null; }
  if (roiAbort) { roiAbort.abort(); roiAbort = null; }
  roiGen += 1;
  roiBox = null;
  if (els.roiOverlayImg) {
    els.roiOverlayImg.classList.remove("is-ready");
    els.roiOverlayImg.hidden = true;
    els.roiOverlayImg.removeAttribute("src");
  }
  if (roiObjectUrl) { URL.revokeObjectURL(roiObjectUrl); roiObjectUrl = null; }
}

function clearTileLayer({ abort = true } = {}) {
  if (abort) {
    if (tileAbort) { tileAbort.abort(); tileAbort = null; }
    if (tilePrefetchAbort) { tilePrefetchAbort.abort(); tilePrefetchAbort = null; }
    tileGen += 1;
  }
  for (const key of Array.from(mountedTiles.keys())) {
    unmountTileKey(key);
  }
  tileLayerPhotoId = null;
  tileLayerEditSig = null;
  tileLayerAllVisibleCovered = false;
  lastTileRepositionSig = "";
  if (els.roiTileVignette) {
    els.roiTileVignette.hidden = true;
    els.roiTileVignette.style.background = "";
  }
  if (els.roiTileLayer) {
    els.roiTileLayer.hidden = true;
  }
}

function clearRoiOverlay() {
  clearMonolithicRoi();
  clearTileLayer();
}

function mountTileElement(key, objUrl, box, edits, roleClass, coord = null) {
  const layer = els.roiTileLayer;
  if (!layer) return null;
  if (coord) {
    for (const [k, existing] of Array.from(mountedTiles.entries())) {
      if (k !== key && existing.classList.contains("is-stale-sig") && existing.dataset.coord === coord) {
        unmountTileKey(k);
      }
    }
  }
  let el = mountedTiles.get(key);
  if (!el) {
    el = document.createElement("img");
    el.className = "roi-tile";
    el.alt = "";
    el.draggable = false;
    el.decoding = roleClass === "is-target-mip" ? "sync" : "async";
    if (coord) el.dataset.coord = coord;
    el.src = objUrl;
    layer.insertBefore(el, els.roiTileVignette || null);
    mountedTiles.set(key, el);
  } else if (el.getAttribute("src") !== objUrl) {
    el.src = objUrl;
  }
  if (coord) el.dataset.coord = coord;
  mediaCache.tiles.pinKey(key);
  el.classList.remove("is-stale-sig", "is-base-mip", "is-target-mip");
  el.classList.add(roleClass);
  placeTileEl(el, box, edits);
  if (!el.classList.contains("is-ready")) {
    el.classList.add("is-ready");
  }
  return el;
}

function storeTileBox(key, box) {
  if (!box) return;
  if (tileBoxes.size > 480 && !tileBoxes.has(key)) {
    const oldest = tileBoxes.keys().next().value;
    if (oldest) tileBoxes.delete(oldest);
  }
  tileBoxes.set(key, box);
}

function mountCachedTilesForLayout(p, layout, editSig) {
  const edits = p.state?.edits || {};
  const myId = p.photo_id;
  if (tileLayerPhotoId !== myId) {
    for (const key of Array.from(mountedTiles.keys())) unmountTileKey(key);
    tileLayerPhotoId = myId;
    tileLayerEditSig = editSig;
  } else if (tileLayerEditSig !== editSig) {
    for (const el of mountedTiles.values()) {
      el.classList.remove("is-base-mip", "is-target-mip");
      el.classList.add("is-stale-sig");
    }
    pruneStaleSigTiles(MAX_STALE_SIG_TILES, layout.targetLevel);
    tileLayerEditSig = editSig;
  }

  repositionMountedTiles(edits);
  if (els.roiTileLayer) els.roiTileLayer.hidden = false;

  const missingTarget = [];
  const missingBase = [];
  const activeKeys = new Set();

  for (const { tx, ty } of layout.visible) {
    const key = tileKey(myId, editSig, layout.targetLevel, tx, ty);
    const coord = `${layout.targetLevel}:${tx},${ty}`;
    activeKeys.add(key);
    const hit = mediaCache.get("tiles", key);
    if (hit) {
      const box = tileBoxes.get(key) || tileBoxForCoords(layout.ow, layout.oh, layout.targetLevel, tx, ty);
      storeTileBox(key, box);
      mountTileElement(key, hit, box, edits, "is-target-mip", coord);
    } else {
      if (mountedTiles.has(key)) unmountTileKey(key);
      missingTarget.push({ tx, ty, key });
    }
  }

  if (layout.targetLevel === 0 && missingTarget.length > 0) {
    const readyL0Coords = new Set();
    for (const el of mountedTiles.values()) {
      if (
        el.dataset.coord &&
        el.dataset.coord.startsWith("0:") &&
        el.classList.contains("is-ready") &&
        el.complete &&
        el.naturalWidth > 0 &&
        (el.classList.contains("is-target-mip") || el.classList.contains("is-stale-sig"))
      ) {
        readyL0Coords.add(el.dataset.coord);
      }
    }
    const allVisibleL0Covered =
      layout.visible.length > 0 &&
      layout.visible.every(({ tx, ty }) => readyL0Coords.has(`0:${tx},${ty}`));
    if (!allVisibleL0Covered) {
      for (const { tx, ty } of layout.baseVisible) {
        const key = tileKey(myId, editSig, 1, tx, ty);
        const coord = `1:${tx},${ty}`;
        activeKeys.add(key);
        const hit = mediaCache.get("tiles", key);
        if (hit) {
          const box = tileBoxes.get(key) || tileBoxForCoords(layout.ow, layout.oh, 1, tx, ty);
          storeTileBox(key, box);
          mountTileElement(key, hit, box, edits, "is-base-mip", coord);
        } else {
          if (mountedTiles.has(key)) unmountTileKey(key);
          missingBase.push({ tx, ty, key });
        }
      }
    }
  } else if (layout.targetLevel !== 0) {
    for (const [key, el] of Array.from(mountedTiles.entries())) {
      if (!el.classList.contains("is-stale-sig") && !activeKeys.has(key)) {
        unmountTileKey(key);
      }
    }
  }

  tileLayerAllVisibleCovered = missingTarget.length === 0 && layout.visible.length > 0;
  if (tileLayerAllVisibleCovered) {
    removeStaleSigTiles();
    for (const [key, el] of Array.from(mountedTiles.entries())) {
      if (!activeKeys.has(key)) unmountTileKey(key);
    }
  }
  updateTileVignette(edits, tileLayerAllVisibleCovered);

  return { missingTarget, missingBase };
}

function syncTileOverlayHits() {
  const p = store.activePhoto();
  if (!p || zoomLevel < 1.15 || cropMode || viewMode === "side" || beforeHeld || p.quarantined) {
    return false;
  }
  if (Math.abs(p.state?.edits?.rotate_deg || 0) >= 1e-4) return false;
  const layout = computeTileLayout(p);
  if (!layout) return false;
  clearMonolithicRoi();
  mountCachedTilesForLayout(p, layout, tileEditSig(p.state?.edits));
  return true;
}

async function runTilePool(items, concurrency, fn) {
  let idx = 0;
  const workers = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (idx < items.length) {
      const item = items[idx++];
      await fn(item);
    }
  });
  await Promise.all(workers);
}

async function syncTileOverlay() {
  const p = store.activePhoto();
  if (!p || zoomLevel < 1.15 || cropMode || viewMode === "side" || beforeHeld || p.quarantined) {
    store.endActionWork("tiles");
    store.endActionWork("roi");
    clearRoiOverlay();
    return;
  }
  if (Math.abs(p.state?.edits?.rotate_deg || 0) >= 1e-4) {
    store.endActionWork("tiles");
    clearTileLayer();
    await fetchRoiNow();
    return;
  }
  const layout = computeTileLayout(p);
  if (!layout) {
    store.endActionWork("tiles");
    // Native dimensions not loaded yet: fall back cleanly until ready.
    if (!orientedNativeDims(p)) {
      clearTileLayer();
      await fetchRoiNow();
    }
    return;
  }

  clearMonolithicRoi();
  const myId = p.photo_id;
  const myEditSig = tileEditSig(p.state?.edits);
  const { missingTarget, missingBase } = mountCachedTilesForLayout(p, layout, myEditSig);

  if (store.hasPendingEdits(myId)) {
    roiTimer = setTimeout(() => { roiTimer = null; void syncTileOverlay(); }, 25);
    return;
  }

  if (tileAbort) tileAbort.abort();
  if (tilePrefetchAbort) tilePrefetchAbort.abort();
  abortActivePhotoTileWarm();
  const ctrl = new AbortController();
  tileAbort = ctrl;
  const myGen = ++tileGen;
  const myRev = p.photo_rev || 0;
  const myActionSeq = store.getActionSeq();

  const isCurrent = () => {
    if (myGen !== tileGen || myId !== store.state.activePhotoId) return false;
    if (zoomLevel < 1.15 || cropMode || viewMode === "side" || beforeHeld) return false;
    const ap = store.activePhoto();
    if (!ap || ap.quarantined) return false;
    if (Math.abs(ap.state?.edits?.rotate_deg || 0) >= 1e-4) return false;
    return tileEditSig(ap.state?.edits) === myEditSig;
  };

  const fetchAndMount = async ({ tx, ty, key }, level, roleClass) => {
    for (let attempt = 0; attempt < 2; attempt += 1) {
      if (!isCurrent()) return;
      try {
        const res = await api.fetchTile(
          myId,
          { level, tx, ty, tile_size: TILE_SIZE, prefetch: false, rev: myRev },
          ctrl.signal
        );
        if (res.cancelled || !isCurrent()) return;
        const box = res.box || tileBoxForCoords(layout.ow, layout.oh, level, tx, ty);
        storeTileBox(key, box);
        const objUrl = mediaCache.set("tiles", key, res.blob, myId);
        mediaCache.tiles.pinKey(key);
        const probe = new Image();
        probe.src = objUrl;
        try {
          await probe.decode();
        } catch {
          if (!mountedTiles.has(key)) mediaCache.tiles.unpinKey(key);
          if (attempt === 0 && isCurrent() && !ctrl.signal.aborted) {
            await new Promise((r) => setTimeout(r, 80));
            continue;
          }
          return;
        }
        if (!isCurrent()) {
          if (!mountedTiles.has(key)) mediaCache.tiles.unpinKey(key);
          return;
        }
        const ap = store.activePhoto();
        const tileEl = mountTileElement(key, objUrl, box, ap?.state?.edits || {}, roleClass, `${level}:${tx},${ty}`);
        if (level === layout.targetLevel && tileEl) {
          await waitForImgPaint(tileEl, { isStillCurrent: isCurrent });
        }
        return;
      } catch (err) {
        if (err && err.name === "AbortError") return;
        if (attempt === 0 && isCurrent() && !ctrl.signal.aborted) {
          await new Promise((r) => setTimeout(r, 80));
          continue;
        }
      }
    }
  };

  try {
    // Step 2: progressive L1 base mip if L0 targets are missing and L1 isn't cached yet.
    if (missingBase.length > 0 && missingTarget.length > 0) {
      await runTilePool(missingBase, 3, (item) => fetchAndMount(item, 1, "is-base-mip"));
      if (!isCurrent()) return;
    }

    // Step 3: fetch missing target-level visible tiles (leaves HTTP/1.1 headroom for SSE + POST /state).
    if (missingTarget.length > 0) {
      await runTilePool(missingTarget, 4, (item) => fetchAndMount(item, layout.targetLevel, "is-target-mip"));
      if (!isCurrent()) return;
    }

    const allVisibleReady = layout.visible.every(({ tx, ty }) => {
      const key = tileKey(myId, myEditSig, layout.targetLevel, tx, ty);
      const el = mountedTiles.get(key);
      return Boolean(el && el.classList.contains("is-ready") && el.classList.contains("is-target-mip"));
    });
    if (allVisibleReady) {
      tileLayerAllVisibleCovered = layout.visible.length > 0;
      removeStaleSigTiles();
      const keepKeys = new Set();
      for (const { tx, ty } of layout.visible) {
        keepKeys.add(tileKey(myId, myEditSig, layout.targetLevel, tx, ty));
      }
      if (layout.targetLevel === 0) {
        for (const { tx, ty } of layout.baseVisible) {
          keepKeys.add(tileKey(myId, myEditSig, 1, tx, ty));
        }
      }
      for (const key of Array.from(mountedTiles.keys())) {
        if (!keepKeys.has(key)) unmountTileKey(key);
      }
      updateTileVignette(store.activePhoto()?.state?.edits || {}, tileLayerAllVisibleCovered);
    } else if (isCurrent()) {
      removeStaleSigTiles();
      updateTileVignette(store.activePhoto()?.state?.edits || {}, false);
    }

    // All visible target tiles finished decoding/painting for this action (prefetch runs outside the timer).
    if (isCurrent()) store.endActionWork("tiles", myActionSeq);

    // Step 4: 1-ring background prefetch (up to 6 adjacent uncached neighbor tiles).
    if (!isCurrent()) return;
    const prefetchQueue = [];
    for (const { tx, ty } of layout.neighbors) {
      const key = tileKey(myId, myEditSig, layout.targetLevel, tx, ty);
      if (mediaCache.get("tiles", key)) continue;
      prefetchQueue.push({ tx, ty, key });
      if (prefetchQueue.length >= 6) break;
    }
    if (prefetchQueue.length > 0) {
      const pCtrl = new AbortController();
      tilePrefetchAbort = pCtrl;
      try {
        await runTilePool(prefetchQueue, 2, async ({ tx, ty, key }) => {
          if (!isCurrent() || pCtrl.signal.aborted) return;
          try {
            const res = await api.fetchTile(
              myId,
              { level: layout.targetLevel, tx, ty, tile_size: TILE_SIZE, prefetch: true, rev: myRev },
              pCtrl.signal
            );
            if (res.cancelled || !isCurrent()) return;
            const box = res.box || tileBoxForCoords(layout.ow, layout.oh, layout.targetLevel, tx, ty);
            storeTileBox(key, box);
            mediaCache.set("tiles", key, res.blob, myId);
          } catch (err) {
            if (err && err.name === "AbortError") return;
          }
        });
      } finally {
        if (tilePrefetchAbort === pCtrl) tilePrefetchAbort = null;
      }
    }
  } finally {
    if (tileAbort === ctrl) tileAbort = null;
  }
}

function placeRoiOverlay() {
  if (!roiBox || !els.roiOverlayImg || !els.stageEditImg || els.roiOverlayImg.hidden) return;
  const img = els.stageEditImg;
  const iw = img.offsetWidth;
  const ih = img.offsetHeight;
  if (iw <= 0 || ih <= 0) return;
  els.roiOverlayImg.style.left = `${img.offsetLeft + roiBox.x0 * iw}px`;
  els.roiOverlayImg.style.top = `${img.offsetTop + roiBox.y0 * ih}px`;
  els.roiOverlayImg.style.width = `${(roiBox.x1 - roiBox.x0) * iw}px`;
  els.roiOverlayImg.style.height = `${(roiBox.y1 - roiBox.y0) * ih}px`;
}

function computeVisibleRoiBox() {
  const img = els.stageEditImg;
  if (!img || !img.complete || img.naturalWidth <= 0) return null;
  const sr = els.stage.getBoundingClientRect();
  const ir = img.getBoundingClientRect();
  if (ir.width <= 1 || ir.height <= 1) return null;
  const ix0 = Math.max(sr.left, ir.left);
  const iy0 = Math.max(sr.top, ir.top);
  const ix1 = Math.min(sr.right, ir.right);
  const iy1 = Math.min(sr.bottom, ir.bottom);
  if (ix1 - ix0 < 12 || iy1 - iy0 < 12) return null;
  const x0 = Math.max(0, Math.min(0.99, (ix0 - ir.left) / ir.width));
  const y0 = Math.max(0, Math.min(0.99, (iy0 - ir.top) / ir.height));
  const x1 = Math.max(x0 + 0.01, Math.min(1, (ix1 - ir.left) / ir.width));
  const y1 = Math.max(y0 + 0.01, Math.min(1, (iy1 - ir.top) / ir.height));
  const dpr = Math.min(2.5, Math.max(1, window.devicePixelRatio || 1));
  const max_edge = Math.min(2048, Math.max(512, Math.round(Math.max(ix1 - ix0, iy1 - iy0) * dpr)));
  return { x0, y0, x1, y1, max_edge };
}

async function fetchRoiNow() {
  const p = store.activePhoto();
  if (!p || zoomLevel < 1.15 || cropMode || viewMode === "side" || beforeHeld || p.quarantined) {
    store.endActionWork("roi");
    clearRoiOverlay();
    return;
  }
  if (store.hasPendingEdits(p.photo_id)) {
    roiTimer = setTimeout(() => { roiTimer = null; void fetchRoiNow(); }, 130);
    return;
  }
  const vis = computeVisibleRoiBox();
  if (!vis) {
    store.endActionWork("roi");
    return;
  }
  if (roiAbort) roiAbort.abort();
  const ctrl = new AbortController();
  roiAbort = ctrl;
  const myGen = ++roiGen;
  const myId = p.photo_id;
  const myRev = p.photo_rev || 0;
  const myActionSeq = store.getActionSeq();

  try {
    const res = await api.fetchRoi(myId, { ...vis, rev: myRev, apply_crop: !cropMode }, ctrl.signal);
    if (res.cancelled) {
      store.endActionWork("roi", myActionSeq);
      return;
    }
    const latestRev = store.photoById(myId)?.photo_rev || 0;
    if (Number.isFinite(res.photoRev) && res.photoRev < latestRev) {
      store.endActionWork("roi", myActionSeq);
      return;
    }
    const url = URL.createObjectURL(res.blob);
    const probe = new Image();
    probe.src = url;
    try {
      await probe.decode();
    } catch {
      URL.revokeObjectURL(url);
      store.endActionWork("roi", myActionSeq);
      return;
    }

    if (
      myGen !== roiGen || myId !== store.state.activePhotoId ||
      zoomLevel < 1.15 || cropMode || viewMode === "side" || beforeHeld
    ) {
      URL.revokeObjectURL(url);
      store.endActionWork("roi", myActionSeq);
      return;
    }
    const oldUrl = roiObjectUrl;
    roiObjectUrl = url;
    roiBox = res.box;
    els.roiOverlayImg.src = url;
    els.roiOverlayImg.hidden = false;
    placeRoiOverlay();
    els.roiOverlayImg.classList.add("is-ready");
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    await waitForImgPaint(els.roiOverlayImg, {
      isStillCurrent: () =>
        myGen === roiGen &&
        myId === store.state.activePhotoId &&
        zoomLevel >= 1.15 &&
        !cropMode &&
        viewMode !== "side" &&
        !beforeHeld,
    });
    if (myGen === roiGen) store.endActionWork("roi", myActionSeq);
  } catch (err) {
    if (err && err.name === "AbortError") return;
    store.endActionWork("roi", myActionSeq);
  } finally {
    if (roiAbort === ctrl) roiAbort = null;
  }
}

function scheduleRoiFetch(delayMs = 120) {
  if (roiTimer !== null) { clearTimeout(roiTimer); roiTimer = null; }
  const p = store.activePhoto();
  if (!p || zoomLevel < 1.15 || cropMode || viewMode === "side" || beforeHeld || p.quarantined) {
    clearRoiOverlay();
    return;
  }
  if (!roiResizeObs && typeof ResizeObserver === "function" && els.stageEditImg) {
    roiResizeObs = new ResizeObserver(() => {
      placeRoiOverlay();
      const ap = store.activePhoto();
      if (!ap) return;
      if (zoomLevel >= 1.15 && didStageEditDimsChange()) {
        scheduleRoiFetch(40);
      } else {
        repositionMountedTiles(ap.state?.edits);
      }
    });
    roiResizeObs.observe(els.stageEditImg);
  }
  const useTiles = Math.abs(p.state?.edits?.rotate_deg || 0) < 1e-4;
  roiTimer = setTimeout(() => {
    roiTimer = null;
    if (useTiles) void syncTileOverlay();
    else void fetchRoiNow();
  }, delayMs);
}

/* ---- Stage View Modes, Split Wipe, Zoom & Pan ---- */

let wasZoomedForTiles = false;

function applyZoomTransform({ refresh = true } = {}) {
  if (lastAppliedZoom !== zoomLevel) {
    lastAppliedZoom = zoomLevel;
    els.stagePan.style.setProperty("--stage-zoom", String(zoomLevel));
    const isFit = Math.abs(zoomLevel - 1) < 0.02;
    const readout = isFit ? "Fit" : `${Math.round(zoomLevel * 100)}%`;
    if (els.zoomReadout) els.zoomReadout.textContent = readout;
    if (els.zoomFitBtn) {
      const label = isFit ? "Zoom: Fit to screen" : `Zoom ${readout} — click to reset to Fit`;
      els.zoomFitBtn.title = label;
      els.zoomFitBtn.setAttribute("aria-label", label);
    }
  }
  els.stagePan.style.transform = `translate(${panX}px, ${panY}px) scale(${zoomLevel})`;
  els.stage.classList.toggle("is-zoomed", zoomLevel > 1.01);
  const zoomedForTiles = zoomLevel >= 1.15 && !cropMode && viewMode !== "side" && !beforeHeld;
  if (zoomedForTiles) {
    const p = store.activePhoto();
    if (p && Math.abs(p.state?.edits?.rotate_deg || 0) < 1e-4) {
      if (!syncTileOverlayHits()) repositionMountedTiles(p.state?.edits);
      scheduleRoiFetch(60);
    } else {
      clearTileLayer();
      placeRoiOverlay();
      scheduleRoiFetch(220);
    }
  } else {
    clearRoiOverlay();
    if (wasZoomedForTiles && refresh) {
      const p = store.activePhoto();
      if (p) refreshStageSources(p, cropMode);
    }
  }
  wasZoomedForTiles = zoomedForTiles;
}

function clampPan() {
  if (zoomLevel <= 1.01) { panX = 0; panY = 0; return; }
  const metrics = getStageFitMetrics();
  const sw = metrics ? metrics.stageW : (els.stage.clientWidth || 1);
  const sh = metrics ? metrics.stageH : (els.stage.clientHeight || 1);
  const cw = metrics ? metrics.contentW : ((els.compareFrame.hidden ? els.sideFrame : els.compareFrame).offsetWidth || sw);
  const ch = metrics ? metrics.contentH : ((els.compareFrame.hidden ? els.sideFrame : els.compareFrame).offsetHeight || sh);
  const maxX = Math.max(48, (cw * zoomLevel - sw) * 0.5 + 40);
  const maxY = Math.max(48, (ch * zoomLevel - sh) * 0.5 + 40);
  panX = Math.max(-maxX, Math.min(maxX, panX));
  panY = Math.max(-maxY, Math.min(maxY, panY));
}

function setZoom(nextZoom, clientX = null, clientY = null) {
  const prev = zoomLevel;
  let clamped = Math.max(0.3, Math.min(6.0, nextZoom));
  if (Math.abs(clamped - 1.0) < 0.025) { resetZoom(); return; }
  const ratio = clamped / prev;
  if (clientX !== null && clientY !== null) {
    const r = els.stage.getBoundingClientRect();
    const ox = clientX - (r.left + r.width * 0.5);
    const oy = clientY - (r.top + r.height * 0.5);
    panX = ox - (ox - panX) * ratio;
    panY = oy - (oy - panY) * ratio;
  } else {
    panX *= ratio;
    panY *= ratio;
  }
  zoomLevel = clamped;
  clampPan();
  applyZoomTransform();
}

function animateZoomStep(fn) {
  if (zoomAnimCleanup) zoomAnimCleanup();
  els.stagePan.classList.add("is-zoom-animating");
  fn();
  let done = false;
  const cleanup = () => {
    if (done) return;
    done = true;
    clearTimeout(zoomAnimTimer);
    zoomAnimTimer = null;
    els.stagePan.removeEventListener("transitionend", onEnd);
    els.stagePan.classList.remove("is-zoom-animating");
    if (zoomAnimCleanup === cleanup) zoomAnimCleanup = null;
  };
  const onEnd = (ev) => { if (ev.target === els.stagePan && ev.propertyName === "transform") cleanup(); };
  zoomAnimCleanup = cleanup;
  els.stagePan.addEventListener("transitionend", onEnd);
  zoomAnimTimer = setTimeout(cleanup, 280);
}

function resetZoom({ refresh = true } = {}) {
  zoomLevel = 1.0;
  panX = 0;
  panY = 0;
  applyZoomTransform({ refresh });
}

function setViewMode(mode, { refresh = true } = {}) {
  viewMode = mode;
  for (const b of document.querySelectorAll("[data-view]")) {
    b.classList.toggle("active", b.dataset.view === mode);
  }
  const showSide = mode === "side" && !cropMode;
  els.compareFrame.hidden = showSide;
  els.sideFrame.hidden = !showSide;
  const isSplit = mode === "split" && !cropMode && !beforeHeld;
  els.compareFrame.classList.toggle("split-mode", isSplit);
  els.wipeDivider.hidden = !isSplit;
  const p = store.activePhoto();
  const origReady = Boolean(
    p &&
    els.stageOrigImg &&
    els.stageOrigImg.dataset.photoId === p.photo_id &&
    els.stageOrigImg.complete &&
    els.stageOrigImg.naturalWidth > 0
  );
  const showBefore = beforeHeld && !cropMode && origReady;
  els.beforeBadge.hidden = !isSplit && !showBefore;
  els.afterBadge.hidden = !isSplit;
  els.compareFrame.classList.toggle("is-before-held", showBefore);
  invalidateStageFitCache();
  if (refresh && p) refreshStageSources(p, cropMode);
  if (zoomLevel >= 1.15 && !cropMode && !showSide && !beforeHeld) scheduleRoiFetch(140);
  else if (cropMode || showSide) clearRoiOverlay();
}

function initSplitAndZoom() {
  if (typeof ResizeObserver === "function") {
    const fitRo = new ResizeObserver(() => invalidateStageFitCache());
    if (els.stage) fitRo.observe(els.stage);
    if (els.stageEditImg) fitRo.observe(els.stageEditImg);
  }
  window.addEventListener("resize", invalidateStageFitCache);

  let draggingSplit = false;
  let splitRect = null;
  els.wipeDivider?.addEventListener("pointerdown", (ev) => {
    ev.stopPropagation();
    draggingSplit = true;
    splitRect = els.compareFrame.getBoundingClientRect();
    els.wipeDivider.setPointerCapture(ev.pointerId);
  });
  els.wipeDivider?.addEventListener("pointermove", (ev) => {
    if (!draggingSplit || !splitRect) return;
    const pct = Math.max(2, Math.min(98, ((ev.clientX - splitRect.left) / splitRect.width) * 100));
    els.compareFrame.style.setProperty("--split-pos", `${pct}%`);
  });
  const endSplit = () => { draggingSplit = false; splitRect = null; };
  els.wipeDivider?.addEventListener("pointerup", endSplit);
  els.wipeDivider?.addEventListener("pointercancel", endSplit);
  els.wipeDivider?.addEventListener("lostpointercapture", endSplit);

  els.stage.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    if (!store.state.photos.length) return;
    const dy = ev.deltaMode === 1 ? ev.deltaY * 16 : ev.deltaMode === 2 ? ev.deltaY * 240 : ev.deltaY;
    const dx = ev.deltaMode === 1 ? ev.deltaX * 16 : ev.deltaMode === 2 ? ev.deltaX * 240 : ev.deltaX;
    if (ev.ctrlKey) {
      setZoom(zoomLevel * Math.exp(-Math.max(-50, Math.min(50, dy)) * 0.01), ev.clientX, ev.clientY);
      return;
    }
    if (zoomLevel > 1.01) {
      panX -= dx;
      panY -= dy;
      clampPan();
      applyZoomTransform();
    }
  }, { passive: false });

  let panning = false;
  let lx = 0;
  let ly = 0;
  let hslDragging = false;
  let hslDragStartY = 0;
  let hslDragStartVal = 0;
  let hslDragGid = null;
  let horizonDragging = false;
  let horizonStart = null;
  const sampleHslBandAtEvent = (ev) => {
    const img = els.stageEditImg;
    if (!img || !img.complete || img.naturalWidth < 1) return null;
    const r = img.getBoundingClientRect();
    const u = (ev.clientX - r.left) / Math.max(1, r.width);
    const v = (ev.clientY - r.top) / Math.max(1, r.height);
    if (u < 0 || u > 1 || v < 0 || v > 1) return null;
    const cnv = document.createElement("canvas");
    cnv.width = 1; cnv.height = 1;
    const ctx = cnv.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, Math.floor(u * img.naturalWidth), Math.floor(v * img.naturalHeight), 1, 1, 0, 0, 1, 1);
    const [rr, gg, bb] = ctx.getImageData(0, 0, 1, 1).data;
    return nearestHslBand(rgbToHueDeg(rr, gg, bb));
  };
  els.stage.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || ev.target.closest("#wipeDivider") || ev.target.closest("button")) return;
    if (cropMode && horizonToolActive && els.cropOverlay) {
      const or = els.cropOverlay.getBoundingClientRect();
      horizonDragging = true;
      horizonStart = { x: ev.clientX - or.left, y: ev.clientY - or.top };
      if (els.horizonLineSvg) {
        els.horizonLineSvg.hidden = false;
        els.horizonLineSvg.setAttribute("viewBox", `0 0 ${or.width} ${or.height}`);
        els.horizonLine?.setAttribute("x1", String(horizonStart.x));
        els.horizonLine?.setAttribute("y1", String(horizonStart.y));
        els.horizonLine?.setAttribute("x2", String(horizonStart.x));
        els.horizonLine?.setAttribute("y2", String(horizonStart.y));
        els.horizonPtA?.setAttribute("cx", String(horizonStart.x));
        els.horizonPtA?.setAttribute("cy", String(horizonStart.y));
        els.horizonPtB?.setAttribute("cx", String(horizonStart.x));
        els.horizonPtB?.setAttribute("cy", String(horizonStart.y));
      }
      els.stage.setPointerCapture(ev.pointerId);
      return;
    }
    if (!cropMode && hslPickActive && store.activePhoto() && viewMode !== "side") {
      const band = sampleHslBandAtEvent(ev);
      if (band) {
        activeHslBand = band;
        for (const b of els.hslBandBar?.querySelectorAll(".hsl-pill") || []) {
          b.classList.toggle("active", b.dataset.band === band);
        }
        syncHslControls();
        const p = store.activePhoto();
        hslDragging = true;
        hslDragStartY = ev.clientY;
        hslDragStartVal = Number(p.state.edits.hsl?.[band]?.sat || 0);
        hslDragGid = nextGestureId(`hsl_pick_${band}`);
        els.stage.setPointerCapture(ev.pointerId);
        showToast(`Adjusting ${HSL_META[band]?.label || band} Saturation (drag up/down)`, 1600);
        return;
      }
    }
    if (cropMode && ev.target.closest("#cropBox")) return;
    if (zoomLevel <= 1.01) return;
    panning = true;
    lx = ev.clientX;
    ly = ev.clientY;
    els.stage.classList.add("is-panning");
    els.stage.setPointerCapture(ev.pointerId);
  });
  els.stage.addEventListener("pointermove", (ev) => {
    if (horizonDragging && horizonStart && els.cropOverlay) {
      const or = els.cropOverlay.getBoundingClientRect();
      const x2 = ev.clientX - or.left;
      const y2 = ev.clientY - or.top;
      els.horizonLine?.setAttribute("x2", String(x2));
      els.horizonLine?.setAttribute("y2", String(y2));
      els.horizonPtB?.setAttribute("cx", String(x2));
      els.horizonPtB?.setAttribute("cy", String(y2));
      return;
    }
    if (hslDragging) {
      const p = store.activePhoto();
      if (!p) return;
      const next = Math.max(-100, Math.min(100, Math.round(hslDragStartVal + (hslDragStartY - ev.clientY) * 0.6)));
      p.state.edits.hsl[activeHslBand].sat = next;
      syncHslControls();
      store.queueEdit(p.photo_id, { delayMs: 65, gestureId: hslDragGid, commitGesture: false });
      return;
    }
    if (!panning) return;
    panX += ev.clientX - lx;
    panY += ev.clientY - ly;
    lx = ev.clientX;
    ly = ev.clientY;
    clampPan();
    applyZoomTransform();
  });
  const endPan = (ev) => {
    if (horizonDragging && horizonStart && els.cropOverlay) {
      const or = els.cropOverlay.getBoundingClientRect();
      const dx = (ev?.clientX ?? 0) - or.left - horizonStart.x;
      const dy = (ev?.clientY ?? 0) - or.top - horizonStart.y;
      horizonDragging = false;
      horizonStart = null;
      if (els.horizonLineSvg) els.horizonLineSvg.hidden = true;
      horizonToolActive = false;
      els.horizonToolBtn?.setAttribute("aria-pressed", "false");
      if (Math.hypot(dx, dy) > 12) {
        let ang = Math.atan2(dy, dx) * (180 / Math.PI);
        if (ang > 45) ang -= 90;
        if (ang < -45) ang += 90;
        setTempStraightenAngle(tempRotateDeg - ang);
      }
      return;
    }
    if (hslDragging) {
      const p = store.activePhoto();
      hslDragging = false;
      if (p) store.queueEdit(p.photo_id, { delayMs: 10, gestureId: hslDragGid, commitGesture: true });
      hslDragGid = null;
      return;
    }
    panning = false;
    els.stage.classList.remove("is-panning");
  };
  els.stage.addEventListener("pointerup", endPan);
  els.stage.addEventListener("pointercancel", endPan);
  els.stage.addEventListener("lostpointercapture", endPan);

  if (els.zoomFitBtn) {
    els.zoomFitBtn.title = "Zoom: Fit to screen";
    els.zoomFitBtn.setAttribute("aria-label", "Zoom: Fit to screen");
    els.zoomFitBtn.addEventListener("click", () => animateZoomStep(resetZoom));
  }
  els.zoom100Btn?.addEventListener("click", () => {
    animateZoomStep(() => {
      const p = store.activePhoto();
      const img = els.stageEditImg;
      let target = 2.0;
      if (img && img.complete && img.naturalWidth > 0) {
        const dispW = img.getBoundingClientRect().width / Math.max(zoomLevel, 0.1);
        let natW = img.naturalWidth;
        const rawW = Number(p?.telemetry?.width || p?.native_dims?.[0] || 0);
        const rawH = Number(p?.telemetry?.height || p?.native_dims?.[1] || 0);
        if (rawW > 0 && rawH > 0) {
          const ed = p?.state?.edits || {};
          const oddRot = (((ed.rotate_90 || 0) / 90) % 2 + 2) % 2 === 1;
          let effW = oddRot ? rawH : rawW;
          let effH = oddRot ? rawW : rawH;
          const rad = Math.abs(((ed.rotate_deg || 0) * Math.PI) / 180);
          if (rad > 1e-4) effW = effW * Math.cos(rad) + effH * Math.sin(rad);
          const cropW = Number.isFinite(ed.crop_w) ? Math.max(0.05, Math.min(1, ed.crop_w)) : 1;
          natW = effW * cropW;
        }
        target = Math.max(1.25, Math.min(6.0, natW / Math.max(100, dispW)));
      }
      panX = 0; panY = 0;
      setZoom(target);
    });
  });
  els.zoomInBtn?.addEventListener("click", () => animateZoomStep(() => setZoom(zoomLevel * 1.25)));
  els.zoomOutBtn?.addEventListener("click", () => animateZoomStep(() => setZoom(zoomLevel / 1.25)));
  for (const b of document.querySelectorAll("[data-view]")) {
    b.addEventListener("click", () => setViewMode(b.dataset.view));
  }
  const setBefore = (held) => {
    const next = Boolean(held);
    if (beforeHeld === next) return;
    beforeHeld = next;
    els.beforeHoldBtn?.classList.toggle("btn-primary", next);
    setViewMode(viewMode);
  };
  const prewarmBefore = () => {
    const p = store.activePhoto();
    if (!p || !els.stageOrigImg) return;
    const wantUncropped = Boolean(cropMode);
    const origUrl = api.resolvePhotoUrl(p, "original", {
      match: !wantUncropped,
      uncropped: wantUncropped,
      prefetch: false,
    });
    if (origUrl) preloadAndSwap(els.stageOrigImg, origUrl, { photoId: p.photo_id });
  };
  els.beforeHoldBtn?.addEventListener("pointerenter", prewarmBefore);
  els.beforeHoldBtn?.addEventListener("focus", prewarmBefore);
  els.beforeHoldBtn?.addEventListener("pointerdown", (ev) => {
    if (ev.pointerType === "mouse" && ev.button !== 0) return;
    try { els.beforeHoldBtn.setPointerCapture(ev.pointerId); } catch {}
    setBefore(true);
  });
  els.beforeHoldBtn?.addEventListener("pointerup", () => setBefore(false));
  els.beforeHoldBtn?.addEventListener("pointercancel", () => setBefore(false));
  els.beforeHoldBtn?.addEventListener("lostpointercapture", () => setBefore(false));
}

/* ---- Interactive Crop Overlay ---- */

const STRAIGHTEN_PX_PER_DEG = 5;

function syncCropAspectButtons(aspectStr) {
  const active = aspectStr || "free";
  for (const b of document.querySelectorAll("#cropAspectRow [data-aspect]")) {
    const match = b.dataset.aspect === active;
    b.classList.toggle("btn-primary", match);
    b.setAttribute("aria-pressed", match ? "true" : "false");
  }
}

function buildStraightenScale() {
  if (!els.straightenScale || els.straightenScale.childElementCount > 0) return;
  const frag = document.createDocumentFragment();
  for (let d = -45; d <= 45; d += 1) {
    const tick = document.createElement("span");
    const isZero = d === 0;
    const isMajor = d % 5 === 0;
    tick.className = `straighten-tick${isZero ? " is-zero" : (isMajor ? " is-major" : "")}`;
    tick.style.left = `${d * STRAIGHTEN_PX_PER_DEG}px`;
    frag.appendChild(tick);
    if (d % 15 === 0) {
      const lbl = document.createElement("span");
      lbl.className = "straighten-tick-lbl";
      lbl.style.left = `${d * STRAIGHTEN_PX_PER_DEG}px`;
      lbl.textContent = d > 0 ? `+${d}` : `${d}`;
      frag.appendChild(lbl);
    }
  }
  els.straightenScale.appendChild(frag);
}

function applyLiveStraightenTransform({ activeDrag = false } = {}) {
  const deltaDeg = cropMode ? (tempRotateDeg - committedRotateDeg) : 0;
  const delta90 = cropMode ? (((tempRotate90 - committedRotate90) % 360) + 360) % 360 : 0;
  const flipDelta = cropMode && tempFlipH !== committedFlipH;
  const parts = [];
  if (Math.abs(deltaDeg) > 1e-3) parts.push(`rotate(${deltaDeg.toFixed(2)}deg)`);
  if (delta90) parts.push(`rotate(${delta90}deg)`);
  if (flipDelta) parts.push("scaleX(-1)");
  const t = parts.join(" ");
  for (const imgEl of [els.stageEditImg, els.stageOrigImg]) {
    if (!imgEl) continue;
    imgEl.style.transform = t;
    imgEl.style.transformOrigin = t ? "center center" : "";
  }
  els.compareFrame?.classList.toggle("is-crop-mode", Boolean(cropMode));
  els.cropOverlay?.classList.toggle("is-straightening", Boolean(cropMode && (activeDrag || Math.abs(deltaDeg) > 0.05)));
}

function syncStraightenUI({ activeDrag = false } = {}) {
  const deg = Number.isFinite(tempRotateDeg) ? Math.max(-45, Math.min(45, tempRotateDeg)) : 0;
  if (els.straightenScale) {
    els.straightenScale.style.transform = `translateX(${-deg * STRAIGHTEN_PX_PER_DEG}px)`;
  }
  if (els.straightenVal) {
    els.straightenVal.textContent = `${deg >= 0 ? "+" : ""}${deg.toFixed(1)}°`;
  }
  if (els.straightenRuler) {
    els.straightenRuler.setAttribute("aria-valuenow", deg.toFixed(1));
  }
  if (els.straightenResetBtn) {
    els.straightenResetBtn.disabled = Math.abs(deg) < 0.05;
  }
  applyLiveStraightenTransform({ activeDrag });
}

function setTempStraightenAngle(deg, { activeDrag = false } = {}) {
  tempRotateDeg = Math.round(Math.max(-45, Math.min(45, deg)) * 10) / 10;
  syncStraightenUI({ activeDrag });
}

function getCropImgRatio() {
  const p = store.activePhoto();
  const img = els.stageEditImg;
  if (img && img.complete && img.naturalWidth > 0 && img.dataset.sourceUrl?.includes("uncropped=1")) {
    return img.naturalWidth / Math.max(1, img.naturalHeight);
  }
  if (p?.telemetry?.width > 0 && p?.telemetry?.height > 0) {
    const oddRot = (((p.state?.edits?.rotate_90 || 0) / 90) % 2 + 2) % 2 === 1;
    const w = oddRot ? p.telemetry.height : p.telemetry.width;
    const h = oddRot ? p.telemetry.width : p.telemetry.height;
    return w / Math.max(1, h);
  }
  return img && img.naturalWidth > 0 ? img.naturalWidth / Math.max(1, img.naturalHeight) : 1.5;
}

function renderCropBox() {
  if (!tempCrop || !els.cropBox) return;
  els.cropBox.style.left = `${tempCrop.x * 100}%`;
  els.cropBox.style.top = `${tempCrop.y * 100}%`;
  els.cropBox.style.width = `${tempCrop.w * 100}%`;
  els.cropBox.style.height = `${tempCrop.h * 100}%`;
  const pct = `${Math.round(tempCrop.w * 100)}% × ${Math.round(tempCrop.h * 100)}%`;
  const label = !tempAspect || tempAspect === "free" ? "Free" : (tempAspect === "original" ? "Orig" : tempAspect);
  els.cropDimsHint.textContent = `${pct} · ${label}`;
}

function getAspectNumeric(aspectStr, imgW, imgH) {
  if (!aspectStr || aspectStr === "free") return null;
  if (aspectStr === "original") return imgW / Math.max(1, imgH);
  const [a, b] = aspectStr.split(":").map(Number);
  return a && b ? a / b : null;
}

function fitCropToAspect(aspectStr) {
  const p = store.activePhoto();
  if (!p) return;
  tempAspect = aspectStr || "free";
  syncCropAspectButtons(tempAspect);
  const imgRatio = getCropImgRatio();
  const ratio = getAspectNumeric(tempAspect, imgRatio, 1);
  if (!ratio) { if (cropMode) renderCropBox(); return; }
  const target = tempCrop || { x: p.state.edits.crop_x, y: p.state.edits.crop_y, w: p.state.edits.crop_w, h: p.state.edits.crop_h };
  const k = ratio / imgRatio;
  let nw = target.w;
  let nh = nw / k;
  if (nh > 1) { nh = 1; nw = nh * k; }
  if (nw > 1) { nw = 1; nh = nw / k; }
  tempCrop = {
    x: Math.min(1 - nw, Math.max(0, target.x + target.w / 2 - nw / 2)),
    y: Math.min(1 - nh, Math.max(0, target.y + target.h / 2 - nh / 2)),
    w: nw,
    h: nh,
  };
  if (cropMode) renderCropBox();
}

function enterCropMode() {
  const p = store.activePhoto();
  if (!p) return;
  abortActivePhotoTileWarm();
  clearRoiOverlay();
  cropMode = true;
  resetZoom({ refresh: false });
  els.cropToolBtn?.setAttribute("aria-pressed", "true");
  tempCrop = { x: p.state.edits.crop_x, y: p.state.edits.crop_y, w: p.state.edits.crop_w, h: p.state.edits.crop_h };
  tempAspect = p.state.edits.crop_aspect || "free";
  committedRotateDeg = Number(p.state.edits.rotate_deg || 0);
  tempRotateDeg = committedRotateDeg;
  committedRotate90 = Number(p.state.edits.rotate_90 || 0);
  tempRotate90 = committedRotate90;
  committedFlipH = Boolean(p.state.edits.flip_h);
  tempFlipH = committedFlipH;
  horizonToolActive = false;
  els.horizonToolBtn?.setAttribute("aria-pressed", "false");
  if (els.horizonLineSvg) els.horizonLineSvg.hidden = true;
  buildStraightenScale();
  syncCropAspectButtons(tempAspect);
  setViewMode(viewMode, { refresh: false });
  els.cropOverlay.hidden = false;
  if (els.cropFloatingBar) els.cropFloatingBar.hidden = false;
  applyBorderPreview(p?.state?.edits, p);
  refreshStageSources(p, true);
  renderCropBox();
  syncStraightenUI();
}

function invalidatePhotoGeometryUrls(p) {
  if (!p) return;
  if (p.urls) {
    delete p.urls.edited;
    delete p.urls.edited_uncropped;
    delete p.urls.original;
    delete p.urls.original_uncropped;
    delete p.urls.switching;
  }
  // Keep mediaCache.tiles intact so uncropped world-space tiles survive re-crop at 0 ms.
  const liveUrls = new Set(
    [els.stageEditImg, els.stageOrigImg, els.sideEditImg, els.sideOrigImg]
      .map((el) => el?.getAttribute("src"))
      .filter((s) => s && s.startsWith("blob:"))
  );
  mediaCache.thumbs.invalidatePhoto(p.photo_id, liveUrls);
  mediaCache.switching.invalidatePhoto(p.photo_id, liveUrls);
}

function exitCropMode(applyChanges) {
  if (!cropMode) return;
  const p = store.activePhoto();
  let queued = false;
  if (applyChanges && p && tempCrop) {
    const ed = p.state.edits;
    const nextAspect = tempAspect || "free";
    const changed =
      Math.abs(tempCrop.x - (ed.crop_x ?? 0)) > 1e-5 ||
      Math.abs(tempCrop.y - (ed.crop_y ?? 0)) > 1e-5 ||
      Math.abs(tempCrop.w - (ed.crop_w ?? 1)) > 1e-5 ||
      Math.abs(tempCrop.h - (ed.crop_h ?? 1)) > 1e-5 ||
      Math.abs(tempRotateDeg - (ed.rotate_deg ?? 0)) > 1e-4 ||
      tempRotate90 !== (ed.rotate_90 ?? 0) ||
      tempFlipH !== Boolean(ed.flip_h) ||
      nextAspect !== (ed.crop_aspect || "free");
    if (changed) {
      ed.crop_x = tempCrop.x;
      ed.crop_y = tempCrop.y;
      ed.crop_w = tempCrop.w;
      ed.crop_h = tempCrop.h;
      ed.crop_aspect = nextAspect;
      ed.rotate_deg = tempRotateDeg;
      ed.rotate_90 = tempRotate90;
      ed.flip_h = tempFlipH;
      invalidatePhotoGeometryUrls(p);
      if (!p.quarantined) store.setFgBusy("photo-load", "Applying crop…");
      store.queueEdit(p.photo_id, { delayMs: 0, gestureId: nextGestureId("crop"), commitGesture: true });
      queued = true;
    }
  }
  cropMode = false;
  tempCrop = null;
  tempAspect = null;
  tempRotateDeg = 0;
  committedRotateDeg = 0;
  tempRotate90 = 0;
  committedRotate90 = 0;
  tempFlipH = false;
  committedFlipH = false;
  horizonToolActive = false;
  els.horizonToolBtn?.setAttribute("aria-pressed", "false");
  if (els.horizonLineSvg) els.horizonLineSvg.hidden = true;
  applyLiveStraightenTransform({ activeDrag: false });
  els.cropToolBtn?.setAttribute("aria-pressed", "false");
  els.cropOverlay.hidden = true;
  if (els.cropFloatingBar) els.cropFloatingBar.hidden = true;
  syncCropAspectButtons(p?.state?.edits?.crop_aspect || "free");
  applyBorderPreview(p?.state?.edits, p);
  // When a new crop edit was just queued, wait for POST /state -> SSE render_done
  // instead of immediately requesting pre-commit /media/edited from the old revision.
  setViewMode(viewMode, { refresh: !queued });
}

function initCropOverlay() {
  let mode = null;
  let startRect = null;
  let startCrop = null;
  let sx = 0;
  let sy = 0;

  if (els.cropFloatingBar && !("focusGroup" in HTMLElement.prototype)) {
    const items = [...els.cropFloatingBar.querySelectorAll("button")];
    items.forEach((b, i) => (b.tabIndex = i ? -1 : 0));
    els.cropFloatingBar.addEventListener("focusin", ({ target }) => {
      if (items.includes(target)) items.forEach((b) => (b.tabIndex = b === target ? 0 : -1));
    });
    els.cropFloatingBar.addEventListener("keydown", (ev) => {
      if (ev.target?.closest?.("#straightenRuler")) return;
      const idx = items.indexOf(document.activeElement);
      if (idx < 0) return;
      const rtl = getComputedStyle(els.cropFloatingBar).direction === "rtl";
      let next = -1;
      if (ev.key === "ArrowRight") next = (idx + (rtl ? -1 : 1) + items.length) % items.length;
      else if (ev.key === "ArrowLeft") next = (idx + (rtl ? 1 : -1) + items.length) % items.length;
      else if (ev.key === "Home") next = 0;
      else if (ev.key === "End") next = items.length - 1;
      if (next >= 0) {
        ev.preventDefault();
        items[next].focus();
      }
    });
  }
  els.cropBox?.addEventListener("pointerdown", (ev) => {
    if (!cropMode || !tempCrop) return;
    ev.stopPropagation();
    const hEl = ev.target.closest(".crop-handle");
    mode = hEl ? hEl.dataset.handle : "move";
    startRect = els.cropOverlay.getBoundingClientRect();
    startCrop = { ...tempCrop };
    sx = ev.clientX;
    sy = ev.clientY;
    els.cropBox.setPointerCapture(ev.pointerId);
  });
  els.cropBox?.addEventListener("pointermove", (ev) => {
    if (!mode || !startRect || !startCrop) return;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const dx = (ev.clientX - sx) / Math.max(1, startRect.width);
    const dy = (ev.clientY - sy) / Math.max(1, startRect.height);
    let { x, y, w, h } = startCrop;
    if (mode === "move") {
      x = clamp(x + dx, 0, 1 - w);
      y = clamp(y + dy, 0, 1 - h);
    } else {
      const minS = 0.06;
      const right0 = startCrop.x + startCrop.w;
      const bottom0 = startCrop.y + startCrop.h;
      const hasW = mode.includes("w");
      const hasE = mode.includes("e");
      const hasN = mode.includes("n");
      const hasS = mode.includes("s");
      if (hasW) { const nx = clamp(startCrop.x + dx, 0, right0 - minS); w = right0 - nx; x = nx; }
      else if (hasE) { w = clamp(startCrop.w + dx, minS, 1 - startCrop.x); }
      if (hasN) { const ny = clamp(startCrop.y + dy, 0, bottom0 - minS); h = bottom0 - ny; y = ny; }
      else if (hasS) { h = clamp(startCrop.h + dy, minS, 1 - startCrop.y); }

      const imgRatio = getCropImgRatio();
      const ratio = getAspectNumeric(tempAspect || "free", imgRatio, 1);
      if (ratio) {
        const k = ratio / imgRatio;
        if ((hasN || hasS) && !hasW && !hasE) {
          const maxH = Math.min(hasN ? bottom0 : 1 - startCrop.y, 1 / k);
          h = clamp(h, Math.min(maxH, Math.max(minS, minS / k)), maxH);
          w = h * k;
          x = clamp(startCrop.x + startCrop.w / 2 - w / 2, 0, 1 - w);
          y = hasN ? bottom0 - h : startCrop.y;
        } else if ((hasW || hasE) && !hasN && !hasS) {
          const maxW = Math.min(hasW ? right0 : 1 - startCrop.x, k);
          w = clamp(w, Math.min(maxW, Math.max(minS, minS * k)), maxW);
          h = w / k;
          y = clamp(startCrop.y + startCrop.h / 2 - h / 2, 0, 1 - h);
          x = hasW ? right0 - w : startCrop.x;
        } else {
          const maxW = Math.min(hasW ? right0 : 1 - startCrop.x, (hasN ? bottom0 : 1 - startCrop.y) * k);
          w = clamp(Math.abs(dx) >= Math.abs(dy) ? w : h * k, Math.min(maxW, Math.max(minS, minS * k)), maxW);
          h = w / k;
          x = hasW ? right0 - w : startCrop.x;
          y = hasN ? bottom0 - h : startCrop.y;
        }
      }
    }
    tempCrop = { x, y, w, h };
    renderCropBox();
  });
  const end = () => { mode = null; startRect = null; startCrop = null; };
  els.cropBox?.addEventListener("pointerup", end);
  els.cropBox?.addEventListener("pointercancel", end);
  els.cropBox?.addEventListener("lostpointercapture", end);
  els.cropToolBtn?.addEventListener("click", () => (cropMode ? exitCropMode(true) : enterCropMode()));
  els.cropResetBtn?.addEventListener("click", () => {
    if (!cropMode) return;
    tempCrop = { x: 0, y: 0, w: 1, h: 1 };
    tempAspect = "free";
    setTempStraightenAngle(0);
    syncCropAspectButtons("free");
    renderCropBox();
  });
  els.cropApplyBtn?.addEventListener("click", () => exitCropMode(true));
  els.cropCancelBtn?.addEventListener("click", () => exitCropMode(false));
  for (const b of document.querySelectorAll("#cropAspectRow [data-aspect]")) {
    b.addEventListener("click", () => {
      if (!store.activePhoto()) return;
      if (!cropMode) enterCropMode();
      fitCropToAspect(b.dataset.aspect || "free");
    });
  }

  // Draggable Lightroom-style Straighten ruler (rotates image behind static crop frame)
  buildStraightenScale();
  let rulerDragging = false;
  let rulerStartX = 0;
  let rulerStartDeg = 0;
  els.straightenRuler?.addEventListener("pointerdown", (ev) => {
    if (!cropMode || ev.button !== 0) return;
    ev.stopPropagation();
    rulerDragging = true;
    rulerStartX = ev.clientX;
    rulerStartDeg = tempRotateDeg;
    els.straightenRuler.classList.add("is-dragging");
    els.straightenRuler.setPointerCapture(ev.pointerId);
    syncStraightenUI({ activeDrag: true });
  });
  els.straightenRuler?.addEventListener("pointermove", (ev) => {
    if (!rulerDragging) return;
    const dx = ev.clientX - rulerStartX;
    const scale = ev.shiftKey ? (STRAIGHTEN_PX_PER_DEG * 3) : STRAIGHTEN_PX_PER_DEG;
    setTempStraightenAngle(rulerStartDeg - dx / scale, { activeDrag: true });
  });
  const endRuler = () => {
    if (!rulerDragging) return;
    rulerDragging = false;
    els.straightenRuler?.classList.remove("is-dragging");
    syncStraightenUI({ activeDrag: false });
  };
  els.straightenRuler?.addEventListener("pointerup", endRuler);
  els.straightenRuler?.addEventListener("pointercancel", endRuler);
  els.straightenRuler?.addEventListener("lostpointercapture", endRuler);
  els.straightenRuler?.addEventListener("dblclick", () => { if (cropMode) setTempStraightenAngle(0); });
  els.straightenRuler?.addEventListener("keydown", (ev) => {
    if (!cropMode) return;
    const step = ev.shiftKey ? 1 : 0.2;
    if (ev.key === "ArrowLeft") { ev.preventDefault(); ev.stopPropagation(); setTempStraightenAngle(tempRotateDeg - step); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); ev.stopPropagation(); setTempStraightenAngle(tempRotateDeg + step); }
    else if (ev.key === "Home") { ev.preventDefault(); ev.stopPropagation(); setTempStraightenAngle(-45); }
    else if (ev.key === "End") { ev.preventDefault(); ev.stopPropagation(); setTempStraightenAngle(45); }
    else if (ev.key === "0") { ev.preventDefault(); ev.stopPropagation(); setTempStraightenAngle(0); }
  });
  els.straightenVal?.addEventListener("dblclick", () => { if (cropMode) setTempStraightenAngle(0); });
  els.straightenResetBtn?.addEventListener("click", () => { if (cropMode) setTempStraightenAngle(0); });
}

/* ---- Stage Rendering (Zero-Flash Tier-2 Cache + Immutable URLs) ---- */

function cancelPendingSwap(imgEl) {
  if (!imgEl) return;
  if (imgEl._swapAbort) {
    try { imgEl._swapAbort.abort(); } catch {}
    imgEl._swapAbort = null;
  }
  imgEl._swapPendingUrl = null;
  const prev = Array.isArray(imgEl._swapWaiters) && imgEl._swapWaiters.length > 0 ? imgEl._swapWaiters : null;
  imgEl._swapWaiters = [];
  imgEl._swapGen = (imgEl._swapGen || 0) + 1;
  if (prev) {
    for (const w of prev) {
      if (w.onSettled) w.onSettled(false, "superseded");
    }
  }
}

function setImgImmediate(imgEl, src, photoId = null) {
  if (!imgEl || !src) return;
  cancelPendingSwap(imgEl);
  if (imgEl._swapObjUrl && imgEl._swapObjUrl !== src) {
    try { URL.revokeObjectURL(imgEl._swapObjUrl); } catch {}
    imgEl._swapObjUrl = null;
  }
  imgEl.dataset.sourceUrl = src;
  if (photoId) imgEl.dataset.photoId = photoId;
  imgEl.src = src;
}

function clearImg(imgEl) {
  if (!imgEl) return;
  cancelPendingSwap(imgEl);
  if (imgEl._swapObjUrl) {
    try { URL.revokeObjectURL(imgEl._swapObjUrl); } catch {}
    imgEl._swapObjUrl = null;
  }
  delete imgEl.dataset.sourceUrl;
  delete imgEl.dataset.photoId;
  imgEl.removeAttribute("src");
  if (imgEl === els.stageEditImg) invalidateStageFitCache();
}

function preloadAndSwap(imgEl, url, { photoId, onDone, onSettled } = {}) {
  const notify = (waiter, didSwap, reason) => {
    if (didSwap && waiter.onDone) waiter.onDone();
    if (waiter.onSettled) waiter.onSettled(didSwap, reason);
  };
  const selfWaiter = { onDone, onSettled };
  if (!imgEl || !url) {
    notify(selfWaiter, false, "error");
    return;
  }
  const curAttr = imgEl.getAttribute("src");
  if (curAttr && (imgEl.dataset.sourceUrl === url || curAttr === url)) {
    if (photoId) imgEl.dataset.photoId = photoId;
    if (imgEl.complete && imgEl.naturalWidth > 0) {
      notify(selfWaiter, true, "swapped");
      return;
    }
  }
  // Coalesce concurrent requests for the exact same in-flight URL instead of aborting.
  if (imgEl._swapPendingUrl === url && Array.isArray(imgEl._swapWaiters)) {
    imgEl._swapWaiters.push(selfWaiter);
    return;
  }
  cancelPendingSwap(imgEl);
  const elemGen = imgEl._swapGen;
  imgEl._swapPendingUrl = url;
  imgEl._swapWaiters = [selfWaiter];
  let settled = false;
  const finish = (didSwap, reason = didSwap ? "swapped" : "error") => {
    if (settled) return;
    settled = true;
    const isCurrent = elemGen === imgEl._swapGen;
    const waiters = isCurrent && Array.isArray(imgEl._swapWaiters) ? imgEl._swapWaiters : [selfWaiter];
    if (isCurrent) {
      imgEl._swapPendingUrl = null;
      imgEl._swapWaiters = [];
    }
    for (const w of waiters) notify(w, didSwap, reason);
  };
  const commitAndWaitPaint = (srcToAssign, objUrlToKeep = null, prevObj = null) => {
    imgEl.decoding = "sync";
    if (objUrlToKeep) imgEl._swapObjUrl = objUrlToKeep;
    imgEl.dataset.sourceUrl = url;
    if (photoId) imgEl.dataset.photoId = photoId;
    imgEl.src = srcToAssign;
    if (imgEl === els.stageEditImg) invalidateStageFitCache();
    void waitForImgPaint(imgEl, { isStillCurrent: () => elemGen === imgEl._swapGen }).then((ok) => {
      if (!ok || elemGen !== imgEl._swapGen) {
        if (prevObj && prevObj !== objUrlToKeep && prevObj !== imgEl._swapObjUrl) {
          try { URL.revokeObjectURL(prevObj); } catch {}
        }
        finish(false, "superseded");
        return;
      }
      if (prevObj && prevObj !== objUrlToKeep) {
        try { URL.revokeObjectURL(prevObj); } catch {}
      }
      finish(true, "swapped");
    });
  };
  if (url.includes("/api/photos/")) {
    const ctrl = new AbortController();
    imgEl._swapAbort = ctrl;
    void fetch(url, { cache: "default", signal: ctrl.signal })
      .then(async (resp) => {
        if (elemGen !== imgEl._swapGen || photoId !== store.state.activePhotoId) {
          finish(false, "superseded");
          return;
        }
        if (resp.status === 202) {
          finish(false, "pending");
          return;
        }
        if (!resp.ok) {
          finish(false, "error");
          return;
        }
        const ct = resp.headers.get("content-type") || "";
        if (!ct.startsWith("image/")) {
          finish(false, "pending");
          return;
        }
        const blob = await resp.blob();
        if (!blob || blob.size === 0) {
          finish(false, "error");
          return;
        }
        if (elemGen !== imgEl._swapGen || photoId !== store.state.activePhotoId) {
          finish(false, "superseded");
          return;
        }
        const objUrl = URL.createObjectURL(blob);
        const probe = new Image();
        probe.src = objUrl;
        try {
          await probe.decode();
        } catch {
          URL.revokeObjectURL(objUrl);
          finish(false, "error");
          return;
        }
        if (elemGen !== imgEl._swapGen || photoId !== store.state.activePhotoId) {
          URL.revokeObjectURL(objUrl);
          finish(false, "superseded");
          return;
        }
        const prevObj = imgEl._swapObjUrl;
        imgEl._swapObjUrl = null;
        commitAndWaitPaint(objUrl, objUrl, prevObj);
      })
      .catch((err) => {
        finish(false, err?.name === "AbortError" ? "superseded" : "error");
      })
      .finally(() => {
        if (imgEl._swapAbort === ctrl) imgEl._swapAbort = null;
      });
    return;
  }
  const probe = new Image();
  probe.src = url;
  probe.decode().then(
    () => {
      if (elemGen !== imgEl._swapGen || photoId !== store.state.activePhotoId) {
        finish(false, "superseded");
        return;
      }
      const prevObj = imgEl._swapObjUrl;
      imgEl._swapObjUrl = null;
      commitAndWaitPaint(url, null, prevObj);
    },
    () => {
      finish(false, "error");
    }
  );
}

function refreshStageSources(photo, forceUncropped = false, { onEditReady, onEditSettled } = {}) {
  if (!photo) {
    if (onEditSettled) onEditSettled(false, "error", false);
    return;
  }
  const wantUncropped = Boolean(forceUncropped || cropMode);
  const editUrl = api.resolvePhotoUrl(photo, "edited", { uncropped: wantUncropped });
  const isFinalPreview = isFinalMediaUrl(editUrl);
  const needOrig = viewMode === "split" || viewMode === "side" || beforeHeld;
  const origUrl = api.resolvePhotoUrl(photo, "original", {
    match: !wantUncropped,
    uncropped: wantUncropped,
    prefetch: !needOrig,
  });

  if (els.stageOrigImg?.dataset.photoId && els.stageOrigImg.dataset.photoId !== photo.photo_id) {
    clearImg(els.stageOrigImg);
  }
  if (els.sideOrigImg?.dataset.photoId && els.sideOrigImg.dataset.photoId !== photo.photo_id) {
    clearImg(els.sideOrigImg);
  }

  preloadAndSwap(els.stageEditImg, editUrl, {
    photoId: photo.photo_id,
    onDone: () => {
      els.stage.classList.remove("is-photo-switching");
      if (isFinalPreview && photo.photo_id === store.state.activePhotoId && !store.state.activeRenderJobId) {
        store.clearFgBusy("photo-load");
        store.endActionWork("photo-load");
      }
      if (onEditReady) onEditReady(isFinalPreview);
      computeAndDrawHistogram(els.stageEditImg);
      if (zoomLevel >= 1.15 && !cropMode && viewMode !== "side" && !beforeHeld) {
        placeRoiOverlay();
        if (didStageEditDimsChange()) scheduleRoiFetch(40);
        else repositionMountedTiles(photo.state?.edits);
      }
    },
    onSettled: onEditSettled ? (didSwap, reason) => onEditSettled(didSwap, reason, isFinalPreview) : undefined,
  });
  if (needOrig || origUrl.includes("/api/media/")) {
    preloadAndSwap(els.stageOrigImg, origUrl, {
      photoId: photo.photo_id,
      onDone: () => {
        if (beforeHeld && !cropMode && store.activePhoto()?.photo_id === photo.photo_id) {
          els.compareFrame.classList.add("is-before-held");
          els.beforeBadge.hidden = false;
        }
      },
    });
  }

  if (viewMode === "side") {
    preloadAndSwap(els.sideEditImg, editUrl, { photoId: photo.photo_id });
    preloadAndSwap(els.sideOrigImg, origUrl, { photoId: photo.photo_id });
  }
}

// IMMUTABLE / LOCKED (user mandate 2026-12-28): DO NOT modify the prefetch window
// (switching: [-1, 1, -2, 2], edited: [-1, 1, 2, -2, 3]), remove editedPrefetchInFlight
// deduplication, or drop X-Cache-Key persistence / .blob() warming without explicit user approval.
const editedPrefetchInFlight = new Set();

function prefetchNeighborSwitchingPreviews(photoId) {
  const idx = store.state.photos.findIndex((p) => p.photo_id === photoId);
  if (idx < 0) return;
  const items = [];
  for (const offset of [-1, 1, -2, 2]) {
    const nb = store.state.photos[idx + offset];
    if (!nb || nb.quarantined) continue;
    const url = api.resolvePhotoUrl(nb, "switching", { prefetch: true });
    if (url) items.push({ key: url, url, photoId: nb.photo_id });
  }
  mediaCache.prefetch("switching", items);
  // Warm full edited previews for neighbors (±2 + forward +3) and record 200 X-Cache-Key hits.
  for (const offset of [-1, 1, 2, -2, 3]) {
    const nb = store.state.photos[idx + offset];
    if (!nb || nb.quarantined || nb.urls?.edited?.includes("/api/media/")) continue;
    const editedUrl = api.resolvePhotoUrl(nb, "edited", { prefetch: true });
    if (!editedUrl || editedUrl.includes("/api/media/") || editedPrefetchInFlight.has(editedUrl)) continue;
    const reqRev = nb.photo_rev;
    editedPrefetchInFlight.add(editedUrl);
    fetch(editedUrl, { priority: "low" })
      .then(async (resp) => {
        if (resp.status !== 200) return;
        const ck = resp.headers.get("X-Cache-Key");
        await resp.blob();
        if (ck && nb.photo_rev === reqRev) {
          nb.urls = { ...(nb.urls || {}), edited: api.mediaUrl(ck) };
        }
      })
      .catch(() => {})
      .finally(() => {
        editedPrefetchInFlight.delete(editedUrl);
      });
  }
}

function abortActivePhotoTileWarm() {
  if (warmAbort) {
    try { warmAbort.abort(); } catch { /* ignore */ }
    warmAbort = null;
  }
  warmTilesKey = null;
}

function cancelActivePhotoWarm() {
  if (warmTimer !== null) {
    clearTimeout(warmTimer);
    warmTimer = null;
  }
  abortActivePhotoTileWarm();
  warmGen += 1;
  warmPhotoId = null;
  warmBackendSentPhotoId = null;
}

function startActivePhotoTileWarm(photo, myGen) {
  if (!photo || myGen !== warmGen) return;
  if (cropMode || zoomLevel >= 1.15) return;
  if (photo.photo_id !== store.state.activePhotoId || photo.quarantined) return;
  if (store.hasPendingEdits(photo.photo_id)) return;
  if (Math.abs(photo.state?.edits?.rotate_deg || 0) >= 1e-4) return;
  const dims = orientedNativeDims(photo);
  if (!dims) return;

  const myId = photo.photo_id;
  const myRev = photo.photo_rev || 0;
  const myEditSig = tileEditSig(photo.state?.edits);
  const keyTag = `${myId}|${myEditSig}`;
  if (warmTilesKey === keyTag) return;
  warmTilesKey = keyTag;

  const ed = photo.state?.edits || {};
  const cx = clampNum(Number.isFinite(ed.crop_x) ? ed.crop_x : 0, 0, 0.99);
  const cy = clampNum(Number.isFinite(ed.crop_y) ? ed.crop_y : 0, 0, 0.99);
  const cw = clampNum(Number.isFinite(ed.crop_w) ? ed.crop_w : 1, 0.01, 1 - cx);
  const ch = clampNum(Number.isFinite(ed.crop_h) ? ed.crop_h : 1, 0.01, 1 - cy);
  const grid = tileCoordsForRect(dims.w, dims.h, 1, cx, cy, cx + cw, cy + ch);
  const queue = [];
  for (const { tx, ty } of grid.visible) {
    const key = tileKey(myId, myEditSig, 1, tx, ty);
    if (mediaCache.get("tiles", key)) continue;
    queue.push({ tx, ty, key });
    if (queue.length >= 6) break;
  }
  if (queue.length === 0) return;

  if (warmAbort) {
    try { warmAbort.abort(); } catch { /* ignore */ }
  }
  const ctrl = new AbortController();
  warmAbort = ctrl;

  const isStillCurrent = () => {
    if (myGen !== warmGen || ctrl.signal.aborted) return false;
    if (cropMode || zoomLevel >= 1.15) return false;
    const ap = store.activePhoto();
    if (!ap || ap.photo_id !== myId || ap.quarantined) return false;
    if (store.hasPendingEdits(myId)) return false;
    if (Math.abs(ap.state?.edits?.rotate_deg || 0) >= 1e-4) return false;
    return tileEditSig(ap.state?.edits) === myEditSig;
  };

  void (async () => {
    try {
      await runTilePool(queue, 1, async ({ tx, ty, key }) => {
        if (!isStillCurrent()) return;
        try {
          const res = await api.fetchTile(
            myId,
            { level: 1, tx, ty, tile_size: TILE_SIZE, prefetch: true, rev: myRev },
            ctrl.signal
          );
          if (res.cancelled || !isStillCurrent()) return;
          const box = res.box || tileBoxForCoords(dims.w, dims.h, 1, tx, ty);
          storeTileBox(key, box);
          mediaCache.set("tiles", key, res.blob, myId);
        } catch (err) {
          if (err && err.name === "AbortError") return;
        }
      });
    } finally {
      if (warmAbort === ctrl) warmAbort = null;
    }
  })();
}

function scheduleActivePhotoWarm(photo, { tilesOnly = false } = {}) {
  if (!photo || photo.quarantined || photo.photo_id !== store.state.activePhotoId) return;
  if (cropMode || zoomLevel >= 1.15) return;
  if (warmPhotoId !== photo.photo_id) {
    cancelActivePhotoWarm();
    warmPhotoId = photo.photo_id;
  }

  if (tilesOnly) {
    if (warmTimer !== null) return;
    if (warmBackendSentPhotoId === photo.photo_id) {
      startActivePhotoTileWarm(photo, warmGen);
    }
    return;
  }

  if (warmTimer !== null) {
    clearTimeout(warmTimer);
    warmTimer = null;
  }
  abortActivePhotoTileWarm();
  warmGen += 1;
  const myGen = warmGen;
  const targetId = photo.photo_id;

  warmTimer = setTimeout(() => {
    warmTimer = null;
    if (myGen !== warmGen) return;
    if (cropMode || zoomLevel >= 1.15) return;
    const ap = store.photoById(targetId);
    if (!ap || ap.photo_id !== store.state.activePhotoId || ap.quarantined) return;
    if (store.hasPendingEdits(ap.photo_id)) return;
    if (warmBackendSentPhotoId !== ap.photo_id) {
      warmBackendSentPhotoId = ap.photo_id;
      void api.warmPhoto(ap.photo_id).catch(() => {});
    }
    startActivePhotoTileWarm(ap, myGen);
  }, 220);
}

/* ---- Filmstrip (Virtualized ±100 Overscan, Film-Name Badges, Tier-1 Cache) ---- */

const FILMSTRIP_OVERSCAN = 100;
const FILMSTRIP_GAP_PX = 8;
const FILMSTRIP_WARM_DEBOUNCE_MS = 100;
const mountedStripCards = new Map(); // photo_id -> HTMLElement
const stripThumbRetries = new Map(); // photo_id -> retry count
let stripSpacerStart = null;
let stripSpacerEnd = null;
let stripListenersBound = false;
let stripResizeObserver = null;
let stripScrollRaf = 0;
let stripWarmTimer = null;
let stripWarmAbort = null;
let stripLastStride = 0;
let stripLastVertical = false;
let stripLastRange = { start: 0, end: -1, visStart: 0, visEnd: -1, stride: 0 };
let stripLastWarmSig = "";

function isStripVertical() {
  const pos = store.state.settings.filmstrip_pos;
  return pos === "left" || pos === "right";
}

function getStripMetrics() {
  const el = els.filmstrip;
  if (!el) return { vertical: false, viewport: 800, scrollPos: 0, stride: 128 };
  const vertical = isStripVertical();
  if (vertical !== stripLastVertical) {
    stripLastStride = 0;
    stripLastVertical = vertical;
  }
  const viewport = Math.max(120, vertical ? el.clientHeight : el.clientWidth);
  const scrollPos = Math.max(0, vertical ? el.scrollTop : el.scrollLeft);
  if (!stripLastStride) {
    const sample = mountedStripCards.values().next().value;
    if (sample) {
      const rect = sample.getBoundingClientRect();
      const dim = vertical ? rect.height : rect.width;
      if (dim >= 40) stripLastStride = dim + FILMSTRIP_GAP_PX;
    }
  }
  if (!stripLastStride) {
    const fallback = vertical ? Math.max(76, (el.clientWidth - 16) / 1.38) : 132;
    stripLastStride = fallback + FILMSTRIP_GAP_PX;
  }
  return { vertical, viewport, scrollPos, stride: stripLastStride };
}

function ensureStripSpacers() {
  if (!els.filmstrip) return;
  if (!stripSpacerStart) {
    stripSpacerStart = document.createElement("div");
    stripSpacerStart.className = "strip-spacer";
    stripSpacerStart.setAttribute("aria-hidden", "true");
  }
  if (!stripSpacerEnd) {
    stripSpacerEnd = document.createElement("div");
    stripSpacerEnd.className = "strip-spacer";
    stripSpacerEnd.setAttribute("aria-hidden", "true");
  }
  if (stripSpacerStart.parentElement !== els.filmstrip) {
    els.filmstrip.prepend(stripSpacerStart);
  }
  if (stripSpacerEnd.parentElement !== els.filmstrip) {
    els.filmstrip.append(stripSpacerEnd);
  }
}

function applySpacerSize(spacer, px, vertical) {
  if (!spacer) return;
  if (px <= 0) {
    spacer.hidden = true;
    spacer.style.inlineSize = "";
    spacer.style.blockSize = "";
    return;
  }
  spacer.hidden = false;
  if (vertical) {
    spacer.style.inlineSize = "100%";
    spacer.style.blockSize = `${Math.round(px)}px`;
  } else {
    spacer.style.inlineSize = `${Math.round(px)}px`;
    spacer.style.blockSize = "100%";
  }
}

function createFilmstripCard(p) {
  const card = document.createElement("div");
  card.className = "strip-card";
  card.dataset.photoId = p.photo_id;
  card.tabIndex = 0;
  card.setAttribute("role", "option");

  const thumb = document.createElement("div");
  thumb.className = "strip-thumb";
  const img = document.createElement("img");
  img.alt = "";
  img.decoding = "async";
  img.addEventListener("load", () => {
    if (img.naturalWidth > 0) {
      img.classList.add("is-loaded");
      stripThumbRetries.delete(p.photo_id);
      delete img.dataset.failedKey;
    } else {
      img.classList.remove("is-loaded");
    }
  });
  img.addEventListener("error", () => {
    const failedKey = img.dataset.key || "";
    img.classList.remove("is-loaded");
    img.removeAttribute("src");
    if (failedKey) img.dataset.failedKey = failedKey;
    const tries = stripThumbRetries.get(p.photo_id) || 0;
    if (tries < 2 && mountedStripCards.get(p.photo_id) === card) {
      stripThumbRetries.set(p.photo_id, tries + 1);
      setTimeout(() => {
        if (mountedStripCards.get(p.photo_id) === card) {
          const latest = store.photoById(p.photo_id);
          if (latest) updateFilmstripCard(latest, card);
        }
      }, tries === 0 ? 350 : 1000);
    }
  });
  thumb.appendChild(img);

  const qBadge = document.createElement("span");
  qBadge.className = "strip-quarantine-badge";
  qBadge.textContent = "⚠";
  qBadge.title = p.error || "Photo quarantined (decode failed)";
  qBadge.hidden = !p.quarantined;
  thumb.appendChild(qBadge);

  const markBtn = document.createElement("button");
  markBtn.type = "button";
  markBtn.className = "strip-mark-btn";
  markBtn.textContent = "✓";
  markBtn.setAttribute("aria-label", "Mark for Export (double-click card)");
  markBtn.setAttribute("aria-pressed", "false");
  markBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    const latest = store.photoById(p.photo_id) || p;
    void toggleExportMark(latest);
  });
  markBtn.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") ev.stopPropagation();
  });
  thumb.appendChild(markBtn);

  const meta = document.createElement("div");
  meta.className = "strip-meta";
  const nameWrap = document.createElement("span");
  nameWrap.className = "strip-name-wrap";
  const dot = document.createElement("span");
  dot.className = "strip-stock-dot";
  const filmLabel = document.createElement("span");
  filmLabel.className = "strip-name";
  nameWrap.append(dot, filmLabel);
  const badgesEl = document.createElement("span");
  badgesEl.className = "strip-badges";
  meta.append(nameWrap, badgesEl);

  card.append(thumb, meta);
  card.addEventListener("click", () => selectPhoto(p.photo_id));
  card.addEventListener("dblclick", (ev) => {
    if (ev.target.closest(".strip-mark-btn")) return;
    ev.stopPropagation();
    const latest = store.photoById(p.photo_id) || p;
    void toggleExportMark(latest);
  });
  card.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" || ev.key === " ") {
      ev.preventDefault();
      selectPhoto(p.photo_id);
    }
  });
  return card;
}

function scheduleThumbWindowWarm({ immediate = false } = {}) {
  if (!store.state.hasActiveProject || !store.state.photos.length) return;
  if (store.state.settings.filmstrip_pos === "hidden") return;
  if (stripWarmTimer) {
    clearTimeout(stripWarmTimer);
    stripWarmTimer = null;
  }
  const run = () => {
    stripWarmTimer = null;
    const photos = getDevelopPhotos();
    const { start, end, visStart, visEnd } = stripLastRange;
    if (end < start || !photos.length) return;
    // Order visible items FIRST so on-screen cards win over ±100 overscan cards.
    const orderedIds = [];
    for (let i = visStart; i <= visEnd; i += 1) {
      const ph = photos[i];
      if (ph && !ph.quarantined && !ph.urls?.thumb) orderedIds.push(ph.photo_id);
    }
    for (let i = start; i <= end; i += 1) {
      if (i >= visStart && i <= visEnd) continue;
      const ph = photos[i];
      if (ph && !ph.quarantined && !ph.urls?.thumb) orderedIds.push(ph.photo_id);
    }
    if (!orderedIds.length) return;
    const sig = `${start}:${end}:${visStart}:${visEnd}:${orderedIds.length}:${orderedIds[0]}:${orderedIds[orderedIds.length - 1]}`;
    if (sig === stripLastWarmSig) return;
    stripLastWarmSig = sig;
    if (stripWarmAbort) {
      try { stripWarmAbort.abort(); } catch {}
    }
    stripWarmAbort = new AbortController();
    void api.warmThumbWindow(orderedIds, { maxJobs: Math.min(250, orderedIds.length), signal: stripWarmAbort.signal }).catch(() => {});
  };
  if (immediate) run();
  else stripWarmTimer = setTimeout(run, FILMSTRIP_WARM_DEBOUNCE_MS);
}

function renderFilmstripWindow({ immediateWarm = false, force = false } = {}) {
  if (!els.filmstrip) return;
  const photos = getDevelopPhotos();
  const total = photos.length;
  if (total === 0 || store.state.settings.filmstrip_pos === "hidden") {
    for (const [pid, card] of mountedStripCards.entries()) {
      const img = card.querySelector(".strip-thumb img");
      if (img?.dataset.key) mediaCache.thumbs.abortKey(img.dataset.key);
      card.remove();
      mountedStripCards.delete(pid);
    }
    mediaCache.thumbs.replacePinned([]);
    applySpacerSize(stripSpacerStart, 0, false);
    applySpacerSize(stripSpacerEnd, 0, false);
    stripLastRange = { start: 0, end: -1, visStart: 0, visEnd: -1, stride: 0 };
    return;
  }

  ensureStripSpacers();
  const { vertical, viewport, scrollPos, stride } = getStripMetrics();
  const visStart = Math.max(0, Math.min(total - 1, Math.floor(scrollPos / stride)));
  const visEnd = Math.max(visStart, Math.min(total - 1, Math.ceil((scrollPos + viewport) / stride)));
  const start = Math.max(0, visStart - FILMSTRIP_OVERSCAN);
  const end = Math.min(total - 1, visEnd + FILMSTRIP_OVERSCAN);

  if (
    !force &&
    stripLastRange.start === start &&
    stripLastRange.end === end &&
    stripLastRange.visStart === visStart &&
    stripLastRange.visEnd === visEnd &&
    stripLastRange.stride === stride
  ) {
    return;
  }
  stripLastRange = { start, end, visStart, visEnd, stride };

  const keepIds = new Set();
  for (let i = start; i <= end; i += 1) keepIds.add(photos[i].photo_id);

  // Unmount cards outside [start, end] and cancel their in-flight thumbnail fetches.
  for (const [pid, card] of mountedStripCards.entries()) {
    if (!keepIds.has(pid)) {
      const img = card.querySelector(".strip-thumb img");
      if (img?.dataset.key && !img.dataset.key.includes("/api/media/")) {
        mediaCache.thumbs.abortKey(img.dataset.key);
      }
      card.remove();
      mountedStripCards.delete(pid);
    }
  }

  // Build / reorder active window between spacers cleanly.
  const activePinnedKeys = [];
  let cursor = stripSpacerStart.nextSibling;
  for (let i = start; i <= end; i += 1) {
    const p = photos[i];
    let card = mountedStripCards.get(p.photo_id);
    const isNew = !card;
    if (isNew) {
      card = createFilmstripCard(p);
      mountedStripCards.set(p.photo_id, card);
    }
    if (card !== cursor) {
      els.filmstrip.insertBefore(card, cursor || stripSpacerEnd);
    } else {
      cursor = cursor.nextSibling;
    }
    if (isNew || force) updateFilmstripCard(p, card);
    const imgKey = card.querySelector(".strip-thumb img")?.dataset.key;
    if (imgKey && !imgKey.includes("/api/media/")) activePinnedKeys.push(imgKey);
  }
  const activeThumbKey = store.state.activePhotoId
    ? mediaCache.thumbs.latestByPhoto.get(store.state.activePhotoId)
    : null;
  if (activeThumbKey) activePinnedKeys.push(activeThumbKey);

  // Pin strictly the mounted window's blob URLs so evicted items release memory cleanly.
  mediaCache.thumbs.replacePinned(activePinnedKeys);

  const startPx = start > 0 ? Math.max(0, start * stride - FILMSTRIP_GAP_PX) : 0;
  const remainingAfter = total - 1 - end;
  const endPx = remainingAfter > 0 ? Math.max(0, remainingAfter * stride - FILMSTRIP_GAP_PX) : 0;
  applySpacerSize(stripSpacerStart, startPx, vertical);
  applySpacerSize(stripSpacerEnd, endPx, vertical);

  // Calibrate stride once cards are in layout.
  if (!stripLastStride) {
    const firstCard = mountedStripCards.get(photos[start].photo_id);
    if (firstCard) {
      const rect = firstCard.getBoundingClientRect();
      const dim = vertical ? rect.height : rect.width;
      if (dim >= 40) {
        stripLastStride = dim + FILMSTRIP_GAP_PX;
        stripLastRange.stride = stripLastStride;
      }
    }
  }

  scheduleThumbWindowWarm({ immediate: immediateWarm });
}

function bindFilmstripListeners() {
  if (stripListenersBound || !els.filmstrip) return;
  stripListenersBound = true;
  els.filmstrip.addEventListener(
    "scroll",
    () => {
      if (stripScrollRaf) return;
      stripScrollRaf = setTimeout(() => {
        stripScrollRaf = 0;
        renderFilmstripWindow();
      }, 16);
    },
    { passive: true }
  );
  if (typeof ResizeObserver === "function") {
    stripResizeObserver = new ResizeObserver(() => {
      stripLastStride = 0;
      renderFilmstripWindow();
    });
    stripResizeObserver.observe(els.filmstrip);
  }
}

function scrollFilmstripToPhoto(photoId) {
  if (!els.filmstrip) return;
  const idx = getDevelopPhotos().findIndex((p) => p.photo_id === photoId);
  if (idx < 0) return;
  const { vertical, viewport, stride } = getStripMetrics();
  const targetStart = idx * stride;
  const curPos = vertical ? els.filmstrip.scrollTop : els.filmstrip.scrollLeft;
  const cardSize = Math.max(40, stride - FILMSTRIP_GAP_PX);
  let nextPos = curPos;
  if (targetStart < curPos) {
    nextPos = Math.max(0, targetStart);
  } else if (targetStart + cardSize > curPos + viewport) {
    nextPos = Math.max(0, targetStart + cardSize - viewport);
  }
  if (Math.abs(nextPos - curPos) > 1) {
    if (vertical) els.filmstrip.scrollTop = nextPos;
    else els.filmstrip.scrollLeft = nextPos;
  }
  renderFilmstripWindow();
}

function formatMiddleEllipsisName(name, maxLen = 14, tailKeep = 4) {
  const s = String(name || "");
  if (s.length <= maxLen) return s;
  const dot = s.lastIndexOf(".");
  const stem = dot > 0 ? s.slice(0, dot) : s;
  const ext = dot > 0 ? s.slice(dot) : "";
  const budget = maxLen - ext.length - 1;
  if (budget <= tailKeep + 3) {
    const keepEnd = Math.min(s.length - 2, ext.length + tailKeep);
    const keepStart = Math.max(1, maxLen - 1 - keepEnd);
    return `${s.slice(0, keepStart)}…${s.slice(-keepEnd)}`;
  }
  const head = Math.max(3, budget - tailKeep);
  return `${stem.slice(0, head)}…${stem.slice(-tailKeep)}${ext}`;
}

function syncStripScopeButtonText() {
  if (!els.stripEditPicksBtn) return;
  els.stripEditPicksBtn.textContent = isStripVertical() ? "← Picks" : "← Edit Picks";
}

function renderFilmstrip() {
  if (!els.filmstrip) return;
  syncStripScopeButtonText();
  bindFilmstripListeners();
  if (stripWarmTimer) {
    clearTimeout(stripWarmTimer);
    stripWarmTimer = null;
  }
  if (stripWarmAbort) {
    try { stripWarmAbort.abort(); } catch {}
    stripWarmAbort = null;
  }
  for (const [, card] of mountedStripCards.entries()) card.remove();
  mountedStripCards.clear();
  stripThumbRetries.clear();
  stripLastStride = 0;
  stripLastWarmSig = "";
  els.filmstrip.innerHTML = "";
  ensureStripSpacers();
  renderFilmstripWindow({ immediateWarm: true, force: true });
  syncFilmstripSelectionUI();
}

function updateFilmstripCard(p, cardEl = null) {
  const card = cardEl || mountedStripCards.get(p.photo_id);
  if (!card) return;
  const stockId = p.state?.edits?.stock_id || "neutral";
  const stock = store.stockById(stockId);
  const stockName = stock ? stock.display_name : "Camera Neutral";
  const isMarked = Boolean(p.state?.marked_for_export);
  const isActive = p.photo_id === store.state.activePhotoId;

  card.classList.toggle("active", isActive);
  card.classList.toggle("marked", isMarked);
  card.classList.toggle("is-quarantined", Boolean(p.quarantined));
  card.setAttribute("aria-selected", isActive ? "true" : "false");
  card.title = `${p.name} · ${stockName}${p.quarantined ? " · Quarantined" : ""}`;

  // Show filename on filmstrip card caption with tail-preserving middle ellipsis
  const filmLabel = card.querySelector(".strip-name");
  if (filmLabel) filmLabel.textContent = formatMiddleEllipsisName(p.name || stockName, 14, 4);
  const dot = card.querySelector(".strip-stock-dot");
  if (dot) dot.style.backgroundColor = stock?.swatches?.[0] || "#8c8276";

  const qBadge = card.querySelector(".strip-quarantine-badge");
  if (qBadge) {
    qBadge.hidden = !p.quarantined;
    qBadge.title = p.error || "Quarantined photo";
  }

  const markBtn = card.querySelector(".strip-mark-btn");
  if (markBtn) {
    markBtn.setAttribute("aria-pressed", isMarked ? "true" : "false");
    const markTip = isMarked ? "Unmark for Export (double-click card)" : "Mark for Export (double-click card)";
    markBtn.title = markTip;
    markBtn.setAttribute("aria-label", markTip);
  }

  const badges = card.querySelector(".strip-badges");
  if (badges) {
    const extMatch = p.state?.exported_file ? String(p.state.exported_file).match(/\.([a-z0-9]+)$/i) : null;
    const rawExt = extMatch ? extMatch[1].toUpperCase() : (p.state?.exported_file ? "JPG" : "");
    const ext = rawExt === "JPEG" ? "JPG" : rawExt === "TIFF" ? "TIF" : rawExt;
    const edited = isPhotoEdited(p.state?.edits, store.state.defaultEdits);
    const cropped = hasPhotoCrop(p.state?.edits);
    const sig = `${ext}:${edited ? 1 : 0}:${cropped ? 1 : 0}`;
    if (badges.dataset.sig !== sig) {
      badges.dataset.sig = sig;
      badges.innerHTML = "";
      if (edited) {
        const d = document.createElement("span");
        d.className = "sb-edited";
        d.title = "Edited";
        d.textContent = "●";
        badges.appendChild(d);
      }
      if (cropped) {
        const c = document.createElement("span");
        c.className = "sb-crop";
        c.title = "Cropped or rotated";
        c.textContent = "⌗";
        badges.appendChild(c);
      }
      if (ext) {
        const e = document.createElement("span");
        e.className = "sb-exp";
        e.textContent = ext;
        badges.appendChild(e);
      }
    }
  }

  const img = card.querySelector(".strip-thumb img");
  const thumbUrl = api.resolvePhotoUrl(p, "thumb");
  const thumbBroken = Boolean(img && img.dataset.failedKey && img.dataset.failedKey === thumbUrl);
  if (img && thumbUrl && (img.dataset.key !== thumbUrl || thumbBroken)) {
    img.dataset.key = thumbUrl;
    delete img.dataset.failedKey;
    if (thumbUrl.includes("/api/media/")) {
      // Immutable HTTP-cached 320px URL: never revoked, instant paint.
      if (img.getAttribute("src") !== thumbUrl) {
        img.classList.remove("is-loaded");
        img.src = thumbUrl;
      }
    } else {
      const hit = mediaCache.get("thumbs", thumbUrl);
      if (hit) {
        if (img.getAttribute("src") !== hit) {
          img.classList.remove("is-loaded");
          img.src = hit;
        }
      } else {
        img.classList.remove("is-loaded");
        img.removeAttribute("src");
        void mediaCache.ensure("thumbs", thumbUrl, thumbUrl, { photoId: p.photo_id }).then((objUrl) => {
          if (mountedStripCards.get(p.photo_id) === card && img.dataset.key === thumbUrl) {
            if (objUrl) {
              img.src = objUrl;
            } else {
              delete img.dataset.key;
            }
          }
        });
      }
    }
  }
}

function syncFilmstripSelectionUI() {
  for (const [pid, card] of mountedStripCards.entries()) {
    const active = pid === store.state.activePhotoId;
    card.classList.toggle("active", active);
    card.setAttribute("aria-selected", active ? "true" : "false");
  }
  syncExportMarksUI();
}

function isPhotoExportStale(p) {
  const exps = p?.state?.exports;
  if (Array.isArray(exps) && exps.length) {
    let maxRev = 0;
    for (const r of exps) {
      const rv = Number(r?.photo_rev || 0);
      if (rv > maxRev) maxRev = rv;
    }
    return maxRev < Number(p.photo_rev || 0);
  }
  return p?.export_status === "stale";
}

function getLibrarySelectedPhotos() {
  if (typeof libraryView?.getSelectedIds === "function") {
    return libraryView.getSelectedIds().map((id) => store.photoById(id)).filter(Boolean);
  }
  const selBar = document.getElementById("libSelBar");
  if (!selBar || selBar.hidden) return [];
  const cntText = document.getElementById("libSelCount")?.textContent || "";
  const m = cntText.match(/^(\d+)/);
  const cnt = m ? Number.parseInt(m[1], 10) : 0;
  if (cnt <= 0) return [];
  const cards = [...(els.libraryRoot?.querySelectorAll(".lib-card.selected:not(.is-stack)") || [])]
    .map((el) => store.photoById(el.dataset.photoId))
    .filter(Boolean);
  if (cnt === 1) {
    if (cards.length === 1) return cards;
    const inspName = document.getElementById("libInspName")?.textContent?.trim();
    if (inspName) {
      const byName = store.state.photos.find((p) => p.name === inspName);
      if (byName) return [byName];
    }
    try {
      const raw = localStorage.getItem(`bromidelab_lib_sel_v1:${store.state.projectId}`);
      const arr = raw ? JSON.parse(raw) : null;
      if (Array.isArray(arr) && arr.length === 1) {
        const p = store.photoById(arr[0]);
        if (p) return [p];
      }
    } catch {}
  }
  return cards.length ? cards : new Array(cnt).fill(null);
}

function getExportScopeStats() {
  const photos = store.state.photos || [];
  const marked = store.getMarkedPhotos();
  const picked = photos.filter((p) => photoCullStatus(p) === "picked");
  const stale = photos.filter((p) => isPhotoExportStale(p));
  const inLib = workspaceMode === "library";
  const libSel = inLib ? getLibrarySelectedPhotos() : [];
  const singleSelectedPhoto = inLib ? (libSel.length === 1 && libSel[0] ? libSel[0] : null) : store.activePhoto();
  return {
    total: photos.length,
    marked,
    picked,
    stale,
    inLib,
    libSelCount: inLib ? libSel.length : (singleSelectedPhoto ? 1 : 0),
    singleSelectedPhoto,
  };
}

function resolveExportTargets(scope) {
  const stats = getExportScopeStats();
  if (scope === "selected") return stats.singleSelectedPhoto ? [stats.singleSelectedPhoto] : [];
  if (scope === "marked") return stats.marked;
  if (scope === "picked") return stats.picked;
  if (scope === "stale") return stats.stale;
  if (scope === "all") return [...(store.state.photos || [])];
  return [];
}

function syncExportMarksUI() {
  const stats = getExportScopeStats();
  const active = store.activePhoto();
  const isActPicked = Boolean(active && photoCullStatus(active) === "picked");
  const isActMarked = Boolean(isActPicked && active?.state?.marked_for_export);
  if (els.markExportBtn) {
    els.markExportBtn.setAttribute("aria-pressed", isActMarked ? "true" : "false");
    els.markExportBtn.disabled = !active || (!isActPicked && !isActMarked);
    els.markExportBtn.title = !isActPicked && !isActMarked
      ? "Pick this photo first to mark for export"
      : "Mark or unmark current photo for export (M)";
  }
  if (els.markExportLabel) els.markExportLabel.textContent = isActMarked ? "Marked" : "Mark for Export";
  if (els.expScope) {
    const prevVal = els.expScope.value || "marked";
    const selectedLabel = stats.inLib
      ? (stats.singleSelectedPhoto ? "Selected Photo Only" : (stats.libSelCount > 1 ? "Selected Photo Only (multiple selected)" : "Selected Photo Only (none selected)"))
      : (stats.singleSelectedPhoto ? "Selected Photo Only" : "Selected Photo Only (none)");
    const opts = [
      { value: "marked", label: `Marked for Export (${stats.marked.length})`, disabled: false },
      { value: "picked", label: `Picked in Library (${stats.picked.length})`, disabled: false },
      ...(stats.stale.length > 0 ? [{ value: "stale", label: `Stale Exports (${stats.stale.length})`, disabled: false }] : []),
      { value: "selected", label: selectedLabel, disabled: !stats.singleSelectedPhoto },
      { value: "all", label: `All Photos in Folder (${stats.total})`, disabled: false },
    ];
    els.expScope.innerHTML = "";
    for (const o of opts) {
      const opt = document.createElement("option");
      opt.value = o.value;
      opt.textContent = o.label;
      opt.disabled = o.disabled;
      els.expScope.appendChild(opt);
    }
    const validChoice = opts.find((o) => o.value === prevVal && !o.disabled);
    els.expScope.value = validChoice ? validChoice.value : "marked";
  }
  if (els.expMarkAllBtn) {
    els.expMarkAllBtn.textContent = `Mark All Picked (${stats.picked.length})`;
    els.expMarkAllBtn.disabled = stats.picked.length === 0;
  }
  if (els.expMarkedSummary) {
    els.expMarkedSummary.textContent = `${stats.marked.length} marked · ${stats.picked.length} picked in Library`;
  }
  if (els.runExportBtn) {
    const running = Boolean(store.state.activeExportId);
    const targetCount = resolveExportTargets(els.expScope?.value || "marked").length;
    els.runExportBtn.disabled = running || targetCount === 0;
  }
}

async function toggleExportMark(photo, nextState = null) {
  if (!photo) return;
  const prevMarked = Boolean(photo.state.marked_for_export);
  const target = nextState === null ? !prevMarked : Boolean(nextState);
  if (target && photoCullStatus(photo) !== "picked") {
    showToast("Pick photo first to mark for export");
    return;
  }
  photo.state.marked_for_export = target;
  updateFilmstripCard(photo);
  syncExportMarksUI();
  try {
    const resp = await api.setExportMark(photo.photo_id, target, store.state.sessionToken);
    if (resp?.state && typeof resp.state.marked_for_export === "boolean") {
      photo.state.marked_for_export = resp.state.marked_for_export;
    }
    if (resp?.tally) store.state.tally = resp.tally;
    updateFilmstripCard(photo);
    syncExportMarksUI();
  } catch (err) {
    photo.state.marked_for_export = prevMarked;
    updateFilmstripCard(photo);
    syncExportMarksUI();
    showNoticeModal("Mark Failed", err.message, "danger");
  }
}

async function batchSetExportMarks(marked) {
  const targets = marked
    ? store.state.photos.filter((p) => photoCullStatus(p) === "picked")
    : store.state.photos;
  const ids = targets.map((p) => p.photo_id);
  if (!ids.length) return;
  const prevMarks = targets.map((p) => [p, Boolean(p.state.marked_for_export)]);
  for (const p of targets) {
    p.state.marked_for_export = marked;
  }
  for (const [pid, card] of mountedStripCards.entries()) {
    const p = store.photoById(pid);
    if (p) updateFilmstripCard(p, card);
  }
  syncExportMarksUI();
  try {
    await api.batchExportMark(marked, ids, store.state.sessionToken);
  } catch (err) {
    for (const [p, prev] of prevMarks) {
      p.state.marked_for_export = prev;
    }
    for (const [pid, card] of mountedStripCards.entries()) {
      const p = store.photoById(pid);
      if (p) updateFilmstripCard(p, card);
    }
    syncExportMarksUI();
    showNoticeModal("Batch Mark Failed", err.message, "danger");
  }
}

function applyExifStrip(p) {
  if (!p) {
    els.metaFile.textContent = "—";
    els.metaExif.textContent = "—";
    els.metaDims.textContent = "—";
    els.metaEv.textContent = "—";
    els.metaClip.textContent = "—";
    if (els.metaQuarantine) els.metaQuarantine.hidden = true;
    return;
  }
  els.metaFile.textContent = p.name;
  if (els.metaQuarantine) {
    els.metaQuarantine.hidden = !p.quarantined;
    els.metaQuarantine.title = p.error || "Quarantined photo";
  }
  const t = p.telemetry;
  if (!t) {
    els.metaExif.textContent = p.quarantined ? (p.error || "Decode failed") : "—";
    els.metaExif.title = "";
    els.metaDims.textContent = "—";
    els.metaEv.textContent = "—";
    els.metaClip.textContent = "—";
    return;
  }
  const tokens = (t.exif_summary || "—").split(",").map((s) => s.trim()).filter(Boolean);
  els.metaExif.replaceChildren(
    ...tokens.flatMap((tok, i) => {
      const nodes = [];
      if (i > 0) {
        const dot = document.createElement("span");
        dot.className = "exif-subdot";
        dot.setAttribute("aria-hidden", "true");
        dot.textContent = "·";
        nodes.push(dot);
      }
      const sp = document.createElement("span");
      sp.textContent = tok;
      nodes.push(sp);
      return nodes;
    })
  );
  els.metaExif.title = t.exif_summary || "";
  els.metaDims.textContent = `${t.width} × ${t.height}`;
  els.metaEv.textContent = `${t.estimated_ev_from_midgray >= 0 ? "+" : ""}${t.estimated_ev_from_midgray.toFixed(2)} EV`;
  els.metaClip.textContent = `Clip ${t.clipped_highlight_pct.toFixed(1)}% / ${t.crushed_shadow_pct.toFixed(1)}%`;
}

async function ensurePhotoInfo(p) {
  if (!p || p.telemetry || p.quarantined || p._infoPromise) return p?._infoPromise;
  const promise = (async () => {
    try {
      const data = await api.fetchPhotoInfo(p.photo_id);
      if (data) {
        if (data.telemetry) p.telemetry = data.telemetry;
        if (data.recommended_nr) p.recommended_nr = data.recommended_nr;
        if (data.urls || Number.isFinite(data.photo_rev)) {
          store.applyPhotoRevUpdate(p.photo_id, {
            photoRev: Number.isFinite(data.photo_rev) ? data.photo_rev : null,
            urls: data.urls || null,
          });
        }
        if (p.photo_id === store.state.activePhotoId) {
          applyExifStrip(p);
          scheduleActivePhotoWarm(p, { tilesOnly: true });
        }
      }
    } catch {
      // Background telemetry miss is non-fatal
    } finally {
      p._infoPromise = null;
    }
  })();
  p._infoPromise = promise;
  return promise;
}

/* ---- Photo Selection (Instant Zero-Flash Tier-2 Switching!) ---- */

function selectPhoto(photoId) {
  const p = store.photoById(photoId);
  if (!p) return;
  if (p.photo_id !== store.state.activePhotoId) {
    cancelActivePhotoWarm();
  }
  if (cropMode) exitCropMode(false);
  clearRoiOverlay();
  resetZoom({ refresh: false });
  store.state.activePhotoId = p.photo_id;

  const hasExactPreview = Boolean(p.urls?.edited && p.urls.edited.includes("/api/media/"));
  if (p.quarantined) {
    store.clearFgBusy("photo-load");
    store.cancelAction();
  } else {
    store.startAction(p.photo_id, ["photo-load"]);
    if (hasExactPreview) {
      store.clearFgBusy("photo-load");
    } else {
      store.setFgBusy("photo-load", `Loading ${p.name}…`);
    }
  }

  // Immediately paint Tier-2 switching preview, Tier-1 thumb, or fast embedded RAW JPEG!
  const cachedSwitchUrl = hasExactPreview ? null : mediaCache.getLatest("switching", p.photo_id);
  const cachedThumbUrl = hasExactPreview || cachedSwitchUrl ? null : mediaCache.getLatest("thumbs", p.photo_id);
  const cachedSwitch = cachedSwitchUrl || cachedThumbUrl;
  if (hasExactPreview) {
    els.stage.classList.remove("is-photo-switching");
  } else if (cachedSwitch) {
    if (cachedSwitchUrl) mediaCache.pin("switching", p.photo_id);
    else mediaCache.pin("thumbs", p.photo_id);
    setImgImmediate(els.stageEditImg, cachedSwitch, p.photo_id);
    if (viewMode === "side") setImgImmediate(els.sideEditImg, cachedSwitch, p.photo_id);
    els.stage.classList.remove("is-photo-switching");
  } else if (p.quarantined) {
    clearImg(els.stageEditImg);
    clearImg(els.stageOrigImg);
    clearImg(els.sideEditImg);
    clearImg(els.sideOrigImg);
    els.stage.classList.remove("is-photo-switching");
  } else if ((p.photo_rev || 0) === 0 && !p.quarantined) {
    const fastUrl = api.fastPreviewUrl(p.photo_id);
    setImgImmediate(els.stageEditImg, fastUrl, p.photo_id);
    if (viewMode === "side") setImgImmediate(els.sideEditImg, fastUrl, p.photo_id);
    els.stage.classList.remove("is-photo-switching");
  } else {
    els.stage.classList.add("is-photo-switching");
    const swUrl = api.resolvePhotoUrl(p, "switching");
    if (swUrl) {
      void mediaCache.ensure("switching", swUrl, swUrl, { photoId: p.photo_id }).then((objUrl) => {
        if (objUrl && store.state.activePhotoId === p.photo_id && els.stage.classList.contains("is-photo-switching")) {
          mediaCache.pin("switching", p.photo_id, swUrl);
          setImgImmediate(els.stageEditImg, objUrl, p.photo_id);
          if (viewMode === "side" && els.sideEditImg) setImgImmediate(els.sideEditImg, objUrl, p.photo_id);
          els.stage.classList.remove("is-photo-switching");
        }
      });
    }
    setTimeout(() => {
      if (store.state.activePhotoId === p.photo_id) els.stage.classList.remove("is-photo-switching");
    }, 350);
  }

  syncFilmstripSelectionUI();
  syncModeBadges();
  syncAllDevelopControls(p);
  syncUndoButtons();
  applyExifStrip(p);
  refreshStageSources(p, false);
  void ensurePhotoInfo(p);
  prefetchNeighborSwitchingPreviews(p.photo_id);
  scheduleActivePhotoWarm(p);

  scrollFilmstripToPhoto(p.photo_id);
}

/* ---- Actions: Section Reset, Batch Apply, Export (+ Cancel) ---- */

function resetSection(groupName) {
  const p = store.activePhoto();
  if (!p) return;
  const def = store.state.defaultEdits;
  if (groupName === "light") {
    for (const k of ["exposure_ev", "contrast", "highlights", "shadows", "whites", "blacks"]) p.state.edits[k] = def[k];
    p.state.edits.curve_points = cloneObj(DEFAULT_CURVE);
    p.state.edits.curve_points_r = cloneObj(DEFAULT_CURVE);
    p.state.edits.curve_points_g = cloneObj(DEFAULT_CURVE);
    p.state.edits.curve_points_b = cloneObj(DEFAULT_CURVE);
  } else if (groupName === "color") {
    for (const k of ["wb_temp_k", "wb_tint", "vibrance", "saturation"]) p.state.edits[k] = def[k];
  } else if (groupName === "effects") {
    for (const k of ["clarity", "dehaze", "vignette", "vignette_midpoint"]) p.state.edits[k] = def[k];
  } else if (groupName === "border") {
    p.state.edits.border_width_pct = 0;
    for (const k of BORDER_SIDE_KEYS) p.state.edits[k] = 0;
    p.state.edits.border_linked = true;
    p.state.edits.border_color = "#ffffff";
    p.state.edits.border_stamp_enabled = false;
    p.state.edits.border_stamp_timestamp = true;
    p.state.edits.border_stamp_location = false;
    p.state.edits.border_stamp_camera = false;
    p.state.edits.border_stamp_emulsion = false;
    p.state.edits.border_stamp_filename = false;
    p.state.edits.border_stamp_custom = "";
    p.state.edits.border_stamp_position = "bottom_center";
    p.state.edits.border_stamp_size = 100;
    p.state.edits.border_stamp_color = "";
    p.state.edits.border_stamp_font = "mono";
    p.state.edits.border_stamp_date_format = "d_month_yyyy";
    p.state.edits.border_stamp_style = "regular";
    p.state.edits.border_stamp_tracking = 2;
    syncBorderControls(p.state.edits);
    applyBorderPreview(p.state.edits, p);
  } else if (groupName === "detail") {
    for (const k of ["sharpening", "chroma_nr", "luma_nr"]) p.state.edits[k] = def[k];
  } else if (groupName === "hsl") {
    if (def.hsl) p.state.edits.hsl = cloneObj(def.hsl);
  } else if (groupName === "grading") {
    for (const k of ["grade_shadows_hue", "grade_shadows_sat", "grade_shadows_lum", "grade_midtones_hue", "grade_midtones_sat", "grade_midtones_lum", "grade_highlights_hue", "grade_highlights_sat", "grade_highlights_lum", "grade_balance", "grade_blending"]) p.state.edits[k] = def[k];
  } else if (groupName === "optics") {
    const stock = store.stockById(p.state.edits.stock_id);
    const isBase = p.state.edits.film_mode === "film_base";
    for (const k of ["bloom", "bloom_radius"]) p.state.edits[k] = def[k];
    if (isBase) {
      p.state.edits.bloom = 0;
      p.state.edits.halation = 0;
    } else {
      p.state.edits.halation = stock ? stock.default_halation : def.halation;
      p.state.edits.halation_threshold = stock ? stock.default_halation_thresh : def.halation_threshold;
      p.state.edits.halation_spread = stock ? stock.default_halation_spread : def.halation_spread;
    }
  } else if (groupName === "grain") {
    p.state.edits.grain_density = def.grain_density ?? 0;
    p.state.edits.grain_size = def.grain_size ?? 35;
    p.state.edits.grain_roughness = def.grain_roughness ?? 50;
    p.state.edits.grain_curve = cloneObj(DEFAULT_GRAIN_CURVE);
  } else if (groupName === "crop") {
    for (const k of ["rotate_deg", "rotate_90", "flip_h", "crop_x", "crop_y", "crop_w", "crop_h", "crop_aspect"]) p.state.edits[k] = def[k];
    invalidatePhotoGeometryUrls(p);
    if (cropMode) {
      tempCrop = { x: 0, y: 0, w: 1, h: 1 };
      tempAspect = "free";
      committedRotateDeg = 0;
      tempRotateDeg = 0;
      syncCropAspectButtons("free");
      renderCropBox();
      syncStraightenUI();
    }
  }
  syncAllDevelopControls(p);
  store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId(`rst_${groupName}`), commitGesture: true });
}

function stopExportPoll() {
  if (exportPollTimer !== null) {
    clearTimeout(exportPollTimer);
    exportPollTimer = null;
  }
}

function syncExportMetadataHint() {
  if (!els.expMetaHint) return;
  const s = store.state.settings;
  const parts = [];
  if (s.export_meta_camera !== false) parts.push("Camera");
  if (s.export_meta_exposure !== false) parts.push("Exposure");
  if (s.export_meta_location !== false) parts.push("Location (GPS)");
  if (s.export_meta_software !== false) parts.push("BromideLab tag");
  els.expMetaHint.textContent = parts.length ? parts.join(", ") : "All metadata categories disabled in Settings";
}

function formatEta(done, total) {
  if (!exportStartedAtMs || done <= 0 || done >= total) return "";
  const elapsedMs = Date.now() - exportStartedAtMs;
  if (elapsedMs < 300) return "";
  const avgMs = elapsedMs / done;
  const remSec = Math.max(1, Math.round((avgMs * (total - done)) / 1000));
  if (remSec < 60) return `~${remSec}s left`;
  const m = Math.floor(remSec / 60);
  const s = remSec % 60;
  return `~${m}m ${s}s left`;
}

function updateExportUI({ done = 0, total = 1, status = "running", message = "" }) {
  els.expProgressWrap.hidden = false;
  els.expProgress.max = Math.max(1, total);
  els.expProgress.value = Math.min(total, done);
  const running = status === "running" || status === "queued" || status === "pending";
  els.cancelExportBtn.hidden = !running;
  const targetCount = els.expScope ? resolveExportTargets(els.expScope.value).length : 0;
  els.runExportBtn.disabled = running || targetCount === 0;
  if (!running && els.expCloseConfirm) els.expCloseConfirm.hidden = true;
  if (els.expRevealBtn) els.expRevealBtn.hidden = !(status === "done" && lastExportDir);
  if (running && done > exportLastDone) exportLastDone = done;
  const eta = running ? formatEta(done, total) : "";
  const baseMsg = message || (status === "done" ? `Finished: ${done} / ${total} exported` : `${done} / ${total}`);
  els.expStatusText.textContent = eta ? `${baseMsg} · ${eta}` : baseMsg;
  if (!running) {
    store.state.activeExportId = null;
    exportStartedAtMs = 0;
    exportLastDone = 0;
    stopExportPoll();
    const idleMsg = status === "done" ? `Exported ${done}` : "Export stopped";
    store.clearFgBusy("export", idleMsg);
    if (status === "done") {
      showToast(`Export finished (${done} / ${total})`, 3200);
      logActivityEvent("info", "Export finished", `${done} / ${total} saved to ${lastExportDir || "output folder"}`);
    } else if (status === "failed") {
      logActivityEvent("error", "Export failed", baseMsg);
    }
  }
}

async function pollExportFallback(exportId) {
  stopExportPoll();
  if (!exportId || store.state.activeExportId !== exportId) return;
  try {
    const info = await api.getExportStatus(exportId);
    if (info && store.state.activeExportId === exportId) {
      const done = Number(info.done ?? info.completed ?? 0);
      const total = Number(info.total ?? 1);
      const status = info.status || "running";
      updateExportUI({
        done,
        total,
        status,
        message: info.message || (status === "done" ? `Exported ${done} / ${total}` : `Exporting ${done} / ${total}…`),
      });
      if (status === "done" || status === "cancelled" || status === "failed") {
        return;
      }
    }
  } catch {
    // Wait for SSE or next fallback tick
  }
  exportPollTimer = setTimeout(() => void pollExportFallback(exportId), 2200);
}

async function startExportFlow() {
  const scope = els.expScope.value;
  const targets = resolveExportTargets(scope);
  if (!targets.length) {
    els.expProgressWrap.hidden = false;
    els.cancelExportBtn.hidden = true;
    els.expStatusText.textContent = "No photos selected for export.";
    syncExportMarksUI();
    return;
  }

  // Strictly fence export behind flushed in-flight HTTP edits!
  if (cropMode) exitCropMode(true);
  els.runExportBtn.disabled = true;
  store.setFgBusy("export", "Flushing edits…");
  const minSeq = await store.flushPendingEdits();

  try {
    const maxEdgeVal = els.expMaxEdge.value ? Number(els.expMaxEdge.value) : null;
    const includeMeta = els.expIncludeMetadata ? Boolean(els.expIncludeMetadata.checked) : true;
    const chosenOutDir = els.expOutDir.value.trim() || null;
    lastExportDir = chosenOutDir || store.state.exportDir || "";
    exportStartedAtMs = Date.now();
    exportLastDone = 0;
    const resp = await api.startExport({
      photo_ids: targets.map((p) => p.photo_id),
      format: els.expFormat.value,
      quality: Number(els.expQuality.value),
      max_edge: maxEdgeVal,
      out_dir: chosenOutDir,
      overwrite: els.expOverwrite ? Boolean(els.expOverwrite.checked) : false,
      color_space: els.expColorSpace ? els.expColorSpace.value : "srgb",
      include_metadata: includeMeta,
      metadata_options: {
        include_metadata: includeMeta,
        include_camera: els.expMetaCamera ? Boolean(els.expMetaCamera.checked) : true,
        include_exposure: els.expMetaExposure ? Boolean(els.expMetaExposure.checked) : true,
        include_location: els.expMetaLocation ? Boolean(els.expMetaLocation.checked) : true,
        include_software: els.expMetaSoftware ? Boolean(els.expMetaSoftware.checked) : true,
      },
      session_token: store.state.sessionToken,
      min_client_seq: minSeq,
    });
    const exportId = resp?.export_id;
    const skippedN = Number(resp?.skipped_up_to_date || 0);
    if (resp?.status === "done" && Number(resp?.total || 0) === 0 && skippedN > 0) {
      store.state.activeExportId = null;
      store.clearFgBusy("export");
      els.runExportBtn.disabled = false;
      els.cancelExportBtn.hidden = true;
      els.expProgressWrap.hidden = false;
      els.expProgress.max = 1;
      els.expProgress.value = 1;
      els.expStatusText.textContent = `All ${skippedN} selected export${skippedN === 1 ? "" : "s"} already up to date.`;
      if (els.expRevealBtn) els.expRevealBtn.hidden = !lastExportDir;
      syncExportMarksUI();
      return;
    }
    const alreadyDone = Boolean(exportId && finishedExportIds.has(exportId));
    if (!alreadyDone) {
      store.state.activeExportId = exportId || null;
      const skipSuffix = skippedN > 0 ? ` (${skippedN} up to date skipped)` : "";
      store.setFgBusy("export", `Exporting 0 / ${resp?.total || targets.length}…`);
      updateExportUI({ done: 0, total: resp?.total || targets.length, status: "running", message: `Exporting 0 / ${resp?.total || targets.length}…${skipSuffix}` });
      if (exportId) {
        exportPollTimer = setTimeout(() => void pollExportFallback(exportId), 2200);
      }
    }
  } catch (err) {
    els.runExportBtn.disabled = false;
    els.cancelExportBtn.hidden = true;
    store.clearFgBusy("export");
    els.expProgressWrap.hidden = false;
    els.expStatusText.textContent = err.message || "Export failed.";
    if (err.isConflict) showSessionConflict(err.message);
  }
}

async function cancelActiveExport() {
  const exportId = store.state.activeExportId;
  if (!exportId) return;
  els.cancelExportBtn.disabled = true;
  try {
    await api.cancelExport(exportId);
    updateExportUI({ done: Number(els.expProgress.value || 0), total: Number(els.expProgress.max || 1), status: "cancelled", message: "Export cancelled" });
  } catch (err) {
    showNoticeModal("Cancel Export Failed", err.message, "danger");
  } finally {
    els.cancelExportBtn.disabled = false;
  }
}

/* ---- Project Opening ---- */

async function openProjectByPath(folderPath) {
  const clean = String(folderPath || "").trim();
  if (!clean) return;
  const reqSeq = ++openProjectSeq;
  store.setFgBusy("project-open", "Opening project…");
  try {
    // Flush any pending edits in the previous project BEFORE switching!
    if (cropMode) exitCropMode(true);
    await store.flushPendingEdits();
    const opened = await api.openProject(clean, store.state.sessionToken, { initialLimit: 120 });
    if (reqSeq !== openProjectSeq) return;
    stopExportPoll();
    expOutDirDirty = false;
    lastExportDir = "";
    if (els.runExportBtn) els.runExportBtn.disabled = false;
    if (els.cancelExportBtn) els.cancelExportBtn.hidden = true;
    store.resetProjectRuntimeState();
    libraryView?.resetViewState?.();
    qualityReqGen += 1;
    if (qualityInfoAbort) {
      try { qualityInfoAbort.abort(); } catch {}
      qualityInfoAbort = null;
    }
    if (stripWarmAbort) {
      try { stripWarmAbort.abort(); } catch {}
      stripWarmAbort = null;
    }
    stripLastWarmSig = "";
    lastStageEditDims = null;
    wasZoomedForTiles = false;
    lastTileRepositionSig = "";
    invalidateStageFitCache();
    tileBoxes.clear();
    stripThumbRetries.clear();
    cancelActivePhotoWarm();
    clearRoiOverlay();
    clearImg(els.stageEditImg);
    clearImg(els.stageOrigImg);
    clearImg(els.sideEditImg);
    clearImg(els.sideOrigImg);
    mediaCache.clearAll();
    editedPrefetchInFlight.clear();
    await loadWorkspaceData({
      initialPhotos: Array.isArray(opened?.photos) ? opened.photos : null,
      initialTotalCount: Number.isFinite(opened?.count) ? Number(opened.count) : null,
    });
    hideSessionConflict();
  } catch (err) {
    if (err.isConflict) showSessionConflict(err.message);
    else showNoticeModal("Open Project Failed", err.message || "Could not open folder.", "danger");
  } finally {
    store.clearFgBusy("project-open");
  }
}

async function browseNewProjectFolder() {
  try {
    let folderPath = null;
    if (window.bromideDesktop?.pickFolder) {
      const pick = await window.bromideDesktop.pickFolder();
      if (!pick || pick.cancelled) return;
      folderPath = pick.folderPath || pick.folder_path || null;
    } else {
      const pick = await api.pickFolder(false, store.state.sessionToken);
      if (!pick || pick.cancelled) return;
      folderPath = pick.folder_path || pick.folderPath || null;
    }
    if (!folderPath) return;
    setWorkspaceMode("library");
    await openProjectByPath(folderPath);
  } catch (err) {
    showNoticeModal("Folder Picker Failed", err.message || "Folder picker failed.", "danger");
  }
}

/* ---- SSE Wiring (Strictly 1 Connection) ---- */

function reconcileActiveExport(snapshotExports) {
  if (!Array.isArray(snapshotExports)) return;
  if (store.state.activeExportId) {
    const stillRunning = snapshotExports.some((e) => e && e.export_id === store.state.activeExportId);
    if (!stillRunning) {
      store.state.activeExportId = null;
      stopExportPoll();
      store.clearFgBusy("export");
      if (els.runExportBtn) els.runExportBtn.disabled = false;
      if (els.cancelExportBtn) els.cancelExportBtn.hidden = true;
    }
  }
}

function bindSseHandlers() {
  events.on("snapshot_resync", (data) => {
    reconcileActiveExport(data?.exports);
    if (suppressNextSnapshotReload) {
      suppressNextSnapshotReload = false;
      return;
    }
    const isBusy = store.state.fgTasks.size > 0 || store.state.activeRenderJobId !== null;
    if (waitingInitialSseResync) {
      waitingInitialSseResync = false;
      const sameBoot = Boolean(data?.boot_id && lastLoadedBootId && data.boot_id === lastLoadedBootId);
      const sameProject = !data?.project_id || data.project_id === store.state.projectId;
      if (sameBoot && sameProject) {
        if (!isBusy) store.clearStuckLoaders("Ready");
        return;
      }
    }
    if (!isBusy) store.clearStuckLoaders("Ready");
    void loadWorkspaceData({ preserveActive: true, keepProjectDialog: true });
  });

  events.on("render_progress", (data) => {
    if (data.kind === "tile" || data.kind === "roi" || data.kind === "warm_base") return;
    const lane = data.lane;
    const isActiveJob = Boolean(
      (data.job_id && data.job_id === store.state.activeRenderJobId) ||
      (!store.state.activeRenderJobId && lane === "interactive")
    );
    const label = data.message || (isActiveJob ? "Rendering…" : "Preparing previews…");
    if (isActiveJob) store.setFgBusy("render", label);
    else if (lane) store.setBgBusy(`bg_${lane}`, label);
  });

  events.on("render_done", (data) => {
    if (data.kind === "tile" || data.kind === "roi" || data.kind === "warm_base") return;
    if (data.job_id) store.recordFinishedRenderJob(data.job_id);
    const photoId = data.photo_id;
    const p = store.photoById(photoId);
    const KIND_URL_MAP = {
      switching_preview: "switching",
      preview: "edited",
      preview_uncropped: "edited_uncropped",
      original_preview: "original",
    };
    const urlKey = KIND_URL_MAP[data.kind] || data.kind;
    const urls = data.urls || (data.cache_key && urlKey ? { [urlKey]: api.mediaUrl(data.cache_key) } : null);
    const prevPhotoRev = Number.isFinite(p?.photo_rev) ? p.photo_rev : null;
    const cls = classifyRenderDoneEvent(data, {
      activePhotoId: store.state.activePhotoId,
      activePhotoRev: prevPhotoRev,
      activeRenderJobId: store.state.activeRenderJobId,
      cropMode,
    });
    const doneActionSeq = store.getActionSeq();
    let deferredRenderClear = false;

    if (p) {
      const applied = store.applyPhotoRevUpdate(photoId, {
        photoRev: Number.isFinite(data.photo_rev) ? data.photo_rev : null,
        urls,
        ...(data.quarantined === false ? { quarantined: false, error: null } : {}),
      });
      if (!applied || cls.isStaleRev) return;
      if (data.telemetry) {
        p.telemetry = data.telemetry;
        p.cached = true;
      }
      if (data.kind === "thumb" || urls?.thumb) {
        updateFilmstripCard(p);
        if (workspaceMode === "library") libraryView?.updateThumbForPhoto?.(p.photo_id);
      }
      libraryView?.onRenderDone?.({
        photo_id: photoId,
        job_id: data.job_id || null,
        kind: data.kind,
        url: urls?.edited || "",
      });
      if (photoId === store.state.activePhotoId) {
        if (data.telemetry) {
          applyExifStrip(p);
          if (!store.hasPendingEdits(photoId)) {
            scheduleActivePhotoWarm(p, { tilesOnly: true });
          }
        }
        if (data.kind === "original_preview") {
          const wantUncropped = Boolean(cropMode);
          const origUrl = api.resolvePhotoUrl(p, "original", {
            match: !wantUncropped,
            uncropped: wantUncropped,
            prefetch: false,
          });
          if (origUrl) {
            preloadAndSwap(els.stageOrigImg, origUrl, {
              photoId: p.photo_id,
              onDone: () => {
                if (beforeHeld && !cropMode && store.activePhoto()?.photo_id === p.photo_id) {
                  els.compareFrame.classList.add("is-before-held");
                  els.beforeBadge.hidden = false;
                }
              },
            });
            if (viewMode === "side") preloadAndSwap(els.sideOrigImg, origUrl, { photoId: p.photo_id });
          }
        } else if (data.kind === "switching_preview") {
          if (!isFinalMediaUrl(p.urls?.edited)) {
            refreshStageSources(p, cropMode);
          }
        } else if (cls.isPreviewKind) {
          if (cls.shouldDeferClearForPaint) {
            deferredRenderClear = true;
            if (cls.exactJobMatch) store.state.activeRenderJobId = null;
            store.beginActionWork("paint", doneActionSeq);
            let renderCleared = false;
            const clearRender = () => {
              if (renderCleared) return;
              renderCleared = true;
              if (store.hasPendingEdits(photoId)) {
                store.endActionWork("paint", doneActionSeq);
                return;
              }
              if (doneActionSeq === store.getActionSeq()) {
                store.endActionWork("paint", doneActionSeq);
                store.endActionWork("render", doneActionSeq);
                if (!store.state.activeRenderJobId) store.clearFgBusy("render");
              }
              if (cls.shouldClearPhotoLoad) {
                store.clearFgBusy("photo-load");
                store.endActionWork("photo-load", doneActionSeq);
              }
            };
            refreshStageSources(p, cropMode, {
              onEditReady: (isFinal) => {
                if (isFinal) clearRender();
              },
              onEditSettled: (didSwap, reason, isFinal) => {
                if ((didSwap && isFinal) || reason === "error") clearRender();
              },
            });
          } else if (cls.shouldClearPhotoLoad) {
            refreshStageSources(p, cropMode, {
              onEditReady: (isFinal) => {
                if (isFinal && !store.hasPendingEdits(photoId) && !store.state.activeRenderJobId) {
                  store.clearFgBusy("photo-load");
                  store.endActionWork("photo-load");
                }
              },
              onEditSettled: (didSwap, _reason, isFinal) => {
                if (didSwap && isFinal && !store.hasPendingEdits(photoId) && !store.state.activeRenderJobId) {
                  store.clearFgBusy("photo-load");
                  store.endActionWork("photo-load");
                }
              },
            });
          }
        }
      }
    }
    if (cls.shouldClearRenderJob && !deferredRenderClear) {
      if (cls.exactJobMatch) store.state.activeRenderJobId = null;
      store.endActionWork("render", doneActionSeq);
      store.clearFgBusy("render");
    } else if (!cls.isActiveJob && data.lane && data.lane !== "interactive") {
      store.clearBgBusy(`bg_${data.lane}`);
    }
  });

  events.on("job_cancelled", (data) => {
    if (data.kind === "tile" || data.kind === "roi" || data.kind === "warm_base") return;
    if (data.job_id) store.recordFinishedRenderJob(data.job_id);
    const matchesCurrent = Boolean(data.job_id && data.job_id === store.state.activeRenderJobId);
    if (matchesCurrent) {
      store.state.activeRenderJobId = null;
      store.endActionWork("render");
      store.clearFgBusy("render");
    } else if (data.lane && data.lane !== "interactive") {
      store.clearBgBusy(`bg_${data.lane}`);
    }
  });

  events.on("job_failed", (data) => {
    if (data.kind === "tile" || data.kind === "roi" || data.kind === "warm_base") return;
    if (data.job_id) store.recordFinishedRenderJob(data.job_id);
    const matchesCurrent = Boolean(
      (data.job_id && data.job_id === store.state.activeRenderJobId) ||
      (!store.state.activeRenderJobId && data.lane === "interactive")
    );
    if (matchesCurrent) {
      if (data.job_id && data.job_id === store.state.activeRenderJobId) store.state.activeRenderJobId = null;
      store.cancelAction();
      store.clearFgBusy("photo-load");
      store.endActionWork("photo-load");
      store.clearFgBusy("render", "Render failed");
      if (data.error) showNoticeModal("Render Error", data.error, "danger");
    } else if (data.lane && data.lane !== "interactive") {
      store.clearBgBusy(`bg_${data.lane}`);
    }
  });

  events.on("export_progress", (data) => {
    if (store.state.activeExportId && data.export_id && data.export_id !== store.state.activeExportId) return;
    const done = Number(data.done ?? data.completed ?? 0);
    const total = Number(data.total ?? 1);
    updateExportUI({ done, total, status: "running", message: data.message || `Exporting ${done} / ${total}…` });
  });

  events.on("meta_index_progress", (data) => {
    libraryView?.applyMetaProgress(data);
  });

  events.on("export_done", (data) => {
    if (data.export_id) {
      finishedExportIds.add(data.export_id);
      if (finishedExportIds.size > 64) {
        const oldest = finishedExportIds.values().next().value;
        if (oldest) finishedExportIds.delete(oldest);
      }
    }
    if (store.state.activeExportId && data.export_id && data.export_id !== store.state.activeExportId) return;
    const done = Number(data.done ?? data.completed ?? 0);
    const total = Number(data.total ?? done ?? 1);
    const status = data.status || (data.cancelled ? "cancelled" : data.error ? "failed" : "done");
    updateExportUI({
      done,
      total,
      status,
      message: data.message || (status === "done" ? `Exported ${done} / ${total}` : status === "cancelled" ? "Export cancelled" : `Failed: ${data.error || "error"}`),
    });
    if (status === "failed") showNoticeModal("Export Failed", data.error || "Unknown error", "danger");
    // Refresh badges for exported JPG markers
    const reqPid = store.state.projectId;
    void api.getPhotos().then((list) => {
      if (!Array.isArray(list) || store.state.projectId !== reqPid) return;
      for (const item of list) {
        const local = store.photoById(item.photo_id);
        if (local && item.state) {
          if (Number.isFinite(item.photo_rev) && item.photo_rev < (local.photo_rev || 0)) continue;
          local.state.exported_file = item.state.exported_file;
          if (Array.isArray(item.state.exports)) local.state.exports = item.state.exports;
          if (item.export_status) local.export_status = item.export_status;
          if (item.state.cull_status) local.state.cull_status = item.state.cull_status;
          local.state.marked_for_export = Boolean(item.state.marked_for_export);
          updateFilmstripCard(local);
        }
      }
      syncModeBadges();
      if (workspaceMode === "library") libraryView?.render();
      void libraryView?.refreshProjects();
    }).catch(() => {});
  });

  events.on("backpressure", (data) => {
    setBackpressure(Boolean(data.active ?? data.paused), data.message || "Queue busy · coalescing");
  });

  events.on("worker_recovered", (data) => {
    store.clearStuckLoaders("Engine recovered · Ready");
    setBackpressure(false);
    cancelActivePhotoWarm();
    const p = store.activePhoto();
    if (p) {
      refreshStageSources(p, cropMode);
      scheduleActivePhotoWarm(p);
    }
  });

  events.on("photo_quarantined", (data) => {
    const reason = data.error || data.reason || "Decode failed";
    const p = store.photoById(data.photo_id);
    if (p) {
      store.applyPhotoRevUpdate(p.photo_id, { quarantined: true, error: reason });
      updateFilmstripCard(p);
      if (p.photo_id === store.state.activePhotoId) {
        store.clearFgBusy("photo-load");
        applyExifStrip(p);
      }
      if (workspaceMode === "library") libraryView?.syncCullUI?.();
    }
    const name = data.name || p?.name || "photo";
    logActivityEvent("warn", "Photo Quarantined", `${name}: ${reason}`);
    showToast(`Quarantined ${name}: ${reason}`, 3200);
  });

  events.on("session_revoked", (data) => {
    showSessionConflict(data.message || "Another window took over this project. Edits are paused.");
  });

  events.on("_closed_204", () => {
    store.clearBgBusy("bg_prep");
    store.clearBgBusy("bg_thumb");
    if (probingSseClose) return;
    probingSseClose = true;
    void (async () => {
      try {
        const health = await api.getHealth();
        try {
          const claim = await api.claimSession({
            session_token: store.state.sessionToken,
            project_id: store.state.projectId || undefined,
            force: false,
          });
          if (claim?.session_token) {
            store.state.sessionToken = claim.session_token;
            try { sessionStorage.setItem(SESSION_TOKEN_STORAGE_KEY, claim.session_token); } catch {}
          }
          if (health?.boot_id) store.state.bootId = health.boot_id;
          events.scheduleReconnect(store.state.sessionToken, store.state.bootId);
        } catch (err) {
          if (err && err.isConflict) {
            showSessionConflict(err.message || "Another window took over this project. Edits are paused.");
          } else {
            events.scheduleReconnect(store.state.sessionToken, store.state.bootId);
          }
        }
      } catch {
        // Server likely restarting: retry with bounded backoff.
        events.scheduleReconnect(store.state.sessionToken, store.state.bootId);
      } finally {
        probingSseClose = false;
      }
    })();
  });
}

/* ---- Library / Develop Workspace Mode ---- */

let workspaceMode = "library";
let libraryView = null;

function photoCullStatus(p) {
  return p?.state?.cull_status || "unflagged";
}

function getDevelopPhotos() {
  return store.state.photos.filter((p) => photoCullStatus(p) === "picked");
}

function ensureStripPickBtn() {
  if (!els.stripScopeBar) return null;
  let btn = document.getElementById("stripPickActiveBtn");
  if (!btn) {
    btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-xs";
    btn.id = "stripPickActiveBtn";
    btn.textContent = "Pick";
    btn.title = "Pick this photo for Developer filmstrip";
    btn.hidden = true;
    btn.addEventListener("click", () => void pickActiveDevelopPhoto());
    els.stripScopeBar.insertBefore(btn, els.stripEditPicksBtn || null);
  }
  return btn;
}

async function pickActiveDevelopPhoto() {
  const p = store.activePhoto();
  if (!p || photoCullStatus(p) === "picked") return;
  const btn = ensureStripPickBtn();
  if (btn) btn.disabled = true;
  try {
    const resp = await api.batchCull("picked", [p.photo_id], store.state.sessionToken);
    if (Array.isArray(resp?.updated)) {
      for (const u of resp.updated) {
        const item = store.photoById(u.photo_id);
        if (item?.state && u.state) {
          item.state.cull_status = u.state.cull_status;
          if (Number.isFinite(u.photo_rev) && u.photo_rev >= (item.photo_rev || 0)) {
            item.photo_rev = u.photo_rev;
          }
          knownCullById.set(u.photo_id, u.state.cull_status);
        }
      }
    } else if (p.state) {
      p.state.cull_status = "picked";
      knownCullById.set(p.photo_id, "picked");
    }
    if (resp?.cull_history) store.setCullHistory(resp.cull_history);
    if (resp?.tally) store.state.tally = resp.tally;
    syncModeBadges();
    syncUndoButtons();
    renderFilmstrip();
    scrollFilmstripToPhoto(p.photo_id);
    libraryView?.syncCullUI?.();
    void libraryView?.refreshProjects?.();
    const isMac = Boolean(window.bromideDesktop?.isMac ?? /Mac OS X|Macintosh/i.test(navigator.userAgent));
    showToast(`Picked 1 · ${formatCombo(shortcutMap.undo || "Mod+Z", isMac)} to undo`);
  } catch (err) {
    showNoticeModal("Pick Failed", err.message, "danger");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function syncModeBadges() {
  const photos = store.state.photos;
  const hasPhotos = store.state.hasActiveProject && photos.length > 0;
  const pickedCount = photos.filter((p) => photoCullStatus(p) === "picked").length;
  const inLib = workspaceMode === "library";
  if (els.pickedModeCnt) {
    els.pickedModeCnt.textContent = pickedCount > 0 ? `(${pickedCount})` : "";
  }
  if (els.stripScopeBar) {
    els.stripScopeBar.hidden = photos.length === 0;
  }
  const active = store.activePhoto();
  const isUnpickedPreview = !inLib && Boolean(active) && photoCullStatus(active) !== "picked";
  const pickBtn = ensureStripPickBtn();
  if (pickBtn) pickBtn.hidden = !isUnpickedPreview;
  if (els.stripScopeLabel) {
    if (isUnpickedPreview) {
      els.stripScopeLabel.textContent = isStripVertical() ? "Unpicked" : "Unpicked preview";
      els.stripScopeLabel.title = `Active photo is not picked in Library (${pickedCount} picked)`;
    } else {
      els.stripScopeLabel.textContent = `${pickedCount} picked`;
      els.stripScopeLabel.title = "";
    }
  }
  syncStripScopeButtonText();
  for (const el of document.querySelectorAll("[data-dev-only]")) {
    el.hidden = inLib;
  }
  if (els.resetAllBtn) {
    els.resetAllBtn.disabled = !hasPhotos || inLib;
    els.resetAllBtn.title = inLib ? "Switch to Developer to reset all photos" : "Reset all photos in this folder";
  }
  if (els.openExportBtn) els.openExportBtn.disabled = !hasPhotos;
  if (els.copyEditsBtn) {
    els.copyEditsBtn.disabled = !hasPhotos || inLib;
    els.copyEditsBtn.title = inLib ? "Switch to Developer to copy edits" : "Choose settings to copy";
  }
  if (els.pasteEditsBtn) {
    els.pasteEditsBtn.disabled = !hasPhotos || inLib || !store.state.clipboardEdits;
    els.pasteEditsBtn.title = inLib ? "Switch to Developer to paste edits" : "Paste selected developer settings";
  }
  if (els.syncAllBtn) {
    els.syncAllBtn.disabled = !hasPhotos || inLib;
    els.syncAllBtn.title = inLib ? "Switch to Developer to sync edits" : "Choose settings to sync across all photos";
  }
}

function setWorkspaceMode(next, targetPhotoId = null, { skipRefresh = false } = {}) {
  const mode = next === "develop" ? "develop" : "library";
  if (cropMode && mode === "library") exitCropMode(true);
  workspaceMode = mode;
  if (els.libraryRoot) els.libraryRoot.hidden = mode !== "library";
  if (els.workspace) els.workspace.hidden = mode !== "develop";
  if (els.modeLibraryBtn) {
    els.modeLibraryBtn.classList.toggle("active", mode === "library");
    els.modeLibraryBtn.setAttribute("aria-pressed", mode === "library" ? "true" : "false");
  }
  if (els.modeDevelopBtn) {
    els.modeDevelopBtn.classList.toggle("active", mode === "develop");
    els.modeDevelopBtn.setAttribute("aria-pressed", mode === "develop" ? "true" : "false");
  }
  syncModeBadges();
  syncUndoButtons();
  if (mode === "library") {
    if (!skipRefresh) {
      libraryView?.flushIfDirty?.();
      libraryView?.render();
      void libraryView?.refreshProjects();
    }
    return;
  }
  invalidateStageFitCache();
  renderFilmstrip();
  const devList = getDevelopPhotos();
  if (!targetPhotoId && devList.length === 0 && store.state.hasActiveProject && store.state.photos.length > 0) {
    syncEmptyWorkspace();
    els.emptyStage.hidden = false;
    if (els.stagePan) els.stagePan.hidden = true;
    if (els.exifBar) els.exifBar.hidden = true;
    els.emptyStageTitle.textContent = "No Photos Picked";
    els.emptyStageSub.textContent = "Pick photos in Library to open in Developer.";
    if (els.emptyOpenProjectBtn) {
      els.emptyOpenProjectBtn.textContent = "Open Library";
      els.emptyOpenProjectBtn.dataset.mode = "library";
    }
    return;
  }
  syncEmptyWorkspace();
  const chosen =
    targetPhotoId ||
    (devList.some((p) => p.photo_id === store.state.activePhotoId)
      ? store.state.activePhotoId
      : devList[0]?.photo_id || store.state.activePhotoId);
  if (chosen) {
    const curImgSrc = els.stageEditImg?.getAttribute("src") || "";
    const curImgPhoto = els.stageEditImg?.dataset?.photoId || "";
    if (chosen !== store.state.activePhotoId || curImgPhoto !== chosen || !curImgSrc) {
      selectPhoto(chosen);
    } else {
      clampPan();
      applyZoomTransform({ refresh: false });
      const activeP = store.photoById(chosen);
      if (activeP) {
        applyBorderPreview(activeP.state?.edits, activeP);
        if (els.stageEditImg?.complete && els.stageEditImg.naturalWidth > 0) {
          computeAndDrawHistogram(els.stageEditImg);
        }
      }
      scrollFilmstripToPhoto(chosen);
    }
  }
}

/* ---- Workspace Loading & Boot ---- */

function syncEmptyWorkspace() {
  const has = store.state.hasActiveProject && store.state.photos.length > 0;
  els.emptyStage.hidden = has;
  if (els.stagePan) els.stagePan.hidden = !has;
  if (els.exifBar) els.exifBar.hidden = !has;
  if (!has) {
    if (cropMode) exitCropMode(false);
    clearImg(els.stageOrigImg);
    clearImg(els.stageEditImg);
    clearImg(els.sideOrigImg);
    clearImg(els.sideEditImg);
    clearRoiOverlay();
    if (els.histCanvas) {
      const hCtx = els.histCanvas.getContext("2d");
      hCtx?.clearRect(0, 0, els.histCanvas.width, els.histCanvas.height);
    }
    store.clearFgBusy("photo-load");
  }
  if (!store.state.hasActiveProject) {
    els.emptyStageTitle.textContent = "No Project Open";
    els.emptyStageSub.textContent = "Every folder of images is a self-contained BromideLab project.";
    if (els.emptyOpenProjectBtn) {
      els.emptyOpenProjectBtn.textContent = "Select Project…";
      delete els.emptyOpenProjectBtn.dataset.mode;
    }
    els.folderLabel.textContent = "No project";
    els.folderLabel.title = "No active project";
  } else if (store.state.photos.length === 0) {
    els.emptyStageTitle.textContent = "Empty Folder";
    els.emptyStageSub.textContent = "No supported RAW or image files were found in this project folder.";
    if (els.emptyOpenProjectBtn) {
      els.emptyOpenProjectBtn.textContent = "Select Project…";
      delete els.emptyOpenProjectBtn.dataset.mode;
    }
    els.folderLabel.textContent = store.state.projectName || "Project";
    els.folderLabel.title = store.state.rawDir || "";
  } else {
    els.folderLabel.textContent = store.state.projectName || "Project";
    els.folderLabel.title = store.state.rawDir || "";
  }
}

let bgPhotosAbort = null;
function cancelBgPhotosLoad() {
  if (bgPhotosAbort) {
    try { bgPhotosAbort.abort(); } catch {}
    bgPhotosAbort = null;
  }
  store.clearBgBusy("photos_load");
}

async function loadRemainingPhotosBg(myLoadGen, startOffset, totalCount) {
  cancelBgPhotosLoad();
  const ctrl = new AbortController();
  bgPhotosAbort = ctrl;
  const CHUNK = 500;
  let offset = startOffset;
  try {
    while (offset < totalCount) {
      if (myLoadGen !== workspaceLoadGen || ctrl.signal.aborted) return;
      store.setBgBusy("photos_load", `Loading ${store.state.photos.length}/${totalCount}…`);
      const page = await api.getPhotosPage(offset, CHUNK, ctrl.signal);
      if (myLoadGen !== workspaceLoadGen || ctrl.signal.aborted) return;
      const rows = page.photos || [];
      if (!rows.length) break;
      const existing = new Set(store.state.photos.map((x) => x.photo_id));
      const added = [];
      for (const r of rows) {
        if (r && r.photo_id && !existing.has(r.photo_id)) {
          existing.add(r.photo_id);
          added.push(r);
          store.setUndoMeta(r.photo_id, r.can_undo, r.can_redo, r.undo_label, r.redo_label);
        }
      }
      if (added.length) {
        store.state.photos = store.state.photos.concat(added);
        syncKnownCullMap(added);
      }
      offset += rows.length;
      if (Number.isFinite(page.total) && page.total > totalCount) totalCount = page.total;
      syncModeBadges();
      if (workspaceMode === "develop") renderFilmstrip();
      else libraryView?.refreshAfterAppend?.();
    }
    if (myLoadGen !== workspaceLoadGen || ctrl.signal.aborted) return;
    store.state.photosComplete = true;
    syncModeBadges();
    if (workspaceMode === "develop") renderFilmstrip();
    else libraryView?.render?.({ forceFilters: true });
  } catch (err) {
    if (err?.name !== "AbortError" && myLoadGen === workspaceLoadGen) {
      store.state.photosComplete = true;
    }
  } finally {
    if (bgPhotosAbort === ctrl) bgPhotosAbort = null;
    if (myLoadGen === workspaceLoadGen) store.clearBgBusy("photos_load");
  }
}

async function loadWorkspaceData({ preserveActive = false, keepProjectDialog = false, initialCfg = null, initialPhotos = null, initialTotalCount = null } = {}) {
  const myLoadGen = ++workspaceLoadGen;
  cancelBgPhotosLoad();
  cancelActivePhotoWarm();
  const cfg = initialCfg || await api.getConfig();
  if (myLoadGen !== workspaceLoadGen) return;
  store.state.bootId = cfg.boot_id || "";
  store.state.userId = cfg.user_id || "local";
  store.state.projectId = cfg.project_id || "";
  store.state.projectName = cfg.project_name || "";
  store.state.rawDir = cfg.raw_dir || "";
  store.state.exportDir = cfg.export_dir || "out/ui";
  store.state.sources = Array.isArray(cfg.sources) ? cfg.sources : [];
  store.state.tally = cfg.tally || null;
  store.setCullHistory(cfg.cull_history || null);
  store.state.hasActiveProject = Boolean(cfg.has_active_project);
  store.state.hslBands = cfg.hsl_bands || store.state.hslBands;
  store.state.defaultEdits = cfg.default_edits || {};
  store.state.stocks = cfg.stocks || [];
  store.state.scanners = Array.isArray(cfg.scanners) ? cfg.scanners : [];
  store.state.presetVersion = cfg.preset_version || "";
  store.state.stocksHash = cfg.stocks_hash || "";
  store.state.scannersHash = cfg.scanners_hash || "";
  store.state.stocksOverride = Boolean(cfg.stocks_override);
  store.state.themes = cfg.themes || [];
  store.state.customThemesDir = cfg.custom_themes_dir || ".cache/ui/themes";
  store.state.capabilities = cfg.capabilities || {};
  if (cfg.runtime && typeof cfg.runtime === "object") {
    runtimeInfo = cfg.runtime;
  }
  renderRuntimeInfo(runtimeInfo);
  if (els.expOutDir && !expOutDirDirty) {
    els.expOutDir.value = store.state.exportDir;
    els.expOutDir.title = els.expOutDir.value || "";
  }

  renderThemeCards();
  renderEnabledStocksSettings();
  buildStockGrid();
  buildScannerBar();
  buildDevelopControls();
  applyAppSettings(cfg.settings || DEFAULT_SETTINGS, { persistRemote: false, persistLocal: true });

  if (!store.state.hasActiveProject) {
    store.state.photos = [];
    knownCullById.clear();
    store.state.activePhotoId = null;
    els.filmstrip.innerHTML = "";
    syncEmptyWorkspace();
    syncModeBadges();
    applyExifStrip(null);
    libraryView?.render();
    void libraryView?.refreshProjects();
    lastLoadedBootId = store.state.bootId;
    return;
  }

  let photos = [];
  let totalPhotos = 0;
  if (Array.isArray(initialPhotos)) {
    photos = initialPhotos;
    totalPhotos = Number.isFinite(initialTotalCount) && initialTotalCount >= photos.length ? initialTotalCount : photos.length;
  } else {
    const firstPage = await api.getPhotosPage(0, 120);
    photos = firstPage.photos;
    totalPhotos = firstPage.total;
  }
  if (myLoadGen !== workspaceLoadGen) return;
  store.state.photos = photos;
  store.state.photosComplete = photos.length >= totalPhotos;
  knownCullById.clear();
  syncKnownCullMap(photos);
  for (const p of store.state.photos) {
    store.setUndoMeta(p.photo_id, p.can_undo, p.can_redo, p.undo_label, p.redo_label);
  }
  syncEmptyWorkspace();
  syncModeBadges();
  renderFilmstrip();

  if (store.state.photos.length > 0) {
    const keepId = preserveActive && store.photoById(store.state.activePhotoId) ? store.state.activePhotoId : store.state.photos[0].photo_id;
    if (workspaceMode === "develop") {
      selectPhoto(keepId);
      // Warm strictly the visible filmstrip + ±100 overscan window instead of queuing 10k jobs!
      scheduleThumbWindowWarm({ immediate: true });
    } else {
      store.state.activePhotoId = keepId;
      syncUndoButtons();
      syncExportMarksUI();
    }
  } else {
    store.state.activePhotoId = null;
    applyExifStrip(null);
  }
  libraryView?.render();
  void libraryView?.refreshProjects();
  if (store.state.photos.length < totalPhotos) {
    void loadRemainingPhotosBg(myLoadGen, store.state.photos.length, totalPhotos);
  }
  lastLoadedBootId = store.state.bootId;
}

/* ---- Panel Resizers ---- */

function initPanelResizers() {
  const railMode = {
    cssVar: "--rail-width", storageKey: "bromidelab.railWidth", axis: "x", defaultVal: 348, min: 260,
    maxFn: () => Math.max(260, Math.min(620, window.innerWidth - 360 - ((store.state.settings.filmstrip_pos === "left" || store.state.settings.filmstrip_pos === "right") ? 168 : 0))),
    bodyClass: "is-resizing-v", orientation: "vertical",
  };
  const stripHMode = {
    cssVar: "--strip-height", storageKey: "bromidelab.stripHeight", axis: "y", defaultVal: 104, min: 68,
    maxFn: () => Math.max(120, Math.min(300, Math.round(window.innerHeight * 0.42))),
    bodyClass: "is-resizing-h", orientation: "horizontal",
  };
  const stripVMode = {
    cssVar: "--strip-vwidth", storageKey: "bromidelab.stripVWidth", axis: "x", defaultVal: 152, min: 108, maxFn: () => 280,
    bodyClass: "is-resizing-v", orientation: "vertical",
  };
  const specs = [
    { handle: els.railResizer, target: els.developRail, getMode: () => railMode },
    { handle: els.stripResizer, target: els.filmstripBar, getMode: () => ((store.state.settings.filmstrip_pos === "left" || store.state.settings.filmstrip_pos === "right") ? stripVMode : stripHMode) },
  ];
  const readSaved = (k, fb) => { try { const n = Number.parseFloat(localStorage.getItem(k) || ""); return Number.isFinite(n) ? n : fb; } catch { return fb; } };
  const writeSaved = (k, v) => { try { localStorage.setItem(k, String(Math.round(v))); } catch {} };
  const applySize = (spec, mode, raw, persist = false) => {
    const hi = Math.max(mode.min, mode.maxFn());
    const val = Math.round(Math.max(mode.min, Math.min(hi, raw)));
    mode.currentVal = val;
    els.studioShell.style.setProperty(mode.cssVar, `${val}px`);
    spec.handle?.setAttribute("aria-orientation", mode.orientation);
    spec.handle?.setAttribute("aria-valuemin", String(mode.min));
    spec.handle?.setAttribute("aria-valuemax", String(hi));
    spec.handle?.setAttribute("aria-valuenow", String(val));
    if (persist) writeSaved(mode.storageKey, val);
    if (zoomLevel > 1.01) { clampPan(); applyZoomTransform(); }
  };
  const syncAll = () => {
    const isVert = store.state.settings.filmstrip_pos === "left" || store.state.settings.filmstrip_pos === "right";
    els.stripResizer?.classList.toggle("pane-resizer-v", isVert);
    els.stripResizer?.classList.toggle("pane-resizer-h", !isVert);
    for (const s of specs) if (s.handle && s.target) applySize(s, s.getMode(), readSaved(s.getMode().storageKey, s.getMode().defaultVal), false);
  };
  refreshPanelResizers = syncAll;
  syncAll();

  for (const spec of specs) {
    if (!spec.handle || !spec.target) continue;
    let dragging = false;
    let mode = null;
    let startPos = 0;
    let startSize = 0;
    let dir = -1;
    spec.handle.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      ev.preventDefault();
      mode = spec.getMode();
      dragging = true;
      startPos = mode.axis === "x" ? ev.clientX : ev.clientY;
      const tr = spec.target.getBoundingClientRect();
      const hr = spec.handle.getBoundingClientRect();
      startSize = mode.axis === "x" ? tr.width : tr.height;
      dir = (mode.axis === "x" ? (hr.left + hr.right) > (tr.left + tr.right) : (hr.top + hr.bottom) > (tr.top + tr.bottom)) ? 1 : -1;
      spec.handle.classList.add("dragging");
      document.body.classList.add("is-resizing-pane", mode.bodyClass);
      spec.handle.setPointerCapture(ev.pointerId);
    });
    spec.handle.addEventListener("pointermove", (ev) => {
      if (!dragging || !mode) return;
      applySize(spec, mode, startSize + ((mode.axis === "x" ? ev.clientX : ev.clientY) - startPos) * dir, false);
    });
    const end = () => {
      if (!dragging) return;
      dragging = false;
      spec.handle.classList.remove("dragging");
      document.body.classList.remove("is-resizing-pane", "is-resizing-v", "is-resizing-h");
      if (mode) writeSaved(mode.storageKey, mode.currentVal);
      mode = null;
    };
    spec.handle.addEventListener("pointerup", end);
    spec.handle.addEventListener("pointercancel", end);
    spec.handle.addEventListener("lostpointercapture", end);
    spec.handle.addEventListener("dblclick", () => applySize(spec, spec.getMode(), spec.getMode().defaultVal, true));
    spec.handle.addEventListener("keydown", (ev) => {
      const m = spec.getMode();
      const step = ev.shiftKey ? 32 : 12;
      const tr = spec.target.getBoundingClientRect();
      const hr = spec.handle.getBoundingClientRect();
      const dirKey = (m.axis === "x" ? (hr.left + hr.right) > (tr.left + tr.right) : (hr.top + hr.bottom) > (tr.top + tr.bottom)) ? 1 : -1;
      let delta = 0;
      if (m.axis === "x" && ev.key === "ArrowLeft") delta = -step * dirKey;
      else if (m.axis === "x" && ev.key === "ArrowRight") delta = step * dirKey;
      else if (m.axis === "y" && ev.key === "ArrowUp") delta = -step * dirKey;
      else if (m.axis === "y" && ev.key === "ArrowDown") delta = step * dirKey;
      else return;
      ev.preventDefault();
      const cur = Number.isFinite(m.currentVal) ? m.currentVal : readSaved(m.storageKey, m.defaultVal);
      applySize(spec, m, cur + delta, true);
    });
  }
  window.addEventListener("resize", syncAll);
}

/* ---- Event Wiring & Keyboard Shortcuts ---- */

function applySwitchFallback() {
  for (const el of document.querySelectorAll('input[type="checkbox"][switch]')) {
    if (!("switch" in el)) el.classList.add("is-switch-fallback");
  }
}

function initDevelopAccordions() {
  const panels = [...(els.developRail?.querySelectorAll(".accordion details[id]") || [])];
  if (!panels.length) return;
  let saved = null;
  try {
    const raw = localStorage.getItem(ACCORDION_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) saved = parsed;
    }
  } catch {}
  if (saved) {
    for (const panel of panels) {
      if (typeof saved[panel.id] === "boolean") panel.open = saved[panel.id];
    }
  }
  const persist = () => {
    const next = {};
    for (const panel of panels) next[panel.id] = Boolean(panel.open);
    try { localStorage.setItem(ACCORDION_STORAGE_KEY, JSON.stringify(next)); } catch {}
  };
  for (const panel of panels) {
    panel.addEventListener("toggle", persist);
  }
}

function wireEvents() {
  const performUndo = () => {
    const scope = workspaceMode === "library" ? "library" : "develop";
    if (scope === "develop" && cropMode) exitCropMode(true);
    void store.undo(store.state.activePhotoId, { scope }).catch((e) => showNoticeModal("Undo Failed", e.message, "danger"));
  };
  const performRedo = () => {
    const scope = workspaceMode === "library" ? "library" : "develop";
    if (scope === "develop" && cropMode) exitCropMode(true);
    void store.redo(store.state.activePhotoId, { scope }).catch((e) => showNoticeModal("Redo Failed", e.message, "danger"));
  };

  libraryView = createLibraryView({
    rootEl: els.libraryRoot,
    store,
    isPhotoEditedFn: isPhotoEdited,
    onOpenDevelopPhoto: (pid) => setWorkspaceMode("develop", pid),
    onOpenProject: (folderPath) => void openProjectByPath(folderPath),
    onCreateProject: () => void browseNewProjectFolder(),
    onProjectRemoved: () => {
      cancelBgPhotosLoad();
      knownCullById.clear();
      store.resetProjectRuntimeState();
      void loadWorkspaceData();
    },
    onBatchCullDone: (resp) => {
      if (resp?.tally) store.state.tally = resp.tally;
      const updated = Array.isArray(resp?.updated) ? resp.updated : [];
      if (updated.length > 0) {
        const isMac = Boolean(window.bromideDesktop?.isMac ?? /Mac OS X|Macintosh/i.test(navigator.userAgent));
        const undoHint = formatCombo(shortcutMap.undo || "Mod+Z", isMac);
        let pickedN = 0;
        let rejectedN = 0;
        let unflaggedN = 0;
        let prevPickedN = 0;
        let prevRejectedN = 0;
        for (const u of updated) {
          const nextStatus = u?.state?.cull_status || "unflagged";
          const localItem = store.photoById(u.photo_id);
          if (localItem?.state && nextStatus !== "picked") {
            localItem.state.marked_for_export = false;
          }
          const prevStatus = knownCullById.get(u.photo_id);
          knownCullById.set(u.photo_id, nextStatus);
          if (nextStatus === "picked") pickedN += 1;
          else if (nextStatus === "rejected") rejectedN += 1;
          else {
            unflaggedN += 1;
            if (prevStatus === "picked") prevPickedN += 1;
            else if (prevStatus === "rejected") prevRejectedN += 1;
          }
        }
        const n = updated.length;
        let label = "";
        if (pickedN === n) label = `Picked ${n}`;
        else if (rejectedN === n) label = `Rejected ${n}`;
        else if (unflaggedN === n) {
          if (prevPickedN === n) label = `Cleared ${n} pick${n === 1 ? "" : "s"}`;
          else if (prevRejectedN === n) label = `Cleared ${n} reject${n === 1 ? "" : "s"}`;
          else label = `Cleared ${n} flag${n === 1 ? "" : "s"}`;
        } else {
          label = `Updated ${n} photo${n === 1 ? "" : "s"}`;
        }
        showToast(`${label} · ${undoHint} to undo`);
      }
      syncExportMarksUI();
      syncModeBadges();
      syncUndoButtons();
      for (const [, card] of mountedStripCards.entries()) {
        const p = store.photoById(card.dataset.photoId);
        if (p) updateFilmstripCard(p, card);
      }
    },
    onError: (title, msg) => showNoticeModal(title, msg, "danger"),
  });
  els.modeLibraryBtn?.addEventListener("click", () => setWorkspaceMode("library"));
  els.modeDevelopBtn?.addEventListener("click", () => setWorkspaceMode("develop"));
  els.stripEditPicksBtn?.addEventListener("click", () => setWorkspaceMode("library"));
  setWorkspaceMode(workspaceMode, null, { skipRefresh: true });

  els.openSettingsBtn?.addEventListener("click", () => void openSettingsModal());
  els.aboutBtn?.addEventListener("click", () => {
    els.aboutDialog?.showModal();
  });
  els.activityStatus?.addEventListener("click", (ev) => {
    ev.stopPropagation();
    toggleActivityLog();
  });
  els.copyLogBtn?.addEventListener("click", () => {
    const text = activityLogEntries.map((e) => `[${e.ts}] ${e.level.toUpperCase()} ${e.title}${e.detail ? `: ${e.detail}` : ""}`).join("\n");
    navigator.clipboard?.writeText(text || "No entries").catch(() => {});
    showToast("Log copied");
  });
  els.clearLogBtn?.addEventListener("click", () => {
    activityLogEntries.length = 0;
    if (els.activityStatus) {
      els.activityStatus.dataset.hasError = "false";
      els.activityStatus.dataset.hasWarning = "false";
    }
    renderActivityLog();
  });
  document.addEventListener("click", (ev) => {
    if (els.activityLogPopover && !els.activityLogPopover.hidden && !ev.target.closest("#activityLogPopover") && !ev.target.closest("#activityStatus")) {
      toggleActivityLog(false);
    }
  });
  window.addEventListener("resize", positionActivityLog);
  els.clipShadowLed?.addEventListener("click", () => {
    zebraShadow = !zebraShadow;
    els.clipShadowLed.setAttribute("aria-pressed", zebraShadow ? "true" : "false");
    els.clipShadowLed.classList.toggle("is-zebra-on", zebraShadow);
    drawZebraOverlay();
  });
  els.clipHighLed?.addEventListener("click", () => {
    zebraHighlight = !zebraHighlight;
    els.clipHighLed.setAttribute("aria-pressed", zebraHighlight ? "true" : "false");
    els.clipHighLed.classList.toggle("is-zebra-on", zebraHighlight);
    drawZebraOverlay();
  });
  els.cropGridSelect?.addEventListener("change", () => {
    if (els.cropGridOverlay) els.cropGridOverlay.dataset.grid = els.cropGridSelect.value || "grid";
  });
  els.horizonToolBtn?.addEventListener("click", () => {
    horizonToolActive = !horizonToolActive;
    els.horizonToolBtn.setAttribute("aria-pressed", horizonToolActive ? "true" : "false");
    if (horizonToolActive) showToast("Drag along the horizon to level", 1600);
  });
  els.hslPickerBtn?.addEventListener("click", () => {
    hslPickActive = !hslPickActive;
    els.hslPickerBtn.setAttribute("aria-pressed", hslPickActive ? "true" : "false");
    els.stage?.classList.toggle("is-hsl-picking", hslPickActive);
    if (hslPickActive) showToast("Click and drag vertically on photo", 1600);
  });
  els.openFilmSettingsBtn?.addEventListener("click", () => void openSettingsModal("films"));
  els.emptyOpenProjectBtn?.addEventListener("click", () => {
    const goLibraryOnly = els.emptyOpenProjectBtn.dataset.mode === "library";
    setWorkspaceMode("library");
    if (!goLibraryOnly) void browseNewProjectFolder();
  });

  // Settings navigation & controls
  els.settingsNav?.addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-settings-tab]");
    if (btn) setActiveSettingsTab(btn.dataset.settingsTab);
  });
  for (const b of document.querySelectorAll("#setStripPosGroup [data-strip-opt]")) b.addEventListener("click", () => applyAppSettings({ filmstrip_pos: b.dataset.stripOpt }));
  for (const b of document.querySelectorAll("#setRailPosGroup [data-rail-opt]")) b.addEventListener("click", () => applyAppSettings({ rail_pos: b.dataset.railOpt }));
  for (const b of document.querySelectorAll("#setPreviewQualityGroup [data-quality-opt]")) {
    b.addEventListener("click", async () => {
      const nextQ = b.dataset.qualityOpt;
      if (nextQ === store.state.settings.preview_quality) return;
      const myReqGen = ++qualityReqGen;
      if (qualityInfoAbort) {
        try { qualityInfoAbort.abort(); } catch {}
        qualityInfoAbort = null;
      }
      applyAppSettings({ preview_quality: nextQ }, { persistRemote: false });
      try {
        const resp = await api.saveSettings(store.state.settings);
        if (myReqGen !== qualityReqGen) return;
        if (resp?.settings) store.state.settings = sanitizeSettings(resp.settings);
      } catch (err) {
        if (myReqGen !== qualityReqGen) return;
        console.warn("Settings save failed:", err);
      }
      for (const photo of store.state.photos) {
        if (photo.urls) {
          delete photo.urls.edited;
          delete photo.urls.edited_uncropped;
          delete photo.urls.original;
          delete photo.urls.original_uncropped;
        }
      }
      const active = store.activePhoto();
      if (active) {
        const ctrl = new AbortController();
        qualityInfoAbort = ctrl;
        try {
          const data = await api.fetchPhotoInfo(active.photo_id, ctrl.signal);
          if (myReqGen !== qualityReqGen || active.photo_id !== store.state.activePhotoId) return;
          if (data) {
            store.applyPhotoRevUpdate(active.photo_id, {
              photoRev: Number.isFinite(data.photo_rev) ? data.photo_rev : null,
              urls: data.urls || null,
            });
          }
        } catch (err) {
          if (err && err.name === "AbortError") return;
        } finally {
          if (qualityInfoAbort === ctrl) qualityInfoAbort = null;
        }
        if (myReqGen === qualityReqGen && active.photo_id === store.state.activePhotoId) {
          refreshStageSources(active, cropMode);
        }
      }
    });
  }
  els.enableAllStocksBtn?.addEventListener("click", () => { els.enabledStocksMsg.textContent = ""; applyAppSettings({ enabled_stocks: null }); });
  els.setExportIncludeMeta?.addEventListener("change", () => applyAppSettings({ export_include_metadata: Boolean(els.setExportIncludeMeta.checked) }));
  els.setExportMetaCamera?.addEventListener("change", () => applyAppSettings({ export_meta_camera: Boolean(els.setExportMetaCamera.checked) }));
  els.setExportMetaExposure?.addEventListener("change", () => applyAppSettings({ export_meta_exposure: Boolean(els.setExportMetaExposure.checked) }));
  els.setExportMetaLocation?.addEventListener("change", () => applyAppSettings({ export_meta_location: Boolean(els.setExportMetaLocation.checked) }));
  els.setExportMetaSoftware?.addEventListener("change", () => applyAppSettings({ export_meta_software: Boolean(els.setExportMetaSoftware.checked) }));

  els.reloadThemesBtn?.addEventListener("click", async () => {
    try {
      const res = await api.reloadThemes();
      store.state.themes = res?.themes || store.state.themes;
      renderThemeCards();
      applyAppSettings({ theme: store.state.settings.theme }, { persistRemote: false });
      els.themesReloadMsg.textContent = `Loaded ${store.state.themes.length} themes`;
    } catch (err) {
      els.themesReloadMsg.textContent = err.message || "Reload failed";
    }
  });
  els.revealThemesDirBtn?.addEventListener("click", async () => {
    els.revealThemesDirBtn.disabled = true;
    try {
      await api.revealItem("themes");
    } catch (err) {
      showNoticeModal("Reveal Failed", err?.message || "Could not open themes folder", "danger");
    } finally {
      els.revealThemesDirBtn.disabled = false;
    }
  });
  els.resetSettingsBtn?.addEventListener("click", async () => {
    try {
      const res = await api.resetSettings();
      applyAppSettings(res?.settings || DEFAULT_SETTINGS, { persistRemote: false });
    } catch (err) {
      showNoticeModal("Reset Settings Failed", err.message, "danger");
    }
  });

  // Group resets, HSL reset, rotate/flip
  for (const b of document.querySelectorAll("[data-reset-group]")) {
    b.addEventListener("click", (ev) => { ev.preventDefault(); ev.stopPropagation(); resetSection(b.dataset.resetGroup); });
  }
  els.resetHslBandBtn?.addEventListener("click", () => {
    const p = store.activePhoto();
    if (!p) return;
    p.state.edits.hsl[activeHslBand] = { hue: 0, sat: 0, lum: 0 };
    syncHslControls();
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("hsl_b"), commitGesture: true });
  });
  els.rotLeftBtn?.addEventListener("click", () => {
    const p = store.activePhoto(); if (!p) return;
    if (cropMode) {
      tempRotate90 = (tempRotate90 + 270) % 360;
      fitCropToAspect(tempAspect);
      applyLiveStraightenTransform();
      return;
    }
    p.state.edits.rotate_90 = ((p.state.edits.rotate_90 || 0) + 270) % 360;
    invalidatePhotoGeometryUrls(p);
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("rot"), commitGesture: true });
  });
  els.rotRightBtn?.addEventListener("click", () => {
    const p = store.activePhoto(); if (!p) return;
    if (cropMode) {
      tempRotate90 = (tempRotate90 + 90) % 360;
      fitCropToAspect(tempAspect);
      applyLiveStraightenTransform();
      return;
    }
    p.state.edits.rotate_90 = ((p.state.edits.rotate_90 || 0) + 90) % 360;
    invalidatePhotoGeometryUrls(p);
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("rot"), commitGesture: true });
  });
  els.flipHBtn?.addEventListener("click", () => {
    const p = store.activePhoto(); if (!p) return;
    if (cropMode) {
      tempFlipH = !tempFlipH;
      applyLiveStraightenTransform();
      return;
    }
    p.state.edits.flip_h = !p.state.edits.flip_h;
    invalidatePhotoGeometryUrls(p);
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("flip"), commitGesture: true });
  });

  // Topbar Undo / Redo / Copy / Paste / Sync / Reset / Re-decode
  els.undoBtn?.addEventListener("click", performUndo);
  els.redoBtn?.addEventListener("click", performRedo);

  const openSettingsTreeDialog = (mode) => {
    const p = store.activePhoto();
    if (!p || !els.settingsTreeDialog || !els.settingsTreeGrid) return;
    if (mode === "sync" && !store.state.photos.length) return;
    settingsTreeMode = mode;
    const isSync = mode === "sync";
    els.settingsTreeTitle.textContent = isSync ? `Sync Settings to ${store.state.photos.length} Photos` : "Copy Settings";
    els.settingsTreeSub.textContent = isSync ? "Select which attributes to apply across all photos in this folder." : "Select which attributes to include when pasting.";
    els.settingsTreeGrid.innerHTML = "";
    for (const g of SETTINGS_TREE_GROUPS) {
      const lbl = document.createElement("label");
      lbl.className = "stock-toggle-card tree-check-item";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.dataset.groupId = g.id;
      cb.checked = g.defaultChecked;
      const span = document.createElement("span");
      span.textContent = g.label;
      lbl.append(cb, span);
      els.settingsTreeGrid.appendChild(lbl);
    }
    const updateLabel = () => {
      const n = els.settingsTreeGrid.querySelectorAll("input:checked").length;
      els.settingsTreeApplyBtn.disabled = n === 0;
      els.settingsTreeApplyBtn.textContent = isSync ? `Sync ${n} Group${n === 1 ? "" : "s"} to ${store.state.photos.length}` : `Copy ${n} Group${n === 1 ? "" : "s"}`;
    };
    els.settingsTreeGrid.onchange = updateLabel;
    updateLabel();
    els.settingsTreeDialog.showModal();
  };
  els.treeSelectAllBtn?.addEventListener("click", () => {
    for (const cb of els.settingsTreeGrid?.querySelectorAll("input") || []) cb.checked = true;
    els.settingsTreeGrid?.dispatchEvent(new Event("change"));
  });
  els.treeSelectNoneBtn?.addEventListener("click", () => {
    for (const cb of els.settingsTreeGrid?.querySelectorAll("input") || []) cb.checked = false;
    els.settingsTreeGrid?.dispatchEvent(new Event("change"));
  });
  els.settingsTreeApplyBtn?.addEventListener("click", async () => {
    const p = store.activePhoto();
    if (!p) return;
    const checkedIds = new Set([...(els.settingsTreeGrid?.querySelectorAll("input:checked") || [])].map((el) => el.dataset.groupId));
    const keys = SETTINGS_TREE_GROUPS.filter((g) => checkedIds.has(g.id)).flatMap((g) => g.keys);
    if (!keys.length) return;
    els.settingsTreeDialog?.close();
    const patch = extractSelectedEdits(p.state.edits, keys);
    if (settingsTreeMode === "copy") {
      store.state.clipboardEdits = patch;
      els.pasteEditsBtn.disabled = false;
      showToast(`Copied ${checkedIds.size} group${checkedIds.size === 1 ? "" : "s"}`);
      return;
    }
    await store.flushPendingEdits();
    const seq = store.nextSeq(p.photo_id);
    const ids = store.state.photos.map((x) => x.photo_id);
    store.setFgBusy("batch", `Syncing ${ids.length} photos…`);
    try {
      const resp = await api.batchApply({ edits: patch, target_ids: ids, session_token: store.state.sessionToken, client_seq: seq });
      store.recordAckedSeq(seq);
      if (Array.isArray(resp?.updated)) {
        for (const u of resp.updated) {
          const item = store.photoById(u.photo_id);
          if (!item) continue;
          store.applyPhotoRevUpdate(u.photo_id, {
            photoRev: Number.isFinite(u.photo_rev) ? u.photo_rev : null,
            urls: u.urls || null,
            serverState: u.state || null,
            clearMissingKeys: ["edited", "edited_uncropped", "switching", "thumb", "original", "original_uncropped"],
          });
          if (u.state?.edits) item.state.edits = u.state.edits;
          if (!resp.history_updates && (typeof u.can_undo === "boolean" || typeof u.can_redo === "boolean")) {
            store.setUndoMeta(u.photo_id, u.can_undo, u.can_redo, u.undo_label, u.redo_label);
          }
          updateFilmstripCard(item);
          if (u.photo_id === store.state.activePhotoId) {
            syncAllDevelopControls(item);
            refreshStageSources(item, cropMode);
          }
        }
      }
      if (resp?.history_updates) {
        store.applyHistoryUpdates(resp.history_updates);
        syncUndoButtons();
      }
      showToast(`Synced ${checkedIds.size} group${checkedIds.size === 1 ? "" : "s"} to ${ids.length} photos`);
    } catch (err) {
      showNoticeModal("Sync Failed", err.message, "danger");
      if (err.isConflict) showSessionConflict(err.message);
    } finally {
      store.clearFgBusy("batch");
    }
  });
  els.copyEditsBtn?.addEventListener("click", () => {
    if (cropMode) exitCropMode(true);
    openSettingsTreeDialog("copy");
  });
  els.pasteEditsBtn?.addEventListener("click", () => {
    const p = store.activePhoto();
    if (!p || !store.state.clipboardEdits) return;
    const { edits: nextEd, geomChanged } = applySelectedEdits(p.state.edits, store.state.clipboardEdits);
    p.state.edits = nextEd;
    if (geomChanged) invalidatePhotoGeometryUrls(p);
    if (cropMode) {
      tempCrop = { x: nextEd.crop_x, y: nextEd.crop_y, w: nextEd.crop_w, h: nextEd.crop_h };
      tempAspect = nextEd.crop_aspect || "free";
      committedRotateDeg = Number(nextEd.rotate_deg || 0);
      tempRotateDeg = committedRotateDeg;
      committedRotate90 = Number(nextEd.rotate_90 || 0);
      tempRotate90 = committedRotate90;
      committedFlipH = Boolean(nextEd.flip_h);
      tempFlipH = committedFlipH;
      syncCropAspectButtons(tempAspect);
      renderCropBox();
      syncStraightenUI();
    }
    syncAllDevelopControls(p);
    updateFilmstripCard(p);
    showToast("Pasted selected settings");
    store.queueEdit(p.photo_id, { delayMs: 10, gestureId: nextGestureId("paste"), commitGesture: true });
  });
  els.syncAllBtn?.addEventListener("click", () => {
    if (cropMode) exitCropMode(true);
    openSettingsTreeDialog("sync");
  });
  els.resetPhotoBtn?.addEventListener("click", async () => {
    const p = store.activePhoto(); if (!p) return;
    await store.flushPendingEdits(p.photo_id);
    const wantsTiles = zoomLevel >= 1.15 && !cropMode && viewMode !== "side" && !beforeHeld;
    const reqSeq = store.startAction(p.photo_id, wantsTiles ? ["reset", "tiles"] : ["reset"]);
    store.setFgBusy("reset", "Resetting photo…");
    try {
      const resp = await api.resetPhoto(p.photo_id, store.state.sessionToken);
      if (resp?.state) {
        if (resp.job_id && !store.hasFinishedRenderJob(resp.job_id) && reqSeq === store.getActionSeq()) {
          store.state.activeRenderJobId = resp.job_id;
          store.setFgBusy("render", "Rendering…");
          store.beginActionWork("render", reqSeq);
        }
        store.applyPhotoRevUpdate(p.photo_id, {
          photoRev: resp.photo_rev,
          urls: resp.urls,
          serverState: resp.state,
          clearMissingKeys: ["edited", "edited_uncropped", "switching", "thumb", "original", "original_uncropped"],
        });
        if (resp.history_updates) {
          store.applyHistoryUpdates(resp.history_updates);
        } else if (typeof resp.can_undo === "boolean" || typeof resp.can_redo === "boolean") {
          store.setUndoMeta(p.photo_id, resp.can_undo, resp.can_redo, resp.undo_label, resp.redo_label);
        }
        if (cropMode && p.state?.edits) {
          tempCrop = { x: p.state.edits.crop_x, y: p.state.edits.crop_y, w: p.state.edits.crop_w, h: p.state.edits.crop_h };
          tempAspect = p.state.edits.crop_aspect || "free";
          committedRotateDeg = Number(p.state.edits.rotate_deg || 0);
          tempRotateDeg = committedRotateDeg;
          syncCropAspectButtons(tempAspect);
          renderCropBox();
          syncStraightenUI();
        }
        syncAllDevelopControls(p);
        updateFilmstripCard(p);
        clearRoiOverlay();
        if (!wantsTiles) {
          store.beginActionWork("paint", reqSeq);
          refreshStageSources(p, cropMode, {
            onEditReady: (isFinal) => {
              if (isFinal) store.endActionWork("paint", reqSeq);
            },
            onEditSettled: (didSwap, reason, isFinal) => {
              if (shouldEndPaintOnSwap({ didSwap, reason, isFinalPreview: isFinal, activeRenderJobId: store.state.activeRenderJobId })) {
                store.endActionWork("paint", reqSeq);
              }
            },
          });
        } else {
          refreshStageSources(p, cropMode);
          scheduleRoiFetch(40);
        }
      }
    } catch (err) {
      store.cancelAction(reqSeq);
      showNoticeModal("Reset Failed", err.message, "danger");
    } finally {
      store.endActionWork("reset", reqSeq);
      store.clearFgBusy("reset");
    }
  });
  els.resetAllBtn?.addEventListener("click", () => {
    if (!els.resetConfirmDialog) return;
    els.resetConfirmDialog.returnValue = "";
    els.resetConfirmDialog.showModal();
  });
  els.resetConfirmDialog?.addEventListener("close", async () => {
    const result = els.resetConfirmDialog.returnValue;
    els.resetConfirmDialog.returnValue = "";
    if (result !== "confirm") return;
    await store.flushPendingEdits();
    store.setFgBusy("reset", "Resetting all…");
    suppressNextSnapshotReload = true;
    try {
      await api.resetAll(store.state.sessionToken);
      cancelActivePhotoWarm();
      clearRoiOverlay();
      mediaCache.clearAll();
      editedPrefetchInFlight.clear();
      await loadWorkspaceData({ preserveActive: true, keepProjectDialog: true });
    } catch (err) {
      suppressNextSnapshotReload = false;
      showNoticeModal("Reset All Failed", err.message, "danger");
    } finally {
      store.clearFgBusy("reset");
    }
  });
  els.reanalyzeBtn?.addEventListener("click", async () => {
    if (cropMode) exitCropMode(true);
    const p = store.activePhoto(); if (!p) return;
    cancelActivePhotoWarm();
    await store.flushPendingEdits(p.photo_id);
    store.setFgBusy("reanalyze", "Re-decoding RAW…");
    try {
      const data = await api.reanalyzePhoto(p.photo_id, store.state.sessionToken);
      if (data?.telemetry) p.telemetry = data.telemetry;
      if (data?.recommended_nr) p.recommended_nr = data.recommended_nr;
      mediaCache.invalidatePhoto(p.photo_id);
      clearRoiOverlay();
      cancelActivePhotoWarm();
      store.applyPhotoRevUpdate(p.photo_id, {
        quarantined: false,
        error: null,
        photoRev: Number.isFinite(data?.photo_rev) ? data.photo_rev : null,
        urls: data?.urls || null,
        clearMissingKeys: ["edited", "edited_uncropped", "switching", "thumb", "original", "original_uncropped"],
      });
      updateFilmstripCard(p);
      applyExifStrip(p);
      refreshStageSources(p, cropMode);
      scheduleActivePhotoWarm(p);
    } catch (err) {
      showNoticeModal("Re-decode Failed", err.message, "danger");
    } finally {
      store.clearFgBusy("reanalyze");
    }
  });

  // Navigation, Filmstrip toggle & Export dialog
  const stepPhoto = (delta) => {
    const list = getDevelopPhotos();
    if (!list.length) return;
    const idx = list.findIndex((p) => p.photo_id === store.state.activePhotoId);
    if (idx < 0) {
      if (!store.activePhoto()) {
        selectPhoto(delta < 0 ? list[list.length - 1].photo_id : list[0].photo_id);
      } else {
        showToast("Unpicked preview · click Pick to add to filmstrip", 1800);
      }
      return;
    }
    const next = list[idx + delta];
    if (next) selectPhoto(next.photo_id);
  };
  els.markExportBtn?.addEventListener("click", () => void toggleExportMark(store.activePhoto()));
  const openExp = () => {
    if (els.expOutDir) {
      if (!expOutDirDirty && store.state.exportDir) {
        els.expOutDir.value = store.state.exportDir;
      }
      els.expOutDir.title = els.expOutDir.value || "";
    }
    syncExportMarksUI();
    const s = store.state.settings;
    if (els.expIncludeMetadata) els.expIncludeMetadata.checked = s.export_include_metadata !== false;
    if (els.expMetaCamera) els.expMetaCamera.checked = s.export_meta_camera !== false;
    if (els.expMetaExposure) els.expMetaExposure.checked = s.export_meta_exposure !== false;
    if (els.expMetaLocation) els.expMetaLocation.checked = s.export_meta_location !== false;
    if (els.expMetaSoftware) els.expMetaSoftware.checked = s.export_meta_software !== false;
    if (els.expMetaCats) els.expMetaCats.classList.toggle("is-disabled", els.expIncludeMetadata && !els.expIncludeMetadata.checked);
    syncExportMetadataHint();
    if (els.expCloseConfirm) els.expCloseConfirm.hidden = true;
    if (els.expOverwrite) els.expOverwrite.checked = false;
    if (els.expRevealBtn) els.expRevealBtn.hidden = !lastExportDir;
    els.expProgressWrap.hidden = !store.state.activeExportId;
    els.exportDialog.showModal();
  };
  els.openExportBtn?.addEventListener("click", openExp);
  els.expScope?.addEventListener("change", syncExportMarksUI);
  els.expIncludeMetadata?.addEventListener("change", () => {
    if (els.expMetaCats) els.expMetaCats.classList.toggle("is-disabled", !els.expIncludeMetadata.checked);
  });
  els.expBrowseDirBtn?.addEventListener("click", async () => {
    try {
      if (window.bromideDesktop?.pickFolder) {
        const pick = await window.bromideDesktop.pickFolder({
          title: "Choose Export Output Folder",
          defaultPath: els.expOutDir?.value?.trim() || store.state.exportDir || undefined,
          allowCreate: true,
        });
        if (!pick?.cancelled && pick?.folderPath && els.expOutDir) {
          els.expOutDir.value = pick.folderPath;
          els.expOutDir.title = els.expOutDir.value || "";
          expOutDirDirty = true;
        }
      }
    } catch (err) {
      showNoticeModal("Folder Picker Failed", err.message, "danger");
    }
  });
  els.expRevealBtn?.addEventListener("click", () => {
    const dir = lastExportDir || els.expOutDir?.value?.trim();
    if (dir && window.bromideDesktop?.revealPath) void window.bromideDesktop.revealPath(dir);
  });
  const handleRunningExportCloseAttempt = (ev) => {
    if (!store.state.activeExportId) return;
    ev.preventDefault();
    if (els.expCloseConfirm) {
      els.expCloseConfirm.hidden = false;
      els.expCloseKeepBtn?.focus?.();
    } else if (els.expStatusText) {
      els.expProgressWrap.hidden = false;
      els.expStatusText.textContent = "Export is still running — click Cancel Export to stop.";
    }
  };
  els.exportDialog?.addEventListener("cancel", handleRunningExportCloseAttempt);
  els.exportForm?.addEventListener("submit", (ev) => {
    if (ev.submitter?.value === "cancel") handleRunningExportCloseAttempt(ev);
  });
  els.expCloseKeepBtn?.addEventListener("click", () => {
    if (els.expCloseConfirm) els.expCloseConfirm.hidden = true;
  });
  els.expCloseAbortBtn?.addEventListener("click", () => {
    if (els.expCloseConfirm) els.expCloseConfirm.hidden = true;
    void cancelActiveExport().finally(() => els.exportDialog?.close());
  });
  els.cacheRefreshBtn?.addEventListener("click", () => void refreshCacheInfoUI());
  els.cacheRevealBtn?.addEventListener("click", () => {
    const dir = els.cacheDirCode?.textContent?.trim();
    if (dir && dir !== "—" && window.bromideDesktop?.revealPath) void window.bromideDesktop.revealPath(dir);
  });
  els.setCacheCapGb?.addEventListener("change", () => {
    const v = Math.max(1, Math.min(200, Math.round(Number(els.setCacheCapGb.value) || 10)));
    els.setCacheCapGb.value = String(v);
    applyAppSettings({ cache_cap_gb: v });
  });
  els.cacheClearUnusedBtn?.addEventListener("click", async () => {
    try {
      const res = await api.clearUnusedCache();
      if (els.cacheMgmtMsg) els.cacheMgmtMsg.textContent = `Cleared ${res?.removed_files || 0} files (${formatBytesShort(res?.removed_bytes || 0)})`;
      void refreshCacheInfoUI();
    } catch (err) {
      if (els.cacheMgmtMsg) els.cacheMgmtMsg.textContent = err.message || "Clear failed";
    }
  });

  // Drag-and-drop folder opening (P3)
  window.addEventListener("dragover", (ev) => {
    if (ev.dataTransfer?.types?.includes("Files")) {
      ev.preventDefault();
      ev.dataTransfer.dropEffect = "copy";
    }
  });
  window.addEventListener("drop", async (ev) => {
    const files = [...(ev.dataTransfer?.files || [])];
    if (!files.length) return;
    ev.preventDefault();
    const rawPath = window.bromideDesktop?.getPathForFile ? window.bromideDesktop.getPathForFile(files[0]) : (files[0].path || "");
    if (!rawPath) { showToast("Drop a project folder from Finder", 2400); return; }
    let targetFolder = rawPath;
    if (window.bromideDesktop?.resolveDroppedFolder) {
      const resolved = await window.bromideDesktop.resolveDroppedFolder(rawPath);
      if (resolved) targetFolder = resolved;
    }
    if (targetFolder) void openProjectByPath(targetFolder);
  });

  // Close/quit hooks for Electron main process (P7 / WED-08)
  window.__bromideBeforeClose = async () => {
    await store.flushPendingEdits();
    return { exporting: Boolean(store.state.activeExportId) };
  };
  window.__bromideCancelActiveExport = async () => {
    if (store.state.activeExportId) await cancelActiveExport();
  };
  els.expQuality?.addEventListener("input", () => { els.expQualityVal.textContent = els.expQuality.value; syncSliderVisual(els.expQuality, false); });
  els.expOutDir?.addEventListener("input", () => {
    expOutDirDirty = true;
    els.expOutDir.title = els.expOutDir.value || "";
  });
  els.expMarkAllBtn?.addEventListener("click", () => void batchSetExportMarks(true));
  els.expClearMarksBtn?.addEventListener("click", () => void batchSetExportMarks(false));
  els.runExportBtn?.addEventListener("click", () => void startExportFlow());
  els.cancelExportBtn?.addEventListener("click", () => void cancelActiveExport());
  els.shortcutsBtn?.addEventListener("click", () => { renderShortcutsDialog(); els.shortcutsDialog?.showModal(); });
  els.resetShortcutsBtn?.addEventListener("click", () => {
    shortcutMap = getDefaultShortcutMap();
    rebindingActionId = null;
    saveShortcutMap(shortcutMap);
    if (els.shortcutConfigMsg) els.shortcutConfigMsg.textContent = "Reset to defaults";
    renderShortcutConfigUI();
    renderShortcutsDialog();
  });

  // Session Takeover & Backend Crash Restart
  els.sessionTakeoverBtn?.addEventListener("click", async () => {
    els.sessionTakeoverBtn.disabled = true;
    try {
      const claim = await api.claimSession({
        session_token: store.state.sessionToken,
        project_id: store.state.projectId || undefined,
        force: true,
      });
      store.state.sessionToken = claim?.session_token || store.state.sessionToken;
      try { sessionStorage.setItem(SESSION_TOKEN_STORAGE_KEY, store.state.sessionToken); } catch {}
      store.state.sessionEpoch = claim?.session_epoch || 0;
      hideSessionConflict();
      events.connect(store.state.sessionToken, store.state.bootId);
      await loadWorkspaceData({ preserveActive: true, keepProjectDialog: true });
    } catch (err) {
      showNoticeModal("Takeover Failed", err.message, "danger");
    } finally {
      els.sessionTakeoverBtn.disabled = false;
    }
  });

  els.backendReloadBtn?.addEventListener("click", async () => {
    els.backendReloadBtn.disabled = true;
    els.backendCrashMsg.textContent = "Restarting BromideLab engine…";
    try {
      if (window.bromideDesktop?.restartBackend) {
        const res = await window.bromideDesktop.restartBackend(store.state.rawDir || undefined);
        if (!res?.ok) throw new Error(res?.error || "Restart failed");
      }
      store.resetProjectRuntimeState();
      cancelActivePhotoWarm();
      clearRoiOverlay();
      mediaCache.clearAll();
    editedPrefetchInFlight.clear();
      els.backendCrashBanner.hidden = true;
      await bootstrap();
    } catch (err) {
      els.backendCrashMsg.textContent = `Restart failed: ${err.message}`;
    } finally {
      els.backendReloadBtn.disabled = false;
    }
  });

  // Electron menu & crash IPC hooks
  window.bromideDesktop?.onMenuOpenProject?.((payload) => {
    if (typeof payload?.sourceDir === "string" && payload.sourceDir.trim()) {
      setWorkspaceMode("library");
      void openProjectByPath(payload.sourceDir);
    } else {
      void browseNewProjectFolder();
    }
  });
  window.bromideDesktop?.onMenuOpenSettings?.(() => void openSettingsModal());
  window.bromideDesktop?.onMenuUndo?.(performUndo);
  window.bromideDesktop?.onMenuRedo?.(performRedo);
  window.bromideDesktop?.onMenuCopy?.(() => {
    if (workspaceMode === "library") showToast("Switch to Developer to copy edits", 1800);
    else els.copyEditsBtn?.click();
  });
  window.bromideDesktop?.onMenuPaste?.(() => {
    if (workspaceMode === "library") showToast("Switch to Developer to paste edits", 1800);
    else els.pasteEditsBtn?.click();
  });
  window.bromideDesktop?.onBackendCrashed?.((info) => {
    els.backendCrashMsg.textContent = `BromideLab engine stopped (${info?.signal || `exit ${info?.code ?? "?"}`}). Restart to continue.`;
    els.backendCrashBanner.hidden = false;
  });

  // Global keyboard shortcuts driven exclusively by SHORTCUT_REGISTRY (P8)
  renderShortcutsDialog();
  // Disable default Chromium Tab / Shift+Tab focus traversal across the app.
  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Tab") ev.preventDefault();
  }, true);
  window.addEventListener("keydown", (ev) => {
    if (rebindingActionId) {
      ev.preventDefault();
      ev.stopPropagation();
      if (ev.key === "Escape") { rebindingActionId = null; renderShortcutConfigUI(); return; }
      const nextCombo = comboFromEvent(ev);
      if (!nextCombo) return;
      if (RESERVED_OS_COMBOS.has(nextCombo)) {
        if (els.shortcutConfigMsg) els.shortcutConfigMsg.textContent = `${formatCombo(nextCombo)} is reserved by the OS.`;
        return;
      }
      const conflict = SHORTCUT_REGISTRY.find((s) => s.id !== rebindingActionId && shortcutMap[s.id] === nextCombo);
      if (conflict) {
        if (els.shortcutConfigMsg) els.shortcutConfigMsg.textContent = `${formatCombo(nextCombo)} is already bound to ${conflict.label}.`;
        return;
      }
      shortcutMap[rebindingActionId] = nextCombo;
      saveShortcutMap(shortcutMap);
      if (els.shortcutConfigMsg) els.shortcutConfigMsg.textContent = `Updated shortcut to ${formatCombo(nextCombo)}.`;
      rebindingActionId = null;
      renderShortcutConfigUI();
      renderShortcutsDialog();
      return;
    }

    const tag = ev.target?.tagName;
    if (tag === "TEXTAREA" || tag === "SELECT" || (tag === "INPUT" && !["range", "checkbox", "button"].includes(ev.target.type))) return;
    if (eventMatchesCombo(ev, shortcutMap.open_project)) { ev.preventDefault(); void browseNewProjectFolder(); return; }
    if (eventMatchesCombo(ev, shortcutMap.open_settings)) { ev.preventDefault(); void openSettingsModal(); return; }
    if (els.settingsDialog?.open || els.exportDialog?.open || els.shortcutsDialog?.open || els.resetConfirmDialog?.open || els.noticeDialog?.open || els.aboutDialog?.open || els.settingsTreeDialog?.open) return;

    const match = (id) => {
      const def = SHORTCUT_REGISTRY.find((s) => s.id === id);
      return eventMatchesCombo(ev, shortcutMap[id], def?.aliases);
    };
    const hasSelection = Boolean(window.getSelection?.()?.toString());
    const inCropBar = Boolean(ev.target?.closest?.("#cropFloatingBar"));
    const isRangeOrSep = ev.target?.type === "range" || Boolean(ev.target?.closest?.('[role="separator"]'));

    if (match("undo")) {
      ev.preventDefault();
      performUndo();
    } else if (match("redo")) {
      ev.preventDefault();
      performRedo();
    } else if (match("copy_edits") && !hasSelection) {
      if (workspaceMode === "library") {
        ev.preventDefault();
        showToast("Switch to Developer to copy edits", 1800);
      } else {
        els.copyEditsBtn?.click();
      }
    } else if (match("paste_edits") && !hasSelection) {
      if (workspaceMode === "library") {
        ev.preventDefault();
        showToast("Switch to Developer to paste edits", 1800);
      } else {
        els.pasteEditsBtn?.click();
      }
    } else if (match("prev_photo") && workspaceMode === "develop" && !inCropBar && !isRangeOrSep) {
      ev.preventDefault(); stepPhoto(-1);
    } else if (match("next_photo") && workspaceMode === "develop" && !inCropBar && !isRangeOrSep) {
      ev.preventDefault(); stepPhoto(1);
    } else if (match("mark_export") && workspaceMode === "develop") {
      void toggleExportMark(store.activePhoto());
    } else if (match("toggle_crop") && workspaceMode === "develop") {
      if (cropMode) exitCropMode(true); else enterCropMode();
    } else if (match("apply_crop") && cropMode && !inCropBar) {
      ev.preventDefault(); exitCropMode(true);
    } else if (match("zoom_in") && workspaceMode === "develop") {
      ev.preventDefault(); animateZoomStep(() => setZoom(zoomLevel * 1.25));
    } else if (match("zoom_out") && workspaceMode === "develop") {
      ev.preventDefault(); animateZoomStep(() => setZoom(zoomLevel / 1.25));
    } else if (match("toggle_strip") && workspaceMode === "develop") {
      if (store.state.settings.filmstrip_pos === "hidden") {
        let restore = "bottom";
        try { const saved = localStorage.getItem(LAST_STRIP_POS_KEY); if (saved && VALID_STRIP_POS.has(saved) && saved !== "hidden") restore = saved; } catch {}
        applyAppSettings({ filmstrip_pos: restore });
      } else {
        applyAppSettings({ filmstrip_pos: "hidden" });
      }
    } else if (match("show_shortcuts")) {
      renderShortcutsDialog();
      els.shortcutsDialog?.showModal();
    } else if (ev.key === "Escape" && cropMode) {
      exitCropMode(false);
    } else if (match("before_hold") && workspaceMode === "develop" && !ev.repeat) {
      beforeHeld = true;
      els.beforeHoldBtn?.classList.add("btn-primary");
      setViewMode(viewMode);
    }
  });
  window.addEventListener("keyup", (ev) => {
    const def = SHORTCUT_REGISTRY.find((s) => s.id === "before_hold");
    if (eventMatchesCombo(ev, shortcutMap.before_hold, def?.aliases) && beforeHeld) {
      beforeHeld = false;
      els.beforeHoldBtn?.classList.remove("btn-primary");
      setViewMode(viewMode);
    }
  });
  window.addEventListener("blur", () => {
    if (beforeHeld) {
      beforeHeld = false;
      els.beforeHoldBtn?.classList.remove("btn-primary");
      setViewMode(viewMode);
    }
  });
}

function renderShortcutsDialog() {
  const isMac = Boolean(window.bromideDesktop?.isMac ?? /Mac OS X|Macintosh/i.test(navigator.userAgent));
  if (els.shortcutsDialogGrid) {
    els.shortcutsDialogGrid.innerHTML = "";
    for (const s of SHORTCUT_REGISTRY) {
      const kEl = document.createElement("span");
      kEl.textContent = formatCombo(shortcutMap[s.id], isMac);
      const lEl = document.createElement("span");
      lEl.textContent = s.label;
      els.shortcutsDialogGrid.append(kEl, lEl);
    }
  }
  if (els.mouseGesturesGrid) {
    els.mouseGesturesGrid.innerHTML = "";
    for (const [k, desc] of MOUSE_GESTURES) {
      const kEl = document.createElement("span");
      kEl.textContent = k;
      const lEl = document.createElement("span");
      lEl.textContent = desc;
      els.mouseGesturesGrid.append(kEl, lEl);
    }
  }
}

function renderShortcutConfigUI() {
  const list = els.shortcutConfigList;
  if (!list) return;
  const isMac = Boolean(window.bromideDesktop?.isMac ?? /Mac OS X|Macintosh/i.test(navigator.userAgent));
  list.innerHTML = "";
  for (const s of SHORTCUT_REGISTRY) {
    const row = document.createElement("div");
    row.className = "shortcut-config-row";
    const meta = document.createElement("span");
    meta.className = "shortcut-config-label";
    meta.textContent = s.label;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `btn btn-xs shortcut-rebind-btn${rebindingActionId === s.id ? " btn-primary" : ""}`;
    btn.textContent = rebindingActionId === s.id ? "Press keys…" : formatCombo(shortcutMap[s.id], isMac);
    btn.addEventListener("click", () => {
      rebindingActionId = rebindingActionId === s.id ? null : s.id;
      if (els.shortcutConfigMsg) els.shortcutConfigMsg.textContent = rebindingActionId ? `Press new shortcut for "${s.label}" (Esc to cancel)` : "";
      renderShortcutConfigUI();
    });
    row.append(meta, btn);
    list.appendChild(row);
  }
}

/* ---- Boot ---- */

async function bootstrap() {
  try {
    // Load Projects sidebar in parallel so it renders immediately without waiting on 10k-photo payloads.
    void libraryView?.refreshProjects();
    const cfg = await api.getConfig();
    store.state.bootId = cfg.boot_id || "";
    store.state.projectId = cfg.project_id || "";
    store.state.userId = cfg.user_id || "local";
    store.state.sessionToken = getOrCreateWindowSessionToken();
    try {
      const claim = await api.claimSession({
        session_token: store.state.sessionToken,
        project_id: store.state.projectId || undefined,
        force: false,
      });
      if (claim?.session_token) {
        store.state.sessionToken = claim.session_token;
        try { sessionStorage.setItem(SESSION_TOKEN_STORAGE_KEY, claim.session_token); } catch {}
      }
      store.state.sessionEpoch = claim?.session_epoch || 0;
    } catch (err) {
      if (err && err.isConflict) showSessionConflict(err.message);
    }
    await loadWorkspaceData({ initialCfg: cfg });
    waitingInitialSseResync = true;
    events.connect(store.state.sessionToken, store.state.bootId);
  } catch (err) {
    store.setIdleText("Offline · backend unreachable");
    showNoticeModal("Startup Error", err.message, "danger");
  }
}

applySwitchFallback();
initCurveEditor();
initGradingWheel();
initSplitAndZoom();
initCropOverlay();
initPanelResizers();
initDevelopAccordions();
bindSseHandlers();
wireEvents();
if (els.expQuality) syncSliderVisual(els.expQuality, false);
void bootstrap();
