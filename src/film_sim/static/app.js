/* BromideLab · Photochemical RAW + Film Simulation Darkroom */

const SLIDER_GROUPS = {
  light: [
    { key: "exposure_ev", label: "Exposure", min: -3.0, max: 3.0, step: 0.05, def: 0.0, bipolar: true, fmt: v => `${v >= 0 ? "+" : ""}${v.toFixed(2)} EV` },
    { key: "contrast", label: "Contrast", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "highlights", label: "Highlights", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "shadows", label: "Shadows", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "whites", label: "Whites", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "blacks", label: "Blacks", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
  ],
  color: [
    { key: "wb_temp_k", label: "Temp (WB)", min: -2000, max: 2000, step: 25, def: 0, bipolar: true, fmt: v => `${v >= 0 ? "+" : ""}${Math.round(v)} K` },
    { key: "wb_tint", label: "Tint (G↔M)", min: -50, max: 50, step: 1, def: 0, bipolar: true, fmt: v => `${v >= 0 ? "+" : ""}${Math.round(v)}` },
    { key: "vibrance", label: "Vibrance", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "saturation", label: "Saturation", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
  ],
  presence: [
    { key: "clarity", label: "Clarity", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "dehaze", label: "Dehaze", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "sharpening", label: "Capture Sharpen", min: 0, max: 100, step: 1, def: 25, bipolar: false, fmt: v => `${Math.round(v)}` },
    { key: "chroma_nr", label: "Chroma NR (Wavelet)", min: 0, max: 100, step: 1, def: 0, bipolar: false, fmt: v => `${Math.round(v)}` },
    { key: "luma_nr", label: "Luma NR (OIDN GPU)", min: 0, max: 100, step: 1, def: 0, bipolar: false, fmt: v => `${Math.round(v)}` },
  ],
  optics: [
    { key: "bloom", label: "Lens Bloom", min: 0, max: 100, step: 1, def: 0, bipolar: false, fmt: v => `${Math.round(v)}%` },
    { key: "bloom_radius", label: "Bloom Spread", min: 15, max: 100, step: 1, def: 55, bipolar: false, fmt: v => `${Math.round(v)}%` },
    { key: "halation", label: "Halation", min: 0, max: 100, step: 1, def: 12, bipolar: false, fmt: v => `${Math.round(v)}%` },
    { key: "halation_threshold", label: "Halation Threshold", min: 0, max: 100, step: 1, def: 55, bipolar: false, fmt: v => `${Math.round(v)}` },
    { key: "halation_spread", label: "Halation Spread", min: 15, max: 100, step: 1, def: 50, bipolar: false, fmt: v => `${Math.round(v)}%` },
    { key: "vignette", label: "Vignette", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "vignette_midpoint", label: "Vignette Midpoint", min: 15, max: 85, step: 1, def: 50, bipolar: false, fmt: v => `${Math.round(v)}%` },
  ],
  grading: [
    { key: "grade_balance", label: "Balance", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
  ],
  crop: [
    { key: "rotate_deg", label: "Straighten", min: -45, max: 45, step: 0.25, def: 0, bipolar: true, fmt: v => `${v >= 0 ? "+" : ""}${v.toFixed(1)}°` },
  ],
};

const ALL_TOP_SLIDERS = Object.values(SLIDER_GROUPS).flat();

const SIMPLE_SLIDER_KEYS = new Set([
  "exposure_ev",
  "contrast",
  "sharpening",
  "chroma_nr",
  "luma_nr",
  "bloom",
  "halation",
]);

const SETTINGS_STORAGE_KEY = "bromidelab_settings_v1";
const LAST_STRIP_POS_KEY = "bromidelab_last_strip_pos_v1";

const DEFAULT_APP_SETTINGS = {
  theme: "obsidian",
  filmstrip_pos: "bottom",
  rail_pos: "right",
  editor_mode: "complete",
  transparent_mode: false,
  bg_opacity: 84,
  blur_enabled: true,
  blur_radius: 16,
  blur_type: "under-window",
  enabled_stocks: null,
  preview_quality: "medium",
};

const VALID_STRIP_POS = new Set(["bottom", "left", "right", "hidden"]);
const VALID_RAIL_POS = new Set(["right", "left"]);
const VALID_EDITOR_MODES = new Set(["complete", "simple"]);
const VALID_PREVIEW_QUALITIES = new Set(["low", "medium", "high"]);
const VALID_BLUR_TYPES = new Set([
  "under-window",
  "hud",
  "sidebar",
  "popover",
  "fullscreen-ui",
  "header",
  "menu",
  "css-only",
]);

const FALLBACK_THEMES = [
  {
    id: "obsidian",
    name: "BromideLab Obsidian",
    description: "Warm charcoal analog darkroom with amber accents",
    color_scheme: "dark",
    colors: {
      bg: "#0f0e0d", bg_bar: "#161412", bg_panel: "#191714", bg_card: "#221f1c",
      bg_input: "#12100e", bg_hover: "#2c2722", bg_stage: "#141210",
      border: "#2c2823", border_strong: "#474037", text: "#ece6dc", muted: "#a3998d",
      accent: "#e6a83a", accent_contrast: "#141210", teal: "#49b8ad",
      sage: "#8ab87a", crimson: "#e06150", scroll_track: "#141210", scroll_thumb: "#544b41",
    },
  },
  {
    id: "gruvbox-dark",
    name: "Gruvbox Dark",
    description: "Retro warm groove dark palette",
    color_scheme: "dark",
    colors: {
      bg: "#1d2021", bg_bar: "#282828", bg_panel: "#282828", bg_card: "#32302f",
      bg_input: "#1d2021", bg_hover: "#3c3836", bg_stage: "#161819",
      border: "#3c3836", border_strong: "#504945", text: "#ebdbb2", muted: "#a89984",
      accent: "#fabd2f", accent_contrast: "#1d2021", teal: "#8ec07c",
      sage: "#b8bb26", crimson: "#fb4934", scroll_track: "#1d2021", scroll_thumb: "#504945",
    },
  },
  {
    id: "gruvbox-light",
    name: "Gruvbox Light",
    description: "Warm cream archival light table",
    color_scheme: "light",
    colors: {
      bg: "#f2e5bc", bg_bar: "#ebdbb2", bg_panel: "#fbf1c7", bg_card: "#fff8df",
      bg_input: "#ebdbb2", bg_hover: "#e2d3a7", bg_stage: "#161819",
      border: "#d5c4a1", border_strong: "#928374", text: "#3c3836", muted: "#665c54",
      accent: "#b57614", accent_contrast: "#ffffff", teal: "#427b58",
      sage: "#79740e", crimson: "#9d0006", scroll_track: "#ebdbb2", scroll_thumb: "#928374",
    },
  },
  {
    id: "rose-pine",
    name: "Rosé Pine",
    description: "Soho vibes for natural darkroom work",
    color_scheme: "dark",
    colors: {
      bg: "#191724", bg_bar: "#1f1d2e", bg_panel: "#1f1d2e", bg_card: "#26233a",
      bg_input: "#191724", bg_hover: "#312d47", bg_stage: "#14121d",
      border: "#2a273f", border_strong: "#403d52", text: "#e0def4", muted: "#908caa",
      accent: "#ebbcba", accent_contrast: "#191724", teal: "#9ccfd8",
      sage: "#31748f", crimson: "#eb6f92", scroll_track: "#191724", scroll_thumb: "#524f67",
    },
  },
  {
    id: "rose-pine-moon",
    name: "Rosé Pine Moon",
    description: "Midnight dusk variant of Rosé Pine",
    color_scheme: "dark",
    colors: {
      bg: "#232136", bg_bar: "#2a273f", bg_panel: "#2a273f", bg_card: "#393552",
      bg_input: "#232136", bg_hover: "#44415a", bg_stage: "#191724",
      border: "#393552", border_strong: "#56526e", text: "#e0def4", muted: "#908caa",
      accent: "#ea9a97", accent_contrast: "#232136", teal: "#9ccfd8",
      sage: "#3e8fb0", crimson: "#eb6f92", scroll_track: "#232136", scroll_thumb: "#56526e",
    },
  },
  {
    id: "rose-pine-dawn",
    name: "Rosé Pine Dawn",
    description: "Soft morning paper light theme",
    color_scheme: "light",
    colors: {
      bg: "#faf4ed", bg_bar: "#fffaf3", bg_panel: "#fffaf3", bg_card: "#ffffff",
      bg_input: "#f2e9e1", bg_hover: "#eae0d6", bg_stage: "#161819",
      border: "#dfdad9", border_strong: "#9893a5", text: "#575279", muted: "#797593",
      accent: "#d7827e", accent_contrast: "#ffffff", teal: "#286983",
      sage: "#56949f", crimson: "#b4637a", scroll_track: "#f2e9e1", scroll_thumb: "#9893a5",
    },
  },
  {
    id: "catppuccin-mocha",
    name: "Catppuccin Mocha",
    description: "Soothing pastel dark theme",
    color_scheme: "dark",
    colors: {
      bg: "#11111b", bg_bar: "#181825", bg_panel: "#1e1e2e", bg_card: "#262637",
      bg_input: "#181825", bg_hover: "#313244", bg_stage: "#11111b",
      border: "#313244", border_strong: "#45475a", text: "#cdd6f4", muted: "#a6adc8",
      accent: "#fab387", accent_contrast: "#11111b", teal: "#94e2d5",
      sage: "#a6e3a1", crimson: "#f38ba8", scroll_track: "#181825", scroll_thumb: "#585b70",
    },
  },
  {
    id: "catppuccin-latte",
    name: "Catppuccin Latte",
    description: "Crisp daylight pastel chrome",
    color_scheme: "light",
    colors: {
      bg: "#e6e9ef", bg_bar: "#eff1f5", bg_panel: "#eff1f5", bg_card: "#ffffff",
      bg_input: "#dce0e8", bg_hover: "#d2d7e0", bg_stage: "#161819",
      border: "#ccd0da", border_strong: "#8c8fa1", text: "#4c4f69", muted: "#6c6f85",
      accent: "#fe640b", accent_contrast: "#ffffff", teal: "#179299",
      sage: "#40a02b", crimson: "#d20f39", scroll_track: "#dce0e8", scroll_thumb: "#8c8fa1",
    },
  },
  {
    id: "tokyo-night",
    name: "Tokyo Night",
    description: "Neon midnight skyline blue",
    color_scheme: "dark",
    colors: {
      bg: "#16161e", bg_bar: "#1a1b26", bg_panel: "#1a1b26", bg_card: "#24283b",
      bg_input: "#16161e", bg_hover: "#292e42", bg_stage: "#12131a",
      border: "#292e42", border_strong: "#414868", text: "#c0caf5", muted: "#787c99",
      accent: "#7aa2f7", accent_contrast: "#15161e", teal: "#73daca",
      sage: "#9ece6a", crimson: "#f7768e", scroll_track: "#16161e", scroll_thumb: "#414868",
    },
  },
  {
    id: "nord",
    name: "Nord",
    description: "Arctic bluish-slate studio",
    color_scheme: "dark",
    colors: {
      bg: "#242933", bg_bar: "#2e3440", bg_panel: "#2e3440", bg_card: "#3b4252",
      bg_input: "#242933", bg_hover: "#434c5e", bg_stage: "#1c2028",
      border: "#3b4252", border_strong: "#4c566a", text: "#eceff4", muted: "#d8dee9",
      accent: "#88c0d0", accent_contrast: "#242933", teal: "#8fbcbb",
      sage: "#a3be8c", crimson: "#bf616a", scroll_track: "#242933", scroll_thumb: "#4c566a",
    },
  },
  {
    id: "dracula",
    name: "Dracula",
    description: "Classic high-contrast purple & pink",
    color_scheme: "dark",
    colors: {
      bg: "#1e1f29", bg_bar: "#282a36", bg_panel: "#282a36", bg_card: "#343746",
      bg_input: "#1e1f29", bg_hover: "#44475a", bg_stage: "#191a21",
      border: "#44475a", border_strong: "#6272a4", text: "#f8f8f2", muted: "#bd93f9",
      accent: "#ff79c6", accent_contrast: "#1e1f29", teal: "#8be9fd",
      sage: "#50fa7b", crimson: "#ff5555", scroll_track: "#1e1f29", scroll_thumb: "#6272a4",
    },
  },
];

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

const DEFAULT_CURVE = [
  [0.0, 0.0],
  [0.25, 0.25],
  [0.5, 0.5],
  [0.75, 0.75],
  [1.0, 1.0],
];

const $ = (id) => document.getElementById(id);

const els = {
  studioShell: document.querySelector(".studio-shell"),
  workspace: $("workspace"),
  developRail: $("developRail"),
  railResizer: $("railResizer"),
  filmstripBar: $("filmstripBar"),
  stripResizer: $("stripResizer"),
  openSettingsBtn: $("openSettingsBtn"),
  openFilmSettingsBtn: $("openFilmSettingsBtn"),
  simpleResetBtn: $("simpleResetBtn"),
  settingsDialog: $("settingsDialog"),
  settingsNav: $("settingsNav"),
  settingsCloseBtn: $("settingsCloseBtn"),
  settingsDoneBtn: $("settingsDoneBtn"),
  resetSettingsBtn: $("resetSettingsBtn"),
  reloadThemesBtn: $("reloadThemesBtn"),
  customThemesDirCode: $("customThemesDirCode"),
  themesReloadMsg: $("themesReloadMsg"),
  setEnabledStocksGroup: $("setEnabledStocksGroup"),
  enabledStocksCount: $("enabledStocksCount"),
  enabledStocksMsg: $("enabledStocksMsg"),
  enableAllStocksBtn: $("enableAllStocksBtn"),
  setThemeGroup: $("setThemeGroup"),
  setStripPosGroup: $("setStripPosGroup"),
  setRailPosGroup: $("setRailPosGroup"),
  setEditorModeGroup: $("setEditorModeGroup"),
  setPreviewQualityGroup: $("setPreviewQualityGroup"),
  transparencyCapHint: $("transparencyCapHint"),
  setTransparentToggle: $("setTransparentToggle"),
  glassSubControls: $("glassSubControls"),
  setBgOpacityRange: $("setBgOpacityRange"),
  setBgOpacityVal: $("setBgOpacityVal"),
  setBlurToggle: $("setBlurToggle"),
  setBlurRadiusRange: $("setBlurRadiusRange"),
  setBlurRadiusVal: $("setBlurRadiusVal"),
  setBlurTypeSelect: $("setBlurTypeSelect"),
  panelLight: $("panelLight"),
  panelPresence: $("panelPresence"),
  panelOptics: $("panelOptics"),
  shortcutsBtn: $("shortcutsBtn"),
  shortcutsDialog: $("shortcutsDialog"),
  toggleStripBtn: $("toggleStripBtn"),
  folderLabel: $("folderLabel"),
  openProjectBtn: $("openProjectBtn"),
  emptyStage: $("emptyStage"),
  emptyStageTitle: $("emptyStageTitle"),
  emptyStageSub: $("emptyStageSub"),
  emptyOpenProjectBtn: $("emptyOpenProjectBtn"),
  undoBtn: $("undoBtn"),
  redoBtn: $("redoBtn"),
  copyEditsBtn: $("copyEditsBtn"),
  pasteEditsBtn: $("pasteEditsBtn"),
  syncAllBtn: $("syncAllBtn"),
  openExportBtn: $("openExportBtn"),
  resetAllBtn: $("resetAllBtn"),
  reanalyzeBtn: $("reanalyzeBtn"),
  metaFile: $("metaFile"),
  metaExif: $("metaExif"),
  metaDims: $("metaDims"),
  metaEv: $("metaEv"),
  metaClip: $("metaClip"),
  viewSingleBtn: $("viewSingleBtn"),
  viewSplitBtn: $("viewSplitBtn"),
  viewSideBtn: $("viewSideBtn"),
  beforeHoldBtn: $("beforeHoldBtn"),
  cropToolBtn: $("cropToolBtn"),
  activeStockPill: $("activeStockPill"),
  activityStatus: $("activityStatus"),
  activitySpinner: $("activitySpinner"),
  renderTiming: $("renderTiming"),
  zoomFitBtn: $("zoomFitBtn"),
  zoomOutBtn: $("zoomOutBtn"),
  zoomReadout: $("zoomReadout"),
  zoomInBtn: $("zoomInBtn"),
  zoom100Btn: $("zoom100Btn"),
  stage: $("stage"),
  stagePan: $("stagePan"),
  compareFrame: $("compareFrame"),
  stageOrigImg: $("stageOrigImg"),
  wipeAfter: $("wipeAfter"),
  stageEditImg: $("stageEditImg"),
  roiOverlayImg: $("roiOverlayImg"),
  wipeDivider: $("wipeDivider"),
  beforeBadge: $("beforeBadge"),
  afterBadge: $("afterBadge"),
  cropOverlay: $("cropOverlay"),
  cropBox: $("cropBox"),
  cropDimsHint: $("cropDimsHint"),
  cropResetBtn: $("cropResetBtn"),
  cropCancelBtn: $("cropCancelBtn"),
  cropApplyBtn: $("cropApplyBtn"),
  sideFrame: $("sideFrame"),
  sideOrigImg: $("sideOrigImg"),
  sideEditImg: $("sideEditImg"),
  sideEditTag: $("sideEditTag"),
  prevPhotoBtn: $("prevPhotoBtn"),
  photoIndexLabel: $("photoIndexLabel"),
  nextPhotoBtn: $("nextPhotoBtn"),
  markExportBtn: $("markExportBtn"),
  markExportLabel: $("markExportLabel"),
  quickExportBtn: $("quickExportBtn"),
  histCanvas: $("histCanvas"),
  clipShadowLed: $("clipShadowLed"),
  clipHighLed: $("clipHighLed"),
  filmCore: document.querySelector(".film-core"),
  filmModeBar: $("filmModeBar"),
  modeAccurateBtn: $("modeAccurateBtn"),
  modeModernBtn: $("modeModernBtn"),
  stockFamilyBar: $("stockFamilyBar"),
  stockGrid: $("stockGrid"),
  stockStrengthWrap: $("stockStrengthWrap"),
  resetPhotoBtn: $("resetPhotoBtn"),
  curveCanvas: $("curveCanvas"),
  resetCurveBtn: $("resetCurveBtn"),
  hslBandBar: $("hslBandBar"),
  hslActiveBandLabel: $("hslActiveBandLabel"),
  resetHslBandBtn: $("resetHslBandBtn"),
  slidersHsl: $("slidersHsl"),
  wheelCanvas: $("wheelCanvas"),
  wheelReadout: $("wheelReadout"),
  resetZoneWheelBtn: $("resetZoneWheelBtn"),
  rotLeftBtn: $("rotLeftBtn"),
  rotRightBtn: $("rotRightBtn"),
  flipHBtn: $("flipHBtn"),
  toggleCropPanelBtn: $("toggleCropPanelBtn"),
  filmstrip: $("filmstrip"),
  exportDialog: $("exportDialog"),
  expScope: $("expScope"),
  expFormat: $("expFormat"),
  expQuality: $("expQuality"),
  expQualityVal: $("expQualityVal"),
  expMaxEdge: $("expMaxEdge"),
  expOutDir: $("expOutDir"),
  expMarkedSummary: $("expMarkedSummary"),
  expMarkAllBtn: $("expMarkAllBtn"),
  expClearMarksBtn: $("expClearMarksBtn"),
  expProgressWrap: $("expProgressWrap"),
  expProgress: $("expProgress"),
  expStatusText: $("expStatusText"),
  runExportBtn: $("runExportBtn"),
  projectDialog: $("projectDialog"),
  projCloseBtn: $("projCloseBtn"),
  projBrowseBtn: $("projBrowseBtn"),
  projTogglePathBtn: $("projTogglePathBtn"),
  projFilterInput: $("projFilterInput"),
  projPathForm: $("projPathForm"),
  projPathInput: $("projPathInput"),
  projPathPreviewBtn: $("projPathPreviewBtn"),
  projErrorMsg: $("projErrorMsg"),
  projList: $("projList"),
  projPvTitle: $("projPvTitle"),
  projPvPath: $("projPvPath"),
  projPvBadge: $("projPvBadge"),
  projThumbGrid: $("projThumbGrid"),
  projThumbEmpty: $("projThumbEmpty"),
  projPvNote: $("projPvNote"),
  projRemoveSelectedBtn: $("projRemoveSelectedBtn"),
  projOpenSelectedBtn: $("projOpenSelectedBtn"),
  resetConfirmDialog: $("resetConfirmDialog"),
};

// App State
let appConfig = null;
let photos = [];
let activeName = null;
let viewMode = "single";   // single | split | side
let beforeHeld = false;
let cropMode = false;
let tempCrop = null;
let tempAspect = null;
let activeStockFamily = "all";
let activeHslBand = "red";
let activeGradeZone = "shadows"; // shadows | midtones | highlights
let copiedEdits = null;

let zoomLevel = 1.0;
let panX = 0;
let panY = 0;
let roiTimer = null;
let roiAbort = null;
let roiObjectUrl = null;
let roiBox = null;
let roiGen = 0;
let roiEditGen = -1;
let roiPhotoName = null;
let roiResizeObs = null;

let pushTimer = null;
let pushTimerPhotoName = null;
let pushInFlight = false;
const pendingPushNames = new Set();
let editGen = 0;
let zoomAnimTimer = null;
let zoomAnimCleanup = null;
let photoSwitchTimer = null;
let activeDecodeName = null;
let warmPollTimer = null;
let warmPollToken = 0;

const undoStacks = new Map(); // name -> { undo: string[], redo: string[] }
const histOffscreen = document.createElement("canvas");
histOffscreen.width = 160;
histOffscreen.height = 120;
const wheelBgCanvas = document.createElement("canvas");
wheelBgCanvas.width = 164;
wheelBgCanvas.height = 164;

const cloneObj = (o) => JSON.parse(JSON.stringify(o));
const activePhoto = () => photos.find((p) => p.name === activeName) || null;

let themesCatalog = [...FALLBACK_THEMES];
let customThemesDir = ".cache/ui/themes";
let settingsSaveTimer = null;
let didSyncServerSettings = false;
let appearanceCaps = null;
let refreshPanelResizers = null;

function sanitizeSettings(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const theme = typeof src.theme === "string" && src.theme.trim() ? src.theme.trim() : DEFAULT_APP_SETTINGS.theme;
  const filmstrip_pos = VALID_STRIP_POS.has(src.filmstrip_pos) ? src.filmstrip_pos : DEFAULT_APP_SETTINGS.filmstrip_pos;
  const rail_pos = VALID_RAIL_POS.has(src.rail_pos) ? src.rail_pos : DEFAULT_APP_SETTINGS.rail_pos;
  const editor_mode = VALID_EDITOR_MODES.has(src.editor_mode) ? src.editor_mode : DEFAULT_APP_SETTINGS.editor_mode;
  const transparent_mode = Boolean(src.transparent_mode);
  const opNum = Number(src.bg_opacity);
  const bg_opacity = Number.isFinite(opNum) ? Math.round(Math.min(100, Math.max(25, opNum))) : DEFAULT_APP_SETTINGS.bg_opacity;
  const blur_enabled = src.blur_enabled === undefined ? DEFAULT_APP_SETTINGS.blur_enabled : Boolean(src.blur_enabled);
  const radNum = Number(src.blur_radius);
  const blur_radius = Number.isFinite(radNum) ? Math.round(Math.min(40, Math.max(0, radNum))) : DEFAULT_APP_SETTINGS.blur_radius;
  const blur_type = VALID_BLUR_TYPES.has(src.blur_type) ? src.blur_type : DEFAULT_APP_SETTINGS.blur_type;
  let enabled_stocks = null;
  if (Array.isArray(src.enabled_stocks)) {
    const validIds = appConfig && Array.isArray(appConfig.stocks)
      ? new Set(appConfig.stocks.map((s) => s.stock_id))
      : null;
    const deduped = [];
    for (const id of src.enabled_stocks) {
      if (typeof id !== "string" || !id.trim() || deduped.includes(id)) continue;
      if (validIds && !validIds.has(id)) continue;
      deduped.push(id);
    }
    enabled_stocks = deduped.length > 0 ? deduped : null;
  }
  const preview_quality = VALID_PREVIEW_QUALITIES.has(src.preview_quality)
    ? src.preview_quality
    : DEFAULT_APP_SETTINGS.preview_quality;
  return {
    theme,
    filmstrip_pos,
    rail_pos,
    editor_mode,
    transparent_mode,
    bg_opacity,
    blur_enabled,
    blur_radius,
    blur_type,
    enabled_stocks,
    preview_quality,
  };
}

function readStoredSettingsSnapshot() {
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch {
    return null;
  }
}

let cachedThemeSnapshot = (() => {
  const stored = readStoredSettingsSnapshot();
  return stored && stored.themeSnapshot && typeof stored.themeSnapshot === "object"
    ? stored.themeSnapshot
    : null;
})();

let appSettings = sanitizeSettings(readStoredSettingsSnapshot());

let lastVisibleStripPos = (() => {
  if (appSettings.filmstrip_pos !== "hidden") return appSettings.filmstrip_pos;
  try {
    const saved = localStorage.getItem(LAST_STRIP_POS_KEY);
    if (saved && VALID_STRIP_POS.has(saved) && saved !== "hidden") return saved;
  } catch {}
  return "bottom";
})();

function pickContrastText(hex, fallback = "#141210") {
  if (typeof hex !== "string") return fallback;
  const m = hex.trim().match(/^#([0-9a-f]{6})$/i);
  if (!m) return fallback;
  const n = parseInt(m[1], 16);
  const toLin = (c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  const lum = 0.2126 * toLin((n >> 16) & 255) + 0.7152 * toLin((n >> 8) & 255) + 0.0722 * toLin(n & 255);
  return lum > 0.2 ? "#141210" : "#ffffff";
}

function findThemeEntry(themeId) {
  const byCatalog = themesCatalog.find((t) => t && t.id === themeId);
  if (byCatalog) return byCatalog;
  if (cachedThemeSnapshot && cachedThemeSnapshot.id === themeId && cachedThemeSnapshot.colors) {
    return cachedThemeSnapshot;
  }
  return themesCatalog[0] || FALLBACK_THEMES[0];
}

function injectThemeCssVars(themeId) {
  const entry = findThemeEntry(themeId);
  const colors = entry && entry.colors && typeof entry.colors === "object" ? entry.colors : {};
  const rootStyle = document.documentElement.style;
  for (const cssVar of Object.values(THEME_COLOR_VAR_MAP)) {
    rootStyle.removeProperty(cssVar);
  }
  for (const [key, cssVar] of Object.entries(THEME_COLOR_VAR_MAP)) {
    const val = colors[key];
    if (typeof val === "string" && val.trim()) {
      rootStyle.setProperty(cssVar, val.trim());
    }
  }
  if (!colors.accent && typeof colors.amber === "string" && colors.amber.trim()) {
    rootStyle.setProperty("--amber", colors.amber.trim());
  }
  const accentVal = colors.accent || colors.amber;
  if (!colors.accent_contrast && typeof accentVal === "string") {
    rootStyle.setProperty("--accent-contrast", pickContrastText(accentVal));
  }
  if (!colors.sage_contrast && typeof colors.sage === "string") {
    rootStyle.setProperty("--sage-contrast", pickContrastText(colors.sage));
  }
  const colorScheme = entry && entry.color_scheme === "light" ? "light" : "dark";
  cachedThemeSnapshot = {
    id: entry && entry.id ? entry.id : themeId,
    color_scheme: colorScheme,
    colors: { ...colors },
  };
  return cachedThemeSnapshot;
}

function scheduleRemoteSettingsSave(delayMs = 0) {
  clearTimeout(settingsSaveTimer);
  const send = () => {
    settingsSaveTimer = null;
    void fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(appSettings),
    }).catch(() => {});
  };
  if (delayMs > 0) {
    settingsSaveTimer = setTimeout(send, delayMs);
  } else {
    send();
  }
}

function renderThemeCards() {
  if (!els.setThemeGroup) return;
  els.setThemeGroup.innerHTML = "";
  for (const theme of themesCatalog) {
    if (!theme || !theme.id) continue;
    const isAct = theme.id === appSettings.theme;
    const colors = theme.colors || {};
    const scheme = theme.color_scheme === "light" ? "light" : "dark";

    const card = document.createElement("button");
    card.type = "button";
    card.className = "theme-card" + (isAct ? " active" : "");
    card.dataset.themeVal = theme.id;
    card.setAttribute("role", "radio");
    card.setAttribute("aria-checked", isAct ? "true" : "false");
    card.title = theme.description ? `${theme.name} — ${theme.description}` : theme.name;

    const top = document.createElement("span");
    top.className = "theme-card-top";

    const dots = document.createElement("span");
    dots.className = "theme-dots";
    dots.setAttribute("aria-hidden", "true");
    const swatchColors = [
      colors.bg_bar || colors.bg || "#161412",
      colors.accent || colors.amber || "#e6a83a",
      colors.teal || "#49b8ad",
      colors.crimson || colors.text || "#e06150",
    ];
    for (const c of swatchColors) {
      const dot = document.createElement("span");
      dot.className = "theme-dot";
      dot.style.background = c;
      dots.appendChild(dot);
    }

    const badges = document.createElement("span");
    badges.className = "theme-badges";

    const schemeTag = document.createElement("span");
    schemeTag.className = "theme-scheme-tag";
    schemeTag.textContent = scheme === "light" ? "Light" : "Dark";

    const chk = document.createElement("span");
    chk.className = "theme-check";
    chk.setAttribute("aria-hidden", "true");
    chk.textContent = "✓";

    badges.append(schemeTag, chk);
    top.append(dots, badges);

    const name = document.createElement("span");
    name.className = "theme-name";
    name.textContent = theme.name || theme.id;

    card.append(top, name);
    els.setThemeGroup.appendChild(card);
  }
  if (els.customThemesDirCode) {
    els.customThemesDirCode.textContent = customThemesDir || ".cache/ui/themes";
  }
}

function updateTransparencyCapabilityHint(caps) {
  if (!els.transparencyCapHint) return;
  if (caps && caps.transparentWindow) {
    if (caps.supportsVibrancy && caps.isMac) {
      els.transparencyCapHint.textContent = "macOS Vibrancy active · native desktop blur";
      els.transparencyCapHint.classList.add("is-native");
    } else {
      els.transparencyCapHint.textContent = "Desktop transparent window · CSS frost glass";
      els.transparencyCapHint.classList.remove("is-native");
    }
    if (els.setBlurTypeSelect && Array.isArray(caps.blurTypes) && caps.blurTypes.length > 0) {
      const allowed = new Set(caps.blurTypes);
      for (const opt of els.setBlurTypeSelect.options) {
        if (opt.value === "css-only") continue;
        opt.disabled = !caps.supportsVibrancy || !allowed.has(opt.value);
      }
    }
  } else {
    els.transparencyCapHint.textContent = "Browser CSS glass fallback · desktop vibrancy in Electron";
    els.transparencyCapHint.classList.remove("is-native");
  }
}

function isStockEnabled(stockId) {
  return !Array.isArray(appSettings.enabled_stocks) || appSettings.enabled_stocks.includes(stockId);
}

function getEnabledStockIds() {
  if (!appConfig || !Array.isArray(appConfig.stocks)) return [];
  return appConfig.stocks.filter((s) => isStockEnabled(s.stock_id)).map((s) => s.stock_id);
}

function syncEnabledStocksSettingsUI() {
  if (!els.setEnabledStocksGroup || !appConfig || !Array.isArray(appConfig.stocks)) return;
  const total = appConfig.stocks.length;
  let enabledCount = 0;
  for (const input of els.setEnabledStocksGroup.querySelectorAll('input[type="checkbox"][data-stock-toggle]')) {
    const on = isStockEnabled(input.dataset.stockToggle);
    input.checked = on;
    if (on) enabledCount += 1;
  }
  if (els.enabledStocksCount) {
    els.enabledStocksCount.textContent = enabledCount === total ? `All ${total} enabled` : `${enabledCount} / ${total} enabled`;
  }
  if (els.enableAllStocksBtn) {
    els.enableAllStocksBtn.disabled = enabledCount === total;
  }
}

function renderEnabledStocksSettings() {
  if (!els.setEnabledStocksGroup || !appConfig || !Array.isArray(appConfig.stocks)) return;
  els.setEnabledStocksGroup.innerHTML = "";
  for (const stock of appConfig.stocks) {
    const label = document.createElement("label");
    label.className = "stock-toggle-card";
    label.title = stock.tagline ? `${stock.display_name} — ${stock.tagline}` : stock.display_name;

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.dataset.stockToggle = stock.stock_id;
    cb.checked = isStockEnabled(stock.stock_id);

    const meta = document.createElement("span");
    meta.className = "stock-toggle-meta";

    const top = document.createElement("span");
    top.className = "stock-toggle-top";

    const dots = document.createElement("span");
    dots.className = "stock-dots";
    dots.setAttribute("aria-hidden", "true");
    for (const c of stock.swatches || []) {
      const dot = document.createElement("span");
      dot.className = "stock-dot";
      dot.style.background = c;
      dots.appendChild(dot);
    }

    const fam = document.createElement("span");
    fam.className = "stock-toggle-family";
    fam.textContent = stock.family || "c41";

    top.append(dots, fam);

    const name = document.createElement("span");
    name.className = "stock-toggle-name";
    name.textContent = stock.display_name;

    meta.append(top, name);
    label.append(cb, meta);
    els.setEnabledStocksGroup.appendChild(label);
  }
  syncEnabledStocksSettingsUI();
}

function syncSettingsDialogUI() {
  if (els.setThemeGroup) {
    for (const card of els.setThemeGroup.querySelectorAll(".theme-card")) {
      const on = card.dataset.themeVal === appSettings.theme;
      card.classList.toggle("active", on);
      card.setAttribute("aria-checked", on ? "true" : "false");
    }
  }
  if (els.setStripPosGroup) {
    for (const btn of els.setStripPosGroup.querySelectorAll("[data-strip-opt]")) {
      const on = btn.dataset.stripOpt === appSettings.filmstrip_pos;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-checked", on ? "true" : "false");
    }
  }
  if (els.setRailPosGroup) {
    for (const btn of els.setRailPosGroup.querySelectorAll("[data-rail-opt]")) {
      const on = btn.dataset.railOpt === appSettings.rail_pos;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-checked", on ? "true" : "false");
    }
  }
  if (els.setEditorModeGroup) {
    for (const btn of els.setEditorModeGroup.querySelectorAll("[data-mode-opt]")) {
      const on = btn.dataset.modeOpt === appSettings.editor_mode;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-checked", on ? "true" : "false");
    }
  }
  if (els.setPreviewQualityGroup) {
    for (const btn of els.setPreviewQualityGroup.querySelectorAll("[data-quality-opt]")) {
      const on = btn.dataset.qualityOpt === appSettings.preview_quality;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-checked", on ? "true" : "false");
    }
  }
  if (els.setTransparentToggle) {
    els.setTransparentToggle.checked = appSettings.transparent_mode;
  }
  if (els.setBgOpacityRange) {
    els.setBgOpacityRange.value = String(appSettings.bg_opacity);
    els.setBgOpacityRange.disabled = !appSettings.transparent_mode;
    els.setBgOpacityRange.setAttribute("aria-valuetext", `${appSettings.bg_opacity}%`);
    syncSliderVisual(els.setBgOpacityRange, false);
  }
  if (els.setBgOpacityVal) {
    els.setBgOpacityVal.textContent = `${appSettings.bg_opacity}%`;
  }
  if (els.setBlurToggle) {
    els.setBlurToggle.checked = appSettings.blur_enabled;
    els.setBlurToggle.disabled = !appSettings.transparent_mode;
  }
  if (els.setBlurRadiusRange) {
    els.setBlurRadiusRange.value = String(appSettings.blur_radius);
    els.setBlurRadiusRange.disabled = !appSettings.transparent_mode || !appSettings.blur_enabled;
    els.setBlurRadiusRange.setAttribute("aria-valuetext", `${appSettings.blur_radius} px`);
    syncSliderVisual(els.setBlurRadiusRange, false);
  }
  if (els.setBlurRadiusVal) {
    els.setBlurRadiusVal.textContent = `${appSettings.blur_radius} px`;
  }
  if (els.setBlurTypeSelect) {
    els.setBlurTypeSelect.value = appSettings.blur_type;
    els.setBlurTypeSelect.disabled = !appSettings.transparent_mode;
  }
  if (els.glassSubControls) {
    els.glassSubControls.classList.toggle("is-dimmed", !appSettings.transparent_mode);
  }
  if (els.customThemesDirCode) {
    els.customThemesDirCode.textContent = customThemesDir || ".cache/ui/themes";
  }
  syncEnabledStocksSettingsUI();
}

function applyAppSettings(next, { persistRemote = true, persistLocal = true, syncNative = true, debounceRemote = false } = {}) {
  appSettings = sanitizeSettings({ ...appSettings, ...(next || {}) });
  if (themesCatalog.length > 0 && !themesCatalog.some((t) => t.id === appSettings.theme)) {
    const hasSnapshotMatch = cachedThemeSnapshot && cachedThemeSnapshot.id === appSettings.theme;
    if (!hasSnapshotMatch) {
      appSettings.theme = themesCatalog[0].id;
    }
  }
  if (appSettings.filmstrip_pos !== "hidden") {
    lastVisibleStripPos = appSettings.filmstrip_pos;
    try {
      localStorage.setItem(LAST_STRIP_POS_KEY, lastVisibleStripPos);
    } catch {}
  }

  const snapshot = injectThemeCssVars(appSettings.theme);
  const colorScheme = snapshot.color_scheme === "light" ? "light" : "dark";
  const root = document.documentElement;
  root.dataset.theme = appSettings.theme;
  root.dataset.colorScheme = colorScheme;
  root.dataset.stripPos = appSettings.filmstrip_pos;
  root.dataset.railPos = appSettings.rail_pos;
  root.dataset.mode = appSettings.editor_mode;
  root.dataset.transparent = appSettings.transparent_mode ? "true" : "false";

  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.content = colorScheme;

  const uiAlpha = appSettings.transparent_mode ? (appSettings.bg_opacity / 100).toFixed(2) : "1";
  const uiBlur = appSettings.transparent_mode && appSettings.blur_enabled ? `${appSettings.blur_radius}px` : "0px";
  root.style.setProperty("--ui-alpha", uiAlpha);
  root.style.setProperty("--ui-blur", uiBlur);

  const stripVisible = appSettings.filmstrip_pos !== "hidden";
  if (els.studioShell) els.studioShell.classList.toggle("strip-collapsed", !stripVisible);
  if (els.toggleStripBtn) els.toggleStripBtn.setAttribute("aria-pressed", stripVisible ? "true" : "false");

  if (appSettings.editor_mode === "simple") {
    if (els.panelLight) els.panelLight.open = true;
    if (els.panelPresence) els.panelPresence.open = true;
    if (els.panelOptics) els.panelOptics.open = true;
    maybeApplySimpleAutoNr(activePhoto(), { push: persistRemote });
  }

  if (typeof refreshPanelResizers === "function") {
    refreshPanelResizers();
  }
  if (appConfig && els.curveCanvas) {
    drawToneCurve();
  }
  if (zoomLevel > 1.01) {
    requestAnimationFrame(() => {
      clampPan();
      applyZoomTransform();
    });
  }

  syncSettingsDialogUI();
  if (appConfig && els.stockGrid) {
    syncStockFamilyFilter();
  }

  if (persistLocal) {
    try {
      localStorage.setItem(
        SETTINGS_STORAGE_KEY,
        JSON.stringify({ ...appSettings, themeSnapshot: snapshot })
      );
    } catch {}
  }

  if (syncNative) {
    window.bromideDesktop?.setWindowAppearance?.({
      transparentMode: appSettings.transparent_mode,
      bgOpacity: appSettings.bg_opacity,
      blurEnabled: appSettings.blur_enabled,
      blurRadius: appSettings.blur_radius,
      blurType: appSettings.blur_type,
      theme: appSettings.theme,
    });
  }

  if (persistRemote) {
    scheduleRemoteSettingsSave(debounceRemote ? 150 : 0);
  }
}

let activeSettingsTab = "themes";

function setActiveSettingsTab(tabId) {
  const valid = ["themes", "layout", "mode", "films", "glass", "performance"];
  const next = valid.includes(tabId) ? tabId : "themes";
  activeSettingsTab = next;
  if (els.settingsNav) {
    for (const btn of els.settingsNav.querySelectorAll("[data-settings-tab]")) {
      const on = btn.dataset.settingsTab === next;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    }
  }
  if (els.settingsDialog) {
    for (const panel of els.settingsDialog.querySelectorAll("[data-settings-panel]")) {
      panel.hidden = panel.dataset.settingsPanel !== next;
    }
  }
}

function maybeApplySimpleAutoNr(photo, { push = true } = {}) {
  if (!photo || appSettings.editor_mode !== "simple") return false;
  if (!photo.recommended_nr || photo._manualNrOff) return false;
  const ed = photo.state && photo.state.edits;
  if (!ed) return false;
  if (Math.abs(ed.chroma_nr || 0) >= 0.5 || Math.abs(ed.luma_nr || 0) >= 0.5) return false;
  const key = ed.modern_film ? "modern" : "accurate";
  const rec = photo.recommended_nr[key];
  if (!rec) return false;
  ed.chroma_nr = rec.chroma_nr;
  ed.luma_nr = rec.luma_nr;
  if (photo.name === activeName) {
    syncAllDevelopControls(photo);
    if (push) {
      editGen += 1;
      schedulePush(10);
    }
  }
  return true;
}

async function openSettingsModal({ focusSection = null, tab = null } = {}) {
  if (!els.settingsDialog) return;
  if (els.enabledStocksMsg) els.enabledStocksMsg.textContent = "";
  const targetTab = tab || (focusSection === "films" ? "films" : activeSettingsTab);
  setActiveSettingsTab(targetTab);
  syncSettingsDialogUI();
  if (!els.settingsDialog.open) {
    els.settingsDialog.showModal();
  }
  try {
    const caps = await window.bromideDesktop?.getAppearanceCapabilities?.();
    if (caps) {
      appearanceCaps = caps;
      updateTransparencyCapabilityHint(caps);
    } else {
      updateTransparencyCapabilityHint(appearanceCaps);
    }
  } catch {
    updateTransparencyCapabilityHint(appearanceCaps);
  }
}

async function reloadJsonThemes() {
  if (!els.reloadThemesBtn) return;
  els.reloadThemesBtn.disabled = true;
  if (els.themesReloadMsg) els.themesReloadMsg.textContent = "Reloading…";
  try {
    const resp = await fetch("/api/themes/reload", { method: "POST" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    const list = Array.isArray(data) ? data : (Array.isArray(data?.themes) ? data.themes : null);
    if (list && list.length > 0) {
      themesCatalog = list;
    }
    if (data && typeof data.custom_themes_dir === "string" && data.custom_themes_dir) {
      customThemesDir = data.custom_themes_dir;
    }
    applyAppSettings({}, { persistRemote: false, persistLocal: true, syncNative: true });
    renderThemeCards();
    if (els.themesReloadMsg) els.themesReloadMsg.textContent = `Loaded ${themesCatalog.length} themes`;
  } catch {
    if (els.themesReloadMsg) els.themesReloadMsg.textContent = "Reload failed";
  } finally {
    els.reloadThemesBtn.disabled = false;
  }
}

async function applyPreviewQuality(nextQuality) {
  if (!VALID_PREVIEW_QUALITIES.has(nextQuality)) return;
  const changed = appSettings.preview_quality !== nextQuality;
  applyAppSettings({ preview_quality: nextQuality }, { persistRemote: false });
  if (settingsSaveTimer !== null) {
    clearTimeout(settingsSaveTimer);
    settingsSaveTimer = null;
  }
  try {
    await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(appSettings),
    });
  } catch {}
  const p = activePhoto();
  if (changed && p) {
    void pushStateToServer(p);
  }
}

async function resetAppSettings() {
  const prevQuality = appSettings.preview_quality;
  if (els.resetSettingsBtn) els.resetSettingsBtn.disabled = true;
  try {
    const resp = await fetch("/api/settings/reset", { method: "POST" });
    if (resp.ok) {
      const data = await resp.json();
      const next = data && data.settings ? data.settings : data;
      applyAppSettings({ ...DEFAULT_APP_SETTINGS, ...(next || {}) }, {
        persistRemote: false,
        persistLocal: true,
        syncNative: true,
      });
      renderThemeCards();
      if (activePhoto() && appSettings.preview_quality !== prevQuality) {
        void pushStateToServer(activePhoto());
      }
      return;
    }
  } catch {}
  finally {
    if (els.resetSettingsBtn) els.resetSettingsBtn.disabled = false;
  }
  applyAppSettings({ ...DEFAULT_APP_SETTINGS }, {
    persistRemote: true,
    persistLocal: true,
    syncNative: true,
  });
  renderThemeCards();
}

// ---- Native Slider CSS Sync (with bipolar midpoint fill) ----
function syncSliderVisual(input, isBipolar = false) {
  const min = parseFloat(input.min || "0");
  const max = parseFloat(input.max || "100");
  const val = parseFloat(input.value || "0");
  const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
  if (isBipolar) {
    const zeroPct = max > min ? ((0 - min) / (max - min)) * 100 : 50;
    input.style.setProperty("--slider-fill-start", `${Math.min(zeroPct, pct)}%`);
    input.style.setProperty("--slider-fill-end", `${Math.max(zeroPct, pct)}%`);
  } else {
    input.style.setProperty("--slider-fill-start", "0%");
    input.style.setProperty("--slider-fill-end", `${pct}%`);
  }
}

// ---- Undo / Redo History ----
function getHistory(name) {
  if (!undoStacks.has(name)) undoStacks.set(name, { undo: [], redo: [] });
  return undoStacks.get(name);
}

function recordUndoSnapshot(photo, prevEditsSnapshot) {
  if (!photo) return;
  const h = getHistory(photo.name);
  const str = JSON.stringify(prevEditsSnapshot);
  if (h.undo.length === 0 || h.undo[h.undo.length - 1] !== str) {
    h.undo.push(str);
    if (h.undo.length > 40) h.undo.shift();
  }
  h.redo = [];
  syncUndoButtons();
}

function syncUndoButtons() {
  const h = activeName ? getHistory(activeName) : { undo: [], redo: [] };
  els.undoBtn.disabled = h.undo.length === 0;
  els.redoBtn.disabled = h.redo.length === 0;
}

function stepHistory(direction) {
  const photo = activePhoto();
  if (!photo) return;
  const h = getHistory(photo.name);
  const source = direction === "undo" ? h.undo : h.redo;
  const dest = direction === "undo" ? h.redo : h.undo;
  if (source.length === 0) return;

  dest.push(JSON.stringify(photo.state.edits));
  photo.state.edits = JSON.parse(source.pop());
  syncAllDevelopControls(photo);
  editGen += 1;
  schedulePush(10);
  syncUndoButtons();
}

// ---- Build Develop DOM Controls ----
function buildSliderRow(def, onChangeCb, onResetSingleCb) {
  const row = document.createElement("div");
  row.className = "slider-row";
  row.dataset.key = def.key;
  if (SIMPLE_SLIDER_KEYS.has(def.key)) {
    row.dataset.simple = "true";
  }

  const head = document.createElement("div");
  head.className = "slider-head";
  const lbl = document.createElement("label");
  lbl.htmlFor = "sl_" + def.key;
  lbl.textContent = def.label;
  lbl.title = "Double-click to reset";

  const valEl = document.createElement("span");
  valEl.className = "slider-val";
  valEl.id = "val_" + def.key;
  valEl.title = "Double-click to reset";

  head.append(lbl, valEl);

  const input = document.createElement("input");
  input.type = "range";
  input.className = "film-slider";
  input.id = "sl_" + def.key;
  input.min = String(def.min);
  input.max = String(def.max);
  input.step = String(def.step);
  input.value = String(def.def);
  input.dataset.bipolar = def.bipolar ? "1" : "0";
  syncSliderVisual(input, def.bipolar);

  let dragStartEdits = null;
  const beginEdit = () => {
    const p = activePhoto();
    if (p && !dragStartEdits) dragStartEdits = cloneObj(p.state.edits);
  };

  input.addEventListener("pointerdown", beginEdit);
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") beginEdit();
  });

  input.addEventListener("input", () => {
    const val = parseFloat(input.value);
    valEl.textContent = def.fmt(val);
    input.setAttribute("aria-valuetext", def.fmt(val));
    syncSliderVisual(input, def.bipolar);
    onChangeCb(val);
  });

  input.addEventListener("change", () => {
    const p = activePhoto();
    if (p && dragStartEdits) {
      recordUndoSnapshot(p, dragStartEdits);
      dragStartEdits = null;
    }
    if (pushTimer !== null) schedulePush(10);
  });

  const resetSelf = () => {
    const p = activePhoto();
    if (!p) return;
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    input.value = String(def.def);
    valEl.textContent = def.fmt(def.def);
    syncSliderVisual(input, def.bipolar);
    onResetSingleCb(def.def);
  };
  lbl.addEventListener("dblclick", resetSelf);
  valEl.addEventListener("dblclick", resetSelf);
  input.addEventListener("dblclick", resetSelf);

  row.append(head, input);
  return row;
}

function buildDevelopControls() {
  // Stock Strength slider inside Core panel
  const strengthDef = {
    key: "stock_strength",
    label: "Film Sim Intensity",
    min: 0,
    max: 1.5,
    step: 0.05,
    def: 1.0,
    bipolar: false,
    fmt: (v) => `${Math.round(v * 100)}%`,
  };
  els.stockStrengthWrap.innerHTML = "";
  els.stockStrengthWrap.appendChild(
    buildSliderRow(
      strengthDef,
      (v) => updateEditField("stock_strength", v, 70),
      (v) => updateEditField("stock_strength", v, 10)
    )
  );

  // Accordion slider stacks
  const mapTarget = {
    light: $("slidersLight"),
    color: $("slidersColor"),
    presence: $("slidersPresence"),
    optics: $("slidersOptics"),
    grading: $("slidersGrading"),
    crop: $("slidersCrop"),
  };
  for (const [grp, defs] of Object.entries(SLIDER_GROUPS)) {
    const container = mapTarget[grp];
    container.innerHTML = "";
    for (const def of defs) {
      container.appendChild(
        buildSliderRow(
          def,
          (v) => updateEditField(def.key, v, grp === "crop" ? 110 : 75),
          (v) => updateEditField(def.key, v, 10)
        )
      );
    }
  }

  // 8-band HSL Selector & 3 Sliders
  els.hslBandBar.innerHTML = "";
  for (const [band, meta] of Object.entries(HSL_META)) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "hsl-pill";
    b.dataset.band = band;
    b.title = meta.label;
    b.style.background = meta.color;
    b.setAttribute("aria-label", meta.label);
    b.addEventListener("click", () => {
      activeHslBand = band;
      syncHslControls();
    });
    els.hslBandBar.appendChild(b);
  }

  els.slidersHsl.innerHTML = "";
  const hslDefs = [
    { key: "hsl_hue", field: "hue", label: "Hue", min: -30, max: 30, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}°` },
    { key: "hsl_sat", field: "sat", label: "Saturation", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
    { key: "hsl_lum", field: "lum", label: "Luminance", min: -100, max: 100, step: 1, def: 0, bipolar: true, fmt: v => `${v > 0 ? "+" : ""}${Math.round(v)}` },
  ];
  for (const def of hslDefs) {
    els.slidersHsl.appendChild(
      buildSliderRow(
        def,
        (v) => {
          const p = activePhoto();
          if (!p) return;
          p.state.edits.hsl[activeHslBand][def.field] = v;
          editGen += 1;
          schedulePush(75);
        },
        (v) => {
          const p = activePhoto();
          if (!p) return;
          p.state.edits.hsl[activeHslBand][def.field] = v;
          editGen += 1;
          schedulePush(10);
        }
      )
    );
  }

  // Quality readout slider inside Export modal
  els.expQuality.addEventListener("input", () => {
    els.expQualityVal.textContent = els.expQuality.value;
    syncSliderVisual(els.expQuality, false);
  });
  els.expFormat.addEventListener("change", () => {
    const lossless = els.expFormat.value === "png" || els.expFormat.value === "tiff";
    els.expQuality.disabled = lossless;
    els.expQualityVal.textContent = lossless ? "Lossless" : els.expQuality.value;
  });
  syncSliderVisual(els.expQuality, false);
}

function buildStockGrid() {
  els.stockGrid.innerHTML = "";
  for (const stock of appConfig.stocks) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "stock-card";
    card.dataset.stockId = stock.stock_id;
    card.dataset.family = stock.family || "c41";
    card.setAttribute("role", "radio");
    card.setAttribute("aria-checked", "false");
    card.title = `${stock.display_name} — ${stock.tagline}`;

    const dots = document.createElement("div");
    dots.className = "stock-dots";
    for (const c of stock.swatches) {
      const dot = document.createElement("span");
      dot.className = "stock-dot";
      dot.style.background = c;
      dots.appendChild(dot);
    }
    const name = document.createElement("span");
    name.className = "stock-card-name";
    name.textContent = stock.display_name
      .replace(/^(Kodak |Fujifilm |Ilford |Agfa )/, "")
      .replace("Lomography ", "Lomo ")
      .replace("LomoChrome ", "Lomo ")
      .replace("Ektachrome E100", "Ektachrome");
    const cat = document.createElement("span");
    cat.className = "stock-card-cat";
    cat.textContent = stock.category;

    card.append(dots, name, cat);
    card.addEventListener("click", () => {
      const p = activePhoto();
      if (!p || p.state.edits.stock_id === stock.stock_id) return;
      recordUndoSnapshot(p, cloneObj(p.state.edits));
      const prevStock = appConfig.stocks.find((s) => s.stock_id === p.state.edits.stock_id);
      p.state.edits.stock_id = stock.stock_id;
      // Sync stock-native halation profile unless user manually tuned halation away from old stock default
      if (!prevStock || Math.abs(p.state.edits.halation - prevStock.default_halation) < 0.5) {
        p.state.edits.halation = stock.default_halation;
        p.state.edits.halation_threshold = stock.default_halation_thresh;
        p.state.edits.halation_spread = stock.default_halation_spread;
      }
      syncAllDevelopControls(p);
      editGen += 1;
      schedulePush(10);
    });
    els.stockGrid.appendChild(card);
  }
  syncStockFamilyFilter();
}

function syncStockFamilyFilter() {
  const enabledFamilies = new Set();
  for (const card of els.stockGrid.querySelectorAll(".stock-card")) {
    if (isStockEnabled(card.dataset.stockId)) {
      enabledFamilies.add(card.dataset.family);
    }
  }
  if (activeStockFamily !== "all" && !enabledFamilies.has(activeStockFamily)) {
    activeStockFamily = "all";
  }
  for (const tab of els.stockFamilyBar.querySelectorAll("[data-family]")) {
    const fam = tab.dataset.family;
    tab.hidden = fam !== "all" && !enabledFamilies.has(fam);
    tab.classList.toggle("active", fam === activeStockFamily);
  }
  for (const card of els.stockGrid.querySelectorAll(".stock-card")) {
    const enabled = isStockEnabled(card.dataset.stockId);
    const matchesFamily = activeStockFamily === "all" || card.dataset.family === activeStockFamily;
    card.hidden = !(enabled && matchesFamily);
  }
}

function syncStockCards(stockId, modernFilm = false) {
  const stock = appConfig.stocks.find((s) => s.stock_id === stockId);
  const label = stock ? stock.display_name : stockId;
  els.activeStockPill.textContent = modernFilm ? `${label} · Modern` : label;
  els.filmCore.classList.toggle("modern-mode", !!modernFilm);
  els.modeAccurateBtn.classList.toggle("active", !modernFilm);
  els.modeAccurateBtn.setAttribute("aria-checked", !modernFilm ? "true" : "false");
  els.modeModernBtn.classList.toggle("active", !!modernFilm);
  els.modeModernBtn.setAttribute("aria-checked", modernFilm ? "true" : "false");
  for (const btn of els.stockGrid.querySelectorAll(".stock-card")) {
    const on = btn.dataset.stockId === stockId;
    btn.classList.toggle("active", on);
    btn.setAttribute("aria-checked", on ? "true" : "false");
  }
  syncStockFamilyFilter();
}

function syncHslControls() {
  const p = activePhoto();
  els.hslActiveBandLabel.textContent = HSL_META[activeHslBand].label;
  for (const b of els.hslBandBar.querySelectorAll(".hsl-pill")) {
    b.classList.toggle("active", b.dataset.band === activeHslBand);
  }
  const adj = p ? p.state.edits.hsl[activeHslBand] : { hue: 0, sat: 0, lum: 0 };
  const map = [
    ["hsl_hue", adj.hue, v => `${v > 0 ? "+" : ""}${Math.round(v)}°`],
    ["hsl_sat", adj.sat, v => `${v > 0 ? "+" : ""}${Math.round(v)}`],
    ["hsl_lum", adj.lum, v => `${v > 0 ? "+" : ""}${Math.round(v)}`],
  ];
  for (const [k, v, fmt] of map) {
    const sl = $("sl_" + k);
    sl.value = String(v);
    $("val_" + k).textContent = fmt(v);
    syncSliderVisual(sl, true);
  }
}

function syncAllDevelopControls(photo) {
  const ed = photo.state.edits;
  syncStockCards(ed.stock_id, !!ed.modern_film);

  // Stock intensity
  const slSt = $("sl_stock_strength");
  slSt.value = String(ed.stock_strength ?? 1.0);
  $("val_stock_strength").textContent = `${Math.round((ed.stock_strength ?? 1.0) * 100)}%`;
  syncSliderVisual(slSt, false);

  for (const def of ALL_TOP_SLIDERS) {
    const val = Number(ed[def.key] ?? def.def);
    const sl = $("sl_" + def.key);
    sl.value = String(val);
    $("val_" + def.key).textContent = def.fmt(val);
    sl.setAttribute("aria-valuetext", def.fmt(val));
    syncSliderVisual(sl, def.bipolar);
  }

  syncCropAspectButtons(cropMode && tempAspect ? tempAspect : (ed.crop_aspect || "free"));
  for (const b of document.querySelectorAll(".grade-tabs [data-zone]")) {
    b.classList.toggle("active", b.dataset.zone === activeGradeZone);
  }
  syncHslControls();
  drawToneCurve();
  drawGradingWheel();
}

function updateEditField(key, val, delayMs = 75) {
  const p = activePhoto();
  if (!p) return;
  p.state.edits[key] = val;
  editGen += 1;
  if (roiOverlayImgVisible()) clearRoiOverlay();
  schedulePush(delayMs);
}

function roiOverlayImgVisible() {
  return Boolean(els.roiOverlayImg && !els.roiOverlayImg.hidden);
}

// ---- Live RGB + Luma Histogram ----
function computeAndDrawHistogram(imgEl) {
  const canvas = els.histCanvas;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (!imgEl.complete || imgEl.naturalWidth === 0) return;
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
    rB[r] += 1;
    gB[g] += 1;
    bB[b] += 1;
    lB[l] += 1;
    total += 1;
    if (l <= 2) shadClip += 1;
    if (l >= 253) highClip += 1;
  }

  els.clipShadowLed.classList.toggle("shadow-active", shadClip / total > 0.015);
  els.clipHighLed.classList.toggle("high-active", highClip / total > 0.015);

  // Smooth slightly & ignore pure edge spikes for pleasing scale
  let peak = 1;
  for (let k = 4; k < 252; k++) {
    peak = Math.max(peak, rB[k], gB[k], bB[k], lB[k]);
  }
  const scaleY = (H - 6) / (peak * 1.05);

  // Subtle vertical quarters
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.lineWidth = 1;
  for (const frac of [0.25, 0.5, 0.75]) {
    const x = Math.round(frac * W) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
  }

  const drawChannel = (bins, fill) => {
    ctx.beginPath();
    ctx.moveTo(0, H);
    for (let x = 0; x < 256; x++) {
      const px = (x / 255) * W;
      const py = Math.max(2, H - bins[x] * scaleY);
      ctx.lineTo(px, py);
    }
    ctx.lineTo(W, H);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
  };

  ctx.globalCompositeOperation = "screen";
  drawChannel(rB, "rgba(232, 74, 65, 0.45)");
  drawChannel(gB, "rgba(75, 194, 107, 0.42)");
  drawChannel(bB, "rgba(70, 140, 240, 0.45)");
  ctx.globalCompositeOperation = "source-over";
  drawChannel(lB, "rgba(236, 230, 220, 0.16)");
}

// ---- Interactive Tone Curve Editor ----
function evaluateMonotoneCurve(pts, x) {
  if (x <= pts[0][0]) return pts[0][1];
  const n = pts.length;
  if (x >= pts[n - 1][0]) return pts[n - 1][1];
  let idx = 0;
  for (let i = 0; i < n - 1; i++) {
    if (x >= pts[i][0] && x <= pts[i + 1][0]) {
      idx = i;
      break;
    }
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
  const h00 = 2 * t3 - 3 * t2 + 1;
  const h10 = t3 - 2 * t2 + t;
  const h01 = -2 * t3 + 3 * t2;
  const h11 = t3 - t2;
  return Math.max(0, Math.min(1, h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1));
}

function drawToneCurve() {
  const c = els.curveCanvas;
  const ctx = c.getContext("2d");
  const W = c.width;
  const H = c.height;
  ctx.clearRect(0, 0, W, H);

  // Quarter grid & identity diagonal
  ctx.strokeStyle = "rgba(255,255,255,0.08)";
  ctx.lineWidth = 1;
  for (const f of [0.25, 0.5, 0.75]) {
    ctx.beginPath();
    ctx.moveTo(f * W, 0);
    ctx.lineTo(f * W, H);
    ctx.moveTo(0, f * H);
    ctx.lineTo(W, f * H);
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(255,255,255,0.16)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(0, H);
  ctx.lineTo(W, 0);
  ctx.stroke();
  ctx.setLineDash([]);

  const p = activePhoto();
  const pts = p ? p.state.edits.curve_points : DEFAULT_CURVE;
  const curveColor =
    getComputedStyle(document.documentElement).getPropertyValue("--curve-stroke").trim() ||
    getComputedStyle(document.documentElement).getPropertyValue("--amber").trim() ||
    "#e6a83a";

  ctx.strokeStyle = curveColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i <= 120; i++) {
    const x = i / 120;
    const y = evaluateMonotoneCurve(pts, x);
    const px = x * W;
    const py = (1 - y) * H;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  for (let i = 0; i < pts.length; i++) {
    const [x, y] = pts[i];
    ctx.beginPath();
    ctx.arc(x * W, (1 - y) * H, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = "#ece6dc";
    ctx.fill();
    ctx.strokeStyle = curveColor;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

function initCurveEditor() {
  const c = els.curveCanvas;
  let dragIdx = -1;
  let dragSnapshot = null;

  const toNorm = (ev) => {
    const r = c.getBoundingClientRect();
    return [
      Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)),
      Math.max(0, Math.min(1, 1 - (ev.clientY - r.top) / r.height)),
    ];
  };

  c.addEventListener("pointerdown", (ev) => {
    const p = activePhoto();
    if (!p) return;
    const pts = p.state.edits.curve_points;
    const [nx, ny] = toNorm(ev);

    dragSnapshot = cloneObj(p.state.edits);
    let best = -1;
    let bestDist = 0.055;
    for (let i = 0; i < pts.length; i++) {
      const d = Math.hypot(pts[i][0] - nx, pts[i][1] - ny);
      if (d < bestDist) {
        best = i;
        bestDist = d;
      }
    }
    if (best >= 0) {
      dragIdx = best;
    } else if (pts.length < 9 && nx > 0.03 && nx < 0.97) {
      pts.push([nx, ny]);
      pts.sort((a, b) => a[0] - b[0]);
      dragIdx = pts.findIndex((pt) => pt[0] === nx && pt[1] === ny);
      drawToneCurve();
      editGen += 1;
      schedulePush(75);
    }
    if (dragIdx >= 0) c.setPointerCapture(ev.pointerId);
  });

  c.addEventListener("pointermove", (ev) => {
    if (dragIdx < 0) return;
    const p = activePhoto();
    if (!p) return;
    const pts = p.state.edits.curve_points;
    const [nx, ny] = toNorm(ev);
    if (dragIdx === 0) {
      pts[0][0] = 0.0;
      pts[0][1] = ny;
    } else if (dragIdx === pts.length - 1) {
      pts[dragIdx][0] = 1.0;
      pts[dragIdx][1] = ny;
    } else {
      const minX = pts[dragIdx - 1][0] + 0.025;
      const maxX = pts[dragIdx + 1][0] - 0.025;
      pts[dragIdx][0] = Math.max(minX, Math.min(maxX, nx));
      pts[dragIdx][1] = ny;
    }
    drawToneCurve();
    editGen += 1;
    schedulePush(75);
  });

  const endDrag = () => {
    if (dragIdx >= 0 && dragSnapshot) {
      recordUndoSnapshot(activePhoto(), dragSnapshot);
    }
    dragIdx = -1;
    dragSnapshot = null;
  };
  c.addEventListener("pointerup", endDrag);
  c.addEventListener("pointercancel", endDrag);

  c.addEventListener("dblclick", (ev) => {
    const p = activePhoto();
    if (!p) return;
    const pts = p.state.edits.curve_points;
    const [nx, ny] = toNorm(ev);
    for (let i = 1; i < pts.length - 1; i++) {
      if (Math.hypot(pts[i][0] - nx, pts[i][1] - ny) < 0.06) {
        recordUndoSnapshot(p, cloneObj(p.state.edits));
        pts.splice(i, 1);
        drawToneCurve();
        editGen += 1;
        schedulePush(15);
        return;
      }
    }
  });

  els.resetCurveBtn.addEventListener("click", () => {
    const p = activePhoto();
    if (!p) return;
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    p.state.edits.curve_points = cloneObj(DEFAULT_CURVE);
    drawToneCurve();
    editGen += 1;
    schedulePush(10);
  });
}

// ---- Interactive 2D Color Grading Wheel ----
function buildWheelBackground() {
  const c = wheelBgCanvas;
  const ctx = c.getContext("2d");
  const W = c.width;
  const H = c.height;
  const cx = W / 2;
  const cy = H / 2;
  const rad = Math.min(cx, cy) - 4;
  const imgData = ctx.createImageData(W, H);
  const d = imgData.data;

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const dx = x - cx;
      const dy = cy - y;
      const r = Math.hypot(dx, dy) / rad;
      const idx = (y * W + x) * 4;
      if (r <= 1.0) {
        const hue = ((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360;
        const sat = r;
        // HSL-ish disc to RGB (lightness ~ 0.55)
        const cCh = sat * 0.85;
        const hp = hue / 60;
        const xv = cCh * (1 - Math.abs((hp % 2) - 1));
        let rr = 0, gg = 0, bb = 0;
        if (hp < 1) [rr, gg, bb] = [cCh, xv, 0];
        else if (hp < 2) [rr, gg, bb] = [xv, cCh, 0];
        else if (hp < 3) [rr, gg, bb] = [0, cCh, xv];
        else if (hp < 4) [rr, gg, bb] = [0, xv, cCh];
        else if (hp < 5) [rr, gg, bb] = [xv, 0, cCh];
        else [rr, gg, bb] = [cCh, 0, xv];
        const m = 0.25 + (1 - sat) * 0.30;
        d[idx] = Math.round((rr + m) * 255);
        d[idx + 1] = Math.round((gg + m) * 255);
        d[idx + 2] = Math.round((bb + m) * 255);
        d[idx + 3] = 255;
      } else {
        d[idx + 3] = 0;
      }
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

function drawGradingWheel() {
  const c = els.wheelCanvas;
  const ctx = c.getContext("2d");
  const W = c.width;
  const H = c.height;
  const cx = W / 2;
  const cy = H / 2;
  const rad = Math.min(cx, cy) - 4;
  ctx.clearRect(0, 0, W, H);
  ctx.drawImage(wheelBgCanvas, 0, 0);

  ctx.strokeStyle = "rgba(0,0,0,0.35)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, rad, 0, Math.PI * 2);
  ctx.moveTo(cx - 6, cy);
  ctx.lineTo(cx + 6, cy);
  ctx.moveTo(cx, cy - 6);
  ctx.lineTo(cx, cy + 6);
  ctx.stroke();

  const p = activePhoto();
  const hKey = `grade_${activeGradeZone}_hue`;
  const sKey = `grade_${activeGradeZone}_sat`;
  const hue = p ? p.state.edits[hKey] : 45;
  const sat = p ? p.state.edits[sKey] : 0;
  els.wheelReadout.textContent = `Hue ${Math.round(hue)}° · Sat ${Math.round(sat)}%`;

  const angle = (hue * Math.PI) / 180;
  const dist = (sat / 100) * rad;
  const px = cx + dist * Math.cos(angle);
  const py = cy - dist * Math.sin(angle);

  ctx.beginPath();
  ctx.arc(px, py, 6, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.strokeStyle = "#141210";
  ctx.lineWidth = 2;
  ctx.stroke();
}

function initGradingWheel() {
  buildWheelBackground();
  const c = els.wheelCanvas;
  let dragging = false;
  let dragSnap = null;

  const updateFromPointer = (ev) => {
    const p = activePhoto();
    if (!p) return;
    const r = c.getBoundingClientRect();
    const dx = ev.clientX - (r.left + r.width / 2);
    const dy = (r.top + r.height / 2) - ev.clientY;
    const rad = Math.min(r.width, r.height) / 2 - 4;
    const sat = Math.min(100, Math.max(0, (Math.hypot(dx, dy) / rad) * 100));
    const hue = ((Math.atan2(dy, dx) * 180) / Math.PI + 360) % 360;
    p.state.edits[`grade_${activeGradeZone}_hue`] = Math.round(hue);
    p.state.edits[`grade_${activeGradeZone}_sat`] = Math.round(sat);
    drawGradingWheel();
    editGen += 1;
    schedulePush(75);
  };

  c.addEventListener("pointerdown", (ev) => {
    const p = activePhoto();
    if (!p) return;
    dragging = true;
    dragSnap = cloneObj(p.state.edits);
    c.setPointerCapture(ev.pointerId);
    updateFromPointer(ev);
  });
  c.addEventListener("pointermove", (ev) => {
    if (dragging) updateFromPointer(ev);
  });
  const endWheel = () => {
    if (dragging && dragSnap) recordUndoSnapshot(activePhoto(), dragSnap);
    dragging = false;
    dragSnap = null;
  };
  c.addEventListener("pointerup", endWheel);
  c.addEventListener("pointercancel", endWheel);

  for (const btn of document.querySelectorAll(".grade-tabs [data-zone]")) {
    btn.addEventListener("click", () => {
      activeGradeZone = btn.dataset.zone;
      for (const b of document.querySelectorAll(".grade-tabs [data-zone]")) {
        b.classList.toggle("active", b === btn);
      }
      drawGradingWheel();
    });
  }

  els.resetZoneWheelBtn.addEventListener("click", () => {
    const p = activePhoto();
    if (!p) return;
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    p.state.edits[`grade_${activeGradeZone}_sat`] = 0;
    drawGradingWheel();
    editGen += 1;
    schedulePush(10);
  });
}

// ---- Native 1:1 Viewport ROI Overlay ----
function clearRoiOverlay() {
  if (roiTimer !== null) {
    clearTimeout(roiTimer);
    roiTimer = null;
  }
  if (roiAbort) {
    roiAbort.abort();
    roiAbort = null;
  }
  roiGen += 1;
  roiBox = null;
  roiEditGen = -1;
  roiPhotoName = null;
  if (els.roiOverlayImg) {
    els.roiOverlayImg.classList.remove("is-ready");
    els.roiOverlayImg.hidden = true;
    els.roiOverlayImg.removeAttribute("src");
  }
  if (roiObjectUrl) {
    URL.revokeObjectURL(roiObjectUrl);
    roiObjectUrl = null;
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
  const stageRect = els.stage.getBoundingClientRect();
  const imgRect = img.getBoundingClientRect();
  if (imgRect.width <= 1 || imgRect.height <= 1) return null;
  const ix0 = Math.max(stageRect.left, imgRect.left);
  const iy0 = Math.max(stageRect.top, imgRect.top);
  const ix1 = Math.min(stageRect.right, imgRect.right);
  const iy1 = Math.min(stageRect.bottom, imgRect.bottom);
  if (ix1 - ix0 < 12 || iy1 - iy0 < 12) return null;
  const x0 = Math.max(0, Math.min(0.99, (ix0 - imgRect.left) / imgRect.width));
  const y0 = Math.max(0, Math.min(0.99, (iy0 - imgRect.top) / imgRect.height));
  const x1 = Math.max(x0 + 0.01, Math.min(1, (ix1 - imgRect.left) / imgRect.width));
  const y1 = Math.max(y0 + 0.01, Math.min(1, (iy1 - imgRect.top) / imgRect.height));
  const dpr = Math.min(2.5, Math.max(1, window.devicePixelRatio || 1));
  const maxEdge = Math.min(2048, Math.max(512, Math.round(Math.max(ix1 - ix0, iy1 - iy0) * dpr)));
  return { x0, y0, x1, y1, maxEdge };
}

async function fetchRoiNow() {
  const p = activePhoto();
  if (!p || zoomLevel < 1.15 || cropMode || viewMode === "side" || beforeHeld) {
    clearRoiOverlay();
    return;
  }
  if (pushInFlight || pushTimer !== null || pendingPushNames.has(p.name)) {
    roiTimer = setTimeout(() => {
      roiTimer = null;
      void fetchRoiNow();
    }, 120);
    return;
  }
  const vis = computeVisibleRoiBox();
  if (!vis) return;

  if (roiAbort) roiAbort.abort();
  const ctrl = new AbortController();
  roiAbort = ctrl;
  const myGen = ++roiGen;
  const myPhoto = p.name;
  const myEditGen = editGen;

  try {
    const q = new URLSearchParams({
      x0: vis.x0.toFixed(5),
      y0: vis.y0.toFixed(5),
      x1: vis.x1.toFixed(5),
      y1: vis.y1.toFixed(5),
      max_edge: String(vis.maxEdge),
      v: String(myEditGen),
    });
    const resp = await fetch(`/api/photos/${encodeURIComponent(myPhoto)}/roi?${q.toString()}`, {
      signal: ctrl.signal,
      cache: "no-store",
    });
    if (!resp.ok) throw new Error(`ROI HTTP ${resp.status}`);
    const boxHdr = resp.headers.get("X-ROI-Box") || "";
    const parts = boxHdr.split(",").map(Number);
    const actualBox =
      parts.length === 4 && parts.every(Number.isFinite)
        ? { x0: parts[0], y0: parts[1], x1: parts[2], y1: parts[3] }
        : { x0: vis.x0, y0: vis.y0, x1: vis.x1, y1: vis.y1 };

    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const probe = new Image();
    probe.src = url;
    try {
      await probe.decode();
    } catch {
      URL.revokeObjectURL(url);
      throw new Error("ROI decode failed");
    }

    if (
      myGen !== roiGen ||
      myPhoto !== activeName ||
      myEditGen !== editGen ||
      zoomLevel < 1.15 ||
      cropMode ||
      viewMode === "side" ||
      beforeHeld
    ) {
      URL.revokeObjectURL(url);
      return;
    }

    const oldUrl = roiObjectUrl;
    roiObjectUrl = url;
    roiBox = actualBox;
    roiPhotoName = myPhoto;
    roiEditGen = myEditGen;
    els.roiOverlayImg.src = url;
    els.roiOverlayImg.hidden = false;
    placeRoiOverlay();
    els.roiOverlayImg.classList.add("is-ready");
    if (oldUrl) URL.revokeObjectURL(oldUrl);
  } catch (err) {
    if (err && err.name === "AbortError") return;
  } finally {
    if (roiAbort === ctrl) roiAbort = null;
  }
}

function scheduleRoiFetch(delayMs = 220) {
  if (roiTimer !== null) {
    clearTimeout(roiTimer);
    roiTimer = null;
  }
  const p = activePhoto();
  if (!p || zoomLevel < 1.15 || cropMode || viewMode === "side" || beforeHeld) {
    clearRoiOverlay();
    return;
  }
  if (!roiResizeObs && typeof ResizeObserver === "function" && els.stageEditImg) {
    roiResizeObs = new ResizeObserver(() => placeRoiOverlay());
    roiResizeObs.observe(els.stageEditImg);
  }
  roiTimer = setTimeout(() => {
    roiTimer = null;
    void fetchRoiNow();
  }, delayMs);
}

// ---- Stage View Modes, Split Wipe, Zoom & Pan ----
function applyZoomTransform() {
  els.stagePan.style.transform = `translate(${panX}px, ${panY}px) scale(${zoomLevel})`;
  els.zoomReadout.textContent = Math.abs(zoomLevel - 1.0) < 0.02 ? "Fit" : `${Math.round(zoomLevel * 100)}%`;
  els.stage.classList.toggle("is-zoomed", zoomLevel > 1.01 && !cropMode);
  if (zoomLevel >= 1.15 && !cropMode && viewMode !== "side") {
    placeRoiOverlay();
    scheduleRoiFetch(220);
  } else {
    clearRoiOverlay();
  }
}

function clampPan() {
  if (zoomLevel <= 1.01) {
    panX = 0;
    panY = 0;
    return;
  }
  const stageW = els.stage.clientWidth || 1;
  const stageH = els.stage.clientHeight || 1;
  const contentEl = els.compareFrame.hidden ? els.sideFrame : els.compareFrame;
  const baseW = contentEl.offsetWidth || stageW;
  const baseH = contentEl.offsetHeight || stageH;
  const maxPanX = Math.max(48, (baseW * zoomLevel - stageW) * 0.5 + 40);
  const maxPanY = Math.max(48, (baseH * zoomLevel - stageH) * 0.5 + 40);
  panX = Math.max(-maxPanX, Math.min(maxPanX, panX));
  panY = Math.max(-maxPanY, Math.min(maxPanY, panY));
}

function setZoom(nextZoom, clientX = null, clientY = null) {
  const prevZoom = zoomLevel;
  const clamped = Math.max(1.0, Math.min(6.0, nextZoom));
  if (clamped <= 1.02) {
    resetZoom();
    return;
  }
  if (clientX !== null && clientY !== null) {
    const rect = els.stage.getBoundingClientRect();
    const ox = clientX - (rect.left + rect.width * 0.5);
    const oy = clientY - (rect.top + rect.height * 0.5);
    const ratio = clamped / prevZoom;
    panX = ox - (ox - panX) * ratio;
    panY = oy - (oy - panY) * ratio;
  } else {
    const ratio = clamped / prevZoom;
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
  const onEnd = (e) => {
    if (e.target === els.stagePan && e.propertyName === "transform") cleanup();
  };
  zoomAnimCleanup = cleanup;
  els.stagePan.addEventListener("transitionend", onEnd);
  zoomAnimTimer = setTimeout(cleanup, 280);
}

function resetZoom() {
  zoomLevel = 1.0;
  panX = 0;
  panY = 0;
  applyZoomTransform();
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
  els.beforeBadge.hidden = !isSplit && !beforeHeld;
  els.afterBadge.hidden = !isSplit;

  // Before/hold smoothly fades edited overlay out to reveal raw base
  els.compareFrame.classList.toggle("is-before-held", beforeHeld && !cropMode);
  const p = activePhoto();
  if (refresh && p) refreshStageSources(p, false);
  if (zoomLevel >= 1.15 && !cropMode && !showSide && !beforeHeld) {
    scheduleRoiFetch(140);
  } else if (cropMode || showSide) {
    clearRoiOverlay();
  }
}

function initSplitAndZoom() {
  let draggingSplit = false;
  let splitRect = null;

  const updateSplit = (clientX) => {
    if (!splitRect) return;
    const pct = Math.max(2, Math.min(98, ((clientX - splitRect.left) / splitRect.width) * 100));
    els.compareFrame.style.setProperty("--split-pos", `${pct}%`);
  };

  els.wipeDivider.addEventListener("pointerdown", (ev) => {
    ev.stopPropagation();
    draggingSplit = true;
    splitRect = els.compareFrame.getBoundingClientRect();
    els.wipeDivider.setPointerCapture(ev.pointerId);
  });
  els.wipeDivider.addEventListener("pointermove", (ev) => {
    if (draggingSplit) updateSplit(ev.clientX);
  });
  const endSplit = () => { draggingSplit = false; splitRect = null; };
  els.wipeDivider.addEventListener("pointerup", endSplit);
  els.wipeDivider.addEventListener("pointercancel", endSplit);

  // Pinch-to-Zoom (at pointer) & Two-Finger / Cursor Frame Panning
  els.stage.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    if (photos.length === 0) return;
    const dy = ev.deltaMode === 1 ? ev.deltaY * 16 : ev.deltaMode === 2 ? ev.deltaY * 240 : ev.deltaY;
    const dx = ev.deltaMode === 1 ? ev.deltaX * 16 : ev.deltaMode === 2 ? ev.deltaX * 240 : ev.deltaX;

    if (ev.ctrlKey) {
      const clampedDy = Math.max(-50, Math.min(50, dy));
      const factor = Math.exp(-clampedDy * 0.01);
      setZoom(zoomLevel * factor, ev.clientX, ev.clientY);
      return;
    }

    if (zoomLevel > 1.01 && !cropMode) {
      panX -= dx;
      panY -= dy;
      clampPan();
      applyZoomTransform();
    }
  }, { passive: false });

  let panning = false;
  let lastX = 0, lastY = 0;
  els.stage.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 || zoomLevel <= 1.01 || cropMode || ev.target.closest("#wipeDivider")) return;
    panning = true;
    lastX = ev.clientX;
    lastY = ev.clientY;
    els.stage.classList.add("is-panning");
    els.stage.setPointerCapture(ev.pointerId);
  });
  els.stage.addEventListener("pointermove", (ev) => {
    if (!panning) return;
    panX += ev.clientX - lastX;
    panY += ev.clientY - lastY;
    lastX = ev.clientX;
    lastY = ev.clientY;
    clampPan();
    applyZoomTransform();
  });
  const endPan = () => {
    panning = false;
    els.stage.classList.remove("is-panning");
  };
  els.stage.addEventListener("pointerup", endPan);
  els.stage.addEventListener("pointercancel", endPan);

  els.zoomFitBtn.addEventListener("click", () => animateZoomStep(resetZoom));
  els.zoom100Btn.addEventListener("click", () => {
    animateZoomStep(() => {
      const img = els.stageEditImg;
      let targetZoom = 2.0;
      if (img.complete && img.naturalWidth > 0) {
        const dispW = img.getBoundingClientRect().width / Math.max(zoomLevel, 0.1);
        targetZoom = Math.max(1.25, Math.min(6.0, img.naturalWidth / Math.max(100, dispW)));
      }
      panX = 0;
      panY = 0;
      setZoom(targetZoom);
    });
  });
  els.zoomInBtn.addEventListener("click", () => {
    animateZoomStep(() => setZoom(zoomLevel * 1.25));
  });
  els.zoomOutBtn.addEventListener("click", () => {
    animateZoomStep(() => setZoom(zoomLevel / 1.25));
  });

  for (const b of document.querySelectorAll("[data-view]")) {
    b.addEventListener("click", () => setViewMode(b.dataset.view));
  }
  const setBefore = (held) => {
    beforeHeld = held;
    els.beforeHoldBtn.classList.toggle("btn-primary", held);
    setViewMode(viewMode);
  };
  els.beforeHoldBtn.addEventListener("pointerdown", () => setBefore(true));
  els.beforeHoldBtn.addEventListener("pointerup", () => setBefore(false));
  els.beforeHoldBtn.addEventListener("pointerleave", () => { if (beforeHeld) setBefore(false); });
}

// ---- Interactive Crop Overlay ----
function syncCropAspectButtons(aspectStr) {
  const active = aspectStr || "free";
  for (const b of document.querySelectorAll("#cropAspectRow [data-aspect], #aspectRow [data-aspect]")) {
    const match = b.dataset.aspect === active;
    b.classList.toggle("btn-primary", match);
    b.setAttribute("aria-pressed", match ? "true" : "false");
  }
}

function getCropImgRatio() {
  const p = activePhoto();
  const img = els.stageEditImg;
  const isUncroppedLoaded =
    img && img.complete && img.naturalWidth > 0 && img.getAttribute("src")?.includes("uncropped=1");
  if (isUncroppedLoaded) {
    return img.naturalWidth / Math.max(1, img.naturalHeight);
  }
  if (p && p.telemetry && p.telemetry.width > 0 && p.telemetry.height > 0) {
    const oddRot = ((p.state?.edits?.rotate_90 || 0) % 2 + 2) % 2 === 1;
    const w = oddRot ? p.telemetry.height : p.telemetry.width;
    const h = oddRot ? p.telemetry.width : p.telemetry.height;
    return w / Math.max(1, h);
  }
  if (img && img.complete && img.naturalWidth > 0) {
    return img.naturalWidth / Math.max(1, img.naturalHeight);
  }
  return 1.5;
}

function renderCropBox() {
  if (!tempCrop) return;
  els.cropBox.style.left = `${tempCrop.x * 100}%`;
  els.cropBox.style.top = `${tempCrop.y * 100}%`;
  els.cropBox.style.width = `${tempCrop.w * 100}%`;
  els.cropBox.style.height = `${tempCrop.h * 100}%`;
  const pct = `${Math.round(tempCrop.w * 100)}% × ${Math.round(tempCrop.h * 100)}%`;
  const aspectLabel = !tempAspect || tempAspect === "free" ? "Free" : (tempAspect === "original" ? "Orig" : tempAspect);
  els.cropDimsHint.textContent = `${pct} · ${aspectLabel}`;
}

function getAspectNumeric(aspectStr, imgW, imgH) {
  if (!aspectStr || aspectStr === "free") return null;
  if (aspectStr === "original") return imgW / Math.max(1, imgH);
  const [a, b] = aspectStr.split(":").map(Number);
  return a && b ? a / b : null;
}

function fitCropToAspect(aspectStr) {
  const p = activePhoto();
  if (!p) return;
  tempAspect = aspectStr || "free";
  syncCropAspectButtons(tempAspect);
  const imgRatio = getCropImgRatio();
  const ratio = getAspectNumeric(tempAspect, imgRatio, 1);
  if (!ratio) {
    if (cropMode) renderCropBox();
    return;
  }

  const target = tempCrop || {
    x: p.state.edits.crop_x,
    y: p.state.edits.crop_y,
    w: p.state.edits.crop_w,
    h: p.state.edits.crop_h,
  };
  const k = ratio / imgRatio; // w_norm / h_norm
  let nw = target.w;
  let nh = nw / k;
  if (nh > 1.0) {
    nh = 1.0;
    nw = nh * k;
  }
  if (nw > 1.0) {
    nw = 1.0;
    nh = nw / k;
  }
  const cx0 = target.x + target.w / 2;
  const cy0 = target.y + target.h / 2;
  const cx = Math.min(1 - nw, Math.max(0, cx0 - nw / 2));
  const cy = Math.min(1 - nh, Math.max(0, cy0 - nh / 2));
  tempCrop = { x: cx, y: cy, w: nw, h: nh };
  if (cropMode) renderCropBox();
}

function enterCropMode() {
  const p = activePhoto();
  if (!p) return;
  clearRoiOverlay();
  cropMode = true;
  resetZoom();
  els.cropToolBtn.setAttribute("aria-pressed", "true");
  tempCrop = {
    x: p.state.edits.crop_x,
    y: p.state.edits.crop_y,
    w: p.state.edits.crop_w,
    h: p.state.edits.crop_h,
  };
  tempAspect = p.state.edits.crop_aspect || "free";
  syncCropAspectButtons(tempAspect);
  setViewMode(viewMode, { refresh: false });
  els.cropOverlay.hidden = false;
  refreshStageSources(p, true);
  renderCropBox();
}

function exitCropMode(applyChanges) {
  if (!cropMode) return;
  const p = activePhoto();
  if (applyChanges && p && tempCrop) {
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    p.state.edits.crop_x = tempCrop.x;
    p.state.edits.crop_y = tempCrop.y;
    p.state.edits.crop_w = tempCrop.w;
    p.state.edits.crop_h = tempCrop.h;
    p.state.edits.crop_aspect = tempAspect || "free";
    editGen += 1;
    schedulePush(10);
  }
  cropMode = false;
  tempCrop = null;
  tempAspect = null;
  els.cropToolBtn.setAttribute("aria-pressed", "false");
  els.cropOverlay.hidden = true;
  syncCropAspectButtons(p && p.state && p.state.edits ? (p.state.edits.crop_aspect || "free") : "free");
  setViewMode(viewMode);
}

function initCropOverlay() {
  let mode = null;
  let startRect = null;
  let startCrop = null;
  let startX = 0, startY = 0;

  const floatingBar = els.cropOverlay.querySelector(".crop-floating-bar");
  if (floatingBar) {
    floatingBar.addEventListener("pointerdown", (ev) => ev.stopPropagation());
  }

  els.cropBox.addEventListener("pointerdown", (ev) => {
    if (!cropMode || !tempCrop) return;
    ev.stopPropagation();
    const hEl = ev.target.closest(".crop-handle");
    mode = hEl ? hEl.dataset.handle : "move";
    startRect = els.cropOverlay.getBoundingClientRect();
    startCrop = { ...tempCrop };
    startX = ev.clientX;
    startY = ev.clientY;
    els.cropBox.setPointerCapture(ev.pointerId);
  });

  els.cropBox.addEventListener("pointermove", (ev) => {
    if (!mode || !startRect || !startCrop) return;
    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const dx = (ev.clientX - startX) / Math.max(1, startRect.width);
    const dy = (ev.clientY - startY) / Math.max(1, startRect.height);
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

      if (hasW) {
        const nx = clamp(startCrop.x + dx, 0, right0 - minS);
        w = right0 - nx;
        x = nx;
      } else if (hasE) {
        w = clamp(startCrop.w + dx, minS, 1 - startCrop.x);
      }

      if (hasN) {
        const ny = clamp(startCrop.y + dy, 0, bottom0 - minS);
        h = bottom0 - ny;
        y = ny;
      } else if (hasS) {
        h = clamp(startCrop.h + dy, minS, 1 - startCrop.y);
      }

      const aspect = tempAspect || "free";
      const imgRatio = getCropImgRatio();
      const ratio = getAspectNumeric(aspect, imgRatio, 1);
      if (ratio) {
        const k = ratio / imgRatio; // w_norm / h_norm
        if ((hasN || hasS) && !hasW && !hasE) {
          const anchorY = hasN ? bottom0 : startCrop.y;
          const availH = hasN ? bottom0 : 1 - startCrop.y;
          const maxH = Math.min(availH, 1 / k);
          const minH = Math.min(maxH, Math.max(minS, minS / k));
          h = clamp(h, minH, maxH);
          w = h * k;
          const cx0 = startCrop.x + startCrop.w / 2;
          x = clamp(cx0 - w / 2, 0, 1 - w);
          y = hasN ? anchorY - h : anchorY;
        } else if ((hasW || hasE) && !hasN && !hasS) {
          const anchorX = hasW ? right0 : startCrop.x;
          const availW = hasW ? right0 : 1 - startCrop.x;
          const maxW = Math.min(availW, k);
          const minW = Math.min(maxW, Math.max(minS, minS * k));
          w = clamp(w, minW, maxW);
          h = w / k;
          const cy0 = startCrop.y + startCrop.h / 2;
          y = clamp(cy0 - h / 2, 0, 1 - h);
          x = hasW ? anchorX - w : anchorX;
        } else {
          const anchorX = hasW ? right0 : startCrop.x;
          const anchorY = hasN ? bottom0 : startCrop.y;
          const availW = hasW ? right0 : 1 - startCrop.x;
          const availH = hasN ? bottom0 : 1 - startCrop.y;
          const maxW = Math.min(availW, availH * k);
          const minW = Math.min(maxW, Math.max(minS, minS * k));
          const chosenW = Math.abs(dx) >= Math.abs(dy) ? w : h * k;
          w = clamp(chosenW, minW, maxW);
          h = w / k;
          x = hasW ? anchorX - w : anchorX;
          y = hasN ? anchorY - h : anchorY;
        }
      }
    }
    tempCrop = { x, y, w, h };
    renderCropBox();
  });

  const endCropDrag = () => { mode = null; startRect = null; startCrop = null; };
  els.cropBox.addEventListener("pointerup", endCropDrag);
  els.cropBox.addEventListener("pointercancel", endCropDrag);

  els.cropToolBtn.addEventListener("click", () => {
    if (cropMode) exitCropMode(true);
    else enterCropMode();
  });
  els.toggleCropPanelBtn.addEventListener("click", () => {
    if (cropMode) exitCropMode(true);
    else enterCropMode();
  });
  els.cropResetBtn.addEventListener("click", () => {
    if (!cropMode) return;
    tempCrop = { x: 0, y: 0, w: 1, h: 1 };
    tempAspect = "free";
    syncCropAspectButtons("free");
    renderCropBox();
  });
  els.cropApplyBtn.addEventListener("click", () => exitCropMode(true));
  els.cropCancelBtn.addEventListener("click", () => exitCropMode(false));

  for (const b of document.querySelectorAll("#cropAspectRow [data-aspect], #aspectRow [data-aspect]")) {
    b.addEventListener("click", () => {
      const p = activePhoto();
      if (!p) return;
      const chosen = b.dataset.aspect || "free";
      if (!cropMode) enterCropMode();
      fitCropToAspect(chosen);
    });
  }
}

// ---- Server Communication (Serialized State Push) ----
function refreshStageSources(photo, forceUncropped = false) {
  const ts = `?t=${Date.now()}`;
  const uncropParam = forceUncropped || cropMode ? "&uncropped=1" : "";
  const matchOrig = cropMode ? "" : "&match=1";
  const origSrc = `/api/photos/${encodeURIComponent(photo.name)}/original${ts}${matchOrig}`;
  const editSrc = `/api/photos/${encodeURIComponent(photo.name)}/edited${ts}${uncropParam}`;

  els.stageOrigImg.src = origSrc;
  els.stageEditImg.src = editSrc;
  if (viewMode === "side") {
    els.sideOrigImg.src = origSrc;
    els.sideEditImg.src = editSrc;
  }
}

// Foreground-only activity tasks: background jobs (like warming other RAWs) never trigger the topbar spinner.
// When a user selects an undecoded photo, its decode is promoted to the foreground "decode" task.
const activeTasks = new Map();
const ACTIVITY_PRIORITY = [
  "render",
  "decode",
  "reanalyze",
  "syncAll",
  "resetAll",
  "openProject",
  "batchExport",
];
let lastIdleStatus = "Ready";

function renderActivityIndicator() {
  if (!els.activityStatus || !els.renderTiming || !els.activitySpinner) return;
  if (activeTasks.size > 0) {
    let latestLabel = "Processing…";
    let bestRank = -1;
    for (const [key, label] of activeTasks.entries()) {
      const rank = ACTIVITY_PRIORITY.indexOf(key);
      if (rank >= bestRank) {
        bestRank = rank;
        latestLabel = label;
      }
    }
    els.activityStatus.dataset.busy = "true";
    els.activitySpinner.hidden = false;
    els.renderTiming.textContent = latestLabel;
  } else {
    els.activityStatus.dataset.busy = "false";
    els.activitySpinner.hidden = true;
    els.renderTiming.textContent = lastIdleStatus;
  }
}

function setActivityBusy(key, label) {
  activeTasks.set(key, label);
  renderActivityIndicator();
}

function clearActivityBusy(key, idleText = null) {
  activeTasks.delete(key);
  if (idleText !== null) lastIdleStatus = idleText;
  renderActivityIndicator();
}

function setActivityIdle(label) {
  lastIdleStatus = label;
  renderActivityIndicator();
}

function stopWarmStatusPoller() {
  warmPollToken += 1;
  clearTimeout(warmPollTimer);
  warmPollTimer = null;
}

async function pollWarmStatus(myToken) {
  if (myToken !== warmPollToken || !appConfig || !appConfig.raw_dir) return;
  try {
    const resp = await fetch("/api/warm-status");
    if (!resp.ok || myToken !== warmPollToken) return;
    const data = await resp.json();
    if (myToken !== warmPollToken || !appConfig || data.folder !== appConfig.raw_dir) return;

    const cachedSet = new Set(data.cached_names || []);
    for (const photo of photos) {
      if (cachedSet.has(photo.name)) {
        photo.cached = true;
      }
    }

    const cur = activePhoto();
    if (cur && cur.cached && !cur.telemetry && !cur._infoPromise) {
      void ensurePhotoInfo(cur);
    }

    if (data.active && data.total > 0) {
      warmPollTimer = setTimeout(() => void pollWarmStatus(myToken), 450);
    } else {
      warmPollTimer = null;
    }
  } catch {
    if (myToken === warmPollToken) {
      warmPollTimer = setTimeout(() => void pollWarmStatus(myToken), 900);
    }
  }
}

function startWarmStatusPoller() {
  stopWarmStatusPoller();
  if (!photos.length || !appConfig || !appConfig.raw_dir) return;
  if (photos.every((p) => p.cached)) return;
  const myToken = warmPollToken;
  void pollWarmStatus(myToken);
}

function syncProjectToolbarState() {
  const hasPhoto = photos.length > 0 && Boolean(activeName);
  els.copyEditsBtn.disabled = !hasPhoto;
  els.pasteEditsBtn.disabled = !hasPhoto || !copiedEdits;
  els.syncAllBtn.disabled = !hasPhoto;
  els.openExportBtn.disabled = !hasPhoto;
  els.markExportBtn.disabled = !hasPhoto;
  els.quickExportBtn.disabled = !hasPhoto;
  els.resetPhotoBtn.disabled = !hasPhoto;
  els.resetAllBtn.disabled = !hasPhoto;
  els.reanalyzeBtn.disabled = !hasPhoto;
  els.beforeHoldBtn.disabled = !hasPhoto;
  els.cropToolBtn.disabled = !hasPhoto;
  els.zoomFitBtn.disabled = !hasPhoto;
  els.zoomOutBtn.disabled = !hasPhoto;
  els.zoomInBtn.disabled = !hasPhoto;
  els.zoom100Btn.disabled = !hasPhoto;
  if (!hasPhoto) {
    els.undoBtn.disabled = true;
    els.redoBtn.disabled = true;
    els.activeStockPill.textContent = "—";
    syncExportMarksUI();
  }
}

function schedulePush(delayMs = 75) {
  clearTimeout(pushTimer);
  if (roiEditGen >= 0 && roiEditGen !== editGen) {
    clearRoiOverlay();
  }
  pushTimerPhotoName = activeName;
  setActivityBusy("render", "Rendering…");
  pushTimer = setTimeout(() => {
    const targetName = pushTimerPhotoName;
    pushTimer = null;
    pushTimerPhotoName = null;
    const target = photos.find((x) => x.name === targetName) || activePhoto();
    void pushStateToServer(target);
  }, delayMs);
}

async function pushStateToServer(targetPhoto = null) {
  const photo = targetPhoto || activePhoto();
  if (!photo) {
    clearActivityBusy("render");
    return;
  }
  if (pushInFlight) {
    pendingPushNames.add(photo.name);
    setActivityBusy("render", "Rendering…");
    return;
  }
  pushInFlight = true;
  if (pushTimerPhotoName === photo.name) {
    clearTimeout(pushTimer);
    pushTimer = null;
    pushTimerPhotoName = null;
  }

  setActivityBusy("render", "Rendering…");
  const sentGen = editGen;
  const payload = cloneObj(photo.state.edits);

  try {
    const resp = await fetch(`/api/photos/${encodeURIComponent(photo.name)}/state`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      if (photo.name === activeName) setActivityIdle("Render error");
      return;
    }
    const data = await resp.json();
    const sameActive = photo.name === activeName;
    const optimisticMarked = photo._markInFlight ? Boolean(photo.state && photo.state.marked_for_export) : Boolean(data.state.marked_for_export);
    if (!sameActive || editGen === sentGen) {
      photo.state = data.state;
      photo.state.marked_for_export = optimisticMarked;
    } else {
      photo.state.last_render_ms = data.state.last_render_ms;
      pendingPushNames.add(photo.name);
    }

    // Update filmstrip live thumbnail!
    const thumbImg = els.filmstrip.querySelector(`.strip-card[data-name="${CSS.escape(photo.name)}"] img`);
    if (thumbImg) thumbImg.src = `/api/photos/${encodeURIComponent(photo.name)}/thumb?t=${Date.now()}`;

    if (sameActive) {
      refreshStageSources(photo, cropMode);
      setActivityIdle(`${photo.state.last_render_ms} ms`);
      syncStockCards(photo.state.edits.stock_id, !!photo.state.edits.modern_film);
      els.sideEditTag.textContent = `EDITED · ${els.activeStockPill.textContent.toUpperCase()}`;
      if (zoomLevel >= 1.15 && !cropMode && viewMode !== "side" && editGen === sentGen) {
        scheduleRoiFetch(140);
      }
    }
  } catch {
    if (photo.name === activeName) setActivityIdle("Render error");
  } finally {
    pushInFlight = false;
    if (pendingPushNames.size > 0) {
      const [nextName] = pendingPushNames;
      pendingPushNames.delete(nextName);
      const nextPhoto = photos.find((x) => x.name === nextName);
      if (nextPhoto) {
        void pushStateToServer(nextPhoto);
      } else {
        clearActivityBusy("render");
      }
    } else if (pushTimer === null) {
      clearActivityBusy("render");
    }
  }
}

// ---- Export Mark Selection ----
function getMarkedPhotos() {
  return photos.filter((x) => x.state && x.state.marked_for_export);
}

function syncExportMarksUI() {
  const total = photos.length;
  const markedCount = getMarkedPhotos().length;
  const cur = activePhoto();
  const curMarked = Boolean(cur && cur.state && cur.state.marked_for_export);

  if (els.markExportBtn && els.markExportLabel) {
    els.markExportBtn.disabled = !cur;
    els.markExportBtn.setAttribute("aria-pressed", curMarked ? "true" : "false");
    els.markExportLabel.textContent = curMarked ? "Marked for Export" : "Mark for Export";
  }
  if (els.openExportBtn) {
    els.openExportBtn.textContent = markedCount > 0 ? `Export (${markedCount})…` : "Export…";
  }
  if (els.expScope) {
    const markedOpt = els.expScope.querySelector('option[value="marked"]');
    if (markedOpt) markedOpt.textContent = `Marked for Export (${markedCount})`;
  }
  if (els.expMarkedSummary) {
    els.expMarkedSummary.textContent = markedCount === 0
      ? "0 photos marked · check filmstrip thumbnails or press M"
      : `${markedCount} of ${total} photo${total === 1 ? "" : "s"} marked for export`;
  }
  if (els.expMarkAllBtn) els.expMarkAllBtn.disabled = total === 0 || markedCount === total;
  if (els.expClearMarksBtn) els.expClearMarksBtn.disabled = markedCount === 0;
}

async function toggleExportMark(photo, nextState = null) {
  if (!photo || !photo.state) return;
  const prev = Boolean(photo.state.marked_for_export);
  const target = nextState === null ? !prev : Boolean(nextState);
  if (target === prev) return;

  const gen = (photo._markGen || 0) + 1;
  photo._markGen = gen;
  photo._markInFlight = (photo._markInFlight || 0) + 1;
  photo.state.marked_for_export = target;
  renderFilmstripCards();

  try {
    const resp = await fetch(`/api/photos/${encodeURIComponent(photo.name)}/export-mark`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ marked_for_export: target }),
    });
    if (!resp.ok) throw new Error("Failed to save export mark");
    const data = await resp.json();
    if (photo._markGen === gen && data && data.state) {
      photo.state.marked_for_export = Boolean(data.state.marked_for_export);
      renderFilmstripCards();
    }
  } catch {
    if (photo._markGen === gen) {
      photo.state.marked_for_export = prev;
      renderFilmstripCards();
    }
  } finally {
    photo._markInFlight = Math.max(0, (photo._markInFlight || 1) - 1);
  }
}

async function batchSetExportMarks(marked) {
  if (!photos.length) return;
  const target = Boolean(marked);
  const prevByName = new Map(photos.map((p) => [p.name, Boolean(p.state && p.state.marked_for_export)]));
  for (const p of photos) {
    p._markGen = (p._markGen || 0) + 1;
    if (p.state) p.state.marked_for_export = target;
  }
  renderFilmstripCards();

  try {
    const resp = await fetch("/api/batch/export-mark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ marked_for_export: target, target_names: photos.map((p) => p.name) }),
    });
    if (!resp.ok) throw new Error("Failed to update export marks");
    const data = await resp.json();
    for (const item of data.updated || []) {
      const p = photos.find((x) => x.name === item.name);
      if (p && p.state) p.state.marked_for_export = Boolean(item.state.marked_for_export);
    }
    renderFilmstripCards();
  } catch {
    for (const p of photos) {
      if (p.state && prevByName.has(p.name)) p.state.marked_for_export = prevByName.get(p.name);
    }
    renderFilmstripCards();
  }
}

// ---- Photo Selection & Metadata Display ----
function renderFilmstrip() {
  els.filmstrip.innerHTML = "";
  const bust = Date.now();
  for (const p of photos) {
    const card = document.createElement("div");
    card.className = "strip-card";
    card.dataset.name = p.name;
    card.tabIndex = 0;
    card.setAttribute("role", "option");

    const thumb = document.createElement("div");
    thumb.className = "strip-thumb";
    const img = document.createElement("img");
    img.src = `/api/photos/${encodeURIComponent(p.name)}/thumb?t=${bust}`;
    img.alt = p.stem;
    img.loading = "lazy";
    thumb.appendChild(img);

    const markBtn = document.createElement("button");
    markBtn.type = "button";
    markBtn.className = "strip-mark-btn";
    markBtn.textContent = "✓";
    markBtn.title = "Mark for export (M)";
    markBtn.setAttribute("aria-label", `Mark ${p.stem} for export`);
    markBtn.setAttribute("aria-pressed", "false");
    markBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      void toggleExportMark(p);
    });
    markBtn.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.stopPropagation();
      }
    });
    thumb.appendChild(markBtn);

    const meta = document.createElement("div");
    meta.className = "strip-meta";
    const nameEl = document.createElement("span");
    nameEl.className = "strip-name";
    nameEl.textContent = p.stem;
    const badgesEl = document.createElement("span");
    badgesEl.className = "strip-badges";
    meta.append(nameEl, badgesEl);

    card.append(thumb, meta);
    card.addEventListener("click", () => selectPhoto(p.name));
    card.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        selectPhoto(p.name);
      }
    });
    els.filmstrip.appendChild(card);
  }
  renderFilmstripCards();
}

function renderFilmstripCards() {
  const idx = photos.findIndex((p) => p.name === activeName);
  els.photoIndexLabel.textContent = photos.length ? `${Math.max(1, idx + 1)} / ${photos.length}` : "0 / 0";
  els.prevPhotoBtn.disabled = idx <= 0;
  els.nextPhotoBtn.disabled = idx < 0 || idx >= photos.length - 1;

  for (const card of els.filmstrip.querySelectorAll(".strip-card")) {
    const name = card.dataset.name;
    const p = photos.find((x) => x.name === name);
    if (!p) continue;
    const isAct = name === activeName;
    const isMarked = Boolean(p.state && p.state.marked_for_export);
    card.classList.toggle("active", isAct);
    card.classList.toggle("marked", isMarked);
    card.setAttribute("aria-selected", isAct ? "true" : "false");

    const markBtn = card.querySelector(".strip-mark-btn");
    if (markBtn) {
      markBtn.setAttribute("aria-pressed", isMarked ? "true" : "false");
      markBtn.title = isMarked ? "Marked for export (click or M to unmark)" : "Mark for export (M)";
    }

    const badges = card.querySelector(".strip-badges");
    badges.innerHTML = p.state.exported_file ? `<span class="sb-exp">JPG</span>` : "";
  }
  syncExportMarksUI();
}

function applyExifStrip(p) {
  els.metaFile.textContent = p.name;
  const t = p.telemetry;
  if (!t) {
    els.metaExif.textContent = "Analyzing RAW…";
    els.metaExif.title = "";
    els.metaDims.textContent = "—";
    els.metaEv.textContent = "—";
    els.metaClip.textContent = "—";
    return;
  }
  const exifTokens = (t.exif_summary || "—")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  els.metaExif.replaceChildren(
    ...exifTokens.flatMap((tok, idx) => {
      const nodes = [];
      if (idx > 0) {
        const dot = document.createElement("span");
        dot.className = "exif-subdot";
        dot.setAttribute("aria-hidden", "true");
        dot.textContent = "·";
        nodes.push(dot);
      }
      const sp = document.createElement("span");
      sp.className = "exif-tok";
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
  if (!p || p.telemetry || p._infoPromise) return p._infoPromise;
  const needsDecode = !p.cached;
  if (needsDecode) {
    activeDecodeName = p.name;
    setActivityBusy("decode", `Decoding ${p.stem}…`);
  }
  p._infoPromise = fetch(`/api/photos/${encodeURIComponent(p.name)}/info`)
    .then((resp) => (resp.ok ? resp.json() : null))
    .then((data) => {
      if (!data) return;
      p.cached = true;
      p.telemetry = data.telemetry;
      p.recommended_nr = data.recommended_nr;
      if (p.name === activeName) {
        applyExifStrip(p);
        maybeApplySimpleAutoNr(p, { push: true });
      }
    })
    .catch(() => {})
    .finally(() => {
      p._infoPromise = null;
      if (activeDecodeName === p.name) {
        activeDecodeName = null;
        clearActivityBusy("decode");
      }
    });
  return p._infoPromise;
}

function selectPhoto(name) {
  const prev = activePhoto();
  if (prev && prev.name !== name && pushTimer !== null && pushTimerPhotoName === prev.name) {
    clearTimeout(pushTimer);
    pushTimer = null;
    pushTimerPhotoName = null;
    void pushStateToServer(prev);
  }
  const switchingPhoto = !prev || prev.name !== name;
  if (cropMode) exitCropMode(false);
  if (switchingPhoto) clearRoiOverlay();
  activeName = name;
  activeStockFamily = "all";
  activeHslBand = "red";
  activeGradeZone = "shadows";
  resetZoom();
  const p = activePhoto();
  if (!p) return;

  if (switchingPhoto) {
    clearTimeout(photoSwitchTimer);
    els.stage.classList.add("is-photo-switching");
    photoSwitchTimer = setTimeout(() => {
      photoSwitchTimer = null;
      els.stage.classList.remove("is-photo-switching");
    }, 450);
  }

  els.emptyStage.hidden = true;
  refreshStageSources(p, false);
  applyExifStrip(p);
  if (p.cached || p.telemetry) {
    activeDecodeName = null;
    clearActivityBusy("decode");
  } else if (p._infoPromise) {
    activeDecodeName = p.name;
    setActivityBusy("decode", `Decoding ${p.stem}…`);
  }
  if (!p.telemetry) {
    void ensurePhotoInfo(p);
  }
  setActivityIdle("Ready");

  syncAllDevelopControls(p);
  if (p.recommended_nr) {
    maybeApplySimpleAutoNr(p, { push: true });
  }
  els.sideEditTag.textContent = `EDITED · ${els.activeStockPill.textContent.toUpperCase()}`;
  syncProjectToolbarState();
  syncUndoButtons();
  renderFilmstripCards();

  const card = els.filmstrip.querySelector(`.strip-card[data-name="${CSS.escape(name)}"]`);
  if (card) {
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    card.scrollIntoView({ inline: "nearest", block: "nearest", behavior: reduceMotion ? "auto" : "smooth" });
  }
}

// ---- Section Resets, Batch Copy/Sync, Export, Folder Load ----
function resetSection(groupName) {
  const p = activePhoto();
  if (!p) return;
  recordUndoSnapshot(p, cloneObj(p.state.edits));
  const def = appConfig.default_edits;
  if (groupName === "light") {
    for (const k of ["exposure_ev", "contrast", "highlights", "shadows", "whites", "blacks"]) {
      p.state.edits[k] = def[k];
    }
    p.state.edits.curve_points = cloneObj(DEFAULT_CURVE);
  } else if (groupName === "color") {
    for (const k of ["wb_temp_k", "wb_tint", "vibrance", "saturation"]) {
      p.state.edits[k] = def[k];
    }
  } else if (groupName === "presence") {
    for (const k of ["clarity", "dehaze", "sharpening", "chroma_nr", "luma_nr"]) {
      p.state.edits[k] = def[k];
    }
  } else if (groupName === "hsl") {
    p.state.edits.hsl = cloneObj(def.hsl);
  } else if (groupName === "grading") {
    for (const k of ["grade_shadows_hue", "grade_shadows_sat", "grade_midtones_hue", "grade_midtones_sat", "grade_highlights_hue", "grade_highlights_sat", "grade_balance"]) {
      p.state.edits[k] = def[k];
    }
  } else if (groupName === "optics") {
    const stock = appConfig.stocks.find((s) => s.stock_id === p.state.edits.stock_id);
    for (const k of ["vignette", "vignette_midpoint", "bloom", "bloom_radius"]) {
      p.state.edits[k] = def[k];
    }
    p.state.edits.halation = stock ? stock.default_halation : def.halation;
    p.state.edits.halation_threshold = stock ? stock.default_halation_thresh : def.halation_threshold;
    p.state.edits.halation_spread = stock ? stock.default_halation_spread : def.halation_spread;
  } else if (groupName === "crop") {
    for (const k of ["rotate_deg", "rotate_90", "flip_h", "crop_x", "crop_y", "crop_w", "crop_h", "crop_aspect"]) {
      p.state.edits[k] = def[k];
    }
    if (cropMode) {
      tempCrop = { x: 0, y: 0, w: 1, h: 1 };
      renderCropBox();
    }
  }
  syncAllDevelopControls(p);
  editGen += 1;
  schedulePush(10);
}

async function runExportBatch(items, opts) {
  els.expProgressWrap.hidden = false;
  els.expProgress.max = Math.max(1, items.length);
  els.expProgress.value = 0;
  els.runExportBtn.disabled = true;

  let done = 0;
  const failures = [];
  setActivityBusy("batchExport", `Exporting 1/${items.length}…`);
  try {
    for (let i = 0; i < items.length; i += 1) {
      const p = items[i];
      const msg = `Exporting ${i + 1}/${items.length} · ${p.stem}`;
      els.expStatusText.textContent = msg;
      setActivityBusy("batchExport", `Exporting ${i + 1}/${items.length}…`);
      try {
        const resp = await fetch(`/api/photos/${encodeURIComponent(p.name)}/export`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(opts),
        });
        if (!resp.ok) {
          let errMsg = `HTTP ${resp.status}`;
          try {
            const txt = await resp.text();
            try {
              const parsed = JSON.parse(txt);
              if (parsed && parsed.detail) errMsg = parsed.detail;
              else if (txt) errMsg = txt;
            } catch {
              if (txt) errMsg = txt;
            }
          } catch {}
          throw new Error(errMsg);
        }
        const res = await resp.json();
        p.state.exported_file = res.exported_file;
        done += 1;
        els.expProgress.value = i + 1;
        els.expStatusText.textContent = `${done}/${items.length} saved (${res.width}×${res.height}, ${res.size_mb} MB)`;
        renderFilmstripCards();
      } catch (err) {
        failures.push({ name: p.name, error: err && err.message ? err.message : "Export failed" });
        els.expProgress.value = i + 1;
      }
    }

    if (failures.length === 0) {
      clearActivityBusy("batchExport", `Exported ${done} photos`);
    } else {
      const first = failures[0];
      const failText = `${done}/${items.length} saved · ${failures.length} failed (${first.name}: ${first.error})`;
      els.expStatusText.textContent = failText;
      clearActivityBusy("batchExport", `${failures.length} export error${failures.length > 1 ? "s" : ""}`);
    }
  } finally {
    els.runExportBtn.disabled = false;
  }
}

let recentProjects = [];
let selectedPreviewPath = null;
let previewAbort = null;
let previewData = null;

function formatRelDate(epochSec) {
  if (!epochSec) return "";
  const d = new Date(epochSec * 1000);
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfDay = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const diffDays = Math.round((startOfToday - startOfDay) / 86400000);
  if (diffDays <= 0) return "Today";
  if (diffDays === 1) return "Yesterday";
  if (diffDays < 7) return `${diffDays}d ago`;
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

function shortHomePath(fullPath) {
  return String(fullPath || "").replace(/^\/Users\/[^/]+(?=\/|$)/, "~");
}

function clearEmptyWorkspace() {
  stopWarmStatusPoller();
  activeDecodeName = null;
  clearActivityBusy("decode");
  activeName = null;
  els.stageOrigImg.removeAttribute("src");
  els.stageEditImg.removeAttribute("src");
  els.sideOrigImg.removeAttribute("src");
  els.sideEditImg.removeAttribute("src");
  els.metaFile.textContent = "—";
  els.metaExif.textContent = "—";
  els.metaExif.title = "";
  els.metaDims.textContent = "—";
  els.metaEv.textContent = "—";
  els.metaClip.textContent = "—";
  setActivityIdle(appConfig && appConfig.raw_dir ? "Empty folder" : "No project");
  els.clipShadowLed.classList.remove("shadow-active");
  els.clipHighLed.classList.remove("high-active");
  const hctx = els.histCanvas.getContext("2d");
  if (hctx) hctx.clearRect(0, 0, els.histCanvas.width, els.histCanvas.height);

  els.emptyStage.hidden = false;
  if (!appConfig || !appConfig.raw_dir) {
    els.emptyStageTitle.textContent = "No Project Open";
    els.emptyStageSub.textContent = "Open a recent photo project or browse any folder containing Sony .ARW, DNG, or image files.";
  } else {
    els.emptyStageTitle.textContent = "Empty Project Folder";
    els.emptyStageSub.textContent = `No supported RAW or image files found inside "${appConfig.project_name || appConfig.raw_dir}".`;
  }
  syncProjectToolbarState();
}

async function loadWorkspaceData() {
  const [cfgResp, photosResp] = await Promise.all([
    fetch("/api/config"),
    fetch("/api/photos"),
  ]);
  appConfig = await cfgResp.json();
  photos = await photosResp.json();

  if (Array.isArray(appConfig.themes) && appConfig.themes.length > 0) {
    themesCatalog = appConfig.themes;
  }
  if (typeof appConfig.custom_themes_dir === "string" && appConfig.custom_themes_dir) {
    customThemesDir = appConfig.custom_themes_dir;
  }
  if (!didSyncServerSettings) {
    didSyncServerSettings = true;
    const serverSettings =
      appConfig.settings && typeof appConfig.settings === "object"
        ? { ...DEFAULT_APP_SETTINGS, ...appConfig.settings }
        : { ...appSettings };
    applyAppSettings(serverSettings, {
      persistRemote: false,
      persistLocal: true,
      syncNative: true,
    });
    renderThemeCards();
  }

  els.folderLabel.textContent = appConfig.project_name || "No project";
  els.folderLabel.title = appConfig.raw_dir || "No active project";
  els.expOutDir.value = appConfig.export_dir;

  buildStockGrid();
  renderEnabledStocksSettings();
  renderFilmstrip();

  if (photos.length > 0) {
    const keep = photos.find((x) => x.name === activeName);
    selectPhoto(keep ? keep.name : photos[0].name);
    startWarmStatusPoller();
  } else {
    clearEmptyWorkspace();
  }
}

function setProjError(msg) {
  if (!msg) {
    els.projErrorMsg.hidden = true;
    els.projErrorMsg.textContent = "";
    return;
  }
  els.projErrorMsg.textContent = msg;
  els.projErrorMsg.hidden = false;
}

function resetPreviewPane(message = "Click any recent project on the left to inspect its thumbnails before opening.") {
  previewData = null;
  els.projPvTitle.textContent = "Select a project";
  els.projPvPath.textContent = "Choose a recent project or browse any folder.";
  els.projPvBadge.hidden = true;
  els.projThumbGrid.innerHTML = "";
  els.projThumbEmpty.textContent = message;
  els.projThumbEmpty.hidden = false;
  els.projPvNote.textContent = "Embedded previews · background RAW decode";
  els.projRemoveSelectedBtn.disabled = true;
  els.projOpenSelectedBtn.disabled = true;
  els.projOpenSelectedBtn.textContent = "Open Project";
}

function renderProjectList() {
  const q = els.projFilterInput.value.trim().toLowerCase();
  const visible = recentProjects.filter((p) => {
    if (!q) return true;
    return `${p.name} ${p.path}`.toLowerCase().includes(q);
  });

  els.projList.innerHTML = "";
  if (visible.length === 0) {
    const empty = document.createElement("div");
    empty.className = "proj-thumb-empty";
    empty.textContent = recentProjects.length
      ? "No recent projects match your filter."
      : "No recent projects yet. Click + Browse Folder… to open your first folder.";
    els.projList.appendChild(empty);
    return;
  }

  for (const proj of visible) {
    const row = document.createElement("div");
    row.className = "proj-item";
    if (selectedPreviewPath === proj.path) row.classList.add("selected");
    row.dataset.path = proj.path;
    row.tabIndex = 0;
    row.setAttribute("role", "option");
    row.setAttribute("aria-selected", selectedPreviewPath === proj.path ? "true" : "false");

    const main = document.createElement("div");
    main.className = "proj-item-main";

    const titleRow = document.createElement("div");
    titleRow.className = "proj-item-title-row";

    const nameEl = document.createElement("span");
    nameEl.className = "proj-item-name";
    nameEl.textContent = proj.name;
    titleRow.appendChild(nameEl);

    if (proj.active) {
      const b = document.createElement("span");
      b.className = "tag-pill teal";
      b.textContent = "Open";
      titleRow.appendChild(b);
    } else if (!proj.exists) {
      const b = document.createElement("span");
      b.className = "tag-pill crimson";
      b.textContent = "Missing";
      titleRow.appendChild(b);
    } else if (proj.last_stock_name) {
      const b = document.createElement("span");
      b.className = "tag-pill amber";
      b.textContent = proj.last_stock_name;
      titleRow.appendChild(b);
    }

    const pathEl = document.createElement("div");
    pathEl.className = "proj-item-path";
    pathEl.textContent = shortHomePath(proj.path);
    pathEl.title = proj.path;

    main.appendChild(titleRow);
    main.appendChild(pathEl);

    const side = document.createElement("div");
    side.className = "proj-item-side";

    const stats = document.createElement("div");
    stats.className = "proj-item-stats";
    const countLine = proj.exists
      ? `${proj.total_count} photo${proj.total_count === 1 ? "" : "s"}`
      : "Offline";
    const subParts = [];
    if (proj.exists && proj.edited_count > 0) subParts.push(`${proj.edited_count} edited`);
    const rel = formatRelDate(proj.last_opened);
    if (rel) subParts.push(rel);
    stats.innerHTML = "";
    const line1 = document.createElement("div");
    line1.textContent = countLine;
    const line2 = document.createElement("div");
    line2.textContent = subParts.join(" · ") || "—";
    stats.appendChild(line1);
    stats.appendChild(line2);

    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "proj-remove-btn";
    removeBtn.textContent = "×";
    removeBtn.title = "Remove from Recent Projects (keeps files on disk)";
    removeBtn.setAttribute("aria-label", `Remove ${proj.name} from Recent Projects`);
    removeBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      void removeRecentProject(proj.path);
    });

    side.appendChild(stats);
    side.appendChild(removeBtn);

    row.appendChild(main);
    row.appendChild(side);

    row.addEventListener("click", () => {
      void selectProjectForPreview(proj.path);
    });
    row.addEventListener("dblclick", () => {
      if (proj.exists) void openProjectByPath(proj.path);
    });
    row.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        if (selectedPreviewPath === proj.path && proj.exists && ev.key === "Enter") {
          void openProjectByPath(proj.path);
        } else {
          void selectProjectForPreview(proj.path);
        }
      }
    });

    els.projList.appendChild(row);
  }
}

async function selectProjectForPreview(folderPath) {
  selectedPreviewPath = folderPath;
  for (const row of els.projList.querySelectorAll(".proj-item")) {
    const match = row.dataset.path === folderPath;
    row.classList.toggle("selected", match);
    row.setAttribute("aria-selected", match ? "true" : "false");
  }

  if (previewAbort) previewAbort.abort();
  const controller = new AbortController();
  previewAbort = controller;

  setProjError("");
  els.projRemoveSelectedBtn.disabled = !recentProjects.some((r) => r.path === folderPath);
  els.projOpenSelectedBtn.disabled = true;
  els.projOpenSelectedBtn.textContent = "Loading preview…";

  try {
    const resp = await fetch(
      `/api/projects/preview?path=${encodeURIComponent(folderPath)}&limit=12`,
      { signal: controller.signal }
    );
    if (!resp.ok) {
      throw new Error("Could not inspect project folder");
    }
    const data = await resp.json();
    if (selectedPreviewPath !== folderPath) return;

    previewData = data;
    els.projPvTitle.textContent = data.name;
    els.projPvPath.textContent = data.path;
    els.projPvBadge.hidden = false;
    const isRegistered = recentProjects.some((r) => r.path === folderPath || r.path === data.path);
    els.projRemoveSelectedBtn.disabled = !isRegistered;

    if (!data.exists) {
      els.projPvBadge.className = "tag-pill crimson";
      els.projPvBadge.textContent = "Folder unavailable";
      els.projThumbGrid.innerHTML = "";
      els.projThumbEmpty.textContent = `Folder not found on disk (${data.path}). Reconnect drive or click Remove Project to unregister it.`;
      els.projThumbEmpty.hidden = false;
      els.projPvNote.textContent = "Files missing or drive disconnected · files untouched on disk";
      els.projOpenSelectedBtn.disabled = true;
      els.projOpenSelectedBtn.textContent = "Unavailable";
      return;
    }

    const parts = [];
    if (data.raw_count) parts.push(`${data.raw_count} RAW`);
    if (data.other_count) parts.push(`${data.other_count} IMG`);
    if (!parts.length) parts.push("0 photos");
    if (data.edited_count) parts.push(`${data.edited_count} edited`);
    els.projPvBadge.className = data.edited_count ? "tag-pill teal" : "tag-pill";
    els.projPvBadge.textContent = parts.join(" · ");

    els.projThumbGrid.innerHTML = "";
    if (!data.items.length) {
      els.projThumbEmpty.textContent = "No supported RAW (.ARW, .DNG…) or image files found inside this folder.";
      els.projThumbEmpty.hidden = false;
      els.projPvNote.textContent = "Folder contains 0 supported images";
    } else {
      els.projThumbEmpty.hidden = true;
      let idx = 0;
      for (const item of data.items) {
        const stockName = item.stock_name || "Camera Neutral";
        const card = document.createElement("div");
        card.className = "proj-thumb-card";
        card.style.setProperty("--stagger", String(Math.min(idx++, 11)));
        card.title = `${item.name} · ${stockName}${item.modern_film ? " (Modern Film)" : ""}`;

        const img = document.createElement("img");
        img.src = `/api/projects/thumb?path=${encodeURIComponent(data.path)}&name=${encodeURIComponent(item.name)}`;
        img.alt = `${stockName} preview`;
        img.loading = "eager";
        card.appendChild(img);

        const cap = document.createElement("div");
        cap.className = "proj-thumb-cap";
        const pill = document.createElement("div");
        pill.className = "pt-stock";
        if (item.stock_id === "neutral" && !item.has_edit) {
          pill.classList.add("is-neutral");
        }

        const dot = document.createElement("span");
        dot.className = "pt-dot";
        dot.style.backgroundColor = item.stock_color || "#8c8276";
        pill.appendChild(dot);

        const nameSpan = document.createElement("span");
        nameSpan.className = "pt-stock-name";
        nameSpan.textContent = stockName;
        pill.appendChild(nameSpan);

        if (item.modern_film) {
          const modSpan = document.createElement("span");
          modSpan.className = "pt-modern";
          modSpan.textContent = "✦";
          pill.appendChild(modSpan);
        }

        cap.appendChild(pill);
        card.appendChild(cap);
        els.projThumbGrid.appendChild(card);
      }

      if (data.remaining_count > 0) {
        els.projPvNote.textContent = `Showing ${data.items.length} of ${data.total_count} (+${data.remaining_count} more)`;
      } else {
        els.projPvNote.textContent = `${data.total_count} photo${data.total_count === 1 ? "" : "s"} · previews ready`;
      }
    }

    els.projOpenSelectedBtn.disabled = false;
    els.projOpenSelectedBtn.textContent = data.active ? "Return to Project" : "Open Project";
  } catch (err) {
    if (err && err.name === "AbortError") return;
    resetPreviewPane("Unable to preview folder thumbnails.");
  }
}

async function openProjectByPath(folderPath) {
  const cleanPath = String(folderPath || "").trim();
  if (!cleanPath) return;

  setProjError("");
  els.projOpenSelectedBtn.disabled = true;
  els.projOpenSelectedBtn.textContent = "Opening…";
  setActivityBusy("openProject", "Opening project…");

  try {
    const resp = await fetch("/api/projects/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder_path: cleanPath }),
    });
    if (!resp.ok) {
      let detail = `Failed to open folder (${resp.status})`;
      try {
        const body = await resp.json();
        if (body && body.detail) detail = body.detail;
      } catch {}
      setProjError(detail);
      els.projOpenSelectedBtn.disabled = false;
      els.projOpenSelectedBtn.textContent = "Open Project";
      clearActivityBusy("openProject", appConfig && appConfig.raw_dir ? "Ready" : "No project");
      return;
    }

    activeName = null;
    if (els.projectDialog.open) els.projectDialog.close("opened");
    await loadWorkspaceData();
    clearActivityBusy("openProject");
  } catch (err) {
    setProjError(err && err.message ? err.message : "Failed to open project");
    els.projOpenSelectedBtn.disabled = false;
    els.projOpenSelectedBtn.textContent = "Open Project";
    clearActivityBusy("openProject", "Open failed");
  }
}

async function removeRecentProject(folderPath) {
  const targetPath = String(folderPath || "").trim();
  if (!targetPath) return;
  try {
    const resp = await fetch("/api/projects/remove", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ folder_path: targetPath }),
    });
    if (!resp.ok) return;
    const data = await resp.json();
    recentProjects = data.projects || [];

    if (data.cleared_active) {
      stopWarmStatusPoller();
      if (appConfig) {
        appConfig.raw_dir = null;
        appConfig.project_name = null;
      }
      photos = [];
      undoStacks.clear();
      els.folderLabel.textContent = "No project";
      els.folderLabel.title = "No active project";
      renderFilmstrip();
      clearEmptyWorkspace();
    }

    if (selectedPreviewPath === targetPath || !recentProjects.some((p) => p.path === selectedPreviewPath)) {
      selectedPreviewPath = recentProjects[0] ? recentProjects[0].path : null;
    }
    renderProjectList();
    if (selectedPreviewPath) {
      await selectProjectForPreview(selectedPreviewPath);
    } else {
      resetPreviewPane("Project removed from BromideLab (photos & folder remain safely on disk).");
    }
    if (els.projectDialog.open) {
      els.projPvNote.textContent = "Removed from BromideLab · photos & folder untouched on disk";
    }
    if (data.cleared_active) {
      setActivityIdle("Project removed");
    }
  } catch {}
}

async function browseNewProjectFolder() {
  setProjError("");
  try {
    if (window.bromideDesktop && typeof window.bromideDesktop.pickFolder === "function") {
      const picked = await window.bromideDesktop.pickFolder();
      if (picked && !picked.cancelled && picked.folderPath) {
        await openProjectByPath(picked.folderPath);
      }
      return;
    }
    const resp = await fetch("/api/folder/pick?open_now=0", { method: "POST" });
    const res = await resp.json();
    if (res && !res.cancelled && res.folder_path) {
      await openProjectByPath(res.folder_path);
    }
  } catch {
    els.projPathForm.hidden = false;
    els.projTogglePathBtn.setAttribute("aria-expanded", "true");
    els.projPathInput.focus();
  }
}

async function openProjectModal() {
  setProjError("");
  els.projFilterInput.value = "";
  els.projPathForm.hidden = true;
  els.projTogglePathBtn.setAttribute("aria-expanded", "false");
  els.projPathInput.value = (appConfig && appConfig.raw_dir) || "";
  if (!els.projectDialog.open) {
    els.projectDialog.showModal();
  }

  try {
    const resp = await fetch("/api/projects");
    const data = await resp.json();
    recentProjects = data.projects || [];
    const activeProj = recentProjects.find((p) => p.active);
    const defaultPick = activeProj || recentProjects[0] || null;
    selectedPreviewPath = defaultPick ? defaultPick.path : null;
    renderProjectList();
    if (selectedPreviewPath) {
      void selectProjectForPreview(selectedPreviewPath);
    } else {
      resetPreviewPane();
    }
  } catch {
    recentProjects = [];
    renderProjectList();
    resetPreviewPane("Could not load recent projects.");
  }
}

function wireEvents() {
  // Compute histogram and clear photo-switch settle state on image decode
  els.stageEditImg.addEventListener("load", () => {
    computeAndDrawHistogram(els.stageEditImg);
    clearTimeout(photoSwitchTimer);
    photoSwitchTimer = null;
    requestAnimationFrame(() => els.stage.classList.remove("is-photo-switching"));
    if (cropMode) renderCropBox();
    placeRoiOverlay();
  });
  els.stageEditImg.addEventListener("error", () => {
    clearTimeout(photoSwitchTimer);
    photoSwitchTimer = null;
    els.stage.classList.remove("is-photo-switching");
  });

  // Accurate vs Modern Film Recreation Toggle (auto-populates calibrated NR when NR was untouched)
  for (const btn of els.filmModeBar.querySelectorAll("[data-modern]")) {
    btn.addEventListener("click", () => {
      const p = activePhoto();
      const targetModern = btn.dataset.modern === "true";
      if (!p || !!p.state.edits.modern_film === targetModern) return;
      recordUndoSnapshot(p, cloneObj(p.state.edits));
      const ed = p.state.edits;
      const recMod = p.recommended_nr && p.recommended_nr.modern ? p.recommended_nr.modern : { chroma_nr: 80, luma_nr: 35 };
      if (targetModern && Math.abs(ed.chroma_nr || 0) < 0.5 && Math.abs(ed.luma_nr || 0) < 0.5) {
        ed.chroma_nr = recMod.chroma_nr;
        ed.luma_nr = recMod.luma_nr;
      } else if (!targetModern && Math.abs((ed.chroma_nr || 0) - recMod.chroma_nr) < 0.5 && Math.abs((ed.luma_nr || 0) - recMod.luma_nr) < 0.5) {
        ed.chroma_nr = 0;
        ed.luma_nr = 0;
      }
      ed.modern_film = targetModern;
      syncAllDevelopControls(p);
      els.sideEditTag.textContent = `EDITED · ${els.activeStockPill.textContent.toUpperCase()}`;
      editGen += 1;
      schedulePush(10);
    });
  }

  // Film Emulsion Family Filter Tabs
  for (const tab of els.stockFamilyBar.querySelectorAll("[data-family]")) {
    tab.addEventListener("click", () => {
      activeStockFamily = tab.dataset.family || "all";
      syncStockFamilyFilter();
    });
  }

  // Shortcuts dialog, Prev/Next navigation, & Filmstrip toggle
  els.shortcutsBtn.addEventListener("click", () => els.shortcutsDialog.showModal());
  els.prevPhotoBtn.addEventListener("click", () => {
    const idx = photos.findIndex((p) => p.name === activeName);
    if (idx > 0) selectPhoto(photos[idx - 1].name);
  });
  els.nextPhotoBtn.addEventListener("click", () => {
    const idx = photos.findIndex((p) => p.name === activeName);
    if (idx >= 0 && idx < photos.length - 1) selectPhoto(photos[idx + 1].name);
  });
  els.toggleStripBtn.addEventListener("click", () => {
    if (appSettings.filmstrip_pos === "hidden") {
      const targetPos = lastVisibleStripPos && lastVisibleStripPos !== "hidden" ? lastVisibleStripPos : "bottom";
      applyAppSettings({ filmstrip_pos: targetPos });
    } else {
      lastVisibleStripPos = appSettings.filmstrip_pos;
      applyAppSettings({ filmstrip_pos: "hidden" });
    }
  });

  // Undo / Redo / Copy / Paste / Sync
  els.undoBtn.addEventListener("click", () => stepHistory("undo"));
  els.redoBtn.addEventListener("click", () => stepHistory("redo"));

  els.copyEditsBtn.addEventListener("click", () => {
    const p = activePhoto();
    if (!p) return;
    copiedEdits = cloneObj(p.state.edits);
    els.pasteEditsBtn.disabled = false;
    setActivityIdle("Settings copied");
  });

  els.pasteEditsBtn.addEventListener("click", () => {
    const p = activePhoto();
    if (!p || !copiedEdits) return;
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    const geom = {
      rotate_deg: p.state.edits.rotate_deg,
      rotate_90: p.state.edits.rotate_90,
      flip_h: p.state.edits.flip_h,
      crop_x: p.state.edits.crop_x,
      crop_y: p.state.edits.crop_y,
      crop_w: p.state.edits.crop_w,
      crop_h: p.state.edits.crop_h,
      crop_aspect: p.state.edits.crop_aspect,
    };
    p.state.edits = { ...cloneObj(copiedEdits), ...geom };
    syncAllDevelopControls(p);
    editGen += 1;
    schedulePush(10);
  });

  els.syncAllBtn.addEventListener("click", async () => {
    const p = activePhoto();
    if (!p || photos.length === 0) return;
    els.syncAllBtn.disabled = true;
    setActivityBusy("syncAll", `Syncing ${photos.length} photos…`);
    try {
      const resp = await fetch("/api/batch/apply", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          edits: p.state.edits,
          target_names: photos.map((x) => x.name),
        }),
      });
      if (resp.ok) {
        const res = await resp.json();
        for (const u of res.updated) {
          const item = photos.find((x) => x.name === u.name);
          if (item) {
            const optimisticMarked = item._markInFlight
              ? Boolean(item.state && item.state.marked_for_export)
              : Boolean(u.state.marked_for_export);
            item.state = u.state;
            item.state.marked_for_export = optimisticMarked;
          }
        }
        renderFilmstrip();
        clearActivityBusy("syncAll", `Synced ${res.count} photos`);
      } else {
        clearActivityBusy("syncAll", "Sync failed");
      }
    } catch {
      clearActivityBusy("syncAll", "Sync error");
    } finally {
      els.syncAllBtn.disabled = false;
    }
  });

  // Mini section resets inside accordion <summary> without toggling <details>
  for (const btn of document.querySelectorAll("[data-reset-group]")) {
    btn.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      resetSection(btn.dataset.resetGroup);
    });
  }

  // Quick Noise Reduction Presets
  for (const btn of document.querySelectorAll(".nr-quick-pills [data-nr]")) {
    btn.addEventListener("click", () => {
      const p = activePhoto();
      if (!p) return;
      recordUndoSnapshot(p, cloneObj(p.state.edits));
      if (btn.dataset.nr === "auto") {
        p._manualNrOff = false;
        const key = p.state.edits.modern_film ? "modern" : "accurate";
        const rec = p.recommended_nr && p.recommended_nr[key] ? p.recommended_nr[key] : { chroma_nr: 75, luma_nr: 32 };
        p.state.edits.chroma_nr = rec.chroma_nr;
        p.state.edits.luma_nr = rec.luma_nr;
      } else {
        const [cnr, lnr] = btn.dataset.nr.split(",").map(Number);
        p._manualNrOff = cnr === 0 && lnr === 0;
        p.state.edits.chroma_nr = cnr;
        p.state.edits.luma_nr = lnr;
      }
      syncAllDevelopControls(p);
      editGen += 1;
      schedulePush(10);
    });
  }

  // WB Quick Buttons
  for (const btn of document.querySelectorAll(".wb-quick-pills [data-wb]")) {
    btn.addEventListener("click", () => {
      const p = activePhoto();
      if (!p) return;
      recordUndoSnapshot(p, cloneObj(p.state.edits));
      const [k, tint] = btn.dataset.wb.split(",").map(Number);
      p.state.edits.wb_temp_k = k;
      p.state.edits.wb_tint = tint;
      syncAllDevelopControls(p);
      editGen += 1;
      schedulePush(10);
    });
  }

  // Reset Active HSL Band
  els.resetHslBandBtn.addEventListener("click", () => {
    const p = activePhoto();
    if (!p) return;
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    p.state.edits.hsl[activeHslBand] = { hue: 0, sat: 0, lum: 0 };
    syncHslControls();
    editGen += 1;
    schedulePush(10);
  });

  // 90° Rotate & Flip
  els.rotLeftBtn.addEventListener("click", () => {
    const p = activePhoto();
    if (!p) return;
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    p.state.edits.rotate_90 = (p.state.edits.rotate_90 + 270) % 360;
    editGen += 1;
    schedulePush(10);
  });
  els.rotRightBtn.addEventListener("click", () => {
    const p = activePhoto();
    if (!p) return;
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    p.state.edits.rotate_90 = (p.state.edits.rotate_90 + 90) % 360;
    editGen += 1;
    schedulePush(10);
  });
  els.flipHBtn.addEventListener("click", () => {
    const p = activePhoto();
    if (!p) return;
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    p.state.edits.flip_h = !p.state.edits.flip_h;
    editGen += 1;
    schedulePush(10);
  });

  // Re-decode & Reset Photo
  els.reanalyzeBtn.addEventListener("click", async () => {
    const p = activePhoto();
    if (!p) return;
    els.reanalyzeBtn.disabled = true;
    setActivityBusy("reanalyze", "Re-decoding RAW…");
    try {
      const resp = await fetch(`/api/photos/${encodeURIComponent(p.name)}/reanalyze`, { method: "POST" });
      if (resp.ok) {
        const data = await resp.json();
        p.telemetry = data.telemetry;
        if (data.recommended_nr) p.recommended_nr = data.recommended_nr;
        p.state = data.state;
        selectPhoto(p.name);
      }
    } finally {
      els.reanalyzeBtn.disabled = false;
      clearActivityBusy("reanalyze");
    }
  });

  els.resetPhotoBtn.addEventListener("click", async () => {
    const p = activePhoto();
    if (!p) return;
    recordUndoSnapshot(p, cloneObj(p.state.edits));
    setActivityBusy("resetPhoto", "Resetting photo…");
    try {
      const resp = await fetch(`/api/photos/${encodeURIComponent(p.name)}/reset`, { method: "POST" });
      if (resp.ok) {
        const data = await resp.json();
        p.state = data.state;
        selectPhoto(p.name);
      }
    } finally {
      clearActivityBusy("resetPhoto");
    }
  });

  // Mark for Export, Quick Export & Export Dialog
  els.markExportBtn.addEventListener("click", () => {
    const p = activePhoto();
    if (p) void toggleExportMark(p);
  });
  els.expMarkAllBtn.addEventListener("click", () => {
    void batchSetExportMarks(true);
  });
  els.expClearMarksBtn.addEventListener("click", () => {
    void batchSetExportMarks(false);
  });

  els.quickExportBtn.addEventListener("click", async () => {
    const p = activePhoto();
    if (!p) return;
    if ((pushTimer !== null && pushTimerPhotoName === p.name) || pendingPushNames.has(p.name)) {
      await pushStateToServer(p);
    }
    els.quickExportBtn.disabled = true;
    els.quickExportBtn.textContent = "Exporting…";
    setActivityBusy("quickExport", `Exporting ${p.stem}…`);
    try {
      const resp = await fetch(`/api/photos/${encodeURIComponent(p.name)}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ format: "jpeg", quality: 96 }),
      });
      if (resp.ok) {
        const res = await resp.json();
        p.state.exported_file = res.exported_file;
        renderFilmstripCards();
        clearActivityBusy("quickExport", `Exported ${res.width}×${res.height} (${res.size_mb} MB)`);
      } else {
        clearActivityBusy("quickExport", "Export error");
      }
    } catch {
      clearActivityBusy("quickExport", "Export error");
    } finally {
      els.quickExportBtn.disabled = false;
      els.quickExportBtn.textContent = "Quick Export";
    }
  });

  els.openExportBtn.addEventListener("click", () => {
    els.expProgressWrap.hidden = true;
    els.expStatusText.textContent = "";
    els.expScope.value = "marked";
    syncExportMarksUI();
    els.exportDialog.showModal();
  });
  els.runExportBtn.addEventListener("click", async () => {
    const scope = els.expScope.value;
    let list = [];
    if (scope === "marked") {
      list = getMarkedPhotos();
      if (list.length === 0) {
        els.expProgressWrap.hidden = false;
        els.expProgress.value = 0;
        els.expStatusText.textContent = "No photos marked for export. Check filmstrip cards or press M.";
        return;
      }
    } else if (scope === "selected") {
      const cur = activePhoto();
      if (cur) list = [cur];
    } else {
      list = photos;
    }
    if (list.length === 0) {
      els.expProgressWrap.hidden = false;
      els.expStatusText.textContent = "No matching photos to export.";
      return;
    }
    const maxEdgeVal = els.expMaxEdge.value ? parseInt(els.expMaxEdge.value, 10) : null;
    const active = activePhoto();
    if (active && list.includes(active) && ((pushTimer !== null && pushTimerPhotoName === active.name) || pendingPushNames.has(active.name))) {
      await pushStateToServer(active);
    }
    await runExportBatch(list, {
      format: els.expFormat.value,
      quality: parseInt(els.expQuality.value, 10) || 96,
      max_edge: maxEdgeVal,
      out_dir: els.expOutDir.value.trim() || null,
    });
  });

  // Select Project Hub & Reset All Dialogs
  els.openProjectBtn.addEventListener("click", () => {
    void openProjectModal();
  });
  els.emptyOpenProjectBtn.addEventListener("click", () => {
    void openProjectModal();
  });
  els.projCloseBtn.addEventListener("click", () => {
    if (els.projectDialog.open) els.projectDialog.close("cancel");
  });
  els.projBrowseBtn.addEventListener("click", () => {
    void browseNewProjectFolder();
  });
  els.projTogglePathBtn.addEventListener("click", () => {
    const nextHidden = !els.projPathForm.hidden;
    els.projPathForm.hidden = nextHidden;
    els.projTogglePathBtn.setAttribute("aria-expanded", nextHidden ? "false" : "true");
    if (!nextHidden) {
      els.projPathInput.focus();
      els.projPathInput.select();
    }
  });
  els.projFilterInput.addEventListener("input", () => {
    renderProjectList();
  });
  els.projPathPreviewBtn.addEventListener("click", () => {
    const fp = els.projPathInput.value.trim();
    if (fp) void selectProjectForPreview(fp);
  });
  els.projPathForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const fp = els.projPathInput.value.trim();
    if (fp) void openProjectByPath(fp);
  });
  els.projRemoveSelectedBtn.addEventListener("click", () => {
    if (!selectedPreviewPath) return;
    void removeRecentProject(selectedPreviewPath);
  });
  els.projOpenSelectedBtn.addEventListener("click", () => {
    if (!selectedPreviewPath) return;
    if (previewData && previewData.active && els.projectDialog.open) {
      els.projectDialog.close("same");
      return;
    }
    void openProjectByPath(selectedPreviewPath);
  });
  els.projList.addEventListener("keydown", (ev) => {
    if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return;
    const rows = [...els.projList.querySelectorAll(".proj-item")];
    if (!rows.length) return;
    ev.preventDefault();
    const curIdx = rows.findIndex((r) => r.dataset.path === selectedPreviewPath);
    const delta = ev.key === "ArrowDown" ? 1 : -1;
    const nextIdx = curIdx < 0 ? 0 : Math.max(0, Math.min(rows.length - 1, curIdx + delta));
    const nextRow = rows[nextIdx];
    if (nextRow) {
      nextRow.focus();
      void selectProjectForPreview(nextRow.dataset.path);
    }
  });
  els.projectDialog.addEventListener("close", () => {
    if (previewAbort) {
      previewAbort.abort();
      previewAbort = null;
    }
    els.projectDialog.returnValue = "";
  });

  if (window.bromideDesktop && typeof window.bromideDesktop.onMenuOpenProject === "function") {
    window.bromideDesktop.onMenuOpenProject(() => {
      void openProjectModal();
    });
  }
  window.bromideDesktop?.onMenuOpenSettings?.(() => {
    void openSettingsModal();
  });

  // Studio Settings Dialog, Theme Selector, Layout, Mode & Transparency Controls
  if (els.openSettingsBtn) {
    els.openSettingsBtn.addEventListener("click", () => {
      void openSettingsModal();
    });
  }
  if (els.openFilmSettingsBtn) {
    els.openFilmSettingsBtn.addEventListener("click", () => {
      void openSettingsModal({ focusSection: "films" });
    });
  }
  if (els.simpleResetBtn) {
    els.simpleResetBtn.addEventListener("click", () => {
      const p = activePhoto();
      if (!p) return;
      recordUndoSnapshot(p, cloneObj(p.state.edits));
      p._manualNrOff = false;
      for (const def of ALL_TOP_SLIDERS) {
        if (SIMPLE_SLIDER_KEYS.has(def.key)) {
          p.state.edits[def.key] = appConfig.default_edits[def.key];
        }
      }
      if (appSettings.editor_mode === "simple" && p.recommended_nr) {
        const key = p.state.edits.modern_film ? "modern" : "accurate";
        const rec = p.recommended_nr[key];
        if (rec) {
          p.state.edits.chroma_nr = rec.chroma_nr;
          p.state.edits.luma_nr = rec.luma_nr;
        }
      }
      syncAllDevelopControls(p);
      editGen += 1;
      schedulePush(10);
    });
  }
  if (els.settingsNav) {
    els.settingsNav.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-settings-tab]");
      if (!btn) return;
      setActiveSettingsTab(btn.dataset.settingsTab);
    });
    els.settingsNav.addEventListener("keydown", (ev) => {
      if (ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return;
      const tabs = [...els.settingsNav.querySelectorAll("[data-settings-tab]")];
      const idx = tabs.indexOf(document.activeElement);
      if (idx < 0 || !tabs.length) return;
      ev.preventDefault();
      const next = tabs[(idx + (ev.key === "ArrowDown" ? 1 : -1) + tabs.length) % tabs.length];
      next.focus();
      setActiveSettingsTab(next.dataset.settingsTab);
    });
  }
  if (els.setEnabledStocksGroup) {
    els.setEnabledStocksGroup.addEventListener("change", (ev) => {
      const cb = ev.target.closest('input[type="checkbox"][data-stock-toggle]');
      if (!cb || !appConfig || !Array.isArray(appConfig.stocks)) return;
      const stockId = cb.dataset.stockToggle;
      const current = getEnabledStockIds();
      let nextIds;
      if (cb.checked) {
        nextIds = current.includes(stockId) ? current : [...current, stockId];
        if (els.enabledStocksMsg) els.enabledStocksMsg.textContent = "";
      } else {
        if (current.length <= 1) {
          cb.checked = true;
          if (els.enabledStocksMsg) els.enabledStocksMsg.textContent = "Keep at least 1 film simulation enabled.";
          return;
        }
        nextIds = current.filter((id) => id !== stockId);
        if (els.enabledStocksMsg) els.enabledStocksMsg.textContent = "";
      }
      const nextVal = nextIds.length >= appConfig.stocks.length ? null : nextIds;
      applyAppSettings({ enabled_stocks: nextVal });
    });
  }
  if (els.enableAllStocksBtn) {
    els.enableAllStocksBtn.addEventListener("click", () => {
      if (els.enabledStocksMsg) els.enabledStocksMsg.textContent = "";
      applyAppSettings({ enabled_stocks: null });
    });
  }
  if (els.setThemeGroup) {
    els.setThemeGroup.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".theme-card[data-theme-val]");
      if (!btn) return;
      applyAppSettings({ theme: btn.dataset.themeVal });
    });
  }
  if (els.setStripPosGroup) {
    els.setStripPosGroup.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-strip-opt]");
      if (!btn) return;
      applyAppSettings({ filmstrip_pos: btn.dataset.stripOpt });
    });
  }
  if (els.setRailPosGroup) {
    els.setRailPosGroup.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-rail-opt]");
      if (!btn) return;
      applyAppSettings({ rail_pos: btn.dataset.railOpt });
    });
  }
  if (els.setEditorModeGroup) {
    els.setEditorModeGroup.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-mode-opt]");
      if (!btn) return;
      applyAppSettings({ editor_mode: btn.dataset.modeOpt });
    });
  }
  if (els.setPreviewQualityGroup) {
    els.setPreviewQualityGroup.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-quality-opt]");
      if (!btn) return;
      void applyPreviewQuality(btn.dataset.qualityOpt);
    });
  }
  if (els.setTransparentToggle) {
    els.setTransparentToggle.addEventListener("change", () => {
      applyAppSettings({ transparent_mode: els.setTransparentToggle.checked });
    });
  }
  if (els.setBgOpacityRange) {
    els.setBgOpacityRange.addEventListener("input", () => {
      applyAppSettings(
        { bg_opacity: Number(els.setBgOpacityRange.value) },
        { debounceRemote: true }
      );
    });
    els.setBgOpacityRange.addEventListener("change", () => {
      applyAppSettings(
        { bg_opacity: Number(els.setBgOpacityRange.value) },
        { debounceRemote: false }
      );
    });
  }
  if (els.setBlurToggle) {
    els.setBlurToggle.addEventListener("change", () => {
      applyAppSettings({ blur_enabled: els.setBlurToggle.checked });
    });
  }
  if (els.setBlurRadiusRange) {
    els.setBlurRadiusRange.addEventListener("input", () => {
      applyAppSettings(
        { blur_radius: Number(els.setBlurRadiusRange.value) },
        { debounceRemote: true }
      );
    });
    els.setBlurRadiusRange.addEventListener("change", () => {
      applyAppSettings(
        { blur_radius: Number(els.setBlurRadiusRange.value) },
        { debounceRemote: false }
      );
    });
  }
  if (els.setBlurTypeSelect) {
    els.setBlurTypeSelect.addEventListener("change", () => {
      applyAppSettings({ blur_type: els.setBlurTypeSelect.value });
    });
  }
  if (els.reloadThemesBtn) {
    els.reloadThemesBtn.addEventListener("click", () => {
      void reloadJsonThemes();
    });
  }
  if (els.resetSettingsBtn) {
    els.resetSettingsBtn.addEventListener("click", () => {
      void resetAppSettings();
    });
  }
  if (els.settingsDialog) {
    for (const group of [els.setThemeGroup, els.setStripPosGroup, els.setRailPosGroup, els.setEditorModeGroup, els.setPreviewQualityGroup]) {
      if (!group) continue;
      group.addEventListener("keydown", (ev) => {
        if (ev.key !== "ArrowRight" && ev.key !== "ArrowLeft" && ev.key !== "ArrowDown" && ev.key !== "ArrowUp") return;
        const radios = [...group.querySelectorAll('[role="radio"]:not(:disabled)')];
        if (!radios.length) return;
        const idx = radios.indexOf(document.activeElement);
        if (idx < 0) return;
        ev.preventDefault();
        const delta = ev.key === "ArrowRight" || ev.key === "ArrowDown" ? 1 : -1;
        const nextBtn = radios[(idx + delta + radios.length) % radios.length];
        if (nextBtn) {
          nextBtn.focus();
          nextBtn.click();
        }
      });
    }
  }

  // Progressive fallback for <input type="checkbox" switch> in non-Safari browsers
  if (!("switch" in HTMLInputElement.prototype)) {
    for (const sw of document.querySelectorAll('input[type="checkbox"][switch]')) {
      sw.setAttribute("role", "switch");
      sw.classList.add("is-switch-fallback");
    }
  }

  els.resetAllBtn.addEventListener("click", () => els.resetConfirmDialog.showModal());
  els.resetConfirmDialog.addEventListener("close", async () => {
    const v = els.resetConfirmDialog.returnValue;
    els.resetConfirmDialog.returnValue = "";
    if (v !== "confirm") return;
    setActivityBusy("resetAll", "Resetting folder…");
    try {
      const resp = await fetch("/api/reset-all", { method: "POST" });
      if (resp.ok) await loadWorkspaceData();
    } finally {
      clearActivityBusy("resetAll");
    }
  });

  // Light-dismiss polyfill for Safari/older browsers on <dialog closedby="any">
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const out = (e, d) => {
      const r = d.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dlg of document.querySelectorAll('dialog[closedby="any"]')) {
      let down = false;
      dlg.addEventListener("pointerdown", (e) => { down = out(e, dlg); });
      dlg.addEventListener("pointerup", (e) => { if (down && out(e, dlg)) dlg.close(); });
    }
  }
  for (const dlg of document.querySelectorAll("dialog")) {
    dlg.addEventListener("close", () => { dlg.returnValue = ""; });
  }

  // Keyboard Shortcuts (Lightroom-style)
  document.addEventListener("keydown", (ev) => {
    const meta = ev.metaKey || ev.ctrlKey;
    if (meta && ev.key.toLowerCase() === "o" && !els.exportDialog.open && !els.resetConfirmDialog.open && !(els.settingsDialog && els.settingsDialog.open)) {
      ev.preventDefault();
      void openProjectModal();
      return;
    }
    if (meta && ev.key === "," && !els.exportDialog.open && !els.resetConfirmDialog.open && !els.projectDialog.open && !els.shortcutsDialog.open) {
      ev.preventDefault();
      if (els.settingsDialog && els.settingsDialog.open) {
        els.settingsDialog.close("shortcut");
      } else {
        void openSettingsModal();
      }
      return;
    }
    if (
      els.exportDialog.open ||
      els.shortcutsDialog.open ||
      els.projectDialog.open ||
      els.resetConfirmDialog.open ||
      (els.settingsDialog && els.settingsDialog.open)
    ) return;
    if (ev.target && ev.target.closest && ev.target.closest(".pane-resizer")) return;
    const tag = ev.target.tagName;
    if (tag === "INPUT" && ev.target.type !== "range") return;
    if (tag === "TEXTAREA" || tag === "SELECT") return;

    if (meta && ev.key.toLowerCase() === "z") {
      ev.preventDefault();
      stepHistory(ev.shiftKey ? "redo" : "undo");
      return;
    }
    if (meta && ev.key.toLowerCase() === "c") {
      ev.preventDefault();
      els.copyEditsBtn.click();
      return;
    }
    if (meta && ev.key.toLowerCase() === "v") {
      ev.preventDefault();
      if (!els.pasteEditsBtn.disabled) els.pasteEditsBtn.click();
      return;
    }
    if (ev.key === "\\") {
      if (!beforeHeld) {
        beforeHeld = true;
        els.beforeHoldBtn.classList.add("btn-primary");
        setViewMode(viewMode);
      }
      return;
    }
    if (tag === "INPUT") return;

    const idx = photos.findIndex((p) => p.name === activeName);
    if (ev.key === "ArrowRight" || ev.key === "ArrowDown") {
      if (idx >= 0 && idx < photos.length - 1) {
        ev.preventDefault();
        selectPhoto(photos[idx + 1].name);
      }
    } else if (ev.key === "ArrowLeft" || ev.key === "ArrowUp") {
      if (idx > 0) {
        ev.preventDefault();
        selectPhoto(photos[idx - 1].name);
      }
    } else if (ev.key === "?") {
      ev.preventDefault();
      els.shortcutsDialog.showModal();
    } else if (ev.key.toLowerCase() === "f" && !meta && !ev.altKey) {
      els.toggleStripBtn.click();
    } else if (ev.key.toLowerCase() === "c" && !meta && !ev.altKey) {
      els.cropToolBtn.click();
    } else if (ev.key.toLowerCase() === "m" && !meta && !ev.altKey) {
      if (!els.markExportBtn.disabled) els.markExportBtn.click();
    } else if (ev.key === "Enter" && cropMode) {
      exitCropMode(true);
    } else if (ev.key === "Escape" && cropMode) {
      exitCropMode(false);
    }
  });

  document.addEventListener("keyup", (ev) => {
    if (ev.key === "\\" && beforeHeld) {
      beforeHeld = false;
      els.beforeHoldBtn.classList.remove("btn-primary");
      setViewMode(viewMode);
    }
  });
}

function initPanelResizers() {
  const railMode = {
    cssVar: "--rail-width",
    storageKey: "bromidelab.railWidth",
    axis: "x",
    defaultVal: 348,
    min: 260,
    maxFn: () => {
      const vertStrip = appSettings.filmstrip_pos === "left" || appSettings.filmstrip_pos === "right" ? 168 : 0;
      return Math.max(260, Math.min(620, window.innerWidth - 360 - vertStrip));
    },
    bodyClass: "is-resizing-v",
    orientation: "vertical",
  };

  const stripHMode = {
    cssVar: "--strip-height",
    storageKey: "bromidelab.stripHeight",
    axis: "y",
    defaultVal: 104,
    min: 68,
    maxFn: () => Math.max(120, Math.min(300, Math.round(window.innerHeight * 0.42))),
    bodyClass: "is-resizing-h",
    orientation: "horizontal",
  };

  const stripVMode = {
    cssVar: "--strip-vwidth",
    storageKey: "bromidelab.stripVWidth",
    axis: "x",
    defaultVal: 152,
    min: 108,
    maxFn: () => 280,
    bodyClass: "is-resizing-v",
    orientation: "vertical",
  };

  const specs = [
    {
      id: "rail",
      handle: els.railResizer,
      target: els.developRail,
      getMode: () => railMode,
    },
    {
      id: "strip",
      handle: els.stripResizer,
      target: els.filmstripBar,
      getMode: () => (appSettings.filmstrip_pos === "left" || appSettings.filmstrip_pos === "right" ? stripVMode : stripHMode),
    },
  ];

  const readSaved = (key, fallback) => {
    try {
      const n = Number.parseFloat(localStorage.getItem(key) || "");
      return Number.isFinite(n) ? n : fallback;
    } catch {
      return fallback;
    }
  };

  const writeSaved = (key, val) => {
    try {
      localStorage.setItem(key, String(Math.round(val)));
    } catch {}
  };

  const clampVal = (mode, val) => {
    const hi = Math.max(mode.min, mode.maxFn());
    return Math.round(Math.max(mode.min, Math.min(hi, val)));
  };

  const getExpandDir = (handle, target, axis) => {
    const tr = target.getBoundingClientRect();
    const hr = handle.getBoundingClientRect();
    if (!tr.width && !tr.height) return -1;
    const hCenter = axis === "x" ? (hr.left + hr.right) * 0.5 : (hr.top + hr.bottom) * 0.5;
    const tCenter = axis === "x" ? (tr.left + tr.right) * 0.5 : (tr.top + tr.bottom) * 0.5;
    // Handle right/below target -> dragging right/down expands target (+1)
    // Handle left/above target -> dragging left/up expands target (-1)
    return hCenter > tCenter ? 1 : -1;
  };

  const applySize = (spec, mode, rawVal, persist = false) => {
    const val = clampVal(mode, rawVal);
    mode.currentVal = val;
    els.studioShell.style.setProperty(mode.cssVar, `${val}px`);
    if (spec.handle) {
      spec.handle.setAttribute("aria-orientation", mode.orientation);
      spec.handle.setAttribute("aria-valuemin", String(mode.min));
      spec.handle.setAttribute("aria-valuemax", String(Math.max(mode.min, mode.maxFn())));
      spec.handle.setAttribute("aria-valuenow", String(val));
    }
    if (persist) writeSaved(mode.storageKey, val);
    if (zoomLevel > 1.01) {
      clampPan();
      applyZoomTransform();
    }
    return val;
  };

  const syncAllResizerModes = () => {
    if (els.railResizer) {
      els.railResizer.setAttribute(
        "aria-label",
        appSettings.rail_pos === "left" ? "Resize left develop toolbar" : "Resize right develop toolbar"
      );
    }
    if (els.stripResizer) {
      const isVert = appSettings.filmstrip_pos === "left" || appSettings.filmstrip_pos === "right";
      els.stripResizer.classList.toggle("pane-resizer-v", isVert);
      els.stripResizer.classList.toggle("pane-resizer-h", !isVert);
      els.stripResizer.setAttribute(
        "aria-label",
        isVert ? "Resize vertical filmstrip panel" : "Resize bottom filmstrip panel"
      );
    }
    for (const spec of specs) {
      if (!spec.handle || !spec.target) continue;
      const mode = spec.getMode();
      applySize(spec, mode, readSaved(mode.storageKey, mode.defaultVal), false);
    }
  };

  refreshPanelResizers = syncAllResizerModes;
  syncAllResizerModes();

  for (const spec of specs) {
    if (!spec.handle || !spec.target) continue;

    let dragging = false;
    let activeMode = null;
    let startPos = 0;
    let startSize = 0;
    let expandDir = -1;

    spec.handle.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      ev.preventDefault();
      activeMode = spec.getMode();
      dragging = true;
      startPos = activeMode.axis === "x" ? ev.clientX : ev.clientY;
      const rect = spec.target.getBoundingClientRect();
      startSize = activeMode.axis === "x" ? rect.width : rect.height;
      expandDir = getExpandDir(spec.handle, spec.target, activeMode.axis);
      spec.handle.classList.add("dragging");
      document.body.classList.add("is-resizing-pane", activeMode.bodyClass);
      spec.handle.setPointerCapture(ev.pointerId);
    });

    spec.handle.addEventListener("pointermove", (ev) => {
      if (!dragging || !activeMode) return;
      const curPos = activeMode.axis === "x" ? ev.clientX : ev.clientY;
      const delta = (curPos - startPos) * expandDir;
      applySize(spec, activeMode, startSize + delta, false);
    });

    const endDrag = () => {
      if (!dragging) return;
      dragging = false;
      spec.handle.classList.remove("dragging");
      document.body.classList.remove("is-resizing-pane", "is-resizing-v", "is-resizing-h");
      if (activeMode) {
        writeSaved(activeMode.storageKey, activeMode.currentVal);
      }
      activeMode = null;
    };

    spec.handle.addEventListener("pointerup", endDrag);
    spec.handle.addEventListener("pointercancel", endDrag);

    spec.handle.addEventListener("dblclick", () => {
      const mode = spec.getMode();
      applySize(spec, mode, mode.defaultVal, true);
    });

    spec.handle.addEventListener("keydown", (ev) => {
      const mode = spec.getMode();
      const dir = getExpandDir(spec.handle, spec.target, mode.axis);
      const step = ev.shiftKey ? 48 : 16;
      const incKey = mode.axis === "x" ? (dir > 0 ? "ArrowRight" : "ArrowLeft") : (dir > 0 ? "ArrowDown" : "ArrowUp");
      const decKey = mode.axis === "x" ? (dir > 0 ? "ArrowLeft" : "ArrowRight") : (dir > 0 ? "ArrowUp" : "ArrowDown");
      const cur = Number.isFinite(mode.currentVal) ? mode.currentVal : readSaved(mode.storageKey, mode.defaultVal);
      if (ev.key === incKey) {
        ev.preventDefault();
        applySize(spec, mode, cur + step, true);
      } else if (ev.key === decKey) {
        ev.preventDefault();
        applySize(spec, mode, cur - step, true);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        applySize(spec, mode, mode.min, true);
      } else if (ev.key === "End") {
        ev.preventDefault();
        applySize(spec, mode, mode.maxFn(), true);
      } else if (ev.key === "Enter" || ev.key === "0") {
        ev.preventDefault();
        applySize(spec, mode, mode.defaultVal, true);
      }
    });
  }

  window.addEventListener("resize", () => {
    for (const spec of specs) {
      if (!spec.handle || !spec.target) continue;
      const mode = spec.getMode();
      const cur = Number.isFinite(mode.currentVal) ? mode.currentVal : readSaved(mode.storageKey, mode.defaultVal);
      applySize(spec, mode, cur, false);
    }
  });
}

async function init() {
  applyAppSettings(appSettings, { persistRemote: false, persistLocal: false, syncNative: true });
  renderThemeCards();
  void window.bromideDesktop?.getAppearanceCapabilities?.()
    .then((caps) => {
      if (caps) {
        appearanceCaps = caps;
        updateTransparencyCapabilityHint(caps);
      }
    })
    .catch(() => {});

  buildDevelopControls();
  initCurveEditor();
  initGradingWheel();
  initSplitAndZoom();
  initCropOverlay();
  initPanelResizers();
  wireEvents();
  await loadWorkspaceData();
  if (!appConfig || !appConfig.raw_dir) {
    await openProjectModal();
  }
}

init();
