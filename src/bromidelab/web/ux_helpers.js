/**
 * Pure UX helpers for BromideLab Wave 2:
 * - Unified shortcut registry + matching (P8)
 * - Lightroom-style Copy / Sync settings tree (P9)
 * - Edited / crop badge diff helpers (P22)
 * - Pixel hue -> HSL band mapper (P21)
 */

const SHORTCUT_STORAGE_KEY = "bromidelab_shortcuts_v1";

export const SHORTCUT_REGISTRY = [
  { id: "open_project", label: "Open Project", defaultCombo: "Mod+O", category: "General" },
  { id: "open_settings", label: "Open Studio Settings", defaultCombo: "Mod+,", category: "General" },
  { id: "undo", label: "Undo", defaultCombo: "Mod+Z", category: "Edit" },
  { id: "redo", label: "Redo", defaultCombo: "Mod+Shift+Z", category: "Edit" },
  { id: "copy_edits", label: "Copy Developer Settings", defaultCombo: "Mod+C", category: "Edit" },
  { id: "paste_edits", label: "Paste Developer Settings", defaultCombo: "Mod+V", category: "Edit" },
  { id: "prev_photo", label: "Previous Photo", defaultCombo: "ArrowLeft", category: "Navigate" },
  { id: "next_photo", label: "Next Photo", defaultCombo: "ArrowRight", category: "Navigate" },
  { id: "mark_export", label: "Toggle Mark for Export", defaultCombo: "M", category: "Navigate" },
  { id: "before_hold", label: "Hold Before Original", defaultCombo: "\\", category: "View" },
  { id: "toggle_crop", label: "Toggle Crop & Straighten", defaultCombo: "C", category: "Crop" },
  { id: "apply_crop", label: "Apply Crop (in Crop mode)", defaultCombo: "Enter", category: "Crop" },
  { id: "zoom_in", label: "Zoom In", defaultCombo: "=", category: "View", aliases: ["+"] },
  { id: "zoom_out", label: "Zoom Out", defaultCombo: "-", category: "View", aliases: ["_"] },
  { id: "toggle_strip", label: "Toggle Filmstrip", defaultCombo: "F", category: "View" },
  { id: "show_shortcuts", label: "Open Shortcuts Guide", defaultCombo: "?", category: "General" },
];

export const MOUSE_GESTURES = [
  ["Pinch / Ctrl+Wheel", "Zoom toward cursor"],
  ["Drag zoomed photo", "Pan viewport"],
  ["Double-click Library card", "Toggle Picked (disabled on Exported tab)"],
  ["Double-click Developer filmstrip card", "Toggle Marked for Export"],
  ["Double-click slider label/value", "Reset slider to default"],
  ["Click slider value readout", "Type exact numeric value"],
  ["Shift + Drag Straighten ruler", "Fine 0.1° adjustment"],
  ["Shift + Drag Grading wheel", "Fine hue/saturation adjustment"],
  ["Double-click Grading wheel", "Reset zone to neutral"],
  ["Double-click Tone Curve point", "Remove curve point"],
  ["Hold Before button", "Preview original RAW"],
];

export const RESERVED_OS_COMBOS = new Set(["Mod+Q", "Mod+W", "Mod+M", "Mod+H"]);

export function getDefaultShortcutMap() {
  const out = {};
  for (const s of SHORTCUT_REGISTRY) out[s.id] = s.defaultCombo;
  return out;
}

export function loadShortcutMap(storage = typeof localStorage !== "undefined" ? localStorage : null) {
  const out = getDefaultShortcutMap();
  if (!storage) return out;
  try {
    const raw = storage.getItem(SHORTCUT_STORAGE_KEY);
    if (!raw) return out;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return out;
    for (const s of SHORTCUT_REGISTRY) {
      if (typeof parsed[s.id] === "string" && parsed[s.id].trim() && !RESERVED_OS_COMBOS.has(parsed[s.id])) {
        out[s.id] = parsed[s.id].trim();
      }
    }
  } catch {}
  return out;
}

export function saveShortcutMap(map, storage = typeof localStorage !== "undefined" ? localStorage : null) {
  if (!storage) return;
  try { storage.setItem(SHORTCUT_STORAGE_KEY, JSON.stringify(map)); } catch {}
}

function normalizeKeyName(key) {
  if (!key) return "";
  if (key === " ") return "Space";
  if (key.length === 1) return key.toUpperCase();
  return key;
}

export function comboFromEvent(ev) {
  const key = normalizeKeyName(ev.key);
  if (!key || ["Control", "Meta", "Shift", "Alt"].includes(ev.key)) return "";
  const parts = [];
  if (ev.metaKey || ev.ctrlKey) parts.push("Mod");
  if (ev.altKey) parts.push("Alt");
  // Shift is implicit for shifted punctuation like '?' / '+' / '_'
  const isShiftedPunct = ev.key === "?" || ev.key === "+" || ev.key === "_" || ev.key === ":" || ev.key === "<" || ev.key === ">";
  if (ev.shiftKey && !isShiftedPunct) parts.push("Shift");
  parts.push(key);
  return parts.join("+");
}

export function formatCombo(combo, isMac = true) {
  if (!combo) return "Unbound";
  return combo
    .replaceAll("Mod+", isMac ? "⌘" : "Ctrl+")
    .replaceAll("Shift+", isMac ? "⇧" : "Shift+")
    .replaceAll("Alt+", isMac ? "⌥" : "Alt+")
    .replaceAll("ArrowLeft", "←")
    .replaceAll("ArrowRight", "→")
    .replaceAll("ArrowUp", "↑")
    .replaceAll("ArrowDown", "↓");
}

export function eventMatchesCombo(ev, combo, aliases = null) {
  if (!combo) return false;
  const evCombo = comboFromEvent(ev);
  if (!evCombo) return false;
  if (evCombo === combo) return true;
  if (Array.isArray(aliases) && combo.indexOf("+") === -1 && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
    if (aliases.includes(ev.key)) return true;
  }
  // Allow '+' to match Shift+= seamlessly when user keeps default zoom_in '='
  if (combo === "=" && ev.key === "+" && !ev.metaKey && !ev.ctrlKey && !ev.altKey) return true;
  return false;
}

export const SETTINGS_TREE_GROUPS = [
  {
    id: "emulsion",
    label: "Film Emulsion & Finish",
    defaultChecked: true,
    keys: ["stock_id", "film_mode", "scanner_id", "stock_strength"],
  },
  {
    id: "light",
    label: "Light & Tone",
    defaultChecked: true,
    keys: ["exposure_ev", "contrast", "highlights", "shadows", "whites", "blacks"],
  },
  {
    id: "curves",
    label: "Tone Curve (RGB / R / G / B)",
    defaultChecked: true,
    keys: ["curve_points", "curve_points_r", "curve_points_g", "curve_points_b"],
  },
  {
    id: "color",
    label: "White Balance & Color",
    defaultChecked: true,
    keys: ["wb_temp_k", "wb_tint", "vibrance", "saturation"],
  },
  {
    id: "effects",
    label: "Effects",
    defaultChecked: true,
    keys: ["clarity", "dehaze", "vignette", "vignette_midpoint"],
  },
  {
    id: "border",
    label: "Borders & Stamp",
    defaultChecked: false,
    keys: [
      "border_width_pct", "border_top_pct", "border_right_pct", "border_bottom_pct", "border_left_pct",
      "border_linked", "border_color",
      "border_stamp_enabled", "border_stamp_timestamp", "border_stamp_location",
      "border_stamp_camera", "border_stamp_emulsion", "border_stamp_filename",
      "border_stamp_custom", "border_stamp_position", "border_stamp_size", "border_stamp_color",
      "border_stamp_font", "border_stamp_date_format", "border_stamp_style", "border_stamp_tracking",
    ],
  },
  {
    id: "detail",
    label: "Detail & Noise Reduction",
    defaultChecked: true,
    keys: ["sharpening", "chroma_nr", "luma_nr"],
  },
  {
    id: "optics",
    label: "Film Glow & Halation",
    defaultChecked: true,
    keys: ["bloom", "bloom_radius", "halation", "halation_threshold", "halation_spread"],
  },
  {
    id: "grain",
    label: "Film Grain & Curve",
    defaultChecked: true,
    keys: ["grain_density", "grain_size", "grain_roughness", "grain_curve"],
  },
  {
    id: "hsl",
    label: "Color Mixer (HSL)",
    defaultChecked: true,
    keys: ["hsl"],
  },
  {
    id: "grading",
    label: "Color Grading",
    defaultChecked: true,
    keys: [
      "grade_shadows_hue", "grade_shadows_sat", "grade_shadows_lum",
      "grade_midtones_hue", "grade_midtones_sat", "grade_midtones_lum",
      "grade_highlights_hue", "grade_highlights_sat", "grade_highlights_lum",
      "grade_balance", "grade_blending",
    ],
  },
  {
    id: "crop",
    label: "Crop, Straighten & Rotate",
    defaultChecked: false,
    keys: ["crop_x", "crop_y", "crop_w", "crop_h", "crop_aspect", "rotate_deg", "rotate_90", "flip_h"],
  },
];

const GEOMETRY_KEYS = new Set(["crop_x", "crop_y", "crop_w", "crop_h", "crop_aspect", "rotate_deg", "rotate_90", "flip_h"]);

export function extractSelectedEdits(sourceEdits, selectedKeys) {
  const out = {};
  for (const k of selectedKeys) {
    if (sourceEdits && Object.prototype.hasOwnProperty.call(sourceEdits, k)) {
      out[k] = structuredClone(sourceEdits[k]);
    }
  }
  return out;
}

export function applySelectedEdits(targetEdits, patchEdits) {
  const next = structuredClone(targetEdits || {});
  let geomChanged = false;
  for (const [k, v] of Object.entries(patchEdits || {})) {
    if (GEOMETRY_KEYS.has(k) && next[k] !== v) geomChanged = true;
    next[k] = structuredClone(v);
  }
  return { edits: next, geomChanged };
}

export function hasPhotoCrop(edits) {
  if (!edits) return false;
  return (
    Math.abs((edits.crop_x ?? 0) - 0) > 1e-3 ||
    Math.abs((edits.crop_y ?? 0) - 0) > 1e-3 ||
    Math.abs((edits.crop_w ?? 1) - 1) > 1e-3 ||
    Math.abs((edits.crop_h ?? 1) - 1) > 1e-3 ||
    Math.abs(edits.rotate_deg ?? 0) > 0.05 ||
    (edits.rotate_90 ?? 0) !== 0 ||
    Boolean(edits.flip_h)
  );
}

export function isPhotoEdited(edits, defaultEdits) {
  if (!edits || !defaultEdits) return false;
  if (hasPhotoCrop(edits)) return true;
  if ((edits.stock_id || "neutral") !== (defaultEdits.stock_id || "neutral")) return true;
  for (const g of SETTINGS_TREE_GROUPS) {
    if (g.id === "crop" || g.id === "emulsion") continue;
    for (const k of g.keys) {
      if (k === "hsl") {
        const curHsl = edits.hsl || {};
        for (const band of Object.keys(curHsl)) {
          const b = curHsl[band];
          if (b && (Math.abs(b.hue || 0) > 0.1 || Math.abs(b.sat || 0) > 0.1 || Math.abs(b.lum || 0) > 0.1)) return true;
        }
        continue;
      }
      const cv = edits[k];
      const dv = defaultEdits[k];
      if (Array.isArray(cv) && Array.isArray(dv)) {
        if (JSON.stringify(cv) !== JSON.stringify(dv)) return true;
      } else if (typeof cv === "number" && typeof dv === "number") {
        if (Math.abs(cv - dv) > 0.01) return true;
      } else if (cv !== dv && cv !== undefined) {
        return true;
      }
    }
  }
  return false;
}

export function rgbToHueDeg(r, g, b) {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  if (d < 1e-4) return null;
  let h = 0;
  if (max === rn) h = ((gn - bn) / d) % 6;
  else if (max === gn) h = (bn - rn) / d + 2;
  else h = (rn - gn) / d + 4;
  h *= 60;
  if (h < 0) h += 360;
  return h;
}

const HSL_BAND_CENTERS = [
  ["red", 0],
  ["orange", 30],
  ["yellow", 60],
  ["green", 120],
  ["aqua", 180],
  ["blue", 225],
  ["purple", 275],
  ["magenta", 325],
];

export function nearestHslBand(hueDeg) {
  if (hueDeg === null || !Number.isFinite(hueDeg)) return "red";
  let best = "red";
  let bestDist = 360;
  for (const [band, center] of HSL_BAND_CENTERS) {
    let dist = Math.abs(((hueDeg - center + 540) % 360) - 180);
    if (dist < bestDist) {
      bestDist = dist;
      best = band;
    }
  }
  return best;
}
