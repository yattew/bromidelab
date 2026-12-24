#!/usr/bin/env node
"use strict";

const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

if (process.platform !== "darwin") {
  process.exit(0);
}

const appBundle = path.resolve(__dirname, "..", "node_modules", "electron", "dist", "Electron.app");
const plistPath = path.join(appBundle, "Contents", "Info.plist");

if (!fs.existsSync(plistPath)) {
  process.exit(0);
}

const desired = {
  CFBundleName: "BromideLab",
  CFBundleDisplayName: "BromideLab",
  CFBundleIdentifier: "com.bromidelab.desktop",
  CFBundleIconFile: "bromidelab",
};

function readPlistKey(key) {
  try {
    return execFileSync("/usr/bin/plutil", ["-extract", key, "raw", "-o", "-", plistPath], {
      encoding: "utf8",
    }).trim();
  } catch {
    return "";
  }
}

let changed = false;
for (const [key, val] of Object.entries(desired)) {
  if (readPlistKey(key) !== val) {
    execFileSync("/usr/bin/plutil", ["-replace", key, "-string", val, plistPath]);
    changed = true;
  }
}

const iconSrc = path.resolve(__dirname, "..", "assets", "icon.icns");
const resDir = path.join(appBundle, "Contents", "Resources");
if (fs.existsSync(iconSrc) && fs.existsSync(resDir)) {
  try {
    fs.copyFileSync(iconSrc, path.join(resDir, "bromidelab.icns"));
    fs.copyFileSync(iconSrc, path.join(resDir, "electron.icns"));
    changed = true;
  } catch {
    // Non-fatal if icon cannot be copied
  }
}

if (changed) {
  const now = new Date();
  try {
    fs.utimesSync(appBundle, now, now);
  } catch {
    // Non-fatal if bundle mtime cannot be updated
  }
}
