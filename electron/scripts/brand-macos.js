#!/usr/bin/env node
"use strict";

const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

if (process.platform !== "darwin") {
  process.exit(0);
}

const distDir = path.resolve(__dirname, "..", "node_modules", "electron", "dist");
const electronApp = path.join(distDir, "Electron.app");
const brandedApp = path.join(distDir, "BromideLab.app");
const pathTxt = path.resolve(__dirname, "..", "node_modules", "electron", "path.txt");
const lsregister =
  "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister";

let changed = false;
if (fs.existsSync(electronApp) && !fs.existsSync(brandedApp)) {
  try {
    fs.renameSync(electronApp, brandedApp);
    changed = true;
  } catch (err) {
    console.warn(`[brand-macos] Failed to rename Electron.app (${err.message})`);
  }
}

const appBundle = fs.existsSync(brandedApp) ? brandedApp : electronApp;
const isBrandedBundle = appBundle === brandedApp;
const plistPath = path.join(appBundle, "Contents", "Info.plist");

if (!fs.existsSync(plistPath)) {
  process.exit(0);
}

const macosDir = path.join(appBundle, "Contents", "MacOS");
const oldExec = path.join(macosDir, "Electron");
const newExec = path.join(macosDir, "BromideLab");
let execName = "Electron";
if (isBrandedBundle) {
  if (fs.existsSync(oldExec) && !fs.existsSync(newExec)) {
    try {
      fs.renameSync(oldExec, newExec);
      changed = true;
    } catch (err) {
      console.warn(`[brand-macos] Failed to rename Electron executable (${err.message})`);
    }
  }
  if (fs.existsSync(newExec)) {
    execName = "BromideLab";
  }
}

const desired = {
  CFBundleName: "BromideLab",
  CFBundleDisplayName: "BromideLab",
  CFBundleIdentifier: "com.bromidelab.desktop",
  CFBundleIconFile: "bromidelab",
  CFBundleExecutable: execName,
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

function filesEqual(srcBuf, destPath) {
  try {
    const stat = fs.statSync(destPath);
    if (stat.size !== srcBuf.length) return false;
    return fs.readFileSync(destPath).equals(srcBuf);
  } catch {
    return false;
  }
}

for (const [key, val] of Object.entries(desired)) {
  if (readPlistKey(key) !== val) {
    try {
      execFileSync("/usr/bin/plutil", ["-replace", key, "-string", val, plistPath]);
      changed = true;
    } catch (err) {
      console.warn(`[brand-macos] Failed to set ${key} (${err.message})`);
    }
  }
}

const desiredRelExec = `${path.basename(appBundle)}/Contents/MacOS/${execName}`;
if (fs.existsSync(path.join(distDir, desiredRelExec))) {
  try {
    const curPathTxt = fs.existsSync(pathTxt) ? fs.readFileSync(pathTxt, "utf8") : "";
    if (curPathTxt !== desiredRelExec) {
      fs.writeFileSync(pathTxt, desiredRelExec, "utf8");
      changed = true;
    }
  } catch (err) {
    console.warn(`[brand-macos] Failed to update path.txt (${err.message})`);
  }
}

const iconSrc = path.resolve(__dirname, "..", "assets", "icon.icns");
const resDir = path.join(appBundle, "Contents", "Resources");
if (fs.existsSync(iconSrc) && fs.existsSync(resDir)) {
  try {
    const srcBuf = fs.readFileSync(iconSrc);
    for (const targetName of ["bromidelab.icns", "electron.icns"]) {
      const destPath = path.join(resDir, targetName);
      if (!filesEqual(srcBuf, destPath)) {
        fs.copyFileSync(iconSrc, destPath);
        changed = true;
      }
    }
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
  if (fs.existsSync(lsregister)) {
    try {
      if (isBrandedBundle) {
        execFileSync(lsregister, ["-u", electronApp], { stdio: "ignore" });
      }
    } catch {
      // Non-fatal if old path was not registered
    }
    try {
      execFileSync(lsregister, ["-f", appBundle], { stdio: "ignore" });
    } catch {
      // Non-fatal if LaunchServices cannot refresh
    }
  }
}
