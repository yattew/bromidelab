#!/usr/bin/env node
"use strict";

const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

if (process.platform !== "win32") {
  process.exit(0);
}

const exePath =
  process.env.BROMIDELAB_BRAND_EXE ||
  path.resolve(__dirname, "..", "node_modules", "electron", "dist", "electron.exe");
const iconPath = path.resolve(__dirname, "..", "assets", "icon.ico");

if (!fs.existsSync(exePath)) {
  process.exit(0);
}

const versionFile = path.resolve(__dirname, "..", "..", "VERSION");
let displayVersion = "v0.1-beta";
try {
  const val = fs.readFileSync(versionFile, "utf8").trim();
  if (val) displayVersion = val;
} catch {
  // fallback
}

const args = [
  "--set-version-string", "FileDescription", "BromideLab",
  "--set-version-string", "ProductName", "BromideLab",
  "--set-version-string", "InternalName", "BromideLab",
  "--set-version-string", "OriginalFilename", "BromideLab.exe",
  "--set-version-string", "CompanyName", "BromideLab",
  "--set-version-string", "LegalCopyright", "MIT-CC v1.0",
  "--set-file-version", "0.1.0",
  "--set-product-version", displayVersion.replace(/^v/, ""),
];
if (fs.existsSync(iconPath)) {
  args.push("--set-icon", iconPath);
}

async function main() {
  const localRcedit = path.resolve(__dirname, "..", "node_modules", "rcedit", "bin", "rcedit-x64.exe");
  if (fs.existsSync(localRcedit)) {
    execFileSync(localRcedit, [exePath, ...args], { stdio: "inherit" });
    console.log(`[brand-windows] Branded ${exePath}`);
    return;
  }
  const { rcedit } = await import("rcedit");
  await rcedit(exePath, {
    "version-string": {
      FileDescription: "BromideLab",
      ProductName: "BromideLab",
      InternalName: "BromideLab",
      OriginalFilename: "BromideLab.exe",
      CompanyName: "BromideLab",
      LegalCopyright: "MIT-CC v1.0",
    },
    "file-version": "0.1.0",
    "product-version": displayVersion.replace(/^v/, ""),
    ...(fs.existsSync(iconPath) ? { icon: iconPath } : {}),
  });
  console.log(`[brand-windows] Branded ${exePath}`);
}

main().catch((err) => {
  console.warn(`[brand-windows] Skipped branding (${err.message})`);
});
