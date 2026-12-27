#!/usr/bin/env node
"use strict";

const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

if (process.platform !== "win32") {
  process.exit(0);
}

const isReleaseBuild = Boolean(process.env.BROMIDELAB_BRAND_EXE);
const exePath =
  process.env.BROMIDELAB_BRAND_EXE ||
  path.resolve(__dirname, "..", "node_modules", "electron", "dist", "electron.exe");
const iconPath = path.resolve(__dirname, "..", "assets", "icon.ico");

if (!fs.existsSync(exePath)) {
  if (isReleaseBuild) {
    console.error(`[brand-windows] Target executable not found: ${exePath}`);
    process.exit(1);
  }
  process.exit(0);
}

const versionFile = path.resolve(__dirname, "..", "..", "VERSION");
let displayVersion = "v0.2-beta";
try {
  const val = fs.readFileSync(versionFile, "utf8").trim();
  if (val) displayVersion = val;
} catch {
  // fallback
}

const productVersionText = displayVersion.replace(/^v/i, "");
const versionMatch = productVersionText.match(/^(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:\.(\d+))?/);
const numericVersion = versionMatch
  ? `${versionMatch[1]}.${versionMatch[2] ?? "0"}.${versionMatch[3] ?? "0"}.${versionMatch[4] ?? "0"}`
  : "0.0.0.0";

const args = [
  "--set-version-string", "FileDescription", "BromideLab",
  "--set-version-string", "ProductName", "BromideLab",
  "--set-version-string", "InternalName", "BromideLab",
  "--set-version-string", "OriginalFilename", "BromideLab.exe",
  "--set-version-string", "CompanyName", "BromideLab",
  "--set-version-string", "LegalCopyright", "MIT-CC v1.0",
  "--set-version-string", "ProductVersion", productVersionText,
  "--set-file-version", numericVersion,
  "--set-product-version", numericVersion,
];
if (fs.existsSync(iconPath)) {
  args.push("--set-icon", iconPath);
}

async function main() {
  const localRcedit = path.resolve(__dirname, "..", "node_modules", "rcedit", "bin", "rcedit.exe");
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
      ProductVersion: productVersionText,
    },
    "file-version": numericVersion,
    "product-version": numericVersion,
    ...(fs.existsSync(iconPath) ? { icon: iconPath } : {}),
  });
  console.log(`[brand-windows] Branded ${exePath}`);
}

main().catch((err) => {
  if (isReleaseBuild) {
    console.error(`[brand-windows] Branding failed (${err.message})`);
    process.exit(1);
  }
  console.warn(`[brand-windows] Skipped branding (${err.message})`);
});
