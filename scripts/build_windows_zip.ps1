# Build a self-contained, relocatable Windows x64 standalone zip for BromideLab.
# Runs locally using the current repo's .venv (CPython base + site-packages)
# and electron/node_modules/electron/dist.
#
# Usage:
#   .\scripts\build_windows_zip.ps1
# Output:
#   dist\bromidelab-<VERSION>-windows-x64.zip

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Version = (Get-Content -LiteralPath (Join-Path $Root "VERSION") -Raw).Trim()
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
$ElectronDist = Join-Path $Root "electron\node_modules\electron\dist"
$ElectronExe = Join-Path $ElectronDist "electron.exe"

if (-not (Test-Path -LiteralPath $VenvPy)) {
    throw ".venv not found. Run 'uv sync' first."
}
if (-not (Test-Path -LiteralPath $ElectronExe)) {
    throw "electron.exe not found. Run 'npm --prefix electron install' (and 'node electron\node_modules\electron\install.js' if skipped)."
}

$StageRoot = Join-Path $Root "dist\_stage_win"
$PkgDir = Join-Path $StageRoot "bromidelab"
$ZipName = "bromidelab-$Version-windows-x64.zip"
$ZipPath = Join-Path $Root "dist\$ZipName"

Write-Host "==> Building BromideLab $Version standalone zip (windows-x64)" -ForegroundColor Cyan
if (Test-Path -LiteralPath $StageRoot) { Remove-Item -LiteralPath $StageRoot -Recurse -Force }
if (Test-Path -LiteralPath $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
New-Item -ItemType Directory -Force -Path `
    (Join-Path $PkgDir "app\src"), `
    (Join-Path $PkgDir "app\electron"), `
    (Join-Path $PkgDir "runtime\python"), `
    (Join-Path $PkgDir "runtime\site-packages") | Out-Null

# 1. Copy Electron runtime at root, renamed & branded to BromideLab.exe (portable 1-click launch!)
Write-Host "==> Copying Electron runtime -> BromideLab.exe" -ForegroundColor Cyan
robocopy $ElectronDist $PkgDir /E /NFL /NDL /NJH /NJS /NC /NS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy Electron runtime failed ($LASTEXITCODE)" }
Move-Item -LiteralPath (Join-Path $PkgDir "electron.exe") -Destination (Join-Path $PkgDir "BromideLab.exe") -Force

# 2. License, metadata & install/uninstall scripts (verbatim MIT-CC v1.0 required by LICENSE)
# Note: copied AFTER Electron dist because NTFS is case-insensitive and Electron ships a lowercase `version` file!
foreach ($f in @("VERSION", "LICENSE", "ROBOTS.md", "robots.txt")) {
    Copy-Item -LiteralPath (Join-Path $Root $f) -Destination (Join-Path $PkgDir $f) -Force
}
Copy-Item -LiteralPath (Join-Path $Root "scripts\install.ps1") -Destination (Join-Path $PkgDir "install.ps1") -Force
Copy-Item -LiteralPath (Join-Path $Root "scripts\uninstall.ps1") -Destination (Join-Path $PkgDir "uninstall.ps1") -Force

# Brand the copied BromideLab.exe using brand-windows.js (safe even if electron.exe was already branded)
$env:BROMIDELAB_BRAND_EXE = (Join-Path $PkgDir "BromideLab.exe")
try {
    & node (Join-Path $Root "electron\scripts\brand-windows.js")
} finally {
    Remove-Item Env:BROMIDELAB_BRAND_EXE -ErrorAction SilentlyContinue
}

# Remove default_app.asar so Electron loads resources\app instead of the default welcome screen
$DefaultAsar = Join-Path $PkgDir "resources\default_app.asar"
if (Test-Path -LiteralPath $DefaultAsar) {
    Remove-Item -LiteralPath $DefaultAsar -Force
}

# 3. App source & Electron shell code (no node_modules needed at runtime)
Write-Host "==> Copying BromideLab app source" -ForegroundColor Cyan
robocopy (Join-Path $Root "src\bromidelab") (Join-Path $PkgDir "app\src\bromidelab") /E /XD __pycache__ /XF *.pyc /NFL /NDL /NJH /NJS /NC /NS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy src/bromidelab failed ($LASTEXITCODE)" }

foreach ($f in @("package.json", "main.js", "preload.js", "splash.html", "splash-preload.js")) {
    Copy-Item -LiteralPath (Join-Path $Root "electron\$f") -Destination (Join-Path $PkgDir "app\electron\$f") -Force
}
if (Test-Path -LiteralPath (Join-Path $Root "electron\assets")) {
    Copy-Item -LiteralPath (Join-Path $Root "electron\assets") -Destination (Join-Path $PkgDir "app\electron\assets") -Recurse -Force
}

# 4. Tiny resources\app bootstrap so double-clicking BromideLab.exe needs ZERO args or wrapper exe!
$ResAppDir = Join-Path $PkgDir "resources\app"
New-Item -ItemType Directory -Force -Path $ResAppDir | Out-Null
$PkgVersion = if ($Version -match '^v?(\d+\.\d+)(-.*)?$') { "$($Matches[1]).0$($Matches[2])" } else { $Version.TrimStart("v") }
@"
{
  "name": "bromidelab-desktop",
  "version": "$PkgVersion",
  "private": true,
  "main": "main.js"
}
"@ | Set-Content -LiteralPath (Join-Path $ResAppDir "package.json") -Encoding UTF8

(@'
"use strict";

const fs = require("fs");
const os = require("os");
const path = require("path");

const root = path.resolve(__dirname, "..", "..");
const pyHome = path.join(root, "runtime", "python");
const pyBin = path.join(pyHome, "python.exe");
const sitePkgs = path.join(root, "runtime", "site-packages");
const appSrc = path.join(root, "app", "src");

process.env.PYTHONHOME = pyHome;
process.env.PYTHONNOUSERSITE = "1";
process.env.PYTHONPATH = `${appSrc}${path.delimiter}${sitePkgs}`;
process.env.BROMIDELAB_PYTHON = pyBin;
process.env.BROMIDELAB_CWD = root;
if (!process.env.BROMIDELAB_CACHE_DIR) {
  process.env.BROMIDELAB_CACHE_DIR = path.join(
    process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local"),
    "BromideLab"
  );
}
try {
  process.env.BROMIDELAB_VERSION = fs.readFileSync(path.join(root, "VERSION"), "utf8").trim();
} catch {
  process.env.BROMIDELAB_VERSION = "__BROMIDELAB_VERSION__";
}
if (!process.env.BROMIDELAB_RENDER_BACKEND) {
  process.env.BROMIDELAB_RENDER_BACKEND = "wgpu";
}

delete process.env.ELECTRON_RUN_AS_NODE;
require(path.join(root, "app", "electron", "main.js"));
'@).Replace("__BROMIDELAB_VERSION__", $Version) | Set-Content -LiteralPath (Join-Path $ResAppDir "main.js") -Encoding UTF8

# 5. Bundle relocatable CPython base interpreter + locked site-packages
$BasePrefix = (& $VenvPy -c "import sys; print(sys.base_prefix)").Trim()
$SitePkgs = (& $VenvPy -c "import sysconfig; print(sysconfig.get_paths()['purelib'])").Trim()
Write-Host "==> Bundling CPython from: $BasePrefix" -ForegroundColor Cyan
robocopy $BasePrefix (Join-Path $PkgDir "runtime\python") /E /XD __pycache__ test tests idlelib tkinter turtledemo Scripts /XF *.pyc /NFL /NDL /NJH /NJS /NC /NS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy CPython failed ($LASTEXITCODE)" }

Write-Host "==> Bundling Python packages from: $SitePkgs" -ForegroundColor Cyan
robocopy $SitePkgs (Join-Path $PkgDir "runtime\site-packages") /E /XD __pycache__ "bromidelab-*.dist-info" "bromidelab*.egg-info" /XF *.pyc *.pth _editable* __editable__* /NFL /NDL /NJH /NJS /NC /NS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { throw "robocopy site-packages failed ($LASTEXITCODE)" }

# 6. One-command relocatable CLI launcher (bromidelab.cmd)
@'
@echo off
setlocal EnableExtensions
set "SELF_DIR=%~dp0"
if "%SELF_DIR:~-1%"=="\" set "SELF_DIR=%SELF_DIR:~0,-1%"

set "PYTHONHOME=%SELF_DIR%\runtime\python"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH=%SELF_DIR%\app\src;%SELF_DIR%\runtime\site-packages"
set "BROMIDELAB_PYTHON=%SELF_DIR%\runtime\python\python.exe"
set "BROMIDELAB_CWD=%SELF_DIR%"
if not defined BROMIDELAB_CACHE_DIR set "BROMIDELAB_CACHE_DIR=%LOCALAPPDATA%\BromideLab"
set /p BROMIDELAB_VERSION=<"%SELF_DIR%\VERSION"
if not defined BROMIDELAB_RENDER_BACKEND set "BROMIDELAB_RENDER_BACKEND=wgpu"
set "ELECTRON_RUN_AS_NODE="

if "%~1"=="" goto :launch_app
if /I "%~1"=="app" goto :launch_app_shift
if /I "%~1"=="ui" goto :run_cli
if /I "%~1"=="render" goto :run_cli
if /I "%~1"=="stocks" goto :run_cli
if /I "%~1"=="--version" goto :run_cli
if /I "%~1"=="-V" goto :run_cli
if /I "%~1"=="--help" goto :run_cli
if /I "%~1"=="-h" goto :run_cli
goto :launch_app

:launch_app_shift
shift
:launch_app
start "" "%SELF_DIR%\BromideLab.exe" %*
exit /b 0

:run_cli
"%BROMIDELAB_PYTHON%" -m bromidelab.cli %*
exit /b %ERRORLEVEL%
'@ | Set-Content -LiteralPath (Join-Path $PkgDir "bromidelab.cmd") -Encoding ASCII

# 7. Double-click installer wrapper (no CLI required!)
@'
@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1"
echo.
pause
'@ | Set-Content -LiteralPath (Join-Path $PkgDir "Install BromideLab.cmd") -Encoding ASCII

# 8. Quick README.txt inside the zip
@"
BromideLab $Version — Standalone Windows (x64) Bundle
License: MIT + Common Creator License (MIT-CC v1.0) — see LICENSE

No Python, Node.js, uv, or npm required.

Quick Start (Portable — zero install):
  Double-click BromideLab.exe

Install (Start Menu + PATH + Settings -> Apps):
  Double-click "Install BromideLab.cmd"
  or run in PowerShell:
    powershell -ExecutionPolicy Bypass -File .\install.ps1

CLI Usage (after installing or from this folder):
  bromidelab                                    # launch desktop app (GPU mode)
  bromidelab --cpu                              # force CPU DAG mode
  bromidelab ui --source C:\path\to\raw-folder
  bromidelab stocks
  bromidelab --version
  bromidelab render C:\path\to\raws --stock gold_negative --out out\

Uninstall:
  Settings -> Apps -> BromideLab, or:
    powershell -ExecutionPolicy Bypass -File .\uninstall.ps1
    powershell -ExecutionPolicy Bypass -File .\uninstall.ps1 -Purge
"@ | Set-Content -LiteralPath (Join-Path $PkgDir "README.txt") -Encoding UTF8

# 9. Zip bundle
Write-Host "==> Zipping to dist\$ZipName" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path (Join-Path $Root "dist") | Out-Null
Compress-Archive -Path $PkgDir -DestinationPath $ZipPath -CompressionLevel Optimal -Force
Remove-Item -LiteralPath $StageRoot -Recurse -Force

$SizeMB = [Math]::Round((Get-Item -LiteralPath $ZipPath).Length / 1MB, 1)
$Hash = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash
Write-Host "==> Built: $ZipPath ($SizeMB MB)" -ForegroundColor Green
Write-Host "==> SHA256: $Hash" -ForegroundColor Green
