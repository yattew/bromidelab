#!/usr/bin/env bash
set -euo pipefail

# Build a self-contained, relocatable macOS standalone zip for BromideLab.
# Runs locally using the current repo's .venv (CPython base + site-packages)
# and electron/node_modules/electron/dist/Electron.app.
#
# Usage:
#   ./scripts/build_macos_zip.sh
# Output:
#   dist/bromidelab-<VERSION>-macos-<ARCH>.zip

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(tr -d '[:space:]' < "$ROOT/VERSION")"
ARCH="$(uname -m)"
if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: build_macos_zip.sh must be run on macOS." >&2
  exit 1
fi
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "Error: .venv not found. Run 'uv sync' first." >&2
  exit 1
fi
ELECTRON_APP="$ROOT/electron/node_modules/electron/dist/Electron.app"
if [[ ! -d "$ELECTRON_APP" ]]; then
  echo "Error: Electron.app not found. Run 'npm --prefix electron install' first." >&2
  exit 1
fi

STAGE_ROOT="$ROOT/dist/_stage"
PKG_DIR="$STAGE_ROOT/bromidelab"
ZIP_NAME="bromidelab-${VERSION}-macos-${ARCH}.zip"
ZIP_PATH="$ROOT/dist/$ZIP_NAME"

echo "==> Building BromideLab ${VERSION} standalone zip (macos-${ARCH})"
rm -rf "$STAGE_ROOT" "$ZIP_PATH"
mkdir -p "$PKG_DIR/app/src" "$PKG_DIR/app/electron" "$PKG_DIR/runtime/python" "$PKG_DIR/runtime/site-packages" "$PKG_DIR/runtime/electron"

# 1. License, metadata & install/uninstall scripts (verbatim MIT-CC v1.0 required by LICENSE)
cp "$ROOT/VERSION" "$PKG_DIR/VERSION"
cp "$ROOT/LICENSE" "$PKG_DIR/LICENSE"
cp "$ROOT/ROBOTS.md" "$PKG_DIR/ROBOTS.md"
cp "$ROOT/robots.txt" "$PKG_DIR/robots.txt"
cp "$ROOT/scripts/install.sh" "$PKG_DIR/install.sh"
cp "$ROOT/scripts/uninstall.sh" "$PKG_DIR/uninstall.sh"
chmod +x "$PKG_DIR/install.sh" "$PKG_DIR/uninstall.sh"

# 2. App source & Electron shell code (no node_modules needed at runtime)
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$ROOT/src/bromidelab" "$PKG_DIR/app/src/"
cp "$ROOT/electron/package.json" "$PKG_DIR/app/electron/"
cp "$ROOT/electron/main.js" "$PKG_DIR/app/electron/"
cp "$ROOT/electron/preload.js" "$PKG_DIR/app/electron/"
cp "$ROOT/electron/splash.html" "$PKG_DIR/app/electron/"
cp "$ROOT/electron/splash-preload.js" "$PKG_DIR/app/electron/"
if [[ -d "$ROOT/electron/assets" ]]; then
  cp -a "$ROOT/electron/assets" "$PKG_DIR/app/electron/assets"
fi

# 3. Bundle relocatable CPython base interpreter + site-packages
BASE_PREFIX="$("$ROOT/.venv/bin/python" -c 'import sys; print(sys.base_prefix)')"
SITE_PKGS="$("$ROOT/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "==> Bundling CPython from: $BASE_PREFIX"
rsync -a --exclude '__pycache__' --exclude 'test' --exclude 'tests' --exclude 'idlelib' --exclude 'tkinter' --exclude 'turtledemo' \
  "$BASE_PREFIX/" "$PKG_DIR/runtime/python/"

echo "==> Bundling Python packages from: $SITE_PKGS"
rsync -a \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '*.pth' \
  --exclude '_editable*' \
  --exclude '__editable__*' \
  --exclude 'bromidelab-*.dist-info' \
  --exclude 'bromidelab*.egg-info' \
  "$SITE_PKGS/" "$PKG_DIR/runtime/site-packages/"

# 4. Bundle Electron.app (macOS binary) with BromideLab name & BETA icon
echo "==> Bundling & branding Electron.app"
cp -a "$ELECTRON_APP" "$PKG_DIR/runtime/electron/Electron.app"
BUNDLE_PLIST="$PKG_DIR/runtime/electron/Electron.app/Contents/Info.plist"
BUNDLE_RES="$PKG_DIR/runtime/electron/Electron.app/Contents/Resources"
if [[ -f "$BUNDLE_PLIST" ]]; then
  /usr/bin/plutil -replace CFBundleName -string "BromideLab" "$BUNDLE_PLIST"
  /usr/bin/plutil -replace CFBundleDisplayName -string "BromideLab" "$BUNDLE_PLIST"
  /usr/bin/plutil -replace CFBundleIdentifier -string "com.bromidelab.desktop" "$BUNDLE_PLIST"
  /usr/bin/plutil -replace CFBundleIconFile -string "bromidelab" "$BUNDLE_PLIST"
fi
if [[ -f "$ROOT/electron/assets/icon.icns" && -d "$BUNDLE_RES" ]]; then
  cp "$ROOT/electron/assets/icon.icns" "$BUNDLE_RES/bromidelab.icns"
  cp "$ROOT/electron/assets/icon.icns" "$BUNDLE_RES/electron.icns"
fi
touch "$PKG_DIR/runtime/electron/Electron.app"

# 5. One-command relocatable CLI launcher
cat > "$PKG_DIR/bromidelab" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail

# Resolve symlinks so ~/.local/bin/bromidelab -> ~/Applications/.bromidelab-runtime/bromidelab works.
SOURCE="${BASH_SOURCE[0]}"
while [[ -L "$SOURCE" ]]; do
  DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  [[ "$SOURCE" != /* ]] && SOURCE="$DIR/$SOURCE"
done
SELF_DIR="$(cd -P "$(dirname "$SOURCE")" && pwd)"
PY_HOME="$SELF_DIR/runtime/python"
PY_BIN="$PY_HOME/bin/python3"
if [[ ! -x "$PY_BIN" ]]; then
  PY_BIN="$PY_HOME/bin/python"
fi

# Keep runtime 100% self-contained & offline (no user site, no global Python/Node needed).
export PYTHONHOME="$PY_HOME"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$SELF_DIR/app/src:$SELF_DIR/runtime/site-packages"
export BROMIDELAB_PYTHON="$PY_BIN"
export BROMIDELAB_CWD="$SELF_DIR"
export BROMIDELAB_ELECTRON_BIN="$SELF_DIR/runtime/electron/Electron.app/Contents/MacOS/Electron"
export BROMIDELAB_ELECTRON_APP_DIR="$SELF_DIR/app/electron"
export BROMIDELAB_CACHE_DIR="${BROMIDELAB_CACHE_DIR:-$HOME/Library/Application Support/BromideLab}"
export BROMIDELAB_VERSION="$(tr -d '[:space:]' < "$SELF_DIR/VERSION")"
export BROMIDELAB_RENDER_BACKEND="${BROMIDELAB_RENDER_BACKEND:-wgpu}"

# Strip Node flags rejected by Electron (e.g. --use-openssl-ca).
unset ELECTRON_RUN_AS_NODE || true
if [[ -n "${NODE_OPTIONS:-}" ]]; then
  cleaned=""
  for tok in $NODE_OPTIONS; do
    if [[ "$tok" != "--use-openssl-ca" && "$tok" != "--use-bundled-ca" ]]; then
      cleaned="${cleaned:+$cleaned }$tok"
    fi
  done
  if [[ -n "$cleaned" ]]; then
    export NODE_OPTIONS="$cleaned"
  else
    unset NODE_OPTIONS
  fi
fi

# Default command: `./bromidelab` (no args) launches the desktop app in GPU mode.
if [[ $# -eq 0 ]]; then
  set -- app
elif [[ "$1" != "app" && "$1" != "ui" && "$1" != "render" && "$1" != "stocks" && "$1" != "--version" && "$1" != "-V" && "$1" != "--help" && "$1" != "-h" ]]; then
  set -- app "$@"
fi

# Fast path for `app` so Electron launches directly without extra Python wrapper overhead.
if [[ "${1:-}" == "app" ]]; then
  shift
  PORT=8765
  CDP_PORT=0
  DEV_MODE=0
  BACKEND_FLAG="--gpu"
  if [[ "$BROMIDELAB_RENDER_BACKEND" == "cpu" ]]; then
    BACKEND_FLAG="--cpu"
  elif [[ "$BROMIDELAB_RENDER_BACKEND" == "auto" ]]; then
    BACKEND_FLAG=""
  fi
  EXTRA_ARGS=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --gpu) export BROMIDELAB_RENDER_BACKEND=wgpu; BACKEND_FLAG="--gpu" ;;
      --cpu) export BROMIDELAB_RENDER_BACKEND=cpu; BACKEND_FLAG="--cpu" ;;
      --dev) DEV_MODE=1; EXTRA_ARGS+=("--dev") ;;
      --port) shift; PORT="${1:-8765}" ;;
      --port=*) PORT="${1#*=}" ;;
      --cdp-port) shift; CDP_PORT="${1:-0}" ;;
      --cdp-port=*) CDP_PORT="${1#*=}" ;;
      --source|-s) shift; EXTRA_ARGS+=("--source=${1:-}") ;;
      --source=*) EXTRA_ARGS+=("$1") ;;
      --ui-url) shift; EXTRA_ARGS+=("--ui-url=${1:-}") ;;
      --ui-url=*) EXTRA_ARGS+=("$1") ;;
      *) EXTRA_ARGS+=("$1") ;;
    esac
    shift
  done
  if [[ -n "$BACKEND_FLAG" ]]; then
    EXTRA_ARGS+=("$BACKEND_FLAG")
  fi
  if [[ "$DEV_MODE" -eq 1 && "$CDP_PORT" == "0" ]]; then
    CDP_PORT=9222
  fi
  exec "$BROMIDELAB_ELECTRON_BIN" "$BROMIDELAB_ELECTRON_APP_DIR" \
    "--port=$PORT" "--cdp-port=$CDP_PORT" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

exec "$PY_BIN" -m bromidelab.cli "$@"
LAUNCHER
chmod +x "$PKG_DIR/bromidelab"

# 6. Quick README.txt inside the zip
cat > "$PKG_DIR/README.txt" <<README
BromideLab ${VERSION} — Standalone macOS (${ARCH}) Bundle
License: MIT + Common Creator License (MIT-CC v1.0) — see LICENSE

Tested on macOS Apple Silicon only. No Python, Node.js, uv, or npm required.

Quick Start (Install to ~/Applications + Spotlight + CLI):
  ./install.sh

Portable Run (without installing):
  1. If macOS Gatekeeper blocks the unsigned bundle on first run:
       xattr -dr com.apple.quarantine .

  2. Launch the desktop app (defaults to GPU / WebGPU Metal mode):
       ./bromidelab
       ./bromidelab --source /path/to/your/raw-folder
       ./bromidelab app --cpu   # override and force CPU DAG

  3. Web UI / CLI only:
       ./bromidelab ui --source /path/to/your/raw-folder
       ./bromidelab stocks
       ./bromidelab --version
       ./bromidelab render /path/to/raws --stock kodak_gold_200 --out out/

Uninstall:
  ./uninstall.sh           # keeps edits/cache in ~/Library/Application Support/BromideLab
  ./uninstall.sh --purge   # removes edits/cache too
README

# 7. Strip quarantine/DS_Store and create zip (preserving symlinks for Electron frameworks!)
find "$PKG_DIR" -name '.DS_Store' -delete
echo "==> Zipping to dist/$ZIP_NAME"
(cd "$STAGE_ROOT" && zip -qry "$ZIP_PATH" bromidelab)
rm -rf "$STAGE_ROOT"

SIZE="$(du -sh "$ZIP_PATH" | cut -f1)"
echo "==> Built: $ZIP_PATH ($SIZE)"
