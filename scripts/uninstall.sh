#!/usr/bin/env bash
set -euo pipefail

# BromideLab macOS uninstaller.
# Usage:
#   ./uninstall.sh             # removes app & CLI, keeps edits/cache
#   ./uninstall.sh --purge     # also deletes ~/Library/Application Support/BromideLab
# Or via curl:
#   curl -fsSL https://raw.githubusercontent.com/yattew/bromidelab/main/scripts/uninstall.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/yattew/bromidelab/main/scripts/uninstall.sh | bash -s -- --purge

PURGE=0
for arg in "$@"; do
  case "$arg" in
    --purge) PURGE=1 ;;
    -h|--help)
      echo "Usage: uninstall.sh [--purge]"
      echo "  --purge   Also delete ~/Library/Application Support/BromideLab (edits & cached previews)"
      exit 0
      ;;
  esac
done

INSTALL_ROOT="${HOME}/Applications/.bromidelab-runtime"
APP_BUNDLE="${HOME}/Applications/BromideLab.app"
CLI_LINK="${HOME}/.local/bin/bromidelab"
CACHE_DIR="${HOME}/Library/Application Support/BromideLab"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/LaunchServices.framework/Versions/A/Support/lsregister"

if pgrep -f "$INSTALL_ROOT/runtime/electron/Electron.app" >/dev/null 2>&1; then
  echo "BromideLab is currently running. Please quit BromideLab and re-run uninstall.sh." >&2
  exit 1
fi

if [[ -d "$APP_BUNDLE" && -x "$LSREGISTER" ]]; then
  "$LSREGISTER" -u "$APP_BUNDLE" >/dev/null 2>&1 || true
fi

if [[ -e "$APP_BUNDLE" ]]; then
  rm -rf "$APP_BUNDLE"
  echo "Removed ${APP_BUNDLE}"
fi

if [[ -e "$INSTALL_ROOT" ]]; then
  rm -rf "$INSTALL_ROOT"
  echo "Removed ${INSTALL_ROOT}"
fi

if [[ -L "$CLI_LINK" ]]; then
  TARGET="$(readlink "$CLI_LINK" 2>/dev/null || true)"
  if [[ "$TARGET" == "$INSTALL_ROOT/"* || "$TARGET" == "$INSTALL_ROOT/bromidelab" ]]; then
    rm -f "$CLI_LINK"
    echo "Removed ${CLI_LINK}"
  fi
fi

if [[ "$PURGE" -eq 1 ]]; then
  if [[ -d "$CACHE_DIR" ]]; then
    rm -rf "$CACHE_DIR"
    echo "Purged ${CACHE_DIR}"
  fi
else
  if [[ -d "$CACHE_DIR" ]]; then
    echo "Kept user data/cache at ${CACHE_DIR} (pass --purge to remove it)."
  fi
fi

echo "BromideLab uninstalled."
