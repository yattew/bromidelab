#!/usr/bin/env bash
set -euo pipefail

# BromideLab macOS (Apple Silicon / arm64) installer.
# Works both:
#   1) From inside an unzipped release folder:   ./install.sh
#   2) As a 1-line remote installer:             curl -fsSL https://raw.githubusercontent.com/yattew/bromidelab/main/scripts/install.sh | bash

REPO="yattew/bromidelab"
DEFAULT_VERSION="v0.1-beta"
INSTALL_ROOT="${HOME}/Applications/.bromidelab-runtime"
APP_BUNDLE="${HOME}/Applications/BromideLab.app"
BIN_DIR="${HOME}/.local/bin"
CLI_LINK="${BIN_DIR}/bromidelab"
CACHE_DIR="${HOME}/Library/Application Support/BromideLab"
LSREGISTER="/System/Library/Frameworks/CoreServices.framework/Versions/A/Frameworks/LaunchServices.framework/Versions/A/Support/lsregister"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: This installer is for macOS only." >&2
  exit 1
fi
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "Warning: BromideLab ${DEFAULT_VERSION} is built and tested for Apple Silicon (arm64); detected ${ARCH}." >&2
fi

# Prevent overwriting while BromideLab is open from the installed runtime.
if pgrep -f "$INSTALL_ROOT/runtime/electron/Electron.app" >/dev/null 2>&1; then
  echo "BromideLab is currently running. Please quit BromideLab and re-run install.sh." >&2
  exit 1
fi

# Detect local unzipped bundle vs remote curl|bash mode.
LOCAL_SRC=""
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if [[ -x "$SCRIPT_DIR/bromidelab" && -d "$SCRIPT_DIR/runtime/electron/Electron.app" ]]; then
    LOCAL_SRC="$SCRIPT_DIR"
  fi
fi

TMP_DIR=""
cleanup() {
  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

if [[ -n "$LOCAL_SRC" ]]; then
  SRC_DIR="$LOCAL_SRC"
  VERSION="$(tr -d '[:space:]' < "$SRC_DIR/VERSION" 2>/dev/null || echo "$DEFAULT_VERSION")"
  echo "==> Installing local BromideLab ${VERSION} bundle..."
else
  VERSION="${BROMIDELAB_VERSION_OVERRIDE:-$DEFAULT_VERSION}"
  ZIP_URL="https://github.com/${REPO}/releases/download/${VERSION}/bromidelab-${VERSION}-macos-arm64.zip"
  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/bromidelab-install.XXXXXX")"
  ZIP_PATH="${TMP_DIR}/bromidelab.zip"
  echo "==> Downloading BromideLab ${VERSION} (macOS arm64)..."
  curl -fL --progress-bar "$ZIP_URL" -o "$ZIP_PATH"
  echo "==> Extracting..."
  unzip -q "$ZIP_PATH" -d "$TMP_DIR"
  SRC_DIR="${TMP_DIR}/bromidelab"
  if [[ ! -x "$SRC_DIR/bromidelab" ]]; then
    echo "Error: Downloaded archive does not contain bromidelab launcher." >&2
    exit 1
  fi
fi

echo "==> Installing to ${INSTALL_ROOT}..."
mkdir -p "${HOME}/Applications" "$BIN_DIR" "$CACHE_DIR"
rm -rf "$INSTALL_ROOT"
# Copy cleanly (works whether SRC_DIR is on same or different volume, and keeps unzipped folder intact).
cp -a "$SRC_DIR" "$INSTALL_ROOT"
chmod +x "$INSTALL_ROOT/bromidelab"
if [[ -f "$INSTALL_ROOT/uninstall.sh" ]]; then
  chmod +x "$INSTALL_ROOT/uninstall.sh"
fi

# Build lightweight BromideLab.app wrapper bundle for Spotlight / Launchpad / Applications.
echo "==> Creating ${APP_BUNDLE}..."
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

if [[ -f "$INSTALL_ROOT/runtime/electron/Electron.app/Contents/Resources/bromidelab.icns" ]]; then
  cp "$INSTALL_ROOT/runtime/electron/Electron.app/Contents/Resources/bromidelab.icns" \
    "$APP_BUNDLE/Contents/Resources/bromidelab.icns"
elif [[ -f "$INSTALL_ROOT/app/electron/assets/icon.icns" ]]; then
  cp "$INSTALL_ROOT/app/electron/assets/icon.icns" \
    "$APP_BUNDLE/Contents/Resources/bromidelab.icns"
fi

cat > "$APP_BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>BromideLab</string>
  <key>CFBundleDisplayName</key>
  <string>BromideLab</string>
  <key>CFBundleIdentifier</key>
  <string>com.bromidelab.desktop</string>
  <key>CFBundleExecutable</key>
  <string>BromideLab</string>
  <key>CFBundleIconFile</key>
  <string>bromidelab</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION#v}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION#v}</string>
  <key>LSMinimumSystemVersion</key>
  <string>12.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST

cat > "$APP_BUNDLE/Contents/MacOS/BromideLab" <<WRAPPER
#!/usr/bin/env bash
exec "${INSTALL_ROOT}/bromidelab" "\$@"
WRAPPER
chmod +x "$APP_BUNDLE/Contents/MacOS/BromideLab"

echo "==> Removing macOS quarantine attribute..."
xattr -dr com.apple.quarantine "$INSTALL_ROOT" 2>/dev/null || true
xattr -dr com.apple.quarantine "$APP_BUNDLE" 2>/dev/null || true

# Symlink CLI into ~/.local/bin/bromidelab
ln -sf "$INSTALL_ROOT/bromidelab" "$CLI_LINK"

# Refresh LaunchServices so Spotlight & Launchpad see BromideLab.app right away.
touch "$APP_BUNDLE"
if [[ -x "$LSREGISTER" ]]; then
  "$LSREGISTER" -f "$APP_BUNDLE" >/dev/null 2>&1 || true
fi

echo ""
echo "Done! BromideLab ${VERSION} installed."
echo "  App:  ${APP_BUNDLE} (open from Spotlight, Launchpad, or Finder)"
echo "  CLI:  ${CLI_LINK} (runs in GPU mode by default)"
echo "  Data: ${CACHE_DIR}"

case ":${PATH}:" in
  *":${BIN_DIR}:"*) ;;
  *)
    echo ""
    echo "Note: ${BIN_DIR} is not on your PATH yet. To run 'bromidelab' from any terminal, add:"
    echo "  echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc && source ~/.zshrc"
    ;;
esac
