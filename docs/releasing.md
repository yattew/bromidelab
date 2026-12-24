# Branching, Versioning & Local Release Workflow

BromideLab stays in **beta** using simple sequential versions: `v0.1-beta`, `v0.2-beta`, ..., `v0.123-beta`.

> **Current hold:** Keep version at **`v0.1-beta`** until macOS, Windows, and Linux support are all in place. Do not bump `VERSION` for incremental macOS-only or Windows-only beta updates unless explicitly requested.

## Machine Split

- **macOS (primary dev box):** Core development and local `macos-arm64` zip builds (`./scripts/build_macos_zip.sh`).
- **Windows (deployment/release box):** Native x64 validation, `wgpu` DX12/Vulkan verification, and Windows zip builds. See [context.md](./context.md#7-windows-deployment--release-agent-checklist).

## Single Source of Truth

| File | Format | Current |
|---|---|---|
| `VERSION` | Display / tag / zip name | `v0.1-beta` |
| `pyproject.toml` | PEP 440 | `0.1.0b0` |
| `electron/package.json` | SemVer | `0.1.0-beta` |

Runtime display strings (`./bromidelab --version`, `/api/health`, Electron About panel) all read directly from `VERSION`.

## Branch Rules

1. **All changes go on feature or fix branches** (e.g. `feat/batch-gpu`, `fix/stuck-spinner`).
2. **Merge to `main` once verified** (`uv run python -m unittest tests/test_v5_integration.py -v`).
3. **Once multi-platform betas ship**, every merge to `main` bumps the version (`VERSION`, `pyproject.toml`, `electron/package.json`) and gets a git tag (`v0.1-beta`, `v0.2-beta`, ...).

## Building a Standalone macOS Zip (Local)

```bash
# Ensure dependencies match uv.lock & electron/package.json
uv sync
npm --prefix electron install

# Build dist/bromidelab-<VERSION>-macos-arm64.zip
chmod +x scripts/build_macos_zip.sh
./scripts/build_macos_zip.sh
```

The zip bundles:
- Relocatable CPython runtime + locked Python packages (`wgpu`, `pyoidn`, `rawpy`, OpenCV, SciPy, FastAPI)
- `src/bromidelab` + `electron/` shell + branded `Electron.app` (custom `BETA` darkroom icon)
- Symlink-safe 1-command `./bromidelab` CLI launcher (defaults to desktop app in GPU / `wgpu` mode; also supports `app`, `ui`, `render`, `stocks`, `--version`, `--gpu`, `--cpu`)
- `install.sh` (installs runtime to `~/Applications/.bromidelab-runtime/`, wrapper app to `~/Applications/BromideLab.app`, CLI symlink to `~/.local/bin/bromidelab`, clears `com.apple.quarantine`, creates `~/Library/Application Support/BromideLab`) and `uninstall.sh` (`--purge` optional)
- Verbatim `LICENSE` (`MIT-CC v1.0`), `ROBOTS.md`, and `robots.txt`

## Publishing / Updating the Beta Release on GitHub (When Approved)

```bash
VERSION="$(tr -d '[:space:]' < VERSION)"

# First time for a tag:
git tag "$VERSION"
git push origin "$VERSION"
gh release create "$VERSION" "dist/bromidelab-${VERSION}-macos-arm64.zip" \
  --title "BromideLab ${VERSION} (macOS Apple Silicon)" \
  --prerelease \
  --notes "Standalone macOS arm64 beta zip (tested on Apple Silicon only). See LICENSE (MIT-CC v1.0)."

# Updating an asset on the existing v0.1-beta release:
gh release upload "$VERSION" "dist/bromidelab-${VERSION}-macos-arm64.zip" --clobber
```

User 1-line macOS install/uninstall:

```bash
curl -fsSL https://raw.githubusercontent.com/yattew/bromidelab/main/scripts/install.sh | bash
curl -fsSL https://raw.githubusercontent.com/yattew/bromidelab/main/scripts/uninstall.sh | bash
```
