# Branching, Versioning & Local Release Workflow

BromideLab stays in **beta** using simple sequential versions: `v0.1-beta`, `v0.2-beta`, ..., `v0.123-beta`.

## Single Source of Truth

| File | Format | Example |
|---|---|---|
| `VERSION` | Display / tag / zip name | `v0.1-beta` |
| `pyproject.toml` | PEP 440 | `0.1b0` |
| `electron/package.json` | SemVer | `0.1.0-beta` |

Runtime display strings (`./bromidelab --version`, `/api/health`, Electron About panel) all read directly from `VERSION`.

## Branch Rules

1. **All changes go on feature or fix branches** (e.g. `feat/batch-gpu`, `fix/stuck-spinner`).
2. **Merge to `main` via PR** once verified (`uv run python -m unittest tests/test_v5_integration.py -v`).
3. **Every merge to `main` bumps the version** (`VERSION`, `pyproject.toml`, `electron/package.json`) and gets a git tag (`v0.1-beta`, `v0.2-beta`, ...).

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
- `src/bromidelab` + `electron/` shell + `Electron.app`
- 1-command `./bromidelab` CLI launcher (defaults to desktop app in GPU / `wgpu` mode; also supports `app`, `ui`, `render`, `stocks`, `--version`, `--gpu`, `--cpu`)
- Verbatim `LICENSE` (`MIT-CC v1.0`), `ROBOTS.md`, `robots.txt`, and `README.txt`

## Publishing a Beta Release on GitHub (When Ready)

```bash
VERSION="$(tr -d '[:space:]' < VERSION)"
git tag "$VERSION"
git push origin "$VERSION"
gh release create "$VERSION" "dist/bromidelab-${VERSION}-macos-arm64.zip" \
  --title "BromideLab ${VERSION} (macOS Apple Silicon)" \
  --prerelease \
  --notes "Standalone macOS arm64 beta zip (tested on Apple Silicon only). See LICENSE (MIT-CC v1.0)."
```
