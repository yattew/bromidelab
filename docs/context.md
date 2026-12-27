# BromideLab Project Context

Living overview of BromideLab for **humans and coding agents**. Covers project philosophy, architecture story, design rationale, invariants, machine workflow, and platform notes. Keep this document version-agnostic and updated whenever core decisions or invariants change.

- **Architecture & module layout:** [architecture.md](./architecture.md)
- **macOS setup:** [setup-macos.md](./setup-macos.md)
- **Branching, versioning & release process:** [releasing.md](./releasing.md)
- **TODO & deferred optimizations:** [todo.md](./todo.md)
- **Hard constants & tuning reference:** [constants.md](./constants.md)

---

## 1. What BromideLab Is

BromideLab is a local-first, photochemical darkroom RAW photo editor with film simulations at its core. It pairs a desktop Electron shell and vanilla JS UI with a FastAPI orchestrator and isolated Python worker processes for live previewing, denoising, film simulation, and full-resolution export.

- **Source-available license:** Custom **MIT + Common Creator License (`MIT-CC v1.0`)** in `LICENSE` (with `ROBOTS.md` and `robots.txt`). Every copy, build, or distribution must keep `LICENSE` verbatim.
- **Read-only user media:** Original RAW and standard image files are never mutated. Edits, caches, and state live in dedicated app cache directories.

---

## 2. How the Architecture Evolved

BromideLab did not start as a multi-engine GPU pipeline. Each major shift solved a concrete bottleneck:

1. **Responsive UI & process isolation:** Heavy pixel work (RAW decode, denoising, film simulation) was separated from the FastAPI orchestrator and UI over local IPC so panning, zooming, cancellation, and SSE updates stay responsive under load.
2. **World-space mipmap tiles & ROI caching:** Recomputing whole images on every zoom or slider move was too slow. Switching to world-space mipmap tiles with overlapping-ROI reuse and background base-tile prerendering cut redundant work and let the UI measure true user-observed click-to-stable latency.
3. **Hardware auto-scaling:** Rather than tuning for a single machine, `src/bromidelab/hardware.py` probes CPU cores and RAM to size worker threads, OpenCV thread caps, and byte-bounded LRU caches (baseline target: 4 cores / 16 GB RAM, scaling up automatically on larger hosts).
4. **Static 8-engine DAG refactor:** The monolithic image path was split into ordered, single-responsibility engines (`pipeline/dag.py`, `pipeline/engines.py`) with selective tile-scoped checkpoints (`post_dn`, `lin_core`, `post_optics`). Changing downstream settings (film stock, contrast, color grading) resumes from the deepest valid checkpoint instead of rerunning denoise, tone recovery, sharpening, or bloom/halation.
5. **Swappable headless `wgpu` backend:** A pure storage-buffer WGSL compute backend (`adapters/wgpu_backend.py`) was layered alongside the CPU DAG rather than replacing it. On Apple Silicon (Metal), tuning showed that 2-slot double-buffering with `64×1` horizontal + `16×16` vertical separable blur passes and fused RL passes outperformed heavier 2D SRAM blurs and larger slot pools.
6. **Fresh-install hardening & standalone packaging:** Real multi-machine testing surfaced environment quirks (`NODE_OPTIONS` CA flags incompatible with Electron, occupied default ports, lazy vs eager GPU warmup races). Fixes hardened startup validation, added automatic loopback port fallback, switched `wgpu` to lazy initialization, and established self-contained relocatable app bundles with bundled Python + Electron.

---

## 3. Core Architecture Decisions & Rationale

| Decision | Why |
|---|---|
| **Static 8-engine DAG** | Decouples each operation cleanly, preserves exact photochemical ordering for fidelity, prunes no-op engines, and allows CPU/GPU backends to swap per island without touching orchestration. |
| **ROI/tile-scoped checkpoints (not full-image cache)** | Keeps RAM and VRAM usage bounded on high-megapixel RAW files while making downstream slider and stock changes near-instant. |
| **Keep both `--cpu` and `--gpu` modes** | Enables parity verification, isolates GPU driver bugs, and provides a reliable fallback on unsupported hardware. |
| **`ExportWorker` stays 100% CPU reference** | Guarantees deterministic, maximum-fidelity full-resolution exports regardless of live viewport GPU mode. |
| **Pixel-blind orchestration & caches** | Prevents heavy pixel libraries, GIL contention, and GPU state from leaking into the HTTP/SSE layer. |
| **Lazy `wgpu` initialization** | Avoids startup races with cold previews on fresh installs and skips GPU setup entirely in CPU mode. |
| **Pure storage-buffer WGSL (no optional WebGPU features)** | Explicit bilinear/trilinear sampling improves portability across Apple Metal, Windows DX12/Vulkan, and Linux Vulkan without requiring `float32-filterable`. |
| **Automatic GPU circuit breaker** | Any `wgpu` initialization, shader validation, or runtime error falls back cleanly to the CPU DAG instead of crashing the editor. |
| **Internal cache key separate from display version** | `STAGE_PIPELINE_VERSION` in `contracts.py` invalidates stale caches when pixel math changes — never rename it for display-version cosmetics. |
| **Local builds over CI** | Release archives are built and verified locally on target OS machines to validate native dependencies and real GPU drivers. |

---

## 4. Machine Roles & Development Workflow

- **macOS (primary development box):** Core architecture, pipeline, shader, UI, and feature development happen here, along with macOS standalone bundle builds and tests.
- **Windows / Linux (platform verification & release boxes):** Used for native dependency validation, real GPU driver testing (DX12/Vulkan), OS-specific packaging, installer scripts, and uploading platform release assets.
- **Branching & versioning:** See [releasing.md](./releasing.md) for current branch rules, version sources of truth, and release commands.

---

## 5. Strict Guidelines & Invariants

Every change by a human or agent must follow these rules:

1. **Keep orchestration & caches pixel-blind:** `src/bromidelab/orchestrator/`, `src/bromidelab/caches/`, `src/bromidelab/contracts.py`, `src/bromidelab/hardware.py`, and `src/bromidelab/version.py` must **never** import `numpy`, `cv2`, `PIL`, `rawpy`, `pyoidn`, `scipy`, `colour`, `wgpu`, `bromidelab.pipeline`, or `bromidelab.adapters`.
2. **No legacy imports:** `src/bromidelab/` must have zero imports from `src/film_sim/` (legacy reference package only).
3. **Never mutate user media:** Treat all user photos and RAW files as strictly read-only.
4. **Never commit local scratch or build outputs:** Keep `tools/`, `.bench/`, `.soak/`, `.codegraph/`, and `dist/` untracked and unpushed.
5. **Preserve `LICENSE` verbatim:** Every distribution archive, installer, or bundle must include `LICENSE` (`MIT-CC v1.0`), `ROBOTS.md`, and `robots.txt`.
6. **Verify before claiming done:** Run integration tests and static invariant checks after code changes. For shader or GPU pipeline changes, verify numerical parity (PSNR / max-diff) against the CPU DAG.
7. **Require explicit approval before external actions:** Do not push branches, create or overwrite GitHub Releases, bump versions, or delete user caches without explicit confirmation.
8. **Respect existing style & scope:** Keep edits surgical; do not refactor unrelated code or rename internal cache/CSS identifiers unless asked.

---

## 6. Supported Formats

- **RAW input:** `.arw`, `.dng`, `.nef`, `.cr2`, `.cr3`, `.raf`, `.orf`, `.rw2`
- **Standard input:** `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.webp`, `.heic`, `.heif`
- **Export:** `jpeg`, `png`, `tiff`, `webp`

Open tasks and deferred optimizations are tracked in [todo.md](./todo.md).

---

## 7. Common Commands

```bash
# Sync dependencies
uv sync
npm --prefix electron install

# Run desktop app (GPU or CPU mode)
uv run bromidelab --gpu
uv run bromidelab --cpu

# CLI inspection
uv run bromidelab --version
uv run bromidelab stocks

# Integration & invariant test suite
uv run python -m unittest tests/test_v5_integration.py -v

# Static invariant check (pixel-blind + zero legacy imports)
uv run python -c "
import pathlib, re
blind = [
    pathlib.Path('src/bromidelab/contracts.py'),
    pathlib.Path('src/bromidelab/hardware.py'),
    pathlib.Path('src/bromidelab/version.py'),
    *pathlib.Path('src/bromidelab/orchestrator').rglob('*.py'),
    *pathlib.Path('src/bromidelab/caches').rglob('*.py'),
]
bad_blind = [str(p) for p in blind if re.search(r'^\s*(import|from)\s+(numpy|cv2|PIL|rawpy|pyoidn|scipy|colour|wgpu|bromidelab\.pipeline|bromidelab\.adapters)\b', p.read_text(), re.M)]
bad_legacy = [str(p) for p in pathlib.Path('src/bromidelab').rglob('*.py') if re.search(r'^\s*(import|from)\s+film_sim\b', p.read_text(), re.M)]
print({'bad_blind': bad_blind, 'bad_legacy': bad_legacy})
assert not bad_blind and not bad_legacy
"

# Build standalone macOS zip (on macOS)
./scripts/build_macos_zip.sh
```

---

## 8. Cross-Platform Portability Hotspots

When bringing up, testing, or packaging BromideLab on **Windows** or **Linux**, check these known platform-sensitive areas first:

- **IPC transport (`AF_UNIX`):** `src/bromidelab/contracts.py`, `src/bromidelab/ipc/transport.py`, and `src/bromidelab/orchestrator/supervisor.py` construct short `/tmp` `AF_UNIX` socket paths (for macOS's 104-byte limit). Windows requires verifying `AF_UNIX` support and temp-dir handling or adding a loopback TCP transport behind `ipc/transport.py`.
- **Native folder picker:** `src/bromidelab/orchestrator/app.py` uses `osascript` on macOS. Non-macOS platforms need an Electron IPC dialog (`dialog.showOpenDialog`) or native OS fallback.
- **Process memory reporting:** `src/bromidelab/workers/live_worker.py` and `src/bromidelab/workers/export_worker.py` branch `ru_maxrss` divisors on `sys.platform == "darwin"`; verify compatibility on Windows where POSIX `resource` is unavailable.
- **Single-GPU slot heuristic:** `src/bromidelab/orchestrator/supervisor.py` treats macOS as a single-GPU host; validate slot sizing on discrete multi-GPU or DX12/Vulkan systems.
- **Platform guards in decoder & CLI:** Check `src/bromidelab/adapters/decoder.py`, `src/bromidelab/cli.py`, and `electron/main.js` (vibrancy, Dock icon, menus, environment sanitization).
- **Standalone packaging contract:** Mirror the macOS bundle shape on other platforms — embedded Python + locked `site-packages` + `src/bromidelab` + `electron/` + native Electron binary + GPU-default launcher + app icon + OS-appropriate install/uninstall scripts + verbatim `LICENSE`, `ROBOTS.md`, and `robots.txt`.
- **GPU tuning differs per vendor:** Never assume Apple Silicon Metal timings or shader/slot tuning translate directly to DX12, NVIDIA, AMD, or Intel Vulkan drivers — benchmark and verify PSNR parity on target hardware.
