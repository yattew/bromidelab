# BromideLab Third-Party References & Attributions

This document lists the open-source libraries, native engines, desktop/build tooling, published algorithms, color science standards, and file format specifications used by BromideLab.

---

## 1. License & Attribution Principle

- **Project license:** BromideLab itself is distributed under the **MIT + Common Creator License (`MIT-CC v1.0`)** — see [LICENSE](LICENSE), [ROBOTS.md](ROBOTS.md), and [robots.txt](robots.txt).
- **Third-party licenses:** Every dependency listed below remains under its own upstream license held by its respective authors and copyright holders. `MIT-CC v1.0` does **not** relicense third-party libraries or native runtimes.
- **No GPL-3.0 code copied:** BromideLab does not copy GPL-3.0 source code. Algorithms whose popular open-source implementations are GPL-licensed (such as Ratio Corrected Demosaicing / RCD) are implemented **clean-room** from the published mathematical descriptions.

---

## 2. Python Runtime & Core Dependencies

Python requirement: `>=3.12,<3.14` (build backend: `hatchling`). Constraints below match [pyproject.toml](pyproject.toml).

| Package | Version Constraint | Role in BromideLab | Upstream Project / License |
| --- | --- | --- | --- |
| `colour-science` | `>=0.4.6` | Colorimetry reference (`BT.2020`, `XYZ` D65 matrices aligned with `colour-science`) | [colour-science/colour](https://github.com/colour-science/colour) — BSD-3-Clause |
| `fastapi` | `>=0.168.1` | Local HTTP API & SSE orchestrator (`src/bromidelab/orchestrator/`) | [fastapi/fastapi](https://github.com/fastapi/fastapi) — MIT |
| `numpy` | `>=2.1.0` | Linear-light array math, LUTs, and IPC/image buffers | [numpy/numpy](https://github.com/numpy/numpy) — BSD-3-Clause |
| `opencv-python-headless` | `>=5.1.0.95` | Fast matrix transforms, filtering, and `cv2.imencode` JPEG encoding | [opencv/opencv-python](https://github.com/opencv/opencv-python) — MIT wrapper (OpenCV: Apache-2.0) |
| `pillow` | `>=11.0.0` | Raster I/O, ICC profile transforms (`ImageCms`), `Color3DLUT`, EXIF handling | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) — MIT-CMU |
| `pillow-heif` | `>=1.9.0` | HEIC/HEIF opener registration with Pillow (`register_heif_opener`) | [bigcat88/pillow_heif](https://github.com/bigcat88/pillow_heif) — BSD-3-Clause (`libheif` LGPL-3.0) |
| `pydantic` | `>=2.10.0` | Shared schemas, `EditParams`, `ComputeProfile`, and IPC contracts | [pydantic/pydantic](https://github.com/pydantic/pydantic) — MIT |
| `pyoidn` | `>=2.5.1.0` | Python bindings to Intel Open Image Denoise (OIDN) RT HDR HIGH denoiser | [Intel Open Image Denoise](https://www.openimagedenoise.org/) (OIDN: Apache-2.0) |
| `rawpy` | `>=0.25.0` | Python bindings to LibRaw for camera RAW decoding and demosaicing | [letmaik/rawpy](https://github.com/letmaik/rawpy) — MIT (LibRaw: LGPL-2.1 / CDDL-1.0) |
| `scipy` | `>=1.14.0` | `PchipInterpolator` tone curves, `gaussian_filter`, `minimum_filter` | [scipy/scipy](https://github.com/scipy/scipy) — BSD-3-Clause |
| `typer` | `>=0.15.0` | CLI entrypoints (`bromidelab app`, `ui`, `render`, `stocks`) | [fastapi/typer](https://github.com/fastapi/typer) — MIT |
| `uvicorn` | `>=0.58.0` | Local ASGI server hosting the FastAPI orchestrator | [encode/uvicorn](https://github.com/encode/uvicorn) — BSD-3-Clause |
| `wgpu` | `>=0.33` | Python WebGPU (`wgpu-native`) bindings for headless WGSL compute rendering | [pygfx/wgpu-py](https://github.com/pygfx/wgpu-py) — BSD-2-Clause |

---

## 3. Desktop Shell & Build Tooling

Constraints below match [electron/package.json](electron/package.json) and repository packaging scripts.

| Tool / Package | Version Constraint | Role in BromideLab | Upstream Project / License |
| --- | --- | --- | --- |
| `electron` | `^45.8.2` | Desktop window shell, splash screen, native runtime host (`electron/main.js`) | [electron/electron](https://github.com/electron/electron) — MIT |
| `rcedit` | `^5.0.2` | Windows executable icon and metadata branding (`electron/scripts/brand-windows.js`) | [electron/rcedit](https://github.com/electron/rcedit) — MIT |
| `uv` | System tool | Python `>=3.12,<3.14` management and dependency syncing for source builds | [astral-sh/uv](https://github.com/astral-sh/uv) — MIT / Apache-2.0 |
| Node.js / `npm` | `>=20` (source dev) | Runs Electron shell install and branding scripts | [nodejs/node](https://nodejs.org/) — MIT |
| Standalone CPython bundling | From `.venv` `sys.base_prefix` | Packages relocatable Python interpreter and `site-packages` into offline zip bundles | [Python Software Foundation](https://www.python.org/) — PSF License |
| macOS packaging scripts | Repo scripts | `scripts/build_macos_zip.sh`, `scripts/install.sh`, `scripts/uninstall.sh`, `electron/scripts/brand-macos.js` | BromideLab (`MIT-CC v1.0`) |
| Windows packaging scripts | Repo scripts | `scripts/build_windows_zip.ps1`, `scripts/install.ps1`, `scripts/uninstall.ps1`, `electron/scripts/brand-windows.js` | BromideLab (`MIT-CC v1.0`) |

---

## 4. Native Compute & Image Processing Engines

| Engine | Accessed Via | Role & Source Module |
| --- | --- | --- |
| **LibRaw** | `rawpy` | Camera RAW decoding to linear Rec.2020 with `DHT` → `DCB` → `AHD` (quality) and `AHD` → `PPG` → `LINEAR` (fast) fallbacks and FBDD noise reduction (`src/bromidelab/adapters/decoder.py`). |
| **Intel Open Image Denoise (OIDN)** | `pyoidn` | RT HDR HIGH subgrid denoising on Metal/CPU for `WaveletNREngine`, with automatic fallback to `WaveletChromaDenoiser` when unavailable (`src/bromidelab/adapters/denoiser.py`). |
| **`wgpu-native` (WebGPU)** | `wgpu` | Headless pure storage-buffer WGSL compute backend (Metal on macOS, DX12/Vulkan elsewhere) with 2-slot double-buffering and automatic CPU fallback (`src/bromidelab/adapters/wgpu_backend.py`, `src/bromidelab/adapters/shaders/tile_film_island.wgsl`). |
| **OpenCV** (`opencv-python-headless`) | `cv2` | Thread-capped image transforms, filtering, and parallel `cv2.imencode` JPEG encoding (uses bundled wheel codecs such as `libjpeg-turbo` where shipped). |
| **`libheif`** | `pillow-heif` | HEIC/HEIF container decoding integrated into Pillow via `register_heif_opener()` (`src/bromidelab/adapters/decoder.py`). |
| **Pillow** | `PIL` | Standard raster decoding/encoding, `ImageOps.exif_transpose`, `ImageCms` (LittleCMS) ICC conversion, `ImageFilter.Color3DLUT`, and EXIF handling (`src/bromidelab/adapters/decoder.py`, `src/bromidelab/adapters/codec.py`, `src/bromidelab/pipeline/fast_lut.py`). |
| **Colour Science** | `colour-science` | Reference colorimetry checks for exact `BT.2020` / `XYZ` (D65) conversion matrices. |

---

## 5. Published Algorithms & Color Science References

- **Ratio Corrected Demosaicing (RCD)** — Luis Sanz Rodríguez.
  - **Clean-room status:** Planned/upcoming **clean-room WGSL implementation** derived solely from the published mathematical algorithm. No GPL-3.0 reference source code is copied or linked.
- **Richardson-Lucy Deconvolution** — W. H. Richardson (1972) and L. B. Lucy (1974).
  - Used for noise-masked, damped capture sharpening (4 iterations + `SHARP_HALO` trim) in `src/bromidelab/pipeline/kernels.py` and `SharpenEngine` (`src/bromidelab/pipeline/engines.py`).
- **Dark Channel Prior Dehaze** — K. He, J. Sun, and X. Tang (2009), *"Single Image Haze Removal Using Dark Channel Prior"*.
  - Used to compute the coarse, unrotated full-frame atmospheric veil and transmission guide in `src/bromidelab/pipeline/kernels.py` and `DehazeEngine`.
- **Opponent-Chroma Garrote Wavelet Denoising** — Non-negative garrote shrinkage (L. Breiman, 1995; H.-Y. Gao, 1998).
  - Applied across 4 wavelet scales on opponent chroma planes for shadow-aware chroma cloud removal (`src/bromidelab/adapters/denoiser.py`), paired with Haar `HH1` wavelet MAD noise estimation on Anscombe-transformed luminance (`src/bromidelab/pipeline/kernels.py`).
- **OKLab / OKLCH Perceptual Color Space** — Björn Ottosson (2020), *"A perceptual color space for image processing"*.
  - Exact Linear sRGB → LMS → OKLab matrices in `src/bromidelab/pipeline/kernels.py` power the 8-band HSL mixer and perceptual color grading.
- **Standard Linear Color Primaries & Matrices (D65)**
  - **ITU-R BT.709 / sRGB** (IEC 61966-2-1) — display output space and linear sRGB working transforms.
  - **Display P3** — handled via ICC profile conversion to sRGB (`ImageCms` in `src/bromidelab/adapters/decoder.py`).
  - **ITU-R BT.2020 (Rec.2020)** — scene-linear internal working space across decode, denoise, tone recovery, dehaze, sharpening, and optics stages.
- **Photochemical Film Simulation**
  - Emulsion models use monotonic piecewise cubic Hermite H&D tone curves (`scipy.interpolate.PchipInterpolator`), spectral dye/coupler mixing matrices, linear-space optical bloom, and two-scale halation scatter.
  - Technical sensitometry details and data-grounding notes live in [docs/film_stock_simulation_spec.md](docs/film_stock_simulation_spec.md).
  - Film brand and emulsion names are used strictly for descriptive identification — see the **Trademarks & Disclaimer** section in [README.md](README.md).

---

## 6. File Format & Metadata Standards

- **EXIF Orientation (`0x0112`)** — All decoded RAW and raster inputs are normalized to top-left `Orientation = 1` (LibRaw automatic orientation / Pillow `exif_transpose`). On export, tag `0x0112` is reset to `1` (`src/bromidelab/adapters/codec.py`), with pure-Python JPEG APP1 splicing to avoid duplicate markers.
- **ICC Color Profiles** — Non-sRGB embedded ICC profiles (such as Display P3) are converted to sRGB during decoding via Pillow `ImageCms` (`src/bromidelab/adapters/decoder.py`).
- **Standard Raster Formats** — Input: `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.webp` (plus `.heic`/`.heif` decoding registered via `pillow-heif`). Export: `jpeg`, `png`, `tiff`, `webp`.
- **Camera RAW Formats** — Input: `.arw`, `.dng`, `.nef`, `.cr2`, `.cr3`, `.raf`, `.orf`, `.rw2` (decoded read-only via LibRaw / `rawpy`).
