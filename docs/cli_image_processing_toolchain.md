<!--
Source: https://share.gemini.google/EQSJ1aVGTRpP
Note: On Gemini's public share endpoint, the attached Canvas file (cli_image_processing_toolchain.md) returned an empty body ([null, null, []]).
Below is the complete verbatim operations catalog & tool mapping returned in the shared Gemini response.
If you want the full Canvas table with exact CLI flags/licenses, paste/export it from your signed-in Gemini Canvas tab into this file.
-->

# CLI Image Processing Toolchain & Modular Operations Catalog

I've saved the full open-source CLI tool breakdown (with exact flags, precision/linear support, licenses, and example commands) in **cli_image_processing_toolchain.md**, open in Canvas.

Below is the complete catalog of modular **"operations"** your headless pipeline can expose—structured like a Lightroom Develop module combined with a physical photochemical film engine, ordered by where each operation belongs in the signal chain.

### 1. RAW Ingestion, Linearization & Optical Correction (Pre-Lightroom)
- **RAW Demosaicing & Black/White Level Subtraction:** Converts Bayer sensor mosaics (Sony ARW, iPhone Bayer DNG) into linear RGB using AHD, AMaZE, or DCB interpolation (`dcraw_emu`, `darktable-cli`, `ART-cli`).
- **ProRAW Gain-Map & Tone-Curve Bypass:** Strips Apple's baked `ProfileGainTableMap` / `ProfileToneCurve` HDR local tone mapping so highlight ratios stay physically linear (`dcraw_emu`, `exiftool` inspection).
- **Camera-to-Working-Space Color Transform:** Maps camera-native RGB through `ColorMatrix` / `ForwardMatrix` into CIE XYZ (D65) and a wide linear working space like ACEScg or Linear Rec.2020 (`oiiotool`, `ocioconvert`).
- **Highlight Reconstruction:** Recovers clipped highlights when one or two sensor channels clip before the third by reconstructing chroma from unclipped channels (`darktable-cli`, `ART-cli`, `dcraw_emu -H`).
- **Lens Geometry, Vignette & Chromatic Aberration Correction:** Corrects barrel/pincushion distortion, lateral/longitudinal CA, and optical falloff using Lensfun camera/lens profiles (`darktable-cli`, `ART-cli`, `rawtherapee-cli`).
- **Pre-Emulsion Sensor Denoising:** Removes digital chroma blotches and high-ISO read noise *before* film grain is synthesized—via neural linear HDR denoising (`oidnDenoise`), Non-Local Means (`gmic -nlmeans`), or wavelet shrinkage (`gmic -denoise_haar`).

### 2. Tone, Exposure & Sensitometry Operations (Lightroom Basic + Curve + H&D)
- **Scene-Linear Exposure Shift (EV Stop Control):** Pure multiplicative gain ($E \times 2^{\Delta\text{EV}}$) before the film curve—critical because overexposing a film simulation by $+2\text{ EV}$ physically pushes highlights into pastel compression (`oiiotool --mulc`, `darktable-cli`).
- **Shadow Lifting & Black-Point Floor (`D-min` / Toe Control):** Raises deep shadows into an analog film floor (e.g., Pro 400H's lifted blacks) or crushes them into steep slide-film density (`darktable-cli` tone equalizer, `oiiotool`, `gmic`).
- **Highlight Roll-Off & Shoulder Compression:** Smoothly compresses bright scene-linear values above middle gray using filmic/sigmoid or datasheet H&D shoulders instead of hard digital clipping (`darktable-cli`, `spektrafilm-cli`, `oiiotool`).
- **Parametric Tone Curve / H&D Characteristic Curve Manipulation:** Applies either linked RGB contrast curves or per-channel CMY sensitometric curves (toe, straight-line gamma $\gamma$, shoulder) in log-exposure space (`gmic`, `ffmpeg` `curves`, `spectral_film_lut`).
- **Local Tone Mapping & Dynamic Range Compression (Zone-Based):** Independent luminance adjustment across shadow/midtone/highlight exposure zones without haloing—equivalent to Lightroom's Shadows/Highlights/Whites/Blacks sliders (`darktable-cli` tone equalizer, `gmic`).
- **Dehaze / Atmospheric Contrast:** Estimates atmospheric airlight/transmission map to cut haze or add nostalgic low-contrast veil (`darktable-cli`, `gmic`).

### 3. Color Science, Photochemical & Grading Operations (Lightroom Color + Film Emulsion)
- **White Balance & Chromatic Adaptation (CAT16 / Bradford):** Shifts color temperature and green-magenta tint relative to the stock's native balance (e.g., leaving 3200K tungsten stocks cool under 5500K daylight) (`darktable-cli`, `oiiotool`, `ART-cli`).
- **Spectral Sensitivity & 3/4-Layer Emulsion Integration:** Upsamples linear RGB to reflectance spectra and integrates against datasheet sensitivity curves—including Fujifilm's 4th cyan-sensitive layer (`spektrafilm-cli`, `spectral_film_lut`).
- **DIR Coupler / Interlayer Crosstalk Matrix ($3\times 3$):** Applies chemical dye inhibition in density space to purify saturated primaries or create false-color swaps like LomoChrome Purple (`oiiotool --ccmatrix`, `spektrafilm-cli`).
- **Print Stock & Scanner Inversion (2383 / Frontier / Noritsu):** Converts negative CMY dye densities through Beer-Lambert transmittance onto photochemical print paper or lab scanner profiles (`spektrafilm-cli`, `oiiotool --ociofiletransform`).
- **HSL / Color Equalizer (Per-Hue Shift, Saturation & Luminance):** Rotates specific hue bands (e.g., pulling greens toward mint for Pro 400H, blues toward indigo for Velvia 50, or reds toward orange for Gold 200) and adjusts per-hue chroma/brightness (`darktable-cli`, `ART-cli`, `gmic`).
- **3-Way Split Toning / Color Balance (Shadows / Midtones / Highlights):** Injects subtle opposing color casts across tonal zones (e.g., cool blue-green shadows + warm amber highlights) (`darktable-cli`, `ffmpeg` `colorbalance`, `oiiotool`).
- **3D LUT & HaldCLUT Application / Baking:** Applies 65³ `.cube` / `.clf` / HaldCLUT transforms in log or linear space, or bakes an entire color chain into a single fast LUT (`oiiotool`, `ociobakelut`, `gmic -map_clut`, `ffmpeg` `lut3d`).
- **Panchromatic B&W Channel Mixing + Virtual Color Filters:** Weights RGB using film-specific spectral curves (elevated blue sensitivity for Tri-X / HP5+) and applies virtual Yellow/Orange/Red Wratten filters before monochrome conversion (`oiiotool --ccmatrix`, `darktable-cli`).

### 4. Optical, Texture & Physical Analog Artifact Operations
- **Physical Halation (Thresholded Multi-Scale Red-Orange Scatter):** Extracts scene-linear highlight excess above threshold, convolves with a tight core + wide skirt PSF, weights by emulsion layer depth (red first, green second), and adds back *before* the tone curve (`oiiotool`, `gmic`, custom shader).
- **Optical Bloom / Veiling Glare:** Applies a neutral, wide-radius Gaussian/exponential scatter to linear light to soften highlights and subtly veil dark shadows (`oiiotool`, `gmic -fx_glow`, `darktable-cli`).
- **Optical MTF Softening & Micro-Contrast / Clarity:** Matches digital sensor sharpness to film resolving power (pre-softening Apple Deep Fusion oversharpening) or boosts mid-frequency local contrast (`gmic -split_details`, `darktable-cli` `diffuse or sharpen`, `vips`).
- **Deconvolution & Output Sharpening:** Inverse-diffusion lens deblurring or classic unsharp masking (`gmic -sharpen`, `oiiotool --unsharp`, `vips`).
- **Physically-Based Film Grain Synthesis:** Luminance-weighted, format-scaled (35mm vs. 120) dye-cloud or cubic silver grain—heaviest in shadows/lower midtones, independent per color channel (`gmic`, Poisson-Boolean Python/C/GPU implementation).
- **Optical Vignetting, Gate/Border Rebate & Dust/Scratches:** Adds realistic lens falloff, sprocket/film-frame borders, or subtle analog imperfections (`magick`, `ffmpeg` `vignette`, `oiiotool`).

### 5. Color Analysis, Telemetry & Automation Operations (Closed-Loop QA)
- **Channel Statistics & Clipping Detection:** Computes exact min, max, mean, standard deviation, and out-of-range pixel counts per channel (`oiiotool --stats --rangecheck`).
- **CIELab / RGB Histogram & Tonal Zone Profiling:** Measures mean lightness $L^*$, contrast spread, shadow/highlight percentiles, and color casts (`a*`, `b*`) to auto-calibrate exposure or verify stock accuracy (`magick`, Python/OpenCV).
- **Dominant Palette & Skin-Tone Chroma Extraction:** Runs k-means clustering or skin-hue masking to check whether skin tones drifted too pink (Ektar/Velvia) or stayed natural (Portra) (`magick -kmeans`, `gmic`).
- **Perceptual Diff & ColorChecker Validation ($\Delta E_{00}$):** Compares two pipeline outputs (e.g., Sony ARW vs. iPhone ProRAW of the same scene) to verify cross-camera parity (`oiiotool --absdiff`, `colour-science`).
- **Metadata Extraction & Round-Trip Preservation:** Reads camera/lens/ISO/ProRAW tags to auto-select pipeline defaults and copies EXIF/GPS/ICC profiles back onto final exports (`exiftool`, `tificc`).

If you'd like, we can take this one step further and design a clean JSON/YAML **operation graph schema** (like a headless node graph) so your coding agent can chain any subset of these operations together cleanly.