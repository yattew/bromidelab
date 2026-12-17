# Physically-Grounded Film Stock Technical Analysis & Emulation Specification
**Target Pipeline:** Sony ARW (14-bit Bayer) & Apple iPhone DNG (Bayer / ProRAW LinearRaw) → Photochemical Film Simulation Engine  
**Document Purpose:** Engineering & Color Science Reference for Implementation Agents  
**Data Grounding Note:** Every figure marked **`[Datasheet]`** or **`[Measured]`** is sourced directly from manufacturer technical publications or published densitometric/CIELab evaluations. Parameter blocks marked **`[Implementation Target]`** provide calibrated starting values for shader/engine tuning derived from those physical measurements.

---

## 1. End-to-End Ingestion & Physical Emulation Pipeline

Replicating analog film convincingly requires modeling **photochemical physics in linear scene-referred light**, not applying post-hoc sRGB LUTs or flat noise overlays. Applying grain, halation, or dye curves to tone-mapped display-referred pixels breaks highlight roll-off, produces artificial halos, and yields synthetic color shifts.

### Stage 0: Camera RAW Ingestion & Linearization (Sony ARW vs. iPhone DNG)

| Pipeline Aspect | Sony `.ARW` (14-bit Bayer) | iPhone Bayer `.DNG` (Halide / ProCamera) | Apple ProRAW `.DNG` (12-bit LinearRaw) |
| :--- | :--- | :--- | :--- |
| **Sensor Data Format** | Uncompressed / lossless-compressed / lossy 14-bit RGGB Bayer mosaic | 12-bit Bayer mosaic (minimal computational processing) | Demosaiced 12-bit `PhotometricInterpretation = LinearRaw` (Deep Fusion / Smart HDR multi-frame merge) |
| **Demosaicing** | LibRaw (`rawpy`) AHD / AMaZE / DCB into 16-bit or 32-bit float linear RGB | LibRaw (`rawpy`) AHD / AMaZE into 32-bit float linear RGB | Already demosaiced; read directly via LibRaw / Adobe DNG SDK |
| **Tone Curve & Local Gain Map** | None baked in RAW; ignore embedded JPEG preview & Sony DRO/Creative Style tags | None baked in RAW | **Critical:** Contains DNG 1.6/1.7 `ProfileGainTableMap` / `ProfileGainTableMap2` (local HDR gain map) and `ProfileToneCurve` |
| **Linearization Rule** | Subtract `BlackLevel`, scale by `WhiteLevel`, apply `AsShotNeutral` + `ColorMatrix1/2` (`ForwardMatrix1/2`) → CIE XYZ (D65) → working space (ACES2065-1 AP0 or Linear Rec.2020) | Same standard DNG colorimetric matrix pipeline | **Disable/bypass `ProfileGainTableMap` and `ProfileToneCurve`** during ingestion so scene-linear highlight ratios remain physically intact (enabling `ProfileGainTableMap` causes large colorimetric divergence, e.g., $\Delta E_{00} \approx 19$ vs. linear reference) |
| **Pre-Emulsion Conditioning** | Mild optical MTF roll-off only if lens is clinically sharp | Mild chroma denoising in deep shadows (small sensor read noise) | Apply subtle anti-oversharpening / micro-contrast softening (0.4–0.8 px Gaussian or MTF roll-off) to neutralize Apple Deep Fusion edge enhancement before grain synthesis |

### Stage 1: Optical Pre-Emulsion Phenomena (Lens & Bloom)

- **Optical Bloom (Veiling Glare):** Physically distinct from halation. Caused by internal lens surface reflections (4–10% per uncoated air-glass surface vs. ~0.2% multi-coated) and atmospheric/filter diffusion.
  - **Math:** Neutral (achromatic) wide-radius convolution in linear scene-referred RGB before the H&D curve:
    $$E_{\text{bloom}}(x) = (1 - \alpha_{\text{bloom}}) E(x) + \alpha_{\text{bloom}} \cdot (G_{\sigma_{\text{bloom}}} * E)(x)$$
    where $\sigma_{\text{bloom}} \approx 1.5\%\text{–}3.5\%$ of frame width and $\alpha_{\text{bloom}} \approx 0.03\text{–}0.15$ (veils shadows slightly and widens bright highlights).
- **MTF / Acutance Matching:** Convolve linear image with a stock-specific Modulation Transfer Function (MTF) low-pass kernel before grain synthesis so digital pixel-level sharpness does not clash with emulsion resolving power (typically 50–160 lines/mm across a 24×36 mm frame).

### Stage 2: Physical Halation Model (Linear Scene-Referred Space)

- **Physical Mechanism:** Incident light passes sequentially through the emulsion stack: **Blue-sensitive (top) → Yellow filter → Green-sensitive (middle) → Red-sensitive (bottom) → Film Base**. Intense highlights penetrate the emulsion, reflect off the base-emulsion interface (or camera pressure plate when the carbon **rem-jet** backing is stripped), and scatter back into the emulsion from behind.
  - Because the **red-sensitive layer sits deepest**, reflected light exposes it first, producing a deep red halo. At extreme highlight intensities, reflected light also reaches the green-sensitive layer, pushing the inner core toward **orange-yellow**.
  - **Anti-halation mechanisms:** Carbon rem-jet backing (cinema stocks; note Eastman Kodak began transitioning VISION3 stocks from rem-jet to a dark brown glossy Anti-Halation Undercoat [AHU] in 2025–2026), dyed gelatin anti-halation undercoat (C-41/E-6 still stocks), or neutral gray dyed base (B&W stocks).
- **Mathematical Model (Executed in Linear Scene-Referred RGB *before* H&D Curve):**
  1. **Highlight Excess Extraction:** $E_{\text{excess}} = \max(0, E_{\text{lin}} - \tau_{\text{hal}})$, where $\tau_{\text{hal}} \approx 1.0\text{–}1.5$ scene-linear (roughly 2.5–3 stops above 18% middle gray at $0.18$).
  2. **Two-Scale Scatter PSF:** Real base scatter has a tight specular skirt plus a broader diffuse halo. Convolve $E_{\text{excess}}$ with a weighted sum of an exponential/Lorentzian core and a wider Gaussian skirt (typical radius $0.6\%\text{–}1.5\%$ of frame width; larger for no-remjet stocks like CineStill 800T).
  3. **Spectral Layer Re-Exposure:** Multiply scattered energy by the layer-order re-exposure vector $\mathbf{w}_{\text{hal}} \approx [1.00,\; 0.25\text{–}0.30,\; 0.04\text{–}0.08]$ (R, G, B) and add back to linear exposure:
     $$E_{\text{exposed}} = E_{\text{lin}} + k_{\text{hal}} \cdot \mathbf{w}_{\text{hal}} \odot (\text{PSF}_{\text{hal}} * E_{\text{excess}})$$
  4. **Why Pre-Curve Matters:** Adding halation *before* the H&D shoulder allows the core of the halo to compress naturally and transition from white → orange → crimson as intensity falls off.

### Stage 3: Photochemical Emulsion, Spectral Sensitivity & Print/Scan Inversion

1. **Spectral Upsampling & Layer Integration:**
   - Convert scene-linear working RGB → CIE XYZ → smooth physical reflectance spectrum $R(\lambda)$ (e.g., Jakob & Hanika 2019 polynomial spectral upsampling, as used in the MIT-licensed `spectral_film_lut` project).
   - Integrate $R(\lambda) \cdot I(\lambda)$ against each film stock's measured spectral sensitivity curves $S_c(\lambda)$ (3 layers for standard C-41/E-6, **4 layers** for Fujifilm 4th-cyan-layer stocks, or 1 panchromatic curve for B&W) to yield per-layer log exposure $\log_{10} H_c$.
2. **Sensitometry (H&D Characteristic Curves):**
   - Map $\log_{10} H_c \to D_c$ (analytical CMY dye densities for color stocks; optical silver density for B&W) using datasheet H&D curves (defined by $D_{\min}$, toe curvature, straight-line gamma $\gamma$, shoulder roll-off, and $D_{\max}$).
   - **Negative films** typically have shallow gammas ($\gamma \approx 0.55\text{–}0.73$), short toes (poor underexposure tolerance), and very long straight/gentle shoulders (+3 to +6 stops overexposure latitude).
   - **Reversal (E-6 slide) films** have steep gammas ($\gamma \approx 1.2\text{–}3.0$), high $D_{\max}$ ($3.25\text{–}3.80$), and narrow latitude ($\pm 0.5$ stop).
3. **DIR Couplers (Interlayer Interimage Effects):**
   - Apply a $3\times 3$ chemical inhibition matrix $\mathbf{M}_{\text{DIR}}$ in density space (diagonal $> 1.0$, small negative off-diagonals) to model Development Inhibitor Releasing couplers, which purify saturated colors and boost edge acutance.
4. **Beer-Lambert Dye Transmittance & Output Path:**
   - Compute spectral transmittance through developed CMY dyes (plus orange integral mask for C-41):
     $$T(\lambda) = 10^{-\left(D_C d_C(\lambda) + D_M d_M(\lambda) + D_Y d_Y(\lambda) + d_{\text{mask}}(\lambda)\right)}$$
   - **For E-6 Slide Films:** View $T(\lambda)$ directly under a D50/D65 light table illuminant → CIE XYZ → display space.
   - **For Color Negative Films:** Pass $T(\lambda)$ through either:
     - **Photochemical Print Stock** (e.g., Kodak Vision 2383 cinema print, Kodak Endura Premier, or Fujifilm Crystal Archive DPII), **OR**
     - **Lab Scanner Inversion Profile** (critical for still-film realism):
       - *Fuji Frontier SP-3000 profile:* Slightly higher contrast, punchier saturation, warmer/golden skin tones, subtle cyan-green lift in deep shadows.
       - *Noritsu HS-1800 profile:* Softer contrast, lighter/airier midtones, cooler neutral balance, peach/pink skin tones.

### Stage 4: Physically-Based Film Grain Synthesis

- **Physical Structure:** Silver halide crystals ($0.2\text{–}2.0\;\mu\text{m}$) develop into overlapping **dye clouds** ($1\text{–}10\;\mu\text{m}$ in color negative; metallic silver clumps in B&W). Fast, large crystals expose first in low light; therefore, **graininess is physically strongest in shadows and lower midtones**, and smoother in dense highlights (for negatives) or clean whites (for slides).
- **Recommended Algorithm — Inhomogeneous Poisson-Boolean Model (Newson, Delon & Galerne, IPOL 2017):**
  - Models the emulsion as a continuous binary field of randomly placed disks (or triangular tabular T-grains) whose local density $\lambda(y)$ is set by local pixel intensity $u(y) \in [0, 1)$:
    $$P(1_Z(y) = 1) = 1 - \exp\left(-\lambda(y)\,\mathbb{E}[\pi r^2]\right)$$
    $$\lambda(y) = -\frac{\ln(1 - u(y))}{\mathbb{E}[\pi r^2]}$$
  - For each pixel $(i,j)$, draw grain count $Q \sim \text{Poisson}(\lambda(i,j))$, sample centers uniformly inside the pixel, draw grain radii from $(\mu_r, \sigma_r^2)$, and average $N$ Monte Carlo Gaussian-jittered samples to simulate enlarger optical filtering.
  - **Color Grain:** Run independent stochastic grain realizations per C/M/Y dye layer (with slightly larger radius in the yellow/blue-sensitive layer and cross-channel correlation ~0.2–0.4) to capture authentic chromatic dye-cloud clumping rather than monochrome noise.
- **Granularity Scale Conversion Warning:**
  - **Kodak Print Grain Index (PGI):** Perceptual scale for a print viewed at 14 inches; **PGI 25 = approximate visibility threshold**; **4 PGI units = 1 Just-Noticeable Difference (JND)** for 90% of observers. Scales strongly with format enlargement (e.g., 35mm → 4×6 is 4.4×; 8×10 is 8.8×; 16×20 is 17.8×).
  - **Diffuse RMS Granularity:** Standard deviation of density fluctuations measured with a $48\;\mu\text{m}$ aperture at net diffuse density $1.00$ above $D_{\min}$, multiplied by $1000$. **Do not compare Kodak PGI directly to RMS, nor Fujifilm negative RMS directly to Fujifilm slide RMS.**

---

## 2. Master Film Stock Comparison Matrix

| Film Stock | Process | Native ISO / WB | Published Grain `[Datasheet]` | Resolving Power (1.6:1 / 1000:1) | Gamma / Contrast | Usable Latitude | Halation Profile | Signature Color / Tonal Bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Kodak Gold 200** | C-41 | 200 / Daylight | PGI 44 (35mm 4×6) | MTF published | Medium; shoulder at +3.5–4 EV | −2 to +3 stops | Low–Moderate (warm) | Golden-amber mids/highs, orange-shifted reds, yellow-greens, quiet blues |
| **Kodak Portra 400** | C-41 | 400 / Daylight | PGI 37 (35mm 4×6) | MTF published | Low–Med ($\gamma \approx 0.55\text{–}0.64$) | −1 to +3/+4 stops | Low | Warm natural skin (slight magenta/peach), restrained saturation, blue-green shadows |
| **Kodak Ektar 100** | C-41 | 100 / Daylight | PGI <25 (4×6), 38 (8×10) | MTF published | Med–Strong ($\gamma \approx 0.57 \to 0.49$) | Narrower; avoid underexposure | Low | Ultra-vivid blues/greens/reds, cyan skies, reddened skin tones |
| **CineStill 800T** | C-41 (ECN-2 base) | 800 / 3200K Tungsten | Fine–Med (5219 base pushed by C-41) | MTF published (5219) | Low–Med (boosted by C-41) | Wide (shadow-forgiving) | **Extreme** (no rem-jet) | Cool teal-cyan shadows in daylight/mixed light, warm amber practicals, crimson halos |
| **Kodak Vision3 500T (5219)** | ECN-2 | 500 / 3200K Tungsten | Granularity curves ("reduced shadow grain") | MTF published | Low (cinema flat log-like) | ~12–14 stops | Very Low (rem-jet / AHU) | Neutral accurate under 3200K; cool teal-orange split uncorrected in daylight |
| **Fujifilm Superia X-TRA 400** | C-41 | 400 / Daylight | RMS 4 (Fuji neg scale) | 50 / 125 lines/mm | Medium ($\gamma \approx 0.65\text{–}0.73$) | Good overexposure; green under | Low | 4th cyan layer (515 nm), cool-green shadow cast, punchy greens/magentas |
| **Fujifilm Pro 400H** | C-41 | 400 / Daylight | RMS 4 (Fuji neg scale) | 50 / 125 lines/mm | Soft / Low (lifted blacks) | Strong overexposure (+2–3 EV) | Very Low | 4th cyan layer, mint-cyan foliage, cool pink/porcelain skin, airy pastel highs |
| **Fujifilm Velvia 50** | E-6 | 50 / Daylight | RMS 9 (Fuji slide scale) | 80 / 160 lines/mm | **Extreme** ($\gamma \approx 1.2 \to 3.0$) | Very Narrow (~5 stops) | Very Low | Electric greens, indigo blues, magenta-violet shadows, crushed blacks, pink skin |
| **Kodak Ektachrome E100** | E-6 | 100 / Daylight | RMS 8 (Kodak slide scale) | MTF published | Moderate slide ($\gamma \approx 0.5 \to 2.0$) | Narrow ($\pm 0.5$ stop; ~5.7 stops DR) | Very Low | Crisp neutral-cool whites, deep clean blues, vivid pinks/reds, neutral blacks |
| **Lomography CN 400 / 800** | C-41 | 400 & 800 / Daylight | Moderate (800 $\approx$ Portra 800) | Not published | Medium | Very wide (loves +1 EV) | Low–Moderate | Vivid reds/pinks/magentas, warm-vintage or subtle yellow-green casts |
| **LomoChrome Purple / Metropolis** | C-41 | 100–400 (Variable) | Coarse / Gritty (scales w/ ISO) | Not published | High (especially Metropolis) | Variable (ISO shifts look) | Moderate | **Purple:** Green→Violet, Yellow→Pink. **Metropolis:** Bleach-bypass desaturated yellow-green |
| **Kodak Tri-X 400 (400TX)** | B&W | 400 / Panchromatic | RMS 17 (HC-110 B) | MTF published | Bold (Target CI 0.56) | Wide; pushes to 1600–3200 | Low (dyed base) | High blue sensitivity (light skies), 500 nm green dip, crisp highlight separation, classic cubic grit |
| **Ilford HP5 Plus 400** | B&W | 400 / Panchromatic | Cubic classic (similar to Tri-X) | Not published | Medium ($\gamma \approx 0.64$ Ilfotec HC) | Very wide (~12 stops; EI 400–3200) | Low | Stronger blue weight ($Z=0.49$ vs Tri-X $0.39$), rich midtone gradation, open shadows |

---

## 3. Film-by-Film Deep Technical Profiles

### 3.1 Kodak Gold 200
- **Datasheet & Production Specs `[Datasheet: Kodak E-7022]`:**
  - **Type / Process:** Daylight-balanced consumer color negative, C-41 (Flexicolor).
  - **ISO / WB:** ISO 200 (Daylight/Flash); ISO 64 (3400K photolamp + 80B); ISO 50 (3200K tungsten + 80A).
  - **Grain:** Print Grain Index **44** (35mm negative printed to 4×6 in at 4.4× magnification) — noticeably grainier than Portra 400 (PGI 37), roughly 1.75 JNDs coarser.
  - **Sharpness:** High sharpness; MTF curves published (no lines/mm figure).
  - **Reciprocity:** No exposure or filter correction from $1/10{,}000\text{ s}$ to $1\text{ s}$.
  - **Densitometry Reference (Status M Red Filter):** Kodak Gray Card density $0.85\text{–}1.05$; light skin forehead $1.15\text{–}1.45$; dark skin forehead $0.90\text{–}1.30$.
  - **Optimized Print Papers:** Kodak Edge, Royal Digital, Endura Premier.
- **Spectral Sensitivity & Color Science:**
  - Classic consumer 3-layer emulsion with strong warm-spectrum bias.
  - **Hue Shifts `[Measured CIELab / Darktable calibration]`:** Greens rotate toward warm yellow (`-0.07 rad`), reds rotate toward orange (`+0.04 rad`), blues lean subtly toward cyan (`-0.03 rad`).
  - **Tonal Split:** Distinct **golden-amber cast** in midtones (~60°) and highlights (~55°), paired with a subtle cool/blue counter-tint in shadows (~175°). Skin hues shift warmly (e.g., $44.2^\circ \to 56.7^\circ$) with noticeably elevated chroma. Yellows and oranges pop strongly; deep blues are slightly quieter/desaturated compared to Ektar.
- **Sensitometry & Tone Curve:**
  - **Latitude:** Rated $-2$ to $+3$ stops by Kodak. Overexposure shifts color balance toward warm pink-yellow/teal depending on scanner; underexposure shifts muddy shadows toward orange/violet with heavy grain.
  - **Curve Shape:** Medium contrast with a **noticeable highlight shoulder beginning ~3.5–4 stops above middle gray** (unlike Portra 400, which stays linear much further into the highlights).
- **Grain, Halation & Bloom:**
  - Organic, slightly clumpy consumer-grade dye clouds visible in skies and midtones; stronger in shadows. Mild warm halation on extreme point sources; slight soft highlight bloom.
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: kodak_gold_200
  process: c41_negative
  gamma_rgb: [0.64, 0.66, 0.68]
  shoulder_onset_ev: 3.6
  tone_curve_nodes: [[0.0, 0.02], [0.10, 0.07], [0.25, 0.215], [0.50, 0.505], [0.75, 0.795], [0.88, 0.905], [1.0, 0.96]]
  color_bias:
    shadows_hue_deg: 175
    shadows_strength: 0.015
    midtones_hue_deg: 60
    midtones_strength: 0.015
    highlights_hue_deg: 55
    highlights_strength: 0.025
    saturation_boost: 1.08
    hue_rotations_rad: { red: +0.04, green: -0.07, blue: -0.03 }
  grain: { pgi_ref: 44, radius_um_scale: 1.25, shadow_weight: 1.35, midtone_weight: 1.0, highlight_weight: 0.45, chroma_ratio: 0.35 }
  halation: { threshold_lin: 1.4, strength: 0.12, radius_pct: 0.65, rgb_weights: [1.0, 0.32, 0.08] }
  bloom: { strength: 0.06, radius_pct: 2.0 }
  ```
- **Reference Sample Galleries:** [The Darkroom — Kodak Gold 200 Reviews \& Scans](https://www.google.com/search?q=https%3A%2F%2Fthedarkroom.com%2Ffilm%2Fgold-200%2F) | [Kodak E-7022 Official Datasheet (PDF)](https://business.kodakmoments.com/sites/default/files/files/resources/E7022_Gold_200.pdf)

---

### 3.2 Kodak Portra 400 (also sold as Ektacolor Pro 400 since March 2026)
- **Datasheet & Production Specs `[Datasheet: Kodak E-4050, Jan 2025]`:**
  - **Type / Process:** Professional T-Grain color negative incorporating Kodak Vision motion picture emulsion technology; C-41.
  - **ISO / WB:** ISO 400 (Daylight/Flash); ISO 100 (3200K + 80A); ISO 125 (3400K + 80B).
  - **Grain:** Print Grain Index **37** (35mm → 4×6), **59** (35mm → 8×10), **89** (35mm → 16×20); 120 format (6×6): **25** (4×6), **37** (8×10), **59** (16×20); 4×5 sheet: **<25** (4×6 & 8×10), **36** (16×20).
  - **Base:** $0.10\text{ mm}$ Estar base (135/120); $0.19\text{ mm}$ (sheet).
  - **Reciprocity:** No correction from $1/10{,}000\text{ s}$ to $1\text{ s}$.
- **Spectral Sensitivity `[Datasheet E-4050 Vector Trace]`:**
  - **Blue layer:** Broad flat plateau from **400 to 475–480 nm**.
  - **Green layer:** Peaks at **550 nm** (retains a small secondary response in the blue band); **Blue–Green crossover at ~488 nm**.
  - **Red layer:** Peaks near **650 nm**; **Green–Red crossover at ~586 nm**.
- **Sensitometry & Tone Curve:**
  - **Curve Shape:** Three RGB layers track nearly parallel with a **short toe** and **virtually no visible shoulder up to ~6 stops above middle gray**. Measured datasheet slope $\gamma \approx 0.55\text{–}0.64$.
  - **Asymmetric Latitude:** Poor underexposure tolerance (below $-1\text{ EV}$, shadow detail collapses and highlights can shift reddish); **extraordinary overexposure tolerance** ($+3$ to $+4\text{ EV}$ yields pastel, low-contrast highlights with intact skin separation — many shooters intentionally rate at EI 100–200).
- **Color Science & Scanner Impact:**
  - **Restrained Saturation & Skin Priority:** Lower chroma on skies ($27.5 \to 22.4$) and seas ($22.2 \to 18.4$) while slightly lifting skin chroma ($16.4 \to 17.4$) with a warm, natural bias and a subtle flattering magenta/peach undertone.
  - **Shadows:** Lean subtly **cool blue / blue-green** compared to UltraMax 400.
  - **Scanner Dependency:** *Fuji Frontier* scans yield punchier color and golden skin; *Noritsu* scans produce softer, lighter midtones and peach/pink skin.
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: kodak_portra_400
  process: c41_negative
  spectral_peaks_nm: { blue: [400, 480], green: 550, red: 650, cross_bg: 488, cross_gr: 586 }
  gamma_rgb: [0.56, 0.58, 0.60]
  shoulder_onset_ev: 5.5
  overexposure_pastel_desat: 0.18
  color_bias:
    shadows_hue_deg: 195
    shadows_strength: 0.012
    midtones_hue_deg: 42
    midtones_strength: 0.010
    highlights_hue_deg: 48
    highlights_strength: 0.008
    sky_chroma_scale: 0.82
    skin_chroma_scale: 1.06
  grain: { pgi_ref: 37, t_grain_tabular: true, radius_um_scale: 0.95, shadow_weight: 1.25, midtone_weight: 0.90, highlight_weight: 0.35, chroma_ratio: 0.28 }
  halation: { threshold_lin: 1.5, strength: 0.08, radius_pct: 0.55, rgb_weights: [1.0, 0.28, 0.06] }
  bloom: { strength: 0.05, radius_pct: 2.2 }
  ```
- **Reference Sample Galleries:** [The Grain Archive — Kodak Portra 400](https://thegrainarchive.com/films/kodak-portra-400/) | [VisualKorner — Portra 400 Samples](https://vklaboratori.com/en/product/portra-400-135-36/)

---

### 3.3 Kodak Ektar 100
- **Datasheet & Production Specs `[Datasheet: Kodak E-4046, Jan 2025]`:**
  - **Type / Process:** Ultra-fine-grain professional daylight color negative, C-41 (incorporates Vision motion picture micro-structure technology).
  - **ISO / WB:** ISO 100 (Daylight/Flash).
  - **Grain:** Print Grain Index **<25** (below visibility threshold at 35mm → 4×6), **38** (35mm → 8×10 at 8.8×), **66** (35mm → 16×20 at 17.8×); 120 format (6×6): **38** at 16×20. Marketed as the world's finest-grain color negative film.
- **Sensitometry, Color Science & Emulsion Behavior:**
  - **Curve Shape:** On the datasheet, Ektar's green slope ($\gamma \approx 0.57$, easing to $\approx 0.49$ in the upper highlights) is only marginally steeper than Portra 400, yet **perceptual contrast feels substantially stronger** due to high dye chroma and aggressive DIR interimage color purification.
  - **Latitude:** Medium; **strictly intolerant of underexposure** (produces dense, muddy shadows with harsh contrast and cyan/blue shadow casts).
  - **Color Signature:** Ultra-vivid **blues, greens, and reds** — designed as a C-41 substitute for landscape slide film. Strong red sensitivity causes human skin tones (especially fair skin) to **redden or turn pink/magenta** unless carefully balanced.
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: kodak_ektar_100
  process: c41_negative
  gamma_rgb: [0.60, 0.57, 0.62]
  highlight_gamma_ease: 0.49
  dir_matrix_strength: 1.35
  color_bias:
    shadows_hue_deg: 205
    shadows_strength: 0.014
    saturation_boost: 1.24
    per_hue_chroma: { red: 1.22, blue: 1.25, cyan: 1.18, green: 1.16, orange: 1.12 }
    skin_red_shift_deg: -5.0
  grain: { pgi_ref: 22, t_grain_tabular: true, radius_um_scale: 0.55, shadow_weight: 1.15, midtone_weight: 0.70, highlight_weight: 0.25, chroma_ratio: 0.22 }
  halation: { threshold_lin: 1.5, strength: 0.08, radius_pct: 0.50, rgb_weights: [1.0, 0.25, 0.05] }
  bloom: { strength: 0.04, radius_pct: 1.8 }
  ```
- **Reference Sample Galleries:** [The Grain Archive — Ektar 100 vs Portra 400](https://thegrainarchive.com/compare/kodak-ektar-100-vs-kodak-portra-400/) | [Lomography — Kodak Ektar 100 Photo Gallery](https://www.lomography.com/films/871957249-kodak-ektar-100-35mm/photos)

---

### 3.4 CineStill 800T (Remjet-Removed Kodak Vision3 500T in C-41)
- **Technical Lineage & Physics `[Datasheet: Kodak H-1-5219 + CineStill Specs]`:**
  - **Base Emulsion:** Repackaged **Kodak Vision3 500T (5219)** cinema negative with its opaque black carbon **rem-jet backing chemically stripped** prior to spooling so it can be developed in standard C-41 still-film chemistry rather than ECN-2.
  - **Speed & Contrast Shift (C-41 Cross-Processing):** Developing an ECN-2 emulsion in stronger C-41 chemistry (CD-4 developer vs. CD-3 in ECN-2) yields roughly **+2/3 stop effective speed boost** (EI 500 → **EI 800**) alongside **elevated contrast, steeper midtone gamma, and subtle color crossover** compared to native ECN-2 processing.
  - **White Balance:** **3200K Tungsten-balanced.** Under daylight (5500K+) or cool LED/sky ambient light without an 85B warming filter, shadows, asphalt, and skies plunge into **deep moody teal/cyan/blue**, while warm tungsten bulbs, sodium vapor, and neon signage glow rich **golden-amber/orange** (natural teal-orange color separation).
- **The Signature Artifact — Extreme Red-Orange Halation:**
  - With rem-jet removed, high-intensity point light sources (headlights, neon signs, streetlamps) pass completely through the blue, green, and red layers, reflect off the rear of the acetate base / camera pressure plate, and re-expose the **deepest red-sensitive layer** from behind.
  - **Critical Simulation Detail:** Halation must **not** be a uniform red blur. It must trigger only above high scene-linear thresholds ($\tau \approx 1.0\text{–}1.3$), exhibit a **bright orange-yellow inner core** (where reflected intensity spills into the green layer) transitioning into a **broad crimson/scarlet outer halo** (`1.0–1.8%` frame width).
- **Grain & Latitude:**
  - Inherits Vision3 5219's advanced T-grain shadow-grain suppression, though C-41 processing slightly coarsens grain relative to ECN-2. Wide shadow/highlight latitude with soft cinematic highlight roll-off (do not hard-clip specular bulbs).
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: cinestill_800t
  process: ecn2_cross_c41
  native_wb_kelvin: 3200
  wb_daylight_shift_kelvin: 3750
  wb_tint_green: -4
  gamma_rgb: [0.63, 0.65, 0.61]
  shoulder_onset_ev: 4.8
  color_bias:
    shadows_hue_deg: 205
    shadows_strength: 0.032
    highlights_hue_deg: 38
    highlights_strength: 0.022
    cyan_teal_boost: 1.18
  grain: { equivalent_iso: 800, radius_um_scale: 1.30, shadow_weight: 1.20, midtone_weight: 1.05, highlight_weight: 0.50, chroma_ratio: 0.38 }
  halation: { threshold_lin: 1.05, strength: 0.78, core_radius_pct: 0.45, skirt_radius_pct: 1.65, rgb_weights: [1.0, 0.28, 0.05] }
  bloom: { strength: 0.10, radius_pct: 2.8 }
  ```
- **Reference Sample Galleries:** [Kyun Photography — CineStill 800T Night Samples](https://www.kyun.photography/blog/2021/4/3/cinestill-800t-a-black-and-white-shooters-impression) | [Vinc — Halation Physics & CineStill Comparison](https://vinc.ai/blog/film-grain-halation-and-the-film-look)

---

### 3.5 Kodak Vision3 500T (5219) — Clean Cinema Negative Reference
- **Datasheet & Production Specs `[Datasheet: Kodak H-1-5219, March 2022]`:**
  - **Type / Process:** Motion picture tungsten negative, **ECN-2** (paired photochemically with **Kodak Vision Color Print Film 2383**).
  - **ISO / WB:** EI 500 under 3200K tungsten; EI 320 under 5500K daylight with Wratten No. 85 filter.
  - **Anti-Halation Update (2025–2026):** Traditionally coated with carbon rem-jet; Eastman Kodak began transitioning 5219/5213/5207/5203 to a dark brown glossy **Anti-Halation Undercoat (AHU)** (~5 µm thickness) so halation remains tightly controlled.
  - **Grain & Dynamic Range:** Kodak plots granularity curves rather than a single RMS number, noting *"noticeably reduced grain in shadows."* Delivers ~12–14 stops of usable dynamic range with very low native contrast, open shadows, and exceptionally gentle highlight compression.
- **Color Behavior (Emulsion-Faithful vs. Daylight Mis-Match):**
  - Under **3200K artificial light** (design condition): Neutral, accurate, clean skin tones, sandstone/tan walls stay true, no artificial cast.
  - Under **5500K daylight uncorrected**: Produces the classic cinematic cool blue-cyan ambient shadows with warm orange-pink practical highlights.
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: kodak_vision3_500t_5219
  process: ecn2_negative_to_2383
  native_wb_kelvin: 3200
  gamma_rgb: [0.52, 0.53, 0.53]
  shoulder_onset_ev: 6.0
  print_stock_target: kodak_2383_d65
  grain: { equivalent_iso: 500, radius_um_scale: 1.00, shadow_weight: 0.95, midtone_weight: 1.00, highlight_weight: 0.40, chroma_ratio: 0.25 }
  halation: { threshold_lin: 1.65, strength: 0.10, core_radius_pct: 0.30, skirt_radius_pct: 0.90, rgb_weights: [1.0, 0.25, 0.05] }
  bloom: { strength: 0.07, radius_pct: 2.5 }
  ```
- **Reference:** [Arpit Phillips — Kodak Vision3 500T Technical Breakdown](https://arpitphillips.com/recipes/originals/kodak-vision3-500t/)

---

### 3.6 Fujifilm Superia X-TRA 400
- **Datasheet & Production Specs `[Datasheet: Fujifilm AF3-073E]`:**
  - **Type / Process:** Daylight consumer color negative, C-41 (CN-16), featuring Fujifilm's **4th Color Layer (Cyan-Sensitive Layer)** and 2003-era **Super Fine-$\Sigma$** flat tabular grain.
  - **ISO / WB:** ISO 400 (Daylight); ISO 100 (3200K tungsten + LBB-12 / Wratten 80A). Designed specifically for improved color fidelity under fluorescent lighting.
  - **Grain:** Diffuse RMS Granularity **4** (48 µm aperture, density 1.0 above $D_{\min}$, Fujifilm negative scale). Fine when well-exposed, but turns **chunky and coarse in underexposed shadows**.
  - **Resolving Power:** **50 lines/mm** at 1.6:1 contrast; **125 lines/mm** at 1000:1 contrast.
  - **Reciprocity:** No correction $1/4000\text{ s}$ to $2\text{ s}$; $+1/3$ stop at $4\text{ s}$, $+2/3$ stop at $16\text{ s}$, $+1$ stop at $64\text{ s}$.
- **Spectral Sensitivity & The 4th Color Layer `[Datasheet Trace]`:**
  - Standard Blue, Green, and Red bands (Red is **flat-topped from ~610 to 640 nm**), **plus a 4th cyan-sensitive layer peaking near ~515 nm** between blue and green.
  - **Emulation Impact:** The 515 nm cyan layer suppresses unwanted green spikes from fluorescent tubes and shifts foliage/greens toward cooler, punchier emerald/cyan-green while rendering **distinctly cool/green shadows** (especially when underexposed) and slightly magenta-leaning mid-shadows/highlights.
- **Sensitometry & Tone Curve:**
  - Three curves run parallel with **slope $\gamma \approx 0.65$ (Red) to $0.73$ (Blue)** — noticeably steeper/punchier than Portra 400.
  - **Short toe** (~2.5–3 stops below middle gray); **no shoulder up to ~6 stops above middle gray** (handles +2 to +4 stops overexposure well, though bright snow highlights can blow if over-pushed).
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: fujifilm_superia_xtra_400
  process: c41_negative_4layer
  spectral_4th_layer_peak_nm: 515
  red_plateau_nm: [610, 640]
  gamma_rgb: [0.65, 0.69, 0.73]
  toe_stops_below_mid: 2.7
  color_bias:
    shadows_hue_deg: 145
    shadows_strength: 0.024
    midtones_hue_deg: 315
    midtones_strength: 0.008
    per_hue_rotation_deg: { green: +6.0, cyan: -4.0, red: -3.0 }
    per_hue_chroma: { green: 1.15, magenta: 1.12, blue: 1.05 }
  grain: { fuji_rms_ref: 4, radius_um_scale: 1.10, shadow_weight: 1.55, midtone_weight: 0.95, highlight_weight: 0.45, chroma_ratio: 0.36 }
  halation: { threshold_lin: 1.45, strength: 0.09, radius_pct: 0.55, rgb_weights: [1.0, 0.28, 0.06] }
  bloom: { strength: 0.05, radius_pct: 2.0 }
  ```
- **Reference Sample Galleries:** [The Grain Archive — Fujifilm Superia X-TRA 400](https://thegrainarchive.com/films/fujifilm-superia-x-tra-400/) | [EMULSIVE — Superia X-TRA 400 Sample Frames](https://emulsive.org/articles/5-frames/5-frames-of-boston-on-fujifilm-superia-x-tra-400-with-a-leica-r8-35mm-ei-400-summicron-r-50mm-f-2)

---

### 3.7 Fujifilm Pro 400H (Discontinued Cult Classic)
- **Datasheet & Production Specs `[Datasheet: Fujifilm Pro 400H]`:**
  - **Type / Process:** Professional daylight portrait/wedding color negative, C-41, with Fujifilm's **4th Cyan-Sensitive Layer**.
  - **Grain:** Diffuse RMS Granularity **4** (Fujifilm negative scale — fine, comparable in visual smoothness to Portra 400).
  - **Resolving Power:** **50 lines/mm** (1.6:1); **125 lines/mm** (1000:1).
- **Color Science & Sensitometry `[Measured CIELab / Darktable calibration]`:**
  - **Signature "Mint & Porcelain" Look:** Greens rotate toward cyan (`+0.06 rad` / `+8°`) while turquoises pull toward green (`-8°`), pulling foliage into a signature **mint-sage green** (e.g., foliage hue shifts $115^\circ \to 137^\circ$, opposite to Portra 400's yellow pull).
  - **Skin & Neutrals:** Cooler, pinker skin than Portra ($44.2^\circ \to 38.8^\circ$, chroma $-10\%$), neutral-to-cool grays ($b^*: -3.3 \to -4.0$), deep blues, and **subdued oranges** ($-19\%$ chroma).
  - **Tonality:** Soft, airy contrast with **lifted blacks** (darkest 5% rise $L^*: 2.6 \to 4.7$), lighter midtones/highlights, and no abrupt shoulder. Famous for "overexpose +1 to +2 EV for airy pastel wedding highlights" (amplified by Frontier scanning).
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: fujifilm_pro_400h
  process: c41_negative_4layer
  gamma_rgb: [0.55, 0.56, 0.58]
  tone_curve_nodes: [[0.0, 0.03], [0.10, 0.10], [0.25, 0.26], [0.50, 0.535], [0.75, 0.785], [0.90, 0.915], [1.0, 0.98]]
  color_bias:
    shadows_hue_deg: 320
    shadows_strength: 0.008
    midtones_hue_deg: 190
    midtones_strength: 0.004
    highlights_hue_deg: 330
    highlights_strength: 0.006
    per_hue_rotation_deg: { green: +8.0, cyan: -8.0, orange: -3.0 }
    per_hue_chroma: { orange: 0.85, green: 0.98, blue: 1.03 }
  grain: { fuji_rms_ref: 4, radius_um_scale: 0.92, shadow_weight: 1.20, midtone_weight: 0.88, highlight_weight: 0.35, chroma_ratio: 0.26 }
  halation: { threshold_lin: 1.55, strength: 0.06, radius_pct: 0.50, rgb_weights: [1.0, 0.26, 0.06] }
  bloom: { strength: 0.07, radius_pct: 2.4 }
  ```
- **Reference Sample Galleries:** [The Grain Archive — Fujifilm Pro 400H Measurements](https://thegrainarchive.com/styles/fujifilm-pro-400h/) | [Blue Moon Camera Codex — Fuji Pro 400H Samples](https://bluemooncameracodex.com/film-fridays/ff400h)

---

### 3.8 Fujifilm Velvia 50 (RVP50)
- **Datasheet & Production Specs `[Datasheet: Fujifilm Velvia 50]`:**
  - **Type / Process:** Ultra-high-saturation daylight color reversal (slide) film, **E-6** (CR-56).
  - **ISO / WB:** ISO 50 (Daylight/Flash); ISO 16 (3200K tungsten + Wratten 80A). Push/pull $-1/2$ to $+1$ stop with minimal color balance drift.
  - **Grain:** Diffuse RMS Granularity **9** (48 µm aperture, density 1.0 above $D_{\min}$, Fujifilm slide scale) — virtually grainless at standard viewing sizes.
  - **Resolving Power:** **80 lines/mm** (1.6:1 contrast); **160 lines/mm** (1000:1 contrast) — benchmark optical sharpness.
  - **Base:** Cellulose triacetate $127\;\mu\text{m}$ (135), $98\;\mu\text{m}$ (120); Polyester $175\;\mu\text{m}$ (sheet).
  - **Reciprocity:** None $1/4000\text{ s}$ to $1\text{ s}$; at $4\text{ s}$ add **5M filter** + $+1/3$ stop; up to **12.5M filter** + $+1$ stop at $32\text{ s}$ ($64\text{ s}$ not recommended).
- **Sensitometry & Tone Curve `[Datasheet Trace]`:**
  - **$D_{\min}$ / $D_{\max}$:** $D_{\min} \approx 0.13$; $D_{\max} \approx 3.35$ (Red) to $3.80$ (Green) — massive optical density range on a light table.
  - **Steep Non-Linear Gamma:** Slope $\approx 1.2$ in highlights, $\approx 1.6$ in midtones, **steepening aggressively to $\approx 2.5\text{–}3.0$ in shadows** before hitting an abrupt shadow shoulder (darkest 5% drop $L^*: 2.6 \to 0.3$).
  - **Latitude:** Very narrow — **~5 stops** between densities 0.3 and 3.0. Highlights clip cleanly to pure white; shadows block up fast into obsidian/violet-black.
- **Color Science `[Measured CIELab]`:**
  - **Extreme Saturation:** Sky chroma surges $+57\%$ ($27.5 \to 43.3$), sea chroma $+81\%$ ($22.2 \to 40.1$).
  - **Hue Geometry:** Blues rotate toward **indigo/violet** (`+0.04 rad`; sky $273.6^\circ \to 279.7^\circ$) and darken (`×0.90` brightness); reds rotate toward **pink/magenta** (`-0.06 rad`); **electric greens** (`×1.30` chroma) and vivid golds/yellows (`×1.20` chroma).
  - **Shadows & Skin:** Distinct **magenta-violet shadow cast** (~300°) with faint warmth in highlights (~50°). Unflattering on portraits (pulls skin pink/red: $44.2^\circ \to 39.9^\circ$).
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: fujifilm_velvia_50
  process: e6_reversal_slide
  d_min: 0.13
  d_max_rgb: [3.35, 3.80, 3.65]
  usable_dr_stops: 5.0
  tone_curve_nodes: [[0.0, 0.0], [0.10, 0.015], [0.20, 0.07], [0.35, 0.27], [0.50, 0.49], [0.65, 0.70], [0.80, 0.86], [0.93, 0.965], [1.0, 1.0]]
  color_bias:
    shadows_hue_deg: 300
    shadows_strength: 0.020
    highlights_hue_deg: 50
    highlights_strength: 0.005
    saturation_boost: 1.28
    hue_rotations_rad: { blue: +0.04, red: -0.06 }
    per_hue_chroma: { green: 1.30, yellow: 1.20, blue: 1.08, magenta: 1.15 }
    blue_luminance_scale: 0.90
  grain: { fuji_slide_rms_ref: 9, radius_um_scale: 0.48, shadow_weight: 0.80, midtone_weight: 0.65, highlight_weight: 0.25, chroma_ratio: 0.20 }
  halation: { threshold_lin: 1.8, strength: 0.04, radius_pct: 0.40, rgb_weights: [1.0, 0.25, 0.05] }
  bloom: { strength: 0.03, radius_pct: 1.5 }
  ```
- **Reference Sample Galleries:** [The Grain Archive — Fujifilm Velvia 50](https://thegrainarchive.com/films/fujifilm-velvia-50/) | [Analogue Wonderland — Velvia 50 Samples](https://www.google.com/search?q=https%3A%2F%2Fanaloguewonderland.co.uk%2Fproducts%2Ffuji-velvia-film-35mm-colour-iso-50)

---

### 3.9 Kodak Ektachrome E100
- **Datasheet & Production Specs `[Datasheet: Kodak E-4000]`:**
  - **Type / Process:** Modern (2018-formulation) daylight color reversal slide film, **E-6**.
  - **ISO / WB:** ISO 100 (Daylight/Flash); EI 32 (3400K + 80B); EI 25 (3200K + 80A). Pushable 1 stop to EI 200 (8 min first developer, slight contrast increase).
  - **Grain:** Diffuse RMS Granularity **8** (48 µm aperture, density 1.0) — rated *"extremely fine"* by Kodak.
  - **Reciprocity:** No correction $1/10{,}000\text{ s}$ to $10\text{ s}$; CC10R filter at $120\text{ s}$.
- **Spectral Sensitivity `[Datasheet E-4000 Trace]`:**
  - **Blue layer:** Peaks early near **425 nm**.
  - **Green layer:** Flat top from **545 to 575 nm**; **Blue–Green crossover near 490 nm**.
  - **Red layer:** Sharp peak near **650 nm**; **Green–Red crossover near 588 nm**.
- **Sensitometry & Color Science:**
  - **$D_{\min}$ / $D_{\max}$:** $D_{\min} \approx 0.15$; $D_{\max} \approx 3.25$ (Red), $3.60$ (Green), $3.75$ (Blue). All three curves overlap tightly up to density ~2.5, yielding an exceptionally **neutral gray scale**.
  - **Curve Shape:** Long soft highlight toe ($\gamma \approx 0.5$ over brightest 1.7 stops), upper midtones $\gamma \approx 1.15$, lower midtones $\gamma \approx 1.85$, shadows $\gamma \approx 2.0$ with a gradual climb to $D_{\max}$ (~**5.7 stops** between D 0.3 and 3.0; rated $\pm 0.5$ stop latitude).
  - **Palette:** Clean, **neutral-to-slightly-cool whites** (faint 225° blue-cyan highlight tint), crisp blues (sky chroma $+24\%$, minimal hue drift), vivid pinks/reds (pinks can exceed Velvia 50 chroma), neutral skin tones, and clean neutral blacks.
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: kodak_ektachrome_e100
  process: e6_reversal_slide
  spectral_peaks_nm: { blue: 425, green: [545, 575], red: 650, cross_bg: 490, cross_gr: 588 }
  d_min: 0.15
  d_max_rgb: [3.25, 3.60, 3.75]
  usable_dr_stops: 5.7
  color_bias:
    highlights_hue_deg: 225
    highlights_strength: 0.012
    midtones_hue_deg: 225
    midtones_strength: 0.003
    per_hue_chroma: { blue: 1.12, cyan: 1.06, green: 1.08, red: 1.10, magenta: 1.16, yellow: 0.97 }
  grain: { kodak_slide_rms_ref: 8, radius_um_scale: 0.45, shadow_weight: 0.75, midtone_weight: 0.60, highlight_weight: 0.20, chroma_ratio: 0.18 }
  halation: { threshold_lin: 1.8, strength: 0.04, radius_pct: 0.40, rgb_weights: [1.0, 0.25, 0.05] }
  bloom: { strength: 0.03, radius_pct: 1.6 }
  ```
- **Reference Sample Galleries:** [The Grain Archive — Kodak Ektachrome E100](https://thegrainarchive.com/films/kodak-ektachrome-e100/) | [Alex Burke — Kodak E100 vs Velvia 50 Comparison](https://www.alexburkephoto.com/blog/2022/3/14/kodak-e100-pushing-the-limits-of-slide-film)

---

### 3.10 Lomography Color Negative 400 & 800
- **Technical Context & Characteristics:**
  - **Type / Process:** Daylight-balanced consumer/creative C-41 color negative (35mm and 120). Lomography does not publish formal sensitometric datasheets or confirm the OEM coater (independent reviewers note Kodak-like emulsion characteristics, with CN 800 exhibiting grain comparable to Portra 800 on a noticeably thinner, curlier base, though it is not identical to Portra 800).
  - **Exposure Latitude:** Standout strength — very wide overexposure tolerance; many shooters intentionally rate CN 400 at EI 200–320 and CN 800 at EI 400 to keep shadows clean and avoid muddy underexposed lows.
  - **Color Signature:** Richer, punchier **reds, pinks, and magentas** than Portra 400, with lively vintage saturation in direct sun. Subtle unpredictability: CN 800 shows extra red sensitivity (can push fair skin pink) and occasional yellow-green casts in low/early-morning light; CN 400 leans slightly warm/vibrant or mildly cool depending on scanner profile.
  - **Grain:** Noticeable, organic medium-to-coarse grain at ISO 800 (well-behaved in 120 format); moderate visible grain on CN 400.
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: lomography_cn_400_800
  process: c41_negative
  gamma_rgb: [0.64, 0.63, 0.65]
  shoulder_onset_ev: 4.5
  color_bias:
    shadows_hue_deg: 115
    shadows_strength: 0.012
    highlights_hue_deg: 45
    highlights_strength: 0.010
    saturation_boost: 1.15
    per_hue_chroma: { red: 1.18, magenta: 1.16, green: 1.10, yellow: 1.08 }
  grain_cn400: { radius_um_scale: 1.20, shadow_weight: 1.40, midtone_weight: 1.00, highlight_weight: 0.45, chroma_ratio: 0.35 }
  grain_cn800: { radius_um_scale: 1.48, shadow_weight: 1.55, midtone_weight: 1.15, highlight_weight: 0.55, chroma_ratio: 0.42 }
  halation: { threshold_lin: 1.35, strength: 0.14, radius_pct: 0.65, rgb_weights: [1.0, 0.30, 0.07] }
  bloom: { strength: 0.08, radius_pct: 2.3 }
  ```
- **Reference Sample Galleries:** [Camera Dojo — Lomography 400 & 800 Aggregated Review & Samples](https://cameradojo.com/film/lomography-color-negative/) | [Analogue Wonderland — Lomography CN 400](https://www.google.com/search?q=https%3A%2F%2Fanaloguewonderland.co.uk%2Fproducts%2Flomography-colour-negative-film-35mm-colour-iso-400-3-pack)

---

### 3.11 Lomography LomoChrome Purple & LomoChrome Metropolis (Experimental C-41)
These two stocks require **non-standard spectral/channel routing** rather than subtle color grading:

1. **LomoChrome Purple (ISO 100–400 Variable, C-41):**
   - **Mechanism:** Standard visible-light C-41 color negative (not infrared) engineered to mimic Kodak Aerochrome's false-color aesthetic without filters by **remapping spectral coupler sensitivity** across the green/magenta/yellow channels.
   - **Color Transformation Matrix:**
     - **Greens (foliage/grass) → Deep Violet / Purple** (strongest violet at ISO 400; warmer plum/indigo at ISO 100).
     - **Blues → Teal / Emerald-Cyan** (skies shift turquoise/jade).
     - **Yellows → Pink / Magenta**; **Reds → Warm Orange / Yellow**; skin tones remain surprisingly recognizable (slightly warm/pale) because human skin sits in the orange-red band.
   - **Grain & Contrast:** Coarse, gritty grain that intensifies significantly when rated at ISO 400 vs. ISO 100.

2. **LomoChrome Metropolis (ISO 100–400 Variable, C-41):**
   - **Mechanism:** High-contrast, heavily desaturated **"bleach-bypass / color film noir"** emulsion with strong shadow density and a pronounced **yellow-green / olive tint** straight off the scanner.
   - **Grain & Exposure Scaling:** Very coarse, gritty tooth (`radius_um_scale ≈ 1.65` at ISO 400; tighter at ISO 100). High midtone contrast with muted reds/blues and crushed shadows.

- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: lomochrome_purple
  process: c41_false_color
  iso_exposure_knob: [100, 400] # higher ISO deepens green->violet shift & grain
  channel_mix_linear_approx:
    # Approximate spectral-coupler swap (tune with 3D LUT / spectral curves)
    out_r: [0.85, 0.45, -0.15]
    out_g: [0.10, 0.15, 0.75]
    out_b: [0.05, 0.55, 0.40]
  grain: { radius_um_scale: 1.55, shadow_weight: 1.50, midtone_weight: 1.15, highlight_weight: 0.55, chroma_ratio: 0.45 }
  halation: { threshold_lin: 1.35, strength: 0.15, radius_pct: 0.70, rgb_weights: [1.0, 0.25, 0.15] }

  stock_id: lomochrome_metropolis
  process: c41_experimental
  gamma_rgb: [0.78, 0.80, 0.76]
  saturation_global: 0.52
  color_bias: { shadows_hue_deg: 95, shadows_strength: 0.030, midtones_hue_deg: 72, midtones_strength: 0.025 }
  grain: { radius_um_scale: 1.65, shadow_weight: 1.60, midtone_weight: 1.25, highlight_weight: 0.60, chroma_ratio: 0.30 }
  ```
- **Reference Sample Galleries:** [The Darkroom — LomoChrome Purple Samples](https://www.google.com/search?q=https%3A%2F%2Fthedarkroom.com%2Ffilm%2Flomochrome-purple%2F) | [Blue Moon Camera Codex — LomoChrome Metropolis Review](https://bluemooncameracodex.com/film-fridays/lomochromemetropolis)

---

### 3.12 Kodak Tri-X 400 (400TX)
- **Datasheet & Production Specs `[Datasheet: Kodak F-4017]`:**
  - **Type / Process:** Classic panchromatic **cubic-grain** B&W negative (not T-grain).
  - **ISO / Latitude:** ISO 400; handles 1 stop underexposure normally; famously pushable to **EI 1600 (+2)** and **EI 3200 (+3)** with higher contrast and pronounced gritty grain.
  - **Grain:** Diffuse RMS Granularity **17** (HC-110 Dilution B, 20 °C, net density 1.0, 48 µm aperture, 12×) — rated *"fine"* by Kodak, with iconic crisp cubic clumping.
  - **Reciprocity:** No correction $1/100\text{ s}$ to $1/10\text{ s}$; at $1\text{ s}$+ add $+1$ to $+3$ stops and shorten development 10–30%.
- **Spectral Sensitivity & B&W Channel Mixer `[Datasheet F-4017 Trace]`:**
  - **Strong Blue/Violet Sensitivity:** Sees blue far more strongly than the human photopic eye ($Z \approx 0.39$ weight) — **blue skies render noticeably lighter** ($+3.2\;L^*$ vs. plain luminance) unless darkened with a Wratten No. 8 Yellow (2×), No. 15 Deep Yellow (2.5×), or No. 25 Red (8×) virtual filter.
  - **Green Dip (~500 nm):** Slight sensitivity dip near 500 nm darkens foliage/greens; skin tones render slightly darker ($-3.8\;L^*$).
- **Sensitometry & Tone Curve:**
  - **Base + Fog:** $\approx 0.30$ density. **Target Contrast Index (CI):** `0.56`.
  - **Curve Shape:** Long gradual toe (~1 log unit), long straight midtone section, and **almost no shoulder** — highlights retain crisp micro-separation ("sparkle") while shadows fall into bold, deep blacks.
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: kodak_trix_400
  process: bw_negative
  spectral_rgb_to_mono_weights: [0.27, 0.34, 0.39] # elevated blue vs Rec.709 [0.2126, 0.7152, 0.0722]
  base_plus_fog: 0.30
  contrast_index: 0.56
  curve_profile: { toe_length_log: 1.0, highlight_shoulder: "minimal_linear_separation", shadow_crush: 0.08 }
  grain: { kodak_rms_ref: 17, crystal_shape: "cubic_clumped", radius_um_scale: 1.38, shadow_weight: 1.35, midtone_weight: 1.15, highlight_weight: 0.55, chroma_ratio: 0.0 }
  halation: { threshold_lin: 1.5, strength: 0.08, radius_pct: 0.45, rgb_weights: [1.0, 1.0, 1.0] } # monochrome halation
  bloom: { strength: 0.05, radius_pct: 1.8 }
  ```
- **Reference Sample Galleries:** [The Grain Archive — Kodak Tri-X 400](https://thegrainarchive.com/films/kodak-tri-x-400/) | [AG Photolab — Tri-X 400 Sample](https://www.ag-photolab.co.uk/product/kodak-tri-x-400-35mm-36/)

---

### 3.13 Ilford HP5 Plus 400
- **Datasheet & Production Specs `[Datasheet: Harman / Ilford HP5 Plus]`:**
  - **Type / Process:** Classic panchromatic B&W negative, renowned for wide latitude and smooth midtone gradation.
  - **ISO / Latitude:** EI 400 to 3200 practical range; estimated **~12 stops** of dynamic range from the characteristic curve.
  - **Reciprocity:** No correction $1/10{,}000\text{ s}$ to $0.5\text{ s}$; beyond $0.5\text{ s}$, Harman's empirical power law:
    $$t_{\text{adjusted}} = t_{\text{metered}}^{1.31}$$
- **Spectral Sensitivity & B&W Channel Mixer `[Datasheet Trace, Equal-Energy Corrected]`:**
  - **Heavier Blue Weight than Tri-X:** Highest sensitivity at 400 nm, ~0.3 from 500–550 nm, ~0.2 at 600 nm, with a **red cutoff near 655 nm**. Computed $Z$ (blue) weight is **0.49** (vs. 0.39 for Tri-X).
  - **Measured Tonal Impact:** Blue skies render $+4.1\;L^*$ lighter than plain luminance, skin renders $-5.7\;L^*$ darker, and pink/red tones render $-2.6\;L^*$ darker.
- **Sensitometry & Tone Curve (HP5 Plus vs. Tri-X 400):**
  - **Base + Fog:** $\approx 0.18$ (lower than Tri-X's ~0.30).
  - **Curve Shape (Ilfotec HC 1+31, 6.5 min, 20 °C):** Toe of ~1 log unit, straight-line slope $\gamma \approx 0.64$, no shoulder up to density 2.1.
  - **Perceptual Contrast Distribution:** At box speed, HP5 Plus looks **slightly flatter and more nuanced in the midtones** than Tri-X, with stronger contrast/detail in the shadows and gentler highlight roll-off (less prone to washing out highlights on overexposure).
- **`[Implementation Target]` Shader/Engine Parameters:**
  ```yaml
  stock_id: ilford_hp5_plus_400
  process: bw_negative
  spectral_rgb_to_mono_weights: [0.22, 0.29, 0.49]
  red_cutoff_nm: 655
  base_plus_fog: 0.18
  gamma_straight: 0.64
  curve_profile: { toe_length_log: 1.0, midtone_gradation: "expanded", shadow_detail_lift: 0.04 }
  grain: { crystal_shape: "cubic_organic", radius_um_scale: 1.32, shadow_weight: 1.30, midtone_weight: 1.10, highlight_weight: 0.50, chroma_ratio: 0.0 }
  halation: { threshold_lin: 1.55, strength: 0.06, radius_pct: 0.45, rgb_weights: [1.0, 1.0, 1.0] }
  bloom: { strength: 0.04, radius_pct: 1.7 }
  ```
- **Reference Sample Galleries:** [The Grain Archive — Ilford HP5 Plus](https://thegrainarchive.com/films/ilford-hp5-plus/) | [Film Processing UK — Ilford HP5 Plus 400 Review \& Samples](https://www.google.com/search?q=https%3A%2F%2Fwww.filmprocessing.co.uk%2Fpost%2Filford-hp5-plus-400-review%2F)

---

## 4. Coding Agent Implementation Roadmap

### Recommended Processing DAG (Exact Execution Order)
1. **RAW Decode (`LibRaw` / `rawpy` / Apple DNG):** Decode to 32-bit float linear RGB. For Apple ProRAW DNGs, explicitly bypass `ProfileGainTableMap` and `ProfileToneCurve`; apply mild pre-softening if Deep Fusion sharpening is detected.
2. **Color Space Transform:** Camera RGB → CIE XYZ (D65) → Scene-Linear Working Space (`ACES2065-1 AP0` or `Linear Rec.2020`).
3. **White Balance & Virtual Filtration:** Apply scene WB *relative to the stock's native balance* (e.g., preserve daylight→3200K cool shift on CineStill 800T / Vision3 500T unless virtual Wratten 85B is toggled; apply virtual Yellow/Orange/Red filters before B&W channel mixing).
4. **Optical MTF + Bloom + Physical Halation (Linear Space):** Apply subtle MTF roll-off, neutral wide-radius bloom, and thresholded two-scale red-orange halation *before* any tone mapping.
5. **Photochemical Emulsion Transform (Pre-baked 65³ 3D LUT or Live Spectral Shader):**
   - For maximum physical accuracy, generate each stock's 3D LUT (in Log-encoded working space, e.g., ACEScct) using the open-source **`spectral_film_lut`** (MIT license) digitized manufacturer datasheet curves (spectral sensitivity + H&D curves + DIR matrix + Beer-Lambert dye absorption + print paper or Frontier/Noritsu scanner inversion).
   - Provide an **Exposure Bias / Push-Pull Control** (`-2` to `+3 EV`) *before* the emulsion curve so overexposing Portra 400 or Pro 400H physically produces their signature pastel highlight compression, and underexposing Superia 400 triggers green shadows.
6. **Inhomogeneous Poisson-Boolean Grain Synthesis:** Execute in display/print density space (or post-curve perceptual space) scaled to target format gauge (`35mm`, `120 Medium Format`, `16mm`), with independent C/M/Y dye-cloud channels for color stocks and monochrome silver clumps for B&W.
7. **Display Output Encoding:** Encode to sRGB / Display P3 (or HDR PQ/HLG if targeting Apple EDR display headroom).

### Calibration & Verification Suite for the Coding Agent
- **Linearity Check (iPhone ProRAW vs. Sony ARW):** Shoot the same ColorChecker Passport under D65 on both Sony and iPhone ProRAW; verify that after Stage 0 ingestion, median $\Delta E_{00} < 2.5$ before any film stock is applied.
- **Latitude Sweep Test:** Feed synthetic exposure sweeps ($-3\text{ EV}$ to $+4\text{ EV}$) through Portra 400 vs. Velvia 50; confirm Portra holds smooth highlight separation past $+3\text{ EV}$ while Velvia clips highlights and crushes shadows outside $\sim 5\text{ stops}$.
- **Halation Point-Source Test:** Render a 10× scene-linear white disk on a dark background; confirm CineStill 800T exhibits a white center → orange inner ring → crimson outer halo without tinting midtone grays.
- **Format Grain Scaling Test:** Render a flat 18% gray patch at 35mm vs. 120 format; confirm 120 grain spatial frequency scales down proportionally to the negative magnification ratio ($\approx 2.2\times$ finer linear magnification).
