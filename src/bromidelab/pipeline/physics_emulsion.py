"""Standalone photochemical spectral emulsion engine (CPU + WGPU native).

Models the full color negative + optical print / scanner pipeline on a 61-band
visible spectrum (400-700 nm, 5 nm step) from digitized spectral curves:

1. Jakob-Hanika (2019) sigmoid-polynomial spectral upsampling (linear Rec.2020
   to smooth nonnegative radiance L(lambda), exact neutral preservation, linear
   HDR homogeneity up to 32.0+).
2. Negative camera exposure under CIE 15:2004 D65 + monotonic PCHIP H&D curves
   anchored at 0.18 mid-gray -> midscale neutral target.
3. DIR coupler interlayer inhibition in density space relative to midscale.
4. Beer-Lambert negative dye stack + orange mask (dmin) with ISO 5-3 Status M
   crosstalk decoupling (no double-counting of D-min).
5. Optical print path (3200 K tungsten enlarger, auto-calibrated dichroic
   CC gains, paper SSF/H&D/dyes/base, D65 viewing) blended with a pure Status M
   scanner inversion path, shadow floor lift, and sRGB / linear sRGB output.

Runtime loading via ``EmulsionModel.from_runtime_optics()`` reads strictly
brand-free ``.npz`` bundles from ``src/bromidelab/data/optics/`` with zero
external dataset dependency.
"""

from __future__ import annotations

import json
import math
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize, root

BackendMode = Literal["auto", "cpu", "wgpu"]
ProcessMode = Literal["c41_negative", "cinema_negative", "e6_reversal", "bw_panchromatic"]

_PROCESS_TO_INT: dict[str, int] = {
    "c41_negative": 0,
    "cinema_negative": 0,
    "e6_reversal": 1,
    "bw_panchromatic": 2,
}

N_WL = 61
WL_GRID = np.linspace(400.0, 700.0, N_WL, dtype=np.float64)
WL_WEIGHTS = np.full(N_WL, 5.0, dtype=np.float64)
WL_WEIGHTS[0] = 2.5
WL_WEIGHTS[-1] = 2.5
T_WL = (WL_GRID - 550.0) / 150.0
HD_LUT_SIZE = 512
JH_SCALE_REF = 0.5
DISPATCH_X_GROUPS = 65535
WORKGROUP_SIZE = 256
DISPATCH_X_STRIDE = DISPATCH_X_GROUPS * WORKGROUP_SIZE

_LOG10_2 = math.log10(2.0)

# Official CIE 15:2004 / ISO 11664-2:2007 D65 relative SPD on 400..700 nm (5 nm).
_CIE_D65_5NM = np.array(
    [
        82.7549, 87.1204, 91.4860, 92.4589, 93.4318, 90.0570,
        86.6823, 95.7736, 104.8650, 110.9360, 117.0080, 117.4100,
        117.8120, 116.3360, 114.8610, 115.3920, 115.9230, 112.3670,
        108.8110, 109.0820, 109.3540, 108.5780, 107.8020, 106.2960,
        104.7900, 106.2390, 107.6890, 106.0470, 104.4050, 104.2250,
        104.0460, 102.0230, 100.0000, 98.1671, 96.3342, 96.0611,
        95.7880, 92.2368, 88.6856, 89.3459, 90.0062, 89.8026,
        89.5991, 88.6489, 87.6987, 85.4936, 83.2886, 83.4939,
        83.6992, 81.8630, 80.0268, 80.1207, 80.2146, 81.2462,
        82.2778, 80.2810, 78.2842, 74.0027, 69.7213, 70.6652,
        71.6091,
    ],
    dtype=np.float64,
)

# ITU-R BT.2020 and IEC 61966-2-1 sRGB matrices (D65, CIE 1931 2-deg).
M_REC2020_TO_XYZ = np.array(
    [
        [0.63695805, 0.14461690, 0.16888098],
        [0.26270021, 0.67799807, 0.05930172],
        [0.00000000, 0.02807269, 1.06098506],
    ],
    dtype=np.float64,
)
M_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
M_XYZ_TO_SRGB = np.linalg.inv(M_SRGB_TO_XYZ)
M_XYZ_TO_REC2020 = np.linalg.inv(M_REC2020_TO_XYZ)

DEFAULT_OPTICS_DIR = Path(__file__).resolve().parents[1] / "data" / "optics"
OPTICAL_SCANNER_IDS: tuple[str, ...] = (
    "matte",
    "gloss",
    "lustre",
    "cinema",
)

_SCAN_ONLY_ALIASES = frozenset({"neutral", "flat", "neutral_scan", "direct_scan"})

DEFAULT_DATASHEETS_DIR = (
    Path(__file__).resolve().parents[3]
    / ".bench"
    / "corpus"
    / "film_datasheets"
    / "data"
)
_OFFLINE_SOURCES_PATH = (
    Path(__file__).resolve().parents[3] / "tools" / "bench" / "calibration_sources.json"
)
_SHADER_PATH = Path(__file__).resolve().parent / "shaders" / "physics_emulsion.wgsl"


def _load_offline_sources() -> dict[str, Any]:
    if not _OFFLINE_SOURCES_PATH.is_file():
        return {}
    return json.loads(_OFFLINE_SOURCES_PATH.read_text(encoding="utf-8"))


def _get_offline_paper_map() -> dict[str, tuple[str, str | None]]:
    """Return {paper_key: (datasheet_relpath, hd_fallback_relpath)} from offline bench config."""
    src = _load_offline_sources()
    out: dict[str, tuple[str, str | None]] = {}
    for sc in src.get("scanners", {}).values():
        rel = sc.get("datasheet_relpath")
        pkey = sc.get("paper_key")
        if pkey and rel:
            out[str(pkey)] = (str(rel), sc.get("hd_fallback_relpath"))
    return out


def _get_offline_stock_maps() -> tuple[dict[str, str], dict[str, str]]:
    """Return (curves_aliases, ssf_fallbacks) from offline bench config."""
    src = _load_offline_sources()
    curves_aliases: dict[str, str] = {}
    ssf_fallbacks: dict[str, str] = {}
    for em in src.get("emulsions", {}).values():
        ds = em.get("datasheet_stock_name")
        if not ds:
            continue
        if em.get("curves_name"):
            curves_aliases[str(ds)] = str(em["curves_name"])
        if em.get("ssf_fallback"):
            ssf_fallbacks[str(ds)] = str(em["ssf_fallback"])
    return curves_aliases, ssf_fallbacks


def __getattr__(name: str) -> Any:
    if name == "PAPER_FILES":
        return {k: v[0] for k, v in _get_offline_paper_map().items()}
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Table offsets matching shaders/physics_emulsion.wgsl identically.
_OFF_NEG_SENS = 0
_OFF_NEG_DMIN = 183
_OFF_NEG_DYES = 244
_OFF_PAPER_SENS = 427
_OFF_PAPER_BASE = 610
_OFF_PAPER_DYES = 671
_OFF_VIEW_E = 854
_OFF_STATUSM = 1037
_OFF_LOGH_MID = 1220
_OFF_DMIN_CHAR = 1223
_OFF_D_MID_REL = 1226
_OFF_K_SM_TO_CMY = 1229
_OFF_LOGE_P_MID = 1238
_OFF_DMIN_PAPER = 1241
_OFF_K_SA_TO_PDYE = 1244
_OFF_D_SCAN_MID = 1253
_OFF_M_SCAN_TO_LOGE = 1256
_OFF_M_XYZ_TO_SRGB = 1265
_OFF_T_WL = 1274
_OFF_NEG_HD = 1335
_OFF_PAPER_HD = 2871
_OFF_SCAN_D_LO = 4407
_OFF_SCAN_D_INV = 4410
_OFF_SCAN_E_BLK = 4413
_OFF_M_SCAN_COLOR = 4416
_OFF_PRINT_BLK_LIN = 4425
_OFF_SCAN_INV_HD = 4428
_TABLES_TOTAL = 5964

_SCAN_BASE_GAMMA = 1.18
_SCAN_SHOULDER_START = 0.55

# Map channel index -> dye layer name.
# Layer order everywhere: (0=R/cyan, 1=G/magenta, 2=B/yellow).
_LAYER_NAMES = ("cyan", "magenta", "yellow")
_CHAR_KEYS = ("R", "G", "B")
_STD_KEYS = ("red", "green", "blue")


@dataclass(frozen=True)
class BwConfig:
    """Parameters for panchromatic B&W silver-halide simulation."""

    mono_weights: tuple[float, float, float] = (0.2126, 0.7152, 0.0722)
    gamma: float = 0.65
    toe_softness: float = 0.25
    shoulder_knee: float = 0.75
    dmax: float = 2.40
    dmin: float = 0.08
    tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class PhysicsParams:
    """Parameters controlling the photochemical spectral emulsion model."""

    ev_offset: float = 0.0
    wb_shift_r_log: float = 0.0
    wb_shift_b_log: float = 0.0
    dir_strength: float = 0.25
    dir_green_to_red: float = 0.10
    paper_blend: float = 0.60
    paper_gamma: float = 1.0
    neg_gamma_scale: float = 1.0
    dmin_shadow_floor: float = 0.005
    paper_name: str = "default"
    tone_contrast: float = 0.0
    black_lift: float = 0.0
    warmth_b: float = 0.0


@dataclass
class _PaperData:
    name: str
    hd_source: str
    sens_lamp_cc: np.ndarray  # (3, 61) float64, pre-multiplied by lamp SPD, weights, CC gains
    base_refl: np.ndarray  # (61,) float64
    dyes: np.ndarray  # (3, 61) float64
    view_E: np.ndarray  # (3, 61) float64, normalized so Y(paper_base) = 1.0
    logE_p_mid: np.ndarray  # (3,) float64
    dmin_paper: np.ndarray  # (3,) float64
    K_sa_to_pdye: np.ndarray  # (3, 3) float64
    print_blk_lin: np.ndarray  # (3,) float64, measured paper D-max linear sRGB at rgb=0
    hd_min: float
    hd_max: float
    hd_inv_step: float
    hd_lut: np.ndarray  # (3, HD_LUT_SIZE) float64
    cc_gains: np.ndarray  # (3,) float64
    mid_lab: tuple[float, float, float]
    tables_f32: np.ndarray  # (_TABLES_TOTAL,) float32


def _planckian_spd(wl_nm: np.ndarray, temp_k: float) -> np.ndarray:
    h = 6.62607015e-34
    c = 299792458.0
    k = 1.380649e-23
    lam = wl_nm * 1e-9
    spd = (lam**-5) / (np.exp(h * c / (lam * k * temp_k)) - 1.0)
    return spd / float(np.interp(560.0, wl_nm, spd))


def _safe_pow10(x: np.ndarray | float) -> np.ndarray:
    return np.power(10.0, np.clip(x, -30.0, 20.0))


def _srgb_eotf_scalar(v: float) -> float:
    v = max(0.0, float(v))
    if v <= 0.04045:
        return v / 12.92
    return ((v + 0.055) / 1.055) ** 2.4


def _srgb_oetf(v: np.ndarray) -> np.ndarray:
    x = np.maximum(v, 0.0)
    lo = 12.92 * x
    hi = 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055
    return np.where(x <= 0.0031308, lo, hi)


def _xyz_to_lab_d65(xyz: np.ndarray, wp: np.ndarray) -> np.ndarray:
    eps = (6.0 / 29.0) ** 3
    kappa = (29.0 / 3.0) ** 3
    xr = np.maximum(xyz / wp[None, :], 0.0) if xyz.ndim == 2 else np.maximum(xyz / wp, 0.0)
    f = np.where(xr > eps, np.cbrt(np.maximum(xr, 0.0)), (kappa * xr + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _gamut_rolloff(lin_rgb: np.ndarray) -> np.ndarray:
    Y = (
        lin_rgb[..., 0] * 0.2126
        + lin_rgb[..., 1] * 0.7152
        + lin_rgb[..., 2] * 0.0722
    )
    mn = np.min(lin_rgb, axis=-1)
    out = np.where(Y[..., None] <= 0.0, 0.0, lin_rgb)
    mask = (Y > 0.0) & (mn < 0.0)
    if np.any(mask):
        alpha = Y[mask] / np.maximum(Y[mask] - mn[mask], 1e-12)
        out[mask] = np.maximum(
            Y[mask, None] + alpha[:, None] * (lin_rgb[mask] - Y[mask, None]),
            0.0,
        )
    return out


def _monotonize_curve(y: np.ndarray) -> np.ndarray:
    """Fix minor PDF-digitization toe dips and enforce non-decreasing density."""
    y = np.asarray(y, dtype=np.float64).copy()
    i_min = int(np.argmin(y))
    if i_min > 0:
        y[:i_min] = y[i_min]
    return np.maximum.accumulate(y)


def _monotonize_decreasing(y: np.ndarray) -> np.ndarray:
    """Enforce non-increasing density (for positive E-6 reversal Status A curves)."""
    y = np.asarray(y, dtype=np.float64).copy()
    i_max = int(np.argmax(y))
    if i_max > 0:
        y[:i_max] = y[i_max]
    return np.minimum.accumulate(y)


def _interp_with_nulls(wl_src: np.ndarray, vals: list[float | None], wl_target: np.ndarray = WL_GRID) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a curve that may contain None gaps; returns (values, valid_mask)."""
    wl_s = np.asarray(wl_src, dtype=np.float64)
    valid_idx = [i for i, v in enumerate(vals) if v is not None]
    if not valid_idx:
        return np.zeros_like(wl_target, dtype=np.float64), np.zeros(wl_target.shape, dtype=bool)
    vw = wl_s[valid_idx]
    vv = np.array([float(vals[i]) for i in valid_idx], dtype=np.float64)
    mask = (wl_target >= vw[0]) & (wl_target <= vw[-1])
    out = np.interp(wl_target, vw, vv)
    return out, mask


def _build_reversal_hd_lut(
    log_e: np.ndarray,
    density: np.ndarray,
    x_min: float,
    x_max: float,
    *,
    lut_size: int = HD_LUT_SIZE,
) -> np.ndarray:
    """Build uniform non-increasing H&D table for E-6 reversal positive transparency."""
    le = np.asarray(log_e, dtype=np.float64)
    dy = _monotonize_decreasing(density)
    order = np.argsort(le)
    le = le[order]
    dy = dy[order]
    unique_mask = np.concatenate(([True], np.diff(le) > 1e-9))
    le = le[unique_mask]
    dy = dy[unique_mask]

    pchip = PchipInterpolator(le, dy, extrapolate=False)
    grid = np.linspace(x_min, x_max, lut_size, dtype=np.float64)
    out = np.empty_like(grid)
    lo_mask = grid < le[0]
    hi_mask = grid > le[-1]
    mid_mask = ~(lo_mask | hi_mask)

    out[mid_mask] = pchip(grid[mid_mask])
    out[lo_mask] = dy[0]
    # Smooth highlight floor approaching dmin gently for HDR super-whites.
    d_floor = max(dy[-1] - 0.04, 0.0)
    span = max(dy[-1] - d_floor, 0.01)
    end_slope = min(float(pchip.derivative()(le[-1])), -0.005)
    dx_hi = grid[hi_mask] - le[-1]
    out[hi_mask] = dy[-1] - span * np.tanh((-end_slope) * dx_hi / span)
    return np.minimum.accumulate(out)


def _apply_optional_tone_cpu(
    lin_in: np.ndarray,
    tone_contrast: float,
    black_lift: float,
    warmth_b: float,
) -> np.ndarray:
    x = np.maximum(lin_in, 0.0)
    if tone_contrast != 0.0:
        g = max(1.0 + tone_contrast, 0.05)
        x = 0.18 * np.power(np.maximum(x / 0.18, 0.0), g)
    if black_lift != 0.0:
        bl = float(np.clip(black_lift, 0.0, 0.5))
        x = bl + (1.0 - bl) * x
    if warmth_b != 0.0:
        x = np.maximum(x * np.array([1.0 + warmth_b, 1.0, 1.0 - warmth_b], dtype=np.float64)[None, :], 0.0)
    return x


def _build_hd_lut(
    log_e: np.ndarray,
    density: np.ndarray,
    x_min: float,
    x_max: float,
    *,
    shoulder_headroom: float = 0.35,
    lut_size: int = HD_LUT_SIZE,
) -> np.ndarray:
    """Build uniform monotonic H&D table with soft toe and logarithmic shoulder."""
    le = np.asarray(log_e, dtype=np.float64)
    dy = _monotonize_curve(density)
    order = np.argsort(le)
    le = le[order]
    dy = dy[order]
    # Deduplicate strictly identical abscissae for PchipInterpolator.
    unique_mask = np.concatenate(([True], np.diff(le) > 1e-9))
    le = le[unique_mask]
    dy = dy[unique_mask]

    pchip = PchipInterpolator(le, dy, extrapolate=False)
    grid = np.linspace(x_min, x_max, lut_size, dtype=np.float64)
    out = np.empty_like(grid)

    lo_mask = grid < le[0]
    hi_mask = grid > le[-1]
    mid_mask = ~(lo_mask | hi_mask)

    out[mid_mask] = pchip(grid[mid_mask])
    # Flat-toe extrapolation below digitized domain.
    out[lo_mask] = dy[0]

    # Soft tanh shoulder preserving positive slope across HDR super-whites.
    end_slope = max(float(pchip.derivative()(le[-1])), 0.02)
    dx_hi = grid[hi_mask] - le[-1]
    out[hi_mask] = dy[-1] + shoulder_headroom * np.tanh(end_slope * dx_hi / shoulder_headroom)
    return np.maximum.accumulate(out)


def _interp_ssf_with_nulls(wl_src: np.ndarray, log_vals: list[float | None]) -> np.ndarray:
    """Interpolate log spectral sensitivity across interior null gaps; zero outside support."""
    wl_s = np.asarray(wl_src, dtype=np.float64)
    valid_idx = [i for i, v in enumerate(log_vals) if v is not None]
    if not valid_idx:
        return np.zeros(N_WL, dtype=np.float64)
    i0, i1 = valid_idx[0], valid_idx[-1]
    vw = wl_s[valid_idx]
    vv = np.array([float(log_vals[i]) for i in valid_idx], dtype=np.float64)
    in_support = (WL_GRID >= wl_s[i0]) & (WL_GRID <= wl_s[i1])
    out = np.zeros(N_WL, dtype=np.float64)
    if np.any(in_support):
        log_interp = np.interp(WL_GRID[in_support], vw, vv)
        out[in_support] = np.power(10.0, log_interp)
    return out


def _status_density_rgb(spec_tau: np.ndarray, resp_norm: np.ndarray) -> np.ndarray:
    """Broadband ISO Status M/A density of optical depth spectrum spec_tau."""
    T = _safe_pow10(-spec_tau)
    return -np.log10(np.maximum(resp_norm @ T, 1e-12))


def _status_jacobian(
    dmin_tau: np.ndarray,
    dyes: np.ndarray,
    cmy_ref: np.ndarray,
    resp_norm: np.ndarray,
) -> np.ndarray:
    """Exact Jacobian d(StatusDensity)/d(dye_amounts) evaluated at cmy_ref."""
    J = np.empty((3, 3), dtype=np.float64)
    eps = 1e-4
    for j in range(3):
        dc = np.zeros(3, dtype=np.float64)
        dc[j] = eps
        dp = _status_density_rgb(dmin_tau + (cmy_ref + dc) @ dyes, resp_norm)
        dm = _status_density_rgb(dmin_tau + (cmy_ref - dc) @ dyes, resp_norm)
        J[:, j] = (dp - dm) / (2.0 * eps)
    return J


def _solve_jh_table(E_view_d65: np.ndarray, xyz_w: np.ndarray, res: int = 33) -> np.ndarray:
    """Solve 2D-face Jakob-Hanika (2019) sigmoid-polynomial coefficients for Rec.2020.

    Returns float32 array of shape (3, res, res, 4) where channels 0..2 are (c0, c1, c2)
    such that L(lambda) = (max(rgb) / JH_SCALE_REF) * sigmoid(c0*t^2 + c1*t + c2).
    Exact neutral corner (u=1, v=1) is pinned to (0, 0, 0) for exact flat white/gray.
    """
    wp_std = M_REC2020_TO_XYZ @ np.ones(3, dtype=np.float64)
    M_2020_to_xyz_w = M_REC2020_TO_XYZ * (xyz_w / wp_std)[:, None]

    ax = np.linspace(0.0, 1.0, res, dtype=np.float64)
    uu, vv = np.meshgrid(ax, ax, indexing="ij")
    rgbs = np.ones((3, res, res, 3), dtype=np.float64)
    rgbs[0, ..., 1] = uu
    rgbs[0, ..., 2] = vv
    rgbs[1, ..., 0] = uu
    rgbs[1, ..., 2] = vv
    rgbs[2, ..., 0] = uu
    rgbs[2, ..., 1] = vv
    n = 3 * res * res
    tgt_xyz = (rgbs.reshape(n, 3) @ M_2020_to_xyz_w.T) * JH_SCALE_REF

    T_basis = np.stack([T_WL * T_WL, T_WL, np.ones_like(T_WL)], axis=0)
    c = np.zeros((n, 3), dtype=np.float64)
    lam_lm = np.full(n, 1e-3, dtype=np.float64)
    diag = np.arange(3)
    for _ in range(25):
        x = c @ T_basis
        inv_sq = 1.0 / np.sqrt(1.0 + x * x)
        s = 0.5 + 0.5 * x * inv_sq
        ds = 0.5 * inv_sq * inv_sq * inv_sq
        err = s @ E_view_d65.T - tgt_xyz
        J = np.empty((n, 3, 3), dtype=np.float64)
        for j in range(3):
            J[:, :, j] = (ds * T_basis[j][None, :]) @ E_view_d65.T
        JTJ = np.einsum("nki,nkj->nij", J, J)
        JTJ[:, diag, diag] += lam_lm[:, None] + 1e-6
        g = np.einsum("nki,nk->ni", J, err)
        dc = -np.linalg.solve(JTJ, g[..., None])[..., 0]
        dc = np.clip(dc, -8.0, 8.0)
        c_new = np.clip(c + dc, -60.0, 60.0)
        x_new = c_new @ T_basis
        s_new = 0.5 + 0.5 * x_new / np.sqrt(1.0 + x_new * x_new)
        err_new = s_new @ E_view_d65.T - tgt_xyz
        old_cost = np.sum(err * err, axis=1)
        new_cost = np.sum(err_new * err_new, axis=1)
        accept = new_cost < old_cost
        c[accept] = c_new[accept]
        lam_lm[accept] = np.maximum(lam_lm[accept] * 0.3, 1e-6)
        lam_lm[~accept] = np.minimum(lam_lm[~accept] * 4.0, 1e4)

    out = np.zeros((3, res, res, 4), dtype=np.float32)
    out[..., :3] = c.reshape(3, res, res, 3).astype(np.float32)
    out[:, -1, -1, :] = 0.0
    return out


class _WgpuRuntime:
    """Lazy WGPU device (or borrowed external device) and compiled compute pipelines."""

    def __init__(
        self,
        *,
        device: Any = None,
        lock: threading.Lock | None = None,
    ) -> None:
        self._lock = lock if lock is not None else threading.Lock()
        self._owns_device = device is None
        self._init_done = False
        self.available = False
        self.reason = ""
        self._wgpu: Any = None
        self.device: Any = device
        self._pipe_emulsion: Any = None
        self._bgl_emulsion: Any = None
        self._pipe_lut: Any = None
        self._bgl_lut: Any = None
        self._buf_cache: dict[str, tuple[Any, np.ndarray]] = {}

    def ensure_ready(self) -> bool:
        if self._init_done:
            return self.available
        with self._lock:
            if self._init_done:
                return self.available
            try:
                import wgpu  # noqa: PLC0415

                if self._owns_device:
                    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
                    if adapter is None:
                        self.reason = "No WGPU adapter available"
                        self._init_done = True
                        return False
                    device = adapter.request_device_sync()
                else:
                    device = self.device
                    if device is None:
                        self.reason = "External WGPU device is None"
                        self._init_done = True
                        return False
                wgsl = _SHADER_PATH.read_text(encoding="utf-8")
                module = device.create_shader_module(code=wgsl)

                bgl_emulsion = device.create_bind_group_layout(
                    entries=[
                        {
                            "binding": 0,
                            "visibility": wgpu.ShaderStage.COMPUTE,
                            "buffer": {"type": wgpu.BufferBindingType.uniform},
                        },
                        {
                            "binding": 1,
                            "visibility": wgpu.ShaderStage.COMPUTE,
                            "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                        },
                        {
                            "binding": 2,
                            "visibility": wgpu.ShaderStage.COMPUTE,
                            "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                        },
                        {
                            "binding": 3,
                            "visibility": wgpu.ShaderStage.COMPUTE,
                            "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                        },
                        {
                            "binding": 4,
                            "visibility": wgpu.ShaderStage.COMPUTE,
                            "buffer": {"type": wgpu.BufferBindingType.storage},
                        },
                    ]
                )
                pl_emulsion = device.create_pipeline_layout(bind_group_layouts=[bgl_emulsion])
                pipe_emulsion = device.create_compute_pipeline(
                    layout=pl_emulsion,
                    compute={"module": module, "entry_point": "emulsion_forward"},
                )

                bgl_lut = device.create_bind_group_layout(
                    entries=[
                        {
                            "binding": 0,
                            "visibility": wgpu.ShaderStage.COMPUTE,
                            "buffer": {"type": wgpu.BufferBindingType.uniform},
                        },
                        {
                            "binding": 1,
                            "visibility": wgpu.ShaderStage.COMPUTE,
                            "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                        },
                        {
                            "binding": 2,
                            "visibility": wgpu.ShaderStage.COMPUTE,
                            "buffer": {"type": wgpu.BufferBindingType.read_only_storage},
                        },
                        {
                            "binding": 3,
                            "visibility": wgpu.ShaderStage.COMPUTE,
                            "buffer": {"type": wgpu.BufferBindingType.storage},
                        },
                    ]
                )
                pl_lut = device.create_pipeline_layout(bind_group_layouts=[bgl_lut])
                pipe_lut = device.create_compute_pipeline(
                    layout=pl_lut,
                    compute={"module": module, "entry_point": "apply_lut3d"},
                )

                self._wgpu = wgpu
                self.device = device
                self._bgl_emulsion = bgl_emulsion
                self._pipe_emulsion = pipe_emulsion
                self._bgl_lut = bgl_lut
                self._pipe_lut = pipe_lut
                self.available = True
            except Exception as exc:  # pragma: no cover - environment-dependent
                self.reason = str(exc)
                self.available = False
            self._init_done = True
            return self.available

    def upload_static(self, key: str, data: np.ndarray) -> Any:
        wgpu = self._wgpu
        cached = self._buf_cache.get(key)
        if cached is not None:
            cached_buf, cached_arr = cached
            if cached_arr is data or (
                cached_arr.shape == data.shape and np.array_equal(cached_arr, data)
            ):
                return cached_buf
            try:
                cached_buf.destroy()
            except Exception:
                pass
            self._buf_cache.pop(key, None)
        raw = np.ascontiguousarray(data, dtype=np.float32)
        if raw.flags.writeable:
            raw = raw.copy()
            raw.setflags(write=False)
        buf = self.device.create_buffer_with_data(
            data=raw,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST,
        )
        self._buf_cache[key] = (buf, raw)
        return buf

    def clear_caches(self, *, _locked: bool = False) -> None:
        def _clear() -> None:
            for buf, _ in self._buf_cache.values():
                try:
                    buf.destroy()
                except Exception:
                    pass
            self._buf_cache.clear()

        if _locked:
            _clear()
        else:
            with self._lock:
                _clear()

    @staticmethod
    def _dispatch_dims(n_items: int) -> tuple[int, int]:
        groups = (n_items + WORKGROUP_SIZE - 1) // WORKGROUP_SIZE
        gx = min(groups, DISPATCH_X_GROUPS)
        gy = (groups + DISPATCH_X_GROUPS - 1) // DISPATCH_X_GROUPS
        return gx, gy

    def run_emulsion(
        self,
        flat_rgb: np.ndarray,
        tables_f32: np.ndarray,
        jh_coeffs_f32: np.ndarray,
        uniform_bytes: bytes,
        cache_tag: str,
    ) -> np.ndarray:
        with self._lock:
            wgpu = self._wgpu
            dev = self.device
            n_pix = flat_rgb.shape[0]
            src = np.ascontiguousarray(flat_rgb, dtype=np.float32)
            n_bytes = max(src.nbytes, 16)
            buf_u = buf_in = buf_out = None
            try:
                buf_u = dev.create_buffer_with_data(
                    data=uniform_bytes,
                    usage=wgpu.BufferUsage.UNIFORM,
                )
                buf_tables = self.upload_static(f"tables:{cache_tag}", tables_f32)
                buf_jh = self.upload_static(f"jh:{cache_tag}", jh_coeffs_f32)
                buf_in = dev.create_buffer_with_data(
                    data=src,
                    usage=wgpu.BufferUsage.STORAGE,
                )
                buf_out = dev.create_buffer(
                    size=n_bytes,
                    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
                )
                bg = dev.create_bind_group(
                    layout=self._bgl_emulsion,
                    entries=[
                        {"binding": 0, "resource": {"buffer": buf_u}},
                        {"binding": 1, "resource": {"buffer": buf_tables}},
                        {"binding": 2, "resource": {"buffer": buf_jh}},
                        {"binding": 3, "resource": {"buffer": buf_in}},
                        {"binding": 4, "resource": {"buffer": buf_out}},
                    ],
                )
                gx, gy = self._dispatch_dims(n_pix)
                enc = dev.create_command_encoder()
                cp = enc.begin_compute_pass()
                cp.set_pipeline(self._pipe_emulsion)
                cp.set_bind_group(0, bg)
                cp.dispatch_workgroups(gx, gy, 1)
                cp.end()
                dev.queue.submit([enc.finish()])
                raw = dev.queue.read_buffer(buf_out, size=src.nbytes)
                return np.frombuffer(raw, dtype=np.float32).reshape(n_pix, 3).copy()
            finally:
                for b in (buf_u, buf_in, buf_out):
                    if b is not None:
                        try:
                            b.destroy()
                        except Exception:
                            pass

    def run_lut3d(
        self,
        flat_rgb: np.ndarray,
        lut3d_f32: np.ndarray,
        uniform_bytes: bytes,
    ) -> np.ndarray:
        with self._lock:
            wgpu = self._wgpu
            dev = self.device
            n_pix = flat_rgb.shape[0]
            src = np.ascontiguousarray(flat_rgb, dtype=np.float32)
            n_bytes = max(src.nbytes, 16)
            buf_u = buf_lut = buf_in = buf_out = None
            try:
                buf_u = dev.create_buffer_with_data(
                    data=uniform_bytes,
                    usage=wgpu.BufferUsage.UNIFORM,
                )
                buf_lut = dev.create_buffer_with_data(
                    data=np.ascontiguousarray(lut3d_f32, dtype=np.float32),
                    usage=wgpu.BufferUsage.STORAGE,
                )
                buf_in = dev.create_buffer_with_data(
                    data=src,
                    usage=wgpu.BufferUsage.STORAGE,
                )
                buf_out = dev.create_buffer(
                    size=n_bytes,
                    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC,
                )
                bg = dev.create_bind_group(
                    layout=self._bgl_lut,
                    entries=[
                        {"binding": 0, "resource": {"buffer": buf_u}},
                        {"binding": 1, "resource": {"buffer": buf_lut}},
                        {"binding": 2, "resource": {"buffer": buf_in}},
                        {"binding": 3, "resource": {"buffer": buf_out}},
                    ],
                )
                gx, gy = self._dispatch_dims(n_pix)
                enc = dev.create_command_encoder()
                cp = enc.begin_compute_pass()
                cp.set_pipeline(self._pipe_lut)
                cp.set_bind_group(0, bg)
                cp.dispatch_workgroups(gx, gy, 1)
                cp.end()
                dev.queue.submit([enc.finish()])
                raw = dev.queue.read_buffer(buf_out, size=src.nbytes)
                return np.frombuffer(raw, dtype=np.float32).reshape(n_pix, 3).copy()
            finally:
                for b in (buf_u, buf_lut, buf_in, buf_out):
                    if b is not None:
                        try:
                            b.destroy()
                        except Exception:
                            pass


_WGPU = _WgpuRuntime()
_EXTERNAL_WGPU_LOCK = threading.Lock()
_EXTERNAL_WGPU_CACHE: weakref.WeakKeyDictionary[Any, _WgpuRuntime] = weakref.WeakKeyDictionary()


def clear_wgpu_caches(wgpu_backend: Any | None = None, *, _locked: bool = False) -> None:
    """Destroy cached static WGPU buffers for wgpu_backend (or default _WGPU if None)."""
    if wgpu_backend is None:
        _WGPU.clear_caches(_locked=_locked)
        return
    dev = getattr(wgpu_backend, "_device", None)
    if dev is None:
        return
    with _EXTERNAL_WGPU_LOCK:
        rt = _EXTERNAL_WGPU_CACHE.pop(dev, None)
    if rt is not None:
        rt.clear_caches(_locked=_locked)


def _get_wgpu_runtime(wgpu_backend: Any | None = None) -> _WgpuRuntime:
    """Return a cached _WgpuRuntime bound to an external backend's device, or _WGPU."""
    if wgpu_backend is None:
        return _WGPU
    dev = getattr(wgpu_backend, "_device", None)
    if dev is None:
        return _WGPU
    with _EXTERNAL_WGPU_LOCK:
        rt = _EXTERNAL_WGPU_CACHE.get(dev)
        if rt is None:
            lock = getattr(wgpu_backend, "_lock", None)
            rt = _WgpuRuntime(device=dev, lock=lock)
            _EXTERNAL_WGPU_CACHE[dev] = rt
        return rt


_MODEL_CACHE: dict[tuple[Any, ...], EmulsionModel] = {}
_MODEL_CACHE_LOCK = threading.Lock()


class EmulsionModel:
    """Photochemical spectral film + RA-4 paper / print-film / scanner simulation model."""

    def __init__(
        self,
        stock_name: str = "default_negative",
        *,
        datasheets_dir: Path | str | None = None,
        jh_res: int = 33,
        process: ProcessMode | None = None,
        curves_name: str | None = None,
        ssf_fallback: str | None = None,
        bw_config: BwConfig | dict[str, Any] | None = None,
    ) -> None:
        self.stock_name = stock_name
        self.datasheets_dir = Path(datasheets_dir) if datasheets_dir is not None else DEFAULT_DATASHEETS_DIR
        self.jh_res = int(jh_res)
        self.curves_name = curves_name
        self.ssf_fallback = ssf_fallback
        self.bw_config: BwConfig | None = (
            bw_config
            if isinstance(bw_config, BwConfig)
            else (BwConfig(**bw_config) if isinstance(bw_config, dict) else None)
        )

        # Auto-detect process mode when not explicitly supplied.
        if process is not None:
            if process not in _PROCESS_TO_INT:
                valid = ", ".join(sorted(_PROCESS_TO_INT))
                raise ValueError(f"Unknown process {process!r}; expected one of: {valid}")
            self.process: ProcessMode = process
        elif self.bw_config is not None or stock_name.lower().startswith("bw"):
            self.process = "bw_panchromatic"
        else:
            self.process = "c41_negative"
        self.process_mode: int = _PROCESS_TO_INT[self.process]

        # Default B&W config if process == bw_panchromatic.
        if self.process == "bw_panchromatic":
            self._init_bw(self.bw_config or BwConfig())
            return

        # Load official CIE 1931 2-deg CMFs and CIE 15 D65.
        cmf_json = self._load_json("standards/CIE1931_2deg_CMFs.json")
        self.cmf = np.stack(
            [
                np.interp(WL_GRID, cmf_json["wavelength_nm"], cmf_json["x_bar"]),
                np.interp(WL_GRID, cmf_json["wavelength_nm"], cmf_json["y_bar"]),
                np.interp(WL_GRID, cmf_json["wavelength_nm"], cmf_json["z_bar"]),
            ],
            axis=0,
        )
        self.d65 = _CIE_D65_5NM.copy()
        K_d65 = 1.0 / float(np.sum(self.cmf[1] * self.d65 * WL_WEIGHTS))
        self.E_d65 = self.cmf * (self.d65 * WL_WEIGHTS * K_d65)[None, :]
        self.xyz_w_d65 = self.E_d65 @ np.ones(N_WL, dtype=np.float64)
        self.enlarger_spd = _planckian_spd(WL_GRID, 3200.0)

        # ISO 5-3 Status M & Status A responsivities (truncated to 400..700 nm to match dye data).
        sm_json = self._load_json("standards/StatusM_ISO5-3.json")
        sa_json = self._load_json("standards/StatusA_ISO5-3.json")
        self.status_m = self._load_status_resp(sm_json)
        self.status_a = self._load_status_resp(sa_json)

        # Solve Jakob-Hanika 2D-face sigmoid-polynomial table for Rec.2020.
        self.jh_coeffs_f32 = _solve_jh_table(self.E_d65, self.xyz_w_d65, res=self.jh_res)
        self.jh_coeffs_f32.setflags(write=False)

        # Resolve curves JSON via optional offline bench alias map.
        curves_aliases, ssf_fallbacks = _get_offline_stock_maps()
        c_name = curves_name or curves_aliases.get(stock_name, stock_name)
        curves_json = self._load_json(f"films/{c_name}_datasheet_curves.json")

        # Upgrade auto-detection if datasheet contains Status A curves.
        if process is None and "statusA_density" in curves_json.get("char_curves", {}):
            self.process = "e6_reversal"
            self.process_mode = _PROCESS_TO_INT[self.process]

        dye_json = self._load_json(f"films/{stock_name}_dye_density.json")
        ssf_path = self.datasheets_dir / f"films/{stock_name}_spectral_sensitivity.json"
        if ssf_path.exists():
            ssf_json = json.loads(ssf_path.read_text(encoding="utf-8"))
            self.ssf_source = stock_name
        else:
            fb = ssf_fallback or ssf_fallbacks.get(stock_name)
            if fb is None:
                raise FileNotFoundError(
                    f"Missing spectral sensitivity for {stock_name!r} and no ssf_fallback specified"
                )
            ssf_json = self._load_json(f"films/{fb}_spectral_sensitivity.json")
            self.ssf_source = f"{fb} (fallback)"

        # Negative/reversal spectral sensitivity (rows = R/cyan, G/magenta, B/yellow).
        wl_ssf = ssf_json["wavelength_nm"]
        neg_ssf_raw = np.stack(
            [_interp_ssf_with_nulls(wl_ssf, ssf_json["log_sensitivity"][ly]) for ly in _LAYER_NAMES],
            axis=0,
        )
        sens_d65 = neg_ssf_raw * (self.d65 * WL_WEIGHTS)[None, :]
        self.neg_sens_d65_norm = sens_d65 / np.maximum(sens_d65.sum(axis=1, keepdims=True), 1e-12)

        # Spectral dye curves (interpolating across any leading/trailing nulls).
        wl_d = dye_json["shared_full_curves"]["wavelength_nm"]
        self.neg_dyes = np.stack(
            [
                _interp_with_nulls(wl_d, dye_json["shared_full_curves"][ly])[0]
                for ly in _LAYER_NAMES
            ],
            axis=0,
        )

        if self.process_mode == 1:
            self._init_reversal(curves_json)
        else:
            self._init_negative(curves_json, dye_json)

    def _init_negative(self, curves_json: dict[str, Any], dye_json: dict[str, Any]) -> None:
        # Orange mask (dmin) and midscale_neutral: check curves_json["spectral"] first, else dye_json.
        if "spectral" in curves_json:
            wl_c = curves_json["spectral"]["wavelength_nm"]
            self.neg_dmin, _ = _interp_with_nulls(wl_c, curves_json["spectral"]["dmin"])
            self.neg_mid_target, mid_mask = _interp_with_nulls(wl_c, curves_json["spectral"]["midscale_neutral"])
        else:
            dmin_obj = dye_json["minimum_density"]
            mid_obj = dye_json["midscale_neutral"]
            self.neg_dmin, _ = _interp_with_nulls(dmin_obj["wavelength_nm"], dmin_obj["density"])
            self.neg_mid_target, mid_mask = _interp_with_nulls(mid_obj["wavelength_nm"], mid_obj["density"])

        # Midscale dye amounts: prefer fit_audit.amplitude_in_grid if present, else LSQ on valid support.
        amp_grid = dye_json.get("fit_audit", {}).get("amplitude_in_grid")
        if isinstance(amp_grid, dict) and all(ly in amp_grid for ly in _LAYER_NAMES):
            self.cmy_mid = np.array([float(amp_grid[ly]) for ly in _LAYER_NAMES], dtype=np.float64)
        else:
            fit_mask = mid_mask if np.count_nonzero(mid_mask) >= 10 else np.ones(N_WL, dtype=bool)
            cmy_ls, *_ = np.linalg.lstsq(
                self.neg_dyes[:, fit_mask].T,
                self.neg_mid_target[fit_mask] - self.neg_dmin[fit_mask],
                rcond=None,
            )
            self.cmy_mid = np.maximum(cmy_ls, 0.0)
        self.neg_mid_recon = self.neg_dmin + self.cmy_mid @ self.neg_dyes
        eval_mask = mid_mask if np.count_nonzero(mid_mask) >= 10 else np.ones(N_WL, dtype=bool)
        diff_mid = self.neg_mid_recon[eval_mask] - self.neg_mid_target[eval_mask]
        self.midscale_rmse = float(np.sqrt(np.mean(diff_mid ** 2)))
        self.midscale_max_abs = float(np.max(np.abs(diff_mid)))

        # Negative H&D characteristic curves (monotonic PCHIP resampled to uniform 512 LUT).
        cc = curves_json["char_curves"]
        log_h_all = np.asarray(cc["log_exposure"], dtype=np.float64)
        dens_dict = cc.get("statusM_density") or cc["density"]
        cc_dmin = cc.get("dmin") if isinstance(cc.get("dmin"), dict) else None

        self.neg_hd_min = float(log_h_all[0] - 1.5)
        self.neg_hd_max = float(log_h_all[-1] + 2.5)
        self.neg_hd_inv_step = (HD_LUT_SIZE - 1) / (self.neg_hd_max - self.neg_hd_min)
        neg_hd_rows = []
        dmin_char = []
        D_mid_target = _status_density_rgb(self.neg_mid_recon if not np.all(mid_mask) else self.neg_mid_target, self.status_m)
        logH_mid = []
        for ch_key, sm_val in zip(_CHAR_KEYS, D_mid_target):
            raw_list = dens_dict[ch_key]
            valid = [i for i, v in enumerate(raw_list) if v is not None]
            lh_v = log_h_all[valid]
            d_raw = np.array([float(raw_list[i]) for i in valid], dtype=np.float64)
            d_mono = _monotonize_curve(d_raw)
            lut = _build_hd_lut(lh_v, d_mono, self.neg_hd_min, self.neg_hd_max, shoulder_headroom=0.35)
            neg_hd_rows.append(lut)
            dmin_char.append(float(cc_dmin[ch_key]) if cc_dmin and ch_key in cc_dmin else float(d_mono[0]))
            # Anchor 0.18 mid-gray to where characteristic curve hits StatusM(midscale_neutral).
            lh_m = float(np.interp(sm_val, d_mono, lh_v))
            logH_mid.append(lh_m)
        self.neg_hd_lut = np.stack(neg_hd_rows, axis=0)
        self.dmin_char = np.array(dmin_char, dtype=np.float64)
        self.logH_mid = np.array(logH_mid, dtype=np.float64)
        self.D_mid_status_m = D_mid_target
        self.D_mid_rel = np.maximum(D_mid_target - self.dmin_char, 1e-6)
        self.D_scan_mid = _status_density_rgb(self.neg_mid_recon, self.status_m)

        # Calibrate Status M delta -> negative dye stack matrix so midscale matches cmy_mid.
        M_sm_jac = _status_jacobian(self.neg_dmin, self.neg_dyes, self.cmy_mid, self.status_m)
        K_sm_raw = np.linalg.inv(M_sm_jac)
        cmy_from_mid = K_sm_raw @ self.D_mid_rel
        # Small diagonal correction handles broadband nonlinearity + PDF dmin offset.
        scale_fix = self.cmy_mid / np.maximum(cmy_from_mid, 1e-6)
        self.K_sm_to_cmy = scale_fix[:, None] * K_sm_raw

        # Pure scanner Jacobian d(D_scan)/d(logE_scene) at 0.18 neutral gray -> reference.
        self.M_scan_to_logE = self._calibrate_scanner_matrix()

        # Calibrated scanner inversion path.
        (
            self.scan_inv_hd_lut,
            self.scan_d_lo,
            self.scan_d_inv,
            self.scan_e_blk,
            self.M_scan_color,
        ) = self._calibrate_scanner_profile()

        # Precompute negative midscale spectral transmittance.
        self.T_neg_mid = _safe_pow10(-self.neg_mid_recon)

        # Preload and auto-calibrate all supported papers / print films.
        self.papers: dict[str, _PaperData] = {}
        for pname in _get_offline_paper_map():
            self.papers[pname] = self._load_paper(pname)
        self._default_paper_key = next(iter(self.papers))

    def _init_reversal(self, curves_json: dict[str, Any]) -> None:
        """Initialize E-6 positive reversal transparency (Status A, D65 light-table view)."""
        cc = curves_json["char_curves"]
        log_h_all = np.asarray(cc["log_exposure"], dtype=np.float64)
        dens_dict = cc["statusA_density"]
        self.neg_hd_min = float(log_h_all[0] - 1.5)
        self.neg_hd_max = float(log_h_all[-1] + 2.5)
        self.neg_hd_inv_step = (HD_LUT_SIZE - 1) / (self.neg_hd_max - self.neg_hd_min)

        target_D_mid = -math.log10(0.18)  # 0.74473 D -> Y=0.18 transmittance
        neg_hd_rows = []
        dmin_char = []
        logH_mid = []
        for ch_key in _CHAR_KEYS:
            raw_list = dens_dict[ch_key]
            valid = [i for i, v in enumerate(raw_list) if v is not None]
            lh_v = log_h_all[valid]
            d_raw = np.array([float(raw_list[i]) for i in valid], dtype=np.float64)
            d_dec = _monotonize_decreasing(d_raw)
            lut = _build_reversal_hd_lut(lh_v, d_dec, self.neg_hd_min, self.neg_hd_max)
            neg_hd_rows.append(lut)
            dmin_char.append(float(d_dec[-1]))
            # Invert decreasing curve (reverse so density is ascending for np.interp).
            lh_m = float(np.interp(target_D_mid, d_dec[::-1], lh_v[::-1]))
            logH_mid.append(lh_m)
        self.neg_hd_lut = np.stack(neg_hd_rows, axis=0)
        self.dmin_char = np.array(dmin_char, dtype=np.float64)
        self.logH_mid = np.array(logH_mid, dtype=np.float64)

        # Smooth slide base/fog spectrum matching Status A D-min.
        mean_dmin = float(np.mean(self.dmin_char))
        sa_sum = self.status_a.sum(axis=0)
        d_base_tau = (self.dmin_char @ self.status_a + 1e-3 * mean_dmin) / (sa_sum + 1e-3)
        for _ in range(4):
            cur = _status_density_rgb(d_base_tau, self.status_a)
            d_base_tau = np.clip(
                d_base_tau + ((self.dmin_char - cur) @ self.status_a) / (sa_sum + 1e-3),
                0.0,
                1.0,
            )
        self.neg_dmin = d_base_tau
        T_base = _safe_pow10(-d_base_tau)

        # Normalize viewing matrix so slide D-min (clear film) yields Y = 1.0.
        Y_base = float(self.E_d65[1] @ T_base)
        view_E = self.E_d65 / max(Y_base, 1e-12)
        target_xyz_mid = 0.18 * (self.xyz_w_d65 / max(self.xyz_w_d65[1], 1e-12))

        # Solve neutral mid-gray dye amounts under D65 viewing.
        mid_guess = np.full(3, 0.75, dtype=np.float64)
        def _res_rev(cmy_x: np.ndarray) -> np.ndarray:
            t_s = _safe_pow10(-(d_base_tau + np.maximum(cmy_x, 0.0) @ self.neg_dyes))
            return view_E @ t_s - target_xyz_mid

        sol = root(_res_rev, mid_guess, method="hybr")
        self.cmy_mid = np.maximum(sol.x, 0.01)
        self.neg_mid_recon = d_base_tau + self.cmy_mid @ self.neg_dyes
        self.neg_mid_target = self.neg_mid_recon.copy()
        self.midscale_rmse = 0.0
        self.midscale_max_abs = 0.0

        # Exact Status A Jacobian around mid-gray so dD_pos -> exact slide dye amounts.
        M_sa = _status_jacobian(d_base_tau, self.neg_dyes, self.cmy_mid, self.status_a)
        K_sa_raw = np.linalg.inv(M_sa)
        dD_mid_actual = _status_density_rgb(self.neg_mid_recon, self.status_a) - _status_density_rgb(d_base_tau, self.status_a)
        cmy_check = K_sa_raw @ np.maximum(dD_mid_actual, 1e-6)
        scale_fix = self.cmy_mid / np.maximum(cmy_check, 1e-6)
        self.K_sm_to_cmy = scale_fix[:, None] * K_sa_raw

        # Anchor logH_mid at the exact solved Status A mid-gray density per channel.
        D_mid_actual = _status_density_rgb(self.neg_mid_recon, self.status_a)
        for ch_idx, ch_key in enumerate(_CHAR_KEYS):
            raw_list = dens_dict[ch_key]
            valid = [i for i, v in enumerate(raw_list) if v is not None]
            lh_v = log_h_all[valid]
            d_dec = _monotonize_decreasing(np.array([float(raw_list[i]) for i in valid], dtype=np.float64))
            self.logH_mid[ch_idx] = float(np.interp(D_mid_actual[ch_idx], d_dec[::-1], lh_v[::-1]))
        self.D_mid_status_m = D_mid_actual
        self.D_mid_rel = np.maximum(D_mid_actual - self.dmin_char, 1e-6)
        self.D_scan_mid = D_mid_actual.copy()
        self.M_scan_to_logE = np.eye(3, dtype=np.float64)
        self.scan_inv_hd_lut = np.zeros((3, HD_LUT_SIZE), dtype=np.float64)
        self.scan_d_lo = np.zeros(3, dtype=np.float64)
        self.scan_d_inv = np.ones(3, dtype=np.float64)
        self.scan_e_blk = np.zeros(3, dtype=np.float64)
        self.M_scan_color = np.eye(3, dtype=np.float64)
        self.T_neg_mid = _safe_pow10(-self.neg_mid_recon)

        # Measure black pedestal (D-max) at scene black rgb=0 for clean shadow floor.
        D_blk = self._sample_hd_cpu(
            self.neg_hd_lut,
            np.full((1, 3), self.neg_hd_min, dtype=np.float64),
            self.neg_hd_min,
            self.neg_hd_inv_step,
        )[0]
        dD_blk = np.maximum(D_blk - self.dmin_char, 0.0)
        cmy_blk = np.maximum(self.K_sm_to_cmy @ dD_blk, 0.0)
        T_blk = _safe_pow10(-(d_base_tau + cmy_blk @ self.neg_dyes))
        xyz_blk = view_E @ T_blk
        blk_lin = np.clip(_gamut_rolloff(xyz_blk @ M_XYZ_TO_SRGB.T), 0.0, 0.25)

        R_mid = _safe_pow10(-self.neg_mid_recon)
        mid_lab_arr = _xyz_to_lab_d65(view_E @ R_mid, self.xyz_w_d65)
        mid_lab = (float(mid_lab_arr[0]), float(mid_lab_arr[1]), float(mid_lab_arr[2]))

        tables = np.zeros(_TABLES_TOTAL, dtype=np.float32)
        tables[_OFF_NEG_SENS : _OFF_NEG_SENS + 183] = self.neg_sens_d65_norm.reshape(-1).astype(np.float32)
        tables[_OFF_NEG_DMIN : _OFF_NEG_DMIN + 61] = self.neg_dmin.astype(np.float32)
        tables[_OFF_NEG_DYES : _OFF_NEG_DYES + 183] = self.neg_dyes.reshape(-1).astype(np.float32)
        tables[_OFF_VIEW_E : _OFF_VIEW_E + 183] = view_E.reshape(-1).astype(np.float32)
        tables[_OFF_STATUSM : _OFF_STATUSM + 183] = self.status_a.reshape(-1).astype(np.float32)
        tables[_OFF_LOGH_MID : _OFF_LOGH_MID + 3] = self.logH_mid.astype(np.float32)
        tables[_OFF_DMIN_CHAR : _OFF_DMIN_CHAR + 3] = self.dmin_char.astype(np.float32)
        tables[_OFF_D_MID_REL : _OFF_D_MID_REL + 3] = self.D_mid_rel.astype(np.float32)
        tables[_OFF_K_SM_TO_CMY : _OFF_K_SM_TO_CMY + 9] = self.K_sm_to_cmy.reshape(-1).astype(np.float32)
        tables[_OFF_M_XYZ_TO_SRGB : _OFF_M_XYZ_TO_SRGB + 9] = M_XYZ_TO_SRGB.reshape(-1).astype(np.float32)
        tables[_OFF_T_WL : _OFF_T_WL + 61] = T_WL.astype(np.float32)
        tables[_OFF_NEG_HD : _OFF_NEG_HD + 3 * HD_LUT_SIZE] = self.neg_hd_lut.reshape(-1).astype(np.float32)
        tables[_OFF_PRINT_BLK_LIN : _OFF_PRINT_BLK_LIN + 3] = blk_lin.astype(np.float32)
        tables.setflags(write=False)

        dummy_paper = _PaperData(
            name="direct_slide",
            hd_source=self.stock_name,
            sens_lamp_cc=np.zeros((3, N_WL), dtype=np.float64),
            base_refl=np.ones(N_WL, dtype=np.float64),
            dyes=self.neg_dyes,
            view_E=view_E,
            logE_p_mid=np.zeros(3, dtype=np.float64),
            dmin_paper=self.dmin_char,
            K_sa_to_pdye=self.K_sm_to_cmy,
            print_blk_lin=blk_lin,
            hd_min=self.neg_hd_min,
            hd_max=self.neg_hd_max,
            hd_inv_step=self.neg_hd_inv_step,
            hd_lut=self.neg_hd_lut,
            cc_gains=np.ones(3, dtype=np.float64),
            mid_lab=mid_lab,
            tables_f32=tables,
        )
        self.papers = {"direct_slide": dummy_paper}
        self._default_paper_key = "direct_slide"

    def _init_bw(self, cfg: BwConfig) -> None:
        """Initialize panchromatic B&W silver-halide emulsion (no datasheets needed)."""
        mw = np.maximum(np.asarray(cfg.mono_weights, dtype=np.float64), 0.0)
        mw_sum = float(mw.sum())
        self.bw_mono_weights = (mw / mw_sum) if mw_sum > 1e-12 else np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
        self.bw_tint = np.maximum(np.asarray(cfg.tint_rgb, dtype=np.float64), 0.0)
        self.bw_config = cfg
        self.ssf_source = "panchromatic_weights"

        # Parametric S-curve mapping logH (0.0 = 0.18 mid-gray) -> positive linear reflectance.
        self.neg_hd_min = -4.0
        self.neg_hd_max = 3.5
        self.neg_hd_inv_step = (HD_LUT_SIZE - 1) / (self.neg_hd_max - self.neg_hd_min)
        lh = np.linspace(self.neg_hd_min, self.neg_hd_max, HD_LUT_SIZE, dtype=np.float64)
        gamma = max(float(cfg.gamma), 0.05)
        e_in = 0.18 * np.power(10.0, lh)
        toe_lin = max(float(cfg.toe_softness), 0.0) * 0.02
        # Soft silver-halide base toe (keeps shadows deep without crushing to NaN).
        y_toe = np.maximum(np.sqrt(e_in * e_in + toe_lin * toe_lin) - toe_lin, 0.0)
        y_toe_0 = max(math.sqrt(0.18 * 0.18 + toe_lin * toe_lin) - toe_lin, 1e-6)
        # Power-law gamma anchored at exact 0.18 -> 0.18.
        y_lin = 0.18 * np.power(np.maximum(y_toe / y_toe_0, 0.0), gamma)
        # C1-smooth tanh highlight shoulder: maps SDR white cleanly to sRGB ~0.95-0.98
        # and rolls HDR superwhites smoothly toward 1.0.
        knee = float(np.clip(cfg.shoulder_knee, 0.25, 0.92))
        span = 1.0 - knee
        dx = np.maximum(y_lin - knee, 0.0)
        y_pos = np.where(y_lin > knee, knee + span * np.tanh(dx / span), y_lin)
        y_pos = np.maximum.accumulate(np.clip(y_pos, 0.0, 1.0))

        self.neg_hd_lut = np.repeat(y_pos[None, :], 3, axis=0)
        self.logH_mid = np.zeros(3, dtype=np.float64)
        self.dmin_char = np.full(3, float(cfg.dmin), dtype=np.float64)
        self.D_mid_rel = np.full(3, 0.18, dtype=np.float64)
        self.D_mid_status_m = np.full(3, -math.log10(0.18), dtype=np.float64)
        self.D_scan_mid = self.D_mid_status_m.copy()
        self.cmy_mid = np.zeros(3, dtype=np.float64)
        self.neg_dmin = np.zeros(N_WL, dtype=np.float64)
        self.neg_dyes = np.zeros((3, N_WL), dtype=np.float64)
        self.neg_sens_d65_norm = np.zeros((3, N_WL), dtype=np.float64)
        self.neg_mid_recon = np.zeros(N_WL, dtype=np.float64)
        self.neg_mid_target = np.zeros(N_WL, dtype=np.float64)
        self.midscale_rmse = 0.0
        self.midscale_max_abs = 0.0
        self.K_sm_to_cmy = np.eye(3, dtype=np.float64)
        self.M_scan_to_logE = np.eye(3, dtype=np.float64)
        self.scan_inv_hd_lut = np.zeros((3, HD_LUT_SIZE), dtype=np.float64)
        self.scan_d_lo = np.zeros(3, dtype=np.float64)
        self.scan_d_inv = np.ones(3, dtype=np.float64)
        self.scan_e_blk = np.zeros(3, dtype=np.float64)
        self.M_scan_color = np.eye(3, dtype=np.float64)
        self.T_neg_mid = np.ones(N_WL, dtype=np.float64)
        self.jh_coeffs_f32 = np.zeros((3, self.jh_res, self.jh_res, 4), dtype=np.float32)
        self.jh_coeffs_f32.setflags(write=False)

        tables = np.zeros(_TABLES_TOTAL, dtype=np.float32)
        tables[_OFF_LOGH_MID : _OFF_LOGH_MID + 3] = 0.0
        tables[_OFF_NEG_HD : _OFF_NEG_HD + 3 * HD_LUT_SIZE] = self.neg_hd_lut.reshape(-1).astype(np.float32)
        tables.setflags(write=False)

        dummy_paper = _PaperData(
            name="bw_silver",
            hd_source="parametric_bw",
            sens_lamp_cc=np.zeros((3, N_WL), dtype=np.float64),
            base_refl=np.ones(N_WL, dtype=np.float64),
            dyes=np.zeros((3, N_WL), dtype=np.float64),
            view_E=np.zeros((3, N_WL), dtype=np.float64),
            logE_p_mid=np.zeros(3, dtype=np.float64),
            dmin_paper=np.zeros(3, dtype=np.float64),
            K_sa_to_pdye=np.eye(3, dtype=np.float64),
            print_blk_lin=np.zeros(3, dtype=np.float64),
            hd_min=self.neg_hd_min,
            hd_max=self.neg_hd_max,
            hd_inv_step=self.neg_hd_inv_step,
            hd_lut=self.neg_hd_lut,
            cc_gains=np.ones(3, dtype=np.float64),
            mid_lab=(49.5, 0.0, 0.0),
            tables_f32=tables,
        )
        self.papers = {"bw_silver": dummy_paper}
        self._default_paper_key = "bw_silver"

    @classmethod
    def from_bw(
        cls,
        stock_name: str = "BW_Panchromatic",
        *,
        bw_config: BwConfig | dict[str, Any] | None = None,
        mono_weights: tuple[float, float, float] = (0.2126, 0.7152, 0.0722),
        gamma: float = 0.65,
        toe_softness: float = 0.25,
        shoulder_knee: float = 0.75,
        dmax: float = 2.40,
        dmin: float = 0.08,
        tint_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> EmulsionModel:
        cfg = (
            bw_config
            if bw_config is not None
            else BwConfig(
                mono_weights=mono_weights,
                gamma=gamma,
                toe_softness=toe_softness,
                shoulder_knee=shoulder_knee,
                dmax=dmax,
                dmin=dmin,
                tint_rgb=tint_rgb,
            )
        )
        return cls(stock_name, process="bw_panchromatic", bw_config=cfg)

    @classmethod
    def from_runtime_optics(
        cls,
        emulsion_id: str,
        *,
        scanner_id: str | None = None,
        process: ProcessMode | None = None,
        bw_config: BwConfig | dict[str, Any] | None = None,
        optics_dir: Path | str | None = None,
    ) -> EmulsionModel:
        """Load a pre-computed brand-free EmulsionModel from ``src/bromidelab/data/optics/``."""
        if process == "bw_panchromatic" or bw_config is not None:
            return cls.from_bw(emulsion_id, bw_config=bw_config)
        odir = Path(optics_dir) if optics_dir is not None else DEFAULT_OPTICS_DIR
        key = ("runtime_optics", str(odir), emulsion_id, scanner_id, process)
        with _MODEL_CACHE_LOCK:
            cached = _MODEL_CACHE.get(key)
            if cached is not None:
                return cached

        std_npz = np.load(odir / "standards.npz")
        em_npz = np.load(odir / "emulsions" / f"{emulsion_id}.npz")

        model = cls.__new__(cls)
        model.stock_name = emulsion_id
        model.datasheets_dir = odir
        model.curves_name = None
        model.ssf_fallback = None
        model.bw_config = None
        pm = int(em_npz["process_mode"])
        if process is not None:
            model.process = process
        else:
            model.process = "e6_reversal" if pm == 1 else "c41_negative"
        model.process_mode = pm
        model.ssf_source = "runtime_optics"

        model.cmf = std_npz["cmf"].astype(np.float64)
        model.d65 = std_npz["d65"].astype(np.float64)
        model.E_d65 = std_npz["E_d65"].astype(np.float64)
        model.xyz_w_d65 = std_npz["xyz_w_d65"].astype(np.float64)
        model.enlarger_spd = std_npz["enlarger_spd"].astype(np.float64)
        model.status_m = std_npz["status_m"].astype(np.float64)
        model.status_a = std_npz["status_a"].astype(np.float64)
        jh = np.ascontiguousarray(std_npz["jh_coeffs_f32"], dtype=np.float32)
        jh.setflags(write=False)
        model.jh_coeffs_f32 = jh
        model.jh_res = int(jh.shape[1])

        model.neg_sens_d65_norm = em_npz["neg_sens_d65_norm"].astype(np.float64)
        model.neg_dyes = em_npz["neg_dyes"].astype(np.float64)
        model.neg_dmin = em_npz["neg_dmin"].astype(np.float64)
        model.neg_mid_target = em_npz["neg_mid_target"].astype(np.float64)
        model.cmy_mid = em_npz["cmy_mid"].astype(np.float64)
        model.neg_mid_recon = em_npz["neg_mid_recon"].astype(np.float64)
        model.midscale_rmse = float(em_npz["midscale_rmse"])
        model.midscale_max_abs = float(em_npz["midscale_max_abs"])
        model.neg_hd_min = float(em_npz["neg_hd_min"])
        model.neg_hd_max = float(em_npz["neg_hd_max"])
        model.neg_hd_inv_step = float(em_npz["neg_hd_inv_step"])
        model.neg_hd_lut = em_npz["neg_hd_lut"].astype(np.float64)
        model.dmin_char = em_npz["dmin_char"].astype(np.float64)
        model.logH_mid = em_npz["logH_mid"].astype(np.float64)
        model.D_mid_status_m = em_npz["D_mid_status_m"].astype(np.float64)
        model.D_mid_rel = em_npz["D_mid_rel"].astype(np.float64)
        model.D_scan_mid = em_npz["D_scan_mid"].astype(np.float64)
        model.K_sm_to_cmy = em_npz["K_sm_to_cmy"].astype(np.float64)
        model.M_scan_to_logE = em_npz["M_scan_to_logE"].astype(np.float64)
        model.scan_inv_hd_lut = em_npz["scan_inv_hd_lut"].astype(np.float64)
        model.scan_d_lo = em_npz["scan_d_lo"].astype(np.float64)
        model.scan_d_inv = em_npz["scan_d_inv"].astype(np.float64)
        model.scan_e_blk = em_npz["scan_e_blk"].astype(np.float64)
        model.M_scan_color = em_npz["M_scan_color"].astype(np.float64)
        model.T_neg_mid = em_npz["T_neg_mid"].astype(np.float64)

        if pm == 1:
            t_arr = np.ascontiguousarray(em_npz["slide_tables_f32"], dtype=np.float32)
            t_arr.setflags(write=False)
            ml = em_npz["slide_mid_lab"]
            dummy = _PaperData(
                name="direct_slide",
                hd_source=emulsion_id,
                sens_lamp_cc=np.zeros((3, N_WL), dtype=np.float64),
                base_refl=np.ones(N_WL, dtype=np.float64),
                dyes=model.neg_dyes,
                view_E=em_npz["slide_view_E"].astype(np.float64),
                logE_p_mid=np.zeros(3, dtype=np.float64),
                dmin_paper=model.dmin_char,
                K_sa_to_pdye=model.K_sm_to_cmy,
                print_blk_lin=em_npz["slide_print_blk_lin"].astype(np.float64),
                hd_min=model.neg_hd_min,
                hd_max=model.neg_hd_max,
                hd_inv_step=model.neg_hd_inv_step,
                hd_lut=model.neg_hd_lut,
                cc_gains=np.ones(3, dtype=np.float64),
                mid_lab=(float(ml[0]), float(ml[1]), float(ml[2])),
                tables_f32=t_arr,
            )
            model.papers = {"direct_slide": dummy}
            model._default_paper_key = "direct_slide"
        else:
            sc_ids = (
                OPTICAL_SCANNER_IDS
                if (scanner_id is None or scanner_id in _SCAN_ONLY_ALIASES)
                else (scanner_id,)
            )
            model.papers = {}
            for sid in sc_ids:
                sc_npz = np.load(odir / "scanners" / f"{sid}.npz")
                model.papers[sid] = model._build_paper_from_npz(sid, sc_npz)
            model._default_paper_key = sc_ids[0]

        with _MODEL_CACHE_LOCK:
            _MODEL_CACHE[key] = model
        return model

    def _build_paper_from_npz(self, scanner_id: str, sc_npz: Any) -> _PaperData:
        paper_sens = sc_npz["paper_sens"].astype(np.float64)
        paper_dyes = sc_npz["paper_dyes"].astype(np.float64)
        hd_lut = sc_npz["hd_lut"].astype(np.float64)
        hd_min = float(sc_npz["hd_min"])
        hd_max = float(sc_npz["hd_max"])
        hd_inv_step = float(sc_npz["hd_inv_step"])
        dmin_arr = sc_npz["dmin_paper"].astype(np.float64)
        base_refl = sc_npz["base_refl"].astype(np.float64)
        view_E = sc_npz["view_E"].astype(np.float64)
        K_sa_to_pdye = sc_npz["K_sa_to_pdye"].astype(np.float64)
        logE_p_mid = sc_npz["logE_p_mid"].astype(np.float64)
        ml = sc_npz["mid_lab"]
        mid_lab = (float(ml[0]), float(ml[1]), float(ml[2]))

        sens_lamp = paper_sens * (self.enlarger_spd * WL_WEIGHTS)[None, :]
        E_p_raw_mid = sens_lamp @ self.T_neg_mid
        cc_gains = np.power(10.0, logE_p_mid) / np.maximum(E_p_raw_mid, 1e-30)
        sens_lamp_cc = sens_lamp * cc_gains[:, None]

        print_blk_lin = self._eval_print_black_lin(
            sens_lamp_cc,
            base_refl,
            paper_dyes,
            view_E,
            dmin_arr,
            K_sa_to_pdye,
            hd_lut,
            hd_min,
            hd_inv_step,
        )

        tables = np.zeros(_TABLES_TOTAL, dtype=np.float32)
        tables[_OFF_NEG_SENS : _OFF_NEG_SENS + 183] = self.neg_sens_d65_norm.reshape(-1).astype(np.float32)
        tables[_OFF_NEG_DMIN : _OFF_NEG_DMIN + 61] = self.neg_dmin.astype(np.float32)
        tables[_OFF_NEG_DYES : _OFF_NEG_DYES + 183] = self.neg_dyes.reshape(-1).astype(np.float32)
        tables[_OFF_PAPER_SENS : _OFF_PAPER_SENS + 183] = sens_lamp_cc.reshape(-1).astype(np.float32)
        tables[_OFF_PAPER_BASE : _OFF_PAPER_BASE + 61] = base_refl.astype(np.float32)
        tables[_OFF_PAPER_DYES : _OFF_PAPER_DYES + 183] = paper_dyes.reshape(-1).astype(np.float32)
        tables[_OFF_VIEW_E : _OFF_VIEW_E + 183] = view_E.reshape(-1).astype(np.float32)
        tables[_OFF_STATUSM : _OFF_STATUSM + 183] = self.status_m.reshape(-1).astype(np.float32)
        tables[_OFF_LOGH_MID : _OFF_LOGH_MID + 3] = self.logH_mid.astype(np.float32)
        tables[_OFF_DMIN_CHAR : _OFF_DMIN_CHAR + 3] = self.dmin_char.astype(np.float32)
        tables[_OFF_D_MID_REL : _OFF_D_MID_REL + 3] = self.D_mid_rel.astype(np.float32)
        tables[_OFF_K_SM_TO_CMY : _OFF_K_SM_TO_CMY + 9] = self.K_sm_to_cmy.reshape(-1).astype(np.float32)
        tables[_OFF_LOGE_P_MID : _OFF_LOGE_P_MID + 3] = logE_p_mid.astype(np.float32)
        tables[_OFF_DMIN_PAPER : _OFF_DMIN_PAPER + 3] = dmin_arr.astype(np.float32)
        tables[_OFF_K_SA_TO_PDYE : _OFF_K_SA_TO_PDYE + 9] = K_sa_to_pdye.reshape(-1).astype(np.float32)
        tables[_OFF_D_SCAN_MID : _OFF_D_SCAN_MID + 3] = self.D_scan_mid.astype(np.float32)
        tables[_OFF_M_SCAN_TO_LOGE : _OFF_M_SCAN_TO_LOGE + 9] = self.M_scan_to_logE.reshape(-1).astype(np.float32)
        tables[_OFF_M_XYZ_TO_SRGB : _OFF_M_XYZ_TO_SRGB + 9] = M_XYZ_TO_SRGB.reshape(-1).astype(np.float32)
        tables[_OFF_T_WL : _OFF_T_WL + 61] = T_WL.astype(np.float32)
        tables[_OFF_NEG_HD : _OFF_NEG_HD + 3 * HD_LUT_SIZE] = self.neg_hd_lut.reshape(-1).astype(np.float32)
        tables[_OFF_PAPER_HD : _OFF_PAPER_HD + 3 * HD_LUT_SIZE] = hd_lut.reshape(-1).astype(np.float32)
        tables[_OFF_SCAN_D_LO : _OFF_SCAN_D_LO + 3] = self.scan_d_lo.astype(np.float32)
        tables[_OFF_SCAN_D_INV : _OFF_SCAN_D_INV + 3] = self.scan_d_inv.astype(np.float32)
        tables[_OFF_SCAN_E_BLK : _OFF_SCAN_E_BLK + 3] = self.scan_e_blk.astype(np.float32)
        tables[_OFF_M_SCAN_COLOR : _OFF_M_SCAN_COLOR + 9] = self.M_scan_color.reshape(-1).astype(np.float32)
        tables[_OFF_PRINT_BLK_LIN : _OFF_PRINT_BLK_LIN + 3] = print_blk_lin.astype(np.float32)
        tables[_OFF_SCAN_INV_HD : _OFF_SCAN_INV_HD + 3 * HD_LUT_SIZE] = self.scan_inv_hd_lut.reshape(-1).astype(np.float32)
        tables.setflags(write=False)

        return _PaperData(
            name=scanner_id,
            hd_source="runtime_optics",
            sens_lamp_cc=sens_lamp_cc,
            base_refl=base_refl,
            dyes=paper_dyes,
            view_E=view_E,
            logE_p_mid=logE_p_mid,
            dmin_paper=dmin_arr,
            K_sa_to_pdye=K_sa_to_pdye,
            print_blk_lin=print_blk_lin,
            hd_min=hd_min,
            hd_max=hd_max,
            hd_inv_step=hd_inv_step,
            hd_lut=hd_lut,
            cc_gains=cc_gains,
            mid_lab=mid_lab,
            tables_f32=tables,
        )

    @classmethod
    def cached(
        cls,
        stock_name: str = "default_negative",
        *,
        datasheets_dir: Path | str | None = None,
        jh_res: int = 33,
        process: ProcessMode | None = None,
        curves_name: str | None = None,
        ssf_fallback: str | None = None,
        bw_config: BwConfig | dict[str, Any] | None = None,
    ) -> EmulsionModel:
        dpath = str(Path(datasheets_dir) if datasheets_dir is not None else DEFAULT_DATASHEETS_DIR)
        bw_key = (
            tuple(sorted(bw_config.items()))
            if isinstance(bw_config, dict)
            else bw_config
        )
        key = (stock_name, dpath, int(jh_res), process, curves_name, ssf_fallback, bw_key)
        with _MODEL_CACHE_LOCK:
            model = _MODEL_CACHE.get(key)
            if model is None:
                model = cls(
                    stock_name,
                    datasheets_dir=dpath,
                    jh_res=jh_res,
                    process=process,
                    curves_name=curves_name,
                    ssf_fallback=ssf_fallback,
                    bw_config=bw_config,
                )
                _MODEL_CACHE[key] = model
            return model

    def _load_json(self, rel_path: str) -> dict[str, Any]:
        path = self.datasheets_dir / rel_path
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _load_status_resp(data: dict[str, Any]) -> np.ndarray:
        wl_s = np.asarray(data["wavelength_nm"], dtype=np.float64)
        rows = []
        for ch in _STD_KEYS:
            r = np.interp(WL_GRID, wl_s, data["responsivity_linear_peak1"][ch], left=0.0, right=0.0)
            r = np.maximum(r, 0.0)
            rows.append(r / max(float(np.sum(r)), 1e-12))
        return np.stack(rows, axis=0)

    def _sample_hd_cpu(
        self,
        hd_lut: np.ndarray,
        x: np.ndarray,
        x_min: float,
        inv_step: float,
    ) -> np.ndarray:
        fmax = float(HD_LUT_SIZE - 1)
        pos = np.clip((x - x_min) * inv_step, 0.0, fmax)
        idx0 = np.minimum(np.floor(pos).astype(np.intp), HD_LUT_SIZE - 2)
        t = pos - idx0
        out = np.empty_like(x)
        for ch in range(3):
            row = hd_lut[ch]
            i0 = idx0[..., ch]
            out[..., ch] = row[i0] * (1.0 - t[..., ch]) + row[i0 + 1] * t[..., ch]
        return out

    def _calibrate_scanner_matrix(self) -> np.ndarray:
        """Compute exact local inverse Jacobian d(logE)/d(D_scan) around 0.18 neutral."""
        J = np.empty((3, 3), dtype=np.float64)
        eps = 1e-3
        for j in range(3):
            dlog = np.zeros(3, dtype=np.float64)
            dlog[j] = eps
            Dp = self._eval_scan_density_neutral_delta(dlog)
            Dm = self._eval_scan_density_neutral_delta(-dlog)
            J[:, j] = (Dp - Dm) / (2.0 * eps)
        return np.linalg.inv(J)

    def _eval_neg_dscan(
        self,
        rgb_2020: np.ndarray,
        *,
        dir_strength: float = 0.25,
        dir_g2r: float = 0.10,
    ) -> np.ndarray:
        """Forward negative pipeline -> broadband Status M scan density."""
        L = self._jh_upsample_batch(rgb_2020)
        E_neg = L @ self.neg_sens_d65_norm.T
        logH = self.logH_mid[None, :] + np.log10(np.maximum(E_neg / 0.18, 1e-7))
        D_neg = self._sample_hd_cpu(self.neg_hd_lut, logH, self.neg_hd_min, self.neg_hd_inv_step)
        D_rel = np.maximum(D_neg - self.dmin_char[None, :], 0.0)
        dD = D_rel - self.D_mid_rel[None, :]
        M_dir = np.array(
            [
                [0.0, 0.35 + dir_g2r, 0.10],
                [0.35, 0.0, 0.35],
                [0.10, 0.35, 0.0],
            ],
            dtype=np.float64,
        )
        D_dir = np.maximum(D_rel - dir_strength * (dD @ M_dir.T), 0.0)
        cmy = np.maximum(D_dir @ self.K_sm_to_cmy.T, 0.0)
        T_neg = _safe_pow10(-(self.neg_dmin[None, :] + cmy @ self.neg_dyes))
        return -np.log10(np.maximum(T_neg @ self.status_m.T, 1e-12))

    def _calibrate_scanner_profile(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build monotonic inverse neutral Status M LUT, black floor, and D65 color matrix."""
        logE_dense = np.linspace(-3.5, 2.0, 2048, dtype=np.float64)
        E_dense = np.repeat(np.power(10.0, logE_dense)[:, None], 3, axis=1).astype(np.float32)
        D_dense = self._eval_neg_dscan(E_dense)
        D_000 = self._eval_neg_dscan(np.zeros((1, 3), dtype=np.float32))[0]

        scan_inv_lut = np.empty((3, HD_LUT_SIZE), dtype=np.float64)
        scan_d_lo = np.empty(3, dtype=np.float64)
        scan_d_inv = np.empty(3, dtype=np.float64)
        scan_e_blk = np.empty(3, dtype=np.float64)
        for ch in range(3):
            dc = D_dense[:, ch]
            i_min = int(np.argmin(dc))
            dc_m = np.maximum.accumulate(dc[i_min:])
            le_m = logE_dense[i_min:]
            uniq = np.concatenate((np.diff(dc_m) > 1e-7, [True]))
            dc_u, le_u = dc_m[uniq], le_m[uniq]
            d_lo = float(dc_u[0])
            d_hi = float(dc_u[-1])
            d_grid = np.linspace(d_lo, d_hi, HD_LUT_SIZE, dtype=np.float64)
            scan_inv_lut[ch] = np.interp(d_grid, dc_u, le_u)
            scan_d_lo[ch] = d_lo
            scan_d_inv[ch] = float(HD_LUT_SIZE - 1) / max(d_hi - d_lo, 1e-6)
            scan_e_blk[ch] = float(10.0 ** np.interp(max(float(D_000[ch]), d_lo), dc_u, le_u))

        # Fit gently regularized row_sum=1.0 color-correction matrix in perceptual sRGB space.
        cc_srgb = np.array(
            [
                [0.17, 0.09, 0.06], [0.55, 0.30, 0.20], [0.12, 0.20, 0.34], [0.10, 0.15, 0.06],
                [0.24, 0.22, 0.42], [0.12, 0.50, 0.40], [0.68, 0.20, 0.04], [0.08, 0.11, 0.38],
                [0.52, 0.09, 0.12], [0.11, 0.04, 0.15], [0.35, 0.50, 0.06], [0.75, 0.38, 0.04],
                [0.04, 0.05, 0.30], [0.06, 0.31, 0.07], [0.42, 0.04, 0.05], [0.82, 0.56, 0.02],
                [0.48, 0.09, 0.29], [0.02, 0.25, 0.38],
                [0.90, 0.90, 0.90], [0.58, 0.58, 0.58], [0.35, 0.35, 0.35], [0.18, 0.18, 0.18],
                [0.08, 0.08, 0.08], [0.02, 0.02, 0.02],
                [0.35, 0.20, 0.15], [0.14, 0.34, 0.72], [0.09, 0.26, 0.06],
                [0.50, 0.05, 0.05], [0.05, 0.45, 0.05], [0.05, 0.05, 0.50],
                [0.60, 0.40, 0.10],
            ],
            dtype=np.float64,
        )
        cc_2020 = ((cc_srgb @ M_SRGB_TO_XYZ.T) @ M_XYZ_TO_REC2020.T).astype(np.float32)
        cc_dscan = self._eval_neg_dscan(cc_2020)
        cc_logE = np.empty_like(cc_dscan)
        fmax = float(HD_LUT_SIZE - 1)
        for ch in range(3):
            pos = np.clip((cc_dscan[:, ch] - scan_d_lo[ch]) * scan_d_inv[ch], 0.0, fmax)
            i0 = np.minimum(np.floor(pos).astype(np.intp), HD_LUT_SIZE - 2)
            t = pos - i0
            cc_logE[:, ch] = scan_inv_lut[ch, i0] * (1.0 - t) + scan_inv_lut[ch, i0 + 1] * t
        cc_E = _safe_pow10(cc_logE)
        cc_enorm = np.maximum((cc_E - scan_e_blk[None, :]) / (0.18 - scan_e_blk[None, :]) * 0.18, 0.0)
        tgt_o = _srgb_oetf(cc_srgb)

        def _unpack_mat(off6: np.ndarray) -> np.ndarray:
            M = np.eye(3, dtype=np.float64)
            M[0, 1], M[0, 2] = off6[0], off6[1]
            M[0, 0] = 1.0 - off6[0] - off6[1]
            M[1, 0], M[1, 2] = off6[2], off6[3]
            M[1, 1] = 1.0 - off6[2] - off6[3]
            M[2, 0], M[2, 1] = off6[4], off6[5]
            M[2, 2] = 1.0 - off6[4] - off6[5]
            return M

        def _loss(off6: np.ndarray) -> float:
            pred = _srgb_oetf(np.clip(cc_enorm @ _unpack_mat(off6).T, 0.0, 4.0))
            return float(np.mean((pred - tgt_o) ** 2)) + 0.02 * float(np.sum(off6 * off6))

        sol = minimize(_loss, np.zeros(6, dtype=np.float64), method="BFGS")
        M_scan_color = _unpack_mat(sol.x)
        return scan_inv_lut, scan_d_lo, scan_d_inv, scan_e_blk, M_scan_color

    def _eval_print_black_lin(
        self,
        sens_lamp_cc: np.ndarray,
        base_refl: np.ndarray,
        paper_dyes: np.ndarray,
        view_E: np.ndarray,
        dmin_paper: np.ndarray,
        K_sa_to_pdye: np.ndarray,
        hd_lut: np.ndarray,
        hd_min: float,
        hd_inv_step: float,
    ) -> np.ndarray:
        """Measure actual paper D-max linear sRGB at scene black (rgb=0) for BPC."""
        L0 = np.zeros((1, N_WL), dtype=np.float64)
        E_neg = L0 @ self.neg_sens_d65_norm.T
        logH = self.logH_mid[None, :] + np.log10(np.maximum(E_neg / 0.18, 1e-7))
        D_neg = self._sample_hd_cpu(self.neg_hd_lut, logH, self.neg_hd_min, self.neg_hd_inv_step)
        D_rel = np.maximum(D_neg - self.dmin_char[None, :], 0.0)
        dD = D_rel - self.D_mid_rel[None, :]
        M_dir = np.array([[0.0, 0.45, 0.10], [0.35, 0.0, 0.35], [0.10, 0.35, 0.0]], dtype=np.float64)
        D_dir = np.maximum(D_rel - 0.25 * (dD @ M_dir.T), 0.0)
        cmy = np.maximum(D_dir @ self.K_sm_to_cmy.T, 0.0)
        T_neg = _safe_pow10(-(self.neg_dmin[None, :] + cmy @ self.neg_dyes))
        E_p = T_neg @ sens_lamp_cc.T
        logE_p = np.log10(np.maximum(E_p, 1e-12))
        D_paper = self._sample_hd_cpu(hd_lut, logE_p, hd_min, hd_inv_step)
        dD_paper = np.maximum(D_paper - dmin_paper[None, :], 0.0)
        pdye = np.maximum(dD_paper @ K_sa_to_pdye.T, 0.0)
        R_blk = base_refl[None, :] * _safe_pow10(-(pdye @ paper_dyes))
        xyz_blk = R_blk @ view_E.T
        return np.clip(_gamut_rolloff(xyz_blk @ M_XYZ_TO_SRGB.T)[0], 0.0, 0.25)

    def _eval_scan_density_neutral_delta(self, d_logH: np.ndarray) -> np.ndarray:
        logH_eval = self.logH_mid + d_logH
        D_neg = self._sample_hd_cpu(
            self.neg_hd_lut,
            logH_eval,
            self.neg_hd_min,
            self.neg_hd_inv_step,
        )
        D_rel = np.maximum(D_neg - self.dmin_char, 0.0)
        cmy = np.maximum(self.K_sm_to_cmy @ D_rel, 0.0)
        tau = self.neg_dmin + cmy @ self.neg_dyes
        return _status_density_rgb(tau, self.status_m)

    def _load_paper(self, paper_name: str) -> _PaperData:
        paper_map = _get_offline_paper_map()
        filename, fb_rel = paper_map[paper_name]
        rel_path = filename if "/" in filename else f"papers/{filename}"
        pdata = self._load_json(rel_path)
        layers = pdata["layers"]

        hd_source = paper_name
        hd_layers = layers
        if "hd" not in layers["cyan"]:
            if not fb_rel:
                raise ValueError(f"Paper {paper_name!r} missing H&D curves and no fallback configured")
            fallback = self._load_json(fb_rel)
            hd_layers = fallback["layers"]
            hd_source = f"{paper_name} (H&D fallback)"

        # Paper spectral sensitivities & dyes (rows = C/R, M/G, Y/B).
        sens_rows = []
        dye_rows = []
        for ly in _LAYER_NAMES:
            s_obj = layers[ly]["sensitivity"]
            sw = np.asarray(s_obj["wavelength_nm"], dtype=np.float64)
            sv = np.asarray(s_obj["log_sensitivity"], dtype=np.float64)
            in_sup = (WL_GRID >= sw[0]) & (WL_GRID <= sw[-1])
            s_lin = np.zeros(N_WL, dtype=np.float64)
            s_lin[in_sup] = np.power(10.0, np.interp(WL_GRID[in_sup], sw, sv))
            sens_rows.append(s_lin)

            d_obj = layers[ly]["dye"]
            dw = np.asarray(d_obj["wavelength_nm"], dtype=np.float64)
            dv = np.asarray(d_obj["density"], dtype=np.float64)
            dye_rows.append(np.maximum(np.interp(WL_GRID, dw, dv), 0.0))

        paper_sens = np.stack(sens_rows, axis=0)
        paper_dyes = np.stack(dye_rows, axis=0)

        # Paper H&D curves (Status A reflection density).
        le_all = [np.asarray(hd_layers[ly]["hd"]["logE"], dtype=np.float64) for ly in _LAYER_NAMES]
        hd_min = float(min(le[0] for le in le_all) - 1.0)
        hd_max = float(max(le[-1] for le in le_all) + 2.0)
        hd_inv_step = (HD_LUT_SIZE - 1) / (hd_max - hd_min)
        hd_rows = []
        dmin_paper = []
        for ly in _LAYER_NAMES:
            le = np.asarray(hd_layers[ly]["hd"]["logE"], dtype=np.float64)
            dy = _monotonize_curve(hd_layers[ly]["hd"]["statusA_density"])
            hd_rows.append(_build_hd_lut(le, dy, hd_min, hd_max, shoulder_headroom=0.20))
            dmin_paper.append(float(dy[0]))
        hd_lut = np.stack(hd_rows, axis=0)
        dmin_arr = np.array(dmin_paper, dtype=np.float64)

        # Paper base spectrum matching paper Status A D-min smoothly across 400..700 nm.
        mean_dmin = float(np.mean(dmin_arr))
        sa_sum = self.status_a.sum(axis=0)
        d_base_tau = (dmin_arr @ self.status_a + 1e-3 * mean_dmin) / (sa_sum + 1e-3)
        for _ in range(4):
            cur = _status_density_rgb(d_base_tau, self.status_a)
            d_base_tau = np.clip(
                d_base_tau + ((dmin_arr - cur) @ self.status_a) / (sa_sum + 1e-3),
                0.0,
                1.0,
            )
        base_refl = _safe_pow10(-d_base_tau)

        # Viewing matrix normalized so paper base luminance Y = 1.0.
        Y_base = float(self.E_d65[1] @ base_refl)
        view_E = self.E_d65 / max(Y_base, 1e-12)
        wp_print = view_E @ base_refl
        # Target neutral 0.18 gray under paper-white adapted D65 chromaticity.
        target_xyz_mid = 0.18 * (self.xyz_w_d65 / max(self.xyz_w_d65[1], 1e-12))

        # Status A Jacobian at ~0.75 mid-gray paper dye density.
        mid_guess = np.full(3, 0.75, dtype=np.float64)
        M_sa = _status_jacobian(d_base_tau, paper_dyes, mid_guess, self.status_a)
        K_sa_to_pdye = np.linalg.inv(M_sa)

        # Auto-calibrate paper mid-gray density & enlarger CC gains so 0.18 prints neutral Y=0.18.
        def residual_pdye(pdye: np.ndarray) -> np.ndarray:
            r = base_refl * _safe_pow10(-(np.maximum(pdye, 0.0) @ paper_dyes))
            return view_E @ r - target_xyz_mid

        sol = root(residual_pdye, mid_guess, method="hybr")
        pdye_mid = np.maximum(sol.x, 0.01)
        dD_mid_target = _status_density_rgb(d_base_tau + pdye_mid @ paper_dyes, self.status_a) - _status_density_rgb(d_base_tau, self.status_a)
        D_mid_target = dmin_arr + dD_mid_target

        # Invert paper H&D curve to find exact logE_p_mid_c for each channel.
        logE_grid = np.linspace(hd_min, hd_max, HD_LUT_SIZE, dtype=np.float64)
        logE_p_mid = np.array(
            [float(np.interp(D_mid_target[ch], hd_lut[ch], logE_grid)) for ch in range(3)],
            dtype=np.float64,
        )

        # Raw enlarger exposure of mid-gray negative through 3200 K tungsten lamp.
        sens_lamp = paper_sens * (self.enlarger_spd * WL_WEIGHTS)[None, :]
        E_p_raw_mid = sens_lamp @ self.T_neg_mid
        cc_gains = np.power(10.0, logE_p_mid) / np.maximum(E_p_raw_mid, 1e-30)
        sens_lamp_cc = sens_lamp * cc_gains[:, None]

        # Measure achieved mid-gray Lab for diagnostics.
        R_mid = base_refl * _safe_pow10(-(pdye_mid @ paper_dyes))
        mid_xyz = view_E @ R_mid
        mid_lab_arr = _xyz_to_lab_d65(mid_xyz, self.xyz_w_d65)
        mid_lab = (float(mid_lab_arr[0]), float(mid_lab_arr[1]), float(mid_lab_arr[2]))

        # Measure paper D-max pedestal at scene black for ICC-style BPC.
        print_blk_lin = self._eval_print_black_lin(
            sens_lamp_cc,
            base_refl,
            paper_dyes,
            view_E,
            dmin_arr,
            K_sa_to_pdye,
            hd_lut,
            hd_min,
            hd_inv_step,
        )

        # Pack contiguous float32 table buffer matching WGSL layout verbatim.
        tables = np.zeros(_TABLES_TOTAL, dtype=np.float32)
        tables[_OFF_NEG_SENS : _OFF_NEG_SENS + 183] = self.neg_sens_d65_norm.reshape(-1).astype(np.float32)
        tables[_OFF_NEG_DMIN : _OFF_NEG_DMIN + 61] = self.neg_dmin.astype(np.float32)
        tables[_OFF_NEG_DYES : _OFF_NEG_DYES + 183] = self.neg_dyes.reshape(-1).astype(np.float32)
        tables[_OFF_PAPER_SENS : _OFF_PAPER_SENS + 183] = sens_lamp_cc.reshape(-1).astype(np.float32)
        tables[_OFF_PAPER_BASE : _OFF_PAPER_BASE + 61] = base_refl.astype(np.float32)
        tables[_OFF_PAPER_DYES : _OFF_PAPER_DYES + 183] = paper_dyes.reshape(-1).astype(np.float32)
        tables[_OFF_VIEW_E : _OFF_VIEW_E + 183] = view_E.reshape(-1).astype(np.float32)
        tables[_OFF_STATUSM : _OFF_STATUSM + 183] = self.status_m.reshape(-1).astype(np.float32)
        tables[_OFF_LOGH_MID : _OFF_LOGH_MID + 3] = self.logH_mid.astype(np.float32)
        tables[_OFF_DMIN_CHAR : _OFF_DMIN_CHAR + 3] = self.dmin_char.astype(np.float32)
        tables[_OFF_D_MID_REL : _OFF_D_MID_REL + 3] = self.D_mid_rel.astype(np.float32)
        tables[_OFF_K_SM_TO_CMY : _OFF_K_SM_TO_CMY + 9] = self.K_sm_to_cmy.reshape(-1).astype(np.float32)
        tables[_OFF_LOGE_P_MID : _OFF_LOGE_P_MID + 3] = logE_p_mid.astype(np.float32)
        tables[_OFF_DMIN_PAPER : _OFF_DMIN_PAPER + 3] = dmin_arr.astype(np.float32)
        tables[_OFF_K_SA_TO_PDYE : _OFF_K_SA_TO_PDYE + 9] = K_sa_to_pdye.reshape(-1).astype(np.float32)
        tables[_OFF_D_SCAN_MID : _OFF_D_SCAN_MID + 3] = self.D_scan_mid.astype(np.float32)
        tables[_OFF_M_SCAN_TO_LOGE : _OFF_M_SCAN_TO_LOGE + 9] = self.M_scan_to_logE.reshape(-1).astype(np.float32)
        tables[_OFF_M_XYZ_TO_SRGB : _OFF_M_XYZ_TO_SRGB + 9] = M_XYZ_TO_SRGB.reshape(-1).astype(np.float32)
        tables[_OFF_T_WL : _OFF_T_WL + 61] = T_WL.astype(np.float32)
        tables[_OFF_NEG_HD : _OFF_NEG_HD + 3 * HD_LUT_SIZE] = self.neg_hd_lut.reshape(-1).astype(np.float32)
        tables[_OFF_PAPER_HD : _OFF_PAPER_HD + 3 * HD_LUT_SIZE] = hd_lut.reshape(-1).astype(np.float32)
        tables[_OFF_SCAN_D_LO : _OFF_SCAN_D_LO + 3] = self.scan_d_lo.astype(np.float32)
        tables[_OFF_SCAN_D_INV : _OFF_SCAN_D_INV + 3] = self.scan_d_inv.astype(np.float32)
        tables[_OFF_SCAN_E_BLK : _OFF_SCAN_E_BLK + 3] = self.scan_e_blk.astype(np.float32)
        tables[_OFF_M_SCAN_COLOR : _OFF_M_SCAN_COLOR + 9] = self.M_scan_color.reshape(-1).astype(np.float32)
        tables[_OFF_PRINT_BLK_LIN : _OFF_PRINT_BLK_LIN + 3] = print_blk_lin.astype(np.float32)
        tables[_OFF_SCAN_INV_HD : _OFF_SCAN_INV_HD + 3 * HD_LUT_SIZE] = self.scan_inv_hd_lut.reshape(-1).astype(np.float32)
        tables.setflags(write=False)

        _ = wp_print
        return _PaperData(
            name=paper_name,
            hd_source=hd_source,
            sens_lamp_cc=sens_lamp_cc,
            base_refl=base_refl,
            dyes=paper_dyes,
            view_E=view_E,
            logE_p_mid=logE_p_mid,
            dmin_paper=dmin_arr,
            K_sa_to_pdye=K_sa_to_pdye,
            print_blk_lin=print_blk_lin,
            hd_min=hd_min,
            hd_max=hd_max,
            hd_inv_step=hd_inv_step,
            hd_lut=hd_lut,
            cc_gains=cc_gains,
            mid_lab=mid_lab,
            tables_f32=tables,
        )

    def _get_paper(self, paper_name: str) -> _PaperData:
        if self.process_mode != 0:
            return self.papers[self._default_paper_key]
        if paper_name == "default" or paper_name in _SCAN_ONLY_ALIASES:
            return self.papers[self._default_paper_key]
        if paper_name not in self.papers:
            valid = ", ".join(sorted(self.papers))
            raise ValueError(f"Unknown paper_name {paper_name!r}; expected one of: {valid}")
        return self.papers[paper_name]

    def _effective_paper_blend(self, params: PhysicsParams) -> float:
        if params.paper_name in _SCAN_ONLY_ALIASES:
            return 0.0
        return float(np.clip(params.paper_blend, 0.0, 1.0))

    def _resolve_backend(self, backend: BackendMode) -> Literal["cpu", "wgpu"]:
        if backend == "cpu":
            return "cpu"
        if backend == "wgpu":
            if not _WGPU.ensure_ready():
                raise RuntimeError(f"WGPU backend requested but unavailable: {_WGPU.reason}")
            return "wgpu"
        if backend == "auto":
            return "wgpu" if _WGPU.ensure_ready() else "cpu"
        raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpu', or 'wgpu'")

    def _jh_upsample_batch(self, flat_rgb: np.ndarray) -> np.ndarray:
        """Upsample (N, 3) linear Rec.2020 -> (N, 61) smooth nonnegative radiance."""
        rgb = np.maximum(np.nan_to_num(flat_rgb, nan=0.0, posinf=32.0, neginf=0.0), 0.0)
        m = np.max(rgb, axis=1)
        out = np.zeros((rgb.shape[0], N_WL), dtype=np.float64)
        nz = m > 1e-8
        if not np.any(nz):
            return out
        rn = rgb[nz] / m[nz, None]
        # Match WGSL tie-breaking: r >= g && r >= b -> 0; elif g >= r && g >= b -> 1; else 2.
        face = np.full(rn.shape[0], 2, dtype=np.intp)
        u = rn[:, 0].copy()
        v = rn[:, 1].copy()
        m0 = (rn[:, 0] >= rn[:, 1]) & (rn[:, 0] >= rn[:, 2])
        m1 = (~m0) & (rn[:, 1] >= rn[:, 0]) & (rn[:, 1] >= rn[:, 2])
        face[m0] = 0
        u[m0] = rn[m0, 1]
        v[m0] = rn[m0, 2]
        face[m1] = 1
        u[m1] = rn[m1, 0]
        v[m1] = rn[m1, 2]

        res = self.jh_res
        fmax = float(res - 1)
        fx = np.clip(u * fmax, 0.0, fmax)
        fy = np.clip(v * fmax, 0.0, fmax)
        ix = np.minimum(np.floor(fx).astype(np.intp), res - 2)
        iy = np.minimum(np.floor(fy).astype(np.intp), res - 2)
        tx = (fx - ix)[:, None]
        ty = (fy - iy)[:, None]
        cg = self.jh_coeffs_f32[..., :3]
        c0 = cg[face, ix, iy] * (1.0 - tx) + cg[face, ix + 1, iy] * tx
        c1 = cg[face, ix, iy + 1] * (1.0 - tx) + cg[face, ix + 1, iy + 1] * tx
        cc = (c0 * (1.0 - ty) + c1 * ty).astype(np.float64)

        x = (cc[:, 0:1] * T_WL[None, :] + cc[:, 1:2]) * T_WL[None, :] + cc[:, 2:3]
        s = 0.5 + 0.5 * x / np.sqrt(1.0 + x * x)
        out[nz] = (m[nz, None] / JH_SCALE_REF) * s
        return out

    def _forward_cpu(
        self,
        flat_rgb: np.ndarray,
        params: PhysicsParams,
        paper: _PaperData,
        *,
        film_base: bool,
        return_linear: bool,
    ) -> np.ndarray:
        n = flat_rgb.shape[0]
        out = np.empty((n, 3), dtype=np.float32)
        # Process in chunks to bound peak RAM on large images while keeping NumPy fast.
        chunk = 65536
        ev_log10 = float(params.ev_offset) * _LOG10_2
        floor_lin = _srgb_eotf_scalar(float(np.clip(params.dmin_shadow_floor, 0.0, 0.5)))
        paper_blend = self._effective_paper_blend(params)
        paper_gamma = float(params.paper_gamma)
        neg_gamma = float(params.neg_gamma_scale)
        dir_strength = float(params.dir_strength)
        dir_g2r = float(params.dir_green_to_red)
        tone_contrast = float(params.tone_contrast)
        black_lift = float(params.black_lift)
        warmth_b = float(params.warmth_b)

        M_dir = np.array(
            [
                [0.0, 0.35 + dir_g2r, 0.10],
                [0.35, 0.0, 0.35],
                [0.10, 0.35, 0.0],
            ],
            dtype=np.float64,
        )
        wb_vec = np.array([ev_log10 + params.wb_shift_r_log, ev_log10, ev_log10 + params.wb_shift_b_log], dtype=np.float64)
        fmax_hd = float(HD_LUT_SIZE - 1)
        sh_s = _SCAN_SHOULDER_START
        sh_span = 1.0 - sh_s

        for s0 in range(0, n, chunk):
            s1 = min(s0 + chunk, n)
            if self.process_mode == 2:
                rgb_clean = np.maximum(np.nan_to_num(flat_rgb[s0:s1], nan=0.0, posinf=32.0, neginf=0.0), 0.0).astype(np.float64)
                y_in = rgb_clean @ self.bw_mono_weights
                logH_raw = self.logH_mid[0] + np.log10(np.maximum(y_in / 0.18, 1e-7)) + ev_log10
                logH_eval = self.logH_mid[0] + (logH_raw - self.logH_mid[0]) * neg_gamma
                pos = np.clip((logH_eval - self.neg_hd_min) * self.neg_hd_inv_step, 0.0, fmax_hd)
                i0 = np.minimum(np.floor(pos).astype(np.intp), HD_LUT_SIZE - 2)
                t = pos - i0
                row = self.neg_hd_lut[0]
                y_out = row[i0] * (1.0 - t) + row[i0 + 1] * t
                if paper_gamma != 1.0:
                    y_out = 0.18 * np.power(np.maximum(y_out / 0.18, 0.0), paper_gamma)
                lin_out = np.maximum(y_out[:, None] * self.bw_tint[None, :], 0.0)
                if tone_contrast != 0.0 or black_lift != 0.0 or warmth_b != 0.0:
                    lin_out = _apply_optional_tone_cpu(lin_out, tone_contrast, black_lift, warmth_b)
            elif self.process_mode == 1:
                L = self._jh_upsample_batch(flat_rgb[s0:s1])
                E_rev = L @ self.neg_sens_d65_norm.T
                logH_raw = self.logH_mid[None, :] + np.log10(np.maximum(E_rev / 0.18, 1e-7)) + wb_vec[None, :]
                logH_eval = self.logH_mid[None, :] + (logH_raw - self.logH_mid[None, :]) * neg_gamma
                D_pos = self._sample_hd_cpu(self.neg_hd_lut, logH_eval, self.neg_hd_min, self.neg_hd_inv_step)
                dD_pos = np.maximum(D_pos - self.dmin_char[None, :], 0.0)
                cmy = np.maximum(dD_pos @ self.K_sm_to_cmy.T, 0.0)
                tau = self.neg_dmin[None, :] + cmy @ self.neg_dyes
                T_slide = _safe_pow10(-tau)
                xyz = T_slide @ paper.view_E.T
                roll_r = _gamut_rolloff(xyz @ M_XYZ_TO_SRGB.T)
                lin_out = np.maximum(
                    (roll_r - paper.print_blk_lin[None, :]) / (1.0 - paper.print_blk_lin[None, :]),
                    0.0,
                )
                if paper_gamma != 1.0:
                    lin_out = 0.18 * np.power(np.maximum(lin_out / 0.18, 0.0), paper_gamma)
                if tone_contrast != 0.0 or black_lift != 0.0 or warmth_b != 0.0:
                    lin_out = _apply_optional_tone_cpu(lin_out, tone_contrast, black_lift, warmth_b)
            else:
                L = self._jh_upsample_batch(flat_rgb[s0:s1])
                E_neg = L @ self.neg_sens_d65_norm.T
                E_rel = E_neg / 0.18
                logH_raw = self.logH_mid[None, :] + np.log10(np.maximum(E_rel, 1e-7)) + wb_vec[None, :]
                logH_eval = self.logH_mid[None, :] + (logH_raw - self.logH_mid[None, :]) * neg_gamma

                D_neg = self._sample_hd_cpu(self.neg_hd_lut, logH_eval, self.neg_hd_min, self.neg_hd_inv_step)
                D_rel = np.maximum(D_neg - self.dmin_char[None, :], 0.0)
                dD = D_rel - self.D_mid_rel[None, :]
                D_dir = np.maximum(D_rel - dir_strength * (dD @ M_dir.T), 0.0)
                cmy = np.maximum(D_dir @ self.K_sm_to_cmy.T, 0.0)

                tau = self.neg_dmin[None, :] + cmy @ self.neg_dyes
                T_neg = _safe_pow10(-tau)

                lin_print = np.zeros((s1 - s0, 3), dtype=np.float64)
                if paper_blend > 0.0:
                    E_p = T_neg @ paper.sens_lamp_cc.T
                    logE_p_raw = np.log10(np.maximum(E_p, 1e-12))
                    logE_p_eval = paper.logE_p_mid[None, :] + (logE_p_raw - paper.logE_p_mid[None, :]) * paper_gamma
                    D_paper = self._sample_hd_cpu(paper.hd_lut, logE_p_eval, paper.hd_min, paper.hd_inv_step)
                    dD_paper = np.maximum(D_paper - paper.dmin_paper[None, :], 0.0)
                    pdye = np.maximum(dD_paper @ paper.K_sa_to_pdye.T, 0.0)
                    R_print = paper.base_refl[None, :] * _safe_pow10(-(pdye @ paper.dyes))
                    xyz = R_print @ paper.view_E.T
                    # ICC-style Black Point Compensation after gamut rolloff avoids lifting secondary channels.
                    roll_p = _gamut_rolloff(xyz @ M_XYZ_TO_SRGB.T)
                    lin_print = np.maximum(
                        (roll_p - paper.print_blk_lin[None, :]) / (1.0 - paper.print_blk_lin[None, :]),
                        0.0,
                    )

                lin_scan = np.zeros((s1 - s0, 3), dtype=np.float64)
                if paper_blend < 1.0:
                    T_scan = T_neg @ self.status_m.T
                    D_scan = -np.log10(np.maximum(T_scan, 1e-12))
                    logE_est = np.empty_like(D_scan)
                    for ch in range(3):
                        pos = np.clip((D_scan[:, ch] - self.scan_d_lo[ch]) * self.scan_d_inv[ch], 0.0, fmax_hd)
                        i0 = np.minimum(np.floor(pos).astype(np.intp), HD_LUT_SIZE - 2)
                        t = pos - i0
                        row = self.scan_inv_hd_lut[ch]
                        logE_est[:, ch] = row[i0] * (1.0 - t) + row[i0 + 1] * t
                    E_raw = _safe_pow10(logE_est)
                    E_norm = np.maximum(
                        (E_raw - self.scan_e_blk[None, :]) / (0.18 - self.scan_e_blk[None, :]) * 0.18,
                        0.0,
                    )
                    roll = _gamut_rolloff(E_norm @ self.M_scan_color.T)
                    g_scan = _SCAN_BASE_GAMMA * paper_gamma
                    lin_shaped = 0.18 * np.power(np.maximum(roll / 0.18, 0.0), g_scan)
                    if film_base:
                        lin_scan = lin_shaped
                    else:
                        d_hi = np.maximum(lin_shaped - sh_s, 0.0)
                        lin_scan = np.where(
                            lin_shaped > sh_s,
                            sh_s + sh_span * (d_hi / (d_hi + sh_span)),
                            lin_shaped,
                        )

                lin_out = lin_scan * (1.0 - paper_blend) + lin_print * paper_blend
                if tone_contrast != 0.0 or black_lift != 0.0 or warmth_b != 0.0:
                    lin_out = _apply_optional_tone_cpu(lin_out, tone_contrast, black_lift, warmth_b)
            if not film_base:
                lin_out = np.clip(floor_lin + (1.0 - floor_lin) * lin_out, 0.0, 1.0)
            else:
                lin_out = np.maximum(lin_out, 0.0)

            if return_linear:
                out[s0:s1] = lin_out.astype(np.float32)
            else:
                encoded = _srgb_oetf(lin_out)
                if not film_base:
                    encoded = np.clip(encoded, 0.0, 1.0)
                out[s0:s1] = encoded.astype(np.float32)
        return out

    def _pack_emulsion_uniforms(
        self,
        n_pix: int,
        params: PhysicsParams,
        paper: _PaperData,
        *,
        film_base: bool,
        return_linear: bool,
    ) -> bytes:
        import struct

        ev_log10 = float(params.ev_offset) * _LOG10_2
        floor_lin = _srgb_eotf_scalar(float(np.clip(params.dmin_shadow_floor, 0.0, 0.5)))
        paper_blend = self._effective_paper_blend(params)
        flags = (1 if film_base else 0) | (2 if return_linear else 0) | ((self.process_mode & 3) << 2)
        if self.process_mode == 2:
            bw_r, bw_g, bw_b = (float(x) for x in self.bw_mono_weights)
            tint_r, tint_g, tint_b = (float(x) for x in self.bw_tint)
        else:
            bw_r = bw_g = bw_b = 0.0
            tint_r = tint_g = tint_b = 1.0
        return struct.pack(
            "<16f4I8f",
            ev_log10,
            float(params.wb_shift_r_log),
            float(params.wb_shift_b_log),
            float(params.dir_strength),
            float(params.dir_green_to_red),
            paper_blend,
            float(params.paper_gamma),
            float(params.neg_gamma_scale),
            floor_lin,
            float(self.neg_hd_min),
            float(self.neg_hd_inv_step),
            float(paper.hd_min),
            float(paper.hd_inv_step),
            float(JH_SCALE_REF),
            float(params.tone_contrast),
            float(params.black_lift),
            int(n_pix),
            int(self.jh_res),
            int(HD_LUT_SIZE),
            int(flags),
            float(params.warmth_b),
            bw_r,
            bw_g,
            bw_b,
            tint_r,
            tint_g,
            tint_b,
            0.0,
        )

    def apply_linear_rec2020(
        self,
        arr_f32: np.ndarray,
        params: PhysicsParams | None = None,
        *,
        film_base: bool = False,
        return_linear: bool = False,
        backend: BackendMode = "auto",
        wgpu_backend: Any | None = None,
    ) -> np.ndarray:
        """Apply photochemical spectral emulsion pipeline to linear Rec.2020 RGB.

        Returns float32 array of the same shape ``(..., 3)``:
        - ``return_linear=False`` (default): sRGB display-encoded (``[0, 1]`` when
          ``film_base=False``, extended HDR when ``film_base=True``).
        - ``return_linear=True``: linear sRGB (``[0, 1]`` when ``film_base=False``,
          extended HDR when ``film_base=True``).
        """
        p = params if params is not None else PhysicsParams()
        paper = self._get_paper(p.paper_name)
        arr = np.asarray(arr_f32, dtype=np.float32)
        if arr.ndim < 1 or arr.shape[-1] != 3:
            raise ValueError(f"Expected shape (..., 3), got {arr.shape}")
        orig_shape = arr.shape
        flat = arr.reshape(-1, 3)
        if flat.shape[0] == 0:
            return np.empty(orig_shape, dtype=np.float32)

        rt = _get_wgpu_runtime(wgpu_backend)
        if backend == "cpu":
            mode: Literal["cpu", "wgpu"] = "cpu"
        elif backend == "wgpu":
            if not rt.ensure_ready():
                raise RuntimeError(f"WGPU backend requested but unavailable: {rt.reason}")
            mode = "wgpu"
        elif backend == "auto":
            mode = "wgpu" if rt.ensure_ready() else "cpu"
        else:
            raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpu', or 'wgpu'")

        if mode == "wgpu":
            try:
                u_bytes = self._pack_emulsion_uniforms(
                    flat.shape[0],
                    p,
                    paper,
                    film_base=film_base,
                    return_linear=return_linear,
                )
                res = rt.run_emulsion(
                    flat,
                    paper.tables_f32,
                    self.jh_coeffs_f32,
                    u_bytes,
                    f"{self.stock_name}:{paper.name}:{self.jh_res}",
                )
            except Exception:
                if backend == "wgpu":
                    raise
                res = self._forward_cpu(
                    flat,
                    p,
                    paper,
                    film_base=film_base,
                    return_linear=return_linear,
                )
        else:
            res = self._forward_cpu(
                flat,
                p,
                paper,
                film_base=film_base,
                return_linear=return_linear,
            )
        return res.reshape(orig_shape)

    def apply_to_linear_srgb(
        self,
        arr_f32: np.ndarray,
        params: PhysicsParams | None = None,
        *,
        film_base: bool = False,
        backend: BackendMode = "auto",
    ) -> np.ndarray:
        """Convenience wrapper returning linear sRGB float32."""
        return self.apply_linear_rec2020(
            arr_f32,
            params,
            film_base=film_base,
            return_linear=True,
            backend=backend,
        )

    def bake_lut(
        self,
        params: PhysicsParams | None = None,
        *,
        size: int = 33,
        lut1d_size: int = 4096,
        shaper_half: float = 0.5,
        max_lin: float = 32.0,
        film_base: bool = False,
        backend: BackendMode = "auto",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Bake sqrt-shaped 1D gray curve (lut1d_size, 4) and BGR-major 3D LUT (size^3, 4).

        Shaper: ``u = sqrt(x / (x + shaper_half))``;
        Inverse: ``x = min(shaper_half * u^2 / (1 - u^2), max_lin)``.
        Returns read-only float32 ``(lut1d_f32, lut3d_f32)`` matching BromideLab layout.
        """
        p = params if params is not None else PhysicsParams()
        mode = self._resolve_backend(backend)
        sh = np.float32(shaper_half)
        ml = np.float32(max_lin)

        # 1D neutral gray ramp through the exact sqrt shaper.
        u1 = np.linspace(0.0, 1.0, lut1d_size, dtype=np.float32)
        u1_sq = u1 * u1
        x1 = np.minimum(sh * u1_sq / np.maximum(np.float32(1.0) - u1_sq, np.float32(1e-7)), ml)
        gray_in = np.repeat(x1[:, None], 3, axis=1)
        gray_out = self.apply_linear_rec2020(gray_in, p, film_base=film_base, return_linear=False, backend=mode)
        lut1d_f32 = np.zeros((lut1d_size, 4), dtype=np.float32)
        lut1d_f32[:, :3] = gray_out
        lut1d_f32.setflags(write=False)

        # 3D lattice in BGR-major order directly: B outer, G mid, R inner.
        ax = np.linspace(0.0, 1.0, size, dtype=np.float32)
        ax_sq = ax * ax
        lin_ax = np.minimum(sh * ax_sq / np.maximum(np.float32(1.0) - ax_sq, np.float32(1e-7)), ml)
        b_g, g_g, r_g = np.meshgrid(lin_ax, lin_ax, lin_ax, indexing="ij")
        grid_bgr = np.stack([r_g, g_g, b_g], axis=-1).reshape(-1, 3)
        graded = self.apply_linear_rec2020(grid_bgr, p, film_base=film_base, return_linear=False, backend=mode)
        graded = np.nan_to_num(graded, nan=0.0, posinf=1.0, neginf=0.0)
        if not film_base:
            graded = np.clip(graded, 0.0, 1.0)
        else:
            graded = np.maximum(graded, 0.0)
        lut3d_f32 = np.zeros((size, size, size, 4), dtype=np.float32)
        lut3d_f32[..., :3] = graded.reshape(size, size, size, 3)
        lut3d_f32.setflags(write=False)
        return lut1d_f32, lut3d_f32

    def apply_baked_lut(
        self,
        lin_rec2020_f32: np.ndarray,
        lut3d: np.ndarray,
        *,
        shaper_half: float = 0.5,
        max_lin: float = 32.0,
        backend: BackendMode = "auto",
        wgpu_backend: Any | None = None,
    ) -> np.ndarray:
        """Apply a sqrt-shaped BGR-major 3D LUT ``(size, size, size, 4)`` to linear Rec.2020."""
        import struct

        arr = np.asarray(lin_rec2020_f32, dtype=np.float32)
        if arr.ndim < 1 or arr.shape[-1] != 3:
            raise ValueError(f"Expected shape (..., 3), got {arr.shape}")
        if lut3d.ndim != 4 or lut3d.shape[0] != lut3d.shape[1] or lut3d.shape[1] != lut3d.shape[2] or lut3d.shape[3] < 3:
            raise ValueError(f"Expected BGR-major (S, S, S, 4) LUT, got {lut3d.shape}")

        orig_shape = arr.shape
        flat = arr.reshape(-1, 3)
        if flat.shape[0] == 0:
            return np.empty(orig_shape, dtype=np.float32)

        size = int(lut3d.shape[0])
        rt = _get_wgpu_runtime(wgpu_backend)
        if backend == "cpu":
            mode: Literal["cpu", "wgpu"] = "cpu"
        elif backend == "wgpu":
            if not rt.ensure_ready():
                raise RuntimeError(f"WGPU backend requested but unavailable: {rt.reason}")
            mode = "wgpu"
        elif backend == "auto":
            mode = "wgpu" if rt.ensure_ready() else "cpu"
        else:
            raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpu', or 'wgpu'")

        if mode == "wgpu":
            lut4 = np.ascontiguousarray(lut3d, dtype=np.float32)
            if lut4.shape[3] != 4:
                tmp = np.zeros((size, size, size, 4), dtype=np.float32)
                tmp[..., :3] = lut4[..., :3]
                lut4 = tmp
            u_bytes = struct.pack(
                "<4f4I",
                float(shaper_half),
                float(max_lin),
                0.0,
                0.0,
                flat.shape[0],
                size,
                0,
                0,
            )
            try:
                return rt.run_lut3d(flat, lut4, u_bytes).reshape(orig_shape)
            except Exception:
                if backend == "wgpu":
                    raise

        # CPU reference trilinear lookup matching WGSL apply_lut3d verbatim.
        clean = np.nan_to_num(flat, nan=0.0, posinf=max_lin, neginf=0.0)
        x = np.clip(clean, 0.0, np.float32(max_lin))
        u = np.sqrt(x / (x + np.float32(shaper_half)))
        fmax = np.float32(size - 1)
        pos = np.clip(u * fmax, 0.0, fmax)

        r0 = np.minimum(np.floor(pos[:, 0]).astype(np.intp), size - 2)
        g0 = np.minimum(np.floor(pos[:, 1]).astype(np.intp), size - 2)
        b0 = np.minimum(np.floor(pos[:, 2]).astype(np.intp), size - 2)
        tr = (pos[:, 0] - r0)[:, None]
        tg = (pos[:, 1] - g0)[:, None]
        tb = (pos[:, 2] - b0)[:, None]

        tbl = lut3d[..., :3]
        c000 = tbl[b0, g0, r0]
        c001 = tbl[b0, g0, r0 + 1]
        c010 = tbl[b0, g0 + 1, r0]
        c011 = tbl[b0, g0 + 1, r0 + 1]
        c100 = tbl[b0 + 1, g0, r0]
        c101 = tbl[b0 + 1, g0, r0 + 1]
        c110 = tbl[b0 + 1, g0 + 1, r0]
        c111 = tbl[b0 + 1, g0 + 1, r0 + 1]

        c00 = c000 * (1.0 - tr) + c001 * tr
        c01 = c010 * (1.0 - tr) + c011 * tr
        c10 = c100 * (1.0 - tr) + c101 * tr
        c11 = c110 * (1.0 - tr) + c111 * tr
        c0 = c00 * (1.0 - tg) + c01 * tg
        c1 = c10 * (1.0 - tg) + c11 * tg
        out = c0 * (1.0 - tb) + c1 * tb
        return out.astype(np.float32).reshape(orig_shape)

    @staticmethod
    def export_cube(
        lut3d: np.ndarray,
        path: Path | str,
        title: str = "BromideLab Physics Emulsion",
    ) -> Path:
        """Export BGR-major (S, S, S, 4) float32 3D LUT as an Adobe .cube file."""
        out_path = Path(path)
        size = int(lut3d.shape[0])
        # BGR-major flattened in C-order is R-fastest, G-mid, B-outer (.cube standard).
        rows = lut3d[..., :3].reshape(-1, 3)
        lines = [
            f'TITLE "{title}"',
            f"LUT_3D_SIZE {size}",
            "DOMAIN_MIN 0.0 0.0 0.0",
            "DOMAIN_MAX 1.0 1.0 1.0",
            "",
        ]
        lines.extend(f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in rows)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    def calibration_diagnostics(self, paper_name: str = "default") -> dict[str, Any]:
        """Return calibration accuracy metrics for the negative and selected paper."""
        paper = self._get_paper(paper_name)
        neutral_mid = np.array([[0.18, 0.18, 0.18]], dtype=np.float32)
        if self.process_mode == 2:
            white_xyz_err = 0.0
        else:
            white_d65_L = self._jh_upsample_batch(np.array([[1.0, 1.0, 1.0]], dtype=np.float64))
            white_xyz_err = float(np.max(np.abs(white_d65_L @ self.E_d65.T - self.xyz_w_d65)))
        mid_print_lin = self.apply_linear_rec2020(
            neutral_mid,
            PhysicsParams(paper_name=paper_name, paper_blend=1.0, dmin_shadow_floor=0.0),
            return_linear=True,
            backend="cpu",
        )[0]
        mid_scan_lin = self.apply_linear_rec2020(
            neutral_mid,
            PhysicsParams(paper_name=paper_name, paper_blend=0.0, dmin_shadow_floor=0.0),
            return_linear=True,
            backend="cpu",
        )[0]
        wgpu_ok = _WGPU.ensure_ready()
        return {
            "stock_name": self.stock_name,
            "process": self.process,
            "ssf_source": self.ssf_source,
            "paper_name": paper.name,
            "paper_hd_source": paper.hd_source,
            "midscale_rmse_density": self.midscale_rmse,
            "midscale_max_abs_density": self.midscale_max_abs,
            "cmy_mid": self.cmy_mid.tolist(),
            "dmin_status_m_char": self.dmin_char.tolist(),
            "mid_status_m_target": self.D_mid_status_m.tolist(),
            "logH_mid": self.logH_mid.tolist(),
            "white_d65_flat_xyz_error": white_xyz_err,
            "enlarger_cc_gains": paper.cc_gains.tolist(),
            "paper_logE_p_mid": paper.logE_p_mid.tolist(),
            "paper_dmin_status_a": paper.dmin_paper.tolist(),
            "paper_mid_lab_d65": list(paper.mid_lab),
            "mid_print_linear_srgb": mid_print_lin.tolist(),
            "mid_scan_linear_srgb": mid_scan_lin.tolist(),
            "wgpu_available": wgpu_ok,
            "wgpu_unavailable_reason": "" if wgpu_ok else _WGPU.reason,
        }
