#!/usr/bin/env python3
"""Export brand-free, self-contained runtime optics `.npz` bundles from offline datasheets.

Reads ``tools/bench/calibration_sources.json`` and ``.bench/corpus/film_datasheets/data/``
and writes compact compressed ``.npz`` files under ``src/bromidelab/data/optics/``:

- ``standards.npz``: CIE 1931 2-deg CMFs, D65 SPD, Status M/A, 3200 K enlarger SPD,
  and pre-solved Jakob-Hanika 2D-face sigmoid-polynomial table.
- ``emulsions/<emulsion_id>.npz``: pre-computed spectral sensitivities, dyes, D-min,
  H&D LUTs, Status M/A decoupling matrices, and scanner inversion profiles for all
  8 spectral stocks (no brand strings, no ``.bench/`` dependency at runtime).
- ``scanners/<scanner_id>.npz``: stock-independent optical print target curves
  (sensitivities, dyes, H&D LUT, paper base reflectance, viewing matrix, mid-gray
  Status A target) so any negative emulsion combines with any scanner in < 1 ms.

Usage:
    uv run python tools/bench/export_runtime_optics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bromidelab.pipeline.physics_emulsion import (
    DEFAULT_DATASHEETS_DIR,
    HD_LUT_SIZE,
    N_WL,
    WL_GRID,
    WL_WEIGHTS,
    EmulsionModel,
    _LAYER_NAMES,
    _build_hd_lut,
    _monotonize_curve,
    _safe_pow10,
    _status_density_rgb,
    _status_jacobian,
    _xyz_to_lab_d65,
)
from scipy.optimize import root

SOURCES_PATH = REPO_ROOT / "tools" / "bench" / "calibration_sources.json"
OPTICS_DIR = SRC_DIR / "bromidelab" / "data" / "optics"


def _export_raw_scanner(
    scanner_id: str,
    sc_entry: dict[str, Any],
    std: dict[str, np.ndarray],
    datasheets_dir: Path,
    out_path: Path,
) -> None:
    rel = sc_entry["datasheet_relpath"]
    pdata = json.loads((datasheets_dir / rel).read_text(encoding="utf-8"))
    layers = pdata["layers"]

    fb_rel = sc_entry.get("hd_fallback_relpath")
    if "hd" not in layers["cyan"]:
        if not fb_rel:
            raise ValueError(f"Scanner {scanner_id!r} missing H&D curves and no hd_fallback_relpath")
        hd_layers = json.loads((datasheets_dir / fb_rel).read_text(encoding="utf-8"))["layers"]
    else:
        hd_layers = layers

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

    status_a = std["status_a"]
    E_d65 = std["E_d65"]
    xyz_w_d65 = std["xyz_w_d65"]
    mean_dmin = float(np.mean(dmin_arr))
    sa_sum = status_a.sum(axis=0)
    d_base_tau = (dmin_arr @ status_a + 1e-3 * mean_dmin) / (sa_sum + 1e-3)
    for _ in range(4):
        cur = _status_density_rgb(d_base_tau, status_a)
        d_base_tau = np.clip(
            d_base_tau + ((dmin_arr - cur) @ status_a) / (sa_sum + 1e-3),
            0.0,
            1.0,
        )
    base_refl = _safe_pow10(-d_base_tau)

    Y_base = float(E_d65[1] @ base_refl)
    view_E = E_d65 / max(Y_base, 1e-12)
    target_xyz_mid = 0.18 * (xyz_w_d65 / max(xyz_w_d65[1], 1e-12))

    mid_guess = np.full(3, 0.75, dtype=np.float64)
    M_sa = _status_jacobian(d_base_tau, paper_dyes, mid_guess, status_a)
    K_sa_to_pdye = np.linalg.inv(M_sa)

    def residual_pdye(pdye: np.ndarray) -> np.ndarray:
        r = base_refl * _safe_pow10(-(np.maximum(pdye, 0.0) @ paper_dyes))
        return view_E @ r - target_xyz_mid

    sol = root(residual_pdye, mid_guess, method="hybr")
    pdye_mid = np.maximum(sol.x, 0.01)
    dD_mid_target = (
        _status_density_rgb(d_base_tau + pdye_mid @ paper_dyes, status_a)
        - _status_density_rgb(d_base_tau, status_a)
    )
    D_mid_target = dmin_arr + dD_mid_target
    logE_grid = np.linspace(hd_min, hd_max, HD_LUT_SIZE, dtype=np.float64)
    logE_p_mid = np.array(
        [float(np.interp(D_mid_target[ch], hd_lut[ch], logE_grid)) for ch in range(3)],
        dtype=np.float64,
    )
    R_mid = base_refl * _safe_pow10(-(pdye_mid @ paper_dyes))
    mid_lab = _xyz_to_lab_d65(view_E @ R_mid, xyz_w_d65)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        paper_sens=paper_sens,
        paper_dyes=paper_dyes,
        hd_lut=hd_lut,
        hd_min=np.array(hd_min, dtype=np.float64),
        hd_max=np.array(hd_max, dtype=np.float64),
        hd_inv_step=np.array(hd_inv_step, dtype=np.float64),
        dmin_paper=dmin_arr,
        base_refl=base_refl,
        view_E=view_E,
        K_sa_to_pdye=K_sa_to_pdye,
        logE_p_mid=logE_p_mid,
        mid_lab=mid_lab.astype(np.float64),
    )


def main() -> int:
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    OPTICS_DIR.mkdir(parents=True, exist_ok=True)
    em_dir = OPTICS_DIR / "emulsions"
    sc_dir = OPTICS_DIR / "scanners"
    em_dir.mkdir(parents=True, exist_ok=True)
    sc_dir.mkdir(parents=True, exist_ok=True)

    std_saved = False
    std_cache: dict[str, np.ndarray] = {}

    em_sources = sources["emulsions"]
    emulsions_json_dir = SRC_DIR / "bromidelab" / "data" / "emulsions"
    for emulsion_id, entry in sorted(em_sources.items()):
        ds_name = entry.get("datasheet_stock_name")
        if not ds_name:
            continue
        em_meta = json.loads((emulsions_json_dir / f"{emulsion_id}.json").read_text(encoding="utf-8"))
        process = em_meta["process"]
        model = EmulsionModel(
            ds_name,
            datasheets_dir=DEFAULT_DATASHEETS_DIR,
            process=process,
            curves_name=entry.get("curves_name"),
            ssf_fallback=entry.get("ssf_fallback"),
        )
        if not std_saved:
            std_cache = {
                "cmf": model.cmf,
                "d65": model.d65,
                "E_d65": model.E_d65,
                "xyz_w_d65": model.xyz_w_d65,
                "enlarger_spd": model.enlarger_spd,
                "status_m": model.status_m,
                "status_a": model.status_a,
                "jh_coeffs_f32": np.array(model.jh_coeffs_f32, copy=True),
            }
            np.savez_compressed(OPTICS_DIR / "standards.npz", **std_cache)
            std_saved = True
            print(f"[export] standards.npz ({(OPTICS_DIR / 'standards.npz').stat().st_size / 1024:.1f} KB)")

        payload: dict[str, np.ndarray] = {
            "process_mode": np.array(model.process_mode, dtype=np.int32),
            "neg_sens_d65_norm": model.neg_sens_d65_norm,
            "neg_dyes": model.neg_dyes,
            "neg_dmin": model.neg_dmin,
            "neg_mid_target": model.neg_mid_target,
            "cmy_mid": model.cmy_mid,
            "neg_mid_recon": model.neg_mid_recon,
            "midscale_rmse": np.array(model.midscale_rmse, dtype=np.float64),
            "midscale_max_abs": np.array(model.midscale_max_abs, dtype=np.float64),
            "neg_hd_min": np.array(model.neg_hd_min, dtype=np.float64),
            "neg_hd_max": np.array(model.neg_hd_max, dtype=np.float64),
            "neg_hd_inv_step": np.array(model.neg_hd_inv_step, dtype=np.float64),
            "neg_hd_lut": model.neg_hd_lut,
            "dmin_char": model.dmin_char,
            "logH_mid": model.logH_mid,
            "D_mid_status_m": model.D_mid_status_m,
            "D_mid_rel": model.D_mid_rel,
            "D_scan_mid": model.D_scan_mid,
            "K_sm_to_cmy": model.K_sm_to_cmy,
            "M_scan_to_logE": model.M_scan_to_logE,
            "scan_inv_hd_lut": model.scan_inv_hd_lut,
            "scan_d_lo": model.scan_d_lo,
            "scan_d_inv": model.scan_d_inv,
            "scan_e_blk": model.scan_e_blk,
            "M_scan_color": model.M_scan_color,
            "T_neg_mid": model.T_neg_mid,
        }
        if model.process_mode == 1:
            slide = model.papers["direct_slide"]
            payload["slide_view_E"] = slide.view_E
            payload["slide_print_blk_lin"] = slide.print_blk_lin
            payload["slide_mid_lab"] = np.array(slide.mid_lab, dtype=np.float64)
            payload["slide_tables_f32"] = np.array(slide.tables_f32, copy=True)

        out_p = em_dir / f"{emulsion_id}.npz"
        np.savez_compressed(out_p, **payload)
        print(f"[export] emulsions/{emulsion_id}.npz ({out_p.stat().st_size / 1024:.1f} KB)")

    for scanner_id, sc_entry in sorted(sources["scanners"].items()):
        if not sc_entry.get("datasheet_relpath"):
            continue
        out_p = sc_dir / f"{scanner_id}.npz"
        _export_raw_scanner(scanner_id, sc_entry, std_cache, DEFAULT_DATASHEETS_DIR, out_p)
        print(f"[export] scanners/{scanner_id}.npz ({out_p.stat().st_size / 1024:.1f} KB)")

    total_kb = sum(p.stat().st_size for p in OPTICS_DIR.rglob("*.npz")) / 1024.0
    print(f"[export] DONE. Total runtime optics bundle: {total_kb:.1f} KB ({total_kb/1024:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
